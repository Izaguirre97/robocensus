"""Fireworks client for RoboCensus: OpenAI-compatible streaming chat with the Nexus router (`model="auto"`).

Modes:
- `live`: real HTTPS call; each answer is recorded as a cassette under `data/cassettes/<request_hash>.json`.
- `replay`: answers come only from cassettes; a missing cassette is an error (never a made-up answer).
- `off`: no LLM at all; callers must use their deterministic fallback.

The key comes from env `FIREWORKS_API_KEY`; without it the client sends `Bearer placeholder` (the network
proxy may inject the real key). The key is only ever placed in the Authorization header: never in a
cassette, a log line, an exception text or `repr()`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

KEY_ENV = "FIREWORKS_API_KEY"
PLACEHOLDER_KEY = "placeholder"
DEFAULT_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
DEFAULT_MODEL = "auto"
ROUTERS = frozenset({"auto", "nexus", "firerouter"})
SERVED_MODEL_HEADER = "x-firerouter-served-model"
MODES = ("live", "replay", "off")
DEFAULT_MAX_CALLS = 300
DEFAULT_CONCURRENCY = 8
MAX_RETRIES = 3
BACKOFF_BASE_S = 1.0
RETRY_AFTER_CAP_S = 30.0
MAX_TOKENS = 4000
TIMEOUT_S = 120.0
CHARS_PER_TOKEN_ESTIMATE = 4

Messages = Sequence[Mapping[str, str]]


class LlmError(RuntimeError):
    """Configuration, quota, cassette or response problem. The text never contains the key."""


class LlmOff(LlmError):
    """Raised when the client is in `off` mode: the caller must use its deterministic fallback."""


class CallCapReached(LlmError):
    """The hard cap of live calls for this run is spent."""


@dataclass(frozen=True)
class CallRecord:
    """Telemetry of one call. In replay it is the telemetry measured when the cassette was recorded."""

    request_hash: str
    served_model: str | None
    ttft_s: float | None
    total_s: float
    output_tokens: int
    tokens_estimated: bool
    tok_per_s: float | None
    source: str  # "live" | "replay"
    recorded_at: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LlmResult:
    text: str
    record: CallRecord


@dataclass
class _Stats:
    live_calls: int = 0
    replayed: int = 0
    records: list[CallRecord] = field(default_factory=list)


def request_hash(model: str, messages: Messages, temperature: float = 0.0) -> str:
    """Cassette key: the request that matters for the answer (model, messages, temperature)."""
    payload = {"model": model, "messages": [dict(m) for m in messages], "temperature": temperature}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_key(env: Mapping[str, str] | None = None) -> str:
    value = (env if env is not None else os.environ).get(KEY_ENV, "").strip()
    return value or PLACEHOLDER_KEY


def tokens_per_second(tokens: int, total_s: float, ttft_s: float | None) -> float | None:
    """Decode speed: output tokens over the time after the first token; whole call if that is ~0."""
    span = total_s - ttft_s if ttft_s is not None else total_s
    if span <= 1e-6:
        span = total_s
    if span <= 1e-6 or tokens <= 0:
        return None
    return round(tokens / span, 1)


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    """The JSON object of an answer: whole text (fences removed) or else the first decodable `{...}`."""
    stripped = _FENCE.sub("", text).strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            data, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    raise LlmError("the LLM answer contains no JSON object")


class LlmClient:
    """Thread-safe client. `chat()` for one call, `chat_many()` for a concurrent batch."""

    def __init__(
        self,
        *,
        mode: str = "replay",
        cassette_dir: Path | str = Path("data/cassettes"),
        max_calls: int = DEFAULT_MAX_CALLS,
        concurrency: int = DEFAULT_CONCURRENCY,
        model: str = DEFAULT_MODEL,
        url: str = DEFAULT_URL,
        transport: httpx.BaseTransport | None = None,
        env: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if mode not in MODES:
            raise LlmError(f"unknown LLM mode {mode!r}; use one of {', '.join(MODES)}")
        if model not in ROUTERS:
            raise LlmError(f"model {model!r} is not a Nexus router ({', '.join(sorted(ROUTERS))})")
        parsed = urlparse(url)
        if not (parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1"))):
            raise LlmError("the LLM URL must be https://: the key travels in the request")
        self.mode, self.model, self.url = mode, model, url
        self.max_calls, self.concurrency = max_calls, max(1, concurrency)
        self.cassette_dir = Path(cassette_dir)
        self._key = read_key(env)
        self._transport, self._sleep, self._clock = transport, sleep, clock
        self._lock = threading.Lock()
        self._stats = _Stats()
        self._json_mode_supported = True
        self._http: httpx.Client | None = None

    def __repr__(self) -> str:  # the key must not show in logs or tracebacks
        return f"LlmClient(mode={self.mode!r}, model={self.model!r}, live_calls={self._stats.live_calls})"

    # ---------- public API ----------
    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def live_calls(self) -> int:
        return self._stats.live_calls

    @property
    def records(self) -> list[CallRecord]:
        with self._lock:
            return list(self._stats.records)

    def summary(self) -> dict[str, Any]:
        recs = self.records
        speeds = [r.tok_per_s for r in recs if r.tok_per_s]
        return {
            "mode": self.mode,
            "calls": len(recs),
            "live_calls": self._stats.live_calls,
            "replayed": self._stats.replayed,
            "served_models": dict(Counter(r.served_model or "unknown" for r in recs)),
            "output_tokens": sum(r.output_tokens for r in recs),
            "mean_tok_per_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
        }

    def chat(self, messages: Messages, *, json_mode: bool = True) -> LlmResult:
        if self.mode == "off":
            raise LlmOff("LLM is off (--llm off)")
        key = request_hash(self.model, messages)
        if self.mode == "replay":
            result = self._replay(key)
        else:
            result = self._live(key, messages, json_mode)
        with self._lock:
            self._stats.records.append(result.record)
        return result

    def chat_many(self, batches: Sequence[Messages], *, json_mode: bool = True) -> list[LlmResult | LlmError]:
        """Run calls concurrently; each slot holds the result or the `LlmError` of that call."""

        def one(msgs: Messages) -> LlmResult | LlmError:
            try:
                return self.chat(msgs, json_mode=json_mode)
            except LlmError as exc:
                return exc

        if not batches:
            return []
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(batches))) as pool:
            return list(pool.map(one, batches))

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    # ---------- replay ----------
    def _cassette_path(self, key: str) -> Path:
        return self.cassette_dir / f"{key}.json"

    def _replay(self, key: str) -> LlmResult:
        path = self._cassette_path(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise LlmError(f"no cassette for request {key[:12]} in {self.cassette_dir} (replay mode)") from None
        except ValueError:
            raise LlmError(f"cassette {path.name} is not valid JSON") from None
        rec = dict(data["record"])
        rec["source"] = "replay"
        with self._lock:
            self._stats.replayed += 1
        return LlmResult(data["response_text"], CallRecord(**rec))

    # ---------- live ----------
    def _client(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                limits = httpx.Limits(max_connections=self.concurrency, max_keepalive_connections=self.concurrency)
                self._http = httpx.Client(transport=self._transport, timeout=TIMEOUT_S, limits=limits)
            return self._http

    def _reserve_call(self) -> None:
        with self._lock:
            if self._stats.live_calls >= self.max_calls:
                raise CallCapReached(f"call cap reached ({self.max_calls} live calls per run); raise --max-calls")
            self._stats.live_calls += 1

    def _body(self, messages: Messages, json_mode: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if json_mode and self._json_mode_supported:
            body["response_format"] = {"type": "json_object"}
        return body

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key != PLACEHOLDER_KEY else text

    def _live(self, key: str, messages: Messages, json_mode: bool) -> LlmResult:
        self._reserve_call()
        attempt = 0
        while True:
            body = self._body(messages, json_mode)
            try:
                result = self._stream_once(key, body)
            except _Retryable as exc:
                if attempt >= MAX_RETRIES:
                    raise LlmError(self._scrub(f"LLM call failed after {MAX_RETRIES} retries: {exc}")) from None
                self._sleep(exc.wait if exc.wait is not None else BACKOFF_BASE_S * 2**attempt)
                attempt += 1
                continue
            except _JsonModeRejected:
                self._json_mode_supported = False  # fall back to plain text + first JSON object
                continue
            self._write_cassette(key, body, result)
            return result

    def _stream_once(self, key: str, body: Mapping[str, Any]) -> LlmResult:
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "Accept": "text/event-stream"}
        t0 = self._clock()
        ttft: float | None = None
        sse_model: str | None = None
        usage: Mapping[str, Any] | None = None
        parts: list[str] = []
        try:
            with self._client().stream("POST", self.url, headers=headers, json=dict(body)) as resp:
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise _Retryable(f"HTTP {resp.status_code}", _retry_after(resp.headers.get("retry-after")))
                if resp.status_code == 400 and "response_format" in body:
                    resp.read()
                    raise _JsonModeRejected()
                if resp.status_code >= 400:
                    raise LlmError(f"LLM endpoint answered HTTP {resp.status_code}")
                header_model = resp.headers.get(SERVED_MODEL_HEADER)
                for raw in resp.iter_lines():
                    line = raw.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    sse_model = event.get("model") or sse_model
                    usage = event.get("usage") or usage
                    for choice in event.get("choices") or []:
                        piece = (choice.get("delta") or {}).get("content")
                        if piece:
                            if ttft is None:
                                ttft = self._clock() - t0
                            parts.append(piece)
        except httpx.TransportError as exc:
            raise _Retryable(type(exc).__name__, None) from None
        except (ValueError, TypeError, AttributeError) as exc:
            raise LlmError(f"unreadable LLM stream: {type(exc).__name__}") from None
        total = self._clock() - t0
        text = "".join(parts)
        if not text:
            raise LlmError("the LLM answered without content")
        served = sse_model if sse_model and sse_model not in ROUTERS else (header_model or sse_model)
        completion = (usage or {}).get("completion_tokens")
        estimated = not isinstance(completion, int)
        tokens = completion if isinstance(completion, int) else max(1, len(text) // CHARS_PER_TOKEN_ESTIMATE)
        record = CallRecord(
            request_hash=key,
            served_model=served,
            ttft_s=None if ttft is None else round(ttft, 4),
            total_s=round(total, 4),
            output_tokens=tokens,
            tokens_estimated=estimated,
            tok_per_s=tokens_per_second(tokens, total, ttft),
            source="live",
            recorded_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        return LlmResult(text, record)

    def _write_cassette(self, key: str, body: Mapping[str, Any], result: LlmResult) -> None:
        self.cassette_dir.mkdir(parents=True, exist_ok=True)
        safe_request = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        payload = {"request_hash": key, "request": safe_request, "response_text": result.text,
                   "record": result.record.to_json()}
        tmp = self._cassette_path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self._cassette_path(key))


class _Retryable(Exception):
    def __init__(self, reason: str, wait: float | None) -> None:
        super().__init__(reason)
        self.wait = wait


class _JsonModeRejected(Exception):
    pass


def _retry_after(value: str | None) -> float | None:
    try:
        return min(max(float(value), 0.0), RETRY_AFTER_CAP_S) if value is not None else None
    except ValueError:
        return None
