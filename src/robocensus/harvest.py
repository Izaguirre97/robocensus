"""`robocensus harvest`: deterministic facts about LeRobot datasets on the Hugging Face Hub.

Three steps, all on the public Hub API without a token:

1. **List** every dataset tagged `LeRobot` (sorted by downloads, `Link: rel=next` cursor) and
   write `data/datasets.jsonl`.
2. **Select** a stratified slice: every dataset whose tags, name or known `robot_type` point to
   SO-100/SO-101/Koch/LeKiwi, every dataset of the `lerobot` and `HuggingFaceVLA` orgs, and the
   top N by downloads.
3. **Read** `meta/info.json`, the tasks file (`meta/tasks.parquet` for v3, `meta/tasks.jsonl`
   for v2.x), `README.md` and the presence of the stats file for each selected dataset, and
   write `data/facts.jsonl` (one line per dataset, sorted by `repo_id`).

Never reads videos or data parquet files. Respects the Hub rate limits by reading the
`ratelimit: "<bucket>";r=<remaining>;t=<seconds>` header and backing off on 429. Resumable:
repos already in `facts.jsonl` are skipped. An unreadable repo gets `loads_meta=false` and an
`error` instead of stopping the run.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

HUB = "https://huggingface.co"
LIST_URL = f"{HUB}/api/datasets"
LIST_PARAMS: list[tuple[str, str]] = [
    ("filter", "LeRobot"), ("sort", "downloads"), ("direction", "-1"), ("limit", "1000"),
    ("expand[]", "downloads"), ("expand[]", "likes"), ("expand[]", "lastModified"),
    ("expand[]", "tags"), ("expand[]", "sha"), ("expand[]", "gated"),
]
USER_AGENT = "robocensus/0.1 (public Hub API, no token)"
DATA_DIR = Path("data")
DATASETS_NAME = "datasets.jsonl"
FACTS_NAME = "facts.jsonl"
SLICE_NAME = "slice.jsonl"
META_NAME = "harvest_meta.json"

SLICE_ORGS: tuple[str, ...] = ("lerobot", "HuggingFaceVLA")
FAMILY_PATTERN = re.compile(r"so[-_ ]?10[01]|koch|lekiwi", re.IGNORECASE)
DEFAULT_TARGET = 3000
DEFAULT_TOP_N = 1000
RANDOM_SEED = 42
MAX_WORKERS = 8
MAX_TASKS = 20
MAX_EXCERPT = 1500
MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_PAGES = 200
MAX_TRIES = 6
LOW_WATER = {"api": 15, "resolvers": 40}  # sleep until the window resets below this
MAX_SLEEP = 310.0
TIMEOUT = 40.0
REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}$")
_RATELIMIT = re.compile(r'"?(?P<bucket>[a-z_-]+)"?\s*;\s*r=(?P<r>\d+)\s*;\s*t=(?P<t>\d+)')
_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')

FACT_KEYS: tuple[str, ...] = (
    "repo_id", "revision", "loads_meta", "error", "codebase_version", "robot_type", "fps",
    "total_episodes", "total_frames", "cameras", "state_dim", "action_dim", "joint_names",
    "has_stats", "tasks", "n_tasks", "license_declared", "card_excerpt",
    "features_merge_key", "features_dtype_names", "feature_hashes",
)
FEATURE_KEYS: tuple[str, ...] = ("features_merge_key", "features_dtype_names", "feature_hashes")
# lerobot 0.7.1 `lerobot.configs.video.VIDEO_ENCODER_INFO_KEYS`: encoder settings that
# `features_equal_for_merge` ignores (aggregate.py validate_all_metadata).
VIDEO_ENCODER_INFO_KEYS = frozenset(
    f"video.{name}" for name in ("g", "crf", "preset", "fast_decode", "extra_options", "video_backend"))
MERGE_KEY_HEX = 16


# --------------------------------------------------------------------------- rate limits


class RateLimiter:
    """Shared, thread-safe view of the Hub `ratelimit` header per bucket (`api`, `resolvers`)."""

    def __init__(self, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict[str, tuple[int, float]] = {}  # bucket -> (remaining, reset_at)
        self.slept = 0.0
        self.waits = 0
        self.throttled = 0  # 429 responses seen

    def update(self, headers: httpx.Headers | dict[str, str]) -> None:
        match = _RATELIMIT.search(headers.get("ratelimit", "") or "")
        if not match:
            return
        with self._lock:
            self._state[match["bucket"]] = (int(match["r"]), self._clock() + int(match["t"]))

    def wait(self, bucket: str) -> None:
        with self._lock:
            remaining, reset_at = self._state.get(bucket, (10**9, 0.0))
            delay = reset_at - self._clock() + 1.0
            low = remaining <= LOW_WATER.get(bucket, 20)
            if low:
                # Assume the window is spent until it resets: other threads wait too.
                self._state[bucket] = (10**9, 0.0) if delay <= 0 else (remaining, reset_at)
        if low and delay > 0:
            self.waits += 1
            self._pause(min(delay, MAX_SLEEP))

    def backoff(self, headers: httpx.Headers | dict[str, str], attempt: int) -> None:
        self.throttled += 1
        retry = headers.get("retry-after", "") or ""
        match = _RATELIMIT.search(headers.get("ratelimit", "") or "")
        if retry.isdigit():
            seconds = float(retry)
        elif match:
            seconds = float(match["t"]) + 1.0
        else:
            seconds = min(30.0 * (attempt + 1), MAX_SLEEP)
        self._pause(min(seconds, MAX_SLEEP))

    def _pause(self, seconds: float) -> None:
        with self._lock:
            self.slept += seconds
        self._sleep(seconds)


# --------------------------------------------------------------------------- HTTP


class Hub:
    """Minimal Hub reader over an injected `httpx.Client` (tests use `httpx.MockTransport`)."""

    def __init__(self, client: httpx.Client, limiter: RateLimiter | None = None) -> None:
        self.client = client
        self.limiter = limiter or RateLimiter()
        self.calls = {"api": 0, "resolvers": 0}

    def request(self, method: str, url: str, bucket: str, *, params: Any = None,
                follow: bool = True) -> httpx.Response | None:
        """Send a request with rate-limit pacing and retries. None after a transport failure."""
        for attempt in range(MAX_TRIES):
            self.limiter.wait(bucket)
            try:
                response = self.client.request(method, url, params=params, follow_redirects=follow)
            except httpx.HTTPError:
                self.limiter._pause(min(2.0**attempt, 30.0))
                continue
            self.calls[bucket] = self.calls.get(bucket, 0) + 1
            for hop in response.history:  # the rate-limit header is on the 307 from /resolve/
                self.limiter.update(hop.headers)
            self.limiter.update(response.headers)
            if response.status_code == 429:
                self.limiter.backoff(response.headers, attempt)
                continue
            if response.status_code >= 500:
                self.limiter._pause(min(2.0**attempt, 30.0))
                continue
            return response
        return None

    def resolve(self, repo: str, path: str, revision: str = "main") -> httpx.Response | None:
        return self.request("GET", f"{HUB}/datasets/{repo}/resolve/{revision}/{path}", "resolvers")

    def exists(self, repo: str, path: str, revision: str = "main") -> bool | None:
        """True/False if the file is (not) in the repo; None if the Hub did not answer."""
        response = self.request("HEAD", f"{HUB}/datasets/{repo}/resolve/{revision}/{path}",
                                "resolvers", follow=False)
        if response is None:
            return None
        return response.status_code in (200, 301, 302, 307, 308)


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(transport=transport, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT},
                        limits=httpx.Limits(max_connections=MAX_WORKERS + 2))


# --------------------------------------------------------------------------- listing


def _is_hub_url(url: str) -> bool:
    parts = httpx.URL(url)
    return parts.scheme == "https" and parts.host == "huggingface.co"


def listing_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "repo_id": item.get("id", ""),
        "downloads": int(item.get("downloads") or 0),
        "likes": int(item.get("likes") or 0),
        "last_modified": item.get("lastModified"),
        "tags": sorted(str(tag) for tag in item.get("tags") or []),
        # Not in the contract's listing fields but needed to pin facts to a revision.
        "sha": item.get("sha"),
        "gated": item.get("gated") if item.get("gated") is not None else False,
    }


class ListingIncomplete(RuntimeError):
    """The listing stopped before the last page (HTTP error, bad page or bad cursor)."""

    def __init__(self, reason: str, rows: list[dict[str, Any]]) -> None:
        super().__init__(f"listing incomplete after {len(rows)} rows: {reason}")
        self.reason = reason
        self.rows = rows


def list_datasets(hub: Hub, max_items: int | None = None,
                  log: Callable[[str], None] = lambda _m: None) -> list[dict[str, Any]]:
    """Every dataset tagged LeRobot, by downloads, following the `Link: rel=next` cursor.

    Raises ListingIncomplete if pagination stops early for any reason other than the last page
    or `max_items`, so a partial listing never passes for the full one.
    """
    rows: list[dict[str, Any]] = []
    url: str = LIST_URL
    params: Any = LIST_PARAMS
    seen: set[str] = set()
    for _ in range(MAX_PAGES):
        response = hub.request("GET", url, "api", params=params)
        if response is None or response.status_code != 200:
            raise ListingIncomplete(f"HTTP {None if response is None else response.status_code}", rows)
        try:
            page = response.json()
        except ValueError as exc:
            raise ListingIncomplete("page is not JSON", rows) from exc
        if not isinstance(page, list):
            raise ListingIncomplete("page is not a list", rows)
        rows += [listing_row(item) for item in page if isinstance(item, dict) and item.get("id")]
        log(f"listed {len(rows)} datasets")
        if max_items is not None and len(rows) >= max_items:
            rows = rows[:max_items]
            break
        match = _NEXT.search(response.headers.get("link", ""))
        if not match:
            break  # last page
        if not _is_hub_url(match.group(1)) or match.group(1) in seen:
            raise ListingIncomplete("next link is off the Hub or repeated", rows)
        url, params = match.group(1), None
        seen.add(url)
    else:
        raise ListingIncomplete(f"more than {MAX_PAGES} pages", rows)
    unique = {row["repo_id"]: row for row in rows}
    return sorted(unique.values(), key=lambda row: row["repo_id"])


# --------------------------------------------------------------------------- slice


def is_family(row: dict[str, Any], fact: dict[str, Any] | None = None) -> bool:
    """SO-100/SO-101/Koch/LeKiwi by tags, repo name or a known `robot_type`."""
    texts = [row.get("repo_id", ""), *row.get("tags", [])]
    if fact and fact.get("robot_type"):
        texts.append(str(fact["robot_type"]))
    return any(FAMILY_PATTERN.search(text) for text in texts)


def is_slice_org(repo: str) -> bool:
    return repo.split("/", 1)[0] in SLICE_ORGS


def select_slice(datasets: Sequence[dict[str, Any]], facts: dict[str, dict[str, Any]] | None = None,
                 *, target: int = DEFAULT_TARGET, top_n: int = DEFAULT_TOP_N) -> list[dict[str, Any]]:
    """Stratified slice, in fetch-priority order, each row tagged with its `stratum`.

    Strata (a dataset takes the first that applies): `org` (every dataset of SLICE_ORGS), `top`
    (top N of all LeRobot datasets by downloads), `family` (SO-100/SO-101/Koch/LeKiwi by downloads,
    filling the slice up to `target`). Ties on downloads break by repo id.
    """
    facts = facts or {}
    by_downloads = sorted(datasets, key=lambda row: (-row["downloads"], row["repo_id"]))
    orgs = [row for row in by_downloads if is_slice_org(row["repo_id"])]
    org_ids = {row["repo_id"] for row in orgs}
    top = [row for row in by_downloads if row["repo_id"] not in org_ids][:max(0, top_n)]
    taken = org_ids | {row["repo_id"] for row in top}
    room = max(0, target - len(taken))
    family = [row for row in by_downloads
              if row["repo_id"] not in taken and is_family(row, facts.get(row["repo_id"]))][:room]
    out = [dict(row, stratum="org") for row in orgs]
    out += [dict(row, stratum="top") for row in top]
    out += [dict(row, stratum="family") for row in family]
    return out


def add_random_stratum(datasets: Sequence[dict[str, Any]], selected: Sequence[dict[str, Any]],
                       n: int, seed: int = RANDOM_SEED) -> list[dict[str, Any]]:
    """Append a seeded uniform sample of `n` listed datasets outside the slice (stratum `random`).

    It makes the slice usable for Hub-wide estimates: the census strata are counted exactly and
    the rest of the listing is estimated from this sample.
    """
    taken = {row["repo_id"] for row in selected}
    rest = sorted((row for row in datasets if row["repo_id"] not in taken), key=lambda row: row["repo_id"])
    sample = random.Random(seed).sample(rest, min(max(0, n), len(rest)))
    sample.sort(key=lambda row: row["repo_id"])
    return [*selected, *(dict(row, stratum="random") for row in sample)]


def family_total(datasets: Sequence[dict[str, Any]], facts: dict[str, dict[str, Any]] | None = None) -> int:
    facts = facts or {}
    return sum(1 for row in datasets if is_family(row, facts.get(row["repo_id"])))


def slice_definition(selected: Sequence[dict[str, Any]], top_n: int, target: int,
                     families_listed: int) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for row in selected:
        counts[row["stratum"]] = counts.get(row["stratum"], 0) + 1
    return {
        "orgs": list(SLICE_ORGS),
        "family_regex": FAMILY_PATTERN.pattern,
        "family_fields": ["repo_id", "tags", "robot_type (if already harvested)"],
        "family_listed_rule": "listed datasets whose repo_id or tags match family_regex",
        "top_n_by_downloads": top_n,
        "target": target,
        "family_datasets_listed": families_listed,
        "family_rule": "family datasets by downloads until the slice reaches target",
        "strata": dict(sorted(counts.items())),
        "size": len(selected),
    }


# --------------------------------------------------------------------------- parsers


def camera_features(features: dict[str, Any]) -> dict[str, list[int]]:
    cams: dict[str, list[int]] = {}
    for key, value in sorted(features.items()):
        if not isinstance(value, dict):
            continue
        if value.get("dtype") in ("video", "image") or key.startswith("observation.image"):
            shape = value.get("shape")
            cams[key] = [int(v) for v in shape] if isinstance(shape, list) and all(
                isinstance(v, int) for v in shape) else []
    return cams


def _dim(feature: Any) -> int | None:
    if not isinstance(feature, dict):
        return None
    shape = feature.get("shape")
    if isinstance(shape, list) and shape and isinstance(shape[0], int):
        return int(shape[0])
    return None


def _names(feature: Any) -> list[str] | None:
    if not isinstance(feature, dict):
        return None
    names = feature.get("names")
    if isinstance(names, dict):  # v2.0 style: {"motors": [...]} or {"axes": [...]}
        flat = [n for value in names.values() if isinstance(value, list) for n in value]
        names = flat
    if isinstance(names, list) and names and all(isinstance(n, str) for n in names):
        return list(names)
    return None


def _is_depth_map(feature: dict[str, Any]) -> bool:
    info = feature.get("info") or {}
    video_info = feature.get("video_info")
    return bool((isinstance(info, dict) and (info.get("is_depth_map") or info.get("video.is_depth_map")))
                or (isinstance(video_info, dict) and video_info.get("video.is_depth_map")))


def _plain_numbers(value: Any) -> Any:
    """Make JSON text equal when Python values compare equal (30 == 30.0; tuples are lists)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {str(k): _plain_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_numbers(v) for v in value]
    return value


def normalize_feature_for_merge(feature: Any) -> Any:
    """Mirror of lerobot 0.7.1 `features_equal_for_merge._normalized` (+ `canonicalize_depth_marker`).

    The legacy depth marker folds into `info['is_depth_map']` (always present), an empty
    `video_info` is dropped, and video encoder settings under `info` are ignored.
    """
    if not isinstance(feature, dict):
        return _plain_numbers(feature)
    out = json.loads(json.dumps(feature))  # deep copy
    info = out.get("info") or {}
    if not isinstance(info, dict):
        info = {}
    depth = _is_depth_map(out)
    info.pop("video.is_depth_map", None)
    video_info = out.get("video_info")
    if isinstance(video_info, dict):
        video_info.pop("video.is_depth_map", None)
    if not video_info:
        out.pop("video_info", None)
    info["is_depth_map"] = depth
    out["info"] = {k: v for k, v in info.items() if k not in VIDEO_ENCODER_INFO_KEYS}
    return _plain_numbers(out)


def features_merge_key(features: dict[str, Any]) -> str:
    """sha256 (first 16 hex) of the canonical JSON of `features` as lerobot's merge compares them.

    Two datasets with the same key pass `features_equal_for_merge` in lerobot 0.7.1
    `aggregate.py` (same feature names, dtypes and normalized feature dicts). fps and
    robot_type are checked separately there and are not part of the key.
    """
    canonical = {str(k): normalize_feature_for_merge(v) for k, v in features.items()}
    return _digest(canonical)


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:MERGE_KEY_HEX]


def feature_hashes(features: dict[str, Any]) -> dict[str, str]:
    """Per-feature fingerprint: sha256 (first 16 hex) of each feature as lerobot's merge compares it.

    The feature's own key is not part of its hash, so two cameras that differ only in their key name
    have the same hash. Two feature dicts with the same keys and the same hashes have the same
    `features_merge_key`; this is how `robocensus check` and `robocensus state` find camera renames exactly.
    """
    return {str(k): _digest(normalize_feature_for_merge(v)) for k, v in sorted(features.items())}


def features_dtype_names(features: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, value in sorted(features.items()):
        if isinstance(value, dict):
            out[key] = {"dtype": value.get("dtype"), "names": value.get("names")}
    return out


def parse_info(info: Any) -> dict[str, Any]:
    """Facts from `meta/info.json`. Raises ValueError if it is not a LeRobot info file."""
    if not isinstance(info, dict) or not isinstance(info.get("features"), dict):
        raise ValueError("info.json has no features")  # noqa: TRY004 - callers catch ValueError
    features = info["features"]
    action = features.get("action")
    state = features.get("observation.state")
    robot = info.get("robot_type")
    return {
        "codebase_version": info.get("codebase_version") if isinstance(info.get("codebase_version"), str)
        else None,
        "robot_type": robot if isinstance(robot, str) and robot.strip() else None,
        "fps": info.get("fps") if isinstance(info.get("fps"), (int, float)) else None,
        "total_episodes": info.get("total_episodes") if isinstance(info.get("total_episodes"), int) else None,
        "total_frames": info.get("total_frames") if isinstance(info.get("total_frames"), int) else None,
        "cameras": camera_features(features),
        "state_dim": _dim(state),
        "action_dim": _dim(action),
        "joint_names": _names(action) or _names(state),
        "total_tasks": info.get("total_tasks") if isinstance(info.get("total_tasks"), int) else None,
        "features_merge_key": features_merge_key(features),
        "features_dtype_names": features_dtype_names(features),
        "feature_hashes": feature_hashes(features),
    }


def parse_tasks_jsonl(text: str) -> list[str]:
    """v2.x `meta/tasks.jsonl`: one `{"task_index": i, "task": "..."}` per line, by index."""
    rows: list[tuple[int, str]] = []
    for n, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if isinstance(item, dict) and isinstance(item.get("task"), str):
            index = item.get("task_index")
            rows.append((index if isinstance(index, int) else n, item["task"]))
    return [task for _, task in sorted(rows)]


def parse_tasks_parquet(data: bytes) -> list[str]:
    """v3 `meta/tasks.parquet`: task strings (pandas index `task`) ordered by `task_index`."""
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(data))
    columns = table.column_names
    name = "task" if "task" in columns else next(
        (c for c in columns if c != "task_index" and str(table.schema.field(c).type) in ("string",
                                                                                       "large_string")),
        None)
    if name is None:
        raise ValueError("tasks.parquet has no string column")
    tasks = [str(v) for v in table.column(name).to_pylist()]
    if "task_index" in columns:
        index = table.column("task_index").to_pylist()
        return [task for _, task in sorted(zip(index, tasks, strict=True), key=lambda p: (p[0], p[1]))]
    return tasks


def _yaml_scalar(value: str) -> str | None:
    value = value.split(" #", 1)[0].strip().strip("'\"").strip()
    return value or None


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split a model card into (top-level YAML keys we need, body without YAML).

    Only the top-level `license` key is parsed (scalar, inline list or block list); no PyYAML.
    """
    text = text.lstrip("\ufeff")
    meta: dict[str, Any] = {}
    if not text.startswith("---"):
        return meta, text
    lines = text.splitlines()
    end = next((i for i in range(1, len(lines)) if lines[i].strip() in ("---", "...")), None)
    if end is None:
        return meta, text
    yaml_lines = lines[1:end]
    body = "\n".join(lines[end + 1:])
    for i, line in enumerate(yaml_lines):
        if not line.startswith("license:"):
            continue
        value = line[len("license:"):].strip()
        if value.startswith("["):
            items = [_yaml_scalar(v) for v in value.strip("[]").split(",")]
            meta["license"] = [v for v in items if v]
        elif value:
            meta["license"] = _yaml_scalar(value)
        else:
            items = []
            for follow in yaml_lines[i + 1:]:
                stripped = follow.strip()
                if stripped.startswith("- "):
                    items.append(_yaml_scalar(stripped[2:]))
                elif stripped and not follow.startswith(" "):
                    break
            meta["license"] = [v for v in items if v]
        break
    return meta, body


_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_HOME = re.compile(r"/(Users|home)/[^/\s]+")


def redact_personal(text: str) -> str:
    """Remove e-mail addresses and the user part of home paths quoted from a dataset card."""
    return _HOME.sub(r"/\1/<user>", _EMAIL.sub("<email removed>", text))


def card_excerpt(body: str) -> str:
    text = _HTML_COMMENT.sub("", body)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return redact_personal(text[:MAX_EXCERPT])


def license_value(meta: dict[str, Any]) -> str | None:
    value = meta.get("license")
    if isinstance(value, list):
        return ",".join(str(v) for v in value) or None
    return value if isinstance(value, str) and value else None


# --------------------------------------------------------------------------- per-dataset facts


def empty_facts(repo: str, revision: str | None, error: str | None) -> dict[str, Any]:
    return {
        "repo_id": repo, "revision": revision, "loads_meta": False, "error": error,
        "codebase_version": None, "robot_type": None, "fps": None, "total_episodes": None,
        "total_frames": None, "cameras": {}, "state_dim": None, "action_dim": None,
        "joint_names": None, "has_stats": False, "tasks": [], "n_tasks": 0,
        "license_declared": None, "card_excerpt": "", "features_merge_key": None,
        "features_dtype_names": None, "feature_hashes": None,
    }


def _status_error(response: httpx.Response | None, what: str) -> str:
    if response is None:
        return f"{what}: no response"
    code = response.status_code
    reason = {401: "gated or private", 403: "forbidden", 404: "not found"}.get(code, "http error")
    return f"{what}: HTTP {code} ({reason})"


def _body(response: httpx.Response) -> bytes:
    data = response.content
    if len(data) > MAX_BODY_BYTES:
        raise ValueError("response too large")
    return data


def loads(data: bytes | str) -> Any:
    """json.loads for Hub bytes; JSON nested too deeply (a RecursionError) is a ValueError like other bad JSON."""
    try:
        return json.loads(data.decode("utf-8") if isinstance(data, bytes) else data)
    except RecursionError as exc:
        raise ValueError("JSON nested too deeply") from exc


def _read_readme(hub: Hub, repo: str, rev: str, out: dict[str, Any]) -> None:
    response = hub.resolve(repo, "README.md", rev)
    if response is None or response.status_code != 200:
        return
    try:
        meta, body = parse_front_matter(_body(response).decode("utf-8", errors="replace"))
    except ValueError:
        return
    out["license_declared"] = license_value(meta)
    out["card_excerpt"] = card_excerpt(body)


def _read_tasks(hub: Hub, repo: str, rev: str, version: str | None) -> tuple[list[str] | None, str | None]:
    paths = ["meta/tasks.parquet", "meta/tasks.jsonl"]
    if version and version.startswith("v2"):
        paths.reverse()
    for path in paths:
        response = hub.resolve(repo, path, rev)
        if response is None or response.status_code != 200:
            continue
        try:
            data = _body(response)
            if path.endswith(".parquet"):
                return parse_tasks_parquet(data), None
            return parse_tasks_jsonl(data.decode("utf-8")), None
        except (ValueError, TypeError, KeyError, OSError, NotImplementedError) as exc:  # malformed file
            return None, f"{path}: {type(exc).__name__}"
    return None, "tasks file not found"


def stats_file_present(hub: Hub, repo: str, rev: str, version: str | None) -> bool | None:
    """`meta/stats.json` exists (or `meta/episodes_stats.jsonl` for v2.1); None if the Hub did not answer."""
    answers = [hub.exists(repo, "meta/stats.json", rev)]
    if answers[0] is not True and (version or "").startswith("v2.1"):
        answers.append(hub.exists(repo, "meta/episodes_stats.jsonl", rev))
    if True in answers:
        return True
    return None if None in answers else False


def fetch_facts(hub: Hub, repo: str, revision: str | None = None) -> dict[str, Any]:
    """Deterministic facts for one dataset. Never raises for Hub-side problems."""
    if not REPO_ID.match(repo) or ".." in repo:
        return empty_facts(repo, revision, "invalid repo id")
    rev = revision or "main"
    response = hub.resolve(repo, "meta/info.json", rev)
    out = empty_facts(repo, revision, None)
    if response is not None and revision is None:
        out["revision"] = response.headers.get("x-repo-commit")
    if response is None or response.status_code != 200:
        out["error"] = _status_error(response, "meta/info.json")
        if response is not None and response.status_code not in (401, 403):
            _read_readme(hub, repo, rev, out)
        return out
    try:
        info = loads(_body(response))
        parsed = parse_info(info)
    except (ValueError, UnicodeDecodeError) as exc:
        out["error"] = f"meta/info.json: malformed ({type(exc).__name__})"
        _read_readme(hub, repo, rev, out)
        return out
    total_tasks = parsed.pop("total_tasks")
    out.update(parsed, loads_meta=True)
    tasks, task_error = _read_tasks(hub, repo, rev, out["codebase_version"])
    if tasks is not None:
        out["tasks"] = tasks[:MAX_TASKS]
        out["n_tasks"] = len(tasks)
    else:
        out["n_tasks"] = total_tasks or 0
        out["error"] = task_error
    out["has_stats"] = bool(stats_file_present(hub, repo, rev, out["codebase_version"]))
    _read_readme(hub, repo, rev, out)
    return out


# --------------------------------------------------------------------------- files


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSON Lines file; falls back to `<path>.gz` (large files are committed gzipped)."""
    packed = path.with_name(path.name + ".gz")
    if path.exists():
        text = path.read_text(encoding="utf-8")
    elif packed.exists():
        text = gzip.decompress(packed.read_bytes()).decode("utf-8")
    else:
        return []
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a torn last line after an interrupted run
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], keys: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: row["repo_id"])
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in ordered:
            item = {k: row.get(k) for k in keys} if keys else row
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=keys is None) + "\n")
    temp.replace(path)


def load_facts(path: Path) -> dict[str, dict[str, Any]]:
    return {row["repo_id"]: row for row in read_jsonl(path) if isinstance(row, dict) and "repo_id" in row}


def harvest_facts(hub: Hub, selected: Sequence[dict[str, Any]], facts_path: Path, *,
                  max_items: int | None = None, workers: int = MAX_WORKERS,
                  log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Fetch facts for the selected repos not yet in `facts_path`; append as we go, sort at the end."""
    done = load_facts(facts_path)
    todo = [row for row in selected if row["repo_id"] not in done]
    if max_items is not None:
        todo = todo[:max(0, max_items - sum(1 for row in selected if row["repo_id"] in done))]
    log(f"facts: {len(done)} already harvested, {len(todo)} to fetch")
    started = time.monotonic()
    facts_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    workers = max(1, min(workers, MAX_WORKERS))
    with facts_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch_facts, hub, row["repo_id"], row.get("sha")): row for row in todo}
        for n, future in enumerate(as_completed(futures), 1):
            fact = future.result()
            with lock:
                done[fact["repo_id"]] = fact
                handle.write(json.dumps({k: fact.get(k) for k in FACT_KEYS}, ensure_ascii=False) + "\n")
                handle.flush()
            if n % 100 == 0:
                log(f"facts: {n}/{len(todo)} in {time.monotonic() - started:.0f}s, "
                    f"calls {hub.calls}, slept {hub.limiter.slept:.0f}s")
    write_jsonl(facts_path, done.values(), FACT_KEYS)
    return {
        "fetched": len(todo), "total": len(done), "seconds": round(time.monotonic() - started, 1),
        "calls": dict(hub.calls), "slept_seconds": round(hub.limiter.slept, 1),
        "rate_limit_waits": hub.limiter.waits, "http_429": hub.limiter.throttled,
    }


def _refresh_one(hub: Hub, fact: dict[str, Any]) -> dict[str, Any] | None:
    """Re-read only `meta/info.json` at the recorded revision; None if it cannot be read now."""
    response = hub.resolve(fact["repo_id"], "meta/info.json", fact.get("revision") or "main")
    if response is None or response.status_code != 200:
        return None
    try:
        features = loads(_body(response)).get("features")
    except (ValueError, UnicodeDecodeError, AttributeError):
        return None
    if not isinstance(features, dict):
        return None
    return {"repo_id": fact["repo_id"], "features_merge_key": features_merge_key(features),
            "features_dtype_names": features_dtype_names(features), "feature_hashes": feature_hashes(features)}


def refresh_features(hub: Hub, facts_path: Path, *, workers: int = MAX_WORKERS,
                     log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Add `features_merge_key`, `features_dtype_names` and `feature_hashes` to facts already harvested.

    Reads only `meta/info.json` (pinned to each fact's revision) for meta-readable facts that lack
    any of them. Progress goes to `<facts>.features.tmp` so an interrupted pass resumes; at the end
    the facts file is rewritten sorted and the side file removed.
    """
    facts = load_facts(facts_path)
    side = facts_path.with_name(facts_path.name + ".features.tmp")
    done = {row["repo_id"]: row for row in read_jsonl(side) if row.get("repo_id") in facts}
    todo = [f for r, f in sorted(facts.items())
            if f.get("loads_meta") and any(f.get(k) is None for k in FEATURE_KEYS) and r not in done]
    log(f"refresh-features: {len(done)} from an earlier pass, {len(todo)} to read")
    started = time.monotonic()
    failed = 0
    lock = threading.Lock()
    with side.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max(1, min(workers, MAX_WORKERS))) as pool:
        futures = [pool.submit(_refresh_one, hub, fact) for fact in todo]
        for n, future in enumerate(as_completed(futures), 1):
            update = future.result()
            with lock:
                if update is None:
                    failed += 1
                else:
                    done[update["repo_id"]] = update
                    handle.write(json.dumps(update, ensure_ascii=False) + "\n")
                    handle.flush()
            if n % 500 == 0:
                log(f"refresh-features: {n}/{len(todo)} in {time.monotonic() - started:.0f}s")
    merged = []
    for repo, fact in facts.items():
        row = {k: fact.get(k) for k in FACT_KEYS}
        if repo in done:
            row.update({k: done[repo][k] for k in FEATURE_KEYS})
        merged.append(row)
    write_jsonl(facts_path, merged, FACT_KEYS)
    side.unlink(missing_ok=True)
    return {"refreshed": len(done), "failed": failed, "read": len(todo),
            "seconds": round(time.monotonic() - started, 1), "calls": dict(hub.calls),
            "slept_seconds": round(hub.limiter.slept, 1), "http_429": hub.limiter.throttled}


# --------------------------------------------------------------------------- CLI


def add_parser(sub: Any) -> argparse.ArgumentParser:
    parser = sub.add_parser("harvest", help="List LeRobot datasets on the Hub and read their facts.",
                            description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="output folder (default: data)")
    parser.add_argument("--list-max", type=int, default=None, help="stop the listing after N datasets")
    parser.add_argument("--skip-list", action="store_true", help="reuse the existing datasets.jsonl")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET,
                        help=f"slice size; families fill it after orgs and top N (default {DEFAULT_TARGET})")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N,
                        help=f"top N datasets by downloads in the slice (default {DEFAULT_TOP_N})")
    parser.add_argument("--max", type=int, default=None, help="read facts for at most N slice datasets")
    parser.add_argument("--random", type=int, default=0,
                        help="add a seeded random sample of N listed datasets outside the slice")
    parser.add_argument("--refresh-features", action="store_true",
                        help="only re-read meta/info.json of harvested facts to add the merge key and feature hashes")
    parser.add_argument("--reslice", action="store_true", help="choose the slice again (ignore slice.jsonl)")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"threads (max {MAX_WORKERS})")
    parser.set_defaults(func=run)
    return parser


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _slice(data_dir: Path, datasets: Sequence[dict[str, Any]], known: dict[str, dict[str, Any]],
           args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The slice is chosen once and stored in `slice.jsonl`, so a resumed run reads the same repos."""
    slice_path = data_dir / SLICE_NAME
    meta_path = data_dir / META_NAME
    if slice_path.exists() and not args.reslice:
        by_id = {row["repo_id"]: row for row in datasets}
        selected = [dict(by_id.get(row["repo_id"], {}), **row) for row in read_jsonl(slice_path)]
        order = {"org": 0, "top": 1, "family": 2}
        selected.sort(key=lambda r: (order.get(r["stratum"], 3), -int(r.get("downloads") or 0), r["repo_id"]))
        previous = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        definition = previous.get("slice") or slice_definition(selected, args.top_n, args.target,
                                                               family_total(datasets))
    else:
        selected = select_slice(datasets, known, target=args.target, top_n=args.top_n)
        definition = slice_definition(selected, args.top_n, args.target, family_total(datasets))
        write_jsonl(slice_path, [{"repo_id": r["repo_id"], "stratum": r["stratum"]} for r in selected],
                    ("repo_id", "stratum"))
    definition = dict(definition)
    if args.random and not any(row["stratum"] == "random" for row in selected):
        census = len(selected)
        selected = add_random_stratum(datasets, selected, args.random)
        write_jsonl(slice_path, [{"repo_id": r["repo_id"], "stratum": r["stratum"]} for r in selected],
                    ("repo_id", "stratum"))
        definition.update(
            random_n=len(selected) - census, random_seed=RANDOM_SEED, rest_size=len(datasets) - census,
            random_rule="uniform sample (random.Random(seed).sample over repo ids sorted) of listed "
                        "datasets outside the org/top/family strata",
            strata=dict(sorted(Counter(r["stratum"] for r in selected).items())), size=len(selected))
    definition.pop("max", None)
    if args.max is not None:
        definition["max"] = args.max
    return selected, definition


def _run_refresh(data_dir: Path, workers: int) -> int:
    facts_path = data_dir / FACTS_NAME
    if not facts_path.exists():
        _log(f"error: no {facts_path}; run `robocensus harvest` first")
        return 1
    with make_client() as client:
        result = refresh_features(Hub(client), facts_path, workers=workers, log=_log)
    meta_path = data_dir / META_NAME
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["features_refresh"] = dict(result, finished_at=now)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta["features_refresh"], sort_keys=True))
    return 0


def run(args: argparse.Namespace) -> int:
    data_dir: Path = args.data_dir
    if getattr(args, "refresh_features", False):
        return _run_refresh(data_dir, args.workers)
    datasets_path = data_dir / DATASETS_NAME
    with make_client() as client:
        hub = Hub(client)
        if args.skip_list and datasets_path.exists():
            datasets = read_jsonl(datasets_path)
        else:
            try:
                datasets = list_datasets(hub, args.list_max, log=_log)
            except ListingIncomplete as exc:
                kept = "kept the existing" if datasets_path.exists() else "did not write"
                _log(f"error: {exc}; read {len(exc.rows)} rows, {kept} {datasets_path}")
                return 2
            if not datasets:
                _log("error: the Hub listing returned no datasets")
                return 1
            write_jsonl(datasets_path, datasets)
        facts_path = data_dir / FACTS_NAME
        selected, definition = _slice(data_dir, datasets, load_facts(facts_path), args)
        result = harvest_facts(hub, selected, facts_path, max_items=args.max, workers=args.workers, log=_log)
    meta_path = data_dir / META_NAME
    previous = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    runs = [*previous.get("runs", []), dict(result, finished_at=now)]
    meta = {"listed": len(datasets), "slice": definition, "runs": runs, "harvested_at": now,
            "first_harvest_at": previous.get("first_harvest_at", now)}
    (data_dir / META_NAME).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                                                encoding="utf-8")
    print(json.dumps(meta, sort_keys=True))
    return 0
