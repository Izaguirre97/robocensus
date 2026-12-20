"""LLM client: SSE streaming, served model, telemetry, cassettes, cap, retries, key hygiene. No network."""
from __future__ import annotations

import json

import httpx
import pytest
from conftest import FakeEndpoint

from robocensus.llm import (
    CallCapReached,
    LlmClient,
    LlmError,
    LlmOff,
    parse_json_object,
    request_hash,
    tokens_per_second,
)

MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
SECRET = "fw-test-secret-not-real-123"


def ok(text: str = '{"a": 1}', headers: dict[str, str] | None = None):
    return lambda body: (200, text, headers or {})


def client(tmp_path, endpoint, **kw):
    kw.setdefault("env", {"FIREWORKS_API_KEY": SECRET})
    kw.setdefault("sleep", lambda s: None)
    return LlmClient(mode=kw.pop("mode", "live"), cassette_dir=tmp_path / "cassettes",
                     transport=endpoint.transport, **kw)


def test_streaming_text_served_model_and_telemetry(tmp_path):
    ep = FakeEndpoint(ok('{"answer": "streamed in pieces"}'))
    res = client(tmp_path, ep).chat(MSGS)
    assert res.text == '{"answer": "streamed in pieces"}'
    rec = res.record
    assert rec.served_model == "fake-served-model"
    assert rec.output_tokens == 42 and rec.tokens_estimated is False
    assert rec.ttft_s is not None and rec.total_s >= rec.ttft_s
    assert rec.source == "live"
    body = ep.bodies[0]
    assert body["model"] == "auto" and body["stream"] is True and body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert str(ep.requests[0].url) == "https://api.fireworks.ai/inference/v1/chat/completions"


def test_served_model_header_when_sse_echoes_router(tmp_path):
    ep = FakeEndpoint(ok(headers={"x-firerouter-served-model": "fake-header-model"}), model="auto")
    assert client(tmp_path, ep).chat(MSGS).record.served_model == "fake-header-model"


def test_key_in_header_only_and_placeholder_without_key(tmp_path):
    ep = FakeEndpoint(ok())
    c = client(tmp_path, ep)
    c.chat(MSGS)
    assert ep.requests[0].headers["authorization"] == f"Bearer {SECRET}"
    assert SECRET not in repr(c)
    for path in (tmp_path / "cassettes").iterdir():
        assert SECRET not in path.read_text()
    ep2 = FakeEndpoint(ok())
    client(tmp_path / "b", ep2, env={}).chat(MSGS)
    assert ep2.requests[0].headers["authorization"] == "Bearer placeholder"


def test_cassette_record_then_replay_without_network(tmp_path):
    ep = FakeEndpoint(ok('{"x": 2}'))
    live = client(tmp_path, ep).chat(MSGS)
    path = tmp_path / "cassettes" / f"{request_hash('auto', MSGS)}.json"
    assert path.exists()

    def boom(request):
        raise AssertionError("replay must not touch the network")

    replay = LlmClient(mode="replay", cassette_dir=tmp_path / "cassettes", transport=httpx.MockTransport(boom))
    res = replay.chat(MSGS)
    assert res.text == live.text
    assert res.record.source == "replay" and res.record.served_model == "fake-served-model"
    assert replay.live_calls == 0


def test_replay_missing_cassette_is_an_error(tmp_path):
    with pytest.raises(LlmError, match="no cassette"):
        LlmClient(mode="replay", cassette_dir=tmp_path).chat(MSGS)


def test_off_mode_raises(tmp_path):
    with pytest.raises(LlmOff):
        LlmClient(mode="off", cassette_dir=tmp_path).chat(MSGS)


def test_hard_call_cap(tmp_path):
    ep = FakeEndpoint(ok())
    c = client(tmp_path, ep, max_calls=2)
    c.chat(MSGS)
    c.chat([{"role": "user", "content": "other"}])
    with pytest.raises(CallCapReached):
        c.chat([{"role": "user", "content": "third"}])
    assert len(ep.requests) == 2


def test_retry_on_429_and_5xx_with_backoff(tmp_path):
    statuses = iter([429, 503, 200])
    waits: list[float] = []
    ep = FakeEndpoint(lambda body: (next(statuses), '{"ok": true}', {"retry-after": "2"}))
    c = client(tmp_path, ep, sleep=waits.append)
    assert c.chat(MSGS).text == '{"ok": true}'
    assert len(ep.requests) == 3 and waits == [2.0, 2.0]
    assert c.live_calls == 1


def test_gives_up_after_three_retries(tmp_path):
    waits: list[float] = []
    ep = FakeEndpoint(lambda body: (500, "err", {}))
    with pytest.raises(LlmError, match="after 3 retries"):
        client(tmp_path, ep, sleep=waits.append).chat(MSGS)
    assert len(ep.requests) == 4 and waits == [1.0, 2.0, 4.0]


def test_error_text_never_contains_key(tmp_path):
    ep = FakeEndpoint(lambda body: (401, SECRET, {}))
    with pytest.raises(LlmError) as info:
        client(tmp_path, ep).chat(MSGS)
    assert SECRET not in str(info.value)


def test_json_mode_rejected_falls_back_to_plain(tmp_path):
    def answer(body):
        if "response_format" in body:
            return 400, "response_format not supported", {}
        return 200, 'Sure! {"k": "v"} done', {}

    ep = FakeEndpoint(answer)
    c = client(tmp_path, ep)
    res = c.chat(MSGS)
    assert parse_json_object(res.text) == {"k": "v"}
    c.chat([{"role": "user", "content": "again"}])
    assert "response_format" not in ep.bodies[-1]


def test_chat_many_runs_concurrently_and_keeps_order(tmp_path):
    ep = FakeEndpoint(lambda body: (200, json.dumps({"echo": body["messages"][0]["content"]}), {}))
    c = client(tmp_path, ep, concurrency=4)
    out = c.chat_many([[{"role": "user", "content": str(i)}] for i in range(10)])
    assert [parse_json_object(r.text)["echo"] for r in out] == [str(i) for i in range(10)]
    assert c.summary()["live_calls"] == 10


def test_parse_json_object_variants():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('text {"b": [1, {"c": 2}]} trailing {"d": 3}') == {"b": [1, {"c": 2}]}
    with pytest.raises(LlmError):
        parse_json_object("no json here")


def test_tokens_per_second():
    assert tokens_per_second(100, 2.0, 1.0) == 100.0
    assert tokens_per_second(0, 1.0, 0.5) is None


def test_rejects_non_router_model_and_plain_http(tmp_path):
    with pytest.raises(LlmError):
        LlmClient(mode="live", cassette_dir=tmp_path, model="some-model")
    with pytest.raises(LlmError):
        LlmClient(mode="live", cassette_dir=tmp_path, url="http://example.com/v1")
    with pytest.raises(LlmError):
        LlmClient(mode="live", cassette_dir=tmp_path, url="http://localhost.evil.com/v1")
