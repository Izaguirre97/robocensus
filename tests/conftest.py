"""Shared fakes: an OpenAI-compatible SSE endpoint on httpx.MockTransport. No network."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def sse_body(text: str, *, model: str = "fake-served-model", usage: dict[str, Any] | None = None,
             chunk: int = 7) -> bytes:
    events = []
    for i in range(0, len(text), chunk):
        events.append({"model": model, "choices": [{"delta": {"content": text[i:i + chunk]}}]})
    events.append({"model": model, "choices": [], "usage": usage or {"completion_tokens": 42}})
    lines = [f"data: {json.dumps(e)}\n\n" for e in events] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


class FakeEndpoint:
    """Records requests; `answer(body) -> (status, text, headers)` decides each response."""

    def __init__(self, answer: Callable[[dict[str, Any]], tuple[int, str, dict[str, str]]],
                 model: str = "fake-served-model") -> None:
        self.answer, self.model = answer, model
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        self.bodies.append(body)
        status, text, headers = self.answer(body)
        if status != 200:
            return httpx.Response(status, headers=headers, content=text.encode())
        return httpx.Response(200, headers={"content-type": "text/event-stream", **headers},
                              content=sse_body(text, model=self.model))

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


@pytest.fixture
def fake_facts_path() -> Path:
    return FIXTURES / "fake-facts.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
