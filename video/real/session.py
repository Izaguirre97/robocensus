#!/usr/bin/env python3
"""Parse a Claude Code stream-json transcript (JSONL) into the few events the video shows.

    python3 video/real/session.py video/real/sessions/nexus-mcp.jsonl [--opts '{"key": "...", ...}']  -> JSON

The sessions ran Claude Code with the configuration `nexus claude` sets up (Fireworks Nexus, model `auto`).
Whitelist only: the requested and served models, the user prompt (if the file has one), each tool call (name and
short arguments; denied calls are kept and marked), each tool result trimmed to its key lines, and the final answer
trimmed to its key lines. Everything else is dropped: cost, usage, token counts, session and message ids, durations,
emails. Text is never reworded; it is only cut, with "…" where lines are left out. Paths under /tmp/<dir>/ are shown
relative to that folder.

opts (all optional, regular expressions): key (result lines to keep), anchor (a line that opens a block: keep it and
the key lines in the next `window` lines), answer (answer lines to keep), highlight (substrings to mark).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ELLIPSIS = "…"
MAX_LINE = 100           # characters per shown result line; longer lines are cut with "…"
MAX_RESULT_LINES = 5     # lines kept per tool result
MAX_ARG = 40             # characters per shown argument value
HIDDEN_ARGS = {"content", "description"}   # long or redundant tool arguments (Write content is shown as a result)
DEFAULT_KEY = r"FIXABLE|verdict|rename|->|→|fine_tune|empty slot|WARN"
DEFAULT_HIGHLIGHT = r"FIXABLE|fine_tune_only|empty slot \w+"
DENIED = re.compile(r"requested permissions to use (\S+?),|requires approval")
TMP_DIR = re.compile(r"/tmp/[^/\s`'\"]+/")
# never on screen, whatever the transcript holds
PRIVATE = re.compile(r"cost|usd\b|usage|tokens?\b|session[_ ]?id|duration|\b[\w.+-]+@[\w-]+\.[\w.]+"
                     r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-", re.IGNORECASE)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + ELLIPSIS


def _public(text: str) -> str:
    """Relative /tmp paths, and every line that mentions a private field (cost, usage, tokens, ids, emails) dropped."""
    text = TMP_DIR.sub("", text)
    return "\n".join(line for line in text.splitlines() if not PRIVATE.search(line)).strip()


def _tool_name(name: str) -> str:
    return name.rsplit("__", 1)[-1] if name.startswith("mcp__") else name


def _args(arguments: Any) -> str:
    if not isinstance(arguments, dict):
        return ""
    parts = []
    for key, value in arguments.items():
        if key in HIDDEN_ARGS or PRIVATE.search(str(key)):
            continue
        shown = value if isinstance(value, str) else json.dumps(value)
        shown = _public(" ".join(shown.split()))
        if shown:
            parts.append(f"{key}={_clip(shown, MAX_ARG)}")
    return ", ".join(parts)


def _text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _result_text(content: Any) -> str:
    """A tool result as text. JSON results are pretty-printed one key per line, so key lines can be picked."""
    text = _text_blocks(content)
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return text
    return json.dumps(data, indent=1, ensure_ascii=False)


def _marks(text: str, highlight: re.Pattern[str]) -> list[str]:
    return sorted({m.group(0) for m in highlight.finditer(text)}, key=len, reverse=True)


def trim_lines(text: str, opts: dict[str, Any], key: str = "key", limit: int = MAX_RESULT_LINES,
               width: int | None = MAX_LINE) -> list[dict[str, Any]]:
    """Key lines of a text, in their order, with "…" rows for what is left out. Empty if no line is a key line."""
    pattern = re.compile(opts.get(key) or DEFAULT_KEY, re.IGNORECASE)
    highlight = re.compile(opts.get("highlight") or DEFAULT_HIGHLIGHT, re.IGNORECASE)
    lines = [ln.rstrip() for ln in _public(text).splitlines() if ln.strip()]
    keep = [i for i, ln in enumerate(lines) if pattern.search(ln)]
    anchor = opts.get("anchor")
    if anchor and key == "key":
        starts = [i for i, ln in enumerate(lines) if re.search(anchor, ln)]
        if starts:
            a = starts[0]
            window = int(opts.get("window", 4))
            keep = [i for i in range(a, min(len(lines), a + window + 1)) if i == a or pattern.search(lines[i])]
    keep = keep[:limit]
    rows: list[dict[str, Any]] = []
    last = -1
    for i in keep:
        if i > last + 1:
            rows.append({"text": ELLIPSIS, "gap": True})
        shown = _clip(lines[i], width) if width else lines[i]
        rows.append({"text": shown, "hl": _marks(shown, highlight)})
        last = i
    if rows and last < len(lines) - 1:
        rows.append({"text": ELLIPSIS, "gap": True})
    return rows


def _content(item: dict[str, Any]) -> Any:
    message = item.get("message")
    if isinstance(message, dict) and "content" in message:
        return message["content"]
    return item.get("content")


def _model(item: dict[str, Any]) -> str | None:
    message = item.get("message")
    model = message.get("model") if isinstance(message, dict) else None
    model = model or item.get("model")
    return model if isinstance(model, str) and model and not PRIVATE.search(model) else None


def parse(jsonl: str, opts: dict[str, Any] | None = None) -> dict[str, Any]:
    opts = opts or {}
    requested: str | None = None
    served: list[str] = []
    events: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []    # tool calls waiting for their result, in call order
    answer: str | None = None
    for raw in jsonl.splitlines():
        if not raw.strip():
            continue
        item = json.loads(raw)
        kind, content = item.get("type"), _content(item)
        if kind == "system":
            if item.get("subtype") == "init" and _model(item):
                requested = requested or _model(item)
        elif kind == "assistant":
            model = _model(item)
            if model and model not in served:
                served.append(model)
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_use":
                    tool = {"kind": "tool", "name": _tool_name(str(block.get("name", ""))), "args": _args(block.get("input"))}
                    events.append(tool)
                    pending.append(tool)
                    written = (block.get("input") or {}).get("content")
                    if isinstance(written, str):     # what a Write call put in the file: real text, trimmed
                        rows = trim_lines(_result_text(written), opts)
                        if rows:
                            events.append({"kind": "result", "lines": rows})
                elif block.get("type") == "text" and _public(block.get("text", "")):
                    answer = block["text"]
        elif kind == "user":
            blocks = content if isinstance(content, list) else []
            results = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
            if not results:
                text = _public(_text_blocks(content))
                if text and not any(e["kind"] == "prompt" for e in events):
                    events.insert(0, {"kind": "prompt", "text": text})
            for block in results:
                tool = pending.pop(0) if pending else None
                text = _text_blocks(block.get("content"))
                if block.get("is_error") and DENIED.search(text or ""):
                    if tool:
                        tool["denied"] = True
                    continue
                rows = trim_lines(_result_text(block.get("content")), opts)
                if rows and tool:
                    events.insert(events.index(tool) + 1, {"kind": "result", "lines": rows})
        elif kind == "result":
            text = item.get("result") if isinstance(item.get("result"), str) else content
            if isinstance(text, str) and text.strip():
                answer = text
    events = _merge_repeats(events)
    if answer:
        rows = trim_lines(answer.replace("**", "").replace("`", ""), opts, key="answer", limit=4, width=None)
        if rows:
            events.append({"kind": "answer", "text": "\n".join(r["text"] for r in rows if not r.get("gap")),
                           "hl": sorted({h for r in rows for h in r.get("hl", [])}, key=len, reverse=True)})
    return {"requested_model": requested, "served_models": served, "events": events}


def _merge_repeats(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consecutive calls of the same tool with the same outcome and no shown result become one chip (×n)."""
    out: list[dict[str, Any]] = []
    for e in events:
        prev = out[-1] if out else None
        if (prev and e["kind"] == "tool" and prev["kind"] == "tool" and prev["name"] == e["name"]
                and bool(prev.get("denied")) == bool(e.get("denied"))):
            prev["count"] = prev.get("count", 1) + 1
            continue
        out.append(dict(e))
    return out


def main(argv: list[str]) -> int:
    opts: dict[str, Any] = {}
    if "--opts" in argv:
        i = argv.index("--opts")
        opts = json.loads(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 1:
        sys.exit("usage: session.py <transcript.jsonl> [--opts JSON]")
    print(json.dumps(parse(Path(argv[0]).read_text(encoding="utf-8"), opts), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
