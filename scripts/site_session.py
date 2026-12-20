"""Write `site/data/nexus-mcp-session.json`: the recorded MCP session the explorer shows under "Use it from a
coding agent".

The session is a real Claude Code transcript (`video/real/sessions/nexus-mcp.jsonl`), run with the configuration
`nexus claude` sets up (Fireworks Nexus, model `auto`), calling the RoboCensus MCP tools. It is parsed by the
video's parser (`video/real/session.py`), which keeps a whitelist only: the requested and served models, each tool
call (name and short arguments; calls denied by `--allowedTools` are kept and marked), each result trimmed to its key
lines and the final answer trimmed to its key lines. Cost, usage, token counts, ids, durations and emails are never
kept. Text is only cut, never reworded. The labeling session (`nexus-label.jsonl`) gets one line: its source and
the models read from it.

Usage: python scripts/site_session.py [--check]   (--check exits 1 if the committed file is stale)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PARSER = ROOT / "video" / "real" / "session.py"
MCP_SESSION = "video/real/sessions/nexus-mcp.jsonl"
LABEL_SESSION = "video/real/sessions/nexus-label.jsonl"
OUT = ROOT / "site" / "data" / "nexus-mcp-session.json"
SCHEMA = "robocensus.site.session/v1"
# The transcript does not store the prompt. This is the one documented for the recording (docs/video-script.md,
# shot 17b); the page says it is not in the transcript file.
PROMPT = ("Will Whyynnot/stack_block_tower_3_sft_20261213_215139 merge with cagataydev/so101-tic-tac-toe, "
          "and can I fine-tune SmolVLA on it? Use the robocensus tools.")
# Key lines (regular expressions, see video/real/session.py): census_diff's verdict and camera rename, census_fit's
# verdict, headline, empty-camera fix and rename map; the answer's three conclusions, caveat included.
OPTS = {
    "key": r'"verdict"|"from"|"to"|"headline"|"fix": "--policy|"observation\.images\.\w+": "observation',
    "answer": r"^(Merge|SmolVLA fine-tune|Caveats)",
    "highlight": r"fixable|fine_tune_only|observation\.images\.(head|top|camera\d)|--policy\.empty_cameras=1",
}
# Never in the output, whatever the transcripts hold (the parser already drops these; this is a second check).
PRIVATE = re.compile(r"cost|usage|token|session_id|uuid|duration|email|/home/|/tmp/", re.IGNORECASE)


def _parser() -> ModuleType:
    spec = importlib.util.spec_from_file_location("video_session", PARSER)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load the transcript parser: {PARSER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _event(e: dict[str, Any]) -> dict[str, Any]:
    """One parsed event as the page shows it: result lines without their JSON indentation."""
    if e["kind"] != "result":
        return e
    lines = [{"gap": True} if row.get("gap") else {"text": row["text"].strip(), "hl": row.get("hl", [])}
             for row in e["lines"]]
    return {"kind": "result", "lines": lines}


def private_hits(payload: Any) -> list[str]:
    """Every key or string value of the payload that matches a private field pattern."""
    hits: list[str] = []
    if isinstance(payload, dict):
        for k, v in payload.items():
            if PRIVATE.search(str(k)):
                hits.append(str(k))
            hits.extend(private_hits(v))
    elif isinstance(payload, list):
        for v in payload:
            hits.extend(private_hits(v))
    elif isinstance(payload, str) and PRIVATE.search(payload):
        hits.append(payload)
    return hits


def build(root: Path = ROOT) -> dict[str, Any]:
    parser = _parser()
    mcp = parser.parse((root / MCP_SESSION).read_text(encoding="utf-8"), OPTS)
    label = parser.parse((root / LABEL_SESSION).read_text(encoding="utf-8"))
    payload = {
        "schema": SCHEMA,
        "source": MCP_SESSION,
        "client": "Claude Code",
        "via": "Fireworks Nexus",
        "requested_model": mcp["requested_model"],
        "served_models": mcp["served_models"],
        "prompt": {"text": PROMPT, "in_transcript": any(e["kind"] == "prompt" for e in mcp["events"])},
        "events": [_event(e) for e in mcp["events"] if e["kind"] != "prompt"],
        "denied_label": "denied by --allowedTools",
        "label_session": {"source": LABEL_SESSION, "requested_model": label["requested_model"],
                          "served_models": label["served_models"]},
    }
    hits = private_hits(payload)
    if hits:
        raise SystemExit(f"private fields in the session output: {hits[:3]}")
    return payload


def render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the committed file is stale")
    args = ap.parse_args(argv)
    text = render(build())
    if args.check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print(f"stale: {OUT.relative_to(ROOT)} (run python scripts/site_session.py)")
            return 1
        print(f"ok: {OUT.relative_to(ROOT)}")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
