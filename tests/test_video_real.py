"""video/real v4: the final cut's EDL, its captions, the captured commands, the transcript parser and the honesty
rules of the real footage.

Fast and offline: no ffmpeg, no Chromium, no network, no files under video/out/ needed.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import re
import sys
from pathlib import Path

import pytest

ATLAS = Path(__file__).resolve().parent.parent
REAL = ATLAS / "video" / "real"
EDL = REAL / "edl.json"
SCRIPT = ATLAS / "docs" / "video-script.md"
FIXTURE = ATLAS / "tests" / "fixtures" / "video" / "nexus-session.jsonl"
TOTAL_S = 248.0
# docs/video-script.md is a private draft: scripts/export_robocensus.sh leaves it out of the public repo.
needs_script = pytest.mark.skipif(not SCRIPT.exists(), reason="docs/video-script.md is not in the public export")
SHOT_IDS = [str(i) for i in range(1, 18)] + ["17b", "18", "19"]

PART3_COMMANDS = {
    "diff": "uv run robocensus diff Whyynnot/stack_block_tower_3_sft_20261213_215139 "
            "cagataydev/so101-tic-tac-toe --offline",
    "fix-plan": "uv run robocensus fix plan Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline",
    "fit-smolvla": "uv run robocensus fit --policy smolvla Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline",
    "fit-pi05": "uv run robocensus fit --policy pi05 235210zx/nero_grab4 --offline",
}
# Secrets, Nexus spend and dashboards never appear anywhere in video/real (code, transcripts, captions, EDL).
# "spend a training run" (shot 15) is about GPU time, not Nexus spend.
FORBIDDEN = [re.compile(p, re.IGNORECASE) for p in (
    r"fireworks_api_key", r"\bsk-[a-z0-9]{6,}", r"dashboard", r"savings", r"\bspend\b(?! a training run)",
    r"ultra-fast", r"total_cost", r"\$\d*\.\d")]
# No speed claims in what is on screen or read aloud: captions, headlines, callouts.
SPEED = re.compile(r"\bfast(er|est)?\b|\binstant(ly)?\b|\bquick(ly)?\b|\d+(\.\d+)?\s?(s|sec|secs|seconds|ms)\b",
                   re.IGNORECASE)
# Never in the parsed transcript, whatever the JSONL holds: no such field, and (fixtures) no such word at all.
PRIVATE = re.compile(r"cost|usd|usage|token|session|uuid|duration|@[\w-]+\.\w|/tmp/|"
                     r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}", re.IGNORECASE)
PRIVATE_FIELD = re.compile(r"cost|usd|usage|token|session|uuid|duration|email", re.IGNORECASE)
# The real answers may say "in this session"; they may not carry ids, costs, usage, emails or /tmp paths.
PRIVATE_VALUE = re.compile(r"session[_ ]?id|uuid|cost_usd|total_cost|\busage\b|\btokens?\b|duration_ms|"
                           r"@[\w-]+\.\w|/tmp/|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}", re.IGNORECASE)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"video_real_{name}", REAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    before, path_before = sys.dont_write_bytecode, list(sys.path)
    sys.dont_write_bytecode = True     # no __pycache__ inside video/real
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
        sys.path[:] = path_before
    return module


def _seconds(t: str) -> float:
    m, s = t.split(":")
    return int(m) * 60 + float(s)


def _edl() -> dict:
    return json.loads(EDL.read_text(encoding="utf-8"))


def _shots() -> list[dict]:
    return _edl()["shots"]


def _js(name: str) -> str:
    return (REAL / name).read_text(encoding="utf-8")


def _produced_clips() -> set[str]:
    """Clip paths the build scripts write, read from the scripts themselves."""
    term = _js("record_terminal.js")
    names = {f"term-{n}.mp4" for n in PART3_COMMANDS if re.search(rf"'?{re.escape(n)}'?: \{{", term)}
    names |= {f"{p}.mp4" for p in re.findall(r"'([a-z0-9-]+)': \{ (?:hub|site):", _js("shoot_pages.js"))}
    names |= set(re.findall(r"'([a-z-]+\.mp4)': \(s\)", _js("record_files.js")))
    names |= set(re.findall(r"'([a-z-]+\.mp4)'", _js("record_session.js")))
    for script, clip in (("record_hub_live.js", "hub-whyynnot-live.mp4"), ("record_cards.js", "mcp-card.mp4")):
        if f"'{clip}'" in _js(script):
            names.add(clip)
    return {f"video/out/real/{n}" for n in names}


def _keys(node) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


def _on_screen_texts() -> list[str]:
    """Every word the video shows or the user reads aloud that this side writes: captions, headlines, callouts."""
    edl = _edl()
    texts = [s["say"] for s in edl["shots"]] + [s["headline"] for s in edl["shots"]]
    texts += [s["fallback"]["headline"] for s in edl["shots"] if "fallback" in s]
    for script in ("record_terminal.js", "record_files.js"):
        texts += re.findall(r"card: '([^']+)'", _js(script))
    return texts


# --- EDL -------------------------------------------------------------------------------------------------------------

def test_edl_has_20_contiguous_shots_totalling_4_08():
    edl = _edl()
    shots = edl["shots"]
    assert [s["n"] for s in shots] == SHOT_IDS
    assert _seconds(shots[0]["t"]) == 0
    for s in shots:
        assert s["len"] > 0 and s["say"].strip() and s["headline"].strip(), s["n"]
        assert s["chapter"] is None or s["chapter"] in edl["chapters"], s["n"]
    for a, b in itertools.pairwise(shots):
        assert abs(_seconds(a["t"]) + a["len"] - _seconds(b["t"])) < 1e-6, (a["n"], b["n"])
    assert _seconds(shots[-1]["t"]) + shots[-1]["len"] == TOTAL_S


def test_every_deck_shot_is_scene_01_to_10_in_order():
    deck = [s for s in _shots() if s.get("deck")]
    assert [s["src"] for s in deck] == [f"video/out/scene-{i:02d}.mp4" for i in range(1, 11)]
    assert [s["deck"] for s in deck] == [f"D{i}" for i in range(1, 11)]


def test_every_real_source_and_fallback_is_written_by_a_build_script():
    produced = _produced_clips()
    for s in _shots():
        if s.get("deck"):
            continue
        assert s["src"] in produced, s["src"]
        if "fallback" in s:
            assert s["fallback"]["src"] in produced, s["fallback"]["src"]
            assert s["fallback"]["headline"].strip()


def test_session_shots_use_the_committed_transcripts():
    sessions = {s["n"]: s for s in _shots() if "session" in s}
    assert set(sessions) == {"7", "17b"}
    for s in sessions.values():
        assert (ATLAS / s["session"]).is_file(), s["session"]
        assert s["session"].startswith("video/real/sessions/")


def test_headlines_are_at_most_eight_words():
    for s in _shots():
        if not s.get("deck"):
            assert len(s["headline"].split()) <= 8, s["headline"]


# --- captions --------------------------------------------------------------------------------------------------------

@needs_script
def test_captions_cover_every_shot_from_cut_to_cut_in_at_most_two_lines():
    captions = _load("captions")
    events = captions.build(require_logs=False)
    shots = _shots()
    assert [e["n"] for e in events] == SHOT_IDS
    for e, s in zip(events, shots, strict=True):
        assert e["start"] == _seconds(s["t"]) and e["end"] == _seconds(s["t"]) + s["len"], s["n"]
        assert 1 <= len(e["lines"]) <= 2 and " ".join(e["lines"]) == e["text"], s["n"]
        assert captions.FONT_MIN <= e["size"] <= captions.FONT_MAX
    assert events[-1]["end"] == TOTAL_S


@needs_script
def test_captions_are_the_script_say_column_word_for_word():
    captions = _load("captions")
    says = captions.script_says(SCRIPT.read_text(encoding="utf-8"))
    for e in captions.build(require_logs=False):
        assert e["text"] == says[e["n"]][2], e["n"]


@needs_script
def test_caption_numbers_match_the_data_files():
    captions = _load("captions")
    edl = _edl()
    events = {e["n"]: e["text"] for e in captions.build(require_logs=False)}
    checked = 0
    for s in edl["shots"]:
        for name in captions.PLACEHOLDER.findall(s["say"]):
            spec = edl["values"][name]
            if "file" not in spec:
                continue
            data = json.loads((ATLAS / spec["file"]).read_text(encoding="utf-8"))
            for key in spec["path"].split("."):
                data = data[key]
            shown = f"{data:,}" if isinstance(data, int) else str(data)
            assert shown in events[s["n"]], (s["n"], name, shown)
            checked += 1
    assert checked >= 6


@needs_script
def test_caption_files_are_written_one_event_per_shot(tmp_path):
    captions = _load("captions")
    events = captions.build(require_logs=False)
    captions.write_srt(events, tmp_path / "c.srt")
    captions.write_ass(events, tmp_path / "c.ass")
    srt = (tmp_path / "c.srt").read_text(encoding="utf-8")
    assert len(re.findall(r"^\d\d:\d\d:\d\d,\d{3} --> ", srt, re.MULTILINE)) == len(SHOT_IDS)
    ass = (tmp_path / "c.ass").read_text(encoding="utf-8")
    style = next(ln for ln in ass.splitlines() if ln.startswith("Style: Caption,"))
    fields = style.split(",")
    assert fields[1].startswith("Inter") and fields[15] == "4" and fields[18] == "2"   # boxed band, bottom centre
    assert int(fields[21]) + 2 * captions.FONT_MAX * 1.25 <= 150                       # inside the bottom 150 px
    dialogues = [ln for ln in ass.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogues) == len(SHOT_IDS)
    assert dialogues[-1].split(",")[2] == "0:04:08.00"


def test_no_speed_claims_on_screen():
    for text in _on_screen_texts():
        assert not SPEED.search(text), text


# --- assembly --------------------------------------------------------------------------------------------------------

def test_assemble_stops_clearly_when_a_deck_scene_is_missing():
    assemble = _load("assemble")
    edl = {"shots": [{"n": "1", "t": "0:00", "len": TOTAL_S, "src": "video/out/scene-99.mp4", "deck": "D1",
                      "headline": "x"}]}
    with pytest.raises(SystemExit, match=r"scene-99\.mp4 is missing; render the deck first"):
        assemble.resolve(edl, draft=False)


def test_crossfades_are_centred_on_every_cut():
    assemble = _load("assemble")
    plan, t = [], 0.0
    for s in _shots():
        plan.append({"start": t, "length": float(s["len"]), "dur": float(s["len"])})
        t += s["len"]
    graph = assemble.filtergraph(plan, 30, 8, Path("/x/captions.ass"))
    offsets = [float(x) for x in re.findall(r"xfade=transition=fade:duration=[\d.]+:offset=([\d.]+)", graph)]
    assert len(offsets) == len(SHOT_IDS) - 1
    half = 8 / 30 / 2
    assert all(abs(o + half - p["start"]) < 1e-3 for o, p in zip(offsets, plan[1:], strict=True))
    assert "ass=filename=/x/captions.ass" in graph


# --- captured commands -----------------------------------------------------------------------------------------------

def test_capture_runs_the_four_part3_commands_verbatim():
    shots = _load("capture").TERMINAL_SHOTS
    for name, cmd in PART3_COMMANDS.items():
        where, _profile, cmds = shots[name]
        assert where == "clone"
        assert cmds == [cmd]


def test_validate_shot_never_runs_in_a_committed_tree():
    where, _profile, cmds = _load("capture").TERMINAL_SHOTS["validate"]
    assert where == "copy"
    assert all(c.startswith("uv run robocensus ") for c in cmds)


# --- transcripts -----------------------------------------------------------------------------------------------------

def test_parser_drops_cost_usage_tokens_ids_durations_and_emails():
    out = _load("session").parse(FIXTURE.read_text(encoding="utf-8"))
    raw = FIXTURE.read_text(encoding="utf-8")
    assert all(word in raw for word in ("total_cost_usd", "usage", "session_id", "duration_ms", "@"))  # fixture has them
    shown = json.dumps(out, ensure_ascii=False)
    assert not PRIVATE.search(shown), PRIVATE.search(shown)
    assert not any(PRIVATE_FIELD.search(k) for k in _keys(out)), _keys(out)
    assert out["requested_model"] == "fixture-model-auto" and out["served_models"] == ["fixture-model-auto"]
    tools = [e for e in out["events"] if e["kind"] == "tool"]
    assert [t["name"] for t in tools] == ["census_diff"]
    results = [r for e in out["events"] if e["kind"] == "result" for r in e["lines"]]
    assert any("FIXABLE" in r.get("hl", []) for r in results)
    assert out["events"][0]["kind"] == "prompt" and out["events"][-1]["kind"] == "answer"


def test_parser_keeps_denied_calls_and_shows_tmp_paths_relative():
    rows = [
        {"type": "system", "subtype": "init", "model": "auto", "session_id": "abc"},
        {"type": "user", "content": "Label batch-1."},
        {"type": "assistant", "model": "served-model", "content": [
            {"type": "tool_use", "id": "t1", "name": "mcp__robocensus__census_record", "input": {"repo_id": "a/b"}},
            {"type": "tool_use", "id": "t2", "name": "Write",
             "input": {"file_path": "/tmp/run-x7/answers/batch-1.json", "content": '{"verdict": "FIXABLE"}'}}]},
        {"type": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "is_error": True,
             "content": "Claude requested permissions to use mcp__robocensus__census_record, but you haven't granted it"},
            {"type": "tool_result", "tool_use_id": "t2", "content": "File created at /tmp/run-x7/answers/batch-1.json"}]},
        {"type": "result", "content": "Wrote /tmp/run-x7/answers/batch-1.json: FIXABLE.",
         "usage": {"output_tokens": 9}, "duration_ms": 10, "uuid": "0b7c2f1e-1111-4222-8333-944455556666"},
    ]
    out = _load("session").parse("\n".join(json.dumps(r) for r in rows))
    shown = json.dumps(out, ensure_ascii=False)
    assert not PRIVATE.search(shown), PRIVATE.search(shown)
    tools = {e["name"]: e for e in out["events"] if e["kind"] == "tool"}
    assert tools["census_record"].get("denied") is True
    assert "answers/batch-1.json" in tools["Write"]["args"]
    assert out["requested_model"] == "auto" and out["served_models"] == ["served-model"]


@pytest.mark.parametrize(("name", "answer"), [("nexus-label.jsonl", r"^Wrote"), ("nexus-mcp.jsonl", r"^Merge")])
def test_real_transcripts_parse_without_private_fields(name, answer):
    path = REAL / "sessions" / name
    raw = path.read_text(encoding="utf-8")
    out = _load("session").parse(raw, {"answer": answer})
    shown = json.dumps(out, ensure_ascii=False)
    assert not any(PRIVATE_FIELD.search(k) for k in _keys(out)), _keys(out)
    assert not PRIVATE_VALUE.search(shown), PRIVATE_VALUE.search(shown)
    served = {json.loads(ln).get("model") for ln in raw.splitlines()
              if ln.strip() and json.loads(ln).get("type") == "assistant"}
    assert out["served_models"] and set(out["served_models"]) <= served     # the badge comes from the file
    assert out["events"][-1]["kind"] == "answer"
    assert "nexus claude -p" not in shown


# --- honesty ---------------------------------------------------------------------------------------------------------

def test_no_forbidden_strings_in_video_real():
    for path in sorted(p for p in REAL.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN:
            hit = pattern.search(text)
            assert not hit, f"{path.relative_to(ATLAS)} contains {hit.group(0)!r}"


def test_readme_describes_the_v4_cut():
    text = (REAL / "README.md").read_text(encoding="utf-8")
    for phrase in ("v4-captioned.mp4", "python3 video/real/assemble.py", "--draft", "fallback", "mux_voice.py",
                   "same bytes, same timing"):
        assert phrase in text, phrase
