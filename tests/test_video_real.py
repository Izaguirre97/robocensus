"""video/real: the rough-cut EDL, the captured commands, and the honesty rules of the real footage.

Fast and offline: no ffmpeg, no Chromium, no network.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import re
import sys
from pathlib import Path

ATLAS = Path(__file__).resolve().parent.parent
REAL = ATLAS / "video" / "real"
EDL = REAL / "edl.json"
MAX_TOTAL_S = 240.0

PART3_COMMANDS = {
    "diff": "uv run robocensus diff Whyynnot/stack_block_tower_3_sft_20261213_215139 "
            "cagataydev/so101-tic-tac-toe --offline",
    "fix-plan": "uv run robocensus fix plan Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline",
    "fit-smolvla": "uv run robocensus fit --policy smolvla Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline",
    "fit-pi05": "uv run robocensus fit --policy pi05 235210zx/nero_grab4 --offline",
}
FORBIDDEN = ("fireworks_api_key", "FIREWORKS_API_KEY=", "sk-", "dashboard", "savings", "spend", "ultra-fast")


def _load_capture():
    spec = importlib.util.spec_from_file_location("video_real_capture", REAL / "capture.py")
    module = importlib.util.module_from_spec(spec)
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True     # no __pycache__ inside video/real
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


def _seconds(t: str) -> float:
    m, s = t.split(":")
    return int(m) * 60 + float(s)


def _shots() -> list[dict]:
    return json.loads(EDL.read_text(encoding="utf-8"))["shots"]


def _length(shot: dict) -> float:
    out = shot["end_nominal"] if shot["out"] == "end" else shot["out"]
    return float(out) - float(shot["in"])


def _produced_clips() -> set[str]:
    """Clip paths the build scripts write, read from the scripts themselves."""
    capture = _load_capture()
    names = {f"video/out/real/term-{n}.mp4" for n in capture.TERMINAL_SHOTS}
    pages = re.findall(r"'([a-z0-9-]+)': \{ (?:hub|site):", (REAL / "shoot_pages.js").read_text(encoding="utf-8"))
    names |= {f"video/out/real/{p}.mp4" for p in pages}
    for script, clip in (("record_files.js", "nexus-files.mp4"), ("record_hub_live.js", "hub-whyynnot-live.mp4")):
        if clip in (REAL / script).read_text(encoding="utf-8"):
            names.add(f"video/out/real/{clip}")
    slates = re.findall(r'"(slate-[a-z0-9-]+\.mp4)"', (REAL / "assemble.py").read_text(encoding="utf-8"))
    names |= {f"video/out/real/{s}" for s in slates}
    return names


def test_edl_parses_and_fits_in_four_minutes():
    shots = _shots()
    assert shots, "empty EDL"
    for s in shots:
        assert {"t", "src", "in", "out", "say_cue"} <= set(s), s
        assert s["say_cue"].strip()
        assert _length(s) > 0, s
    total = _seconds(shots[-1]["t"]) + _length(shots[-1])
    assert total <= MAX_TOTAL_S, f"rough cut is {total} s"


def test_shots_are_contiguous_and_ordered():
    shots = _shots()
    assert _seconds(shots[0]["t"]) == 0
    for a, b in itertools.pairwise(shots):
        assert _seconds(b["t"]) > _seconds(a["t"])
        assert abs(_seconds(a["t"]) + _length(a) - _seconds(b["t"])) < 1e-6, (a["t"], b["t"])


def test_every_source_is_a_deck_scene_a_real_clip_or_a_user_file():
    produced = _produced_clips()
    deck = re.compile(r"^video/out/scene-0[1-9]\.mp4$")
    for s in _shots():
        assert deck.match(s["src"]) or s["src"] in produced, s["src"]
        if "user" in s:
            assert s["user"].startswith("video/in/"), s["user"]


def test_capture_runs_the_four_part3_commands_verbatim():
    shots = _load_capture().TERMINAL_SHOTS
    for name, cmd in PART3_COMMANDS.items():
        where, _profile, cmds = shots[name]
        assert where == "clone"
        assert cmds == [cmd]


def test_validate_shot_never_runs_in_a_committed_tree():
    where, _profile, cmds = _load_capture().TERMINAL_SHOTS["validate"]
    assert where == "copy"
    assert all(c.startswith("uv run robocensus ") for c in cmds)


def test_no_forbidden_strings_in_video_real():
    for path in sorted(p for p in REAL.rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for word in FORBIDDEN:
            assert word.lower() not in text, f"{path.relative_to(ATLAS)} contains {word!r}"


def test_readme_says_the_live_demo_is_recorded_by_the_user():
    text = (REAL / "README.md").read_text(encoding="utf-8")
    assert "live demo in the submission should be recorded by you" in text
    assert "B-roll" in text and "fallback" in text
