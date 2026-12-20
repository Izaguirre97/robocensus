"""mux_voice.py: places the user's own recorded lines at their shots."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "video" / "real" / "mux_voice.py"

spec = importlib.util.spec_from_file_location("mux_voice", SCRIPT)
mux = importlib.util.module_from_spec(spec)
sys.modules["mux_voice"] = mux  # dataclasses look the module up by name
spec.loader.exec_module(mux)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not installed")

SHOTS = [("1", 0.0, 6.0), ("2", 6.0, 24.0), ("3", 24.0, 40.0)]


def _tone(path: Path, bursts: str, seconds: float) -> None:
    """A test tone (not a voice) that is on during `bursts`."""
    expr = f"if({bursts},0.5*sin(2*PI*440*t),0)"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"aevalsrc='{expr}':d={seconds}:s=48000", str(path)], check=True)


def test_spoken_shots_reads_every_shot_with_a_line():
    edl = json.loads(mux.EDL.read_text())
    shots = mux.spoken_shots(edl)
    assert len(shots) == sum(1 for s in edl["shots"] if s.get("say"))
    starts = [s for _n, s, _e in shots]
    assert starts == sorted(starts)


def test_plan_per_line_when_counts_match():
    spans = [(1.0, 3.0), (5.0, 9.0), (12.0, 15.0)]
    mode, placements = mux.plan(spans, SHOTS)
    assert mode == "per-line"
    assert [p.dst_start for p in placements] == [0.3, 6.3, 24.3]
    assert [p.shot for p in placements] == ["1", "2", "3"]


def test_plan_offset_keeps_own_timing_when_counts_differ():
    spans = [(2.0, 4.0), (8.5, 12.0)]
    mode, placements = mux.plan(spans, SHOTS)
    assert mode == "offset"
    assert placements[0].dst_start == pytest.approx(0.3)
    assert placements[1].dst_start == pytest.approx(6.8)
    assert placements[1].shot == "2"


def test_per_line_refuses_a_count_mismatch():
    with pytest.raises(SystemExit):
        mux.plan([(0.0, 1.0)], SHOTS, mode="per-line")


def test_overruns_flags_a_line_longer_than_its_shot():
    _mode, placements = mux.plan([(0.0, 9.0), (10.0, 12.0), (13.0, 14.0)], SHOTS)
    notes = mux.overruns(placements, SHOTS)
    assert len(notes) == 1 and notes[0].startswith("shot 1:")


@needs_ffmpeg
def test_speech_spans_finds_each_burst(tmp_path):
    wav = tmp_path / "tone.wav"
    _tone(wav, "between(t,0.5,1.5)+between(t,2.5,3.2)", 4)
    spans = mux.speech_spans(wav, noise_db=-35, min_gap=0.5)
    assert len(spans) == 2
    assert spans[0][0] == pytest.approx(0.5, abs=0.1)
    assert spans[1][0] == pytest.approx(2.5, abs=0.1)


@needs_ffmpeg
def test_mix_writes_video_with_audio(tmp_path):
    wav = tmp_path / "tone.wav"
    _tone(wav, "between(t,0.2,0.8)", 2)
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=64x64:d=3", "-c:v", "libx264", str(video)], check=True)
    out = tmp_path / "out.mp4"
    placements = [mux.Placement("1", 0.2, 0.8, 1.0)]
    mux.mix(wav, placements, video, out)
    streams = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
         "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout
    assert "video" in streams and "audio" in streams
    assert mux.duration(out) == pytest.approx(3.0, abs=0.2)
