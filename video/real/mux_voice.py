#!/usr/bin/env python3
"""Lay the user's own recorded voice under the captioned video.

The rules forbid generated voices, so the voice is always a real recording by
the user. This script only cleans it (high-pass, light denoise, loudness) and
places each spoken line at the start of its shot, read from ``edl.json``.

    python3 video/real/mux_voice.py video/in/voice.m4a            # plan + mix
    python3 video/real/mux_voice.py video/in/voice.m4a --dry-run  # plan only
    python3 video/real/mux_voice.py video/in/voice.m4a --drop 4,9 # skip retakes

Modes: ``auto`` places line i at shot i when the number of spoken lines equals
the number of shots with a "say" line; otherwise it keeps the recording's own
timing and only shifts it so the first line starts with the first shot.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EDL = ROOT / "video" / "real" / "edl.json"
VIDEO = ROOT / "video" / "out" / "v4-captioned.mp4"
OUT = ROOT / "video" / "out" / "v4-final.mp4"
PLAN_TXT = ROOT / "video" / "out" / "voice-plan.txt"

LEAD_S = 0.3  # a line starts this long after its shot starts
MIN_GAP_S = 0.6  # a silence this long separates two lines
MIN_SPEECH_S = 0.25  # shorter blips are breath or clicks
NOISE_DB = -35
CLEAN = "highpass=f=80,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11"
SAMPLE_RATE = 48000

_SILENCE_START = re.compile(r"silence_start: (-?[\d.]+)")
_SILENCE_END = re.compile(r"silence_end: ([\d.]+)")


@dataclass(frozen=True)
class Placement:
    shot: str
    src_start: float
    src_end: float
    dst_start: float

    @property
    def length(self) -> float:
        return self.src_end - self.src_start


def parse_t(text: str) -> float:
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + float(seconds)


def spoken_shots(edl: dict) -> list[tuple[str, float, float]]:
    """(shot number, start, end) of every shot that has a "say" line."""
    shots = edl["shots"]
    out = []
    for shot in shots:
        if not shot.get("say"):
            continue
        start = parse_t(shot["t"])
        out.append((str(shot["n"]), start, start + float(shot["len"])))
    return out


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=True)


def duration(path: Path) -> float:
    proc = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", str(path)])
    return float(proc.stdout.strip())


def clean_voice(voice: Path, wav: Path) -> None:
    run(["ffmpeg", "-y", "-v", "error", "-i", str(voice), "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-af", CLEAN, str(wav)])


def speech_spans(wav: Path, noise_db: int = NOISE_DB,
                 min_gap: float = MIN_GAP_S) -> list[tuple[float, float]]:
    """Spans of speech: the complement of the silences ffmpeg detects."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(wav), "-af",
         f"silencedetect=noise={noise_db}dB:d={min_gap}", "-f", "null", "-"],
        capture_output=True, text=True, check=True)
    starts = [max(0.0, float(x)) for x in _SILENCE_START.findall(proc.stderr)]
    ends = [float(x) for x in _SILENCE_END.findall(proc.stderr)]
    total = duration(wav)
    spans, cursor = [], 0.0
    for i, s_start in enumerate(starts):
        if s_start > cursor:
            spans.append((cursor, s_start))
        cursor = ends[i] if i < len(ends) else total
    if cursor < total:
        spans.append((cursor, total))
    return [(a, b) for a, b in spans if b - a >= MIN_SPEECH_S]


def plan(spans: list[tuple[float, float]], shots: list[tuple[str, float, float]],
         mode: str = "auto") -> tuple[str, list[Placement]]:
    if not spans:
        raise SystemExit("no speech found in the recording")
    per_line = mode == "per-line" or (mode == "auto" and len(spans) == len(shots))
    if per_line:
        if len(spans) != len(shots):
            raise SystemExit(
                f"per-line needs {len(shots)} spoken lines, found {len(spans)}; "
                "use --drop for retakes or --mode offset")
        return "per-line", [
            Placement(n, a, b, start + LEAD_S)
            for (a, b), (n, start, _end) in zip(spans, shots, strict=True)]
    offset = shots[0][1] + LEAD_S - spans[0][0]
    placements = []
    for a, b in spans:
        dst = a + offset
        shot = next((n for n, s, e in shots if s <= dst < e), "-")
        placements.append(Placement(shot, a, b, dst))
    return "offset", placements


def overruns(placements: list[Placement],
             shots: list[tuple[str, float, float]]) -> list[str]:
    ends = {n: e for n, _s, e in shots}
    notes = []
    for p in placements:
        end = ends.get(p.shot)
        if end is not None and p.dst_start + p.length > end + 0.5:
            notes.append(f"shot {p.shot}: line runs {p.dst_start + p.length - end:.1f} s "
                         "past the shot")
    return notes


def mix(wav: Path, placements: list[Placement], video: Path, out: Path) -> None:
    n = len(placements)
    labels = "".join(f"[s{i}]" for i in range(n))
    parts = [f"[1:a]asplit={n}{labels}"]
    for i, p in enumerate(placements):
        delay = round(p.dst_start * 1000)
        parts.append(f"[s{i}]atrim=start={p.src_start:.3f}:end={p.src_end:.3f},"
                     f"asetpts=PTS-STARTPTS,adelay={delay}:all=1[a{i}]")
    mixed = "".join(f"[a{i}]" for i in range(n))
    total = duration(video)
    parts.append(f"{mixed}amix=inputs={n}:normalize=0,apad,atrim=0:{total:.3f}[aout]")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(wav),
         "-filter_complex", ";".join(parts), "-map", "0:v", "-map", "[aout]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
         str(out)])


def report(mode: str, placements: list[Placement], notes: list[str]) -> str:
    lines = [f"mode: {mode}", "shot  at(s)   len(s)  from(s)"]
    lines += [f"{p.shot:<5} {p.dst_start:7.2f} {p.length:7.2f} {p.src_start:8.2f}"
              for p in placements]
    lines += notes or ["every line fits its shot"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("voice", type=Path, help="the user's own recording (m4a, mp3, wav)")
    ap.add_argument("--video", type=Path, default=VIDEO)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--mode", choices=["auto", "per-line", "offset"], default="auto")
    ap.add_argument("--drop", default="", help="1-based spoken spans to skip (retakes)")
    ap.add_argument("--noise-db", type=int, default=NOISE_DB)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    shots = spoken_shots(json.loads(EDL.read_text()))
    drop = {int(x) for x in args.drop.split(",") if x.strip()}
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "voice.wav"
        clean_voice(args.voice, wav)
        spans = [s for i, s in enumerate(speech_spans(wav, args.noise_db), 1)
                 if i not in drop]
        mode, placements = plan(spans, shots, args.mode)
        notes = overruns(placements, shots)
        text = report(mode, placements, notes)
        sys.stdout.write(text)
        PLAN_TXT.parent.mkdir(parents=True, exist_ok=True)
        PLAN_TXT.write_text(text)
        if not args.dry_run:
            mix(wav, placements, args.video, args.out)
            print(f"wrote {args.out.relative_to(ROOT)} ({duration(args.out):.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
