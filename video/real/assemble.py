#!/usr/bin/env python3
"""Assemble video v4 (4:08, 20 shots) from video/real/edl.json.

    python3 video/real/assemble.py           -> video/out/v4-silent.mp4, v4-captioned.mp4, v4-edl.txt,
                                                captions.srt, captions.ass
    python3 video/real/assemble.py --draft   same, but a missing deck scene becomes a placeholder and a deck scene of
                                                another length is cut or held (for previews before the deck is rendered)
    python3 video/real/assemble.py --txt-only  only v4-edl.txt and the captions (no ffmpeg run)

One command does everything once the clips exist: it writes the captions (docs/video-script.md, word for word, one
per shot), renders the transcript clips of shots 7 and 17b if their transcript is newer than the clip, checks every
source, and encodes both cuts in one ffmpeg run. Without --draft it stops with a clear message if a deck scene
(video/out/scene-NN.mp4) is missing or its length differs from the shot by more than 0.1 s, or if a real clip is
missing. Real clips are cut to the shot (a frame short at the end is held). 8-frame cross-fades are centred on each
cut, so every shot starts exactly at its time. The cuts are silent: video/real/mux_voice.py lays the user's recorded
voice under v4-captioned.mp4 afterwards.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True   # no __pycache__ inside video/real
import captions  # same folder

EDL = HERE / "edl.json"
OUT = ATLAS / "video" / "out"
TOTAL_S = 248.0
DECK_TOLERANCE_S = 0.1
SIZE = (1920, 1080)
INK = "0x06080B"
FONT_DIR = Path("/usr/share/fonts/opentype/inter")
SESSION_DEPS = [HERE / "session.py", HERE / "session.html", HERE / "record_session.js", HERE / "studio.css", HERE / "shell.js"]


def fmt_t(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:05.2f}"


def probe(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def ensure_sessions(shots: list[dict[str, Any]]) -> None:
    """Render a transcript clip when its transcript exists and the clip is missing or older than its inputs."""
    stale = []
    for s in shots:
        if not s.get("session") or not (ATLAS / s["session"]).exists():
            continue
        clip, inputs = ATLAS / s["src"], [ATLAS / s["session"], *SESSION_DEPS]
        if not clip.exists() or clip.stat().st_mtime < max(p.stat().st_mtime for p in inputs):
            stale.append(s["src"])
    if stale:
        print(f"rendering transcript clips: {', '.join(stale)}")
        subprocess.run(["node", str(HERE / "record_session.js")], cwd=ATLAS, check=True)


def placeholder(path: Path, label: str, seconds: float) -> None:
    """--draft only: a dark card saying which deck scene is not rendered yet."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "t.txt"
        t.write_text(label, encoding="utf-8")
        vf = (f"drawtext=fontfile={FONT_DIR / 'Inter-Medium.otf'}:textfile={t}:fontcolor=0xF5A63C:fontsize=40:"
              f"x=(w-tw)/2:y=(h-th)/2")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"color=c={INK}:s={SIZE[0]}x{SIZE[1]}:r=30:d={seconds}", "-vf", vf,
                        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(path)], check=True)


def fill(text: str, values: dict[str, Any]) -> str:
    """A headline with its {name} placeholders filled from the data, as the clips show it."""
    return captions.PLACEHOLDER.sub(lambda m: captions.value(values[m.group(1)]), text)


def resolve(edl: dict[str, Any], draft: bool) -> tuple[list[dict[str, Any]], list[str]]:
    """Concrete shots: start, length, the file used, how long its last frame is held. Plus notes for the report."""
    plan, notes, errors = [], [], []
    t = 0.0
    for s in edl["shots"]:
        start, length = captions.secs(s["t"]), float(s["len"])
        if abs(start - t) > 1e-6:
            errors.append(f"shot {s['n']} starts at {s['t']}, the previous one ends at {fmt_t(t)}")
        t = start + length
        src, look = s["src"], s
        if s.get("fallback") and not (ATLAS / s.get("session", "-")).exists():
            src, look = s["fallback"]["src"], {**s, **s["fallback"]}
            notes.append(f"shot {s['n']}: no transcript at {s['session']}, using {src}")
        path = ATLAS / src
        if s.get("deck"):
            if not path.exists():
                if not draft:
                    errors.append(f"shot {s['n']} ({s['deck']}): {src} is missing; render the deck first")
                    continue
                path = OUT / "real" / f"placeholder-{path.stem}.mp4"
                placeholder(path, f"{s['deck']} · {src} not rendered yet", length)
                notes.append(f"shot {s['n']}: {src} missing, placeholder used")
            else:
                dur = probe(path)
                if abs(dur - length) > DECK_TOLERANCE_S:
                    msg = f"shot {s['n']} ({s['deck']}): {src} is {dur:.2f} s, the shot is {length:.2f} s"
                    if not draft:
                        errors.append(msg)
                        continue
                    notes.append(msg + (", cut" if dur > length else ", last frame held"))
        elif not path.exists():
            errors.append(f"shot {s['n']}: {src} is missing; run bash video/real/build.sh")
            continue
        dur = probe(path)
        plan.append({"n": s["n"], "start": start, "length": length, "file": path, "dur": dur,
                     "hold": max(0.0, length - dur), "headline": fill(look["headline"], edl.get("values", {}))})
    if abs(t - TOTAL_S) > 1e-6:
        errors.append(f"the EDL ends at {fmt_t(t)}, the plan at {fmt_t(TOTAL_S)}")
    if errors:
        sys.exit("assemble: cannot build v4:\n  " + "\n  ".join(errors))
    return plan, notes


def filtergraph(plan: list[dict[str, Any]], fps: int, xf: int, ass: Path) -> str:
    d = xf / fps
    half = d / 2
    parts = []
    last = len(plan) - 1
    for k, p in enumerate(plan):
        pre = half if k > 0 else 0.0
        post = half if k < last else 0.0
        frames = round((p["length"] + pre + post) * fps)
        stop_pad = max(0.0, p["length"] + post - p["dur"]) + 1.0
        # a clip starts at its own 0 s: the cross-fade before the cut shows its first frame (cloned)
        parts.append(
            f"[{k}:v]trim=start=0:end={min(p['dur'], p['length'] + post):.4f},setpts=PTS-STARTPTS,fps={fps},"
            f"scale={SIZE[0]}:{SIZE[1]}:force_original_aspect_ratio=decrease,"
            f"pad={SIZE[0]}:{SIZE[1]}:(ow-iw)/2:(oh-ih)/2:color={INK},setsar=1,format=yuv420p,"
            f"tpad=start_mode=clone:start_duration={pre:.4f}:stop_mode=clone:stop_duration={stop_pad:.4f},"
            f"trim=end_frame={frames},setpts=PTS-STARTPTS[v{k}]")
    prev = "v0"
    for k in range(1, len(plan)):
        parts.append(f"[{prev}][v{k}]xfade=transition=fade:duration={d:.4f}:offset={plan[k]['start'] - half:.4f}[x{k}]")
        prev = f"x{k}"
    parts.append(f"[{prev}]split[silent][tocap]")
    parts.append(f"[tocap]ass=filename={ass}:fontsdir={FONT_DIR}[captioned]")
    return ";\n".join(parts)


def write_txt(plan: list[dict[str, Any]], events: list[dict[str, Any]], notes: list[str], path: Path) -> None:
    rows = ["RoboCensus · video v4 · timecodes for the voice-over (read the caption of each shot while it plays)",
            f"Total {fmt_t(TOTAL_S)} · {len(plan)} shots · cuts are exact; 8-frame cross-fades are centred on each cut.", ""]
    for p, e in zip(plan, events, strict=True):
        src = p["file"].relative_to(ATLAS)
        held = f", last frame held {p['hold']:.2f} s" if p["hold"] > 0.05 else ""
        rows.append(f"{p['n']:>3}  {fmt_t(p['start'])}–{fmt_t(p['start'] + p['length'])}  ({p['length']:.0f} s)  {src}{held}")
        rows.append(f"     headline: {p['headline']}")
        rows.append(f"     say: {e['text']}")
    if notes:
        rows += ["", "Notes:"] + [f"  - {n}" for n in notes]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    draft = "--draft" in argv
    edl = json.loads(EDL.read_text(encoding="utf-8"))
    events = captions.build(edl)
    OUT.mkdir(parents=True, exist_ok=True)
    ass = OUT / "captions.ass"
    captions.write_srt(events, OUT / "captions.srt")
    captions.write_ass(events, ass)
    if "--txt-only" not in argv:
        ensure_sessions(edl["shots"])
    plan, notes = resolve(edl, draft)
    write_txt(plan, events, notes, OUT / "v4-edl.txt")
    if "--txt-only" in argv:
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write(filtergraph(plan, edl["fps"], edl["crossfade_frames"], ass))
        script = fh.name
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-stats"]
    for p in plan:
        cmd += ["-i", str(p["file"])]
    cmd += ["-filter_complex_script", script]
    enc = ["-t", f"{TOTAL_S:.4f}", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
           "-r", str(edl["fps"]), "-movflags", "+faststart"]
    cmd += ["-map", "[silent]", *enc, str(OUT / "v4-silent.mp4")]
    cmd += ["-map", "[captioned]", *enc, str(OUT / "v4-captioned.mp4")]
    subprocess.run(cmd, check=True)
    Path(script).unlink()
    for name in ("v4-silent.mp4", "v4-captioned.mp4"):
        print(f"{name}: {probe(OUT / name):.2f} s")
    print(f"silent cuts (voice: video/real/mux_voice.py); captions: {len(events)}; "
          f"{'draft' if draft else 'final'}" + "".join(f"\n  note: {n}" for n in notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
