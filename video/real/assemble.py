#!/usr/bin/env python3
"""Assemble the silent rough cut from video/real/edl.json.

    python3 video/real/assemble.py            -> video/out/roughcut.mp4 + video/out/roughcut-edl.txt
    python3 video/real/assemble.py --txt-only -> only the timecode list (no ffmpeg run)

Sources: deck scenes (video/out/scene-NN.mp4), real clips (video/out/real/), and your own recordings in
video/in/ when present (an EDL `user` file replaces the shot's `src`, from its 0 s). A shot whose `out`
passes the end of its source holds the source's last frame. Missing slates are drawn here (dark ground,
amber small caps). Cross-fades are centred on each cut, so the total length is the sum of the shots.
video/in/voice.wav, if present, becomes the audio track; otherwise the cut is silent.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent.parent
EDL = HERE / "edl.json"
OUT = ATLAS / "video" / "out"
VOICE = ATLAS / "video" / "in" / "voice.wav"
MAX_TOTAL_S = 240.0
SIZE = (1920, 1080)
INK = "0x0B1B2B"
AMBER = "0xF2A33A"
DIM = "0x93A3B4"
FONT_DIR = Path("/usr/share/fonts/opentype/inter")
SLATES = {
    "slate-nexus-claude.mp4": ("YOUR RECORDING · NEXUS CLAUDE SESSION",
                               "In data/: prompt “Follow batches/INSTRUCTIONS.md”. It opens a batch and writes an answer."),
}


def parse_t(t: str) -> float:
    m, s = t.split(":")
    return int(m) * 60 + float(s)


def fmt_t(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:05.2f}"


def probe(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def make_slate(path: Path, seconds: float) -> None:
    title, line = SLATES[path.name]
    bold, regular = FONT_DIR / "Inter-SemiBold.otf", FONT_DIR / "Inter-Regular.otf"
    with tempfile.TemporaryDirectory() as tmp:
        t1, t2 = Path(tmp) / "t1.txt", Path(tmp) / "t2.txt"
        t1.write_text(title, encoding="utf-8")
        t2.write_text(line, encoding="utf-8")
        vf = (f"drawtext=fontfile={bold}:textfile={t1}:fontcolor={AMBER}:fontsize=40:x=160:y=470,"
              f"drawtext=fontfile={regular}:textfile={t2}:fontcolor={DIM}:fontsize=30:x=160:y=540,"
              f"drawtext=fontfile={regular}:text='slate · replace with video/in/{path.name.removeprefix('slate-')}':"
              f"fontcolor={DIM}:fontsize=20:x=80:y=h-60")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"color=c={INK}:s={SIZE[0]}x{SIZE[1]}:r=30:d={seconds}", "-vf", vf,
                        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(path)], check=True)


def resolve(edl: dict) -> list[dict]:
    """Concrete shots: start, length, the file used, in/out in it, and how long the last frame is held."""
    shots = edl["shots"]
    plan = []
    for i, s in enumerate(shots):
        start = parse_t(s["t"])
        src = ATLAS / s["src"]
        user = ATLAS / s["user"] if s.get("user") else None
        if s["out"] == "end":
            length = probe(src) - s["in"]
        else:
            length = float(s["out"]) - float(s["in"])
        if i + 1 < len(shots):
            nxt = parse_t(shots[i + 1]["t"])
            if abs(start + length - nxt) > 1e-6:
                sys.exit(f"edl: shot {i + 1} ends at {start + length}, next starts at {nxt}")
        used, t_in = (user, 0.0) if user and user.exists() else (src, float(s["in"]))
        if not used.exists() and used.name in SLATES:
            make_slate(used, length + 1)
        if not used.exists():
            sys.exit(f"missing source: {used}")
        dur = probe(used)
        hold = max(0.0, t_in + length - dur)
        plan.append({"n": i + 1, "start": start, "length": length, "file": used, "in": t_in, "dur": dur,
                     "hold": hold, "say": s["say_cue"], "user": used == user})
    return plan


def filtergraph(plan: list[dict], fps: int, xf: int) -> tuple[str, str]:
    d = xf / fps
    half = d / 2
    parts = []
    last = len(plan) - 1
    for k, p in enumerate(plan):
        pre = half if k > 0 else 0.0
        post = half if k < last else 0.0
        a, b = p["in"] - pre, p["in"] + p["length"] + post
        start_pad = max(0.0, -a)
        stop_pad = max(0.0, b - p["dur"]) + 1.0
        frames = round((p["length"] + pre + post) * fps)
        parts.append(
            f"[{k}:v]trim=start={max(0.0, a):.4f}:end={min(p['dur'], b):.4f},setpts=PTS-STARTPTS,fps={fps},"
            f"scale={SIZE[0]}:{SIZE[1]}:force_original_aspect_ratio=decrease,"
            f"pad={SIZE[0]}:{SIZE[1]}:(ow-iw)/2:(oh-ih)/2:color={INK},setsar=1,format=yuv420p,"
            f"tpad=start_mode=clone:start_duration={start_pad:.4f}:stop_mode=clone:stop_duration={stop_pad:.4f},"
            f"trim=end_frame={frames},setpts=PTS-STARTPTS[v{k}]")
    prev = "v0"
    for k in range(1, len(plan)):
        offset = plan[k]["start"] - half
        label = f"x{k}"
        parts.append(f"[{prev}][v{k}]xfade=transition=fade:duration={d:.4f}:offset={offset:.4f}[{label}]")
        prev = label
    return ";\n".join(parts), prev


def write_txt(plan: list[dict], total: float, path: Path) -> None:
    head = f"Total {fmt_t(total)} · cuts are exact; 8-frame cross-fades are centred on each cut."
    rows = ["RoboCensus · rough cut · timecodes for the voice-over", head, ""]
    for p in plan:
        src = p["file"].relative_to(ATLAS)
        held = f", last frame held {p['hold']:.1f} s" if p["hold"] > 0.05 else ""
        rows.append(f"{p['n']:>2}  {fmt_t(p['start'])}–{fmt_t(p['start'] + p['length'])}  ({p['length']:.1f} s)  "
                    f"{src}  [{p['in']:.1f}–{p['in'] + p['length']:.1f} s{held}]")
        rows.append(f"    say: {p['say']}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    edl = json.loads(EDL.read_text(encoding="utf-8"))
    plan = resolve(edl)
    total = plan[-1]["start"] + plan[-1]["length"]
    if total > MAX_TOTAL_S + 1e-6:
        sys.exit(f"rough cut is {total:.2f} s, over {MAX_TOTAL_S:.0f} s: shorten a shot in edl.json")
    write_txt(plan, total, OUT / "roughcut-edl.txt")
    if "--txt-only" in argv:
        return 0
    graph, last = filtergraph(plan, edl["fps"], edl["crossfade_frames"])
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write(graph)
        script = fh.name
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-stats"]
    for p in plan:
        cmd += ["-i", str(p["file"])]
    audio = VOICE.exists()
    if audio:
        cmd += ["-i", str(VOICE)]
    cmd += ["-filter_complex_script", script, "-map", f"[{last}]"]
    if audio:
        cmd += ["-map", f"{len(plan)}:a", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-t", f"{total:.4f}", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-r", str(edl["fps"]), "-movflags", "+faststart", str(OUT / "roughcut.mp4")]
    subprocess.run(cmd, check=True)
    Path(script).unlink()
    print(f"roughcut.mp4: {fmt_t(total)} ({total:.2f} s), audio: {'video/in/voice.wav' if audio else 'none (silent)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
