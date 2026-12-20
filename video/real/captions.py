#!/usr/bin/env python3
"""Captions for video v4: the "Say" column of docs/video-script.md, word for word, one caption per shot.

    python3 video/real/captions.py     -> video/out/captions.srt and video/out/captions.ass

Each caption is on screen for its whole shot (from the cut to the next cut), so it can be read aloud while the video
plays: it never appears late and never changes mid-sentence. At most 2 lines, balanced at a word break; the ASS
font size shrinks for the long lines so that 2 lines always fit. Style: Inter, warm white on a soft dark band,
bottom-centred, inside the bottom 150 px (clear of the callouts, which end above y = 900).

Checks, so a stale script fails loudly: the script's shots and times must equal edl.json, and every number the EDL
fills from the data files (or from the real `fix plan` output) must appear in that shot's Say line.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent.parent
EDL = HERE / "edl.json"
SCRIPT = ATLAS / "docs" / "video-script.md"
OUT = ATLAS / "video" / "out"
FONT_FILE = Path("/usr/share/fonts/opentype/inter/Inter-Medium.otf")
FONT_NAME = "Inter Medium"
FONT_MAX = 40            # px at 1080p
FONT_MIN = 22
TEXT_W = 1800            # px available per line (1920 minus 60 px margins)
MARGIN_V = 30            # px from the bottom edge to the last line
ROW = re.compile(r'^\| (\w+) \| (\d+:\d\d)[–-](\d+:\d\d) \| .* \| "(.*)" \|\s*$')
PLACEHOLDER = re.compile(r"\{([a-z]+)\}")


def secs(t: str) -> float:
    m, s = t.split(":")
    return int(m) * 60 + float(s)


def stamp(t: float, sep: str) -> str:
    cs = round(t * 100)
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}" if sep == "." else f"{h:02d}:{m:02d}:{s:02d},{cs * 10:03d}"


def value(spec: dict[str, Any]) -> str:
    """An edl.json value: a JSON path in a committed data file, or a regex group in a raw capture log."""
    if "file" in spec:
        v: Any = json.loads((ATLAS / spec["file"]).read_text(encoding="utf-8"))
        for k in spec["path"].split("."):
            v = v[k]
        return f"{v:,}" if isinstance(v, int) else str(v)
    m = re.search(spec["regex"], (ATLAS / spec["log"]).read_text(encoding="utf-8", errors="replace"))
    if not m:
        raise SystemExit(f"captions: /{spec['regex']}/ not found in {spec['log']}")
    return m.group(1)


def script_says(text: str) -> dict[str, tuple[float, float, str]]:
    out = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            out[m.group(1)] = (secs(m.group(2)), secs(m.group(3)), m.group(4))
    return out


def two_lines(text: str) -> list[str]:
    """One line if short, else two lines split at the word break that balances them best."""
    if len(text) <= 42:
        return [text]
    words = text.split(" ")
    best = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
    return [" ".join(words[:best]), " ".join(words[best:])]


def font_size(lines: list[str]) -> int:
    try:
        from PIL import ImageFont
    except ImportError:   # no Pillow: estimate Inter's average advance (0.52 em)
        widest = max(len(ln) for ln in lines) * 0.52
        return max(FONT_MIN, min(FONT_MAX, int(TEXT_W / widest)))
    font = ImageFont.truetype(str(FONT_FILE), 100)
    widest = max(font.getlength(ln) for ln in lines) / 100
    return max(FONT_MIN, min(FONT_MAX, int(TEXT_W / widest)))


def build(edl: dict[str, Any] | None = None, script: str | None = None,
          require_logs: bool = True) -> list[dict[str, Any]]:
    """One caption event per EDL shot. require_logs=False skips the numbers read from a capture log that is not
    there (a clean clone has no video/out/); the numbers from committed data files are always checked."""
    edl = edl or json.loads(EDL.read_text(encoding="utf-8"))
    says = script_says(script if script is not None else SCRIPT.read_text(encoding="utf-8"))
    events = []
    for shot in edl["shots"]:
        n, start = shot["n"], secs(shot["t"])
        end = start + shot["len"]
        if n not in says:
            raise SystemExit(f"captions: shot {n} has no Say line in docs/video-script.md")
        s0, s1, text = says[n]
        if abs(s0 - start) > 1e-6 or abs(s1 - end) > 1e-6:
            raise SystemExit(f"captions: shot {n} is {s0}-{s1} s in the script, {start}-{end} s in edl.json")
        for name in PLACEHOLDER.findall(shot["say"]):
            spec = edl["values"][name]
            if "log" in spec and not require_logs and not (ATLAS / spec["log"]).exists():
                continue
            v = value(spec)
            if v not in text:
                raise SystemExit(f"captions: shot {n}: the script says {text!r}, without {name} = {v} from the data")
        lines = two_lines(text)
        events.append({"n": n, "start": start, "end": end, "text": text, "lines": lines, "size": font_size(lines)})
    return events


def write_srt(events: list[dict[str, Any]], path: Path) -> None:
    rows = []
    for i, e in enumerate(events, 1):
        rows += [str(i), f"{stamp(e['start'], ',')} --> {stamp(e['end'], ',')}", *e["lines"], ""]
    path.write_text("\n".join(rows), encoding="utf-8")


def write_ass(events: list[dict[str, Any]], path: Path) -> None:
    head = [
        "[Script Info]", "Title: RoboCensus video v4 captions", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
         "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
         "MarginR, MarginV, Encoding"),
        # warm white text (#F3F1EC); the band is a near-black box (#06080B) at about 72 % opacity
        (f"Style: Caption,{FONT_NAME},{FONT_MAX},&H00ECF1F3,&H00ECF1F3,&H480B0806,&H480B0806,0,0,0,0,100,100,0,0,"
         f"4,16,0,2,60,60,{MARGIN_V},1"),
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    newline = "\\N"
    rows = [f"Dialogue: 0,{stamp(e['start'], '.')},{stamp(e['end'], '.')},Caption,,0,0,0,,"
            f"{{\\fs{e['size']}}}{newline.join(e['lines'])}" for e in events]
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    events = build()
    OUT.mkdir(parents=True, exist_ok=True)
    write_srt(events, OUT / "captions.srt")
    write_ass(events, OUT / "captions.ass")
    print(f"captions: {len(events)} events (one per shot), sizes {min(e['size'] for e in events)}-"
          f"{max(e['size'] for e in events)} px -> video/out/captions.srt, video/out/captions.ass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
