"""`robocensus charts`: two accessible SVG charts for the README, written by hand with the stdlib.

- `hub-usable.svg`: the Hub-wide estimate in `state.hub_estimate`. Readable metadata, then with a
  stats file, then with a usable task, each with its share and 95 % CI as text.
- `camera-fragmentation.svg`: the top robot types by dataset count in `state.camera_naming`,
  datasets vs distinct camera-key sets, and the share of same-robot pairs whose keys differ.

Every number comes from `data/state.json`; a missing one says "not measured yet". Colours: paper text and
amber marks on an ink card, the README images' own palette (the explorer moved to the Studio palette in
`site/brand.json`); contrast checked: paper 15.8:1, amber 8.4:1, neutral bars 6.1:1, muted text 8.3:1 on ink.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

from robocensus.docfill import MISSING, fmt

INK, AMBER, PAPER = "#0B1B2B", "#F2A33A", "#F6F4EF"  # the README charts' ink card
MUTED = "#A9B4C0"      # secondary text on ink
NEUTRAL = "#8A9BAD"    # context bars on ink
TRACK = "#22364A"      # bar tracks and gridlines, one step off the ink surface
SANS = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
WIDTH, PAD = 800, 32
TOP_ROBOTS = 8
MAX_LABEL = 22
HERO_EM = 0.7  # width per character of the large figure, in em
SOURCE = "data/state.json"
HUB_FILE, CAMERA_FILE = "hub-usable.svg", "camera-fragmentation.svg"
HUB_ROWS = (
    ("meta_readable", "Readable metadata", "meta/info.json loads"),
    ("readable_with_stats", "With a stats file", "readable, and a stats file exists"),
    ("readable_with_stats_and_usable_task", "With a usable task",
     "readable, stats, and a task string of 2+ words that is not a placeholder"),
)


# --------------------------------------------------------------------------- SVG helpers

def text_width(text: str, size: float, mono: bool = False) -> float:
    """Rough rendered width; generous so that wider fallback fonts still fit."""
    return len(text) * size * (0.62 if mono else 0.58)


def wrap(text: str, size: float, max_width: float) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and text_width(f"{lines[-1]} {word}", size) <= max_width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines or [""]


def svg_text(x: float, y: float, content: str, size: float, fill: str = PAPER, *, weight: int = 400,
             anchor: str = "start", mono: bool = False) -> str:
    family = MONO if mono else SANS
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(content, quote=False)}</text>')


def bar_path(x0: float, y: float, w: float, h: float, fill: str, r: float = 4.0) -> str:
    """Bar from a square baseline at x0 to a rounded data end (radius r) at x0 + w."""
    if w <= 0:
        return ""
    if w < 2 * r:
        return f'<rect x="{x0:.1f}" y="{y:.1f}" width="{max(w, 1.5):.1f}" height="{h:.1f}" fill="{fill}"/>'
    x1 = x0 + w
    return (f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{fill}"/>')


def document(height: float, title: str, desc: str, body: Sequence[str]) -> str:
    return "\n".join([
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height:.0f}" '
         f'viewBox="0 0 {WIDTH} {height:.0f}" role="img" aria-labelledby="chart-title chart-desc">'),
        f'<title id="chart-title">{escape(title, quote=False)}</title>',
        f'<desc id="chart-desc">{escape(desc, quote=False)}</desc>',
        f'<rect width="{WIDTH}" height="{height:.0f}" rx="12" fill="{INK}"/>',
        *[part for part in body if part],
        "</svg>",
    ]) + "\n"


def _get(data: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(data, Mapping) or key not in data:
            return None
        data = data[key]
    return data


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def source_line(state: Any) -> str:
    stamp = _get(state, "generated_from", "harvested_at")
    if not isinstance(stamp, str) or not stamp:
        return f"Source: {SOURCE} · date not recorded"
    return f"Source: {SOURCE} · {stamp[:10]}"


def _header(title: str, *subtitles: str) -> tuple[list[str], float]:
    """Title, then each subtitle sentence on its own line(s)."""
    parts = [svg_text(PAD, 50, title, 21, weight=600)]
    y = 50.0
    for line in (line for s in subtitles for line in wrap(s, 14, WIDTH - 2 * PAD)):
        y += 21
        parts.append(svg_text(PAD, y, line, 14, MUTED))
    return parts, y


def _footer(y: float, note: str, state: Any) -> tuple[list[str], float]:
    parts = []
    for line in wrap(note, 12.5, WIDTH - 2 * PAD):
        parts.append(svg_text(PAD, y, line, 12.5, MUTED))
        y += 18
    y += 4
    parts.append(svg_text(PAD, y, source_line(state), 12.5, MUTED))
    parts.append(svg_text(WIDTH - PAD, y, "RoboCensus", 12.5, PAPER, weight=600, anchor="end"))
    return parts, y + 24


# --------------------------------------------------------------------------- hub-usable.svg

def _hub_row(y: float, label: str, detail: str, metric: Any, fill: str) -> list[str]:
    x0, bar_w, value_x = PAD, 548.0, WIDTH - PAD
    pct = _num(_get(metric, "pct"))
    ci = _get(metric, "ci95")
    parts = [svg_text(x0, y + 16, label, 15, weight=600), svg_text(x0, y + 34, detail, 12.5, MUTED),
             bar_path(x0, y + 44, bar_w, 20, TRACK)]
    if pct is None:
        parts.append(svg_text(value_x, y + 59, MISSING, 14, MUTED, anchor="end"))
        return parts
    parts += [bar_path(x0, y + 44, bar_w * max(0.0, min(pct, 100.0)) / 100, 20, fill),
              svg_text(value_x, y + 59, fmt(pct, "percent"), 26, weight=600, anchor="end")]
    if isinstance(ci, list) and len(ci) == 2 and all(_num(v) is not None for v in ci):
        lo, hi = (x0 + bar_w * max(0.0, min(float(v), 100.0)) / 100 for v in ci)
        yw = y + 72
        parts += [(f'<path d="M{lo:.1f},{yw - 4:.1f} V{yw + 4:.1f} M{lo:.1f},{yw:.1f} H{hi:.1f} '
                   f'M{hi:.1f},{yw - 4:.1f} V{yw + 4:.1f}" stroke="{PAPER}" stroke-width="1.5" fill="none"/>'),
                  svg_text(value_x, y + 79, f"95 % CI {fmt(ci, 'cip')}", 12.5, MUTED, anchor="end")]
    return parts


def _hub_desc(est: Any, state: Any) -> str:
    listed = _num(_get(est, "listed"))
    scope = f"the {int(listed):,} LeRobot datasets listed" if listed is not None else "LeRobot datasets"
    parts = []
    for key, label, _ in HUB_ROWS:
        pct, ci = _num(_get(est, key, "pct")), _get(est, key, "ci95")
        if pct is None:
            parts.append(f"{label.lower()}: {MISSING}")
        else:
            parts.append(f"{label.lower()}: {fmt(pct, 'percent')} (95 % CI {fmt(ci, 'cip')})")
    return (f"Horizontal bar chart. Estimated share of {scope} on the Hugging Face Hub, each bar adding a "
            f"condition to the one above. " + "; ".join(parts) + f". {source_line(state)}.")


def hub_usable_svg(state: Mapping[str, Any] | None) -> str:
    est = _get(state, "hub_estimate")
    listed = _num(_get(est, "listed"))
    scope = f"the {int(listed):,} LeRobot datasets listed" if listed is not None else "the LeRobot datasets listed"
    body, y = _header("Readable, with stats, with a usable task",
                      f"Hub-wide estimate over {scope} on Hugging Face.",
                      "Each bar adds one condition to the bar above.")
    y += 22
    for i, (key, label, detail) in enumerate(HUB_ROWS):
        body += _hub_row(y, label, detail, _get(est, key), AMBER if i == len(HUB_ROWS) - 1 else NEUTRAL)
        y += 96
    note = _hub_note(est)
    foot, height = _footer(y + 8, note, state)
    return document(height, "Hub-wide estimate: readable, with stats, with a usable task",
                    _hub_desc(est, state), body + foot)


def _hub_note(est: Any) -> str:
    census, rest, sample = (_num(_get(est, k)) for k in ("census", "rest", "sample"))
    if None in (census, rest, sample):
        return f"Hub-wide estimate: {MISSING}."
    return (f"Census strata ({int(census):,} datasets) counted exactly; the other {int(rest):,} estimated from a "
            f"seeded random sample of {int(sample):,}, with a 95 % Wilson interval (the whisker under each bar).")


# --------------------------------------------------------------------------- camera-fragmentation.svg

def top_robot_types(state: Any, k: int = TOP_ROBOTS) -> list[dict[str, Any]]:
    rows = _get(state, "camera_naming", "robot_types")
    if not isinstance(rows, list):
        return []
    good = [r for r in rows if isinstance(r, Mapping) and _num(r.get("datasets")) is not None
            and _num(r.get("distinct_camera_key_sets")) is not None]
    return [dict(r) for r in sorted(good, key=lambda r: (-r["datasets"], str(r.get("robot_type"))))[:k]]


def ticks(vmax: float, target: int = 4) -> list[float]:
    if vmax <= 0:
        return [0.0, 1.0]
    raw = vmax / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [i * step for i in range(math.ceil(vmax / step - 1e-9) + 1)]


def _label(robot: Any) -> str:
    text = str(robot)
    return text if len(text) <= MAX_LABEL else text[: MAX_LABEL - 1] + "…"


def _hero(y: float, share: Any, min_group: Any) -> list[str]:
    pct = _num(_get(share, "pct"))
    if pct is None:
        return [svg_text(PAD, y + 6, f"Same-robot dataset pairs with different camera keys: {MISSING}", 15)]
    k, n, group = _num(_get(share, "k")), _num(_get(share, "n")), _num(min_group)
    hero = fmt(pct, "percent")
    x = PAD + len(hero) * 40 * HERO_EM + 16  # wide enough for fallback fonts with wider digits
    detail = f"{int(k):,} of {int(n):,} pairs" if k is not None and n is not None else f"pairs: {MISSING}"
    if group is not None:
        detail += f", robot types with {int(group)}+ datasets in the census"
    return [svg_text(PAD, y + 14, hero, 40, weight=600),
            svg_text(x, y - 2, "of same-robot dataset pairs use different camera keys", 15),
            svg_text(x, y + 16, detail, 12.5, MUTED)]


def _legend(y: float) -> list[str]:
    second = PAD + 18 + text_width("Datasets", 13) + 24
    return [f'<rect x="{PAD}" y="{y - 10}" width="12" height="12" rx="2" fill="{NEUTRAL}"/>',
            svg_text(PAD + 18, y, "Datasets", 13),
            f'<rect x="{second:.1f}" y="{y - 10}" width="12" height="12" rx="2" fill="{AMBER}"/>',
            svg_text(second + 18, y, "Distinct camera-key sets", 13)]


def _camera_plot(y: float, rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], float]:
    label_x, x0, plot_w, pitch, bar_h = 204.0, 216.0, 500.0, 42.0, 13.0
    if not rows:
        return [svg_text(WIDTH / 2, y + 40, f"Camera keys by robot type: {MISSING}", 15, MUTED,
                         anchor="middle")], y + 70
    scale = ticks(max(float(r["datasets"]) for r in rows))
    top = scale[-1]
    bottom = y + pitch * len(rows)
    parts = [f'<path d="M{x0 + plot_w * t / top:.1f},{y - 6:.1f} V{bottom:.1f}" stroke="{TRACK}" '
             f'stroke-width="1"/>' for t in scale]
    for i, r in enumerate(rows):
        ry = y + i * pitch
        parts.append(svg_text(label_x, ry + bar_h + 5, _label(r.get("robot_type")), 13, mono=True, anchor="end"))
        for j, (key, fill) in enumerate((("datasets", NEUTRAL), ("distinct_camera_key_sets", AMBER))):
            value = float(r[key])
            w = plot_w * value / top
            by = ry + j * (bar_h + 2)
            parts += [bar_path(x0, by, w, bar_h, fill),
                      svg_text(x0 + max(w, 1.5) + 6, by + bar_h - 2, f"{int(value):,}", 12)]
    for t in scale:
        label = f"{t:,.0f}" if float(t).is_integer() else f"{t:g}"
        parts.append(svg_text(x0 + plot_w * t / top, bottom + 16, label, 12, MUTED, anchor="middle"))
    return parts, bottom + 40


def _camera_desc(rows: Sequence[Mapping[str, Any]], share: Any, state: Any) -> str:
    pct = _num(_get(share, "pct"))
    k, n = _num(_get(share, "k")), _num(_get(share, "n"))
    head = (f"{fmt(pct, 'percent')} of same-robot dataset pairs use different camera keys"
            + (f" ({int(k):,} of {int(n):,} pairs)" if k is not None and n is not None else "")
            if pct is not None else f"Share of same-robot dataset pairs with different camera keys: {MISSING}")
    items = "; ".join(f"{r.get('robot_type')} {int(r['datasets']):,} datasets, "
                      f"{int(r['distinct_camera_key_sets']):,} distinct camera-key sets" for r in rows)
    listing = f"Top {len(rows)} robot types by dataset count: {items}." if rows else f"Robot types: {MISSING}."
    return f"Grouped horizontal bar chart. {head}. {listing} {source_line(state)}."


def camera_fragmentation_svg(state: Mapping[str, Any] | None) -> str:
    rows = top_robot_types(state)
    share = _get(state, "camera_naming", "same_robot_pairs_differ")
    body, y = _header("Same robot, different camera keys",
                      f"Top {len(rows) or TOP_ROBOTS} robot types by dataset count: datasets vs distinct camera-key sets.")
    body += _hero(y + 36, share, _get(state, "camera_naming", "min_datasets_per_robot_type"))
    y += 92
    body += _legend(y) if rows else []
    plot, y = _camera_plot(y + 26, rows)
    note = ("Counted in the census, datasets with readable metadata and a declared robot type. A camera-key set is "
            "the set of camera feature keys in meta/info.json; pairs whose sets differ cannot be merged as is.")
    foot, height = _footer(y, note, state)
    return document(height, "Same robot, different camera keys", _camera_desc(rows, share, state),
                    body + plot + foot)


# --------------------------------------------------------------------------- CLI

def write_charts(state: Mapping[str, Any] | None, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, svg in ((HUB_FILE, hub_usable_svg(state)), (CAMERA_FILE, camera_fragmentation_svg(state))):
        path = out / name
        path.write_text(svg, encoding="utf-8")
        written.append(path)
    return written


def _cmd(args: argparse.Namespace) -> int:
    path = Path(args.state)
    state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    for p in write_charts(state, Path(args.out)):
        print(f"wrote {p} ({p.read_text(encoding='utf-8').count(MISSING)} values not measured yet)")
    return 0


def add_parser(sub: Any) -> argparse.ArgumentParser:
    p = sub.add_parser("charts", help="write the README charts (SVG) from data/state.json")
    p.add_argument("--state", default="data/state.json", help="state file (default: %(default)s)")
    p.add_argument("--out", default="docs/img", help="output folder (default: %(default)s)")
    p.set_defaults(func=_cmd)
    return p
