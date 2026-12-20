"""Fill `{{source.path|filter}}` placeholders from data files.

Shared by `scripts/render_docs.py` (README, launch post) and `robocensus export-hf` (dataset card),
so every published number is formatted the same way. A value that does not exist yet is written
as "not measured yet", never guessed.

Filters: pct (fraction -> "12.3 %"), percent (percent -> "12.3 %"), ci (fractions -> "10.0–15.0 %"),
cip (percents -> "10.0–15.0 %").

Blocks: `<!--if:source.path-->…<!--end-->` keeps its body only when the value exists and is not 0;
`<!--ifnot:source.path-->…<!--end-->` keeps it only when the value is missing. Blocks do not nest.
"""
from __future__ import annotations

import re
from typing import Any

MISSING = "not measured yet"
BLOCK = re.compile(r"<!--(if|ifnot):([a-z_]+)\.([A-Za-z0-9_.]+)-->(.*?)<!--end-->\n?", re.DOTALL)
PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+)\.([A-Za-z0-9_.]+)\s*(?:\|\s*([a-z]+))?\s*\}\}")


def lookup(data: Any, path: str) -> Any:
    """`a.b.0.c`: dict keys, and list indices as digits."""
    for key in path.split("."):
        if isinstance(data, list) and key.isdigit() and int(key) < len(data):
            data = data[int(key)]
        elif isinstance(data, dict) and key in data:
            data = data[key]
        else:
            return None
    return data


def fmt(value: Any, flt: str | None) -> str:
    if value is None or value == {} or value == []:
        return MISSING if value is None else "none"
    if flt in ("pct", "percent") and isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{(100 if flt == 'pct' else 1) * value:.1f} %"
    if flt == "sci" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.1e}"
    if flt in ("ci", "cip") and isinstance(value, list) and len(value) == 2:
        scale = 100 if flt == "ci" else 1
        return f"{scale * value[0]:.1f}–{scale * value[1]:.1f} %"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        text = f"{value:.3f}".rstrip("0")
        return text + "0" if text.endswith(".") else text
    if isinstance(value, dict):
        return ", ".join(f"{k}: {fmt(v, None)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(fmt(v, None) for v in value)
    return str(value)


def _present(value: Any) -> bool:
    return value is not None and value != {} and value != [] and value != 0


def render(template: str, sources: dict[str, Any]) -> str:
    def block(m: re.Match[str]) -> str:
        keep = _present(lookup(sources.get(m.group(2)), m.group(3)))
        return m.group(4) if keep == (m.group(1) == "if") else ""

    def sub(m: re.Match[str]) -> str:
        return fmt(lookup(sources.get(m.group(1)), m.group(2)), m.group(3))
    return PLACEHOLDER.sub(sub, BLOCK.sub(block, template))
