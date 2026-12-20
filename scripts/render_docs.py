"""Fill `{{source.path|filter}}` placeholders in docs/templates/*.md from the data files.

Every number in README.md and docs/launch-post.md comes from a data file. A value that does
not exist yet is written as "not measured yet", never guessed.

Sources: state = data/state.json, index = data/index_stats.json,
audit = data/audit/audit.json, loadable = data/loadable.json, links = docs/templates/links.json.
Filters: pct (fraction -> "12.3 %"), ci (fractions -> "10.0–15.0 %"), cip (percents -> "10.0–15.0 %").

Usage: python scripts/render_docs.py [--check]   (--check exits 1 if a rendered file is stale)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MISSING = "not measured yet"
SOURCES = {
    "state": "data/state.json",
    "index": "data/index_stats.json",
    "audit": "data/audit/audit.json",
    "loadable": "data/loadable.json",
    "links": "docs/templates/links.json",
    "loadable_parity": "data/merge_key_parity.json",
}
TARGETS = {
    "docs/templates/README.md": "README.md",
    "docs/templates/launch-post.md": "docs/launch-post.md",
    "docs/templates/video-script.md": "docs/video-script.md",
}
PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+)\.([A-Za-z0-9_.]+)\s*(?:\|\s*([a-z]+))?\s*\}\}")


def load_sources(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, rel in SOURCES.items():
        p = root / rel
        out[name] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    return out


def lookup(data: Any, path: str) -> Any:
    for key in path.split("."):
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def fmt(value: Any, flt: str | None) -> str:
    if value is None or value == {} or value == []:
        return MISSING if value is None else "none"
    if flt == "pct" and isinstance(value, (int, float)):
        return f"{100 * value:.1f} %"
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


def render(template: str, sources: dict[str, Any]) -> str:
    def sub(m: re.Match[str]) -> str:
        return fmt(lookup(sources.get(m.group(1)), m.group(2)), m.group(3))
    return PLACEHOLDER.sub(sub, template)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if a rendered file differs")
    args = ap.parse_args(argv)
    sources = load_sources(ROOT)
    stale = []
    for src, dst in TARGETS.items():
        if not (ROOT / src).is_file():
            continue  # internal drafts are not shipped in every copy of the repo
        text = render((ROOT / src).read_text(encoding="utf-8"), sources)
        if "{{" in text:
            print(f"{src}: unknown placeholder left", file=sys.stderr)
            return 1
        target = ROOT / dst
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != text:
                stale.append(dst)
            continue
        target.write_text(text, encoding="utf-8")
        print(f"rendered {dst} ({text.count(MISSING)} values not measured yet)")
    if stale:
        print("stale: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
