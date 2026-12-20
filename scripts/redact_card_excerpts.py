"""Apply harvest.redact_personal to card_excerpt in data already harvested (facts + batch files).

New harvests redact at extraction time; this brings older files in line. Idempotent.
Usage: python scripts/redact_card_excerpts.py [--data-dir data]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from robocensus.harvest import redact_personal


def _fix(entry: dict) -> bool:
    text = entry.get("card_excerpt")
    if not isinstance(text, str):
        return False
    new = redact_personal(text)
    entry["card_excerpt"] = new
    return new != text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    d = ap.parse_args().data_dir
    facts = d / "facts.jsonl"
    rows = [json.loads(line) for line in facts.read_text(encoding="utf-8").splitlines() if line.strip()]
    changed = sum(_fix(r) for r in rows)
    facts.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                     encoding="utf-8")
    n_batches = 0
    for folder in sorted(d.glob("batches*")):
        for path in sorted(folder.glob("batch-*.json")):
            batch = json.loads(path.read_text(encoding="utf-8"))
            if sum(_fix(e) for e in batch.get("datasets") or []):
                path.write_text(json.dumps(batch, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                n_batches += 1
    print(f"redacted: {changed} fact records, {n_batches} batch files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
