"""Second-opinion batches: a seeded random sample of already-labeled datasets, re-batched for an
independent Nexus session. Each entry is copied byte-for-byte from its original batch, so both
sessions see the same input. Answers go to data/answers-r4/; `robocensus agree` compares the two runs.

Usage: python scripts/make_second_opinion_batches.py --first 1 --last 80 --n 100 --seed 20261221
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

BATCH_SIZE = 10


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=80)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", type=Path, default=Path("data/batches-r4"))
    args = ap.parse_args()
    entries, template = [], None
    for n in range(args.first, args.last + 1):
        batch = json.loads((args.data_dir / "batches" / f"batch-{n:03d}.json").read_text(encoding="utf-8"))
        entries += batch["datasets"]
        template = template or batch
    entries.sort(key=lambda e: e["repo_id"])
    sample = random.Random(args.seed).sample(entries, args.n)
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    answers = f"answers-{args.out.name.split('-')[-1]}"
    text = (args.data_dir / "batches" / "INSTRUCTIONS.md").read_text(encoding="utf-8")
    text = text.replace("batches/", f"{args.out.name}/").replace("answers/", f"{answers}/")
    text += (f"\nThis is an independent second labeling. Do not open `answers/` or any other answer folder: "
             f"label from the batch alone and write only to `{answers}/`.\n")
    (args.out / "INSTRUCTIONS.md").write_text(text, encoding="utf-8")
    for i in range(0, len(sample), BATCH_SIZE):
        name = f"batch-{i // BATCH_SIZE + 1:03d}"
        batch = {**template, "batch_id": name, "answer_path": f"{answers}/{name}.json",
                 "datasets": sample[i:i + BATCH_SIZE]}
        (args.out / f"{name}.json").write_text(json.dumps(batch, indent=1, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    meta = {"seed": args.seed, "n": args.n, "source_batches": f"{args.first:03d}-{args.last:03d}",
            "repo_ids": [e["repo_id"] for e in sample]}
    (args.out / "SAMPLE.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(sample)} datasets in {(len(sample) + BATCH_SIZE - 1) // BATCH_SIZE} batches -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
