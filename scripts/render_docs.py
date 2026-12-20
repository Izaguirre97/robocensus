"""Fill `{{source.path|filter}}` placeholders in docs/templates/*.md from the data files.

Every number in README.md and docs/launch-post.md comes from a data file. A value that does
not exist yet is written as "not measured yet", never guessed.

Sources: state = data/state.json, index = data/index_stats.json,
audit = data/audit/audit.json, loadable = data/loadable.json, links = docs/templates/links.json,
fix_proof = data/fix-proof.json.
Filters: pct (fraction -> "12.3 %"), ci (fractions -> "10.0–15.0 %"), cip (percents -> "10.0–15.0 %").
The formatting lives in `robocensus.docfill`, shared with the dataset card of `robocensus export-hf`.

Usage: python scripts/render_docs.py [--check]   (--check exits 1 if a rendered file is stale)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from robocensus.docfill import MISSING, PLACEHOLDER, render  # noqa: F401  (PLACEHOLDER: used by tests)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "state": "data/state.json",
    "index": "data/index_stats.json",
    "audit": "data/audit/audit.json",
    "loadable": "data/loadable.json",
    "links": "docs/templates/links.json",
    "loadable_parity": "data/merge_key_parity.json",
    "agreement": "data/agreement/agreement.json",
    "duplicates": "data/duplicates.json",
    "hub": "data/hub/hub.json",
    "agent_audit": "data/audit-agent/audit.json",
    "agent_audit_b": "data/audit-agent-2/audit.json",
    "agent_compare": "data/audit-agent/compare.json",
    "fix_proof": "data/fix-proof.json",
    "models": "data/hub/models.json",
    "drift": "data/drift-examples.json",
    "fit_examples": "data/fit-examples.json",
    "ex_robot": "data/examples/robot-so101_follower.json",
    "ex_diff": "data/examples/diff-mergeable.json",
    "ex_models_for": "data/examples/models-for-svla_so101_pickplace.json",
    "ex_lineage": "data/examples/lineage-smolvla_base.json",
    "ex_fit": "data/examples/fit-smolvla-svla_so101_pickplace.json",
    "train_utility": "data/train-utility-proof.json",
}
TARGETS = {
    "docs/templates/README.md": "README.md",
    "docs/templates/launch-post.md": "docs/launch-post.md",
    "docs/templates/launch-kit.md": "docs/launch-kit.md",
    "docs/templates/video-script.md": "docs/video-script.md",
    "docs/templates/submission.md": "docs/submission.md",
}


def load_sources(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, rel in SOURCES.items():
        p = root / rel
        out[name] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    return out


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
