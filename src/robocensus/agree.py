"""`robocensus agree`: agreement between two independent agent labeling runs on the same datasets.

Run A is the census labels (data/records.jsonl). Run B is a second, independent Nexus session that
labeled a seeded sample of the same datasets from the same batch input (data/answers-r4/). Both runs go
through the same validator first, so the comparison is between what each run would publish.

This measures consistency between two agent runs, not correctness: two runs can agree and both be
wrong. Correctness is what the human audit measures.
"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robocensus.audit import KAPPA_MIN_N, cohen_kappa, raw_agreement, wilson_ci
from robocensus.normalize import import_answers, read_jsonl

SCHEMA = "robocensus.agreement/v1"
SIMILAR_JACCARD = 0.5  # two canonical tasks are "similar" at this token overlap or more


def _informative(status: str | None) -> str | None:
    if status is None:
        return None
    return "uninformative" if status == "uninformative" else "informative"


def _tokens(text: str | None) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def jaccard(a: str | None, b: str | None) -> float | None:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return None
    return len(ta & tb) / len(ta | tb)


def categorical(a: Sequence[str], b: Sequence[str]) -> dict[str, Any]:
    """Raw agreement with a Wilson interval, and Cohen's kappa when both runs used 2+ categories."""
    n = len(a)
    if n == 0:
        return {"n": 0, "raw_agreement": None, "ci95": None, "kappa": None, "kappa_note": "no items"}
    agree = sum(1 for x, y in zip(a, b) if x == y)
    ci = wilson_ci(agree, n)
    out: dict[str, Any] = {"n": n, "raw_agreement": round(raw_agreement(a, b), 4),
                           "ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None}
    if len(set(a) | set(b)) < 2:
        return {**out, "kappa": None, "kappa_note": "one single category in both runs: kappa undefined"}
    note = f"only {n} items (< {KAPPA_MIN_N}): unstable" if n < KAPPA_MIN_N else None
    return {**out, "kappa": round(cohen_kappa(a, b), 4), "kappa_note": note}


def compare(run_a: Mapping[str, Mapping[str, Any]], run_b: Mapping[str, Mapping[str, Any]],
            repo_ids: Sequence[str]) -> dict[str, Any]:
    """Per-field agreement over the repo ids labeled in both runs."""
    both = [r for r in repo_ids if r in run_a and r in run_b]
    pa, pb = [run_a[r] for r in both], [run_b[r] for r in both]
    status = categorical([x["task_status"] for x in pa], [y["task_status"] for y in pb])
    binary = categorical([_informative(x["task_status"]) or "" for x in pa],
                         [_informative(y["task_status"]) or "" for y in pb])
    inf = [(x, y) for x, y in zip(pa, pb) if "uninformative" not in (x["task_status"], y["task_status"])]
    skill = categorical([x["skill"] for x, _ in inf], [y["skill"] for _, y in inf])
    roles_a, roles_b = [], []
    for x, y in zip(pa, pb):
        for key in sorted(set(x.get("camera_roles") or {}) & set(y.get("camera_roles") or {})):
            roles_a.append(x["camera_roles"][key])
            roles_b.append(y["camera_roles"][key])
    sims = [j for x, y in inf if (j := jaccard(x.get("task_canonical"), y.get("task_canonical"))) is not None]
    similar = sum(1 for j in sims if j >= SIMILAR_JACCARD)
    return {
        "n_sampled": len(repo_ids),
        "n_compared": len(both),
        "task_status": status,
        "informative_vs_uninformative": binary,
        "skill_when_both_informative": skill,
        "camera_role_per_key": categorical(roles_a, roles_b),
        "task_canonical_similar": {
            "n": len(sims), "similar": similar,
            "share": round(similar / len(sims), 4) if sims else None,
            "mean_jaccard": round(sum(sims) / len(sims), 4) if sims else None,
            "rule": f"token Jaccard >= {SIMILAR_JACCARD} between the two canonical task strings",
        },
    }


def run(data_dir: Path, answers_b: Path, sample_path: Path, out_dir: Path,
        runs: tuple[str, str] = ("R1", "R4")) -> dict[str, Any]:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    repo_ids = list(sample["repo_ids"])
    run_a = {r["repo_id"]: r for r in read_jsonl(data_dir / "records.jsonl")}
    out_dir.mkdir(parents=True, exist_ok=True)
    records_b = out_dir / f"records-{runs[1].lower()}.jsonl"
    import_answers(data_dir / "facts.jsonl", records_b, answers_b, overwrite=True)
    run_b = {r["repo_id"]: r for r in read_jsonl(records_b)}
    result = {
        "schema": SCHEMA,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_a": runs[0], "run_b": runs[1], "seed": sample.get("seed"),
        "what": "consistency between two independent agent runs on the same input; not correctness",
        **compare(run_a, run_b, repo_ids),
    }
    (out_dir / "agreement.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _pct(value: float | None) -> str:
    return "not measured yet" if value is None else f"{100 * value:.1f} %"


def render_text(res: Mapping[str, Any]) -> str:
    head = (f"Agreement {res['run_a']} vs {res['run_b']}: {res['n_compared']} of {res['n_sampled']} sampled "
            f"datasets labeled in both runs (seed {res['seed']}).")
    lines = [head]
    for key, label in (("task_status", "task status (usable / multi / uninformative)"),
                       ("informative_vs_uninformative", "informative vs uninformative"),
                       ("skill_when_both_informative", "skill, when both runs say informative"),
                       ("camera_role_per_key", "camera role, per camera key")):
        f = res[key]
        kappa = f"kappa {f['kappa']}" if f.get("kappa") is not None else (f.get("kappa_note") or "")
        lines.append(f"  {label}: {_pct(f['raw_agreement'])} of {f['n']:,}; {kappa}")
    t = res["task_canonical_similar"]
    lines.append(f"  canonical task similar ({t['rule']}): {_pct(t['share'])} of {t['n']:,}")
    lines.append("This is consistency between two agent runs, not correctness (see the human audit).")
    return "\n".join(lines)


def _cmd(args: argparse.Namespace) -> int:
    res = run(Path(args.data_dir), Path(args.answers), Path(args.sample), Path(args.out_dir))
    print(render_text(res))
    return 0


def add_parser(sub: Any) -> None:
    p = sub.add_parser("agree", help="agreement between two independent agent labeling runs")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--answers", default="data/answers-r4", help="second run's answer files")
    p.add_argument("--sample", default="data/batches-r4/SAMPLE.json", help="seeded sample (repo_ids, seed)")
    p.add_argument("--out-dir", default="data/agreement")
    p.set_defaults(func=_cmd)
