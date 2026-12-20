"""`robocensus models-for` and `robocensus lineage`: the checkpoints in the model scan that fit a dataset, and a
checkpoint's family tree.

    robocensus models-for <dataset> | --robot <robot_type> [--top 10]
        Checkpoints whose interface fits, ranked by verdict (ready > ready_with_renames > fine_tune_only),
        then by link (trained on this dataset or a merge partner of it, per train_config.json; then a model
        card that declares it), then downloads. Also lists the models trained on the dataset.
    robocensus lineage <model>
        The base checkpoint chain (pretrained_path first, then the card's base_model; cycle guard, depth 8)
        and the fine-tunes of the model in the scan.

The scan is data/hub/models.jsonl.gz (`robocensus models scan`). Interface compatibility only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from robocensus import fit, fitcheck, fitspec, harvest, partners
from robocensus.fitspec import FitError

SCHEMA_FOR = "robocensus.models-for/v1"
SCHEMA_LINEAGE = "robocensus.lineage/v1"
DEFAULT_TOP = 10
MAX_TOP = 200
MAX_DEPTH = 8
FITTING = (fitcheck.READY, fitcheck.RENAMES, fitcheck.FINE_TUNE)
LINKS = ("trained_on_this", "trained_on_merge_partner", "card_declares_this", "card_declares_merge_partner", "none")


# --------------------------------------------------------------------------- models-for (pure core)


def _link(spec: fitspec.ModelSpec, target_ids: set[str], keys: set[str], by_id: Mapping[str, Mapping]) -> str:
    def partner(repo: str) -> bool:
        return bool(keys) and (by_id.get(repo.lower()) or {}).get("features_merge_key") in keys

    for strong, repos in ((True, spec.trained_on), (False, spec.declares)):
        prefix = "trained_on" if strong else "card_declares"
        if any(r.lower() in target_ids for r in repos):
            return f"{prefix}_this"
        if any(partner(r) for r in repos):
            return f"{prefix}_merge_partner"
    return "none"


def _entry(row: Mapping[str, Any], spec: fitspec.ModelSpec, result: Mapping[str, Any], link: str) -> dict[str, Any]:
    flagged = [r["code"] for r in result["reasons"] if r["level"] in (fitcheck.ADAPTS, fitcheck.WARNING)]
    return {"repo_id": row["repo_id"], "verdict": result["verdict"], "link": link, "policy_type": spec.policy_type,
            "downloads": row.get("downloads") or 0, "base_checkpoint": spec.is_base,
            "rename_map": result["rename_map"], "rename_guessed": result["rename_guessed"],
            "empty_cameras": result["empty_cameras"], "notes": flagged}


def rank(target: Mapping[str, Any], models: Sequence[Mapping[str, Any]], datasets: Sequence[Mapping[str, Any]],
         kind: str = "dataset") -> dict[str, Any]:
    """Check every scanned model against `target`; fitting ones ranked, plus counts."""
    by_id = {str(r.get("repo_id", "")).lower(): r for r in datasets}
    target_ids = {str(target.get("repo_id") or "").lower()} - {""}
    keys = {target["features_merge_key"]} if target.get("features_merge_key") else set()
    verdicts: Counter = Counter()
    fits, unreadable = [], 0
    for row in models:
        try:
            spec = fitspec.spec_from_row(row)
        except FitError:
            unreadable += 1
            continue
        trained = next((by_id[r.lower()] for r in spec.trained_on if r.lower() in by_id), None)
        result = fit.check(spec, target, trained=trained, target_kind=kind)
        verdicts[result["verdict"]] += 1
        if result["verdict"] in FITTING:
            fits.append(_entry(row, spec, result, _link(spec, target_ids, keys, by_id)))
    fits.sort(key=lambda e: (fitcheck.VERDICT_RANK[e["verdict"]], LINKS.index(e["link"]), -e["downloads"],
                             e["repo_id"]))
    return {"models_scanned": len(models), "unreadable": unreadable, "fits_total": len(fits),
            "by_verdict": {v: verdicts.get(v, 0) for v in fitcheck.VERDICT_RANK}, "ranked": fits}


def trained_on(target_id: str | None, models: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Models that name the dataset: in train_config.json (strong) or in the model card (weak)."""
    if not target_id:
        return []
    low, out = target_id.lower(), []
    for row in models:
        strong = any(r.lower() == low for r in fitspec._str_list(row.get("train_dataset")))
        weak = any(r.lower() == low for r in fitspec._str_list(row.get("card_datasets")))
        if strong or weak:
            out.append({"repo_id": row["repo_id"], "link": "train_config" if strong else "card",
                        "policy_type": row.get("policy_type"), "downloads": row.get("downloads") or 0})
    return sorted(out, key=lambda e: (e["link"] != "train_config", -e["downloads"], e["repo_id"]))


def models_for(dataset_id: str | None, *, robot_type: str | None = None, data_dir: Path = Path("data"),
               offline: bool = False, top: int = DEFAULT_TOP) -> dict[str, Any]:
    if (dataset_id is None) == (robot_type is None):
        raise FitError("give a dataset repo id or --robot, not both")
    models = fitspec.model_rows(data_dir)
    if not models:
        raise FitError(f"no model scan at {data_dir / fitspec.MODELS_PATH}; run `robocensus models scan` first")
    if dataset_id is not None:
        target, source = fitspec.load_dataset(partners.check_repo_id(dataset_id), data_dir, offline)
        kind = "dataset"
    else:
        target, source = fit.robot_target(str(robot_type), data_dir)
        kind = "robot"
    datasets, _ = fitspec.dataset_rows(data_dir)
    ranked = rank(target, models, datasets, kind)
    top_n = max(1, min(top, MAX_TOP))
    top_list = ranked.pop("ranked")[:top_n]
    trained = trained_on(target.get("repo_id"), models)
    readable = int(ranked.get("models_scanned", 0)) - int(ranked.get("unreadable", 0))
    return {"schema": SCHEMA_FOR, "target": fit._target_summary(target, source, kind), **ranked,
            "configs_readable": readable, "top": top_list,
            "trained_on_this": trained,
            "trained_on_this_counts": dict(Counter(str(t.get("link")) for t in trained)), "top_n": top_n,
            "ranking": "verdict, then link (train_config.json before model card; this dataset before a merge "
                       "partner), then downloads", "scope": fit.SCOPE, "policy_performance": "not measured"}


# --------------------------------------------------------------------------- lineage


def parent_of(row: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """(parent repo, how it is named): pretrained_path when it names a Hub repo, else the card's base_model."""
    for key, via in (("pretrained_path", "pretrained_path"), ("base_model", "card base_model")):
        repo = fitspec.hub_id(row.get(key))
        if repo:
            return repo, via
    return None, None


def _hop(repo: str, via: str, row: Mapping[str, Any] | None) -> dict[str, Any]:
    return {"repo_id": repo, "via": via, "in_scan": row is not None, "policy_type": (row or {}).get("policy_type"),
            "trained_on": list(fitspec._str_list((row or {}).get("train_dataset")))}


def _live_row(repo: str, data_dir: Path, hub: harvest.Hub | None) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return fitspec.load_model(repo, data_dir, offline=False, hub=hub)[0], None
    except FitError as exc:
        return None, str(exc)


def chain(row: Mapping[str, Any], models: Sequence[Mapping[str, Any]], data_dir: Path, offline: bool,
          hub: harvest.Hub | None = None) -> tuple[list[dict[str, Any]], str]:
    hops: list[dict[str, Any]] = []
    seen = {str(row["repo_id"]).lower()}
    current: Mapping[str, Any] | None = row
    while current is not None:
        repo, via = parent_of(current)
        if repo is None:
            return hops, "no parent named (pretrained_path is empty or a local path; no card base_model)"
        if repo.lower() in seen:
            return hops, f"cycle: {repo} is already in the chain"
        if len(hops) >= MAX_DEPTH:
            return hops, f"depth cap of {MAX_DEPTH} reached"
        seen.add(repo.lower())
        current = fitspec.find_row(models, repo)
        why = None
        if current is None and not offline:
            current, why = _live_row(repo, data_dir, hub)
        hops.append(_hop(repo, str(via), current))
        if current is None:
            return hops, f"{repo}: not in the model scan" + (f"; live read: {why}" if why else "")
    return hops, ""


def fine_tunes(repo: str, models: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    low, out = repo.lower(), []
    for row in models:
        parent, via = parent_of(row)
        if parent and parent.lower() == low:
            out.append({"repo_id": row["repo_id"], "via": via, "policy_type": row.get("policy_type"),
                        "downloads": row.get("downloads") or 0,
                        "trained_on": list(fitspec._str_list(row.get("train_dataset")))})
    return sorted(out, key=lambda e: (-e["downloads"], e["repo_id"]))


def lineage(model_id: str, *, data_dir: Path = Path("data"), offline: bool = False,
            top: int = 20) -> dict[str, Any]:
    model_id = partners.check_repo_id(model_id)
    models = fitspec.model_rows(data_dir)
    row, _, source = fitspec.load_model(model_id, data_dir, offline)
    hops, stopped = chain(row, models, data_dir, offline)
    children = fine_tunes(model_id, models)
    return {"schema": SCHEMA_LINEAGE, "model": {**_hop(row["repo_id"], "root", row), "source": source},
            "chain": hops, "stopped": stopped, "fine_tunes_total": len(children),
            "fine_tunes_by_via": dict(Counter(c["via"] for c in children).most_common()),
            "fine_tunes": children[: max(1, min(top, MAX_TOP))], "models_scanned": len(models),
            "scope": "Links as declared in config.json, train_config.json and model cards.",
            "policy_performance": "not measured"}


# --------------------------------------------------------------------------- text and CLI


def render_for(result: Mapping[str, Any]) -> str:
    t = result["target"]
    checked = result["models_scanned"] - result.get("unreadable", 0)
    verdicts = " · ".join(f"{v} {n:,}" for v, n in result["by_verdict"].items())
    lines = [(f"Checkpoints that fit {t.get('repo_id') or 'robot ' + str(t.get('robot_type'))}: "
              f"{result['fits_total']:,} of {checked:,} with a readable config "
              f"({result['models_scanned']:,} listed) · {verdicts}"),
             f"Ranked by {result['ranking']}."]
    for i, m in enumerate(result["top"], 1):
        extra = f" · rename {m['rename_map']}" + (" (guessed)" if m["rename_guessed"] else "") if m["rename_map"] else ""
        lines.append(f"  {i:>2}. {m['repo_id']} · {m['policy_type']} · {m['verdict']} · {m['link']} · "
                     f"{m['downloads']:,} downloads{extra}")
    trained = result["trained_on_this"]
    if trained:
        counts = " · ".join(f"{k} {n:,}" for k, n in result.get("trained_on_this_counts", {}).items())
        shown = trained[: int(result.get("top_n") or len(trained))]
        first = f"; first {len(shown)}" if len(shown) < len(trained) else ""
        lines.append(f"Trained on this dataset: {len(trained):,} ({counts}){first}:")
        lines += [f"  {m['repo_id']} ({m['link']}, {m['downloads']:,} downloads)" for m in shown]
    return "\n".join([*lines, result["scope"], fit.PERFORMANCE])


def render_lineage(result: Mapping[str, Any]) -> str:
    m = result["model"]
    lines = [f"Lineage of {m['repo_id']} ({m['policy_type']}):"]
    for depth, hop in enumerate(result["chain"], 1):
        where = "" if hop["in_scan"] else " (not in the model scan)"
        lines.append(f"  {'  ' * depth}↑ {hop['repo_id']} via {hop['via']}{where}")
    if result["stopped"]:
        lines.append(f"  chain ends: {result['stopped']}")
    via = " · ".join(f"{k} {n:,}" for k, n in (result.get("fine_tunes_by_via") or {}).items())
    lines.append(f"Fine-tunes among the {result['models_scanned']:,} listed models: {result['fine_tunes_total']:,}"
                 + (f" (named by {via})" if via else ""))
    lines += [f"  ↓ {f['repo_id']} via {f['via']} · {f['downloads']:,} downloads" for f in result["fine_tunes"]]
    return "\n".join([*lines, result["scope"], fit.PERFORMANCE])


def _emit(result: dict[str, Any], args: argparse.Namespace, render: Any) -> int:
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json == "-":
        print(text)
        return 0
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(render(result))
    return 0


def _run_for(args: argparse.Namespace) -> int:
    try:
        result = models_for(args.dataset, robot_type=args.robot, data_dir=Path(args.data_dir),
                            offline=args.offline, top=args.top)
    except (FitError, ValueError, OSError) as exc:
        print(f"robocensus models-for: {exc}", file=sys.stderr)
        return 1
    return _emit(result, args, render_for)


def _run_lineage(args: argparse.Namespace) -> int:
    try:
        result = lineage(args.model, data_dir=Path(args.data_dir), offline=args.offline, top=args.top)
    except (FitError, ValueError, OSError) as exc:
        print(f"robocensus lineage: {exc}", file=sys.stderr)
        return 1
    return _emit(result, args, render_lineage)


def _common(p: argparse.ArgumentParser, top: int) -> None:
    p.add_argument("--top", type=int, default=top, help="how many to list (default: %(default)s)")
    p.add_argument("--offline", action="store_true", help="never read the Hub; committed rows only")
    p.add_argument("--json", nargs="?", const="-", default=None, help="print JSON (or write it to PATH)")
    p.add_argument("--data-dir", default="data", help="data directory (default: %(default)s)")


def add_parser(sub: argparse._SubParsersAction) -> None:
    f = sub.add_parser("models-for", help="Checkpoints in the model scan that fit a dataset or a robot.",
                       description=__doc__.split("\n\n")[0])
    f.add_argument("dataset", nargs="?", default=None, help="dataset repo id (or use --robot)")
    f.add_argument("--robot", default=None, help="robot_type: its most common setup on the Hub")
    _common(f, DEFAULT_TOP)
    f.set_defaults(func=_run_for)
    g = sub.add_parser("lineage", help="A checkpoint's base chain and its fine-tunes in the model scan.")
    g.add_argument("model", help="model repo id")
    _common(g, 20)
    g.set_defaults(func=_run_lineage)
