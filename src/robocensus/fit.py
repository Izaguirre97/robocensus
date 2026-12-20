"""`robocensus fit`: does a LeRobot checkpoint fit a dataset's features, or the usual setup of a robot?

    robocensus fit <model> <dataset>            a checkpoint against a dataset
    robocensus fit <model> --robot <robot_type> against the most common configuration of that robot on the Hub
    robocensus fit --policy smolvla <dataset>   is my dataset ready to fine-tune SmolVLA (pi05, pi0; act = from scratch)

Verdicts: ready (the interface matches as is), ready_with_renames (only camera key names differ; the exact
`--rename_map` is printed), fine_tune_only (base checkpoints, padded dims, missing cameras or another fps:
fits when you fine-tune from it on the dataset), incompatible (with reasons and a fix where one exists).
Interface compatibility only: policy performance is not measured.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robocensus import fitcheck, fitspec, harvest, partners
from robocensus.fitcheck import BLOCKING, FINE_TUNE, INCOMPATIBLE, READY, RENAMES
from robocensus.fitspec import FitError, ModelSpec

SCHEMA = "robocensus.fit/v1"
SCOPE = "Interface compatibility only: metadata compared; no weights, data or video read."
PERFORMANCE = "Policy performance: not measured."
HEADLINES = {READY: "the interface matches as is",
             RENAMES: "the interface matches after renaming camera keys",
             FINE_TUNE: "fits by fine-tuning from this checkpoint on the dataset, not as is",
             INCOMPATIBLE: "the interface does not match"}
SCRATCH_POLICIES = ("act",)
RULE_ROBOT = "robocensus robot: record_like group"
RULE_ROBOT_CAMS = "robocensus robot: the layout most owners share among {n}-camera datasets"
RULE_GROUP = "largest merge group: same robot_type, fps and features_merge_key, most owners"
POLICY_CHOICES = (*fitspec.BASES, *SCRATCH_POLICIES)
LEVEL_TAGS = {fitcheck.BLOCKING: "BLOCK", fitcheck.ADAPTS: "TUNE", fitcheck.RENAME: "RENAME",
              fitcheck.WARNING: "WARN", fitcheck.INFO: "INFO"}
SCRATCH_SRC = "policies/act/configuration_act.py:164-166"
SAFE_POLICY_TYPE = re.compile(r"^[a-z0-9_]{1,40}$")  # printed inside a shell command


# --------------------------------------------------------------------------- one comparison (pure)


def check(spec: ModelSpec, ds: Mapping[str, Any], *, trained: Mapping[str, Any] | None = None,
          labels: Mapping[str, Any] | None = None, target_kind: str = "dataset") -> dict[str, Any]:
    plan = fitcheck.match_cameras(spec.cameras, ds.get("cameras") or {}, rescales=spec.rescales,
                                  slots=spec.is_base)
    repo = ds.get("repo_id") if target_kind == "dataset" else None
    reasons = [*(fitcheck.format_reasons(ds) if target_kind == "dataset" else []),
               *fitcheck.camera_reasons(spec, plan), *fitcheck.slot_reasons(spec, plan, ds),
               *fitcheck.dim_reasons(spec, ds),
               *fitcheck.fps_reasons(spec, ds, trained), *fitcheck.robot_reasons(ds, trained),
               *fitcheck.base_reasons(spec, repo), *fitcheck.task_reasons(spec, labels)]
    result = fitcheck.verdict(reasons, spec)
    empty = len(plan.missing) if spec.missing_cameras == fitspec.SKIPPED and result != INCOMPATIBLE else 0
    return {"verdict": result, "headline": HEADLINES[result], "reasons": [r.as_dict() for r in reasons],
            "rename_map": plan.rename_map, "rename_guessed": plan.ambiguous, "empty_cameras": empty,
            "commands": commands(spec, repo, result, plan.rename_map, empty, reasons)}


def _fix_only_by_scratch(reasons: Sequence[fitcheck.Reason]) -> bool:
    codes = {r.code for r in reasons if r.level == BLOCKING}
    return bool(codes) and "dataset_format" not in codes and "env_missing" not in codes


def commands(spec: ModelSpec, ds_repo: str | None, result: str, rename_map: Mapping[str, str], empty: int,
             reasons: Sequence[fitcheck.Reason]) -> list[str]:
    """lerobot 0.7.1 commands: fine-tune from the checkpoint, or train from scratch when it cannot fit.

    Every value pasted into a command comes from Hub data, so a value that is not a plain token gives no command.
    """
    if not ds_repo or not harvest.REPO_ID.match(ds_repo):
        return []
    if spec.policy_type is not None and not SAFE_POLICY_TYPE.match(spec.policy_type):
        return []
    if result != INCOMPATIBLE and not harvest.REPO_ID.match(spec.repo_id or ""):
        return []
    name = ds_repo.split("/", 1)[1]
    if result == INCOMPATIBLE:
        if spec.policy_type and _fix_only_by_scratch(reasons):
            return [(f"lerobot-train --policy.type={spec.policy_type} --dataset.repo_id={ds_repo} "
                    f"--policy.repo_id=YOUR_HF_USER/{spec.policy_type}-{name}")]
        return []
    parts = ["lerobot-train", f"--policy.path={spec.repo_id}", f"--dataset.repo_id={ds_repo}"]
    flag = fitcheck.rename_flag(rename_map)
    if flag:
        parts.append(flag)
    if empty:
        parts.append(f"--policy.empty_cameras={empty}")
    parts.append(f"--policy.repo_id=YOUR_HF_USER/{spec.policy_type or 'policy'}-{name}")
    return [" ".join(parts)]


def check_scratch(policy_type: str, ds: Mapping[str, Any], target_kind: str = "dataset") -> dict[str, Any]:
    """`--policy act`: what training ACT from scratch needs (an image or env state, an action, fps)."""
    reasons = fitcheck.format_reasons(ds) if target_kind == "dataset" else []
    hashes = ds.get("feature_hashes") if isinstance(ds.get("feature_hashes"), Mapping) else {}
    if not ds.get("cameras") and "observation.environment_state" not in hashes:
        reasons.append(fitcheck.Reason("camera_missing", BLOCKING, "ACT needs at least one camera or "
                                       f"observation.environment_state ({SCRATCH_SRC})"))
    if not isinstance(ds.get("action_dim"), int):
        reasons.append(fitcheck.Reason("action_missing", BLOCKING, "the dataset declares no action feature"))
    if not isinstance(ds.get("state_dim"), int):
        reasons.append(fitcheck.Reason("state_missing", fitcheck.INFO, "no observation.state: ACT trains "
                                       "without robot state"))
    if not isinstance(ds.get("fps"), (int, float)):
        reasons.append(fitcheck.Reason("fps_unknown", fitcheck.WARNING, "the dataset declares no fps"))
    result = INCOMPATIBLE if any(r.level == BLOCKING for r in reasons) else READY
    repo = ds.get("repo_id") if target_kind == "dataset" else None
    cmd = ([(f"lerobot-train --policy.type={policy_type} --dataset.repo_id={repo} "
            f"--policy.repo_id=YOUR_HF_USER/{policy_type}-{repo.split('/', 1)[1]}")] if repo and result == READY else [])
    headline = ("the dataset has what training ACT from scratch needs" if result == READY
                else "the dataset lacks what training ACT from scratch needs")
    return {"verdict": result, "headline": headline, "reasons": [r.as_dict() for r in reasons], "rename_map": {},
            "rename_guessed": False, "empty_cameras": 0, "commands": cmd}


# --------------------------------------------------------------------------- targets


def training_row(spec: ModelSpec, data_dir: Path, offline: bool,
                 hub: harvest.Hub | None = None) -> dict[str, Any] | None:
    """The row of the dataset the checkpoint was trained on (train_config.json), read live if needed."""
    rows, _ = fitspec.dataset_rows(data_dir)
    for repo in spec.trained_on:
        row = fitspec.find_row(rows, repo)
        if row is not None and row.get("loads_meta"):
            return row
    if offline or not spec.trained_on:
        return None
    try:
        return fitspec.load_dataset(spec.trained_on[0], data_dir, offline=False, hub=hub)[0]
    except FitError:
        return None


def _largest_group(rows: Sequence[Mapping[str, Any]], robot: str) -> dict[str, Any] | None:
    groups: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("loads_meta") and r.get("robot_type") == robot and partners._is_v3(r) and r.get("features_merge_key"):
            groups[(r.get("fps"), r["features_merge_key"])].append(r)
    if not groups:
        return None
    members = max(groups.values(), key=lambda g: (len({str(m["repo_id"]).split("/")[0] for m in g}), len(g)))
    top = max(members, key=lambda r: (r.get("downloads") or 0, str(r["repo_id"])))
    return {"fps": top.get("fps"), "cameras": top.get("cameras") or {}, "state_dim": top.get("state_dim"),
            "action_dim": top.get("action_dim"), "joins_datasets": len(members), "copy_features_from": top["repo_id"],
            "feature_hashes": top.get("feature_hashes")}


def robot_target(robot_type: str, data_dir: Path, cameras_n: int | None = None) -> tuple[dict[str, Any], str]:
    """A dataset-like row for the most common configuration of `robot_type` (robocensus robot's record_like group)."""
    rows, source = fitspec.dataset_rows(data_dir)
    names = Counter(r["robot_type"] for r in rows if r.get("loads_meta") and isinstance(r.get("robot_type"), str))
    match = [n for n in names if n.lower() == robot_type.strip().lower()]
    if not match:
        raise FitError(f"no dataset in {source} declares robot_type {robot_type!r}")
    robot = max(match, key=lambda n: names[n])
    try:
        prof = importlib.import_module("robocensus.robot").profile(rows, robot, (), source)
        same_n = [o for o in prof.get("record_like_by_camera_count") or [] if o["cameras_n"] == cameras_n]
        group, rule = (same_n[0], RULE_ROBOT_CAMS.format(n=cameras_n)) if same_n else (prof["record_like"], RULE_ROBOT)
    except ModuleNotFoundError:
        group = None
    if not group:
        group, rule = _largest_group(rows, robot), RULE_GROUP
    if group is None:
        raise FitError(f"no readable v3.x dataset with a merge key declares robot_type {robot!r}")
    example = fitspec.find_row(rows, group["copy_features_from"]) or {}
    return {"repo_id": None, "robot_type": robot, "codebase_version": "v3.0", "loads_meta": True,
            "fps": group["fps"], "cameras": group["cameras"], "state_dim": group["state_dim"],
            "action_dim": group["action_dim"], "feature_hashes": example.get("feature_hashes"),
            "features_merge_key": example.get("features_merge_key"),
            "group_datasets": group.get("joins_datasets"), "group_rule": rule,
            "example": group["copy_features_from"]}, source


# --------------------------------------------------------------------------- assemble


def _model_summary(spec: ModelSpec, source: str, trained: Mapping[str, Any] | None,
                   revision: Any = None) -> dict[str, Any]:
    return {"repo_id": spec.repo_id, "source": source, "revision": revision, "policy_type": spec.policy_type,
            "cameras": {k: list(v) for k, v in sorted(spec.cameras.items())}, "state_dim": spec.state_dim,
            "action_dim": spec.action_dim, "base_checkpoint": spec.is_base, "trained_on": list(spec.trained_on),
            "declares": list(spec.declares), "ships_normalization_stats": spec.ships_stats,
            "training_dataset": {k: (trained or {}).get(k) for k in ("repo_id", "fps", "robot_type")} if trained else None}


def _target_summary(ds: Mapping[str, Any], source: str, kind: str) -> dict[str, Any]:
    keys = ("repo_id", "revision", "robot_type", "fps", "codebase_version", "state_dim", "action_dim",
            "group_datasets", "group_rule", "example")
    return {"kind": kind, "source": source, **{k: ds.get(k) for k in keys}, "cameras": dict(ds.get("cameras") or {})}


def envelope(model: dict[str, Any] | None, target: dict[str, Any], body: Mapping[str, Any]) -> dict[str, Any]:
    return {"schema": SCHEMA, "lerobot_version": fitspec.LEROBOT_VERSION,
            "checked_at": datetime.now(UTC).strftime("%Y-%m-%d"), "model": model, "target": target, **body,
            "rename_map_source": fitcheck.SRC_RENAME, "scope": SCOPE, "policy_performance": "not measured"}


def run_fit(model_id: str | None, *, dataset_id: str | None = None, robot_type: str | None = None,
            policy: str | None = None, data_dir: Path = Path("data"), offline: bool = False,
            hub: harvest.Hub | None = None) -> dict[str, Any]:
    """Fit a checkpoint (or a `--policy` shortcut) against a dataset or a robot type. Raises FitError."""
    if (dataset_id is None) == (robot_type is None):
        raise FitError("give a dataset repo id or --robot, not both")
    if dataset_id is not None:
        ds, dsource = fitspec.load_dataset(partners.check_repo_id(dataset_id), data_dir, offline, hub)
        kind = "dataset"
    elif policy in SCRATCH_POLICIES:
        ds, dsource = robot_target(str(robot_type), data_dir)
        kind = "robot"
    if policy in SCRATCH_POLICIES:
        return envelope({"repo_id": None, "policy_type": policy, "from_scratch": True},
                        _target_summary(ds, dsource, kind), check_scratch(policy, ds, kind))
    model_id = fitspec.BASES[policy] if policy else partners.check_repo_id(str(model_id))
    row, extras, msource = fitspec.load_model(model_id, data_dir, offline, hub)
    spec = fitspec.spec_from_row(row, extras)
    if dataset_id is None:  # compare with the shared layout that has as many cameras as the policy reads
        ds, dsource = robot_target(str(robot_type), data_dir, cameras_n=len(spec.cameras) or None)
        kind = "robot"
    target = _target_summary(ds, dsource, kind)
    trained = training_row(spec, data_dir, offline, hub)
    labels = fitspec.find_row(fitspec.census_records(data_dir), dataset_id) if dataset_id else None
    body = check(spec, ds, trained=trained, labels=labels, target_kind=kind)
    return envelope(_model_summary(spec, msource, trained, row.get("revision")), target, body)


# --------------------------------------------------------------------------- text


def _cams(cameras: Mapping[str, Any]) -> str:
    return ", ".join(f"{k.removeprefix('observation.images.')} {'x'.join(map(str, v or []))}"
                     for k, v in sorted(cameras.items())) or "no cameras"


def _model_line(m: Mapping[str, Any] | None) -> str:
    if not m or m.get("from_scratch"):
        return f"  model    {(m or {}).get('policy_type')} trained from scratch (no checkpoint)"
    links = []
    if m["trained_on"]:
        links.append(f"trained on {', '.join(m['trained_on'])} (train_config.json)")
    if m["declares"]:
        links.append(f"card declares {', '.join(m['declares'])}")
    base = " · base checkpoint" if m["base_checkpoint"] else ""
    return (f"  model    {m['policy_type']}{base} · cameras {_cams(m['cameras'])} · state {m['state_dim']} · "
            f"action {m['action_dim']}" + (f" · {'; '.join(links)}" if links else ""))


def _target_line(t: Mapping[str, Any]) -> str:
    what = "dataset " if t["kind"] == "dataset" else "robot   "
    n_cams = len(t.get("cameras") or {})
    which = f"most common {n_cams}-camera setup" if "-camera datasets" in str(t.get("group_rule")) else "most common setup"
    group = (f" · {which}: {t['group_datasets']} datasets, e.g. {t['example']}"
             if t["kind"] == "robot" else f" · {t.get('codebase_version')}")
    return (f"  {what}{t.get('robot_type')} · {t.get('fps')} fps · cameras {_cams(t['cameras'])} · state "
            f"{t.get('state_dim')} · action {t.get('action_dim')}{group}  ({t['source']})")


def render_text(result: Mapping[str, Any]) -> str:
    t, m = result["target"], result["model"] or {}
    head = m.get("repo_id") or f"{m.get('policy_type')} (from scratch)"
    lines = [f"RoboCensus fit: {head} → {t.get('repo_id') or 'robot ' + str(t.get('robot_type'))}",
             f"Verdict: {result['verdict']}: {result['headline']}.", _model_line(result["model"]), _target_line(t)]
    for r in result["reasons"]:
        lines.append(f"  [{LEVEL_TAGS[r['level']]:<6}] {r['text']}")
        if r["fix"]:
            lines.append(f"           fix: {r['fix']}")
    if result["commands"]:
        lines.append(f"Command (lerobot {result['lerobot_version']}; --rename_map: {result['rename_map_source']}):")
        lines += [f"  {c}" for c in result["commands"]]
    return "\n".join([*lines, result["scope"], PERFORMANCE])


# --------------------------------------------------------------------------- CLI


def _targets(args: argparse.Namespace) -> tuple[str | None, str | None]:
    repos = list(args.repos)
    need = (0 if args.policy else 1) + (0 if args.robot else 1)
    if len(repos) != need:
        raise FitError("usage: robocensus fit <model> <dataset> | <model> --robot <type> | --policy <name> <dataset>")
    model = None if args.policy else repos.pop(0)
    return model, (repos[0] if repos else None)


def _run(args: argparse.Namespace) -> int:
    try:
        model, dataset = _targets(args)
        result = run_fit(model, dataset_id=dataset, robot_type=args.robot, policy=args.policy,
                         data_dir=Path(args.data_dir), offline=args.offline)
    except (FitError, ValueError, OSError) as exc:
        print(f"robocensus fit: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json == "-":
        print(text)
        return 0
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(render_text(result))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("fit", help="Does a LeRobot checkpoint fit a dataset or a robot? (interface only)",
                       description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog=__doc__.split("\n\n", 1)[1])
    p.add_argument("repos", nargs="*", metavar="REPO", help="<model> <dataset>, or <dataset> with --policy")
    p.add_argument("--robot", default=None, help="robot_type instead of a dataset (the setup most owners share, with as many cameras as the policy)")
    p.add_argument("--policy", choices=POLICY_CHOICES, default=None,
                   help="check against a base checkpoint (smolvla, pi05, pi0) or ACT from scratch")
    p.add_argument("--offline", action="store_true", help="never read the Hub; committed rows only")
    p.add_argument("--json", nargs="?", const="-", default=None, help="print JSON (or write it to PATH)")
    p.add_argument("--data-dir", default="data", help="data directory (default: %(default)s)")
    p.set_defaults(func=_run)
