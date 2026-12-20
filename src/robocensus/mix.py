"""Mix: an honest, same-robot training mix from RoboCensus records.

lerobot 0.7.1 cannot train on several datasets at once (``datasets/factory.py:206``), so a Mix
is: pick the largest group of datasets whose features are identical, merge them into one repo
with ``lerobot-edit-dataset`` and train on that repo. Every flag printed here was read in the
lerobot 0.7.1 source; see ``docs/lerobot-0.7.1-notes.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEROBOT_VERSION = "0.7.1"
DEFAULT_POLICY_PATH = "lerobot/smolvla_base"
SUPPORTED_CODEBASE_MAJOR = "v3"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_EVAL_TOKEN_RE = re.compile(r"evals?\d*|evaluations?\d*")
EVAL_DETAIL = "looks like a policy evaluation rollout, not demonstrations"
_POLICY_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._/-]{0,199}$")

SRC_MERGE = "lerobot/scripts/lerobot_edit_dataset.py:292-299,356-368,505-548"
SRC_MODIFY = "lerobot/scripts/lerobot_edit_dataset.py:308-314,587-634"
SRC_TRAIN = (
    "lerobot/configs/default.py:37; configs/parser.py:45; configs/train.py:152-153,245,384-392; "
    "configs/policies.py:75-76"
)


@dataclass(frozen=True)
class FeatureSignature:
    robot_type: str | None
    fps: Any
    cameras: tuple[tuple[str, tuple[int, ...]], ...]
    state_dim: int | None
    action_dim: int | None
    joint_names: tuple[str, ...] | None
    # Optional fingerprint of the full normalized `features` dict, if the harvest records it.
    # Measured 2026-12-20: merge rejected two datasets equal in every field above because one had a
    # per-feature "fps" key and the other did not (data/mix-proof.json).
    merge_key: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "robot_type": self.robot_type,
            "fps": self.fps,
            "cameras": {k: list(v) for k, v in self.cameras},
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "joint_names": list(self.joint_names) if self.joint_names is not None else None,
            "merge_key": self.merge_key,
        }


def feature_signature(record: dict) -> FeatureSignature:
    """The fields lerobot's merge compares that RoboCensus records carry (aggregate.py:123-157)."""
    cams = record.get("cameras") or {}
    names = record.get("joint_names")
    return FeatureSignature(
        robot_type=record.get("robot_type"),
        fps=record.get("fps"),
        cameras=tuple(sorted((str(k), tuple(v or ())) for k, v in cams.items())),
        state_dim=record.get("state_dim"),
        action_dim=record.get("action_dim"),
        joint_names=tuple(names) if names is not None else None,
        merge_key=record.get("features_merge_key"),
    )


def _difference(sig: FeatureSignature, ref: FeatureSignature) -> tuple[str, str]:
    if sig.robot_type != ref.robot_type:
        return "different_robot_type", f"robot_type {sig.robot_type!r} != {ref.robot_type!r}"
    if sig.fps != ref.fps:
        return "different_fps", f"fps {sig.fps} != {ref.fps}"
    if sig.cameras != ref.cameras:
        mine = ", ".join(f"{k}{list(v)}" for k, v in sig.cameras) or "none"
        return "different_cameras", f"cameras {mine} differ from the mix"
    if (sig.state_dim, sig.action_dim, sig.joint_names) == (ref.state_dim, ref.action_dim, ref.joint_names):
        return "different_feature_schema", f"features_merge_key {sig.merge_key!r} != {ref.merge_key!r}"
    return (
        "different_state_action",
        (f"state/action dims {sig.state_dim}/{sig.action_dim} or joint names differ from "
        f"{ref.state_dim}/{ref.action_dim}"),
    )


def _check_name(value: str, what: str) -> None:
    if not isinstance(value, str) or not _NAME_RE.match(value):
        raise ValueError(f"invalid {what}: {value!r} (letters, digits, '.', '_', '-'; no '/')")


def looks_like_eval(repo_id: str) -> bool:
    """True if the repo name has an 'eval' token (eval_x, x_eval_y, x-eval-y, evaluation...)."""
    name = repo_id.split("/", 1)[-1].lower()
    return any(_EVAL_TOKEN_RE.fullmatch(tok) for tok in re.split(r"[^a-z0-9]+", name) if tok)


def _pre_exclusion(
    r: dict,
    skill: str | None,
    include_uninformative: bool,
    loadable: dict[str, dict],
    load_date: str,
    include_evals: bool = False,
) -> tuple[str, str] | None:
    """Reason a dataset cannot be in any mix, before grouping; None if it is eligible."""
    if not _REPO_ID_RE.match(str(r.get("repo_id", ""))):
        return "invalid_repo_id", f"not an owner/name repo id: {r.get('repo_id')!r}"
    if not r.get("loads_meta", False):
        return "meta_unreadable", f"meta/info.json did not load: {r.get('error') or 'unknown error'}"
    version = r.get("codebase_version")
    if not (isinstance(version, str) and version.startswith(SUPPORTED_CODEBASE_MAJOR)):
        return (
            "unsupported_codebase_version",
            (f"codebase_version {version!r}; lerobot {LEROBOT_VERSION} reads v3.x only "
            "(BackwardCompatibilityError). Convert with: python -m lerobot.scripts.convert_dataset_v21_to_v30"),
        )
    load = loadable.get(r["repo_id"])
    if load is not None and not load.get("ok"):
        return "failed_load_check", f"failed to load on {load_date}: {load.get('error') or 'unknown error'}"
    if not include_evals and looks_like_eval(r["repo_id"]):
        return "eval_rollout", EVAL_DETAIL
    if skill is not None and r.get("skill") != skill:
        return "off_target", f"skill {r.get('skill')!r} is not {skill!r}"
    if r.get("task_status") == "uninformative" and not include_uninformative:
        return "uninformative_task", f"task text {r.get('tasks')!r} does not say what is done; send to lerobot-annotate"
    return None


def _choose_group(
    eligible: list[dict], robot_type: str | None
) -> tuple[FeatureSignature | None, list[dict]]:
    groups: dict[FeatureSignature, list[dict]] = {}
    for r in eligible:
        groups.setdefault(feature_signature(r), []).append(r)
    if robot_type is not None:
        groups = {s: g for s, g in groups.items() if s.robot_type == robot_type}
    if not groups:
        return None, []

    def rank(item: tuple[FeatureSignature, list[dict]]) -> tuple:
        _, g = item
        eps = sum(int(x.get("total_episodes") or 0) for x in g)
        frames = sum(int(x.get("total_frames") or 0) for x in g)
        first = min(x["repo_id"] for x in g)
        return (-len(g), -eps, -frames, first)

    sig, group = min(groups.items(), key=rank)
    return sig, sorted(group, key=lambda x: x["repo_id"])


def _task_replacements(included: list[dict], caveats: list[str]) -> dict[str, str]:
    proposed: dict[str, set[str]] = {}
    for r in included:
        canonical = r.get("task_canonical")
        tasks = r.get("tasks") or []
        if r.get("task_status") != "usable" or not canonical:
            continue
        if int(r.get("n_tasks") or len(tasks)) > len(tasks):
            caveats.append(f"{r['repo_id']}: task list truncated in the census; its tasks are not rewritten.")
            continue
        for raw in tasks:
            if raw != canonical:
                proposed.setdefault(raw, set()).add(canonical)
    out: dict[str, str] = {}
    for raw in sorted(proposed):
        targets = proposed[raw]
        if len(targets) == 1:
            out[raw] = next(iter(targets))
        else:
            caveats.append(f"task {raw!r} maps to several canonical tasks {sorted(targets)}; left unchanged.")
    return out


_SAFE_LIST_FLAG = "--operation.repo_ids="


def _quote(arg: str) -> str:
    # Repo ids are validated by _REPO_ID_RE (no quotes, '$' or backticks), so the list flag can use
    # double quotes like the lerobot docstring (lerobot_edit_dataset.py:78-81). Everything else: shlex.
    if arg.startswith(_SAFE_LIST_FLAG):
        return f'{_SAFE_LIST_FLAG}"{arg[len(_SAFE_LIST_FLAG):]}"'
    return shlex.quote(arg)


def _cmd(argv: list[str]) -> str:
    return " ".join(_quote(a) for a in argv)


def _step(name: str, argv: list[str], source: str) -> dict:
    return {"name": name, "argv": argv, "command": _cmd(argv), "source_checked": True, "source": source}


def _recipe(
    included: list[dict], target: str, name: str, user: str, policy_path: str, caveats: list[str]
) -> list[dict]:
    if not included:
        return []
    steps: list[dict] = []
    replacements = _task_replacements(included, caveats) if len(included) >= 2 else {}
    if len(included) == 1:
        train_repo = included[0]["repo_id"]
        caveats.append("Only one compatible dataset: no merge; train on it directly (tasks not rewritten).")
    else:
        train_repo = target
        repo_list = repr([r["repo_id"] for r in included])
        merge = [
            "lerobot-edit-dataset",
            f"--new_repo_id={target}",
            "--operation.type=merge",
            f"--operation.repo_ids={repo_list}",
            f"--push_to_hub={'false' if replacements else 'true'}",
        ]
        steps.append(_step("merge", merge, SRC_MERGE))
        if replacements:
            rewrite = [
                "lerobot-edit-dataset",
                f"--repo_id={target}",
                "--operation.type=modify_tasks",
                f"--operation.task_replacements={json.dumps(replacements, ensure_ascii=False)}",
                "--push_to_hub=true",
            ]
            steps.append(_step("rewrite_tasks", rewrite, SRC_MODIFY))
    train = [
        "lerobot-train",
        f"--dataset.repo_id={train_repo}",
        f"--policy.path={policy_path}",
        f"--policy.repo_id={user}/{name}-policy",
        f"--output_dir=outputs/train/{name}",
        f"--job_name={name}",
    ]
    steps.append(_step("train", train, SRC_TRAIN))
    return steps


def _check_inputs(user: str, name: str, policy_path: str) -> None:
    _check_name(user, "user")
    _check_name(name, "mix name")
    if not _POLICY_RE.match(policy_path) or policy_path.startswith("-"):
        raise ValueError(f"invalid policy path: {policy_path!r}")


def recipe_for(
    group: list[dict], *, user: str, name: str, policy_path: str = DEFAULT_POLICY_PATH
) -> tuple[list[dict], list[str]]:
    """Recipe steps and caveats for a group already known to be merge-compatible.

    Used by `robocensus partners`: the same validated, shell-quoted merge + train steps as `robocensus mix`.
    Raises ValueError for an invalid user, name, policy path or repo id.
    """
    _check_inputs(user, name, policy_path)
    for r in group:
        if not _REPO_ID_RE.match(str(r.get("repo_id", ""))):
            raise ValueError(f"invalid repo id in the group: {r.get('repo_id')!r}")
    caveats: list[str] = []
    steps = _recipe(group, f"{user}/{name}", name, user, policy_path, caveats)
    if group:
        caveats.extend(_standard_caveats(feature_signature(group[0]), group))
    return steps, caveats


def plan_mix(
    records: list[dict],
    *,
    user: str,
    name: str,
    robot_type: str | None = None,
    skill: str | None = None,
    policy_path: str = DEFAULT_POLICY_PATH,
    include_uninformative: bool = False,
    loadable: dict | None = None,
    include_evals: bool = False,
) -> dict:
    """Build a Mix plan: included, excluded (each with a reason) and the shell recipe."""
    _check_inputs(user, name, policy_path)
    load_map = {x["repo_id"]: x for x in (loadable or {}).get("results", [])}
    load_date = (loadable or {}).get("date", "unknown date")
    load_version = (loadable or {}).get("lerobot_version", "unknown")

    excluded: list[dict] = []
    eligible: list[dict] = []
    for r in sorted(records, key=lambda x: str(x.get("repo_id", ""))):
        why = _pre_exclusion(r, skill, include_uninformative, load_map, load_date, include_evals)
        if why:
            excluded.append({"repo_id": r.get("repo_id"), "reason": why[0], "detail": why[1]})
        else:
            eligible.append(r)

    sig, group = _choose_group(eligible, robot_type)
    chosen = {r["repo_id"] for r in group}
    for r in eligible:
        if r["repo_id"] in chosen:
            continue
        if sig is None:
            reason = ("different_robot_type", f"robot_type {r.get('robot_type')!r} is not {robot_type!r}")
        else:
            reason = _difference(feature_signature(r), sig)
        excluded.append({"repo_id": r["repo_id"], "reason": reason[0], "detail": reason[1]})
    excluded.sort(key=lambda e: str(e["repo_id"]))

    included = []
    for r in group:
        load = load_map.get(r["repo_id"])
        stamp = f"verified loadable on {load_date} (lerobot {load_version})" if load else "not verified"
        included.append({
            "repo_id": r["repo_id"],
            "episodes": r.get("total_episodes"),
            "frames": r.get("total_frames"),
            "task": r.get("task_canonical") or (r.get("tasks") or [None])[0],
            "loadable": stamp,
        })

    target = f"{user}/{name}"
    caveats: list[str] = []
    steps = _recipe(group, target, name, user, policy_path, caveats)
    if group:
        caveats.extend(_standard_caveats(sig, group))
    return {
        "mix_name": name,
        "target_repo_id": target,
        "lerobot_version": LEROBOT_VERSION,
        "signature": sig.as_dict() if sig else None,
        "included": included,
        "excluded": excluded,
        "totals": {
            "datasets": len(included),
            "episodes": sum(int(d["episodes"] or 0) for d in included),
            "frames": sum(int(d["frames"] or 0) for d in included),
        },
        "recipe": {"steps": steps},
        "caveats": caveats,
        "training_utility": "not measured",
    }


def _standard_caveats(sig: FeatureSignature | None, group: list[dict]) -> list[str]:
    out = [
        "merge downloads every source dataset in full, videos included (lerobot_edit_dataset.py:527).",
        ("merge compares the full features dict (feature_utils.py:143), incl. dtypes, action names and "
        "per-feature keys such as 'fps' that the census may not record; seen on 2026-12-20. If it raises "
        "'Same features is expected', drop that dataset."),
        "Pushing needs a Hugging Face token with write access to the target repos.",
        "lerobot-train needs the training extra: pip install 'lerobot[training]==0.7.1' (seen 2026-12-20).",
    ]
    if sig is not None and sig.joint_names is None:
        out.append("Joint names are unknown for this group; merge may still reject a dataset.")
    if any(r.get("task_status") == "uninformative" for r in group):
        out.append("Some included datasets have uninformative task text; consider lerobot-annotate first.")
    return out


def render_steps(steps: list[dict]) -> list[str]:
    """Each step as a comment line plus its shell-quoted command, continued with backslashes."""
    lines: list[str] = []
    for s in steps:
        lines.append(f"  # {s['name']}  (source: {s['source']})")
        lines.append("  " + " \\\n      ".join(_quote(a) for a in s["argv"]))
    return lines


def render_text(plan: dict) -> str:
    lines = [f"Mix {plan['target_repo_id']} (lerobot {plan['lerobot_version']})"]
    t = plan["totals"]
    lines.append(f"Included: {t['datasets']} datasets, {t['episodes']} episodes, {t['frames']} frames")
    for d in plan["included"]:
        lines.append(f"  + {d['repo_id']}  [{d['loadable']}]  task: {d['task']}")
    lines.append(f"Excluded: {len(plan['excluded'])}")
    for e in plan["excluded"]:
        lines.append(f"  - {e['repo_id']}  {e['reason']}: {e['detail']}")
    lines.append("Recipe (flags checked against lerobot 0.7.1 source; one merge + 2 training steps run in data/mix-proof.json):" if plan["recipe"]["steps"] else "No recipe.")
    lines.extend(render_steps(plan["recipe"]["steps"]))
    for c in plan["caveats"]:
        lines.append(f"Note: {c}")
    lines.append(f"Training utility: {plan['training_utility']}.")
    return "\n".join(lines)


def load_jsonl(path: Path) -> list[dict]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{n}: invalid JSON ({exc.msg})") from exc
    return out


def _run(args: argparse.Namespace) -> int:
    try:
        records = load_jsonl(Path(args.records))
        loadable = json.loads(Path(args.loadable).read_text(encoding="utf-8")) if args.loadable else None
        plan = plan_mix(
            records,
            user=args.user,
            name=args.name,
            robot_type=args.robot_type,
            skill=args.skill,
            policy_path=args.policy_path,
            include_uninformative=args.include_uninformative,
            loadable=loadable,
            include_evals=args.include_evals,
        )
    except (OSError, ValueError) as exc:
        print(f"robocensus mix: {exc}", file=sys.stderr)
        return 2
    if args.json:
        Path(args.json).write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_text(plan))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("mix", help="Plan a same-robot training mix with a verified lerobot recipe.")
    p.add_argument("--records", default="data/census.jsonl", help="census.jsonl (or facts.jsonl) path")
    p.add_argument("--user", required=True, help="your Hugging Face user or org")
    p.add_argument("--name", required=True, help="name of the merged dataset repo")
    p.add_argument("--robot-type", default=None, help="only consider this robot_type")
    p.add_argument("--skill", default=None, help="only consider datasets with this skill")
    p.add_argument("--policy-path", default=DEFAULT_POLICY_PATH, help="--policy.path for lerobot-train")
    p.add_argument("--loadable", default=None, help="loadable.json from the verify-mix workflow")
    p.add_argument("--include-uninformative", action="store_true", help="keep datasets with vague task text")
    p.add_argument("--include-evals", action="store_true", help="keep repos named like evaluation rollouts")
    p.add_argument("--json", default=None, help="also write the plan as JSON here")
    p.set_defaults(func=_run)
