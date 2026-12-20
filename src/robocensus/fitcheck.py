"""Checkpoint ↔ dataset interface checks for `robocensus fit` (pure: a model spec and rows in, verdict out).

Adapted from the builder's earlier interface-check prototype, cut to what public metadata supports: cameras (missing, extra,
shape, renames), state and action dimensions, fps, robot type, base checkpoints that adapt at fine-tune
(`empty_cameras`, padded dims). Each lerobot behaviour cited here was read in the lerobot 0.7.1 source.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from robocensus import featurediff, partners
from robocensus.fitspec import LANGUAGE_POLICIES, MASKED, SKIPPED, ModelSpec
from robocensus.taskrule import is_uninformative
from robocensus.validate import SO_FAMILY, SO_MODELS, normalize_robot, role_heuristic

READY, RENAMES, FINE_TUNE, INCOMPATIBLE = "ready", "ready_with_renames", "fine_tune_only", "incompatible"
VERDICT_RANK = {READY: 0, RENAMES: 1, FINE_TUNE: 2, INCOMPATIBLE: 3}
BLOCKING, ADAPTS, RENAME, WARNING, INFO = "blocking", "fine_tune", "rename", "warning", "info"
FPS_TOLERANCE = 0.10
SRC_RENAME = ("configs/train.py:220,343-347; configs/eval.py:43; rollout/configs.py:343; "
              "policies/factory.py:285-287,343-344")
SRC_OUTPUTS = "policies/factory.py:346-347; scripts/lerobot_train.py:654-680"
SRC_SKIPPED = "policies/smolvla/modeling_smolvla.py:385-430"
SRC_MASKED = "policies/pi0/modeling_pi0.py:1009,1053; pi05/modeling_pi05.py:1370,1427"
SRC_QUANTILES = "processor/normalize_processor.py:389-394; scripts/augment_dataset_quantile_stats.py"
SAFE_KEY = re.compile(r"^[A-Za-z0-9_.\-/]+$")
# Behaviours reported upstream (issues read on 2026-12-20), not read in the 0.7.1 source like the SRC_* above.
SRC_SLOT_SHIFT = "lerobot issue #5118, open on 2026-12-20"
SRC_KEEPS_INPUTS = "lerobot issue #4517"
SLOT_SHIFT_TYPES = ("smolvla", "pi0", "pi05")
BASIS_SLOT = "base checkpoint slot, filled in order: a wrist camera takes a wrist-named slot, scene cameras the others"
BASIS_SLOT_ROLE = "base checkpoint slot, though its name says another camera role: check the view"
BASIS_GUESS = "same format, and the key names say nothing more: confirm which view is which"


@dataclass(frozen=True)
class Reason:
    code: str
    level: str
    text: str
    fix: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "level": self.level, "text": self.text, "fix": self.fix}


@dataclass(frozen=True)
class CameraPlan:
    same: tuple[str, ...]
    renames: tuple[tuple[str, str, str], ...]  # (dataset key, policy key, basis)
    missing: tuple[str, ...]                   # policy cameras with no dataset camera
    unused: tuple[str, ...]                    # dataset cameras the policy does not read
    shape_diff: tuple[tuple[str, tuple, tuple], ...]
    role_skipped: tuple[tuple[str, str], ...]
    ambiguous: bool

    @property
    def rename_map(self) -> dict[str, str]:
        return {src: dst for src, dst, _ in self.renames}


# --------------------------------------------------------------------------- cameras


def _shape(value: Any) -> tuple:
    ok = isinstance(value, list) and len(value) == 3 and all(isinstance(v, int) for v in value)
    return tuple(value) if ok else ()


def _fmt(shape: tuple, rescales: bool) -> tuple:
    if not shape:
        return ("unknown",)
    return (shape[2],) if rescales else shape


def _role_free(ts: Sequence[str], gs: Sequence[str]) -> list[tuple[str, str]]:
    """Pair sorted `ts` with a permutation of `gs` that calls no wrist camera a scene camera, if any."""
    n = min(len(ts), len(gs))
    perms = itertools.permutations(sorted(gs), n) if len(gs) <= featurediff.MAX_PERMUTED else [sorted(gs)[:n]]
    for perm in perms:
        pairs = list(zip(sorted(ts)[:n], perm, strict=True))
        if not any(featurediff.role_conflict(t, g) for t, g in pairs):
            return pairs
    return []


def _slot_renames(ds: Sequence[str], slots: Sequence[str]) -> list[tuple[str, str, str]]:
    wrist = [s for s in sorted(slots) if role_heuristic(s) == "wrist"]
    other = [s for s in sorted(slots) if role_heuristic(s) != "wrist"]
    out = []
    wrist_first = bool(wrist)  # wrist cameras claim wrist slots; with generic slots, scene cameras go first
    for cam in sorted(ds, key=lambda k: ((role_heuristic(k) == "wrist") != wrist_first, k)):
        pool = wrist if role_heuristic(cam) == "wrist" and wrist else (other or wrist)
        if pool:
            slot = pool.pop(0)
            other_role = wrist_first and (role_heuristic(cam) == "wrist") != (role_heuristic(slot) == "wrist")
            out.append((cam, slot, BASIS_SLOT_ROLE if other_role else BASIS_SLOT))
    return out


def _renames_by_format(left_d: list[str], left_m: list[str], ds_cams: Mapping, model_cams: Mapping,
                       rescales: bool) -> tuple[list, list, bool]:
    by_d: dict[tuple, list[str]] = defaultdict(list)
    by_m: dict[tuple, list[str]] = defaultdict(list)
    for k in left_d:
        by_d[_fmt(_shape(ds_cams[k]), rescales)].append(k)
    for k in left_m:
        by_m[_fmt(model_cams[k], rescales)].append(k)
    renames, skipped, guessed = [], [], False
    for f in sorted(set(by_d) & set(by_m), key=str):
        found, ambiguous, _, _ = featurediff._match_same_format(by_d[f], by_m[f])
        for r in found:
            if featurediff.role_conflict(r.source, r.target):
                skipped.append((r.source, r.target))
            else:
                renames.append((r.source, r.target, r.basis))
        for ts, gs in ambiguous:
            pairs = _role_free(ts, gs)
            guessed = guessed or bool(pairs)
            renames += [(t, g, BASIS_GUESS) for t, g in pairs]
    return renames, skipped, guessed


def match_cameras(model_cams: Mapping[str, tuple[int, int, int]], ds_cams: Mapping[str, Any], *,
                  rescales: bool, slots: bool = False) -> CameraPlan:
    """Same keys first, then renames: by format and key name (featurediff), or by slot for base checkpoints."""
    common = sorted(set(model_cams) & set(ds_cams))
    same = tuple(k for k in common if _shape(ds_cams[k]) == model_cams[k])
    diff = tuple((k, model_cams[k], _shape(ds_cams[k])) for k in common if k not in same)
    left_m = sorted(set(model_cams) - set(ds_cams))
    left_d = sorted(set(ds_cams) - set(model_cams))
    if slots:
        renames, skipped, guessed = _slot_renames(left_d, left_m), [], False
    else:
        renames, skipped, guessed = _renames_by_format(left_d, left_m, ds_cams, model_cams, rescales)
    used_d, used_m = {r[0] for r in renames}, {r[1] for r in renames}
    return CameraPlan(same=same, renames=tuple(sorted(renames)), shape_diff=diff,
                      missing=tuple(k for k in left_m if k not in used_m),
                      unused=tuple(k for k in left_d if k not in used_d),
                      role_skipped=tuple(sorted(skipped)), ambiguous=guessed)


def _hw(shape: Sequence[int]) -> str:
    return "x".join(str(v) for v in shape) if shape else "unknown shape"


def camera_reasons(spec: ModelSpec, plan: CameraPlan) -> list[Reason]:
    out: list[Reason] = []
    for key, mine, theirs in plan.shape_diff:
        resized = spec.rescales and theirs and mine[2] == theirs[2]
        text = f"camera {key}: the policy was configured for {_hw(mine)}, the dataset has {_hw(theirs)}"
        out.append(Reason("camera_shape", WARNING, text + "; the policy resizes images") if resized else
                   Reason("camera_shape", BLOCKING, text, "record at the policy's resolution, or train a new "
                          f"policy on this dataset (--policy.type={spec.policy_type})"))
    if plan.renames:
        pairs = "; ".join(f"{src} → {dst} ({basis})" for src, dst, basis in plan.renames)
        out.append(Reason("camera_rename", RENAME, f"camera keys differ: {pairs}", rename_flag(plan.rename_map)))
    for src, dst in plan.role_skipped:
        out.append(Reason("camera_role", WARNING, f"{src} has the format of {dst}, but the key names say a "
                          f"{role_heuristic(src)} and a {role_heuristic(dst)} camera: no rename proposed"))
    out += _missing_reasons(spec, plan)
    out += _slot_shift_reasons(spec, plan)
    if plan.unused:
        out.append(Reason("camera_unused", INFO, f"the policy does not read {', '.join(plan.unused)}: fine-tuning "
                          f"keeps the checkpoint's input features, so training ignores them without a warning "
                          f"({SRC_KEEPS_INPUTS})"))
    return out


def _slot_shift_reasons(spec: ModelSpec, plan: CameraPlan) -> list[Reason]:
    """A missing camera before a filled one: the reported silent slot shift of SLOT_SHIFT_TYPES."""
    if spec.policy_type not in SLOT_SHIFT_TYPES or not plan.missing:
        return []
    order, missing = list(spec.cameras), set(plan.missing)
    first_gap = next((i for i, k in enumerate(order) if k in missing), None)
    if first_gap is None or all(k in missing for k in order[first_gap:]):
        return []
    filled = [k for k in order if k not in missing]
    last_filled = max(order.index(k) for k in filled)
    gaps = ", ".join(_short(k) for k in order[:last_filled] if k in missing)
    slots = ", ".join(_short(k) for k in order[: len(filled)])
    return [Reason("camera_slot_shift", WARNING,
                   f"empty slot {gaps} comes before filled slot {_short(order[last_filled])}: {spec.policy_type} "
                   f"has been reported to put the remaining images in the wrong slots without a warning "
                   f"({SRC_SLOT_SHIFT})",
                   f"check which slot each camera reaches, or map your cameras to the first slots ({slots}) so "
                   f"that only the last slots are empty")]


def _short(key: str) -> str:
    return key.removeprefix("observation.images.")


def _missing_reasons(spec: ModelSpec, plan: CameraPlan) -> list[Reason]:
    if not plan.missing:
        return []
    keys, n = ", ".join(plan.missing), len(plan.missing)
    present = len(plan.same) + len(plan.shape_diff) + len(plan.renames)
    if spec.missing_cameras == SKIPPED and present >= 1:
        return [Reason("camera_missing", ADAPTS, f"no dataset camera for {keys}: {spec.policy_type} skips a missing "
                       f"camera; --policy.empty_cameras={n} feeds a masked empty image instead ({SRC_SKIPPED})",
                       f"--policy.empty_cameras={n}")]
    if spec.missing_cameras == MASKED and present >= 1:
        return [Reason("camera_missing", ADAPTS, f"no dataset camera for {keys}: {spec.policy_type} feeds a masked "
                       f"empty image for each missing camera ({SRC_MASKED})")]
    if not spec.cameras:
        return []
    return [Reason("camera_missing", BLOCKING, f"the policy reads {keys}, and the dataset has no camera of that "
                   "format left to rename", "record that camera, or train a new policy on this dataset "
                   f"(--policy.type={spec.policy_type})")]


def slot_reasons(spec: ModelSpec, plan: CameraPlan, ds: Mapping[str, Any]) -> list[Reason]:
    """What a base checkpoint's fine-tune will see: camera slots used, format and fps (INFO lines)."""
    if not spec.is_base:
        return []
    used = len(plan.same) + len(plan.shape_diff) + len(plan.renames)
    slots = ", ".join(k.removeprefix("observation.images.") for k in sorted(spec.cameras))
    out = [Reason("camera_slots", INFO, f"camera slots: {used} of {len(spec.cameras)} filled ({slots})")]
    if partners._is_v3(ds):
        out.append(Reason("dataset_format_ok", INFO, f"codebase {ds.get('codebase_version')}: lerobot 0.7.1 reads it"))
    if isinstance(ds.get("fps"), (int, float)):
        out.append(Reason("fps_value", INFO, f"fps {ds['fps']:g}: a base checkpoint has no training fps to compare"))
    return out


def rename_flag(mapping: Mapping[str, str]) -> str | None:
    """The `--rename_map` flag (dataset key → policy key); None when a key is unsafe to print in a shell."""
    if not mapping or not all(SAFE_KEY.match(k) and SAFE_KEY.match(v) for k, v in mapping.items()):
        return None
    return f"--rename_map='{json.dumps(dict(sorted(mapping.items())))}'"


# --------------------------------------------------------------------------- dims, fps, robot, base, tasks


def _dim_reason(what: str, mine: int | None, theirs: Any, cap: int | None, ptype: str | None) -> list[Reason]:
    if mine is None or mine == theirs:
        return []
    if not isinstance(theirs, int):
        return [Reason(f"{what}_missing", BLOCKING, f"the policy reads {what} ({mine}); the dataset declares none")]
    if cap is not None and theirs <= cap:
        return [Reason(f"{what}_dim", ADAPTS, f"{what} dimension: checkpoint {mine}, dataset {theirs}; this policy "
                       f"type pads {what} to {cap} at fine-tune")]
    limit = f" (more than the {cap} this policy type pads to)" if cap else ""
    return [Reason(f"{what}_dim", BLOCKING, f"{what} dimension: the policy expects {mine}, the dataset has "
                   f"{theirs}{limit}", f"train a new policy on this dataset: --policy.type={ptype}")]


def dim_reasons(spec: ModelSpec, ds: Mapping[str, Any]) -> list[Reason]:
    out = _dim_reason("state", spec.state_dim, ds.get("state_dim"), spec.max_state_dim, spec.policy_type)
    out += _dim_reason("action", spec.action_dim, ds.get("action_dim"), spec.max_action_dim, spec.policy_type)
    hashes = ds.get("feature_hashes")
    for key in spec.env_keys:
        if isinstance(hashes, Mapping) and key not in hashes:
            out.append(Reason("env_missing", BLOCKING, f"the policy reads {key}; the dataset has no such feature"))
    return out


def fps_reasons(spec: ModelSpec, ds: Mapping[str, Any], trained: Mapping[str, Any] | None) -> list[Reason]:
    mine, theirs = (trained or {}).get("fps"), ds.get("fps")
    if not isinstance(mine, (int, float)) or not isinstance(theirs, (int, float)) or mine <= 0:
        why = "the training dataset is not in the rows" if trained is None else "fps not declared"
        return [Reason("fps_unknown", INFO, f"fps not compared ({why})")] if not spec.is_base else []
    if abs(mine - theirs) / mine <= FPS_TOLERANCE:
        return []
    text = f"fps: trained at {mine:g} fps on {trained.get('repo_id')}, the dataset is {theirs:g} fps"
    if spec.is_base:
        return [Reason("fps", INFO, text)]
    return [Reason("fps", ADAPTS, text + "; action chunks are timed in steps, so run it as is only at "
                   f"{mine:g} fps", "fine-tune on this dataset so the policy learns its timing")]


def robot_reasons(ds: Mapping[str, Any], trained: Mapping[str, Any] | None) -> list[Reason]:
    """The model's robot type is its training dataset's robot_type, and nothing else."""
    mine, theirs = (trained or {}).get("robot_type"), ds.get("robot_type")
    known = [isinstance(v, str) and v.strip() and v.strip().lower() != "unknown" for v in (mine, theirs)]
    if trained is None:
        return [Reason("robot_type_unknown", INFO, "robot type not compared: no training dataset row for the model")]
    if not all(known):
        side = f"training dataset {trained.get('repo_id')}" if not known[0] else "dataset"
        return [Reason("robot_type_unknown", INFO, f"robot type not compared: the {side} declares none")]
    a, b = normalize_robot(mine), normalize_robot(theirs)
    if a == b:
        return []
    if {a, b} <= {SO_FAMILY, *SO_MODELS} and SO_FAMILY in {a, b}:
        return [Reason("robot_type", INFO, f"robot type: trained on {mine!r}, the target is {theirs!r}: lerobot "
                       "calls SO-100 and SO-101 arms so_follower, so the arm may be the same")]
    return [Reason("robot_type", WARNING, f"robot type: trained on {mine!r}, the target is {theirs!r} "
                   "(names differ; the joints may still match)")]


def base_reasons(spec: ModelSpec, dataset: str | None = None) -> list[Reason]:
    if not spec.is_base:
        return []
    stats = {True: "ships normalization stats", False: "ships no normalization stats",
             None: "normalization stats: not measured"}[spec.ships_stats]
    out = [Reason("base_checkpoint", ADAPTS, f"base checkpoint ({spec.policy_type}): meant to be fine-tuned; at "
                  f"fine-tune lerobot takes the action features and normalization stats from your dataset "
                  f"({SRC_OUTPUTS}); it {stats}")]
    if spec.quantiles:
        out.append(Reason("quantile_stats", WARNING, "this policy normalizes with quantiles: the dataset's "
                          f"meta/stats.json needs q01/q99 (not checked here; {SRC_QUANTILES})",
                          f"python -m lerobot.scripts.augment_dataset_quantile_stats --repo-id={dataset or '<dataset>'}"))
    return out


def format_reasons(ds: Mapping[str, Any]) -> list[Reason]:
    if partners._is_v3(ds):
        return []
    version = ds.get("codebase_version")
    fix = partners.convert_hint(ds) if version == "v2.1" else "bring it to v2.1, then convert to v3.0"
    return [Reason("dataset_format", BLOCKING, f"codebase {version}: lerobot 0.7.1 reads v3.x only", fix)]


def task_reasons(spec: ModelSpec, labels: Mapping[str, Any] | None) -> list[Reason]:
    if spec.policy_type not in LANGUAGE_POLICIES:
        return []
    if labels is None:
        return [Reason("task_text", INFO, "task text: not measured (dataset not in the labeled census)")]
    tasks = [t for t in labels.get("tasks") or [] if isinstance(t, str)]
    if labels.get("task_status") == "uninformative" or (tasks and all(is_uninformative(t) for t in tasks)):
        return [Reason("task_text", WARNING, f"{spec.policy_type} is conditioned on the task text, and this "
                       "dataset's task text is uninformative (census label)",
                       f"lerobot-edit-dataset --repo_id {labels.get('repo_id')} --operation.type modify_tasks "
                       "--operation.new_task \"<what the robot does>\" --push_to_hub true")]
    return [Reason("task_text", INFO, f"task text: informative (census label: {labels.get('task_status')})")]


def verdict(reasons: Sequence[Reason], spec: ModelSpec) -> str:
    levels = {r.level for r in reasons}
    if BLOCKING in levels:
        return INCOMPATIBLE
    if ADAPTS in levels or spec.is_base:
        return FINE_TUNE
    return RENAMES if RENAME in levels else READY
