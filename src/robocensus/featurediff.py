"""What separates a dataset from a merge group, and whether camera key renames alone would close the gap.

lerobot 0.7.1 merges datasets only with the same fps, robot_type and features (`aggregate.py:123-157`,
`features_equal_for_merge` in `feature_utils.py:143`). Decisions here use `feature_hashes` (one
fingerprint per feature, as lerobot's merge compares it, without the feature's key name), so a camera
rename is found exactly. The recorded dtypes, names and shapes only explain a difference in words.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from robocensus.validate import role_heuristic

CAMERA_RENAME = "camera_rename"    # same cameras, other key names
ROLE_CONFLICT = "camera_role"      # the rename would call a wrist camera a scene camera, or the reverse
CAMERA_SHAPE = "camera_shape"      # a camera's resolution, dtype or names differ
HIDDEN = "unrecorded_field"        # same dtype, names and shape; another field differs (codec, video info, fps)
STATE_ACTION = "state_action"      # observation.state or action differ
OTHER_FEATURE = "other_feature"    # another non-camera feature differs
EXTRA_MISSING = "extra_missing"    # a feature or camera on one side only
KIND_ORDER = (CAMERA_RENAME, ROLE_CONFLICT, CAMERA_SHAPE, HIDDEN, STATE_ACTION, OTHER_FEATURE, EXTRA_MISSING)
KIND_LABELS = {
    CAMERA_RENAME: "camera key names differ",
    ROLE_CONFLICT: "a rename would give a wrist-camera key a scene-camera name, or the reverse",
    CAMERA_SHAPE: "camera resolution or format differs",
    HIDDEN: "a field the census keeps only as a fingerprint differs",
    STATE_ACTION: "state or action features differ", OTHER_FEATURE: "another feature differs",
    EXTRA_MISSING: "features or cameras on one side only",
}
BASIS_FORMAT = "the only camera with this format"
BASIS_NAME = "same format; the key names share a word"
BASIS_ROLE = "same format; both key names say the same camera role (wrist or scene)"
BASIS_LAST = "same format; the one left after the name match"
MAX_PERMUTED = 6  # cameras in one ambiguous set; more is not checked for a role-compatible mapping
HIDDEN_TEXT = {
    "camera": "same dtype, names and shape; another field differs (video codec, pixel format or the video info block)",
    "state_action": "same dtype, names and dimension; another field differs (e.g. a per-feature fps)",
    "other": "same dtype and names; another field differs (e.g. its shape or a per-feature fps)",
}
STATE_ACTION_KEYS = ("observation.state", "action")
_GENERIC_TOKENS = frozenset({"", "observation", "observations", "images", "image", "img", "cam", "camera",
                             "cameras", "rgb", "color", "video"})
MIN_GROUP = 5
COUNT_KEYS = ("datasets", "no_exact_partner", "no_partner_rename_only", "larger_group_rename_only",
              "larger_group_ambiguous")
TOP_TYPES = 5
EXAMPLES = 3
RENAME_RULE = (
    "over meta-readable codebase v3.x datasets with a declared robot_type, a merge key and feature hashes, "
    f"in robot types with at least {MIN_GROUP} such datasets. A group is the datasets with the same "
    "robot_type, fps and features_merge_key; a dataset's current group includes itself, and it has no exact "
    "partner when it is alone in its group. It can join another group by camera key renames only when its "
    "non-camera features are identical to the group's and its cameras match the group's one to one with "
    "identical feature hashes (dtype, shape, names and video info, as lerobot 0.7.1's merge compares them), "
    "only the camera keys differing, and no rename gives a key named like a wrist camera (wrist, gripper, hand) "
    "a name like a scene camera (front, top, side, ...) or the reverse. "
    f"Counted: joining a group of at least {MIN_GROUP} datasets. Metadata "
    "only; lerobot 0.7.1 has no rename operation, so no rename was done"
)


@dataclass(frozen=True)
class Rename:
    source: str
    target: str
    basis: str

    def as_dict(self) -> dict[str, str]:
        return {"from": self.source, "to": self.target, "basis": self.basis}


@dataclass(frozen=True)
class Comparison:
    kinds: tuple[str, ...]
    renames: tuple[Rename, ...]
    ambiguous: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]  # (your keys, the group's keys)
    details: tuple[str, ...]

    @property
    def rename_only(self) -> bool:
        return self.kinds == (CAMERA_RENAME,)

    def as_dict(self) -> dict[str, Any]:
        return {"kinds": list(self.kinds), "renames": [r.as_dict() for r in self.renames],
                "ambiguous": [{"yours": list(t), "group": list(g)} for t, g in self.ambiguous],
                "details": list(self.details)}


# --------------------------------------------------------------------------- one comparison


def _cameras(record: Mapping[str, Any], hashes: Mapping[str, str]) -> set[str]:
    return {k for k in (record.get("cameras") or {}) if k in hashes}


def _view(record: Mapping[str, Any], name: str) -> tuple[Any, Any, Any]:
    entry = (record.get("features_dtype_names") or {}).get(name) or {}
    if name in (record.get("cameras") or {}):
        shape = record["cameras"][name]
    else:
        shape = {"observation.state": record.get("state_dim"), "action": record.get("action_dim")}.get(name)
    return entry.get("dtype"), entry.get("names"), shape


def _short(value: Any, limit: int = 50) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _explain(name: str, mine: tuple[Any, Any, Any], theirs: tuple[Any, Any, Any], camera: bool) -> str | None:
    """'name: dtype a vs b; shape …' from the recorded fields, or None when they agree."""
    parts = []
    if mine[0] != theirs[0]:
        parts.append(f"dtype {mine[0]} vs {theirs[0]}")
    if mine[2] != theirs[2]:
        parts.append(f"{'shape' if camera else 'dimension'} {mine[2]} vs {theirs[2]}")
    if mine[1] != theirs[1]:
        parts.append(f"names {_short(mine[1])} vs {_short(theirs[1])}")
    return f"{name}: {'; '.join(parts)}" if parts else None


def _tokens(key: str) -> set[str]:
    return set(re.split(r"[^a-z0-9]+", key.lower())) - _GENERIC_TOKENS


def _mutual_best(ts: Sequence[str], gs: Sequence[str]) -> list[tuple[str, str]]:
    score = {(t, g): len(_tokens(t) & _tokens(g)) for t in ts for g in gs}

    def best(item: str, others: Sequence[str], pair: Any) -> str | None:
        ranked = sorted(((score[pair(item, o)], o) for o in others), reverse=True)
        if not ranked or ranked[0][0] == 0 or (len(ranked) > 1 and ranked[1][0] == ranked[0][0]):
            return None
        return ranked[0][1]

    return [(t, g) for t in ts for g in gs
            if best(t, gs, lambda a, b: (a, b)) == g and best(g, ts, lambda a, b: (b, a)) == t]


def _pair_by_role(ts: list[str], gs: list[str]) -> list[tuple[str, str]]:
    """Pairs whose role (wrist or scene, from the key name) is the only match on both sides."""
    out = []
    for t in ts:
        role = role_heuristic(t)
        mine = [x for x in ts if role_heuristic(x) == role]
        theirs = [g for g in gs if role_heuristic(g) == role]
        if role != "unknown" and len(mine) == len(theirs) == 1:
            out.append((t, theirs[0]))
    return out


def _match_same_format(ts: list[str], gs: list[str]) -> tuple[list[Rename], list[tuple], list[str], list[str]]:
    """Pair cameras with one fingerprint: (renames, ambiguous, your leftovers, the group's leftovers).

    A unique format decides; else a shared word in the key names, then a unique camera role, then the
    last one left. What is still open is ambiguous: the census does not see what a camera shows.
    """
    if len(ts) == len(gs) == 1:
        return [Rename(ts[0], gs[0], BASIS_FORMAT)], [], [], []
    renames: list[Rename] = []
    ts, gs = sorted(ts), sorted(gs)
    for finder, basis in ((_mutual_best, BASIS_NAME), (_pair_by_role, BASIS_ROLE)):
        while ts and gs and not len(ts) == len(gs) == 1:
            found = finder(ts, gs)
            if not found:
                break
            for t, g in found:
                renames.append(Rename(t, g, basis))
                ts.remove(t)
                gs.remove(g)
    if len(ts) == len(gs) == 1:
        return [*renames, Rename(ts[0], gs[0], BASIS_LAST if renames else BASIS_FORMAT)], [], [], []
    if ts and gs:
        return renames, [(tuple(ts), tuple(gs))], [], []
    return renames, [], ts, gs


def role_conflict(a: str, b: str) -> bool:
    return {role_heuristic(a), role_heuristic(b)} == {"wrist", "scene"}


def _role_compatible(ts: Sequence[str], gs: Sequence[str]) -> bool:
    """Some one-to-one mapping of `ts` onto `gs` calls no wrist camera a scene camera (or the reverse)."""
    if len(ts) != len(gs) or len(ts) > MAX_PERMUTED:
        return True
    return any(not any(role_conflict(t, g) for t, g in zip(ts, perm, strict=True))
               for perm in itertools.permutations(gs))


def _role_details(renames: Sequence[Rename], ambiguous: Sequence[tuple], kinds: set[str],
                  details: list[str]) -> None:
    for r in renames:
        if role_conflict(r.source, r.target):
            kinds.add(ROLE_CONFLICT)
            details.append(f"{r.source} → {r.target}: the key names say a {role_heuristic(r.source)} camera "
                           f"and a {role_heuristic(r.target)} camera")
    for ts, gs in ambiguous:
        if not _role_compatible(ts, gs):
            kinds.add(ROLE_CONFLICT)
            details.append(f"{', '.join(ts)} → {', '.join(gs)}: every mapping gives a wrist-camera key a "
                           "scene-camera name, or the reverse")


def _non_camera(target: Mapping, group: Mapping, th: Mapping, gh: Mapping, tc: set, gc: set,
                kinds: set[str], details: list[str]) -> None:
    mine, theirs = set(th) - tc, set(gh) - gc
    only_mine, only_theirs = sorted(mine - theirs), sorted(theirs - mine)
    if only_mine or only_theirs:
        kinds.add(EXTRA_MISSING)
    if only_mine:
        details.append(f"only in your dataset: {', '.join(only_mine)}")
    if only_theirs:
        details.append(f"only in the group: {', '.join(only_theirs)}")
    for name in sorted(mine & theirs):
        if th[name] == gh[name]:
            continue
        text = _explain(name, _view(target, name), _view(group, name), camera=False)
        kinds.add((STATE_ACTION if name in STATE_ACTION_KEYS else OTHER_FEATURE) if text else HIDDEN)
        hidden = HIDDEN_TEXT["state_action" if name in STATE_ACTION_KEYS else "other"]
        details.append(text or f"{name}: {hidden}")


def _leftover_cameras(target: Mapping, group: Mapping, left_t: list[str], left_g: list[str],
                      kinds: set[str], details: list[str]) -> None:
    for name in sorted(set(left_t) & set(left_g)):  # same key, other fingerprint
        text = _explain(name, _view(target, name), _view(group, name), camera=True)
        kinds.add(CAMERA_SHAPE if text else HIDDEN)
        details.append(text or f"{name}: {HIDDEN_TEXT['camera']}")
    rest_t = sorted(set(left_t) - set(left_g))
    rest_g = sorted(set(left_g) - set(left_t))
    if not rest_t and not rest_g:
        return
    if rest_t and rest_g:
        same_recorded = (len(rest_t) == len(rest_g) and sorted(map(str, (_view(target, k) for k in rest_t)))
                         == sorted(map(str, (_view(group, k) for k in rest_g))))
        kinds.add(HIDDEN if same_recorded else CAMERA_SHAPE)
    if len(rest_t) != len(rest_g):
        kinds.add(EXTRA_MISSING)
    cams = target.get("cameras") or {}
    their_cams = group.get("cameras") or {}
    yours = ", ".join(f"{k} {cams.get(k)}" for k in rest_t) or "none"
    theirs = ", ".join(f"{k} {their_cams.get(k)}" for k in rest_g) or "none"
    details.append(f"cameras with no same-format match: yours {yours}; the group's {theirs}")


def compare(target: Mapping[str, Any], group: Mapping[str, Any]) -> Comparison | None:
    """What separates `target` from `group` (any member of a merge group). None without feature hashes."""
    th, gh = target.get("feature_hashes"), group.get("feature_hashes")
    if not isinstance(th, Mapping) or not isinstance(gh, Mapping):
        return None
    tc, gc = _cameras(target, th), _cameras(group, gh)
    kinds: set[str] = set()
    details: list[str] = []
    _non_camera(target, group, th, gh, tc, gc, kinds, details)
    fixed = {k for k in tc & gc if th[k] == gh[k]}
    by_hash_t: dict[str, list[str]] = defaultdict(list)
    by_hash_g: dict[str, list[str]] = defaultdict(list)
    for k in sorted(tc - fixed):
        by_hash_t[th[k]].append(k)
    for k in sorted(gc - fixed):
        by_hash_g[gh[k]].append(k)
    renames: list[Rename] = []
    ambiguous: list[tuple] = []
    left_t: list[str] = []
    left_g: list[str] = []
    for h in sorted(set(by_hash_t) | set(by_hash_g)):
        r, a, lt, lg = _match_same_format(by_hash_t.get(h, []), by_hash_g.get(h, []))
        renames += r
        ambiguous += a
        left_t += lt
        left_g += lg
        if a and len(a[0][0]) != len(a[0][1]):
            kinds.add(EXTRA_MISSING)
    if renames or ambiguous:
        kinds.add(CAMERA_RENAME)
    _role_details(renames, ambiguous, kinds, details)
    _leftover_cameras(target, group, left_t, left_g, kinds, details)
    return Comparison(kinds=tuple(k for k in KIND_ORDER if k in kinds),
                      renames=tuple(sorted(renames, key=lambda r: r.source)),
                      ambiguous=tuple(ambiguous), details=tuple(details))


def rename_signature(record: Mapping[str, Any]) -> tuple | None:
    """Equal for two datasets iff camera key renames alone would make their features identical."""
    hashes = record.get("feature_hashes")
    if not isinstance(hashes, Mapping):
        return None
    cams = _cameras(record, hashes)
    return (tuple(sorted((k, v) for k, v in hashes.items() if k not in cams)),
            tuple(sorted(v for k, v in hashes.items() if k in cams)))


# --------------------------------------------------------------------------- groups


def fps_value(record: Mapping[str, Any]) -> float | None:
    """lerobot compares fps with ==, so 30 and 30.0 are the same group."""
    value = record.get("fps")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def is_v3(record: Mapping[str, Any]) -> bool:
    version = record.get("codebase_version")
    return isinstance(version, str) and version.startswith("v3")


def _downloads(record: Mapping[str, Any]) -> int:
    value = record.get("downloads")
    return value if isinstance(value, int) else -1


def census_groups(records: Iterable[Mapping[str, Any]], robot_type: Any, fps: float | None,
                  exclude: str = "") -> dict[str, list[Mapping[str, Any]]]:
    """merge key -> members (v3.x, meta loads, same robot_type and fps), most downloaded first."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        if (str(r.get("repo_id", "")).lower() == exclude.lower() or not r.get("loads_meta") or not is_v3(r)
                or not r.get("features_merge_key") or r.get("robot_type") != robot_type or fps_value(r) != fps):
            continue
        groups[str(r["features_merge_key"])].append(r)
    return {k: sorted(v, key=lambda r: (-_downloads(r), str(r["repo_id"]))) for k, v in groups.items()}


def _group_entry(key: str, members: Sequence[Mapping[str, Any]], comparison: Comparison | None) -> dict:
    out = {"datasets": len(members), "merge_key": key, "examples": [str(m["repo_id"]) for m in members[:EXAMPLES]]}
    return {**out, **(comparison.as_dict() if comparison else Comparison((), (), (), ()).as_dict())}


def nearest_groups(target: Mapping[str, Any], records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Exact partners, the largest group reachable by camera renames only, and the largest group overall."""
    groups = census_groups(records, target.get("robot_type"), fps_value(target), str(target.get("repo_id", "")))
    own_key = str(target.get("features_merge_key") or "")
    own = groups.pop(own_key, [])
    reps = {k: min(v, key=lambda r: str(r["repo_id"])) for k, v in groups.items()}
    comps = {k: compare(target, rep) for k, rep in reps.items()}
    reachable = [k for k, c in comps.items() if c is not None and c.rename_only]
    best = max(reachable, key=lambda k: (len(groups[k]), k), default=None)
    largest = max(groups, key=lambda k: (len(groups[k]), k), default=None)
    largest_entry = None
    if own and (largest is None or len(own) >= len(groups[largest])):
        largest_entry = {**_group_entry(own_key, own, None), "is_own_group": True}
    elif largest is not None:
        largest_entry = {**_group_entry(largest, groups[largest], comps[largest]), "is_own_group": False}
    best_entry = None
    if best is not None:
        best_entry = {**_group_entry(best, groups[best], comps[best]),
                      "is_largest": largest_entry is not None and largest_entry["merge_key"] == best}
        for drop in ("kinds", "details"):
            best_entry.pop(drop)
    return {"robot_type": target.get("robot_type"), "fps": fps_value(target), "exact_partners": len(own),
            "groups_compared": len(groups), "not_comparable": sum(1 for c in comps.values() if c is None),
            "best_rename": best_entry, "largest": largest_entry}


# --------------------------------------------------------------------------- census-wide counts


def census_rename_only(facts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Raw counts for `state.merge.rename_only`; `facts` are meta-readable with a declared robot_type."""
    pop = [f for f in facts if is_v3(f) and f.get("features_merge_key") and rename_signature(f) is not None]
    per_type = Counter(str(f.get("robot_type")) for f in pop)
    pop = [f for f in pop if per_type[str(f.get("robot_type"))] >= MIN_GROUP]
    groups: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for f in pop:
        groups[(f.get("robot_type"), fps_value(f), f["features_merge_key"])].append(f)
    by_sig: dict[tuple, list[tuple]] = defaultdict(list)
    for key, members in groups.items():
        by_sig[(key[0], key[1], rename_signature(members[0]))].append(key)
    reps = {key: min(members, key=lambda r: str(r["repo_id"])) for key, members in groups.items()}
    rows: dict[str, Counter] = defaultdict(lambda: Counter(dict.fromkeys(COUNT_KEYS, 0)))
    for f in pop:
        key = (f.get("robot_type"), fps_value(f), f["features_merge_key"])
        reach = {g: compare(f, reps[g]) for g in by_sig[(key[0], key[1], rename_signature(f))] if g != key}
        reach = {g: c for g, c in reach.items() if c is not None and c.rename_only}  # no role conflict
        best = max(reach, key=lambda g: (len(groups[g]), str(g[2])), default=None)
        size, current = (len(groups[best]) if best else 0), len(groups[key])
        row = rows[str(key[0])]
        row["datasets"] += 1
        row["no_exact_partner"] += current == 1
        row["no_partner_rename_only"] += current == 1 and size >= MIN_GROUP
        if best is not None and size >= MIN_GROUP and size > current:
            row["larger_group_rename_only"] += 1
            row["larger_group_ambiguous"] += bool(reach[best].ambiguous)
    total = {k: sum(row[k] for row in rows.values()) for k in COUNT_KEYS}
    top = sorted(rows.items(), key=lambda kv: (-kv[1]["datasets"], kv[0]))[:TOP_TYPES]
    return {"rule": RENAME_RULE, "min_group": MIN_GROUP, "robot_types": len(rows), "totals": total,
            "by_robot_type": [{"robot_type": rt, **{k: c[k] for k in COUNT_KEYS}} for rt, c in top]}
