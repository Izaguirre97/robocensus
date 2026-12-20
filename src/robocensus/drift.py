"""`robocensus drift <dataset>`: did a LeRobot dataset change between two Hub revisions, or between two copies?

Datasets on the Hub get re-uploaded, converted (codebase v2.1 -> v3.0) or edited in place, and a policy
trained on the old revision quietly stops matching the new one. `drift` reads `meta/info.json` and the
stats file at two revisions (a tag such as `v2.1`, a branch, or a commit sha), or of two datasets with
`--vs`, and reports format changes, episode and frame counts and, for `observation.state` and `action`,
how the statistics of each dimension moved. It reads statistics only: no data or video files.

Stats files (lerobot 0.7.1 `datasets/utils.py`: STATS_PATH, LEGACY_EPISODES_STATS_PATH):
- v3.x: `meta/stats.json`;
- v2.1: `meta/episodes_stats.jsonl`, pooled over episodes as lerobot does it (count-weighted mean and
  pooled variance, `compute_stats.aggregate_feature_stats`), else `meta/stats.json`;
- v2.0 and other versions: `meta/stats.json`, else per-episode stats.
Both files of one side are read at the same commit (the one `meta/info.json` resolved to).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from robocensus import harvest

SCHEMA = "robocensus.drift/v1"
INFO_PATH = "meta/info.json"
STATS_PATH = "meta/stats.json"
EPISODES_STATS_PATH = "meta/episodes_stats.jsonl"
DEFAULT_FROM_TAG = "v2.1"
DEFAULT_TO = "main"
OLDEST_TRIES = 3  # the first commits of a repo are often empty ("initial commit"): try this many
COMPARED = ("observation.state", "action")
COUNT_KEYS = ("total_episodes", "total_frames")
STAT_KEYS = ("mean", "std", "min", "max")
REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}\Z")  # used with fullmatch: no trailing newline

# Heuristics, not lerobot rules: loose enough that float noise and a few re-recorded episodes stay below
# them, tight enough that a re-zeroed, mirrored or rescaled joint lands far above them.
SHIFT_MAX = 0.5              # |mean_new - mean_old| / std_old
STD_RATIO_MIN = 0.67         # std_new / std_old must stay inside [STD_RATIO_MIN, STD_RATIO_MAX]
STD_RATIO_MAX = 1.5
RANGE_MOVE_MAX = 0.25        # max(|min_new - min_old|, |max_new - max_old|) / (max_old - min_old)
SIGN_FLIP_SHIFT = 1.0        # a mean that changes sign is a flip only past this many old stds
TOGETHER_MIN, TOGETHER_MAX = 0.5, 2.0  # state vs action mean move of one joint, to count as moving together
FIT_TOL = 0.01               # offset or mirror fit of the four statistics, in old stds
# |a| of a scale fit x -> a*x + c. Outside this range the "map" is a collapse to (or from) a near-constant
# signal (a dead or zeroed channel), not a remap of the same frames; degrees <-> radians (0.0175, 57.3) fit inside.
SCALE_MIN, SCALE_MAX = 1e-3, 1e3
REL_TOL, ABS_TOL = 1e-6, 1e-9  # equal within float noise
THRESHOLDS = {"shift_std_max": SHIFT_MAX, "std_ratio": [STD_RATIO_MIN, STD_RATIO_MAX],
              "range_move_max": RANGE_MOVE_MAX, "sign_flip_min_shift_std": SIGN_FLIP_SHIFT,
              "moved_together_ratio": [TOGETHER_MIN, TOGETHER_MAX], "scale_fit_range": [SCALE_MIN, SCALE_MAX],
              "note": "heuristics, not lerobot rules"}

SAME = "same"
FORMAT_ONLY = "format_only"
DATA_CHANGED = "data_changed"
CALIBRATION_CHANGED = "calibration_changed"
INCOMPARABLE = "incomparable"


class DriftError(Exception):
    """A dataset or revision could not be read; the message says which and why."""


# --------------------------------------------------------------------------- Hub reads


def _check(repo: str, *revisions: str | None) -> None:
    if not harvest.REPO_ID.fullmatch(repo) or ".." in repo:
        raise DriftError(f"invalid dataset id: {repo!r}")
    for rev in revisions:
        if rev is not None and (not REVISION.fullmatch(rev) or ".." in rev):
            raise DriftError(f"invalid revision: {rev!r} (a tag, branch or commit sha)")


def _loads(text: str) -> Any:
    """json.loads, with JSON nested too deeply (a RecursionError) reported as a ValueError like other bad JSON."""
    try:
        return json.loads(text)
    except RecursionError as exc:
        raise ValueError("JSON nested too deeply") from exc


def _json(response: httpx.Response) -> Any:
    """The parsed body. ValueError (or UnicodeDecodeError) when it is not JSON; callers raise DriftError."""
    return _loads(harvest._body(response).decode("utf-8"))


def read_info(hub: harvest.Hub, repo: str, rev: str) -> dict[str, Any]:
    """`meta/info.json` at `rev`, with the commit the Hub resolved `rev` to. Raises DriftError."""
    response = hub.resolve(repo, INFO_PATH, quote(rev, safe=""))
    if response is None or response.status_code != 200:
        raise DriftError(f"{repo}@{rev}: {harvest._status_error(response, INFO_PATH)}")
    try:
        info = _json(response)
    except (ValueError, UnicodeDecodeError) as exc:
        raise DriftError(f"{repo}@{rev}: {INFO_PATH} is malformed ({type(exc).__name__})") from exc
    if not isinstance(info, dict) or not isinstance(info.get("features"), dict):
        raise DriftError(f"{repo}@{rev}: {INFO_PATH} has no features")
    return {"repo_id": repo, "revision": rev, "commit": response.headers.get("x-repo-commit"), "info": info}


def _api_json(response: httpx.Response | None, repo: str, what: str) -> Any:
    if response is None or response.status_code != 200:
        raise DriftError(f"{repo}: {harvest._status_error(response, what)}")
    try:
        return _json(response)
    except (ValueError, UnicodeDecodeError) as exc:
        raise DriftError(f"{repo}: {what} answer is malformed ({type(exc).__name__})") from exc


def tags(hub: harvest.Hub, repo: str) -> set[str]:
    data = _api_json(hub.request("GET", f"{harvest.HUB}/api/datasets/{repo}/refs", "api"), repo, "refs")
    rows = data.get("tags") if isinstance(data, dict) else None
    return {str(t["name"]) for t in rows or [] if isinstance(t, dict) and t.get("name")}


def _commit_page(response: httpx.Response | None, repo: str) -> list[dict[str, Any]]:
    page = _api_json(response, repo, "commits")
    if not isinstance(page, list) or not page or not all(isinstance(c, dict) and c.get("id") for c in page):
        raise DriftError(f"{repo}: no commits listed on {DEFAULT_TO}")
    return page


def oldest_commits(hub: harvest.Hub, repo: str) -> list[str]:
    """The OLDEST_TRIES oldest commits on main, oldest first: at most three listing calls."""
    url = f"{harvest.HUB}/api/datasets/{repo}/commits/{DEFAULT_TO}"
    response = hub.request("GET", url, "api")
    page = _commit_page(response, repo)
    total_text = response.headers.get("x-total-count", "") if response is not None else ""
    total, size = (int(total_text) if total_text.isdigit() else len(page)), len(page)
    if total > size:
        last = (total - 1) // size
        tail = _commit_page(hub.request("GET", url, "api", params={"p": last, "limit": size}), repo)
        if len(tail) < OLDEST_TRIES:
            tail = (page if last == 1 else _commit_page(
                hub.request("GET", url, "api", params={"p": last - 1, "limit": size}), repo)) + tail
        page = tail
    return [str(c["id"]) for c in reversed(page[-OLDEST_TRIES:])]


def default_from(hub: harvest.Hub, repo: str) -> tuple[dict[str, Any], str]:
    """The older side when --from is not given: the `v2.1` tag, else the oldest commit with info.json."""
    if DEFAULT_FROM_TAG in tags(hub, repo):
        return read_info(hub, repo, DEFAULT_FROM_TAG), f"tag {DEFAULT_FROM_TAG}"
    for sha in oldest_commits(hub, repo):
        try:
            return read_info(hub, repo, sha), f"oldest commit on {DEFAULT_TO} with {INFO_PATH}"
        except DriftError:
            continue
    raise DriftError(f"{repo}: no {DEFAULT_FROM_TAG} tag and no {INFO_PATH} in the {OLDEST_TRIES} oldest "
                     f"commits on {DEFAULT_TO}; pass --from")


# --------------------------------------------------------------------------- stats files


def _vector(value: Any) -> list[float]:
    if not isinstance(value, list) or not value or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
        raise ValueError("not a flat vector of finite numbers")
    return [float(v) for v in value]


def _count(value: Any) -> float | None:
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _feature_stats(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("feature stats are not an object")  # noqa: TRY004 - callers catch ValueError
    out: dict[str, Any] = {k: _vector(raw.get(k)) for k in STAT_KEYS}
    if len({len(v) for v in out.values()}) != 1:
        raise ValueError("mean, std, min and max differ in length")
    out["count"] = _count(raw.get("count"))
    return out


def pick_stats(raw: Any) -> dict[str, dict[str, Any]]:
    """`observation.state` and `action` from a `meta/stats.json` object."""
    if not isinstance(raw, dict):
        raise ValueError("stats file is not an object")  # noqa: TRY004 - callers catch ValueError
    return {key: _feature_stats(raw[key]) for key in COMPARED if key in raw}


def _pool(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = [p["count"] for p in parts]
    if any(c is None or c <= 0 for c in counts):
        raise ValueError("episode stats without a count")
    dims = len(parts[0]["mean"])
    if any(len(p["mean"]) != dims for p in parts):
        raise ValueError("episodes differ in dimension")
    total = sum(counts)
    pairs = list(zip(parts, counts, strict=True))
    mean = [sum(p["mean"][d] * n for p, n in pairs) / total for d in range(dims)]
    var = [sum((p["std"][d] ** 2 + (p["mean"][d] - mean[d]) ** 2) * n for p, n in pairs) / total
           for d in range(dims)]
    return {"mean": mean, "std": [math.sqrt(v) for v in var],
            "min": [min(p["min"][d] for p in parts) for d in range(dims)],
            "max": [max(p["max"][d] for p in parts) for d in range(dims)], "count": total}


def aggregate_episode_stats(rows: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Per-episode stats (v2.1 `meta/episodes_stats.jsonl`) pooled as lerobot 0.7.1 pools them."""
    parts: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        stats = row.get("stats") if isinstance(row, dict) else None
        if not isinstance(stats, dict):
            raise ValueError("episode row without stats")  # noqa: TRY004 - callers catch ValueError
        for key in COMPARED:
            if key in stats:
                parts.setdefault(key, []).append(_feature_stats(stats[key]))
    return {key: _pool(found) for key, found in parts.items()}


def _stats_paths(version: Any) -> tuple[str, ...]:
    text = version if isinstance(version, str) else ""
    if text.startswith("v3"):
        return (STATS_PATH,)
    return (EPISODES_STATS_PATH, STATS_PATH) if text == "v2.1" else (STATS_PATH, EPISODES_STATS_PATH)


def _parse_stats(path: str, text: str) -> dict[str, dict[str, Any]]:
    if path == STATS_PATH:
        return pick_stats(_loads(text))
    return aggregate_episode_stats([_loads(line) for line in text.splitlines() if line.strip()])


def read_stats(hub: harvest.Hub, side: Mapping[str, Any]) -> dict[str, Any]:
    """`side` plus `stats` (None if no readable file), `stats_file` and `stats_error`."""
    rev = quote(side.get("commit") or side["revision"], safe="")
    errors = []
    for path in _stats_paths(side["info"].get("codebase_version")):
        response = hub.resolve(side["repo_id"], path, rev)
        if response is None or response.status_code != 200:
            errors.append(harvest._status_error(response, path))
            continue
        try:
            stats = _parse_stats(path, harvest._body(response).decode("utf-8"))
        except (ValueError, TypeError, KeyError, UnicodeDecodeError) as exc:
            errors.append(f"{path}: malformed ({type(exc).__name__})")
            continue
        return {**side, "stats": stats, "stats_file": path, "stats_error": None}
    return {**side, "stats": None, "stats_file": None, "stats_error": "; ".join(errors)}


# --------------------------------------------------------------------------- comparison


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _delta(a: float, b: float) -> float:
    return 0.0 if _close(a, b) else b - a


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 6)


def _slopes(old: Mapping[str, float], new: Mapping[str, float]) -> list[float]:
    """Slopes `a` to try; none for a signal that collapsed to a constant (a = 0 "fits" any constant) and none
    outside [SCALE_MIN, SCALE_MAX] (a collapse to a near-constant with float noise)."""
    if old["std"] <= ABS_TOL:
        return [1.0] if new["std"] <= ABS_TOL else []
    if new["std"] <= ABS_TOL:
        return []
    ratio = new["std"] / old["std"]
    if abs(ratio - 1.0) <= FIT_TOL:
        return [1.0, -1.0]
    return [ratio, -ratio] if SCALE_MIN <= ratio <= SCALE_MAX else []


def _fit(old: Mapping[str, float], new: Mapping[str, float]) -> dict[str, Any] | None:
    """The map x -> a*x + c that all four statistics fit, as if the same frames were remapped; else None.

    Kinds: `identity`, `offset` (a = 1), `mirror` (a = -1), `scale`. Two different recordings almost never
    fit, because min and max must both land on the mapped old values.
    """
    if all(_close(old[k], new[k]) for k in STAT_KEYS):
        return {"kind": "identity"}
    tol = max(FIT_TOL * max(old["std"], new["std"]), ABS_TOL)
    for a in _slopes(old, new):
        c = new["mean"] - a * old["mean"]
        lo, hi = (old["min"], old["max"]) if a > 0 else (old["max"], old["min"])
        if abs(a * lo + c - new["min"]) <= tol and abs(a * hi + c - new["max"]) <= tol:
            if abs(a) == 1.0:
                return {"kind": "offset" if a > 0 else "mirror", "c": round(c, 4)}
            return {"kind": "scale", "a": round(a, 6), "c": round(c, 4)}
    return None


def dim_report(old: Mapping[str, float], new: Mapping[str, float]) -> dict[str, Any]:
    """One dimension: shift in old stds, std ratio, range move, sign flip, the fit and whether it changed."""
    d_mean, std_old = _delta(old["mean"], new["mean"]), old["std"]
    shift = 0.0 if d_mean == 0 else (d_mean / std_old if std_old > ABS_TOL else None)
    ratio = 1.0 if _close(new["std"], std_old) else (new["std"] / std_old if std_old > ABS_TOL else None)
    width = old["max"] - old["min"]
    move = max(abs(_delta(old["min"], new["min"])), abs(_delta(old["max"], new["max"])))
    range_move = 0.0 if move == 0 else (move / width if width > ABS_TOL else None)
    why = []
    if shift is None or abs(shift) > SHIFT_MAX:
        why.append("mean")
    if ratio is None or not STD_RATIO_MIN <= ratio <= STD_RATIO_MAX:
        why.append("std")
    if range_move is None or range_move > RANGE_MOVE_MAX:
        why.append("range")
    flip = old["mean"] * new["mean"] < 0 and (shift is None or abs(shift) >= SIGN_FLIP_SHIFT)
    return {**{k: [_round(old[k]), _round(new[k])] for k in STAT_KEYS},
            "shift_std": _round(shift), "std_ratio": _round(ratio), "range_move": _round(range_move),
            "sign_flip": flip, "fit": _fit(old, new), "changed": bool(why), "why": why}


def _names(info: Mapping[str, Any], key: str, dims: int) -> list[str] | None:
    names = harvest._names(info["features"].get(key))
    return names if names and len(names) == dims else None


def compare_feature(key: str, old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    so, sn = old["stats"][key], new["stats"][key]
    dims = len(so["mean"])
    names_old, names_new = _names(old["info"], key, dims), _names(new["info"], key, dims)
    rows = []
    for i in range(dims):
        row: dict[str, Any] = {"feature": key, "index": i, "name": (names_new or names_old or [None] * dims)[i]}
        if names_old and names_new and names_old[i] != names_new[i]:
            row["name_old"] = names_old[i]
        row.update(dim_report({s: so[s][i] for s in STAT_KEYS}, {s: sn[s][i] for s in STAT_KEYS}))
        rows.append(row)
    return rows


def _together(s: Mapping[str, Any], a: Mapping[str, Any]) -> bool:
    """Both changed, both fit the same kind of map, and their means (or stds) moved the same way."""
    if not (s["changed"] and a["changed"] and s["fit"] and a["fit"] and s["fit"]["kind"] == a["fit"]["kind"]):
        return False
    ds, da = s["mean"][1] - s["mean"][0], a["mean"][1] - a["mean"][0]
    if ds * da > 0 and TOGETHER_MIN <= ds / da <= TOGETHER_MAX:
        return True
    rs, ra = s["std_ratio"], a["std_ratio"]
    return bool(rs and ra and "std" in s["why"] and "std" in a["why"] and TOGETHER_MIN <= rs / ra <= TOGETHER_MAX)


def moved_together(dims: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Joints whose state and action statistics moved the same way (paired by name, else by index)."""
    state = [d for d in dims if d["feature"] == "observation.state"]
    action = [d for d in dims if d["feature"] == "action"]
    by_name = {d["name"]: d for d in state if d["name"]}
    by_index = {d["index"]: d for d in state} if len(state) == len(action) else {}
    pairs = []
    for a in action:
        s = by_name.get(a["name"]) if by_name else by_index.get(a["index"])
        if s is not None and _together(s, a):
            pairs.append({"joint": a["name"] or f"dim {a['index']}", "state_index": s["index"],
                          "action_index": a["index"]})
    return pairs


def _feature_kinds(old: Any, new: Any) -> list[str]:
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return [] if old == new else ["other"]
    kinds = {"fps": "fps_marker", "dtype": "dtype", "shape": "shape", "names": "names"}
    return sorted({kinds.get(k, "info") for k in set(old) | set(new) if old.get(k) != new.get(k)})


def format_changes(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """codebase_version, fps, robot_type and features added, removed or changed (and how)."""
    out: dict[str, Any] = {k: [old.get(k), new.get(k)] for k in ("codebase_version", "fps", "robot_type")
                           if old.get(k) != new.get(k)}
    fo, fn = old["features"], new["features"]
    added, removed = sorted(set(fn) - set(fo)), sorted(set(fo) - set(fn))
    changed = {k: kinds for k in sorted(set(fo) & set(fn)) if (kinds := _feature_kinds(fo[k], fn[k]))}
    out.update({name: value for name, value in (("features_added", added), ("features_removed", removed),
                                                ("features_changed", changed)) if value})
    return out


def _incomparable(old: Mapping[str, Any], new: Mapping[str, Any], fmt: Mapping[str, Any]) -> str | None:
    if fmt.get("features_added") or fmt.get("features_removed"):
        return (f"feature names differ (added: {', '.join(fmt.get('features_added', [])) or 'none'}; "
                f"removed: {', '.join(fmt.get('features_removed', [])) or 'none'})")
    for key in COMPARED:
        a, b = old["features"].get(key), new["features"].get(key)
        if isinstance(a, dict) and isinstance(b, dict) and a.get("shape") != b.get("shape"):
            return f"{key} shape differs ({a.get('shape')} vs {b.get('shape')})"
    return None


def _compared(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    so, sn = old.get("stats") or {}, new.get("stats") or {}
    return [k for k in COMPARED if k in so and k in sn and len(so[k]["mean"]) == len(sn[k]["mean"])]


def _stats_gap(old: Mapping[str, Any], new: Mapping[str, Any]) -> str | None:
    for side in (old, new):
        if side.get("stats") is None:
            return f"no readable stats file at {side['repo_id']}@{side['revision']} ({side.get('stats_error')})"
    if not _compared(old, new):
        return "the stats files do not cover observation.state or action on both sides"
    return None


def _verdict(reason: str | None, gap: str | None, counts_changed: bool, dims: Sequence[Mapping[str, Any]],
             pairs: Sequence[Any], fmt: Mapping[str, Any]) -> tuple[str, str]:
    if reason:
        return INCOMPARABLE, reason
    if gap:
        return (DATA_CHANGED, f"episode or frame counts changed; {gap}") if counts_changed else (INCOMPARABLE, gap)
    flagged = sum(1 for d in dims if d["changed"])
    if pairs and not counts_changed and all(d["fit"] for d in dims):
        return CALIBRATION_CHANGED, (f"{len(pairs)} joint(s) moved the same way in observation.state and action, "
                                     "and every dimension fits one linear map per joint over the same frames")
    if counts_changed or flagged:
        parts = (["episode or frame counts changed"] if counts_changed else []) + (
            [f"{flagged} dimension(s) moved past the thresholds"] if flagged else [])
        return DATA_CHANGED, "; ".join(parts)
    if fmt:
        return FORMAT_ONLY, "only the format changed: " + ", ".join(sorted(fmt))
    return SAME, "same format, same counts, statistics within the thresholds"


def _side_summary(side: Mapping[str, Any]) -> dict[str, Any]:
    return {k: side.get(k) for k in ("repo_id", "revision", "commit", "stats_file")}


def _same_commit(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    return bool(old.get("commit")) and (old["repo_id"], old.get("commit")) == (new["repo_id"], new.get("commit"))


def _dim_label(d: Mapping[str, Any]) -> str:
    return f"{d['feature']}[{d['index']}] {d['name'] or ''}".strip()


def drift(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two sides (`read_info`, then `read_stats`). Pure: no network."""
    fmt = format_changes(old["info"], new["info"])
    counts = {k: [old["info"].get(k), new["info"].get(k)] for k in COUNT_KEYS}
    counts_changed = any(a != b for a, b in counts.values())
    dims: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    if _same_commit(old, new):
        verdict, reason = SAME, f"both revisions are the same commit ({old['commit']})"
    else:
        gap = _stats_gap(old, new)
        if gap is None:
            dims = [row for key in _compared(old, new) for row in compare_feature(key, old, new)]
            pairs = moved_together(dims)
        verdict, reason = _verdict(_incomparable(old["info"], new["info"], fmt), gap, counts_changed, dims,
                                   pairs, fmt)
    shifts = [abs(d["shift_std"]) for d in dims if d["shift_std"] is not None]
    return {"schema": SCHEMA, "from": _side_summary(old), "to": _side_summary(new), "verdict": verdict,
            "reason": reason, "format": fmt, "counts": counts,
            "flagged": [_dim_label(d) for d in dims if d["changed"]],
            "sign_flips": [_dim_label(d) for d in dims if d["sign_flip"]],
            "moved_together": pairs,
            "stats_identical": all(d["fit"] == {"kind": "identity"} for d in dims) if dims else None,
            "max_abs_shift_std": max(shifts) if shifts else None, "dims": dims, "thresholds": THRESHOLDS}


def compare(hub: harvest.Hub, dataset: str, *, from_rev: str | None = None, to_rev: str | None = None,
            vs: str | None = None) -> dict[str, Any]:
    """Read both sides from the Hub and compare them. With `vs`, `from_rev` is the dataset's revision and
    `to_rev` the other dataset's (both default to main)."""
    _check(dataset, from_rev, to_rev)
    if vs is not None:
        _check(vs)
    if vs is not None or from_rev is not None:
        old, chosen = read_info(hub, dataset, from_rev or DEFAULT_TO), "given"
    else:
        old, chosen = default_from(hub, dataset)
    new = read_info(hub, vs or dataset, to_rev or DEFAULT_TO)
    if not _same_commit(old, new):
        old, new = read_stats(hub, old), read_stats(hub, new)
    res = drift(old, new)
    res["from"]["chosen"] = chosen
    res["hub_calls"] = dict(hub.calls)
    return res


# --------------------------------------------------------------------------- text


HEADLINES = {
    SAME: "No change found: same format, same counts, statistics within the thresholds.",
    FORMAT_ONLY: "Only the format changed; the observation.state and action statistics stayed within the thresholds.",
    DATA_CHANGED: "The statistics changed.",
    CALIBRATION_CHANGED: "The statistics of the same joints moved together in observation.state and action, "
                         "each as one linear map over the same frames: consistent with a recalibration.",
    INCOMPARABLE: "Not comparable.",
}


def _label(side: Mapping[str, Any]) -> str:
    commit = f" ({side['commit'][:7]})" if side.get("commit") and side["commit"] != side["revision"] else ""
    return f"{side['repo_id']}@{side['revision']}{commit}"


def _fit_text(fit: Mapping[str, Any] | None) -> str:
    if not fit or fit["kind"] == "identity":
        return ""
    c, sign = fit["c"], "+" if fit["c"] >= 0 else "-"
    if fit["kind"] == "offset":
        return f"; stats fit x -> x {sign} {abs(c):.2f}"
    if fit["kind"] == "mirror":
        return f"; stats fit x -> {c:.2f} - x"
    return f"; stats fit x -> {fit['a']:.4g} x {sign} {abs(c):.2f}"


def _dim_line(d: Mapping[str, Any]) -> str:
    (m0, m1), (s0, s1) = d["mean"], d["std"]
    shift = "n/a" if d["shift_std"] is None else f"{d['shift_std']:+.2f} std"
    ratio = "n/a" if d["std_ratio"] is None else f"x{d['std_ratio']:.2f}"
    move = "n/a" if d["range_move"] is None else f"{100 * d['range_move']:.0f} %"
    name = d["name"] or f"dim {d['index']}"
    return (f"  {d['feature']}[{d['index']}] {name}: mean {m0:.4g} -> {m1:.4g} ({shift}), std {s0:.4g} -> "
            f"{s1:.4g} ({ratio}), range moved {move}{', sign flip' if d['sign_flip'] else ''}{_fit_text(d['fit'])}")


def _format_line(fmt: Mapping[str, Any]) -> str:
    parts = [f"{k} {fmt[k][0]} -> {fmt[k][1]}" for k in ("codebase_version", "fps", "robot_type") if k in fmt]
    changed = fmt.get("features_changed") or {}
    marker = sorted(k for k, kinds in changed.items() if "fps_marker" in kinds)
    if marker:
        parts.append(f"per-feature fps on {len(marker)} feature(s) (what lerobot's v2.1 -> v3.0 converter writes)")
    other = {k: [x for x in kinds if x != "fps_marker"] for k, kinds in changed.items()}
    parts += [f"{k}: {', '.join(kinds)}" for k, kinds in sorted(other.items()) if kinds]
    parts += [f"{name.replace('_', ' ')}: {', '.join(fmt[name])}" for name in ("features_added", "features_removed")
              if name in fmt]
    return "Format: " + ("; ".join(parts) if parts else "unchanged")


def render_text(res: Mapping[str, Any]) -> str:
    lines = [f"{_label(res['from'])}  ->  {_label(res['to'])}",
             f"Verdict: {res['verdict']}. {HEADLINES[res['verdict']]}", f"  ({res['reason']})",
             _format_line(res["format"])]
    counts = res["counts"]
    lines.append("Counts: " + ", ".join(f"{k.removeprefix('total_')} {a} -> {b}" if a != b else
                                        f"{k.removeprefix('total_')} {a} (unchanged)" for k, (a, b) in counts.items()))
    flagged = [d for d in res["dims"] if d["changed"]]
    if res["dims"]:
        t = res["thresholds"]
        lines.append(f"Changed dimensions: {len(flagged)} of {len(res['dims'])} (heuristic thresholds: |shift| > "
                     f"{t['shift_std_max']} old std, std ratio outside {t['std_ratio'][0]}-{t['std_ratio'][1]}, "
                     f"range moved > {100 * t['range_move_max']:.0f} %)")
        lines += [_dim_line(d) for d in flagged]
    if res["moved_together"] and res["verdict"] == CALIBRATION_CHANGED:
        lines.append("Moved together in state and action: " + ", ".join(p["joint"] for p in res["moved_together"]))
    elif res["moved_together"]:
        lines.append("Some joints moved the same way in state and action, but the counts or other dimensions "
                     "changed too.")
    files = [f"{s['stats_file'] or 'none'}" for s in (res["from"], res["to"])]
    lines.append(f"Stats files: {files[0]} vs {files[1]}. Statistics only: no data or video files were read.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI


def _run(args: argparse.Namespace) -> int:
    try:
        with harvest.make_client() as client:
            res = compare(harvest.Hub(client), args.dataset, from_rev=args.from_rev, to_rev=args.to_rev,
                          vs=args.vs)
    except DriftError as exc:
        print(f"robocensus drift: {exc}", file=sys.stderr)
        return 2
    res["checked_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_text(res))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("drift", help="Did a dataset change between two Hub revisions, or between two copies?",
                       description=__doc__.split("\n\n")[0])
    p.add_argument("dataset", help="dataset, owner/name")
    p.add_argument("--from", dest="from_rev", default=None,
                   help="older revision: tag, branch or commit (default: the v2.1 tag, else the oldest commit on "
                        "main with meta/info.json; with --vs: main)")
    p.add_argument("--to", dest="to_rev", default=None,
                   help="newer revision (default: main; with --vs, the revision of the --vs dataset)")
    p.add_argument("--vs", default=None, help="compare with another dataset instead (is this copy the same "
                                              "calibration?)")
    p.add_argument("--json", default=None, help="also write the result as JSON here")
    p.set_defaults(func=_run)
