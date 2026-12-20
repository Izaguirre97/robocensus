"""`robocensus robot <robot_type>`: what the Hub holds for one robot, and how to record so a new dataset merges.

Reads the Hub-wide rows from `robocensus hub scan` (`data/hub/hub-facts.jsonl.gz`) when present, else the
census facts. Merge groups follow lerobot 0.7.1's rule: same robot_type, same fps, identical features
(the merge key). Skills and task status come from the labeled census records, and say how many.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from robocensus import harvest, hubscan, mix

MAX_CAMERA_OPTIONS = 4
TOP = 5
SKILLS_TOP = 8
SOURCE_HUB = "every listed LeRobot dataset (data/hub/hub-facts.jsonl.gz)"
SOURCE_SLICE = "the census slice (data/facts.jsonl)"
MERGE_RULE = "same robot_type, fps and features, as lerobot 0.7.1 requires"


# --------------------------------------------------------------------------- loading


def load_rows(data_dir: Path) -> tuple[list[dict[str, Any]], str]:
    hub_path = data_dir / hubscan.HUB_DIR / hubscan.FACTS_NAME
    if hub_path.is_file():
        return hubscan.read_rows(hub_path), _hub_source(data_dir / hubscan.HUB_DIR / hubscan.SUMMARY_NAME)
    return harvest.read_jsonl(data_dir / harvest.FACTS_NAME), SOURCE_SLICE


def _hub_source(summary_path: Path) -> str:
    """Say how much of the Hub the rows cover (a partial scan reads the most downloaded first)."""
    try:
        scope = json.loads(summary_path.read_text(encoding="utf-8")).get("scope") or {}
    except (OSError, ValueError):
        return SOURCE_HUB
    if scope.get("complete") or not scope.get("rows"):
        return SOURCE_HUB
    return (f"the Hub scan so far: {scope['rows']:,} of {scope['listed']:,} listed datasets, most downloaded first "
            f"({scope.get('downloads_covered_pct')} % of all downloads; data/hub/hub.json)")


def robot_names(rows: Sequence[Mapping[str, Any]]) -> Counter:
    return Counter(r["robot_type"] for r in rows if r.get("loads_meta") and r.get("robot_type"))


def resolve_robot(name: str, rows: Sequence[Mapping[str, Any]]) -> tuple[str | None, list[str]]:
    """The robot_type as written on the Hub (case-insensitive match), or close names to suggest."""
    names = robot_names(rows)
    exact = [n for n in names if n.lower() == name.strip().lower()]
    if exact:
        return max(exact, key=lambda n: names[n]), []
    lowered = {n.lower(): n for n in names}
    close = difflib.get_close_matches(name.strip().lower(), list(lowered), n=5, cutoff=0.6)
    contains = [n for n in names if name.strip().lower() in n.lower()]
    suggestions = sorted({lowered[c] for c in close} | set(contains), key=lambda n: (-names[n], n))[:8]
    return None, suggestions


# --------------------------------------------------------------------------- profile (pure)


def _pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 1) if n else None


def _camera_set(row: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(sorted((row.get("cameras") or {}).keys()))


def _owner(repo_id: str) -> str:
    return repo_id.split("/", 1)[0]


def _group_entry(members: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    demos = [r for r in members if not mix.looks_like_eval(r["repo_id"])] or list(members)
    ranked = sorted(demos, key=lambda r: (-(r.get("downloads") or 0), r["repo_id"]))
    example = ranked[0]
    return {
        "datasets": len(members),
        "owners": len({_owner(r["repo_id"]) for r in members}),
        "eval_like": sum(1 for r in members if mix.looks_like_eval(r["repo_id"])),
        "episodes": sum(r.get("total_episodes") or 0 for r in members),
        "frames": sum(r.get("total_frames") or 0 for r in members),
        "fps": example.get("fps"),
        "cameras": example.get("cameras") or {},
        "state_dim": example.get("state_dim"),
        "action_dim": example.get("action_dim"),
        "example": example["repo_id"],
        "examples": [r["repo_id"] for r in ranked[:3]],
    }


def _ranked_groups(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups = hubscan.merge_groups(rows)
    return sorted((_group_entry(g) for g in groups.values()),
                  key=lambda g: (-g["datasets"], -g["frames"], g["example"]))


def _labels(labeled: Sequence[Mapping[str, Any]], robot: str) -> dict[str, Any]:
    mine = [r for r in labeled if r.get("robot_type") == robot and r.get("normalized")]
    skills = Counter(r.get("skill") for r in mine if r.get("skill") and r.get("task_status") != "uninformative")
    return {"labeled": len(mine),
            "task_status": dict(Counter(r.get("task_status") or "unknown" for r in mine).most_common()),
            "skills": dict(skills.most_common(SKILLS_TOP))}


def _group_key(g: Mapping[str, Any]) -> tuple:
    return (-g["owners"], -g["datasets"], -g["frames"], g["example"])


def _record_like(g: Mapping[str, Any]) -> dict[str, Any]:
    return {"fps": g["fps"], "cameras": g["cameras"], "state_dim": g["state_dim"], "action_dim": g["action_dim"],
            "joins_datasets": g["datasets"], "joins_owners": g["owners"], "joins_episodes": g["episodes"],
            "copy_features_from": g["example"], "camera_text": _cams(g["cameras"]),
            "how": f"Copy `features` and `fps` from {g['example']}'s meta/info.json (identical names, dtypes, "
                   "shapes) and use the same robot_type"}


def recommendation(groups: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Record like the merge group with the most distinct owners (a shared convention, not one lab's
    uploads), then the most datasets: a new dataset with identical features joins it."""
    shared = [g for g in groups if g["datasets"] >= 2]
    return _record_like(min(shared, key=_group_key)) if shared else None


def by_camera_count(groups: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The same rule for each number of cameras, so a robot with one camera or with a wrist camera has its answer."""
    shared = [g for g in groups if g["datasets"] >= 2]
    counts = sorted({n for g in shared if (n := len(g["cameras"] or {})) > 0})  # 0 cameras: not a visual policy
    return [{"cameras_n": n, **_record_like(min((g for g in shared if len(g["cameras"] or {}) == n), key=_group_key))}
            for n in counts[:MAX_CAMERA_OPTIONS]]


def profile(rows: Sequence[Mapping[str, Any]], robot: str, labeled: Sequence[Mapping[str, Any]] = (),
            source: str = SOURCE_HUB) -> dict[str, Any]:
    mine = [r for r in rows if r.get("loads_meta") and r.get("robot_type") == robot]
    v3 = [r for r in mine if hubscan._is_v3(r)]
    groups = _ranked_groups(v3)
    after = _ranked_groups(hubscan._after_conversion(mine))
    in_groups = sum(g["datasets"] for g in groups if g["datasets"] >= 2)
    return {
        "robot_type": robot, "source": source, "merge_rule": MERGE_RULE,
        "datasets": len(mine),
        "codebase_versions": dict(Counter(r.get("codebase_version") or "(none)" for r in mine).most_common()),
        "lerobot_071_readable": len(v3),
        "episodes_v3": sum(r.get("total_episodes") or 0 for r in v3),
        "frames_v3": sum(r.get("total_frames") or 0 for r in v3),
        "fps": dict(Counter(r.get("fps") for r in v3).most_common()),
        "camera_count": dict(sorted(Counter(len(r.get("cameras") or {}) for r in v3).items())),
        "camera_sets": [{"keys": list(k), "datasets": n} for k, n in
                        Counter(_camera_set(r) for r in v3).most_common(TOP)],
        "merge": {"groups": len(groups), "with_partner": {"n": in_groups, "pct": _pct(in_groups, len(v3))},
                  "largest": groups[:TOP]},
        "after_converting_v21": {"largest": after[0] if after else None,
                                 "v21_datasets": sum(1 for r in mine if r.get("codebase_version") == "v2.1")},
        "licenses": dict(Counter(r.get("license") or r.get("license_declared") or "(none)" for r in mine)
                         .most_common(TOP)),
        "most_downloaded": [r["repo_id"] for r in sorted(mine, key=lambda r: -(r.get("downloads") or 0))[:TOP]],
        "labels": _labels(labeled, robot),
        "record_like": recommendation(groups),
        "record_like_by_camera_count": by_camera_count(groups),
    }


# --------------------------------------------------------------------------- text


def _cams(cameras: Mapping[str, Any]) -> str:
    return ", ".join(f"{k.removeprefix('observation.images.')} {'x'.join(map(str, v or []))}"
                     for k, v in sorted(cameras.items())) or "no cameras"


def _counts(counts: Mapping[Any, int], limit: int = 6) -> str:
    """`{"v3.0": 1996, "v2.1": 1279}` as `v3.0 1,996 · v2.1 1,279` (largest first, at most `limit`)."""
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    text = " · ".join(f"{k} {n:,}" for k, n in items[:limit])
    return text + (f" · {len(items) - limit} more" if len(items) > limit else "") if items else "none"


def _group_line(g: Mapping[str, Any]) -> str:
    return (f"  {g['datasets']:>4} datasets from {g['owners']} owner{'s' if g['owners'] != 1 else ''}, "
            f"{g['episodes']:,} episodes, {g['frames']:,} frames · fps {g['fps']} · {_cams(g['cameras'])} · "
            f"e.g. {g['example']}" + (f" ({g['eval_like']} look like eval rollouts)" if g["eval_like"] else ""))


def render_text(p: Mapping[str, Any]) -> str:
    m = p["merge"]
    lines = [
        f"{p['robot_type']}: {p['datasets']:,} datasets on {p['source']}",
        (f"  lerobot 0.7.1 reads {p['lerobot_071_readable']:,} (codebase v3.x): {p['episodes_v3']:,} episodes, "
         f"{p['frames_v3']:,} frames; versions {_counts(p['codebase_versions'])}"),
        f"  fps: {_counts({f'{k} fps': n for k, n in p['fps'].items()})}",
        f"  cameras per dataset: {_counts({f'{k} cam': n for k, n in p['camera_count'].items()})}",
        (f"Merge groups ({p['merge_rule']}): {m['groups']:,}; {m['with_partner']['n']:,} datasets "
         f"({m['with_partner']['pct']} %) have at least one partner. Largest:"),
    ]
    lines += [_group_line(g) for g in m["largest"]]
    after = p["after_converting_v21"]["largest"]
    if after and m["largest"] and after["datasets"] > m["largest"][0]["datasets"]:
        lines.append(f"After converting the {p['after_converting_v21']['v21_datasets']:,} v2.1 datasets with "
                     f"lerobot's official converter, the largest group would hold {after['datasets']:,} datasets "
                     f"({after['episodes']:,} episodes).")
    rec = p["record_like"]
    if rec:
        lines.append(f"Record to merge (the layout most owners share): fps {rec['fps']}, cameras "
                     f"{_cams(rec['cameras'])}, state {rec['state_dim']}, action {rec['action_dim']} -> joins "
                     f"{rec['joins_datasets']} datasets from {rec['joins_owners']} owners "
                     f"({rec['joins_episodes']:,} episodes). {rec['how']}.")
        options = p.get("record_like_by_camera_count") or []
        if len(options) > 1:
            lines.append("  By number of cameras (same rule):")
            lines += [f"    {o['cameras_n']} cam: {_cams(o['cameras'])} at {o['fps']} fps -> {o['joins_datasets']} "
                      f"datasets, {o['joins_owners']} owners, {o['joins_episodes']:,} episodes; copy from "
                      f"{o['copy_features_from']}" for o in options]
    lab = p["labels"]
    if lab["labeled"]:
        lines.append(f"Skills in the {lab['labeled']} labeled census datasets: {_counts(lab['skills'] or {})}")
    lines.append(f"Licenses: {_counts(p['licenses'])}")
    lines.append(f"Most downloaded: {', '.join(p['most_downloaded'])}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI


def _run(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    try:
        rows, source = load_rows(data_dir)
        labeled_path = data_dir / "census.jsonl"
        labeled = harvest.read_jsonl(labeled_path) if labeled_path.is_file() else []
    except (OSError, ValueError) as exc:
        print(f"robocensus robot: {exc}", file=sys.stderr)
        return 2
    robot, suggestions = resolve_robot(args.robot_type, rows)
    if robot is None:
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        print(f"robocensus robot: no dataset declares robot_type {args.robot_type!r}.{hint}", file=sys.stderr)
        return 1
    result = profile(rows, robot, labeled, source)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_text(result))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("robot", help="What the Hub holds for one robot, and how to record so a dataset merges.")
    p.add_argument("robot_type", help="robot_type as in meta/info.json, e.g. so101_follower (case-insensitive)")
    p.add_argument("--data-dir", default="data", help="data directory (default: %(default)s)")
    p.add_argument("--json", default=None, help="also write the profile as JSON here")
    p.set_defaults(func=_run)
