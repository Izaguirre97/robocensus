"""`robocensus diff A B`: can lerobot merge these two datasets, and if not, what separates them and how to fix it.

lerobot 0.7.1 merges datasets only with the same robot_type, fps and features (`aggregate.py:123-157`,
`features_equal_for_merge`). Records come from the Hub-wide scan, the census, or (unless --offline)
the dataset's own meta/info.json on the public Hub.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from robocensus import conversion, featurediff, harvest, hubscan

MERGEABLE = "mergeable"
FIXABLE = "fixable"
BLOCKED = "blocked"
MARKER_DETAIL = ("features differ only by the per-feature 'fps' that lerobot's v2.1->v3.0 converter writes "
                 "(data/conversion.json); lerobot 0.7.1 treats them as different")


def _count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _side(r: Mapping[str, Any]) -> dict[str, Any]:
    return {k: r.get(k) for k in ("repo_id", "codebase_version", "robot_type", "fps", "total_episodes",
                                  "total_frames", "cameras", "state_dim", "action_dim", "features_merge_key")}


def _v21(r: Mapping[str, Any]) -> bool:
    return r.get("codebase_version") == conversion.CONVERTIBLE


def _effective_key(r: Mapping[str, Any]) -> str | None:
    """The merge key once a v2.1 dataset is converted with lerobot's official converter."""
    return r.get("kc") if _v21(r) and r.get("kc") else r.get("features_merge_key")


def _blockers(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[dict[str, str]]:
    out = []
    for side in (a, b):
        if not featurediff.is_v3(side):
            fix = ("convert it with lerobot's official converter first (robocensus mix --convert-v21 plans it)"
                   if _v21(side) else "lerobot 0.7.1 reads codebase v3.x only; no official converter for this version")
            out.append({"what": f"{side['repo_id']} is codebase {side.get('codebase_version')}", "fix": fix})
    if a.get("robot_type") != b.get("robot_type"):
        out.append({"what": f"robot_type differs ({a.get('robot_type')} vs {b.get('robot_type')})",
                    "fix": "lerobot merges one robot_type only; editing robot_type is safe only if both are the "
                           "same robot under two names"})
    if featurediff.fps_value(a) != featurediff.fps_value(b):
        out.append({"what": f"fps differs ({a.get('fps')} vs {b.get('fps')})",
                    "fix": "resampling is not a metadata fix; pick datasets recorded at the same fps"})
    return out


def _feature_part(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """(the feature comparison, whether features match once converted)."""
    ka, kb = _effective_key(a), _effective_key(b)
    if ka and ka == kb:
        return None, True
    if a.get("kn") and a.get("kn") == b.get("kn"):
        return {"kinds": ["conversion_marker"], "renames": [], "ambiguous": [],
                "details": [MARKER_DETAIL]}, False
    comp = featurediff.compare(a, b)
    return (comp.as_dict() if comp else {"kinds": ["unknown"], "renames": [], "ambiguous": [],
                                         "details": ["no per-feature fingerprints for one side"]}), False


def diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    blockers = _blockers(a, b)
    features, same = _feature_part(a, b)
    hard = [x for x in blockers if "convert it" not in x["fix"]]
    if same and not blockers:
        verdict = MERGEABLE
    elif not hard and (same or (features and features["kinds"] == [featurediff.CAMERA_RENAME])):
        verdict = FIXABLE
    else:
        verdict = BLOCKED
    steps = [x["fix"] for x in blockers if "convert it" in x["fix"]] if verdict == FIXABLE else []
    if verdict == FIXABLE and features and features["kinds"] == [featurediff.CAMERA_RENAME]:
        renames = " ".join(f"--rename {r['from']}={r['to']}" for r in features["renames"])
        if features["ambiguous"]:
            steps.append("decide which camera is which (same format, the names do not tell), then rename on a "
                         f"local copy: robocensus fix apply --root <local copy of {a['repo_id']}> --out <renamed copy> "
                         "--rename old=new")
        else:
            steps.append(f"rename {a['repo_id']}'s cameras on a local copy: robocensus fix plan {a['repo_id']} "
                         f"--target {b['repo_id']} ({renames})")
    return {"a": _side(a), "b": _side(b), "verdict": verdict, "blockers": blockers, "features": features,
            "steps": steps, "possible_duplicate": _same_counts(a, b) and verdict == MERGEABLE}


def _same_counts(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    counts = [(r.get("total_episodes"), r.get("total_frames")) for r in (a, b)]
    return all(isinstance(x, int) and x > 0 for x in counts[0]) and counts[0] == counts[1]


MAX_DETAILS_WHEN_BLOCKED = 2
NOT_CHECKED = ("Not visible in meta/info.json, so not checked: stats dtypes and video time bases; both have been "
               "reported to break merges whose features matched (lerobot issues #5733, #5576).")


def render_text(res: Mapping[str, Any]) -> str:
    a, b = res["a"], res["b"]
    lines = [f"{a['repo_id']}  vs  {b['repo_id']}"]
    for side in (a, b):
        cams = ", ".join(k.removeprefix("observation.images.") for k in sorted(side.get("cameras") or {}))
        counts = (f" · {_count(side['total_episodes'], 'episode')}, {_count(side['total_frames'], 'frame')}"
                  if isinstance(side.get("total_episodes"), int) and isinstance(side.get("total_frames"), int) else "")
        lines.append(f"  {side['repo_id']}: {side.get('codebase_version')} · {side.get('robot_type')} · "
                     f"fps {side.get('fps')} · state {side.get('state_dim')} · action {side.get('action_dim')} · "
                     f"cameras {cams or 'none'}{counts}")
    head = {MERGEABLE: "MERGEABLE: lerobot can merge them as they are.",
            FIXABLE: "FIXABLE: not mergeable as they are; a metadata fix closes the gap.",
            BLOCKED: "BLOCKED: lerobot cannot merge them."}[res["verdict"]]
    lines.append(head)
    if res["verdict"] == MERGEABLE:
        lines.append(f"  {NOT_CHECKED}")
    if res.get("possible_duplicate"):
        lines.append("  [dup?] same episode and frame counts: possibly the same data uploaded twice (data files not "
                     "compared); merging both would count it twice.")
    for x in res["blockers"]:
        lines.append(f"  - {x['what']}: {x['fix']}")
    f = res["features"]
    if f:
        lines.append(f"  features: {', '.join(featurediff.KIND_LABELS.get(k, k) for k in f['kinds'])}")
        lines += [f"    {r['from']} -> {r['to']} ({r['basis']})" for r in f["renames"]]
        lines += [f"    {', '.join(x['yours'])}  <->  {', '.join(x['group'])} (same format; which is which is "
                  "not in the metadata)" for x in f["ambiguous"]]
        details = [d.replace("the group's", f"{b['repo_id']}'s") for d in f["details"]]
        hard = any("convert it" not in x["fix"] for x in res["blockers"])
        if hard and len(details) > MAX_DETAILS_WHEN_BLOCKED:
            lines += [f"    {d}" for d in details[:MAX_DETAILS_WHEN_BLOCKED]]
            lines.append(f"    ... {len(details) - MAX_DETAILS_WHEN_BLOCKED} more (--json lists them all)")
        else:
            lines += [f"    {d}" for d in details]
    if res["steps"]:
        lines.append("Steps: " + "; then ".join(res["steps"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- loading


def _index(data_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    facts = data_dir / harvest.FACTS_NAME
    if facts.is_file() or facts.with_name(facts.name + ".gz").is_file():
        out.update({r["repo_id"]: r for r in harvest.read_jsonl(facts)})
    conv = data_dir / "conversion.json"
    if conv.is_file():
        for repo, keys in (json.loads(conv.read_text(encoding="utf-8")).get("rows") or {}).items():
            if repo in out:
                out[repo] = {**out[repo], **keys}
    hub = data_dir / hubscan.HUB_DIR / hubscan.FACTS_NAME
    if hub.is_file():
        out.update({r["repo_id"]: r for r in hubscan.read_rows(hub) if r.get("loads_meta")})
    return out


def lookup(repo_id: str, index: Mapping[str, Mapping[str, Any]], offline: bool) -> dict[str, Any]:
    known = index.get(repo_id) or next((r for k, r in index.items() if k.lower() == repo_id.lower()), None)
    if known is not None:
        return dict(known)
    if offline:
        raise ValueError(f"{repo_id} is not in the census or the Hub scan (drop --offline to read it live)")
    with harvest.make_client() as client:
        row = hubscan.fetch_row(harvest.Hub(client), {"repo_id": repo_id})
    if not row["loads_meta"]:
        raise ValueError(f"{repo_id}: {row['error']}")
    return row


def _run(args: argparse.Namespace) -> int:
    try:
        index = _index(Path(args.data_dir))
        a, b = (lookup(r, index, args.offline) for r in (args.a, args.b))
    except (OSError, ValueError) as exc:
        print(f"robocensus diff: {exc}", file=sys.stderr)
        return 2
    res = diff(a, b)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_text(res))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("diff", help="Can lerobot merge two datasets? What separates them, and the fix.")
    p.add_argument("a", help="first dataset, owner/name")
    p.add_argument("b", help="second dataset, owner/name")
    p.add_argument("--data-dir", default="data", help="data directory (default: %(default)s)")
    p.add_argument("--offline", action="store_true", help="never read the Hub; census and Hub scan only")
    p.add_argument("--json", default=None, help="also write the result as JSON here")
    p.set_defaults(func=_run)
