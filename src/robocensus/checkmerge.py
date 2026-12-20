"""The merge section of `robocensus check`: exact partners, the nearest merge group, and what blocks the largest.

Exact partners come from `partners.find_partners`; groups and their differences from `featurediff`.
lerobot 0.7.1 cannot rename a feature, so no lerobot rename command is given; `robocensus fix plan` prints the
steps (`robocensus fix apply` renames the camera keys of a local copy).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from robocensus import featurediff, mix, partners

PASS, FIX, INFO = "PASS", "FIX", "INFO"
MISSING = "not measured yet"
TOP_PARTNERS = 5
MAX_DETAILS = 4
SRC_NO_RENAME = "lerobot/scripts/lerobot_edit_dataset.py:280-349"
NO_RENAME = (f"lerobot {mix.LEROBOT_VERSION} has no rename operation; checked in {SRC_NO_RENAME} (its operations: "
             "delete_episodes, split, merge, remove_feature, modify_tasks, convert_image_to_video, recompute_stats, "
             "reencode_videos, info) and lerobot/datasets/dataset_tools.py:330 (modify_features adds or removes "
             "features; it does not rename them).")
AFTER_RENAME = ("With these keys, your features equal the group's as lerobot 0.7.1's merge compares them (one "
                "fingerprint per feature); robot_type and fps already match. Check that each camera shows the same "
                "view as the group's camera.")
FIX_PLAN = ("robocensus fix apply renames camera keys on a local copy (meta/info.json, stats, episodes, videos/). "
            "The steps and commands: robocensus fix plan {repo_id}")


def _and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _where(target: Mapping[str, Any]) -> str:
    fps = featurediff.fps_value(target)
    return f"{target.get('robot_type')} group at {f'{fps:g} fps' if fps is not None else 'unknown fps'}"


def _examples(group: Mapping[str, Any]) -> str:
    return f"e.g. {', '.join(group['examples'])}" if group.get("examples") else "no example"


def _rename_lines(best: Mapping[str, Any], where: str) -> tuple[list[str], int]:
    """The headline and detail lines for the best rename-only group, and the number of keys to rename."""
    arrows = [f"{r['from']} → {r['to']}" for r in best["renames"]]
    largest = f", the largest {where}" if best.get("is_largest") else ""
    group = f"a group of {best['datasets']:,} datasets{largest} ({_examples(best)})"
    n_keys = len(best["renames"]) + sum(len(a["yours"]) for a in best["ambiguous"])
    if not best["ambiguous"]:
        head = f"Rename {_and(arrows)} to match {group}."
        details = [f"  {r['from']} → {r['to']}: {r['basis']}" for r in best["renames"]] if len(arrows) > 1 else []
        return [head, *details], n_keys
    lines = [f"Rename cameras to match {group}: the mapping is ambiguous."]
    for a in best["ambiguous"]:
        lines.append(f"  Your {', '.join(a['yours'])} and the group's {', '.join(a['group'])} have the same "
                     "format, and the key names do not say which is which: give each camera the group key "
                     "that shows the same view.")
    if arrows:
        lines.append(f"  Also rename {_and(arrows)}.")
    return lines, n_keys


def _largest_lines(nearest: Mapping[str, Any], where: str) -> list[str]:
    largest, best = nearest.get("largest"), nearest.get("best_rename")
    if largest is None:
        return [f"No other v3.x census dataset is in a {where}."]
    if largest["is_own_group"]:
        return [f"Your group is the largest {where} ({largest['datasets']:,} other datasets)."]
    if best and best["merge_key"] == largest["merge_key"]:
        return []
    labels = [featurediff.KIND_LABELS[k] for k in largest["kinds"] if k != featurediff.CAMERA_RENAME]
    lines = [(f"Largest {where}: {largest['datasets']:,} datasets ({_examples(largest)}). "
             f"What blocks it: {'; '.join(labels) or 'camera renames'}.")]
    lines += [f"  - {d}" for d in largest["details"][:MAX_DETAILS]]
    if len(largest["details"]) > MAX_DETAILS:
        lines.append(f"  - … {len(largest['details']) - MAX_DETAILS} more")
    arrows = [f"{r['from']} → {r['to']}" for r in largest["renames"]
              if not featurediff.role_conflict(r["from"], r["to"])]  # a conflict is already a detail line
    if arrows:
        lines.append(f"  - renames needed too: {_and(arrows)}")
    for a in largest["ambiguous"]:
        lines.append(f"  - camera keys differ too: your {', '.join(a['yours'])} vs the group's "
                     f"{', '.join(a['group'])} ({_ambiguity_note(a)})")
    return lines


def _ambiguity_note(a: Mapping[str, Sequence[str]]) -> str:
    """Why an ambiguous camera set blocks: unknown pairing, plus any camera left without a match."""
    mine, theirs = len(a["yours"]), len(a["group"])
    if mine == theirs:
        return "same format; the key names do not say which is which"
    left = abs(mine - theirs)
    return (f"same format; {mine} of yours vs {theirs} of the group's, so {left} "
            f"{'has' if left == 1 else 'have'} no counterpart, and the key names do not say which is which")


def _partner_lines(exact: Sequence[Mapping[str, Any]]) -> list[str]:
    if not exact:
        return ["Exact partners today: 0."]
    lines = [f"Exact partners today: {len(exact):,} (top {min(len(exact), TOP_PARTNERS)} by downloads):"]
    for p in exact[:TOP_PARTNERS]:
        downloads = f"{p['downloads']:,}" if isinstance(p.get("downloads"), int) else "n/a"
        flags = (", [eval?]" if p.get("eval_like") else "") + (", [dup?]" if p.get("possible_duplicate_of") else "")
        lines.append(f"  {p['repo_id']}  ({downloads} downloads{flags})")
    dups = sum(1 for p in exact if p.get("possible_duplicate_of"))
    if dups:
        lines.append(f"  [dup?] {dups:,} of them have the same episode and frame counts as the target or another "
                     "partner: possibly the same data uploaded again (data files not compared).")
    return lines


def merge_section(target: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """{status, lines, fix, data} for the merge section of the report card."""
    if not target.get("loads_meta") or not target.get("features_merge_key"):
        return {"status": INFO, "lines": [f"{MISSING}: meta/info.json did not load, so there is no merge key."],
                "fix": None, "data": {}}
    if not partners._is_v3(target):
        # The features change with the conversion, so comparing them with v3.x groups now says nothing.
        head = ("Convert to v3.0 first (see Format): lerobot 0.7.1 cannot read a v2.x dataset, so it cannot merge "
                "it. Conversion rewrites meta/info.json; run robocensus check again then.")
        return {"status": INFO, "lines": [head], "fix": None, "data": {"nearest": None}}
    exact = partners.find_partners(target, records)["partners"]
    nearest = featurediff.nearest_groups(target, records)
    distinct = [p for p in exact if not p.get("possible_duplicate_of")]
    data = {"partners_total": len(exact), "possible_duplicates": len(exact) - len(distinct),
            "exact_partners": [p["repo_id"] for p in exact[:TOP_PARTNERS]], "nearest": nearest}
    where = _where(target)
    best = nearest["best_rename"]
    rule = ("Exact partner: same robot_type, fps and features (merge key), codebase v3.x, meta loads. Not checked "
            "(not in meta/info.json): stats dtypes and video time bases (lerobot issues #5733, #5576).")
    tail = [*_partner_lines(exact), *_largest_lines(nearest, where), rule]
    if best and best["datasets"] > len(exact):
        lines, n_keys = _rename_lines(best, where)
        fix = f"rename {n_keys} camera key{'' if n_keys == 1 else 's'} to join {best['datasets']:,} datasets"
        how = [FIX_PLAN.format(repo_id=target.get("repo_id"))] if not best["ambiguous"] else []
        return {"status": FIX, "lines": [*lines, AFTER_RENAME, NO_RENAME, *how, *tail], "fix": fix, "data": data}
    if exact:
        dups = len(exact) - len(distinct)
        unsure = f", {dups:,} of them possibly re-uploads of the same data" if dups else ""
        head = (f"{len(exact):,} exact partner{'' if len(exact) == 1 else 's'} with the same merge key{unsure} "
                "(the census mirror of lerobot 0.7.1's merge check).")
        return {"status": PASS, "lines": [head, *tail], "fix": None, "data": data}
    head = "No exact partner, and no census group is reachable by camera key renames only."
    return {"status": INFO, "lines": [head, *tail], "fix": None, "data": data}
