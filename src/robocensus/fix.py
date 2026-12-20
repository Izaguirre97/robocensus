"""`robocensus fix`: make a dataset merge-compatible with a census group.

`robocensus fix plan <repo_id>` is offline: it reads the census records and compares features as `robocensus check`
does (`featurediff`, one fingerprint per feature). It prints the steps: convert (codebase v2.1), the camera
key renames, and the exact commands, or it refuses and says why renames are not enough. `robocensus fix apply`
renames camera keys in a local LeRobot v3.0 copy (`robocensus.fixapply`); lerobot 0.7.1 has no rename operation.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from robocensus import featurediff, fixapply, harvest, mix, partners

SCHEMA = "robocensus.fix.plan/v1"
READY, FIXABLE, CONVERT_FIRST, REFUSED = "ready", "fixable", "convert_first", "refused"
CONVERT = "python -m lerobot.scripts.convert_dataset_v21_to_v30"
DOWNLOAD = "hf download {repo} --repo-type dataset --local-dir {dir}"
VIEW_CHECK = ("Check that each renamed camera shows the same view as the group's camera: the census compares "
              "camera formats, not pixels.")
HOW_APPLY = ("lerobot 0.7.1 has no rename operation; robocensus fix apply rewrites a local copy (meta/info.json, "
             "meta/stats.json, meta/episodes, data, videos/). Nothing is pushed.")
PUSH_NOTE = "lerobot 0.7.1's converter pushes to the Hub by default; --push-to-hub=false keeps it local."


SOURCE_LABELS = {"local": "local copy", "census": "census record", partners.SOURCE_HUB_SCAN: "Hub scan row",
                 "hub": "read from the Hub"}


class PlanError(RuntimeError):
    """The plan could not be made (unknown dataset, bad input); the message is shown as is."""


# --------------------------------------------------------------------------- targets


def find_record(records: Sequence[Mapping[str, Any]], repo_id: str) -> dict[str, Any] | None:
    """Hub repo ids are case-insensitive."""
    return next((dict(r) for r in records if str(r.get("repo_id", "")).lower() == repo_id.lower()), None)


def local_target(root: Path, repo_id: str) -> dict[str, Any]:
    """A census-like record from a local dataset's meta/info.json (e.g. a converted copy)."""
    info = fixapply.read_info(Path(root))
    parsed = harvest.parse_info(info)
    parsed.pop("total_tasks", None)
    return {"repo_id": repo_id, "loads_meta": True, "error": None, "downloads": None, **parsed}


# --------------------------------------------------------------------------- steps


def _fps(record: Mapping[str, Any]) -> str:
    fps = featurediff.fps_value(record)
    return f"{fps:g} fps" if fps is not None else "unknown fps"


def _name(repo_id: str) -> str:
    return repo_id.split("/", 1)[1]


def _download(repo_id: str, title: str, step: str) -> dict[str, Any]:
    return {"step": step, "title": title, "commands": [DOWNLOAD.format(repo=repo_id, dir=f"./{repo_id}")],
            "notes": []}


def convert_step(repo_id: str, tag: bool | None, local_root: str | None = None) -> dict[str, Any]:
    mine = shlex.quote(local_root) if local_root else f"./{repo_id}"
    cmd = f"{CONVERT} --repo-id={repo_id} --root={mine} --push-to-hub=false"
    if local_root:
        return {"step": "convert", "title": "Convert your local copy to v3.0", "commands": [cmd],
                "notes": [(f"The converter uses the local copy and converts it in place; the v2.1 copy is kept as "
                          f"{mine}_old."), PUSH_NOTE]}
    if tag is True:
        return {"step": "convert", "title": "Convert to v3.0 (the repo has a v2.1 tag)", "commands": [cmd],
                "notes": [(f"The converter downloads revision v2.1 into {mine} and converts it there; the v2.1 "
                          f"copy is kept as {mine}_old."), PUSH_NOTE]}
    download = DOWNLOAD.format(repo=repo_id, dir=mine)
    if tag is False:
        why = ("The repo has no v2.1 git tag: the converter's own download (revision v2.1) fails "
               "(RevisionNotFoundError, data/conversion-proof.json), so download main first. Converting a "
               "local copy is not verified for this dataset.")
    else:
        why = "Whether the repo has a v2.1 tag is not measured; this downloads main first, which works either way."
    return {"step": "convert", "title": "Download, then convert to v3.0", "commands": [download, cmd],
            "notes": [why, PUSH_NOTE]}


def _merge_command(repo_id: str, partner_id: str, mine: str) -> str:
    name = _name(repo_id)
    label = f"local/{name}-fixed" if mine.endswith("-fixed") else f"local/{name}"
    merged = mine.removesuffix("-fixed") + "-merged"
    return (f"lerobot-edit-dataset --new_repo_id=local/{name}-merged --new_root={merged} --operation.type=merge "
            f"--operation.repo_ids=\"['{label}', '{partner_id}']\" "
            f"--operation.roots=\"['{mine}', './{partner_id}']\" --push_to_hub=false")


def build_steps(repo_id: str, partner_id: str, renames: Sequence[Mapping[str, str]],
                convert: dict[str, Any] | None, local_root: str | None = None) -> list[dict[str, Any]]:
    mine = shlex.quote(local_root) if local_root else f"./{repo_id}"
    steps = []
    if convert is not None:
        steps.append(convert)
    elif local_root is None:
        steps.append(_download(repo_id, "Download your dataset (public datasets need no token)", "download"))
    steps.append(_download(partner_id, f"Download {partner_id}, one dataset of the group", "download_partner"))
    if renames:
        flags = " ".join(f"--rename {shlex.quote(r['from'] + '=' + r['to'])}" for r in renames)
        steps.append({"step": "rename", "title": "Rename the camera keys on a local copy",
                      "commands": [f"robocensus fix apply --root {mine} --out {mine}-fixed {flags}"],
                      "notes": [VIEW_CHECK, HOW_APPLY]})
        mine = f"{mine}-fixed"
    steps.append({"step": "merge", "title": f"Merge with lerobot {mix.LEROBOT_VERSION} (local; nothing is pushed)",
                  "commands": [_merge_command(repo_id, partner_id, mine)], "notes": []})
    return steps


# --------------------------------------------------------------------------- plan


def _base(target: Mapping[str, Any], source: str) -> dict[str, Any]:
    return {"schema": SCHEMA, "lerobot_version": mix.LEROBOT_VERSION,
            "target": {"repo_id": target.get("repo_id"), "source": source,
                       "codebase_version": target.get("codebase_version"), "robot_type": target.get("robot_type"),
                       "fps": target.get("fps"), "merge_key": target.get("features_merge_key")},
            "status": REFUSED, "partner": None, "renames": [], "reasons": [], "steps": [], "notes": [],
            "training_utility": partners.TRAINING_UTILITY}


def _group(records: Sequence[Mapping[str, Any]], target: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    groups = featurediff.census_groups(records, target.get("robot_type"), featurediff.fps_value(target),
                                       str(target.get("repo_id", "")))
    return groups.get(key, [])


def _smallest(members: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    def size(r: Mapping[str, Any]) -> tuple[int, str]:
        frames = r.get("total_frames")
        return (frames if isinstance(frames, int) else sys.maxsize, str(r["repo_id"]))

    return min(members, key=size)


def _partner(record: Mapping[str, Any], group_size: int, why: str) -> dict[str, Any]:
    return {"repo_id": record["repo_id"], "group_datasets": group_size, "merge_key": record.get("features_merge_key"),
            "episodes": record.get("total_episodes"), "frames": record.get("total_frames"), "chosen": why}


def _fixable(base: dict[str, Any], target: Mapping[str, Any], partner: dict[str, Any],
             renames: Sequence[Mapping[str, str]], convert: dict[str, Any] | None,
             local_root: str | None) -> dict[str, Any]:
    clean = [{"from": r["from"], "to": r["to"], "basis": r["basis"]} for r in renames]
    steps = build_steps(str(target["repo_id"]), str(partner["repo_id"]), clean, convert, local_root)
    return {**base, "status": FIXABLE, "partner": partner, "renames": clean, "steps": steps}


def _ambiguous_reasons(ambiguous: Sequence[Mapping[str, Sequence[str]]]) -> list[str]:
    out = [f"the camera mapping is ambiguous: your {', '.join(a['yours'])} and the group's "
           f"{', '.join(a['group'])} have the same format, and the key names do not say which is which"
           for a in ambiguous]
    return [*out, ("decide which of your cameras shows which view, then run robocensus fix apply with one "
                   "--rename yours=theirs per camera")]


def _comparison_reasons(comp: Any) -> list[str]:
    labels = [featurediff.KIND_LABELS[k] for k in comp.kinds if k != featurediff.CAMERA_RENAME]
    return [*labels, *comp.details]


def _larger_group_note(target: Mapping[str, Any], records: Sequence[Mapping[str, Any]],
                       best: Mapping[str, Any]) -> str:
    members = _group(records, target, best["merge_key"])
    renames = ", ".join(f"{r['from']} → {r['to']}" for r in best["renames"])
    return (f"Optional: renaming {renames} joins a larger group of {len(members):,} datasets; "
            f"robocensus fix plan {target['repo_id']} --target {_smallest(members)['repo_id']} gives the steps.")


def _plan_best(base: dict[str, Any], target: Mapping[str, Any], records: Sequence[Mapping[str, Any]],
               local_root: str | None) -> dict[str, Any]:
    nearest = featurediff.nearest_groups(target, records)
    best, exact = nearest["best_rename"], nearest["exact_partners"]
    if exact:
        notes = [(f"{exact:,} exact partner{'' if exact == 1 else 's'} already "
                  "(same robot_type, fps and features): no fix needed.")]
        if best and best["datasets"] > exact and not best["ambiguous"]:
            notes.append(_larger_group_note(target, records, best))
        return {**base, "status": READY, "notes": notes}
    if best:
        if best["ambiguous"]:
            return {**base, "reasons": _ambiguous_reasons(best["ambiguous"])}
        members = _group(records, target, best["merge_key"])
        partner = _partner(_smallest(members), len(members), "the smallest dataset of the group by frames")
        return _fixable(base, target, partner, best["renames"], None, local_root)
    largest = nearest["largest"]
    where = f"{target.get('robot_type')} at {_fps(target)}"
    if largest is None:
        return {**base, "reasons": [f"no other v3.x census dataset is in a {where} group"]}
    reasons = [f"largest {where} group: {largest['datasets']:,} datasets (e.g. {', '.join(largest['examples'])})",
               *[featurediff.KIND_LABELS[k] for k in largest["kinds"] if k != featurediff.CAMERA_RENAME],
               *largest["details"]]
    return {**base, "reasons": reasons}


def _partner_blockers(target: Mapping[str, Any], partner: Mapping[str, Any]) -> list[str]:
    pid = partner["repo_id"]
    if not partner.get("loads_meta") or not partner.get("features_merge_key"):
        return [f"{pid}: meta/info.json did not load, so it cannot be compared"]
    if not featurediff.is_v3(partner):
        return [f"{pid} is codebase {partner.get('codebase_version')}: lerobot {mix.LEROBOT_VERSION} merges v3.x only"]
    out = []
    if target.get("robot_type") != partner.get("robot_type"):
        out.append(f"robot_type {target.get('robot_type')} vs {partner.get('robot_type')}: the merge needs the same "
                   "robot_type (aggregate.py validate_all_metadata), and a rename does not change it")
    if featurediff.fps_value(target) != featurediff.fps_value(partner):
        out.append(f"fps {target.get('fps')} vs {partner.get('fps')}: the merge needs the same fps "
                   "(aggregate.py validate_all_metadata), and a rename does not change it")
    return out


def _plan_with_partner(base: dict[str, Any], target: Mapping[str, Any], partner: Mapping[str, Any],
                       records: Sequence[Mapping[str, Any]], local_root: str | None) -> dict[str, Any]:
    blockers = _partner_blockers(target, partner)
    if blockers:
        return {**base, "reasons": blockers}
    group = _group(records, target, str(partner["features_merge_key"]))
    entry = _partner(partner, len(group), "given with --target")
    if partner["features_merge_key"] == target.get("features_merge_key"):
        return {**base, "status": READY, "partner": entry, "notes": [(f"{partner['repo_id']} is an exact partner "
                                                                     "already: no fix needed.")]}
    comp = featurediff.compare(target, partner)
    if comp is None:
        return {**base, "reasons": ["a census record has no per-feature fingerprints, so renames cannot be found"]}
    if comp.rename_only and comp.ambiguous:
        return {**base, "reasons": _ambiguous_reasons(comp.as_dict()["ambiguous"])}
    if comp.rename_only:
        return _fixable(base, target, entry, comp.as_dict()["renames"], None, local_root)
    return {**base, "reasons": _comparison_reasons(comp)}


def _conversion_row(conversion: Mapping[str, Any] | None, repo_id: str) -> Mapping[str, Any]:
    rows = (conversion or {}).get("rows") or {}
    return next((v for k, v in rows.items() if k.lower() == repo_id.lower() and isinstance(v, Mapping)), {})


def _plan_v21(base: dict[str, Any], target: Mapping[str, Any], records: Sequence[Mapping[str, Any]],
              partner: Mapping[str, Any] | None, conversion: Mapping[str, Any] | None,
              local_root: str | None) -> dict[str, Any]:
    repo_id = str(target["repo_id"])
    row = _conversion_row(conversion, repo_id)
    convert = convert_step(repo_id, row.get("t"), local_root)
    kc = row.get("kc")
    if partner is not None:
        blockers = _partner_blockers(target, partner)
        if blockers:
            return {**base, "reasons": blockers}
    key = str(partner["features_merge_key"]) if partner is not None else kc
    members = _group(records, target, key) if key else []
    if kc and key == kc and (members or partner is not None):
        chosen = partner if partner is not None else _smallest(members)
        why = "given with --target" if partner is not None else "the smallest dataset of the group by frames"
        return _fixable(base, target, _partner(chosen, len(members), why), [], convert, local_root)
    why = ("its merge key after conversion is not in data/conversion.json (run robocensus conversion)" if not kc else
           "its merge key after conversion (data/conversion.json) matches no v3.x census group, so camera "
           "renames may be needed")
    replan = (f"Conversion adds fps to every non-video feature, and the census keeps fingerprints of the "
              f"features as they are now, so renames are planned on the converted copy: robocensus fix plan {repo_id} "
              f"--root {shlex.quote(local_root) if local_root else './' + repo_id}"
              + (f" --target {partner['repo_id']}" if partner is not None else ""))
    return {**base, "status": CONVERT_FIRST, "steps": [convert], "reasons": [f"convert first: {why}"],
            "notes": [replan]}


def plan(target: Mapping[str, Any], records: Sequence[Mapping[str, Any]], *, partner_id: str | None = None,
         conversion: Mapping[str, Any] | None = None, local_root: str | None = None,
         source: str = "census") -> dict[str, Any]:
    """The fix plan for `target` (a census-like record). Raises PlanError for an unknown --target."""
    base = _base(target, "local" if local_root else source)
    partner = None
    if partner_id is not None:
        partner = find_record(records, partner_id)
        if partner is None:
            raise PlanError(f"--target {partner_id}: not in the census ({len(records):,} records)")
        if str(partner["repo_id"]).lower() == str(target.get("repo_id", "")).lower():
            raise PlanError("--target is the dataset itself")
    if not target.get("loads_meta") or not target.get("features_merge_key"):
        return {**base, "reasons": [(f"meta/info.json did not load ({target.get('error') or 'unknown error'}), "
                                    "so there is nothing to compare")]}
    version = target.get("codebase_version")
    if version == "v2.1":
        return _plan_v21(base, target, records, partner, conversion, local_root)
    if not featurediff.is_v3(target):
        return {**base, "reasons": [(f"codebase {version}: lerobot {mix.LEROBOT_VERSION} only converts v2.1 to v3.0 "
                                    "(scripts/convert_dataset_v21_to_v30.py); bring it to v2.1 first")]}
    if partner is not None:
        return _plan_with_partner(base, target, partner, records, local_root)
    return _plan_best(base, target, records, local_root)


# --------------------------------------------------------------------------- text and CLI


def _headline(result: Mapping[str, Any]) -> str:
    status, partner = result["status"], result["partner"]
    if status == READY:
        return "Status: ready, no fix needed."
    if status == REFUSED:
        return "Status: refused. Renames are not enough:"
    if status == CONVERT_FIRST:
        return "Status: convert first, then plan the renames on the converted copy."
    n = len(result["renames"])
    what = f"rename {n} camera key{'' if n == 1 else 's'}" if n else "convert"
    t = result["target"]
    return (f"Status: fixable. {what[0].upper() + what[1:]} to join a group of {partner['group_datasets']:,} "
            f"datasets ({t['robot_type']}, {_fps(t)}).")


def render_text(result: Mapping[str, Any]) -> str:
    t = result["target"]
    lines = [f"RoboCensus fix plan: {t['repo_id']} ({SOURCE_LABELS.get(t['source'], 'census record')})",
             _headline(result)]
    lines += [f"  - {r}" for r in result["reasons"]]
    if result["partner"] and result["status"] == FIXABLE:
        p = result["partner"]
        lines.append(f"Merge partner: {p['repo_id']} ({p['chosen']}).")
    if result["renames"]:
        lines.append("Renames:")
        lines += [f"  {r['from']} → {r['to']}  ({r['basis']})" for r in result["renames"]]
    if result["steps"]:
        lines.append("Steps:")
    for i, step in enumerate(result["steps"], 1):
        lines.append(f"  {i}. {step['title']}:")
        lines += [f"     {c}" for c in step["commands"]]
        lines += [f"     {n}" for n in step["notes"]]
    lines += result["notes"]
    lines.append(f"Training utility: {result['training_utility']}.")
    return "\n".join(lines)


def _run_plan(args: argparse.Namespace) -> int:
    try:
        repo_id = partners.check_repo_id(args.repo_id.strip())
        partner_id = partners.check_repo_id(args.target.strip()) if args.target else None
        records = mix.load_jsonl(Path(args.records))
        records, _ = partners.with_hub_rows(records, None if args.no_hub else Path(args.hub_facts))
        conv_path = Path(args.conversion)
        conversion = json.loads(conv_path.read_text(encoding="utf-8")) if conv_path.is_file() else None
    except (OSError, ValueError) as exc:
        print(f"robocensus fix plan: {exc}", file=sys.stderr)
        return 2
    try:
        if args.root:
            target, source = local_target(Path(args.root), repo_id), "local"
        else:
            by_id = {str(r.get("repo_id")): r for r in records}
            target, source = partners._resolve_target(repo_id, by_id, args.offline, prog="robocensus fix plan")
    except (OSError, ValueError) as exc:
        print(f"robocensus fix plan: {exc}", file=sys.stderr)
        return 2
    except partners.PartnersError as exc:
        print(f"robocensus fix plan: {exc}", file=sys.stderr)
        return 1
    try:
        result = plan(target, records, partner_id=partner_id, conversion=conversion, local_root=args.root,
                      source=source)
    except PlanError as exc:
        print(f"robocensus fix plan: {exc}", file=sys.stderr)
        return 1
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_text(result))
    return 1 if result["status"] == REFUSED else 0


def _run_apply(args: argparse.Namespace) -> int:
    try:
        renames = fixapply.parse_renames(args.rename or [])
        report = fixapply.apply(Path(args.root), renames, out=Path(args.out) if args.out else None,
                                in_place=args.in_place)
    except (fixapply.FixError, OSError) as exc:
        print(f"robocensus fix apply: {exc}", file=sys.stderr)
        return 2
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(fixapply.render_text(report))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("fix", help="Make a dataset merge-compatible: plan the steps, rename camera keys locally.",
                       description=__doc__.split("\n\n")[0])
    fsub = p.add_subparsers(dest="fix_command", required=True)
    pp = fsub.add_parser("plan", help="The steps (convert, camera renames, commands) to join a group; reads only "
                                         "meta/info.json from the Hub for a dataset outside the census.")
    pp.add_argument("repo_id", help="your dataset, owner/name")
    pp.add_argument("--target", default=None, help="merge with this census dataset (default: the best group)")
    pp.add_argument("--records", default="data/census.jsonl", help="census records (default: %(default)s)")
    pp.add_argument("--conversion", default="data/conversion.json", help="v2.1 conversion facts (%(default)s)")
    pp.add_argument("--root", default=None, help="plan from a local copy's meta/info.json (e.g. after converting)")
    pp.add_argument("--hub-facts", default="data/hub/hub-facts.jsonl.gz",
                    help="Hub scan rows, searched too (default: %(default)s)")
    pp.add_argument("--no-hub", action="store_true", help="census records only, not the Hub scan rows")
    pp.add_argument("--offline", action="store_true",
                    help="never read the Hub; a dataset outside the census and the scan is an error")
    pp.add_argument("--json", default=None, help="also write the plan as JSON here")
    pp.set_defaults(func=_run_plan)
    pa_ = fsub.add_parser("apply", help="Rename camera keys in a local LeRobot v3.0 dataset (no network).")
    pa_.add_argument("--root", required=True, help="local LeRobot v3.0 dataset folder")
    pa_.add_argument("--rename", action="append", metavar="OLD=NEW", help="camera key rename; repeat per camera")
    pa_.add_argument("--out", default=None, help="write the renamed copy here (new or empty folder)")
    pa_.add_argument("--in-place", action="store_true",
                     help="rename in --root itself instead of a copy; not atomic: checks run first, but a failure "
                          "midway (disk full, interrupt) can leave it half renamed, so prefer --out")
    pa_.add_argument("--json", default=None, help="also write the report as JSON here")
    pa_.set_defaults(func=_run_apply)
