"""`robocensus check <repo_id>`: a report card for a LeRobot dataset's author.

Six sections, each PASS, FIX or INFO: format, metadata, stats file, task text, merge (exact partners and
the nearest merge group, see `featurediff`) and camera naming. Metadata only: no data file or video is
read. A dataset outside the census is read live from the public Hub (no token). Every lerobot command
printed here was read in the lerobot 0.7.1 source; see `docs/lerobot-0.7.1-notes.md`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from robocensus import checkmerge, harvest, mix, partners
from robocensus.taskrule import is_uninformative

SCHEMA = "robocensus.check/v1"
PASS, FIX, INFO = "PASS", "FIX", "INFO"
MISSING = "not measured yet"
REPO_URL = "https://github.com/izaguirre97/robocensus"
MAX_TASKS_SHOWN = 5
SRC_CONVERT = "lerobot/scripts/convert_dataset_v21_to_v30.py:17-26,578-583"
SRC_RECOMPUTE = "lerobot/scripts/lerobot_edit_dataset.py:328-337,696-757"
SRC_ANNOTATE = "lerobot/scripts/lerobot_annotate.py:16-35"
TITLES = {"format": "Format", "metadata": "Metadata", "stats": "Stats file", "tasks": "Task text",
          "merge": "Merge", "naming": "Camera naming"}


class CheckError(RuntimeError):
    """The target could not be read; the message says why and is shown as is."""


def _section(name: str, status: str, lines: Sequence[str], fix: str | None = None,
             data: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"name": name, "title": TITLES[name], "status": status, "fix": fix if status == FIX else None,
            "lines": list(lines), "data": dict(data or {})}


# --------------------------------------------------------------------------- sections


def format_section(t: Mapping[str, Any]) -> dict[str, Any]:
    version = t.get("codebase_version")
    if partners._is_v3(t):
        return _section("format", PASS, [f"codebase {version}; lerobot {mix.LEROBOT_VERSION} reads it."])
    if not t.get("loads_meta"):
        return _section("format", INFO, [f"{MISSING}: meta/info.json did not load."])
    if version is None:
        return _section("format", FIX, ["meta/info.json has no codebase_version."], "declare codebase_version")
    if version == "v2.1":
        return _section("format", FIX, [
            (f"codebase v2.1: lerobot {mix.LEROBOT_VERSION} reads v3.x only (BackwardCompatibilityError). "
            "Convert it:"), partners.convert_hint(t),
            ("The script pushes the converted dataset to your repo on the Hub (main branch, tag v3.0); add "
             f"--push-to-hub=false to keep it local ({SRC_CONVERT})."),
            "Conversion rewrites meta/info.json: run robocensus check again afterwards."], "convert to v3.0")
    if isinstance(version, str) and version.startswith("v2"):
        return _section("format", FIX, [
            (f"codebase {version}: lerobot {mix.LEROBOT_VERSION} reads v3.x only, and it only converts v2.1 to "
            "v3.0 (scripts/convert_dataset_v21_to_v30.py is its one converter). Bring it to v2.1 first, then:"),
            partners.convert_hint({**t, "codebase_version": "v2.1"})], "convert to v3.0")
    return _section("format", INFO, [f"codebase {version}: not v3.x; lerobot {mix.LEROBOT_VERSION} reads v3.x only."])


def metadata_section(t: Mapping[str, Any]) -> dict[str, Any]:
    if not t.get("loads_meta"):
        return _section("metadata", FIX, [f"meta/info.json did not load: {t.get('error') or 'unknown error'}."],
                        "fix meta/info.json")
    episodes, frames = t.get("total_episodes"), t.get("total_frames")
    size = ", ".join(x for x in (_plural(episodes, "episode") if isinstance(episodes, int) else "",
                                 _plural(frames, "frame") if isinstance(frames, int) else "") if x) or "size not declared"
    return _section("metadata", PASS, [(f"meta/info.json loads (robot_type {t.get('robot_type')}, "
                                       f"fps {t.get('fps')}, {size}).")])


def stats_section(t: Mapping[str, Any]) -> dict[str, Any]:
    which = "meta/stats.json or meta/episodes_stats.jsonl" if t.get("codebase_version") == "v2.1" else "meta/stats.json"
    present = t.get("has_stats") if t.get("loads_meta") else None
    if present is True:
        return _section("stats", PASS, [f"present ({which})."])
    if present is None:
        return _section("stats", INFO, [f"{MISSING}: whether {which} exists."])
    after = " after converting to v3.0" if not partners._is_v3(t) else ""
    return _section("stats", FIX, [
        f"missing ({which}).",
        (f"lerobot {mix.LEROBOT_VERSION} can write meta/stats.json with lerobot-edit-dataset --operation.type "
         f"recompute_stats{after}; it works on a local copy of the dataset ({SRC_RECOMPUTE}).")], "add a stats file")


def tasks_section(t: Mapping[str, Any]) -> dict[str, Any]:
    tasks = [x for x in (t.get("tasks") or []) if isinstance(x, str)]
    if not t.get("loads_meta") or not tasks:
        why = "meta/info.json did not load" if not t.get("loads_meta") else (t.get("error") or "no task strings")
        return _section("tasks", INFO, [f"{MISSING}: the task strings were not read ({why})."])
    flags = [(task, is_uninformative(task)) for task in tasks]
    bad = sum(1 for _, b in flags if b)
    n_total = t.get("n_tasks") if isinstance(t.get("n_tasks"), int) else len(tasks)
    read = f"{len(tasks)} of {n_total:,} read" if n_total > len(tasks) else f"{len(tasks)} declared"
    shown = [f"  {task!r}: {'uninformative' if b else 'informative'}" for task, b in flags[:MAX_TASKS_SHOWN]]
    if len(flags) > MAX_TASKS_SHOWN:
        shown.append(f"  … {len(flags) - MAX_TASKS_SHOWN} more")
    rule = "Rule: placeholders, single words or text with no letters are uninformative (robocensus.taskrule)."
    if bad == 0:
        return _section("tasks", PASS, [f"Every task string says what the robot does ({read}).", *shown, rule])
    if bad < len(flags):
        return _section("tasks", INFO, [f"{bad} of {len(flags)} task strings are uninformative ({read}).",
                                        *shown, rule])
    after = " after converting to v3.0" if not partners._is_v3(t) else ""
    return _section("tasks", FIX, [
        f"Every task string is uninformative ({read}).", *shown, rule,
        "Write a task that says what the robot does (verb + object), e.g. 'pick up the red cube'.",
        f"lerobot {mix.LEROBOT_VERSION} rewrites the task in place{after} ({mix.SRC_MODIFY}):",
        (f"lerobot-edit-dataset --repo_id {t['repo_id']} --operation.type modify_tasks "
         '--operation.new_task "<what the robot does>" --push_to_hub true'),
        (f"lerobot-annotate (lerobot {mix.LEROBOT_VERSION}) writes VLM language annotations from the videos "
         f"(language_persistent and language_events columns); it does not replace the task string ({SRC_ANNOTATE})."),
    ], "write an informative task")


def naming_section(t: Mapping[str, Any], state: Mapping[str, Any] | None) -> dict[str, Any]:
    mine = sorted(t.get("cameras") or {})
    if not t.get("loads_meta"):
        return _section("naming", INFO, [f"{MISSING}: meta/info.json did not load."])
    rows = ((state or {}).get("camera_naming") or {}).get("robot_types") or []
    row = next((r for r in rows if r.get("robot_type") == t.get("robot_type")), None)
    if row is None:
        return _section("naming", INFO, [(f"{MISSING} for robot_type {t.get('robot_type')}: the census table "
                                         "covers the largest robot types with at least 5 datasets.")])
    common = list(row.get("most_common_set") or [])
    used = row.get("most_common_set_datasets")
    share = f"{used:,} of {row['datasets']:,} datasets" if isinstance(used, int) else f"{MISSING} how many"
    keys = ", ".join(common) or "(no camera)"
    if mine == sorted(common):
        return _section("naming", PASS, [(f"Your camera keys are the most common set for {row['robot_type']} "
                                         f"({share}): {keys}.")], data={"most_common_set": common})
    return _section("naming", INFO, [(f"Your camera keys differ from the most common set for {row['robot_type']} "
                                     f"({share})."), f"  yours: {', '.join(mine) or '(no camera)'}",
                                     f"  most common: {keys}"], data={"most_common_set": common})


# --------------------------------------------------------------------------- report


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 'es' if word.endswith('x') else 's'}"


def summary(sections: Sequence[Mapping[str, Any]], partners_n: int, v3: bool, dups: int = 0) -> str:
    fixes = [s["fix"] for s in sections if s["status"] == FIX and s["fix"]]
    if fixes:
        return f"{_plural(len(fixes), 'fix')}: {'; '.join(fixes)}."
    if v3 and partners_n:
        unsure = (f" ({dups} {'is possibly a re-upload' if dups == 1 else 'are possibly re-uploads'} of the same "
                  "data)") if dups else ""
        return f"No fixes: merge-ready with {_plural(partners_n, 'partner')}{unsure}."
    return "No fixes." + ("" if partners_n else " No exact merge partner in the census yet.")


def build_report(target: Mapping[str, Any], source: str, records: Sequence[Mapping[str, Any]],
                 state: Mapping[str, Any] | None,
                 merge_records: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """`merge_records` (census plus Hub-scan rows) is searched for partners; `records` alone for the rest."""
    merge = checkmerge.merge_section(target, records if merge_records is None else merge_records)
    sections = [format_section(target), metadata_section(target), stats_section(target), tasks_section(target),
                _section("merge", merge["status"], merge["lines"], merge["fix"], merge["data"]),
                naming_section(target, state)]
    n_partners = merge["data"].get("partners_total") or 0
    out = {
        "schema": SCHEMA, "lerobot_version": mix.LEROBOT_VERSION, "census_records": len(records),
        "merge_search_rows": len(records if merge_records is None else merge_records),
        "target": {"repo_id": target.get("repo_id"), "source": source, "revision": target.get("revision"),
                   "robot_type": target.get("robot_type"), "fps": target.get("fps"),
                   "codebase_version": target.get("codebase_version"),
                   "merge_key": target.get("features_merge_key"), "cameras": sorted(target.get("cameras") or {})},
        "summary": summary(sections, n_partners, partners._is_v3(target),
                           int(merge["data"].get("possible_duplicates") or 0)),
        "fixes": [s["fix"] for s in sections if s["status"] == FIX and s["fix"]],
        "sections": sections,
        "training_utility": partners.TRAINING_UTILITY,
    }
    return {**out, "badge": badge_info(out, merge["data"])}


def shields_escape(text: str) -> str:
    """shields.io static badge path text: '-' -> '--', '_' -> '__', the rest percent-encoded."""
    return quote(text.replace("-", "--").replace("_", "__"), safe="")


def badge_info(result: Mapping[str, Any], merge: Mapping[str, Any]) -> dict[str, str]:
    version = result["target"]["codebase_version"]
    status = {s["name"]: s["status"] for s in result["sections"]}
    best = (merge.get("nearest") or {}).get("best_rename")
    n = merge.get("partners_total") or 0
    if status["metadata"] == FIX:
        message, color = "metadata does not load", "red"
    elif not (isinstance(version, str) and version.startswith("v3")):
        message, color = "convert to v3 first", "orange"
    elif status["merge"] == FIX and best:
        message, color = f"rename cameras · join {best['datasets']:,}", "yellow"
    elif n:
        dups = int(merge.get("possible_duplicates") or 0)
        unsure = f" ({dups} possible {'copy' if dups == 1 else 'copies'})" if dups else ""
        message, color = f"merge-ready · {_plural(n, 'partner')}{unsure}", "brightgreen"
    else:
        message, color = "no merge partner yet", "lightgrey"
    url = f"https://img.shields.io/badge/RoboCensus-{shields_escape(message)}-{color}"
    return {"label": "RoboCensus", "message": message, "color": color, "url": url,
            "markdown": f"[![RoboCensus: {message}]({url})]({REPO_URL})"}


def badge(result: Mapping[str, Any]) -> str:
    return result["badge"]["markdown"]


def render_text(result: Mapping[str, Any]) -> str:
    t = result["target"]
    where = "census record"
    if t["source"] != "census":
        commit = f" (commit {t['revision'][:12]})" if t.get("revision") else ""
        where = f"not in the census; read from the Hub at {partners.HUB_REVISION}{commit}"
    lines = [f"RoboCensus check: {t['repo_id']}  ({where})", result["summary"], ""]
    for s in result["sections"]:
        head, *rest = s["lines"] or [""]
        lines.append(f"[{s['status']:<4}] {s['title']}: {head}")
        lines.extend(f"       {line}" for line in rest)
    searched = int(result.get("merge_search_rows") or result["census_records"])
    scope = (f"Merge partners searched in {searched:,} datasets ({result['census_records']:,} census records "
             f"and {searched - result['census_records']:,} more from the Hub scan); the other sections use the "
             "census record or a live read." if searched > result["census_records"]
             else f"Checked against {result['census_records']:,} census records.")
    lines += ["", f"{scope} Metadata only: no data file or video was read.",
              f"Training utility: {result['training_utility']}."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- target


def _make_hub() -> harvest.Hub:
    return harvest.Hub(harvest.make_client())


def fetch_live(hub: harvest.Hub, repo_id: str) -> dict[str, Any]:
    """A census-like record from the Hub: info.json at main, then tasks and stats at the same commit."""
    response = hub.resolve(repo_id, partners.INFO_PATH, partners.HUB_REVISION)
    if response is None or response.status_code != 200:
        raise CheckError(partners._hub_error(repo_id, response))
    revision = partners._revision(response)
    record = {**harvest.empty_facts(repo_id, revision, None), "downloads": None, "has_stats": None}
    try:
        info = json.loads(harvest._body(response).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return {**record, "error": f"{partners.INFO_PATH} is not valid JSON ({type(exc).__name__})"}
    try:
        parsed = harvest.parse_info(info)
    except ValueError as exc:
        return {**record, "error": f"{partners.INFO_PATH} is not a LeRobot info file ({exc})"}
    total_tasks = parsed.pop("total_tasks")
    record.update(parsed, loads_meta=True)
    rev = revision or partners.HUB_REVISION
    tasks, task_error = harvest._read_tasks(hub, repo_id, rev, record["codebase_version"])
    record.update(tasks=(tasks or [])[: harvest.MAX_TASKS], error=task_error,
                  n_tasks=len(tasks) if tasks is not None else (total_tasks or 0))
    record["has_stats"] = harvest.stats_file_present(hub, repo_id, rev, record["codebase_version"])
    return record


def resolve_target(repo_id: str, records: Sequence[Mapping[str, Any]], offline: bool) -> tuple[dict, str]:
    # Hub repo ids are case-insensitive: "Me/T" is the census record "me/t".
    known = next((r for r in records if str(r.get("repo_id", "")).lower() == repo_id.lower()), None)
    if known is not None:
        return dict(known), "census"
    if offline:
        raise CheckError(f"{repo_id}: not in the census ({len(records):,} records) and --offline is set; "
                         "nothing was fetched")
    print(f"robocensus check: {repo_id} is not in the census; reading it from the Hub at {partners.HUB_REVISION}…",
          file=sys.stderr, flush=True)
    hub = _make_hub()
    try:
        return fetch_live(hub, repo_id), "hub"
    finally:
        hub.client.close()


def _read_state(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _run(args: argparse.Namespace) -> int:
    try:
        repo_id = partners.check_repo_id(args.repo_id.strip())
        records = mix.load_jsonl(Path(args.records))
        state = _read_state(Path(args.state))
    except (OSError, ValueError) as exc:
        print(f"robocensus check: {exc}", file=sys.stderr)
        return 2
    try:
        target, source = resolve_target(repo_id, records, args.offline)
    except CheckError as exc:
        print(f"robocensus check: {exc}", file=sys.stderr)
        return 1
    try:
        merge_records, _ = partners.with_hub_rows(records, None if args.no_hub else Path(args.hub_facts))
    except (OSError, ValueError) as exc:
        print(f"robocensus check: {exc}", file=sys.stderr)
        return 2
    result = build_report(target, source, records, state, merge_records)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_text(result))
    if args.badge:
        print("\nBadge (markdown, static shields.io URL):\n" + badge(result))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("check", help="A report card for a LeRobot dataset: format, stats, tasks, merge, cameras.",
                       description=__doc__.split("\n\n")[0])
    p.add_argument("repo_id", help="your dataset, owner/name (from the census or any public LeRobot dataset)")
    p.add_argument("--records", default="data/census.jsonl", help="census records (default: %(default)s)")
    p.add_argument("--state", default="data/state.json", help="census state, for camera naming (default: %(default)s)")
    p.add_argument("--json", default=None, help="also write the report card as JSON here")
    p.add_argument("--badge", action="store_true", help="print a markdown badge for your dataset card")
    p.add_argument("--offline", action="store_true", help="never read the Hub; census records only")
    p.add_argument("--hub-facts", default="data/hub/hub-facts.jsonl.gz",
                   help="Hub-wide scan rows, searched for merge partners (default: %(default)s)")
    p.add_argument("--no-hub", action="store_true", help="search the census records only for merge partners")
    p.set_defaults(func=_run)
