"""`robocensus partners <repo_id>`: census datasets that lerobot 0.7.1 could merge with yours.

lerobot 0.7.1 merges (`lerobot-edit-dataset --operation.type=merge`) only datasets with the same
fps, the same robot_type and the same features (aggregate.py:123-157), and it reads codebase
v3.x only (v2.1 raises BackwardCompatibilityError). The census stores `features_merge_key`, a
fingerprint of the features as lerobot's merge compares them (`harvest.features_merge_key`;
parity in data/merge_key_parity.json). A repo outside the census is read live: only its
`meta/info.json` at `main`, on the public Hub, without a token, through harvest's Hub reader.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from robocensus import dupes, harvest, hubscan, mix

SCHEMA = "robocensus.partners/v1"
INFO_PATH = "meta/info.json"
SOURCE_HUB_SCAN = "hub_scan"
HUB_FLAG = "_from_hub_scan"
HUB_REVISION = "main"
MAX_NEAR_MISSES = 5
TRAINING_UTILITY = "not measured"
CONVERT_V21 = "python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id="
NO_RECORDED_DIFF = ("no difference in the recorded names, dtypes or camera shapes; the features "
                    "differ in a field the census does not keep (e.g. a per-feature 'fps' or 'info' key)")


class PartnersError(RuntimeError):
    """The target could not be read; the message says why and is shown as is."""


# --------------------------------------------------------------------------- target


def _is_v3(record: Mapping[str, Any]) -> bool:
    version = record.get("codebase_version")
    return isinstance(version, str) and version.startswith(mix.SUPPORTED_CODEBASE_MAJOR)


def check_repo_id(repo_id: str) -> str:
    """The id itself if it is a valid owner/name (mix's shell-safe regex); ValueError otherwise."""
    if not isinstance(repo_id, str) or not mix._REPO_ID_RE.match(repo_id):
        raise ValueError(f"invalid repo id {repo_id!r}: expected owner/name "
                         "with letters, digits, '.', '_', '-'")
    return repo_id


def _hub_error(repo_id: str, response: httpx.Response | None) -> str:
    if response is None:
        return (f"{repo_id}: no answer from the Hub for {INFO_PATH} after {harvest.MAX_TRIES} tries "
                "(network error, timeout or Hub outage); try again or use --offline")
    code = response.status_code
    error_code = response.headers.get("x-error-code", "")
    if code == 404 and error_code == "EntryNotFound":
        return f"{repo_id}: the repo has no {INFO_PATH} at {HUB_REVISION} (HTTP 404): not a LeRobot dataset"
    if code == 404 and error_code == "RevisionNotFound":
        return f"{repo_id}: the repo has no '{HUB_REVISION}' branch (HTTP 404)"
    if code == 404:
        return f"{repo_id}: not found on the Hub (HTTP 404)"
    if code == 401:
        return (f"{repo_id}: no public dataset with this id (HTTP 401: the Hub answers 401 for a repo that "
                "does not exist or is private; robocensus uses no token)")
    if code == 403:
        return f"{repo_id}: gated or forbidden (HTTP 403; robocensus uses no token)"
    return f"{repo_id}: {harvest._status_error(response, INFO_PATH)}"


def _revision(response: httpx.Response) -> str | None:
    for item in (response, *reversed(response.history)):
        commit = item.headers.get("x-repo-commit")
        if commit:
            return commit
    return None


def fetch_target(hub: harvest.Hub, repo_id: str) -> dict[str, Any]:
    """A census-like record from the Hub `meta/info.json` at `main`. Raises PartnersError."""
    response = hub.resolve(repo_id, INFO_PATH, HUB_REVISION)
    if response is None or response.status_code != 200:
        raise PartnersError(_hub_error(repo_id, response))
    try:
        info = harvest.loads(harvest._body(response))
    except (ValueError, UnicodeDecodeError) as exc:
        raise PartnersError(f"{repo_id}: {INFO_PATH} is not valid JSON ({type(exc).__name__})") from exc
    try:
        parsed = harvest.parse_info(info)
    except ValueError as exc:
        raise PartnersError(f"{repo_id}: {INFO_PATH} is not a LeRobot info file ({exc})") from exc
    parsed.pop("total_tasks", None)
    return {"repo_id": repo_id, "revision": _revision(response), "loads_meta": True, "error": None,
            "downloads": None, **parsed}


def _make_hub() -> harvest.Hub:
    return harvest.Hub(harvest.make_client())


# --------------------------------------------------------------------------- comparison


def _feature_view(record: Mapping[str, Any]) -> dict[str, tuple[Any, Any, Any]] | None:
    dtypes = record.get("features_dtype_names")
    if not isinstance(dtypes, Mapping):
        return None
    cams = record.get("cameras") or {}
    view = {}
    for name, value in dtypes.items():
        value = value if isinstance(value, Mapping) else {}
        view[str(name)] = (value.get("dtype"), value.get("names"), cams.get(name))
    return view


def _hash_differences(target: Mapping[str, Any], other: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """Per-feature differences from `feature_hashes` (Hub scan rows keep a hash, not dtype and names)."""
    mine, theirs = target.get("feature_hashes"), other.get("feature_hashes")
    if not isinstance(mine, Mapping) or not isinstance(theirs, Mapping):
        return None
    cams_a, cams_b = target.get("cameras") or {}, other.get("cameras") or {}
    out: list[dict[str, str]] = []
    for name in sorted(set(mine) | set(theirs)):
        if name not in theirs:
            out.append({"feature": name, "detail": "only in the target"})
        elif name not in mine:
            out.append({"feature": name, "detail": "not in the target"})
        elif mine[name] != theirs[name]:
            shape_a, shape_b = cams_a.get(name), cams_b.get(name)
            detail = (f"shape {list(shape_a)} vs {list(shape_b)}" if shape_a and shape_b and shape_a != shape_b
                      else "dtype, names or shape differ")
            out.append({"feature": name, "detail": detail})
    return out


def feature_differences(target: Mapping[str, Any], other: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """Per-feature differences from `features_dtype_names` and `cameras`, by feature name.

    Falls back to `feature_hashes` when either record lacks `features_dtype_names` (Hub scan rows);
    None if neither is there. An empty list means the recorded fields agree and the merge keys differ
    on something the census does not keep.
    """
    mine, theirs = _feature_view(target), _feature_view(other)
    if mine is None or theirs is None:
        return _hash_differences(target, other)
    out: list[dict[str, str]] = []
    for name in sorted(set(mine) | set(theirs)):
        if name not in theirs:
            out.append({"feature": name, "detail": "only in the target"})
        elif name not in mine:
            out.append({"feature": name, "detail": "not in the target"})
        elif mine[name] != theirs[name]:
            (d1, n1, s1), (d2, n2, s2) = mine[name], theirs[name]
            if d1 != d2:
                detail = f"dtype {d1} vs {d2}"
            elif n1 != n2:
                detail = f"names {_short(n1)} vs {_short(n2)}"
            else:
                detail = f"shape {s1} vs {s2}"
            out.append({"feature": name, "detail": detail})
    return out


def _short(value: Any, limit: int = 60) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _downloads(record: Mapping[str, Any], downloads: Mapping[str, int]) -> int | None:
    value = record.get("downloads")
    if isinstance(value, int):
        return value
    return downloads.get(str(record.get("repo_id")))


def _by_downloads(item: Mapping[str, Any]) -> tuple[int, str]:
    return (-(item["downloads"] if isinstance(item["downloads"], int) else -1), item["repo_id"])


def _entry(record: Mapping[str, Any], downloads: Mapping[str, int]) -> dict[str, Any]:
    return {"repo_id": record["repo_id"], "episodes": record.get("total_episodes"),
            "frames": record.get("total_frames"), "downloads": _downloads(record, downloads)}


def convert_hint(record: Mapping[str, Any]) -> str:
    version = record.get("codebase_version")
    command = CONVERT_V21 + shlex.quote(str(record["repo_id"]))
    if version == "v2.1":
        return command
    return (f"{version}: lerobot {mix.LEROBOT_VERSION} only converts v2.1 to v3.0 ({command}); "
            "bring it to v2.1 first")


def merge_check_sentence(parity: Mapping[str, Any] | None) -> str:
    if isinstance(parity, Mapping) and parity.get("pairs_checked"):
        how = f"checked on {int(parity.get('pairs_agree') or 0):,} of {int(parity['pairs_checked']):,} pairs"
    else:
        how = "not measured"
    return (f"lerobot {mix.LEROBOT_VERSION}'s merge check would accept this group "
            f"(same merge key; key parity with lerobot {how})")


def find_partners(target: Mapping[str, Any], records: Sequence[Mapping[str, Any]], *,
                  downloads: Mapping[str, int] | None = None, parity: Mapping[str, Any] | None = None,
                  source: str = "census", identical: Mapping[str, list[str]] | None = None) -> dict[str, Any]:
    """Partners, near misses and excluded v2.x datasets for `target`, as a JSON-ready dict.

    Partners: same robot_type, fps and features_merge_key, meta loads, codebase v3.x. Near misses:
    same robot_type and fps, meta loads, v3.x, another key (first differing feature). Excluded: the
    partners' criteria except the codebase version (v2.x).
    """
    downloads = downloads or {}
    key = target.get("features_merge_key")
    if not target.get("loads_meta") or not key:
        raise PartnersError(f"{target.get('repo_id')}: {INFO_PATH} did not load "
                            f"({target.get('error') or 'unknown error'}), so it has no merge key")
    target_id = str(target["repo_id"]).lower()
    partners: list[dict[str, Any]] = []
    near: list[dict[str, Any]] = []
    old: list[dict[str, Any]] = []
    for r in records:
        rid = str(r.get("repo_id", ""))
        if rid.lower() == target_id or not mix._REPO_ID_RE.match(rid) or not r.get("loads_meta"):
            continue
        if r.get("robot_type") != target.get("robot_type") or r.get("fps") != target.get("fps"):
            continue
        same_key = r.get("features_merge_key") == key
        if same_key and _is_v3(r):
            partners.append({**_entry(r, downloads), "eval_like": mix.looks_like_eval(rid),
                             "_tasks": tuple(r.get("tasks") or ())})
        elif same_key:
            old.append({**_entry(r, downloads), "codebase_version": r.get("codebase_version"),
                        "hint": convert_hint(r)})
        elif _is_v3(r):
            diffs = feature_differences(target, r)
            near.append({**_entry(r, downloads), "features_differing": None if diffs is None else len(diffs),
                         "first_difference": (diffs[0] if diffs else None),
                         "difference_note": None if diffs else
                         ("not recorded for this dataset" if diffs is None else NO_RECORDED_DIFF)})
    partners.sort(key=_by_downloads)
    _flag_duplicates(target, partners)
    _mark_identical(target, partners, identical or {})
    old.sort(key=_by_downloads)
    # known differences first (fewest first); "no recorded difference" and "not recorded" last
    near.sort(key=lambda n: ({None: 10**6, 0: 10**5}.get(n["features_differing"], n["features_differing"]),
                             *_by_downloads(n)))
    group = [_entry(target, downloads), *(p for p in partners if not p["identical_to"])]
    return {
        "schema": SCHEMA,
        "lerobot_version": mix.LEROBOT_VERSION,
        "census_records": len(records),
        "target": _target_summary(target, downloads, source),
        "partners": partners,
        "near_misses": near[:MAX_NEAR_MISSES],
        "excluded_v2": old,
        "totals": {
            "partners": len(partners),
            "datasets_in_group": len(group),
            "identical_copies": sum(1 for p in partners if p["identical_to"]),
            "episodes": sum(int(g["episodes"] or 0) for g in group),
            "frames": sum(int(g["frames"] or 0) for g in group),
            "possible_duplicates": sum(1 for g in group if g.get("possible_duplicate_of")),
            "episodes_without_possible_duplicates": sum(int(g["episodes"] or 0) for g in group
                                                        if not g.get("possible_duplicate_of")),
            "near_misses": len(near),
            "excluded_v2": len(old),
        },
        # lerobot cannot even read a v2.x target, so the sentence needs a v3.x target too.
        "merge_check": merge_check_sentence(parity) if partners and _is_v3(target) else None,
        "recipe": None,
        "notes": _notes(target, partners),
        "training_utility": TRAINING_UTILITY,
    }


def _flag_duplicates(target: Mapping[str, Any], partners: list[dict[str, Any]]) -> None:
    """Mark a partner whose episode and frame counts equal the target's or a higher-ranked partner's, and
    whose task list does too when both are known (Hub-scan rows carry no task list). With the same merge key
    that suggests a re-upload of the same data. A hint, not a check: the data files are not compared, so the
    partner stays in the recipe; the totals also say what is left without these.
    """
    def counts(episodes: Any, frames: Any) -> tuple | None:
        ok = isinstance(episodes, int) and isinstance(frames, int) and episodes > 0 and frames > 0
        return (episodes, frames) if ok else None

    seen: dict[tuple, list[tuple[tuple, str]]] = {}
    first = counts(target.get("total_episodes"), target.get("total_frames"))
    if first:
        seen[first] = [(tuple(target.get("tasks") or ()), str(target.get("repo_id")))]
    for p in partners:
        tasks, key = tuple(p.pop("_tasks", ()) or ()), counts(p.get("episodes"), p.get("frames"))
        earlier = seen.get(key, []) if key else []
        twin = next((repo for t, repo in earlier if not t or not tasks or t == tasks), None)
        p["possible_duplicate_of"] = twin
        if key and twin is None:
            seen.setdefault(key, []).append((tasks, p["repo_id"]))


def _mark_identical(target: Mapping[str, Any], partners: list[dict[str, Any]],
                    identical: Mapping[str, list[str]]) -> None:
    """Mark a partner whose data files are byte-identical (Hub file hashes, robocensus dupes) to the target's or
    a higher-ranked partner's. A verified copy: it leaves the recipe and the totals, and replaces the hint.
    """
    kept = {str(target["repo_id"]).lower(): str(target["repo_id"])}
    for p in partners:
        twin = next((kept[x.lower()] for x in identical.get(p["repo_id"].lower(), []) if x.lower() in kept), None)
        p["identical_to"] = twin
        if twin:
            p["possible_duplicate_of"] = None
        elif not p["eval_like"]:  # an eval rollout leaves the recipe, so it cannot stand in for its copy
            kept[p["repo_id"].lower()] = p["repo_id"]


def _target_summary(target: Mapping[str, Any], downloads: Mapping[str, int], source: str) -> dict[str, Any]:
    return {**_entry(target, downloads), "source": source, "revision": target.get("revision"),
            "robot_type": target.get("robot_type"), "fps": target.get("fps"),
            "codebase_version": target.get("codebase_version"),
            "merge_key": target.get("features_merge_key"), "cameras": sorted(target.get("cameras") or {})}


def _notes(target: Mapping[str, Any], partners: Sequence[Mapping[str, Any]]) -> list[str]:
    notes = []
    if not _is_v3(target):
        notes.append(f"The target is codebase {target.get('codebase_version')}: "
                     f"lerobot {mix.LEROBOT_VERSION} reads v3.x only. Convert it, then run robocensus partners "
                     f"again (conversion rewrites meta/info.json): {convert_hint(target)}")
    if any(p["eval_like"] for p in partners):
        notes.append(f"[eval?]: the repo name {mix.EVAL_DETAIL}; left out of the recipe.")
    if any(p.get("identical_to") for p in partners):
        notes.append("[copy]: the same data-file hashes as another dataset in the group (Hub file hashes, "
                     "data/duplicates.json); left out of the recipe and the totals.")
    if any(p.get("possible_duplicate_of") for p in partners):
        notes.append("[dup?]: same merge key, episode and frame counts (and tasks, when both are known) as another "
                     "dataset in the group; it may be the same data uploaded twice (data files not compared). "
                     "Check before merging both.")
    return notes


def add_recipe(result: dict[str, Any], target: Mapping[str, Any],
               records_by_id: Mapping[str, Mapping[str, Any]], *, user: str, name: str) -> dict[str, Any]:
    """A copy of `result` with the merge + train recipe (from robocensus mix) when there is a partner."""
    if not result["partners"]:
        return {**result, "notes": [*result["notes"], "No recipe: no partner in the census."]}
    if not _is_v3(target):
        return {**result, "notes": [*result["notes"], "No recipe: convert the target to v3.0 first."]}
    usable = [p for p in result["partners"] if not p["eval_like"] and not p.get("identical_to")]
    if not usable:
        return {**result, "notes": [*result["notes"], "No recipe: every partner looks like an eval rollout."]}
    group = [dict(target), *(dict(records_by_id[p["repo_id"]]) for p in usable)]
    steps, caveats = mix.recipe_for(group, user=user, name=name)
    return {**result, "recipe": {"target_repo_id": f"{user}/{name}", "steps": steps, "caveats": caveats}}


# --------------------------------------------------------------------------- text


def _num(value: Any) -> str:
    return f"{value:,}" if isinstance(value, int) else "n/a"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _word(n: Any, word: str) -> str:
    return word if n == 1 else word + "s"


def _target_lines(result: Mapping[str, Any]) -> list[str]:
    t = result["target"]
    where = "census record"
    if t["source"] == SOURCE_HUB_SCAN:
        where = "Hub scan row (data/hub/hub-facts.jsonl.gz)"
    elif t["source"] != "census":
        commit = f" (commit {t['revision'][:12]})" if t.get("revision") else ""
        where = f"not in the census; read {INFO_PATH} from the Hub at {HUB_REVISION}{commit}"
    return [f"Target: {t['repo_id']}  ({where})",
            (f"  robot_type {t['robot_type']} · fps {t['fps']} · codebase {t['codebase_version']} · "
             f"merge key {t['merge_key']} · {_plural(len(t['cameras']), 'camera')}"),
            (f"  {_num(t['episodes'])} {_word(t['episodes'], 'episode')} · {_num(t['frames'])} "
             f"{_word(t['frames'], 'frame')} · "
             f"downloads {_num(t['downloads'])}"),
            _searched_line(result)]


def _searched_line(result: Mapping[str, Any]) -> str:
    hub = result.get("hub_scan_rows") or 0
    if not hub:
        return f"Searched {result['census_records']:,} census records."
    return (f"Searched {result['census_records']:,} records: {result['census_records'] - hub:,} census records "
            f"and {hub:,} more datasets from the Hub scan.")


def _partner_lines(result: Mapping[str, Any]) -> list[str]:
    found = result["partners"]
    lines = [f"Partners (same robot_type, fps and merge key; v3.x; meta loads): {len(found)}"]
    if not found:
        return [*lines, "  none: no census dataset shares this robot_type, fps and merge key."]
    width = max(len("repo_id"), *(len(p["repo_id"]) for p in found))
    lines.append(f"  {'repo_id':<{width}} {'episodes':>9} {'frames':>11} {'downloads':>10}")
    for p in found:
        flag = (("  [eval?]" if p["eval_like"] else "") + ("  [dup?]" if p.get("possible_duplicate_of") else "")
                + (f"  [copy] of {p['identical_to']}" if p.get("identical_to") else ""))
        lines.append(f"  {p['repo_id']:<{width}} {_num(p['episodes']):>9} {_num(p['frames']):>11} "
                     f"{_num(p['downloads']):>10}{flag}")
    if result["merge_check"]:
        lines.append(result["merge_check"] + ".")
    return lines


def _near_lines(result: Mapping[str, Any]) -> list[str]:
    total, shown = result["totals"]["near_misses"], result["near_misses"]
    closest = f", closest {len(shown)}" if total > len(shown) else ""
    lines = [f"Near misses (same robot_type and fps, v3.x, another merge key): {total:,}{closest}"]
    for n in shown:
        diff = n["first_difference"]
        why = n["difference_note"]
        if diff:
            why = (f"first difference: {diff['feature']} ({diff['detail']}); "
                   f"{n['features_differing']} feature(s) differ")
        lines.append(f"  - {n['repo_id']}  {why}")
    return lines


def _excluded_lines(result: Mapping[str, Any]) -> list[str]:
    old = result["excluded_v2"]
    lines = [f"Excluded, codebase v2.x (lerobot {result['lerobot_version']} reads v3.x only): {len(old)}"]
    lines.extend(f"  - {e['repo_id']} ({e['codebase_version']})  convert: {e['hint']}" for e in old)
    if old:
        lines.append("  Conversion rewrites meta/info.json, so check the merge key again after converting.")
    return lines


def _totals_line(result: Mapping[str, Any]) -> str:
    tot = result["totals"]
    copies = int(tot.get("identical_copies") or 0)
    less = f", less {copies} identical {'copy' if copies == 1 else 'copies'}" if copies else ""
    line = (f"Totals: target + {_plural(tot['partners'], 'partner')}{less} = "
            f"{tot['datasets_in_group']} datasets, {_num(tot['episodes'])} episodes, {_num(tot['frames'])} frames.")
    dups = int(tot.get("possible_duplicates") or 0)
    if dups:
        line += (f"\n  Without the {dups} [dup?] {'dataset' if dups == 1 else 'datasets'}: "
                 f"{_plural(tot['datasets_in_group'] - dups, 'dataset')}, "
                 f"{_num(tot.get('episodes_without_possible_duplicates'))} episodes.")
    return line


def render_text(result: Mapping[str, Any]) -> str:
    lines = [*_target_lines(result), *_partner_lines(result), *_near_lines(result), *_excluded_lines(result),
             _totals_line(result)]
    recipe = result.get("recipe")
    if recipe:
        lines.append(f"Recipe for {recipe['target_repo_id']} (robocensus mix steps; flags checked against "
                     f"lerobot {result['lerobot_version']} source):")
        lines.extend(mix.render_steps(recipe["steps"]))
        lines.extend(f"Note: {c}" for c in recipe["caveats"])
    lines.extend(f"Note: {n}" for n in result["notes"])
    lines.append("Downloads: the Hub counter as of the census listing, not live.")
    lines.append(f"Training utility: {result['training_utility']}.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI


def load_downloads(path: str | Path) -> dict[str, int]:
    """repo_id -> downloads from the Hub listing (harvest's reader also opens `<path>.gz`)."""
    return {str(r["repo_id"]): int(r["downloads"]) for r in harvest.read_jsonl(Path(path))
            if isinstance(r, dict) and r.get("repo_id") and isinstance(r.get("downloads"), int)}


def _read_json_if_present(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def with_hub_rows(records: Sequence[Mapping[str, Any]], hub_path: Path | None) -> tuple[list[dict[str, Any]], int]:
    """Census records plus the Hub-scan rows of datasets outside the census (census rows win)."""
    out = [dict(r) for r in records]
    if hub_path is None or not hub_path.is_file():
        return out, 0
    known = {str(r.get("repo_id")).lower() for r in records}
    extra = [{**row, HUB_FLAG: True} for row in hubscan.read_rows(hub_path)
             if row.get("loads_meta") and row.get("repo_id") and str(row["repo_id"]).lower() not in known]
    return out + extra, len(extra)


def _resolve_target(repo_id: str, by_id: Mapping[str, Mapping[str, Any]], offline: bool,
                    prog: str = "robocensus partners") -> tuple[dict, str]:
    # Hub repo ids are case-insensitive: "Lerobot/PushT" is the census record "lerobot/pusht".
    known = by_id.get(repo_id) or next((r for k, r in by_id.items() if k.lower() == repo_id.lower()), None)
    if known is not None:
        return dict(known), SOURCE_HUB_SCAN if known.get(HUB_FLAG) else "census"
    if offline:
        raise PartnersError(f"{repo_id}: not in the census ({len(by_id):,} records) and --offline is set; "
                            "nothing was fetched")
    print(f"{prog}: {repo_id} is not in the census; reading {INFO_PATH} from the Hub at "
          f"{HUB_REVISION}…", file=sys.stderr, flush=True)
    hub = _make_hub()
    try:
        return fetch_target(hub, repo_id), "hub"
    finally:
        hub.client.close()


def _run(args: argparse.Namespace) -> int:
    try:
        repo_id = check_repo_id(args.repo_id.strip())
        if (args.user is None) != (args.name is None):
            raise ValueError("give both --user and --name to get a recipe")
        records = mix.load_jsonl(Path(args.records))
        records, hub_n = with_hub_rows(records, None if args.no_hub else Path(args.hub_facts))
    except (OSError, ValueError) as exc:
        print(f"robocensus partners: {exc}", file=sys.stderr)
        return 2
    by_id = {str(r.get("repo_id")): r for r in records}
    try:
        target, source = _resolve_target(repo_id, by_id, args.offline)
        result = find_partners(target, records, downloads=load_downloads(args.listing),
                               parity=_read_json_if_present(args.parity), source=source,
                               identical=dupes.identical_map(_read_json_if_present(args.duplicates)))
        result = {**result, "hub_scan_rows": hub_n}
        if args.user is not None:
            result = add_recipe(result, target, by_id, user=args.user, name=args.name)
    except PartnersError as exc:
        print(f"robocensus partners: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:  # invalid --user/--name from the recipe builder
        print(f"robocensus partners: {exc}", file=sys.stderr)
        return 2
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_text(result))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("partners", help="Datasets lerobot 0.7.1 could merge with yours (same merge key).",
                       description=__doc__.split("\n\n")[0])
    p.add_argument("repo_id", help="your dataset, owner/name (from the census or any public LeRobot dataset)")
    p.add_argument("--records", default="data/census.jsonl", help="census records (default: %(default)s)")
    p.add_argument("--listing", default="data/datasets.jsonl",
                   help="Hub listing for downloads; .gz is read too (default: %(default)s)")
    p.add_argument("--parity", default="data/merge_key_parity.json",
                   help="merge key parity check against lerobot (default: %(default)s)")
    p.add_argument("--duplicates", default="data/duplicates.json",
                   help="byte-identical copies from robocensus dupes (default: %(default)s, if present)")
    p.add_argument("--user", default=None, help="your Hugging Face user or org, for the recipe")
    p.add_argument("--name", default=None, help="name of the merged dataset repo, for the recipe")
    p.add_argument("--json", default=None, help="also write the result as JSON here")
    p.add_argument("--offline", action="store_true", help="never read the Hub; census records only")
    p.add_argument("--hub-facts", default="data/hub/hub-facts.jsonl.gz",
                   help="also search the Hub-wide scan from robocensus hub scan (default: %(default)s, if present)")
    p.add_argument("--no-hub", action="store_true", help="search the census records only")
    p.set_defaults(func=_run)
