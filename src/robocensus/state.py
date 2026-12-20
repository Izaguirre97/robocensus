"""`robocensus state`: the "State of Open Robot Data" report from `datasets.jsonl` + `facts.jsonl`.

Pure counts over the harvested files: no network, no LLM. Every figure carries its numerator
and denominator. Writes `data/state.json` and `docs/state-of-open-robot-data.md`.

LLM-derived findings (task status, camera roles) are added later through
`add_llm_findings(state, records)`; until then the report says they are not measured.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from robocensus import featurediff
from robocensus.harvest import DATASETS_NAME, FACTS_NAME, read_jsonl
from robocensus.taskrule import UNINFORMATIVE_RULE, is_uninformative

STATE_NAME = "state.json"
DOC_PATH = Path("docs/state-of-open-robot-data.md")
TINY_EPISODES = 5
TOP_K = 15
MIN_GROUP = 5  # robot types with at least this many datasets enter the camera-naming table
NAMING_HEADLINE_TYPES = 5  # largest robot types shown next to the pooled camera-naming share
TASK_RULE_SHORT = "by a fixed rule (placeholders, single words, no letters)"
QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
UNKNOWN_ROBOT = {"", "unknown", "none", "null", "n/a"}


# --------------------------------------------------------------------------- helpers


def share(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "pct": round(100.0 * k / n, 1) if n else None}


def quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    data = sorted(values)
    out: dict[str, Any] = {"n": len(data), "sum": sum(data)}
    for q in QUANTILES:
        index = min(len(data) - 1, round(q * (len(data) - 1)))
        out[f"p{int(q * 100)}"] = data[index]
    return out


def top(counter: Counter[str], k: int = TOP_K) -> list[list[Any]]:
    return [[key, count] for key, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def robot_declared(fact: dict[str, Any]) -> bool:
    return str(fact.get("robot_type") or "").strip().lower() not in UNKNOWN_ROBOT


def error_kind(fact: dict[str, Any]) -> str:
    if fact.get("loads_meta"):
        return "ok"
    error = str(fact.get("error") or "")
    for needle, kind in (("not found", "info_json_missing"), ("gated", "gated_or_private"),
                         ("forbidden", "gated_or_private"), ("malformed", "info_json_malformed"),
                         ("no response", "no_response"), ("invalid repo", "invalid_repo_id")):
        if needle in error:
            return kind
    return "other_error"


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


# --------------------------------------------------------------------------- sections


def listing_section(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(datasets)
    licensed = sum(1 for row in datasets if any(str(t).startswith("license:") for t in row.get("tags", [])))
    downloads = sorted((int(row.get("downloads") or 0) for row in datasets), reverse=True)
    total = sum(downloads)
    return {
        "listed": n,
        "license_tag": share(licensed, n),
        "zero_downloads": share(sum(1 for d in downloads if d == 0), n),
        "downloads_top100_share": share(sum(downloads[:100]), total),
    }


def camera_naming(loaded: Sequence[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for fact in loaded:
        if robot_declared(fact):
            groups[str(fact["robot_type"])].append(tuple(sorted(fact.get("cameras") or {})))
    rows = []
    all_pairs = diff_pairs = 0
    for robot, sets in groups.items():
        if len(sets) < MIN_GROUP:
            continue
        counts = Counter(sets)
        pairs = _pairs(len(sets))
        diff = pairs - sum(_pairs(c) for c in counts.values())
        all_pairs += pairs
        diff_pairs += diff
        common, common_n = counts.most_common(1)[0]
        rows.append({"robot_type": robot, "datasets": len(sets), "distinct_camera_key_sets": len(counts),
                     "pairs_differ": share(diff, pairs), "most_common_set": list(common),
                     "most_common_set_datasets": common_n})
    rows.sort(key=lambda r: (-r["datasets"], r["robot_type"]))
    return {"min_datasets_per_robot_type": MIN_GROUP, "robot_types": rows[:TOP_K],
            "same_robot_pairs_differ": share(diff_pairs, all_pairs)}


def merge_section(loaded: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Datasets lerobot 0.7.1 `aggregate` could merge: same robot_type, fps and features_merge_key."""
    keyed = [f for f in loaded if f.get("features_merge_key")]
    def fps(f: dict[str, Any]) -> str:  # lerobot compares fps with ==, so 30 and 30.0 are equal
        value = f.get("fps")
        return f"{float(value):g}" if isinstance(value, (int, float)) else str(value)

    groups = Counter((str(f.get("robot_type")), fps(f), f["features_merge_key"]) for f in keyed)
    with_partner = sum(c for c in groups.values() if c > 1)
    largest = sorted(((r, fps, c) for (r, fps, _), c in groups.items() if c > 1), key=lambda t: (-t[2], t[0]))
    return {
        "rule": ("same robot_type, same fps and same features_merge_key (the lerobot 0.7.1 aggregate checks; "
                 "metadata only, and v2.x datasets must be converted to v3 first)"),
        "keyed": share(len(keyed), len(loaded)),
        "with_merge_partner": share(with_partner, len(keyed)),
        "groups_of_2_plus": sum(1 for c in groups.values() if c > 1),
        "distinct_keys": len(groups),
        "largest_groups": [[r, fps, c] for r, fps, c in largest[:10]],
        "rename_only": rename_only_section(loaded),
    }


def rename_only_section(loaded: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Datasets that camera key renames alone would let join a merge group (`featurediff`)."""
    raw = featurediff.census_rename_only(f for f in loaded if robot_declared(f))
    t = raw["totals"]
    n = t["datasets"]
    return {
        "rule": raw["rule"], "min_group": raw["min_group"], "datasets": n, "robot_types": raw["robot_types"],
        "no_exact_partner": share(t["no_exact_partner"], n),
        "no_partner_rename_only": share(t["no_partner_rename_only"], n),
        "no_partner_rename_only_of_no_partner": share(t["no_partner_rename_only"], t["no_exact_partner"]),
        "larger_group_rename_only": share(t["larger_group_rename_only"], n),
        "larger_group_ambiguous": share(t["larger_group_ambiguous"], t["larger_group_rename_only"]),
        "by_robot_type": raw["by_robot_type"],
    }


def tasks_section(loaded: Sequence[dict[str, Any]]) -> dict[str, Any]:
    with_tasks = [f for f in loaded if f.get("tasks")]
    flagged = [f for f in with_tasks if all(is_uninformative(t) for t in f["tasks"])]
    first = Counter(f["tasks"][0].strip() for f in flagged)
    strings = Counter(t.strip() for f in with_tasks for t in f["tasks"])
    bad_strings = sum(1 for t in strings if is_uninformative(t))
    return {
        "rule": UNINFORMATIVE_RULE,
        "tasks_read": share(len(with_tasks), len(loaded)),
        "all_tasks_uninformative": share(len(flagged), len(with_tasks)),
        "distinct_task_strings_uninformative": share(bad_strings, len(strings)),
        "top_uninformative_strings": top(first, 20),
        "single_task": share(sum(1 for f in with_tasks if f.get("n_tasks") == 1), len(with_tasks)),
    }


def strata_section(facts: Sequence[dict[str, Any]], strata: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stratum in sorted(set(strata.values())):
        rows = [f for f in facts if strata.get(f["repo_id"]) == stratum]
        loaded = [f for f in rows if f.get("loads_meta")]
        with_tasks = [f for f in loaded if f.get("tasks")]
        out[stratum] = {
            "meta_readable": share(len(loaded), len(rows)),
            "has_stats": share(sum(1 for f in loaded if f.get("has_stats")), len(loaded)),
            "all_tasks_uninformative": share(
                sum(1 for f in with_tasks if all(is_uninformative(t) for t in f["tasks"])), len(with_tasks)),
            "license_declared": share(sum(1 for f in rows if f.get("license_declared")), len(rows)),
        }
    return out


CENSUS_STRATA = ("org", "top", "family")
Z95 = 1.96


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (centre - half, centre + half)


def _usable(fact: dict[str, Any]) -> bool:
    return bool(fact.get("loads_meta") and fact.get("tasks")
                and not all(is_uninformative(t) for t in fact["tasks"]))


ESTIMATE_INDICATORS: dict[str, Any] = {
    "meta_readable": lambda f: bool(f.get("loads_meta")),
    "readable_with_stats": lambda f: bool(f.get("loads_meta") and f.get("has_stats")),
    "readable_with_usable_task": _usable,
    "readable_with_stats_and_usable_task": lambda f: bool(f.get("has_stats")) and _usable(f),
    "robot_type_declared": lambda f: bool(f.get("loads_meta")) and robot_declared(f),
    "license_declared": lambda f: bool(f.get("license_declared")),
}


def hub_estimate_skip_reason(facts: Sequence[dict[str, Any]], strata: dict[str, str],
                             listed: int) -> str | None:
    """Why a Hub-wide estimate would be wrong for these files, or None if it is sound.

    The census strata must be harvested completely (they are counted, not sampled), and so must
    the random stratum (a partial one, e.g. after `--max`, is a prefix by repo id, not uniform).
    """
    in_census = sum(1 for s in strata.values() if s in CENSUS_STRATA)
    in_sample = sum(1 for s in strata.values() if s == "random")
    census = sum(1 for f in facts if strata.get(f["repo_id"]) in CENSUS_STRATA)
    sample = sum(1 for f in facts if strata.get(f["repo_id"]) == "random")
    if in_sample == 0:
        return "no random stratum in the slice"
    if census != in_census:
        return f"census strata partly harvested: {census} of {in_census} datasets have facts"
    if sample != in_sample:
        return f"random stratum partly harvested: {sample} of {in_sample} datasets have facts"
    if listed <= 0 or listed < in_census:
        return f"listing has {listed} datasets, fewer than the {in_census} census datasets"
    return None


def hub_estimate(facts: Sequence[dict[str, Any]], strata: dict[str, str], listed: int) -> dict[str, Any] | None:
    """Hub-wide shares: census strata counted exactly + the rest estimated from the random stratum.

    estimate = (k_census + p_random * N_rest) / N_listed, with a 95% Wilson interval on p_random.
    None when `hub_estimate_skip_reason` finds a problem.
    """
    if hub_estimate_skip_reason(facts, strata, listed):
        return None
    census = [f for f in facts if strata.get(f["repo_id"]) in CENSUS_STRATA]
    sample = [f for f in facts if strata.get(f["repo_id"]) == "random"]
    rest = listed - len(census)
    out: dict[str, Any] = {"listed": listed, "census": len(census), "rest": rest, "sample": len(sample),
                           "method": "census strata counted exactly; rest estimated from a seeded uniform "
                                     "sample; 95% Wilson interval on the sample share"}
    for name, test in ESTIMATE_INDICATORS.items():
        k_c = sum(1 for f in census if test(f))
        k_r = sum(1 for f in sample if test(f))
        lo, hi = wilson(k_r, len(sample))
        out[name] = {
            "census": share(k_c, len(census)), "sample": share(k_r, len(sample)),
            "pct": round(100.0 * (k_c + k_r / len(sample) * rest) / listed, 1),
            "ci95": [round(100.0 * (k_c + lo * rest) / listed, 1), round(100.0 * (k_c + hi * rest) / listed, 1)],
        }
    return out


def headline(facts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Share of harvested datasets that are meta-readable AND have stats AND a usable task."""
    good = [f for f in facts if f.get("loads_meta") and f.get("has_stats") and f.get("tasks")
            and not all(is_uninformative(t) for t in f["tasks"])]
    return {"readable_with_stats_and_usable_task": share(len(good), len(facts))}


def build_state(datasets: Sequence[dict[str, Any]], facts: Sequence[dict[str, Any]],
                meta: dict[str, Any] | None = None, strata: dict[str, str] | None = None) -> dict[str, Any]:
    meta = meta or {}
    facts = sorted(facts, key=lambda f: f["repo_id"])
    n = len(facts)
    loaded = [f for f in facts if f.get("loads_meta")]
    kinds = Counter(error_kind(f) for f in facts)
    reached = n - kinds.get("info_json_missing", 0) - kinds.get("gated_or_private", 0) \
        - kinds.get("no_response", 0) - kinds.get("invalid_repo_id", 0)
    versions = Counter(str(f.get("codebase_version") or "missing") for f in loaded)
    robots = Counter(str(f["robot_type"]) for f in loaded if robot_declared(f))
    cams = Counter(str(len(f.get("cameras") or {})) for f in loaded)
    licenses = Counter(str(f["license_declared"]) for f in facts if f.get("license_declared"))
    episodes = [f["total_episodes"] for f in loaded if isinstance(f.get("total_episodes"), int)]
    frames = [f["total_frames"] for f in loaded if isinstance(f.get("total_frames"), int)]
    fps = Counter(str(f["fps"]) for f in loaded if f.get("fps") is not None)
    state: dict[str, Any] = {
        "generated_from": {"datasets": DATASETS_NAME, "facts": FACTS_NAME,
                           "harvested_at": meta.get("harvested_at"), "slice": meta.get("slice")},
        "listing": listing_section(datasets),
        "harvested": n,
        "outcomes": dict(sorted(kinds.items())),
        "read_ok": share(reached, n),
        "meta_readable": share(len(loaded), n),
        "codebase_versions": top(versions),
        "has_stats": share(sum(1 for f in loaded if f.get("has_stats")), len(loaded)),
        "robot_type_declared": share(sum(1 for f in loaded if robot_declared(f)), len(loaded)),
        "robot_types_distinct": len(robots),
        "top_robot_types": top(robots),
        "camera_count": sorted(([int(k), v] for k, v in cams.items())),
        "no_camera": share(cams.get("0", 0), len(loaded)),
        "camera_naming": camera_naming(loaded),
        "merge": merge_section(loaded),
        "tasks": tasks_section(loaded),
        "license_declared": share(sum(licenses.values()), n),
        "top_licenses": top(licenses),
        "episodes": quantiles(episodes),
        "frames": quantiles(frames),
        "tiny_datasets": share(sum(1 for e in episodes if e < TINY_EPISODES), len(episodes)),
        "top_fps": top(fps, 8),
        "headline": headline(facts),
        "llm": None,
    }
    if strata:
        state["strata"] = strata_section(facts, strata)
        state["hub_estimate"] = hub_estimate(facts, strata, len(datasets))
        state["hub_estimate_skipped"] = hub_estimate_skip_reason(facts, strata, len(datasets))
    return state


def add_llm_findings(state: dict[str, Any], records: Iterable[dict[str, Any]] | None) -> dict[str, Any]:
    """Hook for the normalize agent: add LLM-derived fields (task_status, camera roles, abstention).

    Returns a new dict; with no records the `llm` section stays None and the report says
    "not measured". Expected record schema: `src/robocensus/schemas/record.schema.json`.
    """
    out = dict(state)
    rows = list(records or [])
    if not rows:
        return out
    status = Counter(str(r.get("task_status")) for r in rows)
    out["llm"] = {
        "records": len(rows),
        "task_status": {k: share(v, len(rows)) for k, v in sorted(status.items())},
        "with_rejected_fields": share(sum(1 for r in rows if r.get("rejected_fields")), len(rows)),
        "served_models": top(Counter(str(r.get("served_model")) for r in rows), 5),
    }
    return out


# --------------------------------------------------------------------------- markdown


def fmt(s: dict[str, Any]) -> str:
    if not s.get("n"):
        return f"{s.get('k', 0)} of 0 (n/a)"
    return f"{s['k']:,} of {s['n']:,} ({s['pct']}%)"


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return lines + [""]


def _cell(text: str) -> str:
    text = text.replace("`", "'").replace("\n", " ")
    return f"`{text[:60]}`" if text else "(empty)"


def _slice_lines(sl: dict[str, Any] | None) -> list[str]:
    if not sl:
        return ["- Slice: not recorded.", ""]
    strata = ", ".join(f"{k} {v:,}" for k, v in sl.get("strata", {}).items())
    lines = [
        (f"- **Slice** ({sl.get('size', 0):,} datasets; strata: {strata}). A dataset takes the first stratum "
        "that applies:"),
        f"  1. `org`: every dataset of the {', '.join('`' + o + '`' for o in sl.get('orgs', []))} orgs;",
        f"  2. `top`: the top {sl.get('top_n_by_downloads')} remaining datasets by downloads;",
        (f"  3. `family`: datasets whose repo id, tags or `robot_type` match `{sl.get('family_regex')}`, "
        f"by downloads, until the slice reaches {sl.get('target')} "
        f"({sl.get('family_datasets_listed', 0):,} listed datasets match)."),
    ]
    if sl.get("random_n"):
        lines.append(f"  4. `random`: a uniform sample of {sl['random_n']:,} of the other {sl.get('rest_size', 0):,} "
                     f"listed datasets (seed {sl.get('random_seed')}).")
    if sl.get("max") is not None:
        lines.append(f"- Harvest capped at `--max {sl['max']}`.")
    return lines + [""]


def _merge_lines(merge: dict[str, Any] | None) -> list[str]:
    if not merge or not merge["keyed"]["k"]:
        return []
    return [
        "## Can they be merged?",
        "",
        (f"Rule: {merge['rule']}. `features_merge_key` hashes the `features` of `meta/info.json` the way "
        "`features_equal_for_merge` compares them (video encoder settings ignored)."),
        "",
        f"- Datasets with a key: {fmt(merge['keyed'])} meta-readable datasets.",
        (f"- With at least one merge partner: {fmt(merge['with_merge_partner'])}; "
        f"{merge['groups_of_2_plus']:,} groups of 2+ among {merge['distinct_keys']:,} distinct "
        "(robot_type, fps, key) combinations."),
        "",
        *_table(("robot_type", "fps", "datasets in the group"), merge["largest_groups"]),
        *_rename_lines(merge.get("rename_only")),
    ]


def _rename_lines(ro: dict[str, Any] | None) -> list[str]:
    if not ro or not ro["datasets"]:
        return []
    m = ro["min_group"]
    return [
        "### One rename away",
        "",
        f"Rule: {ro['rule']}.",
        "",
        f"- Datasets counted: {ro['datasets']:,} in {ro['robot_types']} robot types.",
        f"- No exact merge partner: {fmt(ro['no_exact_partner'])}.",
        (f"- No exact partner, but camera key renames alone would let them join a group of at least {m}: "
         f"{fmt(ro['no_partner_rename_only'])}; that is {fmt(ro['no_partner_rename_only_of_no_partner'])} "
         "of the datasets without a partner."),
        (f"- Camera key renames alone would move them to a larger group of at least {m}: "
         f"{fmt(ro['larger_group_rename_only'])}. In {fmt(ro['larger_group_ambiguous'])} of these, two or "
         "more cameras share a format and the key names do not say which is which."),
        ("- lerobot 0.7.1 has no rename operation: `lerobot-edit-dataset` offers delete_episodes, split, merge, "
         "remove_feature, modify_tasks, convert_image_to_video, recompute_stats, reencode_videos and info "
         "(`lerobot/scripts/lerobot_edit_dataset.py:280-349`). These counts say what a rename would allow; "
         "no rename was done."),
        "",
        *_table(("robot_type", "datasets", "no exact partner", "no partner, one rename away",
                 "larger group by renames"),
                [(r["robot_type"], r["datasets"], r["no_exact_partner"], r["no_partner_rename_only"],
                  r["larger_group_rename_only"]) for r in ro["by_robot_type"]]),
    ]


def _naming_headline(naming: dict[str, Any]) -> list[str]:
    """Per-type view next to the pooled share, which the largest robot types dominate."""
    rows = naming.get("robot_types") or []
    total = naming["same_robot_pairs_differ"]["n"]
    if not rows or not total:
        return []
    biggest = rows[:NAMING_HEADLINE_TYPES]
    lines = [(f"  - Pairs grow with the square of a type's size, so the {len(biggest)} largest robot types "
              f"hold {fmt(share(sum(r['pairs_differ']['n'] for r in biggest), total))} pairs and dominate "
              "this share. Per type:")]
    lines += [(f"    - {r['robot_type']}: {r['distinct_camera_key_sets']:,} camera-name sets across "
               f"{r['datasets']:,} datasets{'.' if i == len(biggest) - 1 else ';'}")
              for i, r in enumerate(biggest)]
    return lines


def _hub_lines(est: dict[str, Any] | None) -> list[str]:
    if not est:
        return []
    lines = [f"Hub-wide estimates over all {est['listed']:,} LeRobot-tagged datasets (method below):", ""]
    for name, label in (("meta_readable", "`meta/info.json` readable as LeRobot metadata"),
                        ("readable_with_stats", "readable and with a stats file"),
                        ("readable_with_usable_task", "readable and with at least one usable task"),
                        ("readable_with_stats_and_usable_task", "**all three: readable, stats, usable task**")):
        e = est[name]
        lines.append(f"- {label}: **{e['pct']}%** (95% range {e['ci95'][0]}–{e['ci95'][1]}%).")
    return [*lines, "", "Within the harvested slice (census strata plus the random sample):", ""]


def render_markdown(state: dict[str, Any]) -> str:
    src = state["generated_from"]
    lst = state["listing"]
    date = (src.get("harvested_at") or "unknown date")[:10]
    tasks = state["tasks"]
    naming = state["camera_naming"]
    out = [
        "# State of Open Robot Data",
        "",
        (f"A RoboCensus report: a census of LeRobot datasets on the Hugging Face Hub, harvested on **{date}** "
        f"(`{src.get('harvested_at')}`). Every figure is `k of n (%)`; `n` changes by section and is "
        "always stated. Source: `data/datasets.jsonl` (listing), `data/slice.jsonl` and `data/facts.jsonl` "
        "(one record per harvested dataset), produced by `robocensus harvest`; this page by `robocensus state`."),
        "",
        "## What was measured",
        "",
        f"- **Listing**: {lst['listed']:,} datasets carry the `LeRobot` tag (Hub API, sorted by downloads).",
        *_slice_lines(src.get("slice")),
        ("- Read per dataset: `meta/info.json`, the tasks file (`meta/tasks.parquet` or `meta/tasks.jsonl`, "
        "first 20 tasks kept), `README.md` (YAML `license`), and whether `meta/stats.json` exists "
        "(or `meta/episodes_stats.jsonl` for v2.1). No videos or data files are read."),
        ("- The org/top/family strata are **not a random sample**: they over-represent popular and "
         "SO-100/SO-101/Koch/LeKiwi datasets. Slice-level figures mix all strata; per-stratum figures and "
         "Hub-wide estimates (from the `random` stratum, when present) are below."),
        "",
        "## Headline",
        "",
        *_hub_lines(state.get("hub_estimate")),
        (f"- **Meta-readable, with stats and at least one usable task:** "
        f"{fmt(state['headline']['readable_with_stats_and_usable_task'])} harvested datasets."),
        f"- `meta/info.json` readable as LeRobot metadata: {fmt(state['meta_readable'])}.",
        f"- Stats file present: {fmt(state['has_stats'])} meta-readable datasets.",
        (f"- Every task string uninformative {TASK_RULE_SHORT}: {fmt(tasks['all_tasks_uninformative'])} "
         "datasets with tasks read."),
        f"- Same robot type, different camera keys: {fmt(naming['same_robot_pairs_differ'])} dataset pairs.",
        *_naming_headline(naming),
        "",
        "## Listing (all LeRobot-tagged datasets)",
        "",
        f"- License tag in the listing: {fmt(lst['license_tag'])}.",
        f"- Zero downloads (last 30 days, Hub counter): {fmt(lst['zero_downloads'])}.",
        f"- Top 100 datasets' share of all downloads: {lst['downloads_top100_share']['pct']}%.",
        "",
        "## Can it be read?",
        "",
        f"Harvested: {state['harvested']:,} datasets. `meta/info.json` answered: {fmt(state['read_ok'])}.",
        "",
        *_table(("outcome", "datasets"), sorted(state["outcomes"].items(), key=lambda kv: -kv[1])),
        "Codebase versions (meta-readable datasets):",
        "",
        *_table(("codebase_version", "datasets"), state["codebase_versions"]),
        "## Robots and cameras",
        "",
        (f"- `robot_type` declared (not empty or `unknown`): {fmt(state['robot_type_declared'])}; "
        f"{state['robot_types_distinct']} distinct values."),
        f"- No camera feature: {fmt(state['no_camera'])}.",
        "",
        *_table(("robot_type", "datasets"), state["top_robot_types"]),
        "Cameras per dataset:",
        "",
        *_table(("cameras", "datasets"), state["camera_count"]),
        (f"Camera key naming for the same `robot_type` (types with ≥ {naming['min_datasets_per_robot_type']} "
        "datasets; a pair differs when the sets of camera keys are not identical):"),
        "",
        *_table(("robot_type", "datasets", "distinct key sets", "pairs that differ", "most common set"),
                [(r["robot_type"], r["datasets"], r["distinct_camera_key_sets"], fmt(r["pairs_differ"]),
                  ", ".join(k.replace("observation.images.", "") for k in r["most_common_set"]) or "(none)")
                 for r in naming["robot_types"]]),
        *_merge_lines(state.get("merge")),
        "## Tasks",
        "",
        f"Rule: {tasks['rule']}.",
        "",
        f"- Tasks file read: {fmt(tasks['tasks_read'])} meta-readable datasets.",
        f"- Every task uninformative: {fmt(tasks['all_tasks_uninformative'])}.",
        f"- Distinct task strings that are uninformative: {fmt(tasks['distinct_task_strings_uninformative'])}.",
        f"- A single task: {fmt(tasks['single_task'])}.",
        "",
        "Most common first task among flagged datasets:",
        "",
        *_table(("task string", "datasets"), [(_cell(t), c) for t, c in tasks["top_uninformative_strings"]]),
        "## Licenses (declared in the card YAML, not checked)",
        "",
        f"- Declared: {fmt(state['license_declared'])} harvested datasets.",
        "",
        *_table(("license", "datasets"), state["top_licenses"]),
        "## Size",
        "",
        *_table(("", "n", "min", "p25", "median", "p75", "p90", "max", "sum"),
                [(name, *(f"{q.get(k, ''):,}" if isinstance(q.get(k), (int, float)) else "" for k in
                          ("n", "p0", "p25", "p50", "p75", "p90", "p100", "sum")))
                 for name, q in (("episodes", state["episodes"]), ("frames", state["frames"]))]),
        f"- Tiny datasets (< {TINY_EPISODES} episodes): {fmt(state['tiny_datasets'])} with an episode count.",
        "",
        *_table(("fps", "datasets"), state["top_fps"]),
    ]
    est = state.get("hub_estimate")
    if not est and state.get("hub_estimate_skipped"):
        out += ["## Hub-wide estimate", "", f"Not computed: {state['hub_estimate_skipped']}.", ""]
    if est:
        out += ["## Hub-wide estimate", "",
                (f"All {est['listed']:,} LeRobot-tagged datasets: the {est['census']:,} census datasets "
                f"(org, top, family) are counted exactly; the other {est['rest']:,} are estimated from the "
                f"seeded random sample of {est['sample']:,}. Range: 95% Wilson interval on the sample share."),
                ""]
        out += _table(("indicator", "census", "random sample", "Hub-wide estimate", "95% range"),
                      [(name.replace("_", " "), fmt(est[name]["census"]), fmt(est[name]["sample"]),
                        f"{est[name]['pct']}%", f"{est[name]['ci95'][0]}–{est[name]['ci95'][1]}%")
                       for name in ESTIMATE_INDICATORS])
    if state.get("strata"):
        out += ["## By stratum", ""]
        out += _table(("stratum", "meta-readable", "has stats", "all tasks uninformative", "license declared"),
                      [(k, fmt(v["meta_readable"]), fmt(v["has_stats"]), fmt(v["all_tasks_uninformative"]),
                        fmt(v["license_declared"])) for k, v in state["strata"].items()])
    out += ["## Task status and camera roles from the LLM", ""]
    llm = state.get("llm")
    if not llm:
        out += ["Not measured yet (added by `robocensus normalize`).", ""]
    else:
        out += [(f"Records: {llm['records']:,}. With a field rejected by the validator: "
                f"{fmt(llm['with_rejected_fields'])}."), ""]
        out += _table(("task_status", "datasets"), [(k, fmt(v)) for k, v in llm["task_status"].items()])
    out += ["## Limits", "",
            "- Metadata only: a readable `info.json` does not prove the data files or videos load.",
            "- Licenses are as declared by the author; nobody checked them.",
            (f"- Task text is flagged {TASK_RULE_SHORT}, not by a judgment: it still flags one-token names "
             "such as `ClutterPickCubeTask` and misses vague multi-word tasks such as `pick anything`. "
             "The LLM pass replaces it with a judged label."),
            "- Downloads are the Hub's rolling counter at harvest time.", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI


def add_parser(sub: Any) -> argparse.ArgumentParser:
    parser = sub.add_parser("state", help="Write the State of Open Robot Data report from harvested facts.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--doc", type=Path, default=DOC_PATH, help=f"Markdown output (default {DOC_PATH})")
    parser.set_defaults(func=run)
    return parser


def load_strata(data_dir: Path) -> dict[str, str]:
    path = data_dir / "slice.jsonl"
    return {r["repo_id"]: r["stratum"] for r in read_jsonl(path) if "stratum" in r}


def run(args: argparse.Namespace) -> int:
    data_dir: Path = args.data_dir
    datasets = read_jsonl(data_dir / DATASETS_NAME)
    facts = read_jsonl(data_dir / FACTS_NAME)
    if not facts:
        print(f"error: no facts in {data_dir / FACTS_NAME}; run `robocensus harvest` first")
        return 1
    meta_path = data_dir / "harvest_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    state = build_state(datasets, facts, meta, load_strata(data_dir))
    state = add_llm_findings(state, read_jsonl(data_dir / "records.jsonl"))
    (data_dir / STATE_NAME).write_text(json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    args.doc.write_text(render_markdown(state), encoding="utf-8")
    print(f"wrote {data_dir / STATE_NAME} and {args.doc}")
    return 0
