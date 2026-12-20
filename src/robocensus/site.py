"""`robocensus site build`: compact JSON files for the static explorer in `site/`.

The explorer (vanilla HTML/CSS/JS, no build step) reads `site/brand.json` and three files in
`site/data/`, all written here from the data files:

- `census.min.json`: the census (census.jsonl, state.json, index_stats.json, audit/audit.json, ...), the
  Hub-wide figures of hub/hub.json, and the two agent audits (audit-agent*/audit.json, not human) with
  their comparison (audit-agent/compare.json);
- `robots.min.json`: one card per robot type with at least 20 datasets whose meta/info.json loads,
  from the Hub scan (`data/hub/hub-facts.jsonl.gz`; while the scan runs, the slice facts plus the
  partial scan rows, labelled as such) and `robot.profile`. Aggregates and top-N lists only;
- `models.min.json`: the model census summary (`data/hub/models.json`), or `measured: false` when
  that file does not exist yet. Aggregates and top-N lists only.

A missing optional file becomes `null` (or `measured: false`), which the page shows as "not measured yet".
Sources are written as `data/...` names, never as absolute paths.

`data/hub/models.json` is read with this shape (lists may also be `{id: n}` maps or `[id, n]` pairs):
    {"generated_at": "...", "totals": {
        "listed": int, "config_read": {"n": int, "pct": float} | int,
        "policy_types": {"act": int, ...},
        "top_training_datasets" | "top_train_datasets": [{"repo_id" | "dataset": str, "models": int}, ...],
        "top_base_checkpoints": [{"repo_id": str, "fine_tunes": int}, ...],
        "fine_tunes": {"n": int, "pct": float} | int  (or "fine_tune_share": {"from_hub_checkpoint": {...}}),
        "camera_count": {"0": int, "1": int, ...},
        "scope": str | {str: str}}}
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from robocensus import dupes, harvest, hubscan, robot
from robocensus.audit import load_jsonl
from robocensus.partners import load_downloads

SCHEMA = "robocensus.site/v1"
ROBOTS_SCHEMA = "robocensus.site.robots/v1"
MODELS_SCHEMA = "robocensus.site.models/v1"
WALL_SIZE = 20
MAX_TEXT = 140
MIN_ROBOT_DATASETS = hubscan.MIN_ROBOT_DATASETS
ROBOT_GROUPS = 3        # largest merge groups per robot card
ROBOT_TOP = 5           # fps values, camera sets, licenses, versions per card
ROBOT_DOWNLOADED = 3    # most downloaded datasets per card
ROBOT_SKILLS = 6
MODELS_TOP = 10         # base checkpoints, training datasets
POLICY_TYPES_TOP = 12   # the rest is summed as "other"
MAX_SCOPE = 300
MODELS_FILE = f"data/{hubscan.HUB_DIR}/models.json"
HUB_FILE = f"data/{hubscan.HUB_DIR}/{hubscan.SUMMARY_NAME}"
LABELS_FILE = "data/census.jsonl"
STATE_FILE = "data/state.json"
# Agent audits of the same seeded sample: not human, and labelled so on the page (data/<name>).
AGENT_AUDITS = ("audit-agent/audit.json", "audit-agent-2/audit.json")
AUDIT_COMPARE = "audit-agent/compare.json"


def _read_json(path: str | Path | None) -> Any:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _listed(state: Any) -> Any:
    """`robocensus state` writes the Hub listing size under `listing.listed`."""
    listing = state.get("listing") if isinstance(state, Mapping) else None
    return listing.get("listed") if isinstance(listing, Mapping) else None


def _llm_stats(stats: Any) -> Mapping[str, Any]:
    llm = stats.get("llm") if isinstance(stats, Mapping) else None
    return llm if isinstance(llm, Mapping) else {}


def _clip(text: Any) -> str | None:
    if text is None:
        return None
    s = " ".join(str(text).split())
    return s if len(s) <= MAX_TEXT else s[: MAX_TEXT - 1] + "…"


def _row(r: Mapping[str, Any]) -> dict[str, Any]:
    roles = r.get("camera_roles") or {}
    tasks = r.get("tasks") or []
    return {
        "id": r["repo_id"],
        "robot": r.get("robot_type"),
        "skill": r.get("skill"),
        "status": r.get("task_status"),
        "task": _clip(r.get("task_canonical")),
        "orig": _clip(tasks[0]) if tasks else None,
        "loads": bool(r.get("loads_meta")),
        "wrist": "wrist" in roles.values(),
        "scene": "scene" in roles.values(),
        "n_cams": len(r.get("cameras") or {}),
        "episodes": r.get("total_episodes"),
        "license": r.get("license_declared"),
        "stats": bool(r.get("has_stats")),
        "downloads": r.get("downloads"),
        "rejected": len(r.get("rejected_fields") or []),
        # merge partners (same as `robocensus partners`): merge key, fps and codebase version
        "mk": r.get("features_merge_key"),
        "fps": r.get("fps"),
        "cv": r.get("codebase_version"),
    }


def _facet(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts = Counter(r[key] for r in rows if r.get(key))
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _indexed(raw: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    status = Counter(r.get("task_status") for r in raw)
    rows = [_row(r) for r in raw]
    return {
        "n": len(raw),
        "loads": sum(1 for r in raw if r.get("loads_meta")),
        "with_llm": sum(status[s] for s in ("usable", "multi", "uninformative")),
        "usable": status["usable"],
        "multi": status["multi"],
        "uninformative": status["uninformative"],
        "has_stats": sum(1 for r in raw if r.get("has_stats")),
        "wrist_and_scene": sum(1 for r in rows if r["wrist"] and r["scene"]),
    }


def _count_share(value: Any) -> dict[str, Any] | None:
    """{"n", "pct"} of a hub.json total, or None when it is missing or not a count."""
    if not isinstance(value, Mapping) or not _is_count(value.get("n")) or not _is_count(value.get("pct")):
        return None
    return {"n": int(value["n"]), "pct": value["pct"]}


def _hub_summary(hub: Any) -> dict[str, Any] | None:
    """Hub-wide figures from data/hub/hub.json (the scan of every listed dataset), or None."""
    totals = hub.get("totals") if isinstance(hub, Mapping) else None
    if not isinstance(totals, Mapping):
        return None
    scope = hub.get("scope") if isinstance(hub.get("scope"), Mapping) else {}
    merge = totals.get("merge_now") if isinstance(totals.get("merge_now"), Mapping) else {}
    of = merge.get("datasets") if _is_count(merge.get("datasets")) else None

    def share(key: str) -> dict[str, Any] | None:
        counted = _count_share(merge.get(key))
        return {**counted, "of": of} if counted and of is not None else counted

    return {
        "source": HUB_FILE,
        "generated": hub.get("generated_at"),
        "complete": scope.get("complete") is True,
        "listed": totals.get("listed") if _is_count(totals.get("listed")) else None,
        "info_read": _count_share(totals.get("info_read")),
        "readable": _count_share(totals.get("lerobot_071_readable")),
        "with_partner": share("with_partner"),
        "with_partner_other_owner": share("with_partner_other_owner"),
    }


def _hub_scope(hub: Mapping[str, Any]) -> str:
    return "Hub-wide" if hub["complete"] else "Hub scan so far (partial)"


def _headline(indexed: Mapping[str, int], state: Any, hub: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Headline numbers; every label says what it is a share of, and `scope` whether it is Hub-wide or the slice.

    Where data/hub/hub.json measures the same thing for every listed dataset, the Hub-wide figure is shown.
    """
    n, with_llm, loads = indexed["n"], indexed["with_llm"], indexed["loads"]
    slice_scope = f"labeled slice of {n:,}"

    def share(part: int, whole: int) -> float | None:
        return None if whole == 0 else round(100 * part / whole, 1)

    listed = _listed(state)
    if listed is None and hub:
        listed = hub["listed"]
    info = hub["info_read"] if hub else None
    if info and hub and _is_count(hub["listed"]):
        loads_item = {"label": f"meta/info.json loads ({info['n']:,} of {hub['listed']:,} listed)",
                      "value": info["pct"], "unit": "%", "scope": _hub_scope(hub), "source": HUB_FILE}
    else:
        loads_item = {"label": f"Metadata loads (of {n:,} in the labeled slice)", "value": share(loads, n),
                      "unit": "%", "scope": slice_scope, "source": LABELS_FILE}
    return [
        {"label": "LeRobot datasets listed on the Hub", "value": listed, "unit": "", "scope": "Hub-wide",
         "source": STATE_FILE if _listed(state) is not None else HUB_FILE},
        loads_item,
        {"label": "Datasets in the labeled slice (stratified sample of the Hub)", "value": n, "unit": "",
         "scope": slice_scope, "source": LABELS_FILE},
        {"label": f"Task text usable (of {with_llm:,} labelled in the slice)",
         "value": share(indexed["usable"], with_llm), "unit": "%", "scope": slice_scope, "source": LABELS_FILE},
        {"label": f"Have stats.json (of {loads:,} in the slice whose metadata loads)",
         "value": share(indexed["has_stats"], loads), "unit": "%", "scope": slice_scope, "source": LABELS_FILE},
    ]


def _wall(raw: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Up to 20 real (original → canonical) pairs, half abstentions when possible.

    Only single-task datasets are shown as fixed, so the "before" string is the task the label describes;
    multi-task datasets and validator rejections are left out.
    """
    seen: set[str] = set()
    flagged: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    ordered = sorted(raw, key=lambda r: (-(r.get("downloads") or 0), r["repo_id"]))
    for r in ordered:
        status = r.get("task_status")
        tasks = r.get("tasks") or []
        if status not in ("usable", "uninformative") or not tasks:
            continue
        if "task_canonical" in (r.get("rejected_fields") or []):
            continue  # a validator rejection, not an abstention
        if status == "usable" and len(tasks) != 1:
            continue  # before and after must be the same task
        before = _clip(tasks[0])
        if not before or before.lower() in seen:
            continue
        after = _clip(r.get("task_canonical")) if status != "uninformative" else None
        if status != "uninformative" and (not after or after.lower() == before.lower()):
            continue
        seen.add(before.lower())
        item = {"id": r["repo_id"], "before": before, "after": after, "status": status}
        (flagged if status == "uninformative" else fixed).append(item)
    half = WALL_SIZE // 2
    take_flagged = flagged[: max(half, WALL_SIZE - len(fixed))]
    take_fixed = fixed[: WALL_SIZE - len(take_flagged)]
    wall: list[dict[str, Any]] = []
    for i in range(max(len(take_flagged), len(take_fixed))):
        wall.extend(x[i] for x in (take_flagged, take_fixed) if i < len(x))
    return wall[:WALL_SIZE]


def _audit_summary(audit: Any, source: str | None = None) -> dict[str, Any] | None:
    """The audit figures the page shows. `human_auditor` is True only when the audit file says so
    (`robocensus audit score` stamps it); anything else is shown as an agent audit, not human."""
    if not isinstance(audit, Mapping) or not isinstance(audit.get("fields"), Mapping):
        return None
    fields = audit["fields"]

    def verdict(key: str) -> dict[str, Any] | None:
        f = fields.get(key)
        if not isinstance(f, Mapping):
            return None
        return {k: f.get(k) for k in ("raw_agreement", "ci95", "n_decided", "correct")}

    status = fields.get("task_status") or {}
    out = {
        "human_auditor": audit.get("human_auditor") is True,
        "n_sampled": audit.get("n_sampled"),
        "n_answered": audit.get("n_answered"),
        "seed": audit.get("seed"),
        "auditor": audit.get("auditor"),
        "date": audit.get("date"),
        "task_label": verdict("task_label"),
        "camera_roles": verdict("camera_roles"),
        "status_kappa": status.get("kappa"),
    }
    return {**out, "source": source} if source else out


def _compare_summary(compare: Any, source: str) -> dict[str, Any] | None:
    """Agreement between the two agent audits (data/audit-agent/compare.json); neither is ground truth."""
    if not isinstance(compare, Mapping) or not isinstance(compare.get("fields"), Mapping):
        return None

    def field(key: str) -> dict[str, Any] | None:
        f = compare["fields"].get(key)
        if not isinstance(f, Mapping):
            return None
        return {k: f.get(k) for k in ("same", "n", "raw_agreement", "kappa", "ci95")}

    return {
        "source": source,
        "auditors": [str(a) for a in compare.get("auditors") or []],
        "seed": compare.get("seed"),
        "note": compare.get("note"),
        "task_label": field("task_label"),
        "camera_roles": field("camera_roles"),
    }


def _trust(raw: Sequence[Mapping[str, Any]], indexed: Mapping[str, int], stats: Any,
           audit: Any, agent_audits: Sequence[tuple[str, Any]] = (), audit_compare: tuple[str, Any] | None = None,
           ) -> dict[str, Any]:
    llm = _llm_stats(stats)
    measured = bool(llm.get("calls"))
    served = llm.get("served_models")
    if not isinstance(served, Mapping) or not served:
        served = Counter(str(r["served_model"]) for r in raw if r.get("served_model"))
    rejected = [len(r.get("rejected_fields") or []) for r in raw]
    agents = [s for s in (_audit_summary(a, source=name) for name, a in agent_audits) if s]
    return {
        "audit": _audit_summary(audit),
        "agent_audits": agents,
        "agent_agreement": _compare_summary(audit_compare[1], audit_compare[0]) if audit_compare else None,
        "rejections": {"records": sum(1 for x in rejected if x), "fields": sum(rejected)},
        "abstentions": {"uninformative": indexed["uninformative"], "of": indexed["with_llm"]},
        "served_models": dict(sorted(served.items(), key=lambda kv: (-kv[1], kv[0]))),
        "tokens_per_second": llm.get("mean_tok_per_s") if measured else None,
        "wall_seconds": llm.get("wall_s_total") if measured else None,
    }


def _checks(parity: Any, loadable: Any) -> dict[str, Any]:
    """Measured checks against lerobot itself; None when the file is missing."""
    out: dict[str, Any] = {"merge_parity": None, "loadable": None}
    if isinstance(parity, Mapping) and parity.get("pairs_checked"):
        out["merge_parity"] = {k: parity.get(k) for k in
                               ("pairs_checked", "pairs_agree", "lerobot_version", "date")}
        out["merge_parity"]["datasets"] = len(parity.get("repo_ids") or [])
    if isinstance(loadable, Mapping) and loadable.get("checked"):
        out["loadable"] = {k: loadable.get(k) for k in ("checked", "passed", "lerobot_version", "date")}
    return out


def build_data(raw: Sequence[Mapping[str, Any]], state: Any = None, index_stats: Any = None,
               audit: Any = None, generated: str | None = None, parity: Any = None,
               loadable: Any = None, duplicates: Any = None, hub: Any = None,
               agent_audits: Sequence[tuple[str, Any]] = (),
               audit_compare: tuple[str, Any] | None = None) -> dict[str, Any]:
    """The whole explorer payload, as a pure function of the loaded data files.

    `agent_audits` and `audit_compare` are (source name, loaded JSON) pairs, e.g.
    ("data/audit-agent/audit.json", {...}); the page names the source next to each figure.
    """
    raw = sorted(raw, key=lambda r: str(r["repo_id"]))
    identical = dupes.identical_map(duplicates if isinstance(duplicates, Mapping) else None)
    # `twins`: datasets with byte-identical data files (robocensus dupes); only on the rows that have some
    rows = [{**row, "twins": identical[row["id"].lower()]} if row["id"].lower() in identical else row
            for row in (_row(r) for r in raw)]
    indexed = _indexed(raw)
    hub_summary = _hub_summary(hub)
    return {
        "schema": SCHEMA,
        "generated": generated or _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "indexed": indexed,
        "headline": _headline(indexed, state, hub_summary),
        "hub": hub_summary,
        "state": state if isinstance(state, Mapping) else None,
        "facets": {k: _facet(rows, k) for k in ("robot", "skill", "license")},
        "wall": _wall(raw),
        "trust": {**_trust(raw, indexed, index_stats, audit, agent_audits, audit_compare),
                  **_checks(parity, loadable),
                  "duplicates": (duplicates.get("totals") if isinstance(duplicates, Mapping) else None)},
        "datasets": rows,
    }


def with_downloads(raw: Sequence[Mapping[str, Any]], downloads: Mapping[str, int]) -> list[dict[str, Any]]:
    """Records with `downloads` filled from the Hub listing where the record has none."""
    return [dict(r) if isinstance(r.get("downloads"), int)
            else {**r, "downloads": downloads.get(r["repo_id"])} for r in raw]


def build_site(records_path: str | Path, out_path: str | Path, state_path: str | Path | None = None,
               index_stats_path: str | Path | None = None, audit_path: str | Path | None = None,
               generated: str | None = None, parity_path: str | Path | None = None,
               loadable_path: str | Path | None = None, listing_path: str | Path | None = None,
               duplicates_path: str | Path | None = None, hub_path: str | Path | None = None,
               data_dir: str | Path | None = None) -> Path:
    """Write census.min.json. With `data_dir`, the agent audits and their comparison are read from
    `data_dir/audit-agent*/` (AGENT_AUDITS, AUDIT_COMPARE) when present."""
    raw = load_jsonl(records_path)
    if listing_path is not None:
        raw = with_downloads(raw, load_downloads(listing_path))
    agent_audits: list[tuple[str, Any]] = []
    audit_compare: tuple[str, Any] | None = None
    if data_dir is not None:
        d = Path(data_dir)
        agent_audits = [(f"data/{name}", payload) for name in AGENT_AUDITS
                        if (payload := _read_json(d / name)) is not None]
        compare = _read_json(d / AUDIT_COMPARE)
        audit_compare = (f"data/{AUDIT_COMPARE}", compare) if compare is not None else None
    data = build_data(
        raw,
        state=_read_json(state_path),
        index_stats=_read_json(index_stats_path),
        audit=_read_json(audit_path),
        generated=generated,
        parity=_read_json(parity_path),
        loadable=_read_json(loadable_path),
        duplicates=_read_json(duplicates_path),
        hub=_read_json(hub_path),
        agent_audits=agent_audits,
        audit_compare=audit_compare,
    )
    return _write_json(Path(out_path), data)


def _write_json(out: Path, payload: Any) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pct(k: int, n: int | None) -> float | None:
    return round(100 * k / n, 1) if n else None


# --- robots view: robots.min.json -------------------------------------------------------------

def _data_name(data_dir: Path, path: Path) -> str:
    """`data/<relative path>`: the page shows where a number comes from without leaking local paths."""
    return "data/" + path.relative_to(data_dir).as_posix()


def _scan_scope(d: Path) -> Mapping[str, Any]:
    """`scope` of data/hub/hub.json: a snapshot written mid-scan says `complete: false` and `listed`."""
    summary = _read_json(d / hubscan.HUB_DIR / hubscan.SUMMARY_NAME)
    scope = summary.get("scope") if isinstance(summary, Mapping) else None
    return scope if isinstance(scope, Mapping) else {}


def _slice_plus_partial(d: Path, listing: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Slice facts plus the partial scan rows (the scan row wins, as in `robocensus hub scan`), restricted to
    the listing; slice facts get `downloads` from the listing."""
    partial = d / hubscan.HUB_DIR / hubscan.PARTIAL_NAME
    facts = d / harvest.FACTS_NAME
    downloads = {str(r["repo_id"]): r.get("downloads") for r in listing if r.get("repo_id")}
    merged: dict[str, dict[str, Any]] = {r["repo_id"]: r for r in harvest.read_jsonl(facts) if r.get("repo_id")}
    merged.update(hubscan.read_partial(partial))
    rows = [r if isinstance(r.get("downloads"), int) or repo not in downloads
            else {**r, "downloads": downloads[repo]}
            for repo, r in merged.items() if not downloads or repo in downloads]
    return rows, [_data_name(d, p) for p in (partial, facts) if p.is_file()]


def _downloads_covered(rows: Sequence[Mapping[str, Any]], listing: Sequence[Mapping[str, Any]]) -> float | None:
    """Share of all listed downloads that the rows cover (the scan reads the most downloaded first)."""
    counts = {str(r["repo_id"]): r["downloads"] for r in listing
              if r.get("repo_id") and _is_count(r.get("downloads"))}
    total = sum(counts.values())
    return _pct(sum(counts.get(str(r["repo_id"]), 0) for r in rows), total) if total else None


def load_hub_rows(data_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hub-wide dataset rows and where they come from.

    The finished scan (`data/hub/hub-facts.jsonl.gz`) covers every listed dataset. While the scan runs
    (no gz yet, or a snapshot whose hub.json says `complete: false`), the slice facts plus the partial
    scan rows stand in when they hold more rows, and `complete` is False so the page says the counts
    are partial.
    """
    d = Path(data_dir)
    final = d / hubscan.HUB_DIR / hubscan.FACTS_NAME
    listing = harvest.read_jsonl(d / harvest.DATASETS_NAME)
    scope = _scan_scope(d)
    listed = scope["listed"] if _is_count(scope.get("listed")) else (len(listing) or None)
    rows: list[dict[str, Any]] = []
    files: list[str] = []
    complete = False
    if final.is_file():
        rows, files = hubscan.read_rows(final), [_data_name(d, final)]
        complete = scope["complete"] if isinstance(scope.get("complete"), bool) else (
            listed is None or len(rows) >= listed)
        listed = listed or len(rows)
    if not complete:
        alt_rows, alt_files = _slice_plus_partial(d, listing)
        if len(alt_rows) > len(rows):
            rows, files = alt_rows, alt_files
    source = {"files": files, "complete": complete, "rows": len(rows), "listed": listed,
              "coverage_pct": _pct(len(rows), listed), "downloads_covered_pct": _downloads_covered(rows, listing)}
    return rows, source


def _pairs_ranked(counts: Mapping[Any, int], top: int) -> list[list[Any]]:
    """[[value, n], ...] most common first: JSON objects with numeric keys lose their order in JS."""
    return [[k, n] for k, n in list(counts.items())[:top]]


def _group_card(g: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("datasets", "owners", "eval_like", "episodes", "frames", "fps", "cameras", "state_dim",
            "action_dim", "example")
    return {k: g.get(k) for k in keys}


def _after_v21(p: Mapping[str, Any]) -> dict[str, Any] | None:
    """The largest group after converting v2.1 datasets, only when conversion makes it larger."""
    after = p["after_converting_v21"]["largest"]
    now = p["merge"]["largest"][0]["datasets"] if p["merge"]["largest"] else 0
    if not after or after["datasets"] <= now:
        return None
    return {"datasets": after["datasets"], "owners": after["owners"], "episodes": after["episodes"]}


def _robot_card(p: Mapping[str, Any]) -> dict[str, Any]:
    rec = p["record_like"]
    labels = p["labels"]
    return {
        "robot": p["robot_type"],
        "datasets": p["datasets"],
        "readable": p["lerobot_071_readable"],
        "episodes": p["episodes_v3"],
        "frames": p["frames_v3"],
        "groups": p["merge"]["groups"],
        "with_partner": p["merge"]["with_partner"],
        "largest": [_group_card(g) for g in p["merge"]["largest"][:ROBOT_GROUPS]],
        "record_like": {k: v for k, v in rec.items() if k != "how"} if rec else None,
        "after_v21": _after_v21(p),
        "v21": p["after_converting_v21"]["v21_datasets"],
        "versions": dict(list(p["codebase_versions"].items())[:ROBOT_TOP]),
        "fps": _pairs_ranked(p["fps"], ROBOT_TOP),
        "camera_count": [[k, n] for k, n in p["camera_count"].items()],
        "licenses": dict(list(p["licenses"].items())[:ROBOT_TOP]),
        "most_downloaded": p["most_downloaded"][:ROBOT_DOWNLOADED],
        "labels": {"labeled": labels["labeled"], "task_status": labels["task_status"],
                   "skills": dict(list(labels["skills"].items())[:ROBOT_SKILLS])},
    }


def build_robots(rows: Iterable[Mapping[str, Any]], labeled: Iterable[Mapping[str, Any]],
                 source: Mapping[str, Any], generated: str | None = None) -> dict[str, Any]:
    """One card per robot type with at least MIN_ROBOT_DATASETS datasets whose metadata loads."""
    by_robot: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("loads_meta") and r.get("robot_type"):
            by_robot[str(r["robot_type"])].append(r)
    labels_by: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in labeled:
        if r.get("robot_type"):
            labels_by[str(r["robot_type"])].append(r)
    label = " + ".join(source.get("files") or []) or "no data"
    cards = [_robot_card(robot.profile(members, name, labels_by.get(name, ()), source=label))
             for name, members in by_robot.items() if len(members) >= MIN_ROBOT_DATASETS]
    return {
        "schema": ROBOTS_SCHEMA,
        "generated": generated or _now(),
        "source": dict(source),
        "labels_source": LABELS_FILE,
        "merge_rule": robot.MERGE_RULE,
        "min_datasets": MIN_ROBOT_DATASETS,
        "robots": sorted(cards, key=lambda c: (-c["datasets"], c["robot"])),
    }


# --- models view: models.min.json -------------------------------------------------------------

_ID_KEYS = ("repo_id", "id", "policy_type", "type", "name", "model", "dataset", "checkpoint")
NO_POLICY_TYPE = ("(none)", "none", "")  # models without a policy type: a bucket, not a type
_BARE_COUNT = re.compile(r"(?<![\w.,:/-])\d{4,}(?![\w.,:/-])")


def _ranked(value: Any, n_keys: Sequence[str]) -> list[tuple[str, int]]:
    """(id, n) pairs, largest first, from `{id: n}`, `[[id, n], ...]` or `[{"repo_id": id, "<n_key>": n}]`."""
    items: list[tuple[Any, Any]] = []
    if isinstance(value, Mapping):
        items = list(value.items())
    elif isinstance(value, list):
        for x in value:
            if isinstance(x, (list, tuple)) and len(x) == 2:
                items.append((x[0], x[1]))
            elif isinstance(x, Mapping):
                items.append((next((x[k] for k in _ID_KEYS if x.get(k)), None),
                              next((x[k] for k in n_keys if _is_count(x.get(k))), None)))
    out = [(str(k), int(n)) for k, n in items if k not in (None, "") and _is_count(n)]
    return sorted(out, key=lambda kv: (-kv[1], kv[0]))


def _is_count(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _first(totals: Mapping[str, Any], *keys: str) -> Any:
    return next((totals[k] for k in keys if totals.get(k) is not None), None)


def _share(value: Any, whole: int | None) -> dict[str, Any] | None:
    """{"n", "pct"} from a `{"n", "pct"}` map or a bare count (pct of `whole`)."""
    if isinstance(value, Mapping) and _is_count(value.get("n")):
        pct, of = value.get("pct"), value.get("of")
        out = {"n": int(value["n"]), "pct": pct if _is_count(pct) else _pct(int(value["n"]), whole)}
        return {**out, "of": int(of)} if _is_count(of) else out
    if _is_count(value):
        return {"n": int(value), "pct": _pct(int(value), whole)}
    return None


def _scope(value: Any) -> str | None:
    """The scope sentence, with thousands separators on bare counts ("top 6000 of 33748" -> "top 6,000 of
    33,748"); dates and versions such as 2026-12-20 or 0.7.1 are left as they are."""
    if isinstance(value, Mapping):
        value = " · ".join(f"{k}: {v}" for k, v in value.items())
    if not isinstance(value, str) or not value.strip():
        return None
    text = _BARE_COUNT.sub(lambda m: f"{int(m.group(0)):,}", " ".join(value.split()))
    return text if len(text) <= MAX_SCOPE else text[: MAX_SCOPE - 1] + "…"


def _fine_tunes(totals: Mapping[str, Any]) -> Any:
    """Fine-tunes of a Hub checkpoint: `fine_tunes`, or `fine_tune_share.from_hub_checkpoint`."""
    value = _first(totals, "fine_tunes", "fine_tune_share")
    if isinstance(value, Mapping) and isinstance(value.get("from_hub_checkpoint"), Mapping):
        return value["from_hub_checkpoint"]
    return value


def build_models(summary: Any, census_ids: Iterable[str] = (), generated: str | None = None) -> dict[str, Any]:
    """The models view payload; `measured: false` when there is no model census summary."""
    base = {"schema": MODELS_SCHEMA, "generated": generated or _now()}
    totals = summary.get("totals") if isinstance(summary, Mapping) else None
    if not isinstance(totals, Mapping):
        return {**base, "measured": False, "source": MODELS_FILE}
    listed = totals.get("listed") if _is_count(totals.get("listed")) else None
    config_read = _share(_first(totals, "config_read", "configs_read"), listed)
    types = _ranked(totals.get("policy_types"), ("models", "n", "count"))
    shown = [{"type": t, "n": n} for t, n in types[:POLICY_TYPES_TOP]]
    rest = sum(n for _, n in types[POLICY_TYPES_TOP:])
    census = {i.lower() for i in census_ids}
    datasets = _ranked(_first(totals, "top_training_datasets", "top_train_datasets"), ("models", "n", "count"))
    bases = _ranked(_first(totals, "top_base_checkpoints", "base_checkpoints"),
                    ("fine_tunes", "models", "n", "count"))
    cameras = _ranked(_first(totals, "camera_count", "camera_counts"), ("models", "n", "count"))
    return {
        **base,
        "measured": True,
        "source": MODELS_FILE,
        "source_generated": summary.get("generated_at") or summary.get("generated"),
        "scope": _scope(totals.get("scope") or summary.get("scope")),
        "listed": listed,
        "config_read": config_read,
        "policy_types": shown + ([{"type": "other", "n": rest}] if rest else []),
        "policy_types_distinct": sum(1 for t, _ in types if t not in NO_POLICY_TYPE),
        "fine_tunes": _share(_fine_tunes(totals), config_read["n"] if config_read else listed),
        "base_checkpoints": [{"id": i, "n": n} for i, n in bases[:MODELS_TOP]],
        "training_datasets": [{"id": i, "n": n, "in_census": i.lower() in census}
                              for i, n in datasets[:MODELS_TOP]],
        "camera_count": sorted(([int(k), n] for k, n in cameras if str(k).isdigit()), key=lambda kv: kv[0]),
    }


def build_views(data_dir: str | Path, out_dir: str | Path, census_ids: Iterable[str] = (),
                generated: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write robots.min.json and models.min.json into `out_dir`; returns both payloads."""
    d = Path(data_dir)
    rows, source = load_hub_rows(d)
    labeled = harvest.read_jsonl(d / "census.jsonl")
    robots = build_robots(rows, labeled, source, generated)
    models = build_models(_read_json(d / hubscan.HUB_DIR / "models.json"), census_ids, generated)
    _write_json(Path(out_dir) / "robots.min.json", robots)
    _write_json(Path(out_dir) / "models.min.json", models)
    return robots, models


# --- colour contrast (WCAG 2.x), used by the tests to check brand.json ----------------------

def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    channels = [int(h[i: i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(fg: str, bg: str) -> float:
    a, b = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


# --- cli ------------------------------------------------------------------------------------

def _cmd(args: argparse.Namespace) -> int:
    d = Path(args.data_dir)
    out = build_site(
        records_path=d / "census.jsonl",
        out_path=args.out,
        state_path=d / "state.json",
        index_stats_path=d / "index_stats.json",
        audit_path=d / "audit" / "audit.json",
        parity_path=d / "merge_key_parity.json",
        loadable_path=d / "loadable.json",
        listing_path=d / "datasets.jsonl",
        duplicates_path=d / "duplicates.json",
        hub_path=d / hubscan.HUB_DIR / hubscan.SUMMARY_NAME,
        data_dir=d,
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    missing = [name for name, v in (("state.json", data["state"]),
                                    ("merge_key_parity.json", data["trust"]["merge_parity"]),
                                    ("hub/hub.json", data["hub"]),
                                    ("audit/audit.json (human audit: not done)", data["trust"]["audit"]))
               if v is None]
    agents = data["trust"]["agent_audits"]
    print(f"site data: {data['indexed']['n']} datasets, {len(data['wall'])} wall pairs, "
          f"{len(agents)} agent audits (not human) -> {out}")
    if missing:
        print("not measured yet (shown as such on the page): " + ", ".join(missing))
    robots, models = build_views(d, out.parent, (r["id"] for r in data["datasets"]), data["generated"])
    print(_robots_line(robots) + f" -> {out.parent / 'robots.min.json'}")
    if models["measured"]:
        listed = models["listed"] if models["listed"] is not None else "not measured"
        print(f"models: {listed} listed, {models['policy_types_distinct']} policy types "
              f"-> {out.parent / 'models.min.json'}")
    else:
        print(f"models: not measured yet (no {MODELS_FILE}) -> {out.parent / 'models.min.json'}")
    return 0


def _robots_line(robots: Mapping[str, Any]) -> str:
    src = robots["source"]
    if not src["rows"]:
        return "robots: not measured yet (no Hub scan rows and no slice facts)"
    scope = "complete scan" if src["complete"] else "scan in progress"
    listed = f" of {src['listed']:,} listed" if src["listed"] else ""
    return (f"robots: {len(robots['robots'])} robot types with >= {robots['min_datasets']} datasets that load, "
            f"from {src['rows']:,}{listed} datasets ({scope}; {' + '.join(src['files'])})")


def add_parser(sub: Any) -> None:
    p = sub.add_parser("site", help="static explorer data")
    ssub = p.add_subparsers(dest="site_cmd", required=True)
    b = ssub.add_parser("build", help="write site/data/{robocensus,robots,models}.min.json from the data files")
    b.add_argument("--data-dir", default="data", help="folder with census.jsonl etc. (default: %(default)s)")
    b.add_argument("--out", default="site/data/census.min.json", help="output file (default: %(default)s)")
    p.set_defaults(func=_cmd)
