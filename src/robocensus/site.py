"""`robocensus site build`: one compact JSON file for the static explorer in `site/`.

The explorer (vanilla HTML/CSS/JS, no build step) reads only `site/data/census.min.json`
and `site/brand.json`. Every number on the page comes from this file, and this file only
from the data files: census.jsonl, state.json, index_stats.json and audit/audit.json.
A missing optional file becomes `null`, which the page shows as "not measured yet".
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from robocensus.audit import load_jsonl
from robocensus.partners import load_downloads

SCHEMA = "robocensus.site/v1"
WALL_SIZE = 20
MAX_TEXT = 140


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


def _headline(indexed: Mapping[str, int], state: Any) -> list[dict[str, Any]]:
    n, with_llm = indexed["n"], indexed["with_llm"]

    def share(part: int, whole: int) -> float | None:
        return None if whole == 0 else round(100 * part / whole, 1)

    return [
        {"label": "LeRobot datasets listed on the Hub", "value": _listed(state), "unit": ""},
        {"label": "In this census (stratified slice)", "value": n, "unit": ""},
        {"label": "Metadata loads", "value": share(indexed["loads"], n), "unit": "%"},
        {"label": "Task text usable", "value": share(indexed["usable"], with_llm), "unit": "%"},
        {"label": "Have stats.json", "value": share(indexed["has_stats"], n), "unit": "%"},
    ]


def _wall(raw: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Up to 20 real (original → canonical) pairs, half flagged uninformative when possible."""
    seen: set[str] = set()
    flagged: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    ordered = sorted(raw, key=lambda r: (-(r.get("downloads") or 0), r["repo_id"]))
    for r in ordered:
        status = r.get("task_status")
        tasks = r.get("tasks") or []
        if status not in ("usable", "multi", "uninformative") or not tasks:
            continue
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


def _audit_summary(audit: Any) -> dict[str, Any] | None:
    if not isinstance(audit, Mapping) or "fields" not in audit:
        return None
    fields = audit["fields"]

    def verdict(key: str) -> dict[str, Any] | None:
        f = fields.get(key)
        if not isinstance(f, Mapping):
            return None
        return {k: f.get(k) for k in ("raw_agreement", "ci95", "n_decided")}

    status = fields.get("task_status") or {}
    return {
        "n_sampled": audit.get("n_sampled"),
        "n_answered": audit.get("n_answered"),
        "seed": audit.get("seed"),
        "auditor": audit.get("auditor"),
        "date": audit.get("date"),
        "task_label": verdict("task_label"),
        "camera_roles": verdict("camera_roles"),
        "status_kappa": status.get("kappa"),
    }


def _trust(raw: Sequence[Mapping[str, Any]], indexed: Mapping[str, int], stats: Any,
           audit: Any) -> dict[str, Any]:
    llm = _llm_stats(stats)
    measured = bool(llm.get("calls"))
    served = llm.get("served_models")
    if not isinstance(served, Mapping) or not served:
        served = Counter(str(r["served_model"]) for r in raw if r.get("served_model"))
    rejected = [len(r.get("rejected_fields") or []) for r in raw]
    return {
        "audit": _audit_summary(audit),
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
               loadable: Any = None) -> dict[str, Any]:
    """The whole explorer payload, as a pure function of the loaded data files."""
    raw = sorted(raw, key=lambda r: str(r["repo_id"]))
    rows = [_row(r) for r in raw]
    indexed = _indexed(raw)
    return {
        "schema": SCHEMA,
        "generated": generated or _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "indexed": indexed,
        "headline": _headline(indexed, state),
        "state": state if isinstance(state, Mapping) else None,
        "facets": {k: _facet(rows, k) for k in ("robot", "skill", "license")},
        "wall": _wall(raw),
        "trust": {**_trust(raw, indexed, index_stats, audit), **_checks(parity, loadable)},
        "datasets": rows,
    }


def with_downloads(raw: Sequence[Mapping[str, Any]], downloads: Mapping[str, int]) -> list[dict[str, Any]]:
    """Records with `downloads` filled from the Hub listing where the record has none."""
    return [dict(r) if isinstance(r.get("downloads"), int)
            else {**r, "downloads": downloads.get(r["repo_id"])} for r in raw]


def build_site(records_path: str | Path, out_path: str | Path, state_path: str | Path | None = None,
               index_stats_path: str | Path | None = None, audit_path: str | Path | None = None,
               generated: str | None = None, parity_path: str | Path | None = None,
               loadable_path: str | Path | None = None, listing_path: str | Path | None = None) -> Path:
    raw = load_jsonl(records_path)
    if listing_path is not None:
        raw = with_downloads(raw, load_downloads(listing_path))
    data = build_data(
        raw,
        state=_read_json(state_path),
        index_stats=_read_json(index_stats_path),
        audit=_read_json(audit_path),
        generated=generated,
        parity=_read_json(parity_path),
        loadable=_read_json(loadable_path),
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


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
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    missing = [name for name, v in (("state.json", data["state"]),
                                    ("merge_key_parity.json", data["trust"]["merge_parity"]),
                                    ("audit.json", data["trust"]["audit"])) if v is None]
    print(f"site data: {data['indexed']['n']} datasets, {len(data['wall'])} wall pairs -> {out}")
    if missing:
        print("not measured yet (shown as such on the page): " + ", ".join(missing))
    return 0


def add_parser(sub: Any) -> None:
    p = sub.add_parser("site", help="static explorer data")
    ssub = p.add_subparsers(dest="site_cmd", required=True)
    b = ssub.add_parser("build", help="write site/data/census.min.json from the data files")
    b.add_argument("--data-dir", default="data", help="folder with census.jsonl etc. (default: %(default)s)")
    b.add_argument("--out", default="site/data/census.min.json", help="output file (default: %(default)s)")
    p.set_defaults(func=_cmd)
