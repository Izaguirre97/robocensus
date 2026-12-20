"""`robocensus export-hf`: the census as a Hugging Face dataset folder (parquet + dataset card).

Writes `<out>/data/census.parquet` (one row per record of `data/census.jsonl`, flat columns) and
`<out>/README.md` (a dataset card with a YAML header). Every number in the card comes from a data
file; a missing one says "not measured yet". The label columns are always present, null until the
agent labels land, so the command can be re-run as is. Nothing is uploaded: publishing is the
user's call.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from robocensus import hubscan
from robocensus.audit import load_jsonl
from robocensus.docfill import render
from robocensus.harvest import MAX_EXCERPT, MAX_TASKS

RECORDS_FILE = "census.jsonl"
SLICE_FILE = "slice.jsonl"
PARQUET_REL = "data/census.parquet"
HUB_REL = "data/hub.parquet"
HUB_FACTS = Path("hub") / "hub-facts.jsonl.gz"
# One row per listed dataset from the Hub-wide scan (meta/info.json only). The scan's internal keys
# (m, kc, kn: conversion markers and alternative merge keys) stay out of the public table.
HUB_COLUMNS: tuple[tuple[str, pa.DataType, bool], ...] = (
    ("repo_id", pa.string(), False), ("revision", pa.string(), False), ("loads_meta", pa.bool_(), False),
    ("error", pa.string(), False), ("codebase_version", pa.string(), False), ("robot_type", pa.string(), False),
    ("fps", pa.float64(), False), ("total_episodes", pa.int64(), False), ("total_frames", pa.int64(), False),
    ("cameras", pa.string(), True), ("state_dim", pa.int64(), False), ("action_dim", pa.int64(), False),
    ("features_merge_key", pa.string(), False), ("feature_hashes", pa.string(), True),
    ("downloads", pa.int64(), False), ("license", pa.string(), False), ("last_modified", pa.string(), False),
)
CARD_TEMPLATE = Path(__file__).with_name("templates") / "hf_card.md"
LINKS_REL = "docs/templates/links.json"
SOURCES = {
    "state": "state.json",
    "index": "index_stats.json",
    "loadable": "loadable.json",
    "parity": "merge_key_parity.json",
    "audit": "audit/audit.json",
    "agent_audit": "audit-agent/audit.json",
    "agent_audit_b": "audit-agent-2/audit.json",
    "agent_compare": "audit-agent/compare.json",
}
SIZE_CATEGORIES = ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"),
                   (1_000_000, "100K<n<1M"), (10_000_000, "1M<n<10M"))
LIST_STR = pa.list_(pa.string())


@dataclass(frozen=True)
class Column:
    name: str
    type: pa.DataType
    source: str
    description: str
    as_json: bool = False


COLUMNS: tuple[Column, ...] = (
    Column("repo_id", pa.string(), "code", "Hugging Face dataset id, `owner/name`."),
    Column("revision", pa.string(), "code", "Git commit of the dataset repo the facts were read from."),
    Column("stratum", pa.string(), "slice",
           "How the dataset entered the census: `org`, `top`, `family` or `random`. "
           "`random` rows are a uniform sample of the datasets outside the other strata."),
    Column("loads_meta", pa.bool_(), "code", "`meta/info.json` was readable."),
    Column("error", pa.string(), "code", "Why a file could not be read (gated, missing, malformed), else null."),
    Column("codebase_version", pa.string(), "code", "LeRobot format version from `meta/info.json`."),
    Column("robot_type", pa.string(), "code", "`robot_type` from `meta/info.json`, as declared."),
    Column("fps", pa.float64(), "code", "Frames per second from `meta/info.json`."),
    Column("total_episodes", pa.int64(), "code", "Episodes, from `meta/info.json`."),
    Column("total_frames", pa.int64(), "code", "Frames, from `meta/info.json`."),
    Column("action_dim", pa.int64(), "code", "Length of the `action` feature."),
    Column("state_dim", pa.int64(), "code", "Length of the `observation.state` feature."),
    Column("joint_names", LIST_STR, "code", "Dimension names of `action` (else `observation.state`), if declared."),
    Column("cameras", pa.string(), "code", "JSON object: camera feature key -> shape `[h, w, c]`.", as_json=True),
    Column("features_dtype_names", pa.string(), "code",
           "JSON object: every feature's `dtype` and `names` from `meta/info.json`.", as_json=True),
    Column("features_merge_key", pa.string(), "code",
           "Hash of the features as lerobot 0.7.1's merge compares them. Same key, `robot_type` and `fps`: "
           "the merge check passes."),
    Column("feature_hashes", pa.string(), "code",
           "JSON object: feature key -> hash of that feature as lerobot 0.7.1's merge compares it, without "
           "its key name. Two cameras with the same hash differ only in their key.", as_json=True),
    Column("has_stats", pa.bool_(), "code", "A stats file exists (`meta/stats.json`, or `episodes_stats.jsonl` in v2.1)."),
    Column("n_tasks", pa.int64(), "code", "Number of task strings the dataset declares."),
    Column("tasks", LIST_STR, "code", "Task strings as written by the dataset authors (at most {max_tasks})."),
    Column("license_declared", pa.string(), "code", "License as declared by the dataset authors in the card. Not checked."),
    Column("card_excerpt", pa.string(), "code",
           "First {max_excerpt} characters of the dataset README, written by its authors."),
    Column("downloads", pa.int64(), "Hub listing", "Downloads reported by the Hub listing."),
    Column("likes", pa.int64(), "Hub listing", "Likes reported by the Hub listing."),
    Column("last_modified", pa.string(), "Hub listing", "Last modification time reported by the Hub listing."),
    Column("tags", LIST_STR, "Hub listing", "Hub tags of the dataset."),
    Column("normalized", pa.bool_(), "pipeline", "True once the record carries agent-proposed labels."),
    Column("task_status", pa.string(), "agent label", "`usable`, `multi` or `uninformative` (the agent abstained)."),
    Column("task_canonical", pa.string(), "agent label", "Canonical task, `verb object [destination]`."),
    Column("skill", pa.string(), "agent label",
           "One of `pick_place`, `push`, `open_close`, `insert`, `fold`, `pour`, `stack`, `wipe`, "
           "`handover`, `navigate`, `other`."),
    Column("objects", LIST_STR, "agent label", "Objects named in the task text."),
    Column("camera_roles", pa.string(), "agent label",
           "JSON object: camera key -> `wrist`, `scene` or `unknown`.", as_json=True),
    Column("embodiment", pa.string(), "agent label", "Embodiment; rejected if it contradicts `robot_type`."),
    Column("flags", LIST_STR, "agent label", "Free-text warnings the agent raised about the record."),
    Column("served_model", pa.string(), "agent label",
           "Model the labeling session reported, or `nexus-auto (not reported)`."),
    Column("rejected_fields", LIST_STR, "agent label",
           "Label fields the validator rejected and replaced with a safe value."),
)
JOINED = {"stratum"}  # columns that do not come from the record itself


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_strata(path: Path) -> dict[str, str]:
    """repo_id -> stratum from `data/slice.jsonl`; empty when the file is missing."""
    if not path.is_file():
        return {}
    return {row["repo_id"]: row["stratum"] for row in load_jsonl(path)}


def _cell(column: Column, value: Any) -> Any:
    if value is None:
        return None
    if column.as_json:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    if column.type == pa.float64() and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def to_table(records: Sequence[Mapping[str, Any]], strata: Mapping[str, str] | None = None) -> pa.Table:
    """Flat arrow table, one row per record sorted by repo_id. Unknown record keys raise ValueError."""
    known = {c.name for c in COLUMNS} - JOINED
    unknown = sorted({k for r in records for k in r} - known)
    if unknown:
        raise ValueError(f"record keys missing from the column dictionary: {', '.join(unknown)}")
    rows = sorted(records, key=lambda r: str(r.get("repo_id")))
    strata = strata or {}
    arrays = []
    for column in COLUMNS:
        if column.name == "stratum":
            values = [strata.get(str(r.get("repo_id"))) for r in rows]
        else:
            values = [_cell(column, r.get(column.name)) for r in rows]
        try:
            arrays.append(pa.array(values, type=column.type))
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError) as exc:
            raise ValueError(f"column {column.name}: {exc}") from exc
    return pa.Table.from_arrays(arrays, schema=pa.schema([(c.name, c.type) for c in COLUMNS]))


def size_category(n_rows: int) -> str:
    for limit, label in SIZE_CATEGORIES:
        if n_rows < limit:
            return label
    return "n>10M"


def card_header(n_rows: int, hub_rows: int | None = None) -> str:
    """YAML front matter of the dataset card (block style, the subset the Hub documents)."""
    lines = ["---", "license: apache-2.0", "pretty_name: RoboCensus", "task_categories:", "- robotics", "tags:"]
    lines += [f"- {tag}" for tag in ("lerobot", "robotics", "dataset-census", "metadata")]
    lines += ["size_categories:", f"- {size_category(max(n_rows, hub_rows or 0))}", "configs:",
              "- config_name: default", "  data_files:", "  - split: train", f"    path: {PARQUET_REL}"]
    if hub_rows is not None:
        lines += ["- config_name: hub", "  data_files:", "  - split: train", f"    path: {HUB_REL}"]
    return "\n".join([*lines, "---"]) + "\n"


def hub_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """The Hub-wide scan rows as a flat table (JSON strings for the nested columns)."""
    def cell(value: Any, typ: pa.DataType, as_json: bool) -> Any:
        if value is None:
            return None
        if as_json:
            return json.dumps(value, sort_keys=True, ensure_ascii=False)
        return float(value) if typ == pa.float64() else value

    ordered = sorted(rows, key=lambda r: str(r.get("repo_id")))
    return pa.table({name: pa.array([cell(r.get(name), typ, as_json) for r in ordered], type=typ)
                     for name, typ, as_json in HUB_COLUMNS})


def _type_name(t: pa.DataType) -> str:
    return "list<string>" if t == LIST_STR else str(t)


def columns_markdown(table: pa.Table) -> str:
    """The column dictionary, with how many rows have a value in each column."""
    out = ["| column | type | source | filled | description |", "|---|---|---|---|---|"]
    limits = {"max_tasks": MAX_TASKS, "max_excerpt": f"{MAX_EXCERPT:,}"}
    for column in COLUMNS:
        filled = table.num_rows - table.column(column.name).null_count
        kind = "JSON string" if column.as_json else _type_name(column.type)
        out.append(f"| `{column.name}` | {kind} | {column.source} | {filled:,} | "
                   f"{column.description.format(**limits)} |")
    return "\n".join(out)


def labels_note(records: Sequence[Mapping[str, Any]]) -> str:
    n, labeled = len(records), sum(1 for r in records if r.get("normalized"))
    if labeled == 0:
        return "No record has agent labels in this export: the label columns are present and null in every row."
    statuses = Counter(str(r.get("task_status")) for r in records if r.get("normalized"))
    split = ", ".join(f"{k} {v:,}" for k, v in sorted(statuses.items()))
    return (f"{labeled:,} of {n:,} records have agent-proposed labels ({split}); "
            f"the label columns are null in the other {n - labeled:,}.")


AUDIT_SENTENCE = (
    "Task label correct: {{audit.fields.task_label.raw_agreement|pct}} "
    "(Wilson 95 % CI {{audit.fields.task_label.ci95|ci}}). "
    "Camera roles correct: {{audit.fields.camera_roles.raw_agreement|pct}} "
    "(Wilson 95 % CI {{audit.fields.camera_roles.ci95|ci}}). "
    "Informative vs uninformative, Cohen's kappa: {{audit.fields.task_status.kappa.value}}. "
    "Sample: {{audit.n_answered}} answered of {{audit.n_sampled}}, seed {{audit.seed}}, {{audit.date}}."
)


def audit_note(audit: Any) -> str:
    if not isinstance(audit, Mapping):
        return "Label accuracy against a human: not measured."
    return render(AUDIT_SENTENCE, {"audit": audit})


def empty_columns_note(table: pa.Table) -> str:
    """Where the fact columns are null, and any column other than the agent labels with no value at all."""
    unread = sum(1 for v in table.column("loads_meta").to_pylist() if v is not True)
    rows = "row whose" if unread == 1 else "rows whose"
    note = (f"Facts are null for the {unread:,} {rows} `meta/info.json` could not be read (see `error`). "
            "`robot_type`, the dimensions, `joint_names` and `license_declared` are also null wherever the dataset "
            "does not declare them. `filled` in the column table counts the values.")
    empty = [c.name for c in COLUMNS if c.source != "agent label"
             and table.column(c.name).null_count == table.num_rows]
    if empty:
        note += " No value in any row of this export: " + ", ".join(f"`{name}`" for name in empty) + "."
    return note


def card_sources(data_dir: Path, records: Sequence[Mapping[str, Any]], table: pa.Table) -> dict[str, Any]:
    sources: dict[str, Any] = {name: _read_json(data_dir / rel) for name, rel in SOURCES.items()}
    sources["links"] = _read_json(data_dir.parent / LINKS_REL)
    parity = sources["parity"] if isinstance(sources["parity"], dict) else {}
    sources["card"] = {
        "rows": table.num_rows,
        "n_columns": table.num_columns,
        "columns": columns_markdown(table),
        "labels_note": labels_note(records),
        "audit_note": audit_note(sources["audit"]),
        "empty_columns_note": empty_columns_note(table),
        "parity_datasets": len(parity["repo_ids"]) if isinstance(parity.get("repo_ids"), list) else None,
        "max_tasks": MAX_TASKS,
        "max_excerpt": MAX_EXCERPT,
        "file": PARQUET_REL,
        "hub_rows": None,
        "hub_file": HUB_REL,
        "hub_columns": ", ".join(f"`{name}`" for name, _, _ in HUB_COLUMNS),
    }
    return sources


def render_card(sources: dict[str, Any], template: str | None = None) -> str:
    body = render(template if template is not None else CARD_TEMPLATE.read_text(encoding="utf-8"), sources)
    if "{{" in body:
        raise ValueError("dataset card: unknown placeholder left")
    hub_rows = sources["card"].get("hub_rows")
    return card_header(int(sources["card"]["rows"]), None if hub_rows is None else int(hub_rows)) + "\n" + body


def export(data_dir: Path, out: Path) -> dict[str, Any]:
    """Write the parquet file and the card; return a short summary."""
    records = load_jsonl(data_dir / RECORDS_FILE)
    table = to_table(records, load_strata(data_dir / SLICE_FILE))
    hub_path = data_dir / HUB_FACTS
    hub = hub_table(hubscan.read_rows(hub_path)) if hub_path.is_file() else None
    sources = card_sources(data_dir, records, table)
    if hub is not None:
        sources["card"] = {**sources["card"], "hub_rows": hub.num_rows,
                           "hub_loads": sum(1 for v in hub.column("loads_meta").to_pylist() if v)}
    card = render_card(sources)
    parquet = out / PARQUET_REL
    parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet, compression="zstd")
    hub_parquet = out / HUB_REL
    if hub is not None:
        pq.write_table(hub, hub_parquet, compression="zstd")
    elif hub_parquet.exists():
        hub_parquet.unlink()  # a stale file from an earlier export would contradict the card
    (out / "README.md").write_text(card, encoding="utf-8")
    return {"rows": table.num_rows, "columns": table.num_columns, "parquet": str(parquet),
            "parquet_bytes": parquet.stat().st_size, "card": str(out / "README.md"),
            "hub_rows": None if hub is None else hub.num_rows, "hub_parquet": str(hub_parquet),
            "hub_bytes": hub_parquet.stat().st_size if hub is not None else None,
            "not_measured": card.count("not measured yet")}


def _cmd(args: argparse.Namespace) -> int:
    summary = export(Path(args.data_dir), Path(args.out))
    hub = (f", {summary['hub_parquet']} ({summary['hub_rows']:,} Hub scan rows, {summary['hub_bytes']:,} bytes)"
           if summary["hub_rows"] is not None else "")
    print(f"wrote {summary['parquet']} ({summary['rows']:,} rows, {summary['columns']} columns, "
          f"{summary['parquet_bytes']:,} bytes){hub} and {summary['card']} "
          f"({summary['not_measured']} values not measured yet). Nothing was uploaded.")
    return 0


def add_parser(sub: Any) -> argparse.ArgumentParser:
    p = sub.add_parser("export-hf", help="write the census as a Hugging Face dataset folder (no upload)")
    p.add_argument("--data-dir", default="data", help="folder with census.jsonl and state.json (default: %(default)s)")
    p.add_argument("--out", default="hf", help="output folder (default: %(default)s)")
    p.set_defaults(func=_cmd)
    return p
