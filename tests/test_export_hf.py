"""`robocensus export-hf`: parquet round-trip, nullable label columns, and a dataset card with no guesses."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robocensus import export_hf
from robocensus.cli import build_parser

DATA = Path(__file__).resolve().parents[1] / "data"
LABELS = [c.name for c in export_hf.COLUMNS if c.source == "agent label"]


def _record(repo_id: str, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "repo_id": repo_id, "revision": "abc", "loads_meta": True, "error": None, "codebase_version": "v3.0",
        "robot_type": "so101_follower", "fps": 30, "total_episodes": 10, "total_frames": 3000,
        "action_dim": 6, "state_dim": 6, "joint_names": ["a", "b"],
        "cameras": {"observation.images.wrist": [480, 640, 3]},
        "features_dtype_names": {"action": {"dtype": "float32", "names": ["a", "b"]}},
        "features_merge_key": "e16c7a482b7d75ad", "feature_hashes": {"action": "0123456789abcdef"},
        "has_stats": True, "n_tasks": 1, "tasks": ["pick the cube"],
        "license_declared": "apache-2.0", "card_excerpt": "# Demo", "downloads": None, "likes": None,
        "last_modified": None, "tags": None, "normalized": False,
        **{name: None for name in LABELS},
    }
    base.update(over)
    return base


RECORDS = [
    _record("b/second", fps=29.97, tasks=["a", "b"], n_tasks=2),
    _record("a/first"),
    _record("c/gated", loads_meta=False, error="meta/info.json: HTTP 401", codebase_version=None, robot_type=None,
            fps=None, total_episodes=None, total_frames=None, action_dim=None, state_dim=None, joint_names=None,
            cameras={}, features_dtype_names=None, features_merge_key=None, feature_hashes=None, has_stats=False, n_tasks=0,
            tasks=[], license_declared=None, card_excerpt=""),
]


def _data_dir(tmp_path: Path, records: list[dict[str, Any]], with_state: bool = True) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "census.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (data / "slice.jsonl").write_text(json.dumps({"repo_id": "a/first", "stratum": "top"}) + "\n", encoding="utf-8")
    if with_state:
        shutil.copy(DATA / "state.json", data / "state.json")
    return data


# --------------------------------------------------------------------------- stdlib YAML subset

def _yaml_lines(text: str) -> list[tuple[int, str]]:
    out = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        assert "\t" not in raw, raw
        indent, body = len(raw) - len(raw.lstrip(" ")), raw.strip()
        while body.startswith("- "):
            out.append((indent, "-"))
            indent, body = indent + 2, body[2:].strip()
        out.append((indent, body))
    return out


def _is_pair(body: str) -> bool:
    return ": " in body or body.endswith(":")


def _parse(lines: list[tuple[int, str]], i: int, indent: int) -> tuple[Any, int]:
    if lines[i] == (indent, "-"):
        items = []
        while i < len(lines) and lines[i] == (indent, "-"):
            value, i = _parse(lines, i + 1, indent + 2)
            items.append(value)
        return items, i
    if not _is_pair(lines[i][1]):
        return lines[i][1].strip("'\""), i + 1
    mapping: dict[str, Any] = {}
    while i < len(lines) and lines[i][0] == indent and lines[i][1] != "-":
        key, _, rest = lines[i][1].partition(":")
        assert key.strip() not in mapping, f"duplicate key {key}"
        if rest.strip():
            mapping[key.strip()], i = rest.strip().strip("'\""), i + 1
        else:
            mapping[key.strip()], i = _parse(lines, i + 1, lines[i + 1][0])
    return mapping, i


def parse_front_matter(card: str) -> dict[str, Any]:
    """Parse the block-style YAML header of a dataset card with the stdlib only."""
    lines = card.splitlines()
    assert lines[0] == "---"
    end = lines.index("---", 1)
    parsed = _yaml_lines("\n".join(lines[1:end]))
    value, consumed = _parse(parsed, 0, 0)
    assert consumed == len(parsed), "header has lines the subset parser did not read"
    return value


# --------------------------------------------------------------------------- parquet

def test_parquet_round_trip(tmp_path):
    summary = export_hf.export(_data_dir(tmp_path, RECORDS), tmp_path / "hf")
    table = pq.read_table(tmp_path / "hf" / "data" / "census.parquet")
    assert summary["rows"] == table.num_rows == 3
    rows = table.to_pylist()
    assert [r["repo_id"] for r in rows] == ["a/first", "b/second", "c/gated"]
    by_id = {r["repo_id"]: r for r in RECORDS}
    for row in rows:
        src = by_id[row["repo_id"]]
        for column in export_hf.COLUMNS:
            if column.name == "stratum":
                continue
            got = row[column.name]
            if column.as_json and got is not None:
                got = json.loads(got)
            want = src[column.name]
            if column.type == pa.float64() and want is not None:
                want = float(want)
            assert got == want, (row["repo_id"], column.name)
    assert [r["stratum"] for r in rows] == ["top", None, None]
    assert table.schema.field("fps").type == pa.float64()
    assert table.schema.field("tasks").type == pa.list_(pa.string())


def test_row_count_matches_the_real_census(tmp_path):
    lines = [line for line in (DATA / "census.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = export_hf.export(DATA, tmp_path / "hf")
    table = pq.read_table(summary["parquet"])
    assert table.num_rows == len(lines) == summary["rows"]
    assert table.column_names == [c.name for c in export_hf.COLUMNS]
    assert table.column("stratum").null_count == 0
    assert len(set(table.column("repo_id").to_pylist())) == table.num_rows


def test_label_columns_exist_and_may_be_null(tmp_path):
    export_hf.export(_data_dir(tmp_path, RECORDS), tmp_path / "hf")
    table = pq.read_table(tmp_path / "hf" / "data" / "census.parquet")
    assert {"task_status", "task_canonical", "skill", "camera_roles"} <= set(LABELS)
    for name in LABELS:
        assert table.schema.field(name).nullable
        assert table.column(name).null_count == 3
        assert table.schema.field(name).type != pa.null()


def test_labels_land_on_a_rerun(tmp_path):
    labeled = _record("a/first", normalized=True, task_status="usable", task_canonical="pick cube",
                      skill="pick_place", objects=["cube"], camera_roles={"observation.images.wrist": "wrist"},
                      embodiment=None, flags=[], served_model="nexus-auto (not reported)", rejected_fields=[])
    export_hf.export(_data_dir(tmp_path, [labeled, RECORDS[0]]), tmp_path / "hf")
    rows = pq.read_table(tmp_path / "hf" / "data" / "census.parquet").to_pylist()
    assert rows[0]["skill"] == "pick_place" and json.loads(rows[0]["camera_roles"]) == {
        "observation.images.wrist": "wrist"}
    assert rows[1]["skill"] is None
    card = (tmp_path / "hf" / "README.md").read_text(encoding="utf-8")
    assert "1 of 2 records have agent-proposed labels (usable 1)" in card


def test_unknown_record_keys_fail_loudly():
    with pytest.raises(ValueError, match="surprise"):
        export_hf.to_table([_record("a/first", surprise=1)])


# --------------------------------------------------------------------------- card

def test_card_yaml_header_parses(tmp_path):
    summary = export_hf.export(DATA, tmp_path / "hf")
    header = parse_front_matter(Path(summary["card"]).read_text(encoding="utf-8"))
    assert header["license"] == "apache-2.0"
    assert header["pretty_name"] == "RoboCensus"
    assert header["task_categories"] == ["robotics"]
    assert header["tags"] == ["lerobot", "robotics", "dataset-census", "metadata"]
    assert header["size_categories"] == ["10K<n<100K"]
    assert header["configs"] == [{"config_name": "default",
                                  "data_files": [{"split": "train", "path": "data/census.parquet"}]},
                                 {"config_name": "hub",
                                  "data_files": [{"split": "train", "path": "data/hub.parquet"}]}]


def test_card_has_no_placeholders_and_numbers_from_state(tmp_path):
    summary = export_hf.export(DATA, tmp_path / "hf")
    card = Path(summary["card"]).read_text(encoding="utf-8")
    state = json.loads((DATA / "state.json").read_text(encoding="utf-8"))
    parity = json.loads((DATA / "merge_key_parity.json").read_text(encoding="utf-8"))
    assert "{{" not in card and "}}" not in card and "None" not in card
    est = state["hub_estimate"]["readable_with_stats_and_usable_task"]
    assert f"{est['pct']:.1f} % | {est['ci95'][0]:.1f}–{est['ci95'][1]:.1f} %" in card
    assert f"{state['listing']['listed']:,}" in card
    assert f"{parity['pairs_agree']:,} of {parity['pairs_checked']:,} pairs" in card
    assert "as declared by the dataset authors" in card
    assert "## Limitations" in card and "## Columns" in card and "## Coverage" in card


def test_card_says_not_measured_yet_when_sources_are_missing(tmp_path):
    data = _data_dir(tmp_path, RECORDS, with_state=False)
    summary = export_hf.export(data, tmp_path / "hf")
    card = Path(summary["card"]).read_text(encoding="utf-8")
    assert "not measured yet" in card
    assert "{{" not in card and "None" not in card
    assert "No record has agent labels in this export" in card
    parse_front_matter(card)


def test_column_dictionary_lists_every_column_with_fill_counts():
    table = export_hf.to_table(RECORDS)
    text = export_hf.columns_markdown(table)
    for column in export_hf.COLUMNS:
        assert f"| `{column.name}` |" in text
    assert "| `task_status` | string | agent label | 0 |" in text
    assert "| `fps` | double | code | 2 |" in text


@pytest.mark.parametrize(("n", "label"), [(0, "n<1K"), (999, "n<1K"), (1_000, "1K<n<10K"), (4_000, "1K<n<10K"),
                                          (10_000, "10K<n<100K")])
def test_size_category(n, label):
    assert export_hf.size_category(n) == label


def test_cli_registers_export_hf(tmp_path):
    args = build_parser().parse_args(["export-hf", "--data-dir", str(DATA), "--out", str(tmp_path / "hf")])
    assert args.func(args) == 0
    assert (tmp_path / "hf" / "data" / "census.parquet").is_file()
    assert (tmp_path / "hf" / "README.md").is_file()


def test_audit_numbers_come_from_the_audit_file():
    audit = {"fields": {"task_label": {"raw_agreement": 0.9, "ci95": [0.8, 0.95]}},
             "n_answered": 50, "n_sampled": 60, "seed": 7, "date": "2026-12-21"}
    note = export_hf.audit_note(audit)
    assert "Task label correct: 90.0 % (Wilson 95 % CI 80.0–95.0 %)" in note
    assert "Camera roles correct: not measured yet" in note
    assert "50 answered of 60, seed 7, 2026-12-21" in note
    assert export_hf.audit_note(None) == "Label accuracy against a human: not measured."


# --------------------------------------------------------------------------- whole-Hub config

HUB_ROWS = [
    {"repo_id": "z/one", "revision": "abc", "loads_meta": True, "error": None, "codebase_version": "v3.0",
     "robot_type": "so_follower", "fps": 30, "total_episodes": 5, "total_frames": 500,
     "cameras": {"observation.images.front": [480, 640, 3]}, "state_dim": 6, "action_dim": 6,
     "features_merge_key": "k1", "feature_hashes": {"action": "h1"}, "m": False, "kc": "k1", "kn": "k1",
     "downloads": 7, "license": "mit", "last_modified": "2026-12-01T00:00:00Z"},
    {"repo_id": "y/gated", "revision": None, "loads_meta": False, "error": "gated", "codebase_version": None,
     "robot_type": None, "fps": None, "total_episodes": None, "total_frames": None, "cameras": None,
     "state_dim": None, "action_dim": None, "features_merge_key": None, "feature_hashes": None, "m": None,
     "kc": None, "kn": None, "downloads": 0, "license": None, "last_modified": None},
]


def test_hub_config_holds_every_scan_row_without_internal_keys(tmp_path):
    from robocensus import hubscan
    data = _data_dir(tmp_path, RECORDS)
    hubscan.write_rows(data / "hub" / "hub-facts.jsonl.gz", HUB_ROWS)
    summary = export_hf.export(data, tmp_path / "hf")
    table = pq.read_table(tmp_path / "hf" / "data" / "hub.parquet")
    assert summary["hub_rows"] == table.num_rows == 2
    assert not {"m", "kc", "kn"} & set(table.column_names)
    rows = {r["repo_id"]: r for r in table.to_pylist()}
    assert json.loads(rows["z/one"]["cameras"]) == {"observation.images.front": [480, 640, 3]}
    assert rows["z/one"]["fps"] == 30.0 and rows["y/gated"]["error"] == "gated"
    card = Path(summary["card"]).read_text(encoding="utf-8")
    header = parse_front_matter(card)
    assert [c["config_name"] for c in header["configs"]] == ["default", "hub"]
    assert "2 rows" in card and "data/hub.parquet" in card


def test_no_hub_file_means_one_config(tmp_path):
    summary = export_hf.export(_data_dir(tmp_path, RECORDS), tmp_path / "hf")
    assert summary["hub_rows"] is None
    assert not (tmp_path / "hf" / "data" / "hub.parquet").exists()
    header = parse_front_matter(Path(summary["card"]).read_text(encoding="utf-8"))
    assert [c["config_name"] for c in header["configs"]] == ["default"]


def test_card_names_no_human_audit_and_labels_agent_audits_not_human(tmp_path):
    summary = export_hf.export(DATA, tmp_path / "hf")
    card = Path(summary["card"]).read_text(encoding="utf-8")
    if not (DATA / "audit" / "audit.json").is_file():
        assert "No human audit was done, so label accuracy is not measured." in card
        assert "the audit above says how often" not in card
    if (DATA / "audit-agent" / "compare.json").is_file():
        assert "Two agent audits (not human)" in card
    if not (DATA / "audit" / "audit.json").is_file():
        assert "audited" not in card.lower()


def test_empty_columns_note_counts_unread_rows():
    note = export_hf.empty_columns_note(export_hf.to_table(RECORDS))
    assert note.startswith("Facts are null for the 1 row whose `meta/info.json` could not be read")
    assert "No value in any row" in note  # downloads, likes, ... are null in every fixture row
