"""Agent path (no API key): export batch files for the Nexus agent, import its answers with validation."""
from __future__ import annotations

import json
import shutil

import pytest
from conftest import load_jsonl

from robocensus.cli import main
from robocensus.normalize import (
    AGENT_INSTRUCTIONS,
    ANSWER_SCHEMA,
    NOT_REPORTED,
    SYSTEM_PROMPT,
    export_batches,
    import_answers,
)


@pytest.fixture
def data(tmp_path, fake_facts_path):
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(fake_facts_path, d / "facts.jsonl")
    return d


def fake_answer(batch: dict, served_model=None, extra=None) -> dict:
    """Hand-written FAKE agent output (test only): labels + a hallucinated camera + a license."""
    recs = []
    for ds in batch["datasets"]:
        informative = any(len(t.split()) >= 2 for t in ds["tasks"])
        roles = {k: "wrist" if "wrist" in k or "gripper" in k else "scene" for k in ds["cameras"]}
        roles["observation.images.ghost"] = "scene"
        recs.append({"repo_id": ds["repo_id"], "task_status": "usable" if informative else "uninformative",
                     "task_canonical": ds["tasks"][0].lower() if informative else None, "skill": "pick_place",
                     "objects": ["cube"], "camera_roles": roles, "embodiment": "koch", "flags": [],
                     "license": "mit"})
    out = {"batch_id": batch["batch_id"], "records": recs + (extra or [])}
    if served_model is not None:
        out["served_model"] = served_model
    return out


def test_export_writes_batches_and_instructions(data):
    paths = export_batches(data / "facts.jsonl", data / "records.jsonl", data / "batches", batch_size=2)
    assert [p.name for p in paths] == ["batch-001.json", "batch-002.json"]  # 4 loadable datasets
    b1 = json.loads(paths[0].read_text())
    assert b1["batch_id"] == "batch-001" and b1["answer_path"] == "answers/batch-001.json"
    assert b1["instructions"] == SYSTEM_PROMPT and b1["answer_schema"] == ANSWER_SCHEMA
    assert len(b1["datasets"]) == 2
    assert set(b1["datasets"][0]) == {"repo_id", "robot_type", "cameras", "tasks", "card_excerpt",
                                      "license_declared"}
    md = (data / "batches" / "INSTRUCTIONS.md").read_text()
    assert md == AGENT_INSTRUCTIONS and NOT_REPORTED in md and "uninformative" in md
    assert "Do not write a script" in md


def test_export_skips_done_and_replaces_stale(data):
    (data / "batches").mkdir()
    (data / "batches" / "batch-009.json").write_text("{}")
    (data / "records.jsonl").write_text(json.dumps({"repo_id": "fake-alice/so101-pick-cube"}) + "\n")
    paths = export_batches(data / "facts.jsonl", data / "records.jsonl", data / "batches")
    assert [p.name for p in paths] == ["batch-001.json"]
    ids = [d["repo_id"] for d in json.loads(paths[0].read_text())["datasets"]]
    assert "fake-alice/so101-pick-cube" not in ids and len(ids) == 3


def test_import_validates_like_the_api_path(data):
    paths = export_batches(data / "facts.jsonl", data / "records.jsonl", data / "batches", batch_size=2)
    (data / "answers").mkdir()
    b1, b2 = (json.loads(p.read_text()) for p in paths)
    (data / "answers" / "batch-001.json").write_text(json.dumps(fake_answer(b1, "fake-model-x")))
    (data / "answers" / "batch-002.json").write_text(json.dumps(fake_answer(b2)))
    res = import_answers(data / "facts.jsonl", data / "records.jsonl", data / "answers",
                         batches_dir=data / "batches", calls_log=data / "llm_calls.jsonl")
    assert res.written == 4 and res.foreign == 0 and res.unreadable == []
    assert res.served_models == {"fake-model-x": 2, NOT_REPORTED: 2}
    rows = {r["repo_id"]: r for r in load_jsonl(data / "records.jsonl")}
    assert list(rows) == sorted(rows)
    for r in rows.values():
        assert "license" in r["rejected_fields"]
        assert "observation.images.ghost" not in r["camera_roles"]
    so101 = rows["fake-alice/so101-pick-cube"]
    assert so101["embodiment"] == "so101" and "embodiment" in so101["rejected_fields"]
    up = rows["fake-bob/so101-up"]
    assert up["task_status"] == "uninformative" and up["task_canonical"] is None


def test_import_drops_foreign_and_survives_bad_files(data):
    paths = export_batches(data / "facts.jsonl", data / "records.jsonl", data / "batches", batch_size=2)
    (data / "answers").mkdir()
    b1 = json.loads(paths[0].read_text())
    other_batch_id = json.loads(paths[1].read_text())["datasets"][0]["repo_id"]
    extra = [{"repo_id": "invented/dataset", "task_status": "usable", "task_canonical": "x y"},
             {"repo_id": other_batch_id, "task_status": "uninformative", "task_canonical": None}]
    (data / "answers" / "batch-001.json").write_text(json.dumps(fake_answer(b1, "m", extra)))
    (data / "answers" / "batch-002.json").write_text("not json {")
    res = import_answers(data / "facts.jsonl", data / "records.jsonl", data / "answers",
                         batches_dir=data / "batches")
    assert res.written == 2 and res.foreign == 2 and res.unreadable == ["batch-002.json"]
    again = import_answers(data / "facts.jsonl", data / "records.jsonl", data / "answers",
                           batches_dir=data / "batches")
    assert again.written == 0 and again.already_done == 2


def test_cli_roundtrip_and_index_agent_mode(data, capsys):
    assert main(["normalize", "export-batches", "--data-dir", str(data)]) == 0
    batch = json.loads((data / "batches" / "batch-001.json").read_text())
    (data / "answers" / "batch-001.json").write_text(json.dumps(fake_answer(batch, "fake-model-y")))
    assert main(["normalize", "import-answers", "--data-dir", str(data)]) == 0
    assert main(["index", "--data-dir", str(data), "--llm", "agent"]) == 0
    stats = json.loads((data / "index_stats.json").read_text())
    assert stats["normalized"] == 4 and stats["served_models_records"] == {"fake-model-y": 4}
    assert stats["llm"]["agent_answer_files"] == 1 and stats["llm"]["calls"] == 0
    assert "4 records written" in capsys.readouterr().out


def test_export_priority_orders_batches(tmp_path):
    import json

    from robocensus.normalize import export_batches

    facts = tmp_path / "facts.jsonl"
    rows = [{"repo_id": f"o/d{i}", "loads_meta": True, "cameras": {}, "tasks": ["pick cube"], "robot_type": None,
             "card_excerpt": "", "license_declared": None} for i in range(5)]
    facts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    paths = export_batches(facts, tmp_path / "records.jsonl", tmp_path / "batches", batch_size=2,
                           priority=["o/d4", "o/d2"])
    first = json.loads(paths[0].read_text(encoding="utf-8"))
    assert [d["repo_id"] for d in first["datasets"]] == ["o/d4", "o/d2"]
    assert len(paths) == 3


def test_export_append_keeps_existing_batches_and_numbers_after_them(tmp_path):
    import json as _json

    from robocensus.normalize import export_batches
    facts = tmp_path / "facts.jsonl"
    rows = [{"repo_id": f"u/d{i:02d}", "loads_meta": True, "tasks": ["pick the cube"], "cameras": {}}
            for i in range(25)]
    facts.write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    records = tmp_path / "records.jsonl"
    batches = tmp_path / "batches"
    first = export_batches(facts, records, batches, batch_size=10, limit=20)
    assert [p.name for p in first] == ["batch-001.json", "batch-002.json"]
    added = export_batches(facts, records, batches, batch_size=10, append=True)
    assert [p.name for p in added] == ["batch-003.json"]
    assert (batches / "batch-001.json").exists()
    ids = [d["repo_id"] for d in _json.loads(added[0].read_text())["datasets"]]
    assert ids == [f"u/d{i:02d}" for i in range(20, 25)]
