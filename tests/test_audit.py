"""Tests for robocensus.audit: seeded sample, HTML sheet, agreement scores."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from robocensus import audit

FIXTURES = Path(__file__).parent / "fixtures"


def _synthetic(n_usable: int, n_uninf: int, n_multi: int = 0) -> list[dict]:
    rows = []
    for status, count in (("usable", n_usable), ("uninformative", n_uninf), ("multi", n_multi)):
        for i in range(count):
            rows.append({
                "repo_id": f"user/{status}_{i:03d}",
                "loads_meta": True,
                "robot_type": "so101",
                "cameras": {"observation.images.wrist": [480, 640, 3]},
                "tasks": ["pick the cube"] if status != "uninformative" else ["test"],
                "card_excerpt": "",
                "task_canonical": "pick cube" if status != "uninformative" else None,
                "task_status": status,
                "camera_roles": {"observation.images.wrist": "wrist"},
            })
    return rows


# --- sample -----------------------------------------------------------------

def test_sample_is_deterministic_for_a_seed():
    rows = _synthetic(150, 50)
    a = audit.sample(rows, n=60, seed=20261220)
    b = audit.sample(list(reversed(rows)), n=60, seed=20261220)
    assert a == b
    assert len(a) == 60
    assert len(set(a)) == 60


def test_sample_changes_with_seed():
    rows = _synthetic(150, 50)
    assert audit.sample(rows, n=60, seed=1) != audit.sample(rows, n=60, seed=2)


def test_sample_is_stratified_and_keeps_rare_strata():
    rows = _synthetic(190, 6, 4)
    picked = set(audit.sample(rows, n=60, seed=20261220))
    by_status = {s: sum(1 for r in rows if r["repo_id"] in picked and r["task_status"] == s)
                 for s in ("usable", "uninformative", "multi")}
    assert by_status["uninformative"] >= 5
    assert by_status["multi"] >= 4
    assert by_status["usable"] >= 30


def test_sample_skips_rows_without_llm_record_and_caps_at_population():
    rows = [json.loads(line) for line in (FIXTURES / "census.jsonl").read_text().splitlines()]
    picked = audit.sample(rows, n=60, seed=20261220)
    assert "frank/broken" not in picked
    assert len(picked) == 7


def test_sample_rejects_bad_n():
    with pytest.raises(ValueError):
        audit.sample(_synthetic(5, 5), n=0, seed=1)


# --- kappa and Wilson ---------------------------------------------------------

def test_cohen_kappa_textbook_table():
    # 2x2 table: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> po=0.7, pe=0.5, kappa=0.4
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert audit.raw_agreement(a, b) == pytest.approx(0.7)
    assert audit.cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_perfect_and_chance():
    assert audit.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    # agreement exactly at chance -> 0
    assert audit.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)


def test_cohen_kappa_three_categories():
    # 3x3 example: po = 0.7, pe = 0.34 -> kappa = 0.5454...
    a = ["x"] * 4 + ["y"] * 3 + ["z"] * 3
    b = ["x", "x", "x", "y", "y", "y", "x", "z", "z", "y"]
    po = audit.raw_agreement(a, b)
    assert po == pytest.approx(0.7)
    pe = (0.4 * 0.4) + (0.3 * 0.4) + (0.3 * 0.2)
    assert audit.cohen_kappa(a, b) == pytest.approx((po - pe) / (1 - pe))
    assert audit.cohen_kappa(a, b) == pytest.approx(0.5455, abs=1e-4)


def test_wilson_interval_known_values():
    lo, hi = audit.wilson_ci(45, 50)
    assert lo == pytest.approx(0.7864, abs=1e-3)
    assert hi == pytest.approx(0.9565, abs=1e-3)
    lo, hi = audit.wilson_ci(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    assert audit.wilson_ci(0, 0) is None


# --- sheet ------------------------------------------------------------------

def test_sheet_contains_every_item_escaped_and_self_contained(tmp_path):
    rows = [json.loads(line) for line in (FIXTURES / "census.jsonl").read_text().splitlines()]
    ids = audit.sample(rows, n=60, seed=20261220)
    html = audit.render_sheet(rows, ids, seed=20261220)
    assert html.startswith("<!DOCTYPE html>")
    for repo_id in ids:
        assert f'data-repo="{repo_id}"' in html
        assert f"https://huggingface.co/datasets/{repo_id}" in html
    assert html.count('class="card"') == len(ids)
    # untrusted strings are escaped (no raw script from a task string)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    # self-contained: no external scripts, styles or fonts
    assert not re.search(r'<(script|link)[^>]+(src|href)="https?://', html)
    # both questions, three answers each, bilingual instructions, download, storage, progress
    assert "Is the task label right?" in html and "Are the camera roles right?" in html
    assert "Can&#x27;t tell" in html or "Can't tell" in html
    assert "Instrucciones" in html and "Instructions" in html
    assert "localStorage" in html and "audit_answers.json" in html
    assert 'role="progressbar"' in html
    assert '<meta name="viewport"' in html


def test_sheet_embedded_data_cannot_break_out_of_script(tmp_path):
    rows = _synthetic(2, 1)
    rows[0]["card_excerpt"] = "</script><script>alert(2)</script>"
    ids = [r["repo_id"] for r in rows]
    html = audit.render_sheet(rows, ids, seed=1)
    assert "</script><script>alert(2)" not in html


def test_write_sheet_creates_files(tmp_path):
    out = audit.write_sheet(FIXTURES / "census.jsonl", tmp_path, n=60, seed=20261220)
    assert out == tmp_path / "sheet.html"
    meta = json.loads((tmp_path / "sample.json").read_text())
    assert meta["seed"] == 20261220 and meta["n"] == 7 and len(meta["items"]) == 7
    assert meta["items"][0]["repo_id"] in out.read_text()


# --- score ------------------------------------------------------------------

def _answers(sample_meta: dict, verdicts: list[tuple[str, str, str | None]]) -> dict:
    items = sample_meta["items"]
    return {
        "schema": "robocensus.audit_answers/v1",
        "seed": sample_meta["seed"],
        "sample_id": sample_meta["sample_id"],
        "answers": [
            {"repo_id": it["repo_id"], "task": t, "cameras": c, "text_informative": inf, "note": ""}
            for it, (t, c, inf) in zip(items, verdicts)
        ],
    }


def test_score_reports_agreement_ci_and_kappa(tmp_path):
    audit.write_sheet(FIXTURES / "census.jsonl", tmp_path, n=60, seed=20261220)
    meta = json.loads((tmp_path / "sample.json").read_text())
    verdicts = [("correct", "correct", None)] * 5 + [("wrong", "wrong", "yes"), ("cant_tell", None, None)]
    answers = _answers(meta, verdicts)
    result = audit.score(meta, answers, date="2026-12-20")
    task = result["fields"]["task_label"]
    assert task["n_decided"] == 6 and task["correct"] == 5 and task["cant_tell"] == 1
    assert task["raw_agreement"] == pytest.approx(5 / 6)
    lo, hi = task["ci95"]
    assert lo < 5 / 6 < hi
    cams = result["fields"]["camera_roles"]
    assert cams["unanswered"] == 1 and cams["n_decided"] == 6
    assert cams["kappa"]["applicable"] is False and cams["kappa"]["reason"]
    status = result["fields"]["task_status"]
    assert "kappa" in status
    assert status["kappa"]["n"] == 6
    assert status["kappa"]["unstable"] is True  # n < 20
    assert result["auditor"] == "human (builder)"
    assert result["seed"] == 20261220 and result["n_sampled"] == 7
    assert result["date"] == "2026-12-20"


def test_score_task_status_kappa_derivation():
    # LLM says usable for all but one; human: correct -> same; wrong+not informative -> uninformative
    meta = {"seed": 1, "sample_id": "x", "items": [
        {"repo_id": f"r/{i}", "task_status": "usable" if i < 6 else "uninformative"} for i in range(8)]}
    verdicts = [("correct", "correct", None)] * 4 + [("wrong", "correct", "no")] * 2 + \
        [("correct", "correct", None), ("wrong", "correct", "yes")]
    res = audit.score(meta, _answers(meta, verdicts), date="2026-12-20")
    k = res["fields"]["task_status"]["kappa"]
    llm = ["informative"] * 6 + ["uninformative"] * 2
    human = ["informative"] * 4 + ["uninformative"] * 2 + ["uninformative", "informative"]
    assert k["value"] == pytest.approx(audit.cohen_kappa(llm, human), abs=1e-4)
    assert k["applicable"] is True


def test_score_rejects_mismatched_answers():
    meta = {"seed": 1, "sample_id": "abc", "items": [{"repo_id": "r/1", "task_status": "usable"}]}
    bad = {"schema": "robocensus.audit_answers/v1", "seed": 1, "sample_id": "other",
           "answers": [{"repo_id": "r/1", "task": "correct", "cameras": "correct"}]}
    with pytest.raises(ValueError, match="sample"):
        audit.score(meta, bad, date="2026-12-20")
    bad2 = dict(bad, sample_id="abc", answers=[{"repo_id": "r/1", "task": "maybe", "cameras": None}])
    with pytest.raises(ValueError, match="task"):
        audit.score(meta, bad2, date="2026-12-20")


def test_write_score_outputs_json_and_markdown(tmp_path):
    audit.write_sheet(FIXTURES / "census.jsonl", tmp_path, n=60, seed=20261220)
    meta = json.loads((tmp_path / "sample.json").read_text())
    ans_path = tmp_path / "audit_answers.json"
    ans_path.write_text(json.dumps(_answers(meta, [("correct", "correct", None)] * 7)))
    out = audit.write_score(tmp_path / "sample.json", ans_path, tmp_path)
    data = json.loads(out.read_text())
    assert data["fields"]["task_label"]["raw_agreement"] == 1.0
    md = (tmp_path / "audit.md").read_text()
    assert "Seed" in md and "20261220" in md and "human (builder)" in md
    assert not math.isnan(data["fields"]["task_label"]["ci95"][0])


def test_score_counts_undecided_status_items():
    # "wrong" on an informative label with no follow-up answer cannot be scored: it is counted, not hidden
    meta = {"seed": 1, "sample_id": "x", "items": [
        {"repo_id": f"r/{i}", "task_status": "usable"} for i in range(4)]}
    verdicts = [("correct", "correct", None)] * 3 + [("wrong", "correct", None)]
    res = audit.score(meta, _answers(meta, verdicts), date="2026-12-20")
    assert res["fields"]["task_status"]["excluded_undecided"] == 1
    assert res["fields"]["task_status"]["n"] == 3


def test_sheet_does_not_expand_placeholders_in_hub_text():
    rows = _synthetic(2, 1)
    rows[0]["card_excerpt"] = "{{META_JSON}} {{CARDS}}"
    ids = [r["repo_id"] for r in rows]
    html = audit.render_sheet(rows, ids, seed=1)
    assert html.count('id="meta"') == 1
    assert "{{META_JSON}} {{CARDS}}" in html


def test_sheet_requires_follow_up_when_task_is_wrong():
    rows = _synthetic(2, 1)
    html = audit.render_sheet(rows, [r["repo_id"] for r in rows], seed=1)
    assert 'e.task !== "wrong" || e.text_informative' in html


def test_score_keeps_the_auditor_named_in_the_answers_file():
    from robocensus import audit

    meta = {"seed": 1, "sample_id": "s", "items": [{"repo_id": "a/b", "task_status": "usable"}]}
    base = {"schema": audit.ANSWERS_SCHEMA, "seed": 1, "sample_id": "s",
            "answers": [{"repo_id": "a/b", "task": "correct", "cameras": "correct"}]}
    agent = audit.score(meta, {**base, "auditor": "agent (not a human)"}, date="2026-12-20")
    assert agent["auditor"] == "agent (not a human)" and agent["human_auditor"] is False
    human = audit.score(meta, base, date="2026-12-20")
    assert human["auditor"] == audit.AUDITOR and human["human_auditor"] is True


def test_markdown_title_names_the_auditor_kind():
    meta = {"seed": 1, "sample_id": "x", "items": [{"repo_id": "r/0", "task_status": "usable"}]}
    answers = _answers(meta, [("correct", "correct", None)])
    agent = audit.score(meta, {**answers, "auditor": "agent (not a human)"}, date="2026-12-20")
    assert audit.render_markdown(agent).startswith("# RoboCensus agent audit (not human)")
    human = audit.score(meta, answers, date="2026-12-20")
    assert human["human_auditor"] and audit.render_markdown(human).startswith("# RoboCensus human audit")


def test_agent_audit_file_on_disk_is_titled_agent_audit():
    from pathlib import Path
    md = Path(__file__).parents[1] / "data" / "audit-agent" / "audit.md"
    assert md.read_text(encoding="utf-8").startswith("# RoboCensus agent audit (not human)")


def _answer_file(meta: dict, verdicts: list, auditor: str) -> dict:
    return {**_answers(meta, verdicts), "auditor": auditor}


def test_compare_two_auditors_per_field():
    meta = {"seed": 1, "sample_id": "x", "items": [{"repo_id": f"r/{i}", "task_status": "usable"} for i in range(4)]}
    a = _answer_file(meta, [("correct", "correct", None), ("wrong", "correct", "yes"),
                            ("wrong", "wrong", "no"), ("correct", "correct", None)], "agent 1")
    b = _answer_file(meta, [("correct", "correct", None), ("correct", "correct", None),
                            ("wrong", "correct", "no"), ("cant_tell", "correct", None)], "agent 2")
    res = audit.compare(meta, a, b)
    assert res["auditors"] == ["agent 1", "agent 2"]
    assert res["fields"]["task_label"]["same"] == 2 and res["fields"]["task_label"]["n"] == 4
    assert res["fields"]["camera_roles"]["same"] == 3
    assert res["fields"]["task_label"]["disagreements"][0] == {
        "repo_id": "r/1", "a": "wrong", "b": "correct"}
    assert isinstance(res["fields"]["task_label"]["kappa"], float)


def test_compare_rejects_answers_for_another_sample():
    meta = {"seed": 1, "sample_id": "x", "items": [{"repo_id": "r/0", "task_status": "usable"}]}
    a = _answer_file(meta, [("correct", "correct", None)], "agent 1")
    with pytest.raises(ValueError):
        audit.compare(meta, a, {**a, "sample_id": "other"})
