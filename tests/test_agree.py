import json

from robocensus.agree import categorical, compare, jaccard, render_text, run


def rec(status, skill="pick_place", canonical="pick red cube", roles=None):
    return {"task_status": status, "skill": skill, "task_canonical": canonical,
            "camera_roles": roles or {"observation.images.wrist": "wrist"}}


def test_categorical_kappa_and_single_category():
    out = categorical(["a", "a", "b", "b"], ["a", "a", "b", "a"])
    assert out["raw_agreement"] == 0.75 and out["kappa"] == 0.5 and out["n"] == 4
    assert categorical(["a", "a"], ["a", "a"])["kappa"] is None
    assert categorical([], [])["raw_agreement"] is None


def test_compare_counts_only_datasets_in_both_runs():
    a = {"x/1": rec("usable"), "x/2": rec("uninformative", "other", None), "x/3": rec("multi")}
    b = {"x/1": rec("usable", canonical="pick the red cube"), "x/2": rec("usable"),
         "x/9": rec("usable")}
    res = compare(a, b, ["x/1", "x/2", "x/3"])
    assert res["n_sampled"] == 3 and res["n_compared"] == 2
    assert res["task_status"]["raw_agreement"] == 0.5
    assert res["skill_when_both_informative"]["n"] == 1
    assert res["task_canonical_similar"]["similar"] == 1
    assert res["camera_role_per_key"]["raw_agreement"] == 1.0


def test_jaccard():
    assert jaccard("pick red cube", "pick the red cube") == 0.75
    assert jaccard(None, "x") is None


def test_run_validates_second_run_and_writes_json(tmp_path):
    fact = {"repo_id": "x/1", "loads_meta": True, "robot_type": "so101_follower", "tasks": ["pick red cube"],
            "cameras": {"observation.images.wrist": {}}, "card_excerpt": ""}
    (tmp_path / "facts.jsonl").write_text(json.dumps(fact) + "\n", encoding="utf-8")
    (tmp_path / "records.jsonl").write_text(json.dumps({"repo_id": "x/1", **rec("usable")}) + "\n",
                                            encoding="utf-8")
    answers = tmp_path / "answers-r4"
    answers.mkdir()
    (answers / "batch-001.json").write_text(json.dumps({"batch_id": "batch-001", "records": [
        {"repo_id": "x/1", "task_canonical": "pick red cube", "task_status": "usable", "skill": "pick_place",
         "objects": ["cube"], "camera_roles": {"observation.images.wrist": "wrist"}, "embodiment": None,
         "flags": []}]}), encoding="utf-8")
    sample = tmp_path / "SAMPLE.json"
    sample.write_text(json.dumps({"seed": 7, "repo_ids": ["x/1"]}), encoding="utf-8")
    res = run(tmp_path, answers, sample, tmp_path / "out")
    assert res["n_compared"] == 1 and res["task_status"]["raw_agreement"] == 1.0
    assert json.loads((tmp_path / "out" / "agreement.json").read_text())["seed"] == 7
    assert "not correctness" in render_text(res)
