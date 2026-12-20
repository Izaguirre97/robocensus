"""Ask: filter (LLM or keywords), deterministic filter + ranking, restricted re-rank, timing. No network."""
from __future__ import annotations

import json

import pytest
from conftest import FakeEndpoint

from robocensus.ask import AskFilter, apply_rerank, ask, coerce_filter, format_result, keyword_filter, select
from robocensus.cli import main
from robocensus.llm import LlmClient

ROWS = [
    {"repo_id": "fake/so101-a", "loads_meta": True, "robot_type": "so101_follower", "embodiment": "so101",
     "task_status": "usable", "task_canonical": "pick red cube place in bowl", "skill": "pick_place",
     "objects": ["red cube", "bowl"], "camera_roles": {"w": "wrist", "f": "scene"}, "total_episodes": 50,
     "downloads": 10, "license_declared": "apache-2.0"},
    {"repo_id": "fake/so101-b", "loads_meta": True, "robot_type": "so101_follower", "embodiment": "so101",
     "task_status": "usable", "task_canonical": "pick pen place in cup", "skill": "pick_place",
     "objects": ["pen", "cup"], "camera_roles": {"w": "wrist", "p": "scene"}, "total_episodes": 80,
     "downloads": 3, "license_declared": "cc-by-nc-4.0"},
    {"repo_id": "fake/so101-up", "loads_meta": True, "robot_type": "so101_follower", "embodiment": "so101",
     "task_status": "uninformative", "task_canonical": None, "skill": "other", "objects": [],
     "camera_roles": {"l": "scene"}, "total_episodes": 500, "downloads": 900, "license_declared": "mit"},
    {"repo_id": "fake/koch-fold", "loads_meta": True, "robot_type": "koch", "embodiment": "koch",
     "task_status": "usable", "task_canonical": "fold the towel", "skill": "fold", "objects": ["towel"],
     "camera_roles": {"g": "wrist", "t": "scene"}, "total_episodes": 120, "downloads": 50,
     "license_declared": "mit"},
    {"repo_id": "fake/broken", "loads_meta": False, "robot_type": "so101_follower", "embodiment": "so101",
     "task_status": "usable", "task_canonical": "pick cube", "skill": "pick_place", "objects": ["cube"],
     "camera_roles": {}, "total_episodes": 999, "downloads": 999, "license_declared": "mit"},
]


def ids(rows):
    return [r["repo_id"] for r in rows]


def test_keyword_filter_parses_offline():
    f = keyword_filter("SO-101, wrist + front camera, pick small objects, commercial license, 40 episodes", ROWS)
    assert f.robot_types == ("so101",) and f.skills == ("pick_place",)
    assert set(f.camera_roles_required) == {"wrist", "scene"}
    assert f.license_required == "commercial" and f.min_episodes == 40 and f.task_status == "usable"


def test_select_filters_and_ranks_deterministically():
    f = AskFilter(robot_types=("so101",), skills=("pick_place",))
    assert ids(select(ROWS, f)) == ["fake/so101-b", "fake/so101-a"]  # more episodes first; broken excluded
    assert ids(select(ROWS, AskFilter(robot_types=("so101",), license_required="commercial"))) == ["fake/so101-a"]
    # usable tasks rank above an uninformative one even with 500 episodes
    assert ids(select(ROWS, AskFilter(robot_types=("so101",), task_status="any")))[-1] == "fake/so101-up"
    assert ids(select(ROWS, AskFilter(objects=("towel",)))) == ["fake/koch-fold"]
    assert "fake/broken" not in ids(select(ROWS, AskFilter(task_status="any")))


def test_coerce_filter_drops_out_of_vocabulary():
    f, dropped = coerce_filter({"robot_types": ["SO-101"], "skills": ["pick_place", "juggle"],
                                "camera_roles_required": ["wrist", "thermal"], "min_episodes": -3,
                                "license_required": "gpl", "task_status": "weird"})
    assert f.robot_types == ("so101",) and f.skills == ("pick_place",) and f.camera_roles_required == ("wrist",)
    assert f.min_episodes is None and f.license_required is None and f.task_status == "usable"
    assert set(dropped) == {"skill:juggle", "camera_role:thermal", "min_episodes", "license:gpl",
                            "task_status:weird"}


def test_rerank_cannot_add_datasets():
    cands = [{"repo_id": "a/1"}, {"repo_id": "a/2"}, {"repo_id": "a/3"}]
    order, reasons = apply_rerank(cands, {"ranking": [{"repo_id": "x/invented", "reason": "!"},
                                                      {"repo_id": "a/3", "reason": "best\nmatch"}]})
    assert order == ["a/3", "a/1", "a/2"] and reasons == {"a/3": "best match"}


def test_ask_offline_uses_keywords():
    res = ask("so101 pick objects", ROWS, None)
    assert res.filter_source == "keywords" and res.calls == []
    assert ids(res.results) == ["fake/so101-b", "fake/so101-a"]
    assert "end-to-end" in format_result(res)


def test_ask_with_llm_two_calls_max(tmp_path):
    def answer(body):
        if "rank candidate" in body["messages"][0]["content"]:
            return 200, json.dumps({"ranking": [{"repo_id": "fake/so101-a", "reason": "same robot, bowl"}]}), {}
        return 200, json.dumps({"robot_types": ["so101"], "skills": ["pick_place"], "objects": [],
                                "min_episodes": None, "camera_roles_required": ["wrist"],
                                "license_required": None, "task_status": "usable"}), {}

    ep = FakeEndpoint(answer)
    client = LlmClient(mode="live", cassette_dir=tmp_path, transport=ep.transport, env={}, max_calls=2)
    res = ask("so101 with wrist cam picking things", ROWS, client, rerank=True)
    assert len(ep.requests) == 2 and res.filter_source == "llm"
    assert ids(res.results) == ["fake/so101-a", "fake/so101-b"]
    assert res.reasons["fake/so101-a"] == "same robot, bowl"
    out = format_result(res)
    assert "served=fake-served-model" in out and "tok/s=" in out


def test_ask_falls_back_when_llm_fails(tmp_path):
    client = LlmClient(mode="replay", cassette_dir=tmp_path)  # no cassettes
    res = ask("koch fold", ROWS, client)
    assert res.filter_source == "keywords" and ids(res.results) == ["fake/koch-fold"] and res.notes


@pytest.mark.parametrize("mode", ["off", "agent"])
def test_cli_ask_without_llm(tmp_path, capsys, mode):
    d = tmp_path / "data"
    d.mkdir()
    (d / "census.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    assert main(["ask", "koch towel", "--data-dir", str(d), "--llm", mode, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["repo_id"] for r in out["results"]] == ["fake/koch-fold"] and out["llm_calls"] == []


def test_cli_ask_defaults_to_off(tmp_path, capsys):
    d = tmp_path / "data"
    d.mkdir()
    (d / "census.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    assert main(["ask", "so101 pick", "--data-dir", str(d)]) == 0
    assert "Filter (keywords)" in capsys.readouterr().out


def test_robot_names_match_whole_words_only():
    from robocensus.ask import keyword_filter
    rows = [{"repo_id": "a/b", "embodiment": "arm", "robot_type": None},
            {"repo_id": "c/d", "embodiment": "so101", "robot_type": "so101_follower"}]
    assert "arm" not in keyword_filter("data from a farm", rows).robot_types
    assert "so101" in keyword_filter("SO-101 pick data", rows).robot_types
