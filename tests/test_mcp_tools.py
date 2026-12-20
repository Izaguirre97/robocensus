"""Tests for robocensus.mcp_tools and robocensus.mcp_server: pure tools on small fixtures, no network, no SDK calls.

The one server test runs in process against the installed FastMCP (the [mcp] extra is part of dev).
"""
from __future__ import annotations

import asyncio
import copy
import gzip
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from test_fit import ACT_DATA, SIM_DATA, ds_row, model_row, write_data

from robocensus import cli, harvest, mcp_server, mcp_tools, partners

FIXTURES = Path(__file__).parent / "fixtures"
INFO_V3 = json.loads((FIXTURES / "info_v3.json").read_text())
PARITY = {"pairs_checked": 3160, "pairs_agree": 3160, "lerobot_version": "0.7.1"}
TOOLS = ("census_ask", "census_record", "census_partners", "census_mix", "census_state", "census_fix_plan",
         "census_robot", "census_diff", "census_drift", "census_fit", "census_models_for")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(self, request):
        raise AssertionError(f"real network call in a test: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


def _rec(repo_id: str, info: dict | None = None, **over) -> dict:
    parsed = harvest.parse_info(info or INFO_V3)
    parsed.pop("total_tasks", None)
    base = {"repo_id": repo_id, "loads_meta": True, "error": None, "downloads": None, **parsed,
            "task_status": "usable", "task_canonical": "pick red cube", "skill": "pick_place"}
    base.update(over)
    return base


def _data_dir(tmp_path: Path, records: list[dict]) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "census.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (data / "datasets.jsonl").write_text(
        json.dumps({"repo_id": "bob/partner", "downloads": 40}) + "\n", encoding="utf-8")
    (data / "merge_key_parity.json").write_text(json.dumps(PARITY), encoding="utf-8")
    return data


@pytest.fixture
def partner_data(tmp_path: Path) -> Path:
    top_cam = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]}
    info = copy.deepcopy(INFO_V3)
    info["features"]["observation.images.top"] = top_cam
    return _data_dir(tmp_path, [
        _rec("alice/target"),
        _rec("bob/partner", total_episodes=20),
        _rec("carol/other_cam", info),
        _rec("dave/old_v21", codebase_version="v2.1"),
        _rec("erin/broken", loads_meta=False, features_merge_key=None, error="404"),
    ])


def _assert_json_serializable(value) -> None:
    json.dumps(value)


# --------------------------------------------------------------------------- census_ask


def test_census_ask_returns_ranked_results_offline(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "census.jsonl").write_text((FIXTURES / "census.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    res = mcp_tools.census_ask("so101 pick", top=2, data_dir=data)
    assert "error" not in res
    assert res["filter_source"] == "keywords" and res["llm_calls"] == []
    assert len(res["results"]) <= 2 and res["n_matches"] >= len(res["results"])
    assert all("repo_id" in r for r in res["results"])
    _assert_json_serializable(res)


@pytest.mark.parametrize("kwargs", [
    {"question": ""}, {"question": "   "}, {"question": "so101", "top": 0},
    {"question": "so101", "top": 51}, {"question": "so101", "top": True}, {"question": "so101", "top": "5"},
])
def test_census_ask_validates_inputs(tmp_path, kwargs):
    res = mcp_tools.census_ask(data_dir=tmp_path, **kwargs)
    assert isinstance(res, dict) and "error" in res


# --------------------------------------------------------------------------- census_record


def test_census_record_returns_record_or_clear_error(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "census.jsonl").write_text((FIXTURES / "census.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    rec = mcp_tools.census_record("alice/so101_pick_cube", data_dir=data)
    assert rec["repo_id"] == "alice/so101_pick_cube" and rec["robot_type"] == "so101"
    assert mcp_tools.census_record("ALICE/so101_pick_cube", data_dir=data)["repo_id"] == "alice/so101_pick_cube"
    missing = mcp_tools.census_record("nobody/nothing", data_dir=data)
    assert "error" in missing and "nobody/nothing" in missing["error"]
    assert "error" in mcp_tools.census_record("not-a-repo-id", data_dir=data)


# --------------------------------------------------------------------------- census_partners


def test_census_partners_offline_lists_partners_and_recipe(partner_data):
    res = mcp_tools.census_partners("alice/target", offline=True, data_dir=partner_data)
    assert "error" not in res
    assert [p["repo_id"] for p in res["partners"]] == ["bob/partner"]
    assert res["target"]["source"] == "census"
    assert res["recipe"] is not None and res["recipe"]["steps"]
    assert res["totals"]["partners"] == 1
    _assert_json_serializable(res)


def test_census_partners_reads_gzipped_listing(partner_data):
    plain = partner_data / "datasets.jsonl"
    packed = partner_data / "datasets.jsonl.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))
    plain.unlink()
    mcp_tools._downloads_cached.cache_clear()
    res = mcp_tools.census_partners("alice/target", offline=True, data_dir=partner_data)
    assert "error" not in res and res["partners"][0]["downloads"] == 40


def test_census_partners_errors_offline_and_invalid(partner_data):
    unknown = mcp_tools.census_partners("nobody/nothing", offline=True, data_dir=partner_data)
    assert "error" in unknown and "nobody/nothing" in unknown["error"]
    assert "error" in mcp_tools.census_partners("bad", offline=True, data_dir=partner_data)


def test_census_partners_hub_fallback_only_when_online(partner_data, monkeypatch):
    calls: list[str] = []

    def fake_fetch(hub, repo_id):
        calls.append(repo_id)
        return _rec(repo_id, revision="abc123")

    monkeypatch.setattr(partners, "fetch_target", fake_fetch)
    res = mcp_tools.census_partners("nobody/new_repo", offline=False, data_dir=partner_data)
    assert calls == ["nobody/new_repo"]
    assert res["target"]["source"] == "hub" and res["target"]["repo_id"] == "nobody/new_repo"
    assert mcp_tools.census_partners("nobody/other_repo", offline=True, data_dir=partner_data).get("error")
    assert calls == ["nobody/new_repo"]


# --------------------------------------------------------------------------- census_mix


def test_census_mix_returns_plan(tmp_path):
    data = _data_dir(tmp_path, [
        _rec("alice/so101_a"),
        _rec("bob/so101_b", total_episodes=20),
        _rec("carol/koch_a", robot_type="koch"),
    ])
    plan = mcp_tools.census_mix("so101_follower", user="me", name="so101-mix", data_dir=data)
    assert "error" not in plan
    assert plan["target_repo_id"] == "me/so101-mix"
    assert {d["repo_id"] for d in plan["included"]} == {"alice/so101_a", "bob/so101_b"}
    assert any(e["repo_id"] == "carol/koch_a" for e in plan["excluded"])
    assert plan["recipe"]["steps"]
    _assert_json_serializable(plan)


def test_census_mix_convert_v21_uses_conversion_file(tmp_path):
    data = _data_dir(tmp_path, [
        _rec("alice/so101_a", features_merge_key="k-conv"),
        _rec("bob/old_tagged", codebase_version="v2.1", features_merge_key="k-old"),
    ])
    plain = mcp_tools.census_mix("so101_follower", data_dir=data)
    assert [d["repo_id"] for d in plain["included"]] == ["alice/so101_a"]
    assert "error" in mcp_tools.census_mix("so101_follower", convert_v21=True, data_dir=data)  # no file yet
    (data / "conversion.json").write_text(json.dumps(
        {"rows": {"bob/old_tagged": {"m": False, "kc": "k-conv", "kn": "x", "t": True}}}), encoding="utf-8")
    plan = mcp_tools.census_mix("so101_follower", convert_v21=True, data_dir=data)
    assert {d["repo_id"] for d in plan["included"]} == {"alice/so101_a", "bob/old_tagged"}
    assert plan["recipe"]["steps"][0]["name"] == "convert"
    assert "error" in mcp_tools.census_mix("so101_follower", convert_v21="yes", data_dir=data)
    _assert_json_serializable(plan)


def test_census_mix_validates_inputs(tmp_path):
    data = _data_dir(tmp_path, [_rec("alice/so101_a")])
    assert "error" in mcp_tools.census_mix("", data_dir=data)
    assert "error" in mcp_tools.census_mix("so101_follower", user="../bad", data_dir=data)
    assert "error" in mcp_tools.census_mix("so101_follower", name="bad/name", data_dir=data)


# --------------------------------------------------------------------------- census_state


def test_census_state_returns_headlines():
    res = mcp_tools.census_state(state_path=FIXTURES / "mcp_state.json")
    assert "error" not in res
    assert res["listed"] == 90884 and res["harvested"] == 4000
    assert res["hub_estimate"]["readable_with_stats_and_usable_task"]["pct"] == 82.9
    assert res["same_robot_pairs_differ"]["pct"] == 89.6
    assert res["with_merge_partner"]["pct"] == 70.0
    assert res["all_tasks_uninformative"]["pct"] == 3.0
    assert res["harvested_at"] == "2026-12-20T12:30:07Z"
    _assert_json_serializable(res)


# --------------------------------------------------------------------------- never raise


def test_all_tools_return_error_dicts_when_data_is_missing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    for res in (
        mcp_tools.census_ask("so101", data_dir=empty),
        mcp_tools.census_record("alice/target", data_dir=empty),
        mcp_tools.census_partners("alice/target", offline=True, data_dir=empty),
        mcp_tools.census_mix("so101_follower", data_dir=empty),
        mcp_tools.census_state(state_path=empty / "state.json"),
        mcp_tools.census_fit("alice/model", "alice/target", data_dir=empty),
        mcp_tools.census_models_for("alice/target", data_dir=empty),
    ):
        assert isinstance(res, dict) and "error" in res


def test_census_record_drops_third_party_card_excerpt(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "census.jsonl").write_text((FIXTURES / "census.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    rec = mcp_tools.census_record("alice/so101_pick_cube", data_dir=data)
    assert "card_excerpt" not in rec and rec["tasks"]


def test_census_mix_caps_excluded_list(tmp_path):
    records = [_rec("alice/so101_a")] + [_rec(f"user{i}/koch_{i}", robot_type="koch") for i in range(30)]
    data = _data_dir(tmp_path, records)
    plan = mcp_tools.census_mix("so101_follower", data_dir=data)
    assert len(plan["excluded"]) == mcp_tools.MAX_EXCLUDED
    assert plan["excluded_total"] == 30 and plan["excluded_truncated"] is True
    assert plan["excluded_by_reason"] == {"different_robot_type": 30}
    small = mcp_tools.census_mix("so101_follower", data_dir=data, max_excluded=0)
    assert small["excluded"] == [] and small["excluded_truncated"] is True
    assert "error" in mcp_tools.census_mix("so101_follower", data_dir=data, max_excluded=-1)


def test_census_ask_caches_records_between_calls(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "census.jsonl").write_text((FIXTURES / "census.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    calls: list[Path] = []
    real = mcp_tools.mix.load_jsonl

    def counting(path):
        calls.append(path)
        return real(path)

    mcp_tools._records_cached.cache_clear()
    monkeypatch.setattr(mcp_tools.mix, "load_jsonl", counting)
    mcp_tools.census_ask("so101", data_dir=data)
    mcp_tools.census_record("alice/so101_pick_cube", data_dir=data)
    assert len(calls) == 1


def test_regexes_reject_trailing_newline(tmp_path):
    data = _data_dir(tmp_path, [_rec("alice/so101_a")])
    assert "error" in mcp_tools.census_mix("so101_follower", user="u\n", data_dir=data)
    assert "error" in mcp_tools.census_mix("so101_follower", name="n\n", data_dir=data)
    assert "error" in mcp_tools.census_record("alice/so101_a\n", data_dir=data)
    assert "error" in mcp_tools.census_ask("x" * (mcp_tools.MAX_TEXT + 1), data_dir=data)


def test_unexpected_exception_becomes_error_dict(tmp_path, monkeypatch):
    data = _data_dir(tmp_path, [_rec("alice/so101_a")])

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(mcp_tools.mix, "plan_mix", boom)
    res = mcp_tools.census_mix("so101_follower", data_dir=data)
    assert res == {"error": "RuntimeError: boom"}


def test_census_state_rejects_non_object_json(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert "error" in mcp_tools.census_state(state_path=path)


# --------------------------------------------------------------------------- CLI and server


def test_cli_registers_mcp_subcommand():
    parser = cli.build_parser()
    args = parser.parse_args(["mcp"])
    assert args.command == "mcp"


def test_cli_mcp_without_extra_explains_and_exits_2(monkeypatch, capsys):
    def missing():
        raise ModuleNotFoundError("No module named 'mcp'")

    monkeypatch.setattr(mcp_server, "_load_fastmcp", missing)
    assert cli.main(["mcp"]) == 2
    out = capsys.readouterr()
    assert "uv sync --extra mcp" in out.err + out.out


def test_cli_mcp_reraises_missing_non_mcp_dependency(monkeypatch):
    def broken():
        raise ModuleNotFoundError("No module named 'pydantic'", name="pydantic")

    monkeypatch.setattr(mcp_server, "_load_fastmcp", broken)
    with pytest.raises(ModuleNotFoundError):
        cli.main(["mcp"])


def test_mcp_server_registers_every_tool():
    server = mcp_server.build_server()
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == set(TOOLS)
    assert all(t.description and len(t.description) > 20 for t in tools)


def _tool_payload(result) -> dict:
    content = getattr(result, "content", result)
    text = content[0].text if isinstance(content, (list, tuple)) else content.text
    return json.loads(text)


def test_mcp_server_call_tool_reaches_mcp_tools(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "census.jsonl").write_text((FIXTURES / "census.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (data / "state.json").write_text((FIXTURES / "mcp_state.json").read_text(encoding="utf-8"), encoding="utf-8")
    server = mcp_server.build_server(data_dir=data)
    record = _tool_payload(asyncio.run(server.call_tool("census_record", {"repo_id": "alice/so101_pick_cube"})))
    assert record["repo_id"] == "alice/so101_pick_cube" and "card_excerpt" not in record
    state = _tool_payload(asyncio.run(server.call_tool("census_state", {})))
    assert state["listed"] == 90884
    bad = _tool_payload(asyncio.run(server.call_tool("census_record", {"repo_id": "bad"})))
    assert "error" in bad


def test_census_partners_and_mix_use_the_duplicates_file(partner_data):
    (partner_data / "duplicates.json").write_text(json.dumps(
        {"groups": [{"identical": [["alice/target", "bob/partner"]]}]}), encoding="utf-8")
    res = mcp_tools.census_partners("alice/target", offline=True, data_dir=partner_data)
    assert res["partners"][0]["identical_to"] == "alice/target"
    assert res["totals"]["identical_copies"] == 1


# --------------------------------------------------------------------------- census_fix_plan


def _cams_info(cams: tuple[str, ...]) -> dict:
    info = copy.deepcopy(INFO_V3)
    cam = info["features"].pop("observation.images.front")
    info["features"].pop("observation.images.wrist")
    for name in cams:
        info["features"][f"observation.images.{name}"] = copy.deepcopy(cam)
    return info


@pytest.fixture
def fix_data(tmp_path: Path) -> Path:
    group = [_rec(f"g/{i}", _cams_info(("wrist", "top")), total_frames=100 + i) for i in range(5)]
    hd = _cams_info(("wrist",))
    hd["features"]["observation.images.front"] = {"dtype": "video", "shape": [720, 1280, 3], "names": None}
    return _data_dir(tmp_path, [_rec("me/t", _cams_info(("wrist", "cam_high"))), _rec("me/hd", hd), *group])


def test_census_fix_plan_gives_renames_and_commands(fix_data):
    res = mcp_tools.census_fix_plan("me/t", data_dir=fix_data)
    assert res["status"] == "fixable"
    assert res["renames"][0]["from"] == "observation.images.cam_high"
    assert res["renames"][0]["to"] == "observation.images.top"
    assert res["partner"]["repo_id"] == "g/0"  # the smallest by frames
    commands = [c for step in res["steps"] for c in step["commands"]]
    assert any(c.startswith("robocensus fix apply --root ./me/t") for c in commands)
    assert commands[-1].endswith("--push_to_hub=false")
    _assert_json_serializable(res)
    assert mcp_tools.census_fix_plan("me/t", target="g/3", data_dir=fix_data)["partner"]["repo_id"] == "g/3"


def test_census_fix_plan_refuses_and_validates(fix_data):
    refused = mcp_tools.census_fix_plan("me/hd", data_dir=fix_data)
    assert refused["status"] == "refused" and refused["reasons"]
    assert "error" in mcp_tools.census_fix_plan("nobody/nothing", data_dir=fix_data)
    assert "error" in mcp_tools.census_fix_plan("bad", data_dir=fix_data)
    assert "error" in mcp_tools.census_fix_plan("me/t", target=3, data_dir=fix_data)
    assert "not in the census" in mcp_tools.census_fix_plan("me/t", target="no/body", data_dir=fix_data)["error"]
    assert "error" in mcp_tools.census_fix_plan("me/t", target="me/t", data_dir=fix_data)


def test_mcp_server_call_tool_reaches_census_fix_plan(fix_data):
    server = mcp_server.build_server(data_dir=fix_data)
    res = _tool_payload(asyncio.run(server.call_tool("census_fix_plan", {"repo_id": "me/t"})))
    assert res["status"] == "fixable"
# --------------------------------------------------------------------------- census_fit, census_models_for


def _fit_data(tmp_path: Path) -> Path:
    return write_data(tmp_path, [model_row("WY1007/act_so101_red_cube", "act_so101_red_cube")],
                      [ds_row(ACT_DATA, "so101_cube_red"), ds_row(SIM_DATA, "so101_sim_blue_cube")])


def test_census_fit_offline_returns_verdict_and_rename_map(tmp_path):
    data = _fit_data(tmp_path)
    res = mcp_tools.census_fit("WY1007/act_so101_red_cube",
                               dataset="nikodembartnik/so101_sim_blue_cube_v2_plus_rollouts", data_dir=data)
    assert res["verdict"] == "ready_with_renames" and res["policy_performance"] == "not measured"
    assert res["rename_map"] == {"observation.images.front": "observation.images.top"}
    _assert_json_serializable(res)
    robot = mcp_tools.census_fit("WY1007/act_so101_red_cube", robot_type="so_follower", data_dir=data)
    assert robot["target"]["kind"] == "robot" and "verdict" in robot


def test_census_fit_validates_inputs(tmp_path):
    data = _fit_data(tmp_path)
    assert "error" in mcp_tools.census_fit("bad id", dataset="a/b", data_dir=data)
    assert "error" in mcp_tools.census_fit("a/b", data_dir=data)
    assert "error" in mcp_tools.census_fit("a/b", dataset="c/d", robot_type="so", data_dir=data)
    assert "error" in mcp_tools.census_fit("a/b", dataset="c/d", offline="no", data_dir=data)
    assert "--offline" in mcp_tools.census_fit("someone/unknown", dataset="c/d", data_dir=data)["error"]


def test_census_models_for_ranks_offline(tmp_path):
    data = _fit_data(tmp_path)
    res = mcp_tools.census_models_for("WY1007/so101_cube_red_v1_20261210_132957", data_dir=data)
    assert res["top"][0]["repo_id"] == "WY1007/act_so101_red_cube" and res["top"][0]["link"] == "trained_on_this"
    assert res["trained_on_this"][0]["link"] == "train_config"
    assert "error" in mcp_tools.census_models_for("a/b", top=0, data_dir=data)
    assert "error" in mcp_tools.census_models_for(data_dir=data)


# --------------------------------------------------------------------------- Hub scan rows in partners and fix plan

def _with_hub_file(data: Path, rows: list[dict[str, Any]]) -> Path:
    from robocensus import hubscan
    hubscan.write_rows(data / "hub" / "hub-facts.jsonl.gz", [{k: r.get(k) for k in hubscan.LEAN_KEYS} for r in rows])
    return data


def test_census_partners_and_fix_plan_search_the_hub_scan_rows(fix_data):
    scan_only = _rec("scan/only", _cams_info(("wrist", "cam_side")))  # no exact partner anywhere
    scan_partner = _rec("scan/twin", _cams_info(("wrist", "top")))
    _with_hub_file(fix_data, [scan_only, scan_partner])
    plan = mcp_tools.census_fix_plan("scan/only", data_dir=fix_data)
    assert plan["status"] == "fixable" and plan["target"]["source"] == "hub_scan"
    res = mcp_tools.census_partners("g/0", offline=True, data_dir=fix_data)
    assert "scan/twin" in [p["repo_id"] for p in res["partners"]]


def test_census_fix_plan_reads_the_hub_only_when_online(fix_data, monkeypatch):
    fetched = []

    class Hub:
        client = type("C", (), {"close": lambda self: None})()

    def fake_fetch(_hub, repo_id):
        fetched.append(repo_id)
        return _rec(repo_id, _cams_info(("wrist", "cam_side")))

    monkeypatch.setattr(partners, "_make_hub", Hub)
    monkeypatch.setattr(partners, "fetch_target", fake_fetch)
    assert "not in the census" in mcp_tools.census_fix_plan("new/upload", data_dir=fix_data)["error"]
    assert fetched == []
    plan = mcp_tools.census_fix_plan("new/upload", offline=False, data_dir=fix_data)
    assert fetched == ["new/upload"] and plan["status"] == "fixable" and plan["target"]["source"] == "hub"
