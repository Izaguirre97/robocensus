"""robocensus robot (a robot's profile and how to record so a dataset merges) and robocensus diff (two datasets)."""
from __future__ import annotations

import json

import pytest

from robocensus import cli, diff, robot

CAM = [480, 640, 3]
H_CAM, H_STATE, H_INT = "h-cam", "h-state6", "h-int"


def _row(repo, key, *, cams=("front", "wrist"), robot_type="so101_follower", fps=30, version="v3.0",
         downloads=1, ep=10, fr=1000, kc=None, kn=None, cam_hashes=None):
    cameras = {f"observation.images.{c}": CAM for c in cams}
    hashes = {"action": H_STATE, "observation.state": H_STATE, "index": H_INT,
              **{k: (cam_hashes or {}).get(k, H_CAM) for k in cameras}}
    return {"repo_id": repo, "loads_meta": True, "codebase_version": version, "robot_type": robot_type, "fps": fps,
            "features_merge_key": key, "kc": kc or key, "kn": kn or key, "cameras": cameras, "state_dim": 6,
            "action_dim": 6, "feature_hashes": hashes, "downloads": downloads, "total_episodes": ep,
            "total_frames": fr, "license": "apache-2.0"}


def _rows():
    return [
        # one lab, three uploads with its own camera names
        _row("lab/a", "k-lab", cams=("ego", "ext")), _row("lab/b", "k-lab", cams=("ego", "ext")),
        _row("lab/c", "k-lab", cams=("ego", "ext")), _row("lab/d", "k-lab", cams=("ego", "ext")),
        # a shared convention: two owners, front + wrist
        _row("ann/x", "k-fw", downloads=50), _row("bob/y", "k-fw", downloads=5),
        _row("eve/eval_act_y", "k-fw", downloads=500),
        _row("old/v21", "k-old", version="v2.1", kc="k-fw"),
        _row("koch/z", "k-koch", robot_type="koch"),
    ]


def test_profile_counts_groups_owners_and_recommends_the_shared_convention():
    p = robot.profile(_rows(), "so101_follower")
    assert p["datasets"] == 8 and p["lerobot_071_readable"] == 7
    sizes = [(g["datasets"], g["owners"]) for g in p["merge"]["largest"]]
    assert sizes == [(4, 1), (3, 3)]  # the larger group is one lab's uploads
    fw = p["merge"]["largest"][1]
    assert fw["example"] == "ann/x"          # eval-like repos never stand as the example
    assert fw["eval_like"] == 1
    rec = p["record_like"]
    assert rec["copy_features_from"] == "ann/x" and rec["joins_owners"] == 3
    assert p["after_converting_v21"]["largest"]["datasets"] == 4
    assert "Record to merge" in robot.render_text(p)


def test_resolve_robot_is_case_insensitive_and_suggests():
    rows = _rows()
    assert robot.resolve_robot("SO101_FOLLOWER", rows) == ("so101_follower", [])
    name, hints = robot.resolve_robot("so101", rows)
    assert name is None and "so101_follower" in hints


def test_robot_cli_unknown_robot_exits_1(tmp_path, capsys):
    (tmp_path / "facts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()), encoding="utf-8")
    assert cli.main(["robot", "so101_follower", "--data-dir", str(tmp_path)]) == 0
    assert cli.main(["robot", "spaceship", "--data-dir", str(tmp_path)]) == 1
    assert "no dataset declares" in capsys.readouterr().err


def test_diff_identical_features_are_mergeable():
    a, b = _row("ann/x", "k-fw"), _row("bob/y", "k-fw")
    assert diff.diff(a, b)["verdict"] == diff.MERGEABLE


def test_diff_rename_only_is_fixable_with_steps():
    a = _row("ann/x", "k-1", cams=("top", "wrist"))
    b = _row("bob/y", "k-2", cams=("front", "wrist"))
    res = diff.diff(a, b)
    assert res["verdict"] == diff.FIXABLE
    assert res["features"]["kinds"] == ["camera_rename"]
    assert any("robocensus fix" in s for s in res["steps"])


def test_diff_v21_converts_into_the_same_features():
    res = diff.diff(_row("old/v21", "k-old", version="v2.1", kc="k-fw"), _row("ann/x", "k-fw"))
    assert res["verdict"] == diff.FIXABLE
    assert res["steps"] and "convert" in res["steps"][0]


def test_diff_marker_only_and_hard_blockers():
    marker = diff.diff(_row("a/conv", "k-m", kn="k-n"), _row("b/native", "k-n", kn="k-n"))
    assert marker["verdict"] == diff.BLOCKED and marker["features"]["kinds"] == ["conversion_marker"]
    fps = diff.diff(_row("a/x", "k"), _row("b/y", "k", fps=15))
    assert fps["verdict"] == diff.BLOCKED and "fps differs" in fps["blockers"][0]["what"]
    assert diff.diff(_row("a/x", "k"), _row("b/y", "k", robot_type="koch"))["verdict"] == diff.BLOCKED


def test_diff_offline_unknown_repo_is_a_clear_error(tmp_path, capsys):
    (tmp_path / "facts.jsonl").write_text(json.dumps(_row("ann/x", "k")) + "\n", encoding="utf-8")
    rc = cli.main(["diff", "ann/x", "who/else", "--data-dir", str(tmp_path), "--offline"])
    assert rc == 2 and "not in the census" in capsys.readouterr().err


@pytest.mark.parametrize("repo", ["ANN/X", "ann/x"])
def test_diff_lookup_is_case_insensitive(repo):
    assert diff.lookup(repo, {"ann/x": _row("ann/x", "k")}, offline=True)["repo_id"] == "ann/x"


# --- MCP tools: census_robot, census_diff, census_drift ------------------------------------------

def _facts_dir(tmp_path):
    (tmp_path / "facts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()), encoding="utf-8")
    return tmp_path


def test_census_robot_profiles_and_suggests(tmp_path):
    from robocensus import mcp_tools
    data = _facts_dir(tmp_path)
    p = mcp_tools.census_robot("SO101_follower", data_dir=data)
    assert p["robot_type"] == "so101_follower" and p["datasets"] == 8
    json.dumps(p)
    err = mcp_tools.census_robot("so101", data_dir=data)
    assert "error" in err and "so101_follower" in err["error"]
    assert "error" in mcp_tools.census_robot("", data_dir=data)


def test_census_diff_is_offline_and_never_raises(tmp_path):
    from robocensus import mcp_tools
    data = _facts_dir(tmp_path)
    res = mcp_tools.census_diff("ann/x", "bob/y", data_dir=data)
    assert res["verdict"] == diff.MERGEABLE
    assert mcp_tools.census_diff("ann/x", "koch/z", data_dir=data)["verdict"] == diff.BLOCKED
    missing = mcp_tools.census_diff("ann/x", "nobody/here", data_dir=data)
    assert "error" in missing and "not in the census" in missing["error"]
    assert "error" in mcp_tools.census_diff("not a repo id", "ann/x", data_dir=data)


def test_census_drift_rejects_bad_ids_without_network():
    from robocensus import mcp_tools
    assert "error" in mcp_tools.census_drift("../etc")
    assert "error" in mcp_tools.census_drift("lerobot/pusht", vs="bad id")


def test_profile_gives_the_shared_layout_for_each_number_of_cameras():
    rows = [*_rows(), _row("cat/one", "k-front", cams=("front",)), _row("dan/one", "k-front", cams=("front",)),
            _row("cat/none", "k-none", cams=()), _row("dan/none", "k-none", cams=())]
    p = robot.profile(rows, "so101_follower")
    options = {o["cameras_n"]: o for o in p["record_like_by_camera_count"]}
    assert sorted(options) == [1, 2]  # zero cameras is not a layout to record a visual policy with
    assert options[1]["camera_text"] == "front 480x640x3" and options[1]["joins_owners"] == 2
    assert options[2]["copy_features_from"] == "ann/x" and options[2]["joins_owners"] == 3
    text = robot.render_text(p)
    assert "By number of cameras (same rule):" in text and "1 cam: front 480x640x3 at 30 fps" in text


def test_diff_names_the_verdict_and_flags_same_counts_as_a_possible_copy():
    a, b = _row("ann/x", "k-fw"), _row("bob/y", "k-fw")
    res = diff.diff(a, b)
    assert res["verdict"] == diff.MERGEABLE and res["possible_duplicate"] is True
    text = diff.render_text(res)
    assert "MERGEABLE: lerobot can merge them as they are." in text and "[dup?]" in text
    other = diff.diff(a, _row("bob/y", "k-fw", ep=12))
    assert other["possible_duplicate"] is False and "[dup?]" not in diff.render_text(other)


def test_diff_counts_read_one_episode_in_the_singular():
    text = diff.render_text(diff.diff(_row("ann/x", "k-fw", ep=1), _row("bob/y", "k-fw", ep=12)))
    assert "1 episode, " in text and "1 episodes" not in text and "12 episodes, " in text
