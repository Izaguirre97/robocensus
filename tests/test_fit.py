"""Tests for robocensus fit: real lerobot 0.7.1 checkpoint configs and real dataset info files (tests/fixtures/fit),
one test per verdict, live reads on httpx.MockTransport. No network."""
from __future__ import annotations

import copy
import gzip
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

from robocensus import cli, fit, fitcheck, fitspec, harvest
from robocensus.fitspec import FitError

FIX = Path(__file__).parent / "fixtures" / "fit"
ACT = "WY1007/act_so101_red_cube"
ACT_DATA = "WY1007/so101_cube_red_v1_20261210_132957"
SIM_DATA = "nikodembartnik/so101_sim_blue_cube_v2_plus_rollouts"
MARKER_DATA = "szymmon/pick_marker_20261124_175335_held_out_training"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(self, request):
        raise AssertionError(f"real network call in a test: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def model_row(repo: str, stem: str, *, train: bool = True, api: str | None = None) -> dict:
    train_cfg = load(f"{stem}.train_config.json") if train else None
    return fitspec.row_from_configs(repo, load(f"{stem}.config.json"), train_cfg, load(api) if api else None)


def ds_row(repo: str, stem: str, **over) -> dict:
    parsed = harvest.parse_info(load(f"{stem}.info.json"))
    parsed.pop("total_tasks", None)
    return {"repo_id": repo, "loads_meta": True, "error": None, "downloads": 10, **parsed, **over}


def act_spec() -> fitspec.ModelSpec:
    return fitspec.spec_from_row(model_row(ACT, "act_so101_red_cube"))


def smolvla_base() -> fitspec.ModelSpec:
    return fitspec.spec_from_row(model_row("lerobot/smolvla_base", "smolvla_base", train=False))


def codes(result: dict, level: str | None = None) -> set[str]:
    return {r["code"] for r in result["reasons"] if level is None or r["level"] == level}


# --------------------------------------------------------------------------- rows and specs


def test_row_from_real_configs_keeps_the_strong_and_weak_links():
    row = model_row(ACT, "act_so101_red_cube", api="act_so101_red_cube.api.json")
    assert row["policy_type"] == "act" and row["train_dataset"] == ACT_DATA
    assert row["card_datasets"] == [ACT_DATA] and row["revision"].startswith("7b9ca74c")
    assert row["steps"] == 20000 and row["batch_size"] == 8 and row["pretrained_path"] is None
    spec = fitspec.spec_from_row(row)
    assert spec.trained_on == (ACT_DATA,) and spec.declares == (ACT_DATA,)


def test_spec_flips_config_shapes_to_dataset_order():
    spec = act_spec()
    assert spec.cameras == {"observation.images.top": (480, 640, 3), "observation.images.wrist": (480, 640, 3)}
    assert (spec.state_dim, spec.action_dim, spec.is_base, spec.rescales) == (6, 6, False, False)


def test_base_checkpoints_are_detected_and_padded():
    spec = smolvla_base()
    assert spec.is_base and spec.rescales and spec.missing_cameras == fitspec.SKIPPED and spec.max_state_dim == 32
    assert spec.ships_stats is True  # Hub file listing of 2026-12-20
    pi05 = fitspec.spec_from_row(model_row("lerobot/pi05_base", "pi05_base", train=False))
    assert pi05.is_base and pi05.quantiles and pi05.ships_stats is False
    finetune = fitspec.spec_from_row(model_row("zixinyenu/smolvla-so100-pick-dynamic-ver04",
                                               "smolvla_so100_finetune"))
    assert not finetune.is_base and finetune.trained_on == ("zixinyenu/so100-pick-dynamic-ver04",)


def test_spec_rejects_a_config_without_features():
    with pytest.raises(FitError, match="input_features"):
        fitspec.spec_from_row({"repo_id": "a/b", "input_features": None, "output_features": {}})


# --------------------------------------------------------------------------- one test per verdict


def test_ready_on_its_own_training_dataset():
    ds = ds_row(ACT_DATA, "so101_cube_red")
    result = fit.check(act_spec(), ds, trained=ds)
    assert result["verdict"] == fitcheck.READY and result["rename_map"] == {}
    assert not codes(result) - {"task_text"}
    assert result["commands"] == [(f"lerobot-train --policy.path={ACT} --dataset.repo_id={ACT_DATA} "
                                  "--policy.repo_id=YOUR_HF_USER/act-so101_cube_red_v1_20261210_132957")]


def test_ready_with_renames_gives_the_exact_rename_map():
    result = fit.check(act_spec(), ds_row(SIM_DATA, "so101_sim_blue_cube"), trained=ds_row(ACT_DATA, "so101_cube_red"))
    assert result["verdict"] == fitcheck.RENAMES
    assert result["rename_map"] == {"observation.images.front": "observation.images.top"}
    assert not result["rename_guessed"]
    flag = "--rename_map='{\"observation.images.front\": \"observation.images.top\"}'"
    assert flag in result["commands"][0]
    assert any(r["fix"] == flag for r in result["reasons"])


def test_rename_by_role_then_a_flagged_guess_with_an_unused_camera():
    result = fit.check(act_spec(), ds_row(MARKER_DATA, "so101_pick_marker_3cams"))
    assert result["verdict"] == fitcheck.RENAMES and result["rename_guessed"]
    assert result["rename_map"] == {"observation.images.cam_gripper": "observation.images.wrist",
                                    "observation.images.cam_left": "observation.images.top"}
    assert "camera_unused" in codes(result, fitcheck.INFO)


def test_fine_tune_only_for_smolvla_base_with_slots_and_empty_cameras():
    result = fit.check(smolvla_base(), ds_row(ACT_DATA, "so101_cube_red"))
    assert result["verdict"] == fitcheck.FINE_TUNE
    assert result["rename_map"] == {"observation.images.top": "observation.images.camera1",
                                    "observation.images.wrist": "observation.images.camera2"}
    assert result["empty_cameras"] == 1 and "camera_missing" in codes(result, fitcheck.ADAPTS)
    assert "base_checkpoint" in codes(result) and "--policy.empty_cameras=1" in result["commands"][0]


def test_fine_tune_only_for_pi05_base_warns_about_quantile_stats():
    spec = fitspec.spec_from_row(model_row("lerobot/pi05_base", "pi05_base", train=False))
    result = fit.check(spec, ds_row(ACT_DATA, "so101_cube_red"))
    assert result["verdict"] == fitcheck.FINE_TUNE
    assert "quantile_stats" in codes(result, fitcheck.WARNING)
    assert "state_dim" in codes(result, fitcheck.ADAPTS)  # 32-dim slot, 6-dim dataset: padded
    assert result["rename_map"]["observation.images.wrist"].endswith("wrist_0_rgb")
    assert result["rename_map"]["observation.images.top"] == "observation.images.base_0_rgb"
    three = fit.check(spec, ds_row(MARKER_DATA, "so101_pick_marker_3cams"))
    assert three["rename_map"]["observation.images.cam_right"] == "observation.images.right_wrist_0_rgb"
    rename = next(r for r in three["reasons"] if r["code"] == "camera_rename")
    assert (f"observation.images.cam_right → observation.images.right_wrist_0_rgb ({fitcheck.BASIS_SLOT_ROLE})"
            in rename["text"])  # the basis names its own pair
    assert f"observation.images.cam_left → observation.images.base_0_rgb ({fitcheck.BASIS_SLOT})" in rename["text"]
    quantile = next(r for r in result["reasons"] if r["code"] == "quantile_stats")
    assert quantile["fix"].endswith(f"--repo-id={ACT_DATA}")
    assert any("ships no normalization stats" in r["text"] for r in result["reasons"])
    missing = next(r for r in result["reasons"] if r["code"] == "camera_missing")
    assert "masked" in missing["text"] and missing["fix"] is None and result["empty_cameras"] == 0


def test_fine_tune_only_when_fps_differs():
    trained = ds_row(ACT_DATA, "so101_cube_red", fps=15)
    result = fit.check(act_spec(), ds_row(ACT_DATA, "so101_cube_red"), trained=trained)
    assert result["verdict"] == fitcheck.FINE_TUNE and "fps" in codes(result, fitcheck.ADAPTS)


def test_incompatible_diffusion_pusht_on_an_so101_dataset():
    spec = fitspec.spec_from_row(model_row("lerobot/diffusion_pusht", "diffusion_pusht"))
    result = fit.check(spec, ds_row(ACT_DATA, "so101_cube_red"), trained=ds_row("lerobot/pusht", "pusht"))
    assert result["verdict"] == fitcheck.INCOMPATIBLE
    assert {"state_dim", "action_dim", "camera_missing"} <= codes(result, fitcheck.BLOCKING)
    assert all(r["fix"] for r in result["reasons"] if r["level"] == fitcheck.BLOCKING)
    assert result["commands"][0].startswith("lerobot-train --policy.type=diffusion")
    assert "robot_type_unknown" in codes(result, fitcheck.INFO)  # pusht declares robot_type "unknown"


def test_incompatible_camera_shape_unless_the_policy_resizes():
    ds = ds_row(ACT_DATA, "so101_cube_red")
    small = copy.deepcopy(ds)
    small["cameras"] = {k: [240, 320, 3] for k in ds["cameras"]}
    assert fit.check(act_spec(), small)["verdict"] == fitcheck.INCOMPATIBLE
    finetune = fitspec.spec_from_row(model_row("OpenRAL/x", "smolvla_so100_finetune"))
    renamed = {"observation.images.camera1": [240, 320, 3], "observation.images.camera2": [240, 320, 3],
               "observation.images.camera3": [240, 320, 3]}
    result = fit.check(finetune, {**ds, "cameras": renamed})
    assert "camera_shape" in codes(result, fitcheck.WARNING) and result["verdict"] == fitcheck.READY


def test_v21_dataset_is_blocked_with_the_convert_command():
    result = fit.check(act_spec(), ds_row(ACT_DATA, "so101_cube_red", codebase_version="v2.1"))
    assert result["verdict"] == fitcheck.INCOMPATIBLE and result["commands"] == []
    reason = next(r for r in result["reasons"] if r["code"] == "dataset_format")
    assert "convert_dataset_v21_to_v30" in reason["fix"]


def test_robot_type_comes_only_from_the_training_dataset():
    ds = ds_row(SIM_DATA, "so101_sim_blue_cube")
    assert "robot_type_unknown" in codes(fit.check(act_spec(), ds, trained=None), fitcheck.INFO)
    other = ds_row(ACT_DATA, "so101_cube_red", robot_type="koch_follower")
    assert "robot_type" in codes(fit.check(act_spec(), ds, trained=other), fitcheck.WARNING)
    so101 = ds_row(SIM_DATA, "so101_sim_blue_cube", robot_type="so101_follower")  # trained on so_follower
    assert "robot_type" in codes(fit.check(act_spec(), so101, trained=ds_row(ACT_DATA, "so101_cube_red")),
                                 fitcheck.INFO)


def test_robot_target_uses_atlas_robot_record_like_when_present(data_dir, monkeypatch):
    fake = types.ModuleType("robocensus.robot")
    fake.profile = lambda rows, robot, labeled, source: {"record_like": {
        "fps": 30, "cameras": {"observation.images.front": [480, 640, 3]}, "state_dim": 6, "action_dim": 6,
        "joins_datasets": 9, "copy_features_from": SIM_DATA}}
    monkeypatch.setitem(sys.modules, "robocensus.robot", fake)
    row, _ = fit.robot_target("so_follower", data_dir)
    assert row["group_datasets"] == 9 and row["example"] == SIM_DATA and row["fps"] == 30
    assert row["group_rule"] == fit.RULE_ROBOT


def test_role_conflict_is_not_renamed():
    ds = ds_row(ACT_DATA, "so101_cube_red")
    ds["cameras"] = {"observation.images.top": [480, 640, 3], "observation.images.gripper": [480, 640, 3]}
    spec = fitspec.spec_from_row({**model_row(ACT, "act_so101_red_cube"), "input_features": {
        "observation.state": {"type": "STATE", "shape": [6]},
        "observation.images.top": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.side": {"type": "VISUAL", "shape": [3, 480, 640]}}})
    result = fit.check(spec, ds)
    assert result["rename_map"] == {} and "camera_role" in codes(result)
    assert result["verdict"] == fitcheck.INCOMPATIBLE


def test_task_text_matters_for_language_policies_only():
    labels = {"task_status": "uninformative", "tasks": ["test"]}
    ds = ds_row(ACT_DATA, "so101_cube_red")
    assert "task_text" in codes(fit.check(smolvla_base(), ds, labels=labels), fitcheck.WARNING)
    assert "task_text" not in codes(fit.check(act_spec(), ds, labels=labels))


def test_act_from_scratch():
    assert fit.check_scratch("act", ds_row("lerobot/pusht", "pusht"))["verdict"] == fitcheck.READY
    blind = ds_row("lerobot/pusht", "pusht", cameras={}, feature_hashes={"action": "x"})
    result = fit.check_scratch("act", blind)
    assert result["verdict"] == fitcheck.INCOMPATIBLE and result["commands"] == []


# --------------------------------------------------------------------------- loading, live reads, CLI


def write_data(tmp_path: Path, models: list[dict], datasets: list[dict]) -> Path:
    data = tmp_path / "data"
    (data / "hub").mkdir(parents=True)
    with gzip.open(data / fitspec.MODELS_PATH, "wt", encoding="utf-8") as out:
        out.writelines(json.dumps(r) + "\n" for r in models)
    (data / "facts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in datasets), encoding="utf-8")
    return data


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    so = [ds_row(f"user{i}/so101_set{i}", "so101_cube_red") for i in range(3)]
    return write_data(tmp_path, [model_row(ACT, "act_so101_red_cube"),
                                 model_row("lerobot/smolvla_base", "smolvla_base", train=False)],
                      [ds_row(ACT_DATA, "so101_cube_red"), ds_row(SIM_DATA, "so101_sim_blue_cube"), *so])


def test_run_fit_offline_uses_the_training_dataset_row(data_dir):
    result = fit.run_fit(ACT, dataset_id=SIM_DATA, data_dir=data_dir, offline=True)
    assert result["verdict"] == fitcheck.RENAMES
    assert result["model"]["training_dataset"] == {"repo_id": ACT_DATA, "fps": 30, "robot_type": "so_follower"}
    assert result["policy_performance"] == "not measured" and result["schema"] == "robocensus.fit/v1"


def test_run_fit_robot_target_and_policy_shortcut(data_dir, monkeypatch):
    monkeypatch.setitem(sys.modules, "robocensus.robot", None)  # without robocensus robot: the largest merge group
    result = fit.run_fit(ACT, robot_type="SO_follower", data_dir=data_dir, offline=True)
    assert result["target"]["kind"] == "robot" and result["target"]["group_datasets"] == 4
    assert result["target"]["group_rule"] == fit.RULE_GROUP
    assert result["verdict"] == fitcheck.READY and result["commands"] == []
    short = fit.run_fit(None, dataset_id=SIM_DATA, policy="smolvla", data_dir=data_dir, offline=True)
    assert short["model"]["repo_id"] == "lerobot/smolvla_base" and short["verdict"] == fitcheck.FINE_TUNE
    scratch = fit.run_fit(None, dataset_id=SIM_DATA, policy="act", data_dir=data_dir, offline=True)
    assert scratch["model"]["from_scratch"] and scratch["verdict"] == fitcheck.READY


def test_offline_refuses_to_fetch(data_dir):
    with pytest.raises(FitError, match="--offline"):
        fit.run_fit("someone/unknown", dataset_id=SIM_DATA, data_dir=data_dir, offline=True)
    with pytest.raises(FitError, match="not both"):
        fit.run_fit(ACT, dataset_id=SIM_DATA, robot_type="so_follower", data_dir=data_dir)


def mock_hub(routes: dict[str, httpx.Response]) -> harvest.Hub:
    def handler(request: httpx.Request) -> httpx.Response:
        for suffix, response in routes.items():
            if request.url.path.endswith(suffix):
                return response
        return httpx.Response(404, headers={"x-error-code": "EntryNotFound"})

    return harvest.Hub(harvest.make_client(httpx.MockTransport(handler)))


def test_read_model_live_from_mocked_hub():
    hub = mock_hub({f"/api/models/{ACT}": httpx.Response(200, json=load("act_so101_red_cube.api.json")),
                    "/config.json": httpx.Response(200, json=load("act_so101_red_cube.config.json")),
                    "/train_config.json": httpx.Response(200, json=load("act_so101_red_cube.train_config.json"))})
    row, extras = fitspec.read_model_live(hub, ACT)
    assert row["train_dataset"] == ACT_DATA and row["downloads"] == 176 and extras["ships_stats"] is True
    assert fitspec.spec_from_row(row, extras).cameras["observation.images.top"] == (480, 640, 3)


def test_live_reads_are_capped_and_typed():
    big = httpx.Response(200, content=b"{" + b" " * fitspec.MAX_JSON_BYTES + b"}")
    with pytest.raises(FitError, match="over"):
        fitspec.read_model_live(mock_hub({"/api/models/a/b": big}), "a/b")
    with pytest.raises(FitError, match="JSON object"):
        fitspec.read_dataset_live(mock_hub({"/meta/info.json": httpx.Response(200, json=[1, 2])}), "a/b")
    with pytest.raises(FitError, match="HTTP 401"):
        fitspec.read_model_live(mock_hub({"/api/models/a/b": httpx.Response(401)}), "a/b")


def test_dataset_revision_is_kept_only_when_it_is_a_commit_sha():
    info = load("so101_cube_red.info.json")
    sha = "0123456789abcdef0123456789abcdef01234567"
    for header, expected in ((sha, sha), ("main; rm -rf /", None)):
        hub = mock_hub({"/meta/info.json": httpx.Response(200, json=info, headers={"x-repo-commit": header})})
        assert fitspec.read_dataset_live(hub, "a/b")["revision"] == expected
    assert fitspec.hub_id("a/b\n") == "a/b" and fitspec.hub_id(["../x", "a/b"]) is None


def test_text_states_scope_and_performance(data_dir):
    text = fit.render_text(fit.run_fit(ACT, dataset_id=SIM_DATA, data_dir=data_dir, offline=True))
    assert "Verdict: ready_with_renames" in text and "trained on " + ACT_DATA in text
    assert text.endswith("Policy performance: not measured.") and "Interface compatibility only" in text


def test_cli_fit_json(data_dir, capsys):
    assert cli.main(["fit", ACT, SIM_DATA, "--offline", "--json", "--data-dir", str(data_dir)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "ready_with_renames" and out["policy_performance"] == "not measured"
    assert cli.main(["fit", ACT, "--offline", "--data-dir", str(data_dir)]) == 1


def test_fit_against_a_robot_uses_the_shared_layout_with_as_many_cameras_as_the_policy(monkeypatch):
    calls = []
    real = fit.robot_target

    def spy(robot_type, data_dir, cameras_n=None):
        calls.append(cameras_n)
        return real(robot_type, data_dir, cameras_n)

    monkeypatch.setattr(fit, "robot_target", spy)
    try:
        fit.run_fit("lerobot/smolvla_base", robot_type="so101_follower", offline=True)
    except fit.FitError:
        pass  # this test only checks what the target was asked for
    assert calls and calls[-1] == 3  # smolvla_base reads 3 cameras


def test_a_missing_camera_before_a_filled_slot_warns_about_the_reported_silent_shift():
    spec = fitspec.spec_from_row(model_row("lerobot/pi05_base", "pi05_base", train=False))
    wrist_only = ds_row(ACT_DATA, "so101_cube_red", cameras={"observation.images.wrist": [480, 640, 3]})
    result = fit.check(spec, wrist_only)
    shift = next(r for r in result["reasons"] if r["code"] == "camera_slot_shift")
    assert shift["level"] == fitcheck.WARNING and "#5118" in shift["text"]
    assert "base_0_rgb" in shift["fix"]
    # only the empty slot before a filled one is named; the empty last slot is not
    assert "empty slot base_0_rgb comes before filled slot left_wrist_0_rgb" in shift["text"]
    assert "right_wrist" not in shift["text"]
    # the missing camera is the last slot: nothing to warn about
    assert "camera_slot_shift" not in codes(fit.check(spec, ds_row(ACT_DATA, "so101_cube_red")))
    assert "camera_slot_shift" not in codes(fit.check(act_spec(), wrist_only))  # ACT blocks instead
