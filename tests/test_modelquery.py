"""Tests for robocensus models-for and robocensus lineage on a small model scan built from real configs. No network."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from test_fit import ACT, ACT_DATA, SIM_DATA, ds_row, model_row, write_data

from robocensus import cli, fitcheck, fitspec, modelquery
from robocensus.fitspec import FitError

FINETUNE = "zixinyenu/smolvla-so100-pick-dynamic-ver04"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(self, request):
        raise AssertionError(f"real network call in a test: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


def scan_rows() -> list[dict]:
    act = model_row(ACT, "act_so101_red_cube")
    partner = {**act, "repo_id": "carol/act_on_partner", "train_dataset": "carol/so101_partner", "downloads": 5,
               "card_datasets": None}
    popular = {**act, "repo_id": "dave/act_popular", "train_dataset": "dave/other", "downloads": 900,
               "card_datasets": None}
    card_only = {**act, "repo_id": "erin/act_card_only", "train_dataset": None, "card_datasets": [ACT_DATA],
                 "downloads": 1}
    base = {**model_row("lerobot/smolvla_base", "smolvla_base", train=False, api="smolvla_base.api.json"),
            "downloads": 70000}
    finetune = model_row(FINETUNE, "smolvla_so100_finetune")
    child = {**finetune, "repo_id": "frank/smolvla_child", "pretrained_path": FINETUNE, "train_dataset": None}
    loop_a = {**act, "repo_id": "loop/a", "pretrained_path": "loop/b", "train_dataset": None, "card_datasets": None}
    loop_b = {**act, "repo_id": "loop/b", "pretrained_path": "loop/a", "train_dataset": None, "card_datasets": None}
    pusht = model_row("lerobot/diffusion_pusht", "diffusion_pusht")
    broken = {"repo_id": "x/broken", "loads_config": False, "error": "config.json: HTTP 404"}
    return [act, partner, popular, card_only, base, finetune, child, loop_a, loop_b, pusht, broken]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    target = ds_row(ACT_DATA, "so101_cube_red")
    partner = ds_row("carol/so101_partner", "so101_cube_red")
    other = ds_row("dave/other", "so101_sim_blue_cube")
    return write_data(tmp_path, scan_rows(), [target, partner, other, ds_row(SIM_DATA, "so101_sim_blue_cube")])


def test_models_for_ranks_verdict_then_link_then_downloads(data_dir):
    result = modelquery.models_for(ACT_DATA, data_dir=data_dir, offline=True)
    ids = [m["repo_id"] for m in result["top"]]
    assert ids[:2] == [ACT, "carol/act_on_partner"]  # ready + trained on this / on a merge partner
    assert ids.index("erin/act_card_only") < ids.index("dave/act_popular")  # weak link before none
    assert ids.index("dave/act_popular") < ids.index("lerobot/smolvla_base")  # ready before fine_tune_only
    links = {m["repo_id"]: m["link"] for m in result["top"]}
    assert links[ACT] == "trained_on_this" and links["carol/act_on_partner"] == "trained_on_merge_partner"
    assert links["erin/act_card_only"] == "card_declares_this"
    assert "lerobot/diffusion_pusht" not in ids and result["by_verdict"][fitcheck.INCOMPATIBLE] >= 1
    assert result["unreadable"] == 1 and result["policy_performance"] == "not measured"
    assert result["configs_readable"] == result["models_scanned"] - result["unreadable"]


def test_models_for_lists_models_trained_on_the_dataset(data_dir):
    trained = modelquery.models_for(ACT_DATA, data_dir=data_dir, offline=True)["trained_on_this"]
    assert {(m["repo_id"], m["link"]) for m in trained} == {(ACT, "train_config"), ("erin/act_card_only", "card")}


def test_models_for_robot_and_top(data_dir):
    result = modelquery.models_for(None, robot_type="so_follower", data_dir=data_dir, offline=True, top=2)
    assert len(result["top"]) == 2 and result["target"]["kind"] == "robot"
    assert result["fits_total"] >= 2


def test_models_for_needs_a_model_scan(tmp_path):
    data = write_data(tmp_path, [], [ds_row(ACT_DATA, "so101_cube_red")])
    with pytest.raises(FitError, match="models scan"):
        modelquery.models_for(ACT_DATA, data_dir=data, offline=True)


def test_lineage_follows_pretrained_path_then_card_base_model(data_dir):
    result = modelquery.lineage("frank/smolvla_child", data_dir=data_dir, offline=True)
    chain = [(h["repo_id"], h["via"]) for h in result["chain"]]
    assert chain == [(FINETUNE, "pretrained_path"), ("lerobot/smolvla_base", "pretrained_path"),
                     ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "card base_model")]
    assert result["chain"][-1]["in_scan"] is False and "not in the model scan" in result["stopped"]


def test_lineage_lists_fine_tunes_and_guards_cycles(data_dir):
    base = modelquery.lineage("lerobot/smolvla_base", data_dir=data_dir, offline=True)
    assert [f["repo_id"] for f in base["fine_tunes"]] == [FINETUNE] and base["fine_tunes_total"] == 1
    loop = modelquery.lineage("loop/a", data_dir=data_dir, offline=True)
    assert [h["repo_id"] for h in loop["chain"]] == ["loop/b"] and "cycle" in loop["stopped"]


def test_lineage_ignores_local_pretrained_paths(data_dir):
    row = fitspec.find_row(scan_rows(), ACT)
    assert fitspec.hub_id("/home/u/outputs/train/checkpoints/350000/pretrained_model") is None
    assert modelquery.parent_of(row) == (None, None)
    assert modelquery.lineage(ACT, data_dir=data_dir, offline=True)["chain"] == []


def test_cli_models_for_and_lineage(data_dir, capsys):
    assert cli.main(["models-for", ACT_DATA, "--offline", "--json", "--data-dir", str(data_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["top"][0]["repo_id"] == ACT
    assert cli.main(["lineage", "frank/smolvla_child", "--offline", "--data-dir", str(data_dir)]) == 0
    text = capsys.readouterr().out
    assert "lerobot/smolvla_base" in text and text.rstrip().endswith("Policy performance: not measured.")
    assert cli.main(["models-for", ACT_DATA, "--offline", "--data-dir", str(data_dir)]) == 0
    assert "Policy performance: not measured." in capsys.readouterr().out


def test_render_for_caps_the_trained_on_list_at_top_and_counts_the_rest():
    trained = [{"repo_id": f"u/m{i}", "link": "train_config" if i < 4 else "card", "downloads": 10 - i}
               for i in range(6)]
    result = {"target": {"repo_id": "o/d"}, "models_scanned": 10, "unreadable": 0, "fits_total": 2,
              "by_verdict": {"ready": 2}, "ranking": "verdict", "top": [], "trained_on_this": trained,
              "trained_on_this_counts": {"train_config": 4, "card": 2}, "scope": "scope", "top_n": 2}
    text = modelquery.render_for(result)
    assert "Trained on this dataset: 6 (train_config 4 · card 2); first 2:" in text
    assert "u/m1 (" in text and "u/m2 (" not in text
