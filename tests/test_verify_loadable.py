"""verify_loadable.py without lerobot installed: report shape and caps (no network)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from robocensus import mix

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "verify_loadable.py"


@pytest.fixture(scope="module")
def vl():
    spec = importlib.util.spec_from_file_location("verify_loadable", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_loadable"] = module
    spec.loader.exec_module(module)
    return module


def test_repo_ids_are_deduped_and_capped(vl, tmp_path):
    f = tmp_path / "ids.txt"
    f.write_text("# comment\na/b\nc/d  # trailing\n\na/b\n")
    args = vl.argparse.Namespace(repo_ids="e/f, a/b", repo_ids_file=str(f), max=100)
    assert vl.read_repo_ids(args) == ["e/f", "a/b", "c/d"]
    many = vl.argparse.Namespace(repo_ids=" ".join(f"u/r{i}" for i in range(60)), repo_ids_file=None, max=100)
    assert len(vl.read_repo_ids(many)) == vl.HARD_CAP


@pytest.mark.skipif(importlib.util.find_spec("lerobot") is not None, reason="lerobot installed")
def test_report_without_lerobot_feeds_mix(vl, tmp_path):
    out = tmp_path / "loadable.json"
    assert vl.main(["--repo-ids", "alice/so101_a", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["lerobot_version"] == "not installed"
    assert report["checked"] == 1 and report["passed"] == 0
    res = report["results"][0]
    assert res["ok"] is False and "import lerobot failed" in res["error"]
    rec = {"repo_id": "alice/so101_a", "loads_meta": True, "codebase_version": "v3.0", "robot_type": "so101",
           "fps": 30, "cameras": {}, "state_dim": 6, "action_dim": 6, "joint_names": None}
    plan = mix.plan_mix([rec], user="me", name="m", loadable=report)
    assert plan["excluded"][0]["reason"] == "failed_load_check"
