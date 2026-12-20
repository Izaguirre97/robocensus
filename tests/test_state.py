"""Offline tests for robocensus.state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from robocensus import harvest, state


def _fact(repo: str, **kw: object) -> dict:
    base = harvest.empty_facts(repo, "r", None)
    base.update(loads_meta=True, codebase_version="v3.0", robot_type="so101_follower", fps=30,
                total_episodes=50, total_frames=1000, has_stats=True, tasks=["pick the red cube"],
                n_tasks=1, cameras={"observation.images.wrist": [480, 640, 3]}, license_declared="mit")
    base.update(kw)
    return base


FACTS = [
    _fact("a/1"),
    _fact("a/2", tasks=["test"], has_stats=False, cameras={"observation.images.top": [1, 1, 3]}),
    _fact("a/3", tasks=["", "task desc"], total_episodes=2, license_declared=None),
    _fact("a/4", robot_type="unknown", cameras={}),
    harvest.empty_facts("a/5", None, "meta/info.json: HTTP 404 (not found)"),
    harvest.empty_facts("a/6", None, "meta/info.json: HTTP 401 (gated or private)"),
    _fact("a/7"),
    _fact("a/8"),
]
DATASETS = [{"repo_id": f"a/{i}", "downloads": i, "likes": 0, "last_modified": None,
             "tags": ["LeRobot", "license:mit"] if i % 2 else ["LeRobot"]} for i in range(1, 9)]


@pytest.mark.parametrize(("task", "bad"), [
    # empty, a single token, a placeholder (alone, + "task", + digits), no letters
    ("", True), ("   ", True), ("Up", True), ("Hold", True), ("test", True), ("default", True),
    ("Task desc", True), ("<task>", True), ("{task}", True), ("task_3", True), ("test1", True),
    ("task 2", True), ("Test 1", True), ("dummy task", True), ("1", True), ("123 456", True),
    ("→ →", True), ("ClutterPickCubeTask", True), ("消", True),
    # two or more tokens after splitting on whitespace, "_" and "-"
    ("Fold towels.", False), ("Assemble puzzle", False), ("Pack container", False), ("Hanoi tower.", False),
    ("pick_cube", False), ("pick-and-place", False), ("pick cube", False), ("Pick the red cube", False),
    ("Put the blue block in the green bowl", False), ("NutAssemblySquare_Panda", False),
    # Chinese / Japanese: each character is a token; a dict literal is not a template marker
    ("将平铺的毛巾对折一次", False), ("サーボモーターの箱をシルバーの箱に入れる", False),
    ("{'Stack the cubes in this order': 'white, orange, then blue'}", False),
])
def test_uninformative_rule(task: str, bad: bool) -> None:
    assert state.is_uninformative(task) is bad


def test_rule_text_matches_the_rule() -> None:
    rule = state.build_state(DATASETS, FACTS)["tasks"]["rule"]
    assert rule == state.UNINFORMATIVE_RULE
    for phrase in ("empty", "single token", "`_` and `-`", "placeholder", "`test1`", "no letters",
                   "every task string"):
        assert phrase in rule
    assert "2 words" not in rule and "three words" not in rule


def test_short_real_tasks_are_not_flagged() -> None:
    facts = [_fact("b/1", tasks=["Fold towels."]), _fact("b/2", tasks=["pick_cube"]),
             _fact("b/3", tasks=["test1", "Up"]), _fact("b/4", tasks=["Hanoi tower.", "test"])]
    tasks = state.build_state(DATASETS, facts)["tasks"]
    assert tasks["all_tasks_uninformative"] == state.share(1, 4)  # only b/3
    assert tasks["top_uninformative_strings"] == [["test1", 1]]


def test_share_and_quantiles() -> None:
    assert state.share(1, 4) == {"k": 1, "n": 4, "pct": 25.0}
    assert state.share(0, 0)["pct"] is None
    q = state.quantiles([5, 1, 3])
    assert (q["p0"], q["p50"], q["p100"], q["sum"]) == (1, 3, 5, 9)


def test_build_state_counts_with_denominators() -> None:
    s = state.build_state(DATASETS, FACTS, {"harvested_at": "2026-12-20T00:00:00Z"},
                          {f"a/{i}": "top" if i < 5 else "family" for i in range(1, 9)})
    assert s["harvested"] == 8
    assert s["meta_readable"] == state.share(6, 8)
    assert s["read_ok"] == state.share(6, 8)
    assert s["outcomes"] == {"gated_or_private": 1, "info_json_missing": 1, "ok": 6}
    assert s["has_stats"] == state.share(5, 6)
    assert s["robot_type_declared"] == state.share(5, 6)
    assert s["tasks"]["all_tasks_uninformative"] == state.share(2, 6)
    assert s["tiny_datasets"] == state.share(1, 6)
    assert s["license_declared"] == state.share(5, 8)
    assert s["listing"]["license_tag"] == state.share(4, 8)
    assert s["headline"]["readable_with_stats_and_usable_task"] == state.share(4, 8)
    assert dict(map(tuple, s["camera_count"])) == {0: 1, 1: 5}
    naming = s["camera_naming"]["robot_types"][0]
    assert naming["robot_type"] == "so101_follower" and naming["distinct_camera_key_sets"] == 2
    assert naming["pairs_differ"] == state.share(4, 10)  # 5 datasets, one differs from the other four
    assert set(s["strata"]) == {"top", "family"}
    assert s["llm"] is None


def test_build_state_is_order_independent() -> None:
    assert state.build_state(DATASETS, FACTS) == state.build_state(DATASETS, list(reversed(FACTS)))


def test_llm_hook_adds_section_without_mutating() -> None:
    s = state.build_state(DATASETS, FACTS)
    out = state.add_llm_findings(s, [{"task_status": "usable", "rejected_fields": [], "served_model": "m"},
                                     {"task_status": "uninformative", "rejected_fields": ["x"],
                                      "served_model": "m"}])
    assert s["llm"] is None
    assert out["llm"]["task_status"]["usable"] == state.share(1, 2)
    assert state.add_llm_findings(s, None)["llm"] is None


def test_markdown_states_denominators_and_slice() -> None:
    meta = {"harvested_at": "2026-12-20T00:00:00Z",
            "slice": {"size": 8, "strata": {"top": 8}, "orgs": ["lerobot"], "top_n_by_downloads": 8,
                      "family_regex": "koch", "target": 8, "family_datasets_listed": 0}}
    md = state.render_markdown(state.build_state(DATASETS, FACTS, meta))
    assert "2026-12-20" in md and "6 of 8 (75.0%)" in md
    assert "RoboCensus" in md
    assert "Not measured yet" in md
    assert "`test`" in md
    assert "top 8 remaining" in md
    assert "by a fixed rule (placeholders, single words, no letters)" in md
    assert "cannot learn" not in md and "Fold towels" not in md


def test_markdown_shows_per_robot_camera_naming_next_to_pooled_share() -> None:
    md = state.render_markdown(state.build_state(DATASETS, FACTS))
    pooled = md.index("Same robot type, different camera keys: 4 of 10 (40.0%)")
    per_type = md.index("so101_follower: 2 camera-name sets across 5 datasets.")
    assert pooled < per_type < md.index("## Listing")
    assert "largest robot types hold 10 of 10 (100.0%) pairs" in md


def test_cli_run_writes_outputs(tmp_path: Path) -> None:
    harvest.write_jsonl(tmp_path / "datasets.jsonl", DATASETS)
    harvest.write_jsonl(tmp_path / "facts.jsonl", FACTS, harvest.FACT_KEYS)
    doc = tmp_path / "docs" / "state.md"
    code = state.run(argparse.Namespace(data_dir=tmp_path, doc=doc))
    assert code == 0
    assert json.loads((tmp_path / "state.json").read_text())["harvested"] == 8
    assert doc.read_text().startswith("# State of Open Robot Data")


def test_cli_run_without_facts_fails(tmp_path: Path) -> None:
    assert state.run(argparse.Namespace(data_dir=tmp_path, doc=tmp_path / "x.md")) == 1


def test_hub_estimate_combines_census_and_sample() -> None:
    strata = {"a/1": "top", "a/2": "top", "a/5": "random", "a/7": "random"}
    facts = [f for f in FACTS if f["repo_id"] in strata]
    est = state.hub_estimate(facts, strata, listed=12)
    assert (est["census"], est["sample"], est["rest"]) == (2, 2, 10)
    m = est["meta_readable"]
    assert m["census"] == state.share(2, 2) and m["sample"] == state.share(1, 2)
    assert m["pct"] == round(100 * (2 + 0.5 * 10) / 12, 1)
    assert m["ci95"][0] < m["pct"] < m["ci95"][1]
    assert state.hub_estimate(facts, {"a/1": "top"}, 12) is None


def test_hub_estimate_skipped_when_census_partly_harvested() -> None:
    strata = {"a/1": "top", "a/2": "top", "a/3": "family", "a/5": "random", "a/7": "random"}
    facts = [f for f in FACTS if f["repo_id"] in strata and f["repo_id"] != "a/3"]  # a/3 never harvested
    assert state.hub_estimate(facts, strata, listed=12) is None
    assert state.hub_estimate_skip_reason(facts, strata, 12) == (
        "census strata partly harvested: 2 of 3 datasets have facts")
    s = state.build_state(DATASETS, facts, None, strata)
    assert s["hub_estimate"] is None and "partly harvested" in s["hub_estimate_skipped"]
    assert "Not computed: census strata partly harvested" in state.render_markdown(s)


def test_merge_section_groups_by_robot_fps_and_key() -> None:
    facts = [_fact("m/1", features_merge_key="k1"), _fact("m/2", features_merge_key="k1"),
             _fact("m/3", features_merge_key="k2"), _fact("m/4", features_merge_key="k1", fps=10),
             _fact("m/5", features_merge_key=None)]
    m = state.merge_section(facts)
    assert m["keyed"] == state.share(4, 5)
    assert m["with_merge_partner"] == state.share(2, 4)
    assert m["groups_of_2_plus"] == 1 and m["largest_groups"] == [["so101_follower", "30", 2]]


# ------------------------------------------------------------------ merge.rename_only

_CAM = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]}
_WIDE = {**_CAM, "shape": [720, 1280, 3]}


def _keyed(repo: str, cams: dict[str, dict], **kw: object) -> dict:
    features = {"action": {"dtype": "float32", "shape": [6], "names": list("abcdef")},
                **{f"observation.images.{k}": v for k, v in cams.items()}}
    info = {"codebase_version": "v3.0", "robot_type": "so101_follower", "fps": 30, "features": features}
    parsed = harvest.parse_info(info)
    parsed.pop("total_tasks")
    return _fact(repo, **{**parsed, **kw})


RENAME_FACTS = [
    *[_keyed(f"g/{i}", {"wrist": _CAM, "top": _WIDE}) for i in range(5)],     # a group of 5
    _keyed("r/rename", {"wrist": _CAM, "cam_high": _WIDE}),                   # alone; one rename joins g/*
    _keyed("r/ambiguous", {"left": _CAM, "right": _CAM}),                     # alone; renames reach h/* only
    *[_keyed(f"h/{i}", {"a": _CAM, "b": _CAM}) for i in range(2)],            # a group of 2
    _keyed("r/resolution", {"wrist": _CAM, "top": _CAM}),                     # alone, other resolution
    _keyed("r/old", {"wrist": _CAM, "cam_high": _WIDE}, codebase_version="v2.1"),  # not counted: v2.1
    *[_keyed(f"k/{i}", {"wrist": _CAM, "x": _WIDE}, robot_type="koch") for i in range(3)],  # < 5 per type
]


def test_rename_only_counts_and_rule() -> None:
    ro = state.build_state(DATASETS, RENAME_FACTS)["merge"]["rename_only"]
    assert ro["datasets"] == 10 and ro["robot_types"] == 1  # 5 + 3 alone + 2; koch and v2.1 excluded
    assert ro["no_exact_partner"] == state.share(3, 10)
    assert ro["no_partner_rename_only"] == state.share(1, 10)
    assert ro["no_partner_rename_only_of_no_partner"] == state.share(1, 3)
    # only r/rename reaches a group of 5; r/ambiguous and r/resolution can only reach the group of 2
    assert ro["larger_group_rename_only"] == state.share(1, 10)
    assert ro["larger_group_ambiguous"] == state.share(0, 1)
    assert ro["by_robot_type"] == [{"robot_type": "so101_follower", "datasets": 10, "no_exact_partner": 3,
                                    "no_partner_rename_only": 1, "larger_group_rename_only": 1,
                                    "larger_group_ambiguous": 0}]
    for phrase in ("v3.x", "feature hashes", "camera keys", "at least 5", "no rename was done"):
        assert phrase in ro["rule"]


def test_rename_only_ambiguous_mapping_is_counted_and_flagged() -> None:
    facts = [*[_keyed(f"g/{i}", {"top": _CAM, "side": _CAM}) for i in range(5)],
             _keyed("r/two", {"left": _CAM, "right": _CAM})]
    ro = state.build_state(DATASETS, facts)["merge"]["rename_only"]
    assert ro["larger_group_rename_only"] == state.share(1, 6)
    assert ro["larger_group_ambiguous"] == state.share(1, 1)


def test_rename_only_in_markdown_and_most_common_set_count() -> None:
    s = state.build_state(DATASETS, RENAME_FACTS)
    md = state.render_markdown(s)
    assert "### One rename away" in md
    assert "1 of 10 (10.0%)" in md and "no rename operation" in md
    so101 = next(r for r in s["camera_naming"]["robot_types"] if r["robot_type"] == "so101_follower")
    assert so101["most_common_set_datasets"] == 6  # g/0-4 and r/resolution use wrist + top


def test_rename_only_never_counts_a_wrist_camera_renamed_to_a_scene_key() -> None:
    facts = [*[_keyed(f"g/{i}", {"front": _CAM}) for i in range(5)], _keyed("r/wrist", {"wrist": _CAM}),
             _keyed("r/cam", {"cam0": _CAM})]
    ro = state.build_state(DATASETS, facts)["merge"]["rename_only"]
    assert ro["no_partner_rename_only"] == state.share(1, 7)  # r/cam only
    assert "wrist camera" in ro["rule"]
