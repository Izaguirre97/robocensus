"""Deterministic validator: the facts override the LLM."""
from __future__ import annotations

import jsonschema
import pytest

from robocensus.validate import (
    normalize_robot,
    record_schema,
    report,
    role_heuristic,
    text_can_support_label,
    validate_record,
)

FACT = {
    "repo_id": "fake-alice/so101-pick-cube",
    "robot_type": "so101_follower",
    "cameras": {"observation.images.wrist": [480, 640, 3], "observation.images.front": [480, 640, 3]},
    "tasks": ["Pick the red cube and place it in the bowl"],
    "card_excerpt": "",
    "license_declared": "apache-2.0",
}
GOOD = {
    "repo_id": FACT["repo_id"], "task_canonical": "pick red cube place in bowl", "task_status": "usable",
    "skill": "pick_place", "objects": ["red cube", "bowl"],
    "camera_roles": {"observation.images.wrist": "wrist", "observation.images.front": "scene"},
    "embodiment": "SO-101", "flags": [],
}


def test_good_record_passes_untouched():
    rec = validate_record(GOOD, FACT, "fake-model")
    assert rec["rejected_fields"] == [] and rec["flags"] == []
    assert rec["embodiment"] == "so101" and rec["task_status"] == "usable"
    jsonschema.validate(rec, record_schema())


def test_unknown_camera_key_dropped_and_missing_filled():
    raw = {**GOOD, "camera_roles": {"observation.images.wrist": "wrist", "observation.images.ghost": "scene"}}
    rec = validate_record(raw, FACT, "m")
    assert set(rec["camera_roles"]) == set(FACT["cameras"])
    assert rec["camera_roles"]["observation.images.front"] == "unknown"
    assert "camera_roles:observation.images.ghost" in rec["rejected_fields"]


def test_role_outside_enum_rejected():
    raw = {**GOOD, "camera_roles": {"observation.images.wrist": "gripper-ish", "observation.images.front": "scene"}}
    rec = validate_record(raw, FACT, "m")
    assert rec["camera_roles"]["observation.images.wrist"] == "unknown"
    assert "camera_roles:observation.images.wrist" in rec["rejected_fields"]


def test_role_disagreement_flagged_not_overridden():
    raw = {**GOOD, "camera_roles": {"observation.images.wrist": "scene", "observation.images.front": "scene"}}
    rec = validate_record(raw, FACT, "m")
    assert rec["camera_roles"]["observation.images.wrist"] == "scene"
    assert "camera_role_disagree:observation.images.wrist" in rec["flags"]


def test_skill_outside_list_becomes_other():
    rec = validate_record({**GOOD, "skill": "juggle"}, FACT, "m")
    assert rec["skill"] == "other" and "skill" in rec["rejected_fields"]


def test_embodiment_follows_declared_robot_type():
    rec = validate_record({**GOOD, "embodiment": "koch"}, FACT, "m")
    assert rec["embodiment"] == "so101"
    assert "embodiment" in rec["rejected_fields"] and "embodiment_mismatch" in rec["flags"]
    undeclared = {**FACT, "robot_type": None}
    # undeclared robot: the proposal must appear in the dataset's own text
    assert validate_record({**GOOD, "embodiment": "Koch"}, undeclared, "m")["embodiment"] is None
    named = {**undeclared, "card_excerpt": "Recorded on a Koch v1.1 arm."}
    assert validate_record({**GOOD, "embodiment": "Koch"}, named, "m")["embodiment"] == "koch"


def test_license_never_from_llm():
    rec = validate_record({**GOOD, "license": "mit"}, FACT, "m")
    assert "license" in rec["rejected_fields"] and "license" not in rec


def test_uninformative_forces_null_canonical():
    rec = validate_record({**GOOD, "task_status": "uninformative"}, FACT, "m")
    assert rec["task_canonical"] is None


def test_label_without_text_support_is_abstained():
    fact = {**FACT, "tasks": ["Up"], "card_excerpt": ""}
    rec = validate_record({**GOOD, "task_canonical": "lift arm up"}, fact, "m")
    assert rec["task_status"] == "uninformative" and rec["task_canonical"] is None
    assert "task_canonical" in rec["rejected_fields"] and "label_without_text_support" in rec["flags"]


def test_bad_status_and_empty_canonical():
    assert validate_record({**GOOD, "task_status": "great"}, FACT, "m")["rejected_fields"] == ["task_status"]
    rec = validate_record({**GOOD, "task_canonical": "  "}, FACT, "m")
    assert rec["task_status"] == "uninformative" and "task_canonical" in rec["rejected_fields"]


def test_objects_cleaned_and_non_list_rejected():
    rec = validate_record({**GOOD, "objects": ["Red  Cube", "red cube", 3, "BOWL"]}, FACT, "m")
    assert rec["objects"] == ["red cube", "bowl"]
    assert "objects" in validate_record({**GOOD, "objects": "cube"}, FACT, "m")["rejected_fields"]


def test_wrong_repo_id_rejected_and_fact_repo_kept():
    rec = validate_record({**GOOD, "repo_id": "other/x"}, FACT, "m")
    assert rec["repo_id"] == FACT["repo_id"] and "repo_id" in rec["rejected_fields"]


@pytest.mark.parametrize("key,role", [
    ("observation.images.wrist", "wrist"), ("observation.images.cam_left_wrist", "wrist"),
    ("observation.images.gripper", "wrist"), ("observation.images.front", "scene"),
    ("observation.images.cam_high", "scene"), ("observation.images.laptop", "scene"),
    ("observation.images.image", "unknown"),
])
def test_role_heuristic(key, role):
    assert role_heuristic(key) == role


@pytest.mark.parametrize("value,norm", [
    ("so101_follower", "so101"), ("SO-100", "so100"), ("so_100_follower", "so100"), ("koch", "koch"),
    ("unknown", None), (None, None), ("", None),
    # lerobot's generic SO-100/SO-101 names become the family value, never the bare "so"
    ("so_follower", "so_arm"), ("so_leader", "so_arm"), ("so", "so_arm"), ("SO arm", "so_arm"),
    ("so_arm", "so_arm"), ("lekiwi_client", "lekiwi"), ("lekiwi", "lekiwi"), ("koch_follower", "koch"),
])
def test_normalize_robot(value, norm):
    assert normalize_robot(value) == norm


def test_text_support():
    assert not text_can_support_label({"tasks": ["Up", "test"], "card_excerpt": ""})
    assert text_can_support_label({"tasks": ["fold towel"], "card_excerpt": ""})
    assert text_can_support_label({"tasks": ["Up"], "card_excerpt": "x" * 60})


@pytest.mark.parametrize("tasks,ok", [
    (["fold towels"], True), (["Fold towels."], True), (["pick_cube"], True), (["Up", "pick-and-place"], True),
    (["test1"], False), (["dummy task"], False), (["1"], False), (["Up"], False),
])
def test_text_support_uses_the_state_rule(tasks, ok):
    assert text_can_support_label({"tasks": tasks, "card_excerpt": ""}) is ok


def test_two_token_task_supports_a_label():
    fact = {**FACT, "tasks": ["pick_cube"], "card_excerpt": ""}
    rec = validate_record({**GOOD, "task_canonical": "pick cube"}, fact, "m")
    assert rec["task_status"] == "usable" and rec["task_canonical"] == "pick cube"
    assert "label_without_text_support" not in rec["flags"]


SO_FACT = {**FACT, "repo_id": "fake-bob/pick-cube", "robot_type": "so_follower", "tasks": ["pick the cube"]}


def test_so_follower_embodiment_is_the_family():
    rec = validate_record({**GOOD, "repo_id": SO_FACT["repo_id"], "embodiment": None}, SO_FACT, "m")
    assert rec["embodiment"] == "so_arm" and rec["rejected_fields"] == []


@pytest.mark.parametrize("where,text", [
    ("repo_id", "fake-bob/so101-pick-cube"), ("tasks", ["pick the cube with the SO-101"]),
    ("card_excerpt", "Recorded with an so_101 follower arm."),
])
def test_grounded_so_refinement_is_accepted(where, text):
    fact = {**SO_FACT, where: text}
    rec = validate_record({**GOOD, "repo_id": fact["repo_id"], "embodiment": "SO-101"}, fact, "m")
    assert rec["embodiment"] == "so101"
    assert "embodiment" not in rec["rejected_fields"] and rec["flags"] == []


def test_ungrounded_so_refinement_keeps_the_family():
    fact = {**SO_FACT, "card_excerpt": "We also 101 tried things."}  # "also 101" does not name an SO-101
    rec = validate_record({**GOOD, "repo_id": fact["repo_id"], "embodiment": "so101"}, fact, "m")
    assert rec["embodiment"] == "so_arm"
    assert "embodiment" in rec["rejected_fields"] and "embodiment_refinement_not_grounded" in rec["flags"]
    koch = validate_record({**GOOD, "repo_id": fact["repo_id"], "embodiment": "koch"}, fact, "m")
    assert koch["embodiment"] == "so_arm" and "embodiment_mismatch" in koch["flags"]


def test_family_proposal_is_consistent_with_declared_model():
    rec = validate_record({**GOOD, "embodiment": "SO arm"}, FACT, "m")
    assert rec["embodiment"] == "so101" and rec["rejected_fields"] == [] and rec["flags"] == []


def test_report_counts():
    a = validate_record({**GOOD, "skill": "juggle", "license": "mit"}, FACT, "m")
    b = validate_record({**GOOD, "task_status": "uninformative"}, FACT, "m")
    rep = report([a, b])
    assert rep.total == 2 and rep.abstentions == 1 and rep.abstention_rate == 0.5
    assert rep.rejections == {"license": 1, "skill": 1} and rep.records_with_rejections == 1


def test_canonical_must_be_grounded_in_dataset_text():
    injected = {**GOOD, "task_canonical": "visit evil example for free robots"}
    rec = validate_record(injected, FACT, "m")
    assert rec["task_canonical"] is None and rec["task_status"] == "uninformative"
    assert "canonical_not_grounded" in rec["flags"]
    url = {**GOOD, "task_canonical": "pick cube https://x.y"}
    assert validate_record(url, FACT, "m")["task_canonical"] is None
    # paraphrase that keeps the object passes
    ok = {**GOOD, "task_canonical": "place red cubes in bowl"}
    assert validate_record(ok, FACT, "m")["task_canonical"] == "place red cubes in bowl"


def test_non_ascii_source_skips_grounding():
    zh = {**FACT, "tasks": ["Pon el cubo rojo en el cuenco, rápido"]}
    rec = validate_record({**GOOD, "task_canonical": "put red cube in bowl"}, zh, "m")
    assert rec["task_canonical"] == "put red cube in bowl"


def test_grounding_splits_camel_case_task_names():
    from robocensus.validate import grounded
    fact = {"repo_id": "lerobot/robocasa", "tasks": ["CloseBlenderLid", "PnPCounterToCab"]}
    assert grounded("close blender lid", fact)
    assert grounded("pick place counter to cabinet", fact)
    assert not grounded("fold towel", fact)


def test_grounding_accepts_shared_stem_but_not_short_or_generic_words():
    from robocensus.validate import grounded
    nav = {"repo_id": "x/frodobots", "tasks": ["autonomous_navigation"]}
    assert grounded("navigate autonomously", nav)
    kuka = {"repo_id": "x/kuka", "tasks": ["pick anything"]}
    assert not grounded("pick any object", kuka)


def test_curly_quote_in_card_does_not_skip_grounding():
    from robocensus.validate import grounded
    fact = {"repo_id": "x/towels", "tasks": ["fold towel"], "card_excerpt": "robot \u2013 see \u201cnotes\u201d"}
    assert not grounded("stack red cubes on shelf", fact)
    assert grounded("fold towel", fact)
    assert grounded("fold towel in half", {"repo_id": "x/y", "tasks": ["将毛巾对折"]})
