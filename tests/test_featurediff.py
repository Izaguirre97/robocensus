"""Tests for robocensus.featurediff: exact camera renames from feature hashes, and what else separates two datasets."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from robocensus import featurediff, harvest

FIX = Path(__file__).parent / "fixtures"
INFO_V3 = json.loads((FIX / "info_v3.json").read_text())
CAM = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"],
       "info": {"video.codec": "av1", "video.pix_fmt": "yuv420p", "video.fps": 30}}


def info(cams: dict[str, dict] | None = None, **features: dict | None) -> dict:
    """INFO_V3 with its two cameras replaced by `cams` (key -> feature) and other features overridden."""
    out = copy.deepcopy(INFO_V3)
    for key in [k for k in out["features"] if k.startswith("observation.images.")]:
        del out["features"][key]
    for key, value in (cams if cams is not None else {"wrist": CAM, "front": CAM}).items():
        out["features"][f"observation.images.{key}"] = value
    for name, value in features.items():
        name = name.replace("__", ".")
        if value is None:
            out["features"].pop(name, None)
        else:
            out["features"][name] = value
    return out


def rec(repo_id: str, data: dict | None = None, **over) -> dict:
    parsed = harvest.parse_info(data or info())
    parsed.pop("total_tasks")
    return {"repo_id": repo_id, "loads_meta": True, "error": None, "downloads": None, **parsed, **over}


def cam(shape: list[int] | None = None, **video) -> dict:
    out = copy.deepcopy(CAM)
    if shape is not None:
        out["shape"] = shape
    out["info"].update(video)
    return out


SMALL = cam([240, 320, 3])
WIDE = cam([720, 1280, 3])


def test_identical_features_have_no_difference():
    c = featurediff.compare(rec("o/a"), rec("o/b"))
    assert c.kinds == () and c.renames == () and not c.rename_only


def test_single_rename_is_exact_and_unambiguous():
    target = rec("o/t", info({"wrist": CAM, "cam_high": WIDE}))
    group = rec("o/g", info({"wrist": CAM, "top": WIDE}))
    c = featurediff.compare(target, group)
    assert c.rename_only and c.kinds == (featurediff.CAMERA_RENAME,)
    assert [(r.source, r.target, r.basis) for r in c.renames] == [
        ("observation.images.cam_high", "observation.images.top", featurediff.BASIS_FORMAT)]
    assert c.ambiguous == ()


def test_two_same_shape_cameras_are_ambiguous_without_a_name_hint():
    target = rec("o/t", info({"left": CAM, "right": CAM}))
    group = rec("o/g", info({"top": CAM, "side": CAM}))
    c = featurediff.compare(target, group)
    assert c.rename_only and c.renames == ()
    assert c.ambiguous == ((("observation.images.left", "observation.images.right"),
                            ("observation.images.side", "observation.images.top")),)


def test_shared_name_token_settles_an_ambiguous_pair():
    target = rec("o/t", info({"cam_high": CAM, "cam_wrist": CAM}))
    group = rec("o/g", info({"top": CAM, "wrist": CAM}))
    c = featurediff.compare(target, group)
    assert c.rename_only and c.ambiguous == ()
    pairs = {(r.source, r.target): r.basis for r in c.renames}
    assert pairs == {("observation.images.cam_wrist", "observation.images.wrist"): featurediff.BASIS_NAME,
                     ("observation.images.cam_high", "observation.images.top"): featurediff.BASIS_LAST}


def test_left_right_wrist_names_pick_the_mutual_best_match():
    target = rec("o/t", info({"left_wrist": CAM, "right_wrist": CAM}))
    group = rec("o/g", info({"wrist_left": CAM, "wrist_right": CAM}))
    c = featurediff.compare(target, group)
    assert {(r.source, r.target) for r in c.renames} == {
        ("observation.images.left_wrist", "observation.images.wrist_left"),
        ("observation.images.right_wrist", "observation.images.wrist_right")}


def test_a_unique_role_settles_an_ambiguous_pair():
    target = rec("o/t", info({"gripper": CAM, "overview": CAM}))
    group = rec("o/g", info({"wrist": CAM, "top": CAM}))
    c = featurediff.compare(target, group)
    assert c.rename_only
    assert {(r.source, r.target): r.basis for r in c.renames} == {
        ("observation.images.gripper", "observation.images.wrist"): featurediff.BASIS_ROLE,
        ("observation.images.overview", "observation.images.top"): featurediff.BASIS_LAST}


def test_renaming_a_wrist_camera_to_a_scene_key_is_not_rename_only():
    target = rec("o/t", info({"wrist": CAM}))
    group = rec("o/g", info({"front": CAM}))
    c = featurediff.compare(target, group)
    assert c.kinds == (featurediff.CAMERA_RENAME, featurediff.ROLE_CONFLICT) and not c.rename_only
    assert "a wrist camera and a scene camera" in c.details[0]


def test_ambiguous_set_with_no_role_compatible_mapping_is_a_conflict():
    target = rec("o/t", info({"wrist_l": CAM, "wrist_r": CAM}))
    group = rec("o/g", info({"top": CAM, "side": CAM}))
    c = featurediff.compare(target, group)
    assert featurediff.ROLE_CONFLICT in c.kinds and not c.rename_only and c.ambiguous


def test_resolution_difference_is_not_a_rename():
    target = rec("o/t", info({"wrist": CAM, "front": SMALL}))
    group = rec("o/g", info({"wrist": CAM, "front": CAM}))
    c = featurediff.compare(target, group)
    assert c.kinds == (featurediff.CAMERA_SHAPE,) and not c.rename_only
    assert "observation.images.front" in c.details[0] and "[240, 320, 3] vs [480, 640, 3]" in c.details[0]


def test_codec_difference_is_hidden_from_the_recorded_fields_but_found():
    target = rec("o/t", info({"wrist": CAM, "front": cam(**{"video.codec": "h264"})}))
    group = rec("o/g")
    c = featurediff.compare(target, group)
    assert c.kinds == (featurediff.HIDDEN,) and not c.rename_only
    assert "observation.images.front" in c.details[0] and "codec" in c.details[0]


def test_rename_plus_resolution_is_reported_as_both():
    target = rec("o/t", info({"cam_wrist": CAM, "front": SMALL}))
    group = rec("o/g", info({"wrist": CAM, "front": CAM}))
    c = featurediff.compare(target, group)
    assert set(c.kinds) == {featurediff.CAMERA_RENAME, featurediff.CAMERA_SHAPE}
    assert [(r.source, r.target) for r in c.renames] == [("observation.images.cam_wrist",
                                                         "observation.images.wrist")]


def test_state_action_and_extra_missing_features():
    names7 = {"dtype": "float32", "shape": [7], "names": [f"j{i}" for i in range(7)]}
    target = rec("o/t", info(action=names7, observation__velocity={"dtype": "float32", "shape": [6], "names": None}))
    group = rec("o/g", info({"wrist": CAM, "front": CAM, "top": CAM}))
    c = featurediff.compare(target, group)
    assert set(c.kinds) == {featurediff.STATE_ACTION, featurediff.EXTRA_MISSING}
    text = " ".join(c.details)
    assert "action" in text and "dimension 7 vs 6" in text
    assert "observation.velocity" in text and "observation.images.top" in text


def test_missing_hashes_means_not_comparable():
    assert featurediff.compare(rec("o/t", feature_hashes=None), rec("o/g")) is None


def test_rename_only_matches_the_signature_rule():
    a = rec("o/a", info({"x": CAM, "y": WIDE}))
    b = rec("o/b", info({"p": WIDE, "q": CAM}))
    assert featurediff.rename_signature(a) == featurediff.rename_signature(b)
    assert featurediff.compare(a, b).rename_only
    c = rec("o/c", info({"p": WIDE, "q": SMALL}))
    assert featurediff.rename_signature(a) != featurediff.rename_signature(c)


# ------------------------------------------------------------------ groups


def _census() -> list[dict]:
    big = [rec(f"big/{i}", info({"wrist": CAM, "top": WIDE}), downloads=100 - i) for i in range(6)]
    mid = [rec(f"mid/{i}", info({"wrist": CAM, "front": CAM})) for i in range(3)]
    huge = [rec(f"huge/{i}", info({"wrist": CAM, "front": SMALL})) for i in range(8)]
    other_fps = [rec(f"fps/{i}", info({"wrist": CAM, "top": WIDE}), fps=15) for i in range(9)]
    old = [rec(f"old/{i}", info({"wrist": CAM, "top": WIDE}), codebase_version="v2.1") for i in range(9)]
    return [*big, *mid, *huge, *other_fps, *old]


def test_nearest_groups_reports_best_rename_and_largest_overall():
    target = rec("me/t", info({"wrist": CAM, "cam_high": WIDE}))
    out = featurediff.nearest_groups(target, [target, *_census()])
    assert out["exact_partners"] == 0
    best = out["best_rename"]
    assert best["datasets"] == 6 and best["renames"] == [
        {"from": "observation.images.cam_high", "to": "observation.images.top", "basis": featurediff.BASIS_FORMAT}]
    assert best["examples"][0] == "big/0"  # most downloaded first
    largest = out["largest"]
    assert largest["datasets"] == 8 and not largest["is_own_group"]
    assert featurediff.CAMERA_SHAPE in largest["kinds"]
    assert out["groups_compared"] == 3  # same robot_type and fps, v3.x only


def test_nearest_groups_own_group_and_fps_float_equality():
    target = rec("big/0", info({"wrist": CAM, "top": WIDE}), fps=30.0)
    out = featurediff.nearest_groups(target, _census())
    assert out["exact_partners"] == 5 and out["largest"]["is_own_group"] is False
    assert out["best_rename"] is None
