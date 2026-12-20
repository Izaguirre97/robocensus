"""Tests for robocensus.mix (no network)."""

from __future__ import annotations

import json
import shlex

import pytest

from robocensus import mix

SO101_CAMS = {"observation.images.front": [480, 640, 3], "observation.images.wrist": [480, 640, 3]}
SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def rec(repo_id: str, **over) -> dict:
    base = {
        "repo_id": repo_id,
        "loads_meta": True,
        "error": None,
        "codebase_version": "v3.0",
        "robot_type": "so101_follower",
        "fps": 30,
        "total_episodes": 10,
        "total_frames": 3000,
        "cameras": dict(SO101_CAMS),
        "state_dim": 6,
        "action_dim": 6,
        "joint_names": list(SO101_JOINTS),
        "tasks": ["Grab the red cube"],
        "n_tasks": 1,
        "task_status": "usable",
        "task_canonical": "pick red cube",
        "skill": "pick_place",
    }
    base.update(over)
    return base


@pytest.fixture
def records() -> list[dict]:
    return [
        rec("alice/so101_a"),
        rec("bob/so101_b", total_episodes=20, tasks=["pick red cube"]),
        rec("carol/so101_c", tasks=["Up"], task_status="uninformative", task_canonical=None),
        rec("dave/so101_cams", cameras={"observation.images.top": [480, 640, 3]}),
        rec("erin/so101_fps", fps=15),
        rec("frank/broken", loads_meta=False, error="404 info.json", robot_type=None, cameras={}),
        rec("gina/old", codebase_version="v2.1"),
        rec("hal/koch_a", robot_type="koch", total_episodes=5),
        rec("ivy/so101_dims", state_dim=7, action_dim=7, joint_names=SO101_JOINTS + ["extra"]),
    ]


def _excluded(plan: dict) -> dict[str, str]:
    return {e["repo_id"]: e["reason"] for e in plan["excluded"]}


def test_signature_ignores_order_of_camera_keys():
    a = rec("x/a", cameras={"b": [1, 2, 3], "a": [4, 5, 6]})
    b = rec("x/b", cameras={"a": [4, 5, 6], "b": [1, 2, 3]})
    assert mix.feature_signature(a) == mix.feature_signature(b)


def test_largest_compatible_group_is_chosen(records):
    plan = mix.plan_mix(records, user="me", name="so101-pick")
    included = [d["repo_id"] for d in plan["included"]]
    assert included == ["alice/so101_a", "bob/so101_b"]
    assert plan["signature"]["robot_type"] == "so101_follower"
    assert plan["totals"] == {"datasets": 2, "episodes": 30, "frames": 6000}


def test_every_excluded_dataset_has_a_reason(records):
    plan = mix.plan_mix(records, user="me", name="so101-pick")
    reasons = _excluded(plan)
    assert reasons == {
        "carol/so101_c": "uninformative_task",
        "dave/so101_cams": "different_cameras",
        "erin/so101_fps": "different_fps",
        "frank/broken": "meta_unreadable",
        "gina/old": "unsupported_codebase_version",
        "hal/koch_a": "different_robot_type",
        "ivy/so101_dims": "different_state_action",
    }
    assert all(e["detail"] for e in plan["excluded"])
    assert len(plan["included"]) + len(plan["excluded"]) == len(records)


def test_include_uninformative_keeps_them(records):
    plan = mix.plan_mix(records, user="me", name="m", include_uninformative=True)
    assert "carol/so101_c" in [d["repo_id"] for d in plan["included"]]


def test_robot_type_target_filters_group(records):
    plan = mix.plan_mix(records, user="me", name="koch-mix", robot_type="koch")
    assert [d["repo_id"] for d in plan["included"]] == ["hal/koch_a"]
    assert _excluded(plan)["alice/so101_a"] == "different_robot_type"


def test_skill_target_marks_others_off_target(records):
    recs = records + [rec("zed/so101_fold", skill="fold")]
    plan = mix.plan_mix(recs, user="me", name="m", skill="pick_place")
    assert _excluded(plan)["zed/so101_fold"] == "off_target"


def test_recipe_merge_then_rewrite_then_train(records):
    plan = mix.plan_mix(records, user="me", name="so101-pick")
    steps = plan["recipe"]["steps"]
    assert [s["name"] for s in steps] == ["merge", "rewrite_tasks", "train"]
    merge, rewrite, train = (shlex.split(s["command"]) for s in steps)
    assert merge[0] == "lerobot-edit-dataset"
    assert "--new_repo_id=me/so101-pick" in merge
    assert "--operation.type=merge" in merge
    assert "--operation.repo_ids=['alice/so101_a', 'bob/so101_b']" in merge
    assert "--push_to_hub=false" in merge
    assert rewrite[0] == "lerobot-edit-dataset"
    assert "--repo_id=me/so101-pick" in rewrite
    assert "--operation.type=modify_tasks" in rewrite
    repl = next(a for a in rewrite if a.startswith("--operation.task_replacements="))
    assert json.loads(repl.split("=", 1)[1]) == {"Grab the red cube": "pick red cube"}
    assert "--push_to_hub=true" in rewrite
    assert train[0] == "lerobot-train"
    assert "--dataset.repo_id=me/so101-pick" in train
    assert "--policy.path=lerobot/smolvla_base" in train
    assert "--policy.repo_id=me/so101-pick-policy" in train
    assert all(s["source_checked"] and s["source"] for s in steps)


def test_no_rewrite_step_when_tasks_already_canonical():
    recs = [rec("a/x", tasks=["pick red cube"]), rec("b/y", tasks=["pick red cube"])]
    plan = mix.plan_mix(recs, user="me", name="m")
    names = [s["name"] for s in plan["recipe"]["steps"]]
    assert names == ["merge", "train"]
    assert "--push_to_hub=true" in shlex.split(plan["recipe"]["steps"][0]["command"])


def test_conflicting_task_rewrite_is_skipped_with_caveat():
    recs = [
        rec("a/x", tasks=["do it"], task_canonical="pick red cube"),
        rec("b/y", tasks=["do it"], task_canonical="push blue block"),
    ]
    plan = mix.plan_mix(recs, user="me", name="m")
    assert [s["name"] for s in plan["recipe"]["steps"]] == ["merge", "train"]
    assert any("do it" in c for c in plan["caveats"])


def test_single_dataset_skips_merge():
    plan = mix.plan_mix([rec("a/x", tasks=["pick red cube"])], user="me", name="m")
    steps = plan["recipe"]["steps"]
    assert [s["name"] for s in steps] == ["train"]
    assert "--dataset.repo_id=a/x" in shlex.split(steps[0]["command"])


def test_empty_candidates_gives_empty_plan():
    plan = mix.plan_mix([rec("frank/broken", loads_meta=False, error="x")], user="me", name="m")
    assert plan["included"] == []
    assert plan["recipe"]["steps"] == []


def test_loadable_results_exclude_failures_and_stamp_date(records):
    loadable = {
        "lerobot_version": "0.7.1",
        "date": "2026-12-20",
        "results": [
            {"repo_id": "alice/so101_a", "ok": True, "error": None},
            {"repo_id": "bob/so101_b", "ok": False, "error": "decode error"},
        ],
    }
    plan = mix.plan_mix(records, user="me", name="m", loadable=loadable)
    assert [d["repo_id"] for d in plan["included"]] == ["alice/so101_a"]
    assert plan["included"][0]["loadable"] == "verified loadable on 2026-12-20 (lerobot 0.7.1)"
    assert _excluded(plan)["bob/so101_b"] == "failed_load_check"


def test_unverified_load_is_stated(records):
    plan = mix.plan_mix(records, user="me", name="m")
    assert all(d["loadable"] == "not verified" for d in plan["included"])
    assert plan["training_utility"] == "not measured"


@pytest.mark.parametrize("bad", ["", "a b", "x/y", "-rf"])
def test_invalid_names_rejected(records, bad):
    with pytest.raises(ValueError):
        mix.plan_mix(records, user="me", name=bad)
    with pytest.raises(ValueError):
        mix.plan_mix(records, user=bad, name="ok")


def test_policy_path_validated(records):
    with pytest.raises(ValueError):
        mix.plan_mix(records, user="me", name="m", policy_path="x; rm -rf /")


def test_render_text_mentions_unverified_parts(records):
    text = mix.render_text(mix.plan_mix(records, user="me", name="so101-pick"))
    assert "lerobot-edit-dataset" in text
    assert "not measured" in text
    assert "uninformative_task" in text


def test_cli_mix_writes_json(tmp_path, records, capsys):
    from robocensus import cli

    src = tmp_path / "census.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "plan.json"
    rc = cli.main(["mix", "--records", str(src), "--user", "me", "--name", "so101-pick", "--json", str(out)])
    assert rc == 0
    plan = json.loads(out.read_text())
    assert plan["target_repo_id"] == "me/so101-pick"
    assert "lerobot-train" in capsys.readouterr().out


def test_merge_list_uses_docstring_quoting(records):
    plan = mix.plan_mix(records, user="me", name="m")
    cmd = plan["recipe"]["steps"][0]["command"]
    assert "--operation.repo_ids=\"['alice/so101_a', 'bob/so101_b']\"" in cmd


@pytest.mark.parametrize(
    "repo_id",
    ["a/eval_x", "a/x_eval_y", "a/x-eval-y", "a/pi05_task_eval", "a/Eval.run", "a/x_evaluation", "a/eval2_x"],
)
def test_eval_rollouts_are_excluded(repo_id):
    recs = [rec(repo_id, tasks=["pick red cube"]), rec("a/demo", tasks=["pick red cube"])]
    plan = mix.plan_mix(recs, user="me", name="m")
    assert [d["repo_id"] for d in plan["included"]] == ["a/demo"]
    (ex,) = plan["excluded"]
    want = {"repo_id": repo_id, "reason": "eval_rollout", "detail": mix.EVAL_DETAIL}
    assert {k: ex[k] for k in want} == want
    assert ex["detail"] == "looks like a policy evaluation rollout, not demonstrations"


@pytest.mark.parametrize("repo_id", ["a/medieval_castle", "a/retrieval", "a/evaluator_free", "a/so101_pick"])
def test_eval_substring_inside_a_word_is_not_a_rollout(repo_id):
    assert not mix.looks_like_eval(repo_id)


def test_include_evals_keeps_rollouts():
    recs = [rec("a/eval_x", tasks=["pick red cube"]), rec("a/demo", tasks=["pick red cube"])]
    plan = mix.plan_mix(recs, user="me", name="m", include_evals=True)
    assert len(plan["included"]) == 2


def test_record_with_unsafe_repo_id_is_excluded():
    plan = mix.plan_mix([rec("a/x$(id)"), rec("b/y")], user="me", name="m")
    assert {e["repo_id"]: e["reason"] for e in plan["excluded"]} == {"a/x$(id)": "invalid_repo_id"}


def test_features_merge_key_splits_otherwise_identical_records():
    recs = [
        rec("a/x", tasks=["pick red cube"], features_merge_key="k1"),
        rec("b/y", tasks=["pick red cube"], features_merge_key="k1"),
        rec("c/z", tasks=["pick red cube"], features_merge_key="k2"),
    ]
    plan = mix.plan_mix(recs, user="me", name="m")
    assert [d["repo_id"] for d in plan["included"]] == ["a/x", "b/y"]
    assert plan["excluded"][0]["reason"] == "different_feature_schema"


def test_records_without_merge_key_still_group():
    plan = mix.plan_mix([rec("a/x"), rec("b/y")], user="me", name="m")
    assert plan["signature"]["merge_key"] is None
    assert len(plan["included"]) == 2


@pytest.mark.parametrize("repo_id", ["a/rollout_act_so101", "a/so101_rollouts", "a/x-rollout2-y"])
def test_rollout_names_are_eval_rollouts(repo_id):
    assert mix.looks_like_eval(repo_id)


def test_unlabelled_record_says_not_labelled_when_a_skill_is_asked():
    r = rec("a/raw", tasks=["pick red cube"])
    r.pop("skill", None)
    r.pop("task_status", None)
    plan = mix.plan_mix([r], user="me", name="m", skill="pick_place")
    assert plan["excluded"][0]["reason"] == "not_labelled"


def test_render_lists_only_same_robot_exclusions_and_no_merge_note_for_one_dataset():
    recs = [rec("a/demo", tasks=["pick red cube"]), {**rec("b/koch", tasks=["pick red cube"]), "robot_type": "koch"}]
    plan = mix.plan_mix(recs, user="me", name="m", robot_type=recs[0]["robot_type"])
    text = mix.render_text(plan)
    assert "b/koch" not in text and "Not considered: 1 datasets of other robot types" in text
    assert "one merge" not in text and "merge downloads" not in text


DUPES = {"groups": [{"candidates": ["alice/so101_a", "zed/so101_a_copy"],
                     "identical": [["alice/so101_a", "zed/so101_a_copy"]]}]}


def test_verified_identical_copy_is_excluded_once_and_kept_once(records):
    copy_rec = rec("zed/so101_a_copy")
    plan = mix.plan_mix([*records, copy_rec], user="me", name="m", robot_type="so101_follower",
                        duplicates=DUPES)
    included = [d["repo_id"] for d in plan["included"]]
    assert "alice/so101_a" in included and "zed/so101_a_copy" not in included
    entry = next(e for e in plan["excluded"] if e["repo_id"] == "zed/so101_a_copy")
    assert entry["reason"] == "identical_copy"
    assert "alice/so101_a" in entry["detail"] and "byte-identical" in entry["detail"]
    # the copy does not inflate the totals
    assert plan["totals"]["episodes"] == sum(d["episodes"] for d in plan["included"])


def test_identical_copy_kept_when_the_other_one_is_not_eligible(records):
    # the alphabetical first copy is an eval rollout, so the other copy stands
    dupes = {"groups": [{"identical": [["alice/eval_so101", "zed/so101_a_copy"]]}]}
    recs = [*records, rec("alice/eval_so101"), rec("zed/so101_a_copy")]
    plan = mix.plan_mix(recs, user="me", name="m", robot_type="so101_follower", duplicates=dupes)
    assert "zed/so101_a_copy" in [d["repo_id"] for d in plan["included"]]
    assert _excluded(plan)["alice/eval_so101"] == "eval_rollout"


def test_keeps_the_most_downloaded_copy(records):
    dupes = {"groups": [{"identical": [["alice/so101_a", "zed/so101_a_copy"]]}]}
    recs = [*records, rec("zed/so101_a_copy", downloads=900)]
    recs[0] = rec("alice/so101_a", downloads=3)
    plan = mix.plan_mix(recs, user="me", name="m", robot_type="so101_follower", duplicates=dupes)
    assert _excluded(plan)["alice/so101_a"] == "identical_copy"


def test_no_duplicates_file_changes_nothing(records):
    a = mix.plan_mix(records, user="me", name="m")
    b = mix.plan_mix(records, user="me", name="m", duplicates=None)
    assert a == b


def test_text_summarises_same_robot_exclusions_by_reason(records):
    plan = mix.plan_mix(records, user="me", name="m", robot_type="so101_follower")
    text = mix.render_text(plan)
    line = next(x for x in text.splitlines() if x.startswith("  by reason: "))
    # most frequent first, then by name; other robot types are not counted here
    same = [e["reason"] for e in plan["excluded"] if e["robot_type"] == "so101_follower"]
    for reason in set(same):
        assert f"{reason} {same.count(reason)}" in line
    assert "different_robot_type" not in line


# --- --convert-v21: v2.1 datasets as lerobot's official converter would leave them (data/conversion.json)

CONV_KEY = "k-converted"


def _conv_records():
    return [
        rec("alice/v3_conv", features_merge_key=CONV_KEY),           # v3.0 that carries the conversion marker
        rec("bob/old_tagged", codebase_version="v2.1", features_merge_key="k-v21-b"),
        rec("carol/old_untagged", codebase_version="v2.1", features_merge_key="k-v21-c"),
        rec("dave/old_unscanned", codebase_version="v2.1", features_merge_key="k-v21-d"),
        rec("erin/eval_old", codebase_version="v2.1", features_merge_key="k-v21-e"),
    ]


CONVERSION = {"rows": {
    "bob/old_tagged": {"m": False, "kc": CONV_KEY, "kn": "x", "t": True},
    "carol/old_untagged": {"m": False, "kc": CONV_KEY, "kn": "x", "t": False},
    "erin/eval_old": {"m": False, "kc": CONV_KEY, "kn": "x", "t": True},
}}


def test_without_convert_flag_v21_stays_excluded():
    plan = mix.plan_mix(_conv_records(), user="me", name="m", robot_type="so101_follower")
    assert _excluded(plan)["bob/old_tagged"] == "unsupported_codebase_version"


def test_convert_v21_includes_tagged_v21_with_its_converted_key():
    plan = mix.plan_mix(_conv_records(), user="me", name="m", robot_type="so101_follower", conversion=CONVERSION)
    included = {d["repo_id"]: d for d in plan["included"]}
    assert set(included) == {"alice/v3_conv", "bob/old_tagged"}
    assert included["bob/old_tagged"]["converted_from"] == "v2.1"
    assert "official converter" in included["bob/old_tagged"]["loadable"]
    ex = _excluded(plan)
    assert ex["carol/old_untagged"] == "v21_no_tag"
    assert ex["dave/old_unscanned"] == "unsupported_codebase_version"
    assert ex["erin/eval_old"] == "eval_rollout"  # other checks still apply after conversion
    steps = plan["recipe"]["steps"]
    assert [s["name"] for s in steps][:2] == ["convert", "merge"]
    assert steps[0]["argv"] == ["python", "-m", "lerobot.scripts.convert_dataset_v21_to_v30",
                                "--repo-id=bob/old_tagged", "--push-to-hub=false"]
    assert "convert_dataset_v21_to_v30.py" in steps[0]["source"]
    assert any("--push-to-hub=false" in c and "write access" in c for c in plan["caveats"])


def test_convert_text_says_how_many_are_converted():
    plan = mix.plan_mix(_conv_records(), user="me", name="m", robot_type="so101_follower", conversion=CONVERSION)
    text = mix.render_text(plan)
    assert "1 converted from v2.1" in text


def test_cli_convert_v21_reads_conversion_file(tmp_path, capsys):
    from robocensus import cli

    src = tmp_path / "census.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in _conv_records()), encoding="utf-8")
    conv = tmp_path / "conversion.json"
    conv.write_text(json.dumps(CONVERSION), encoding="utf-8")
    out = tmp_path / "plan.json"
    rc = cli.main(["mix", "--records", str(src), "--user", "me", "--name", "m", "--robot-type", "so101_follower",
                   "--duplicates", str(tmp_path / "none.json"), "--convert-v21", "--conversion", str(conv),
                   "--json", str(out)])
    assert rc == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert {d["repo_id"] for d in plan["included"]} == {"alice/v3_conv", "bob/old_tagged"}
    assert "1 converted from v2.1" in capsys.readouterr().out


def test_cli_convert_v21_without_conversion_file_is_a_clear_error(tmp_path, capsys):
    from robocensus import cli

    src = tmp_path / "census.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in _conv_records()), encoding="utf-8")
    rc = cli.main(["mix", "--records", str(src), "--user", "me", "--name", "m", "--convert-v21",
                   "--conversion", str(tmp_path / "missing.json")])
    assert rc == 2
    assert "robocensus conversion" in capsys.readouterr().err
