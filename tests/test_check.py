"""Tests for `robocensus check`: the report card, its fixes, the badge and the Hub fallback. No network."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

from robocensus import check, cli, featurediff, harvest

FIX = Path(__file__).parent / "fixtures"
INFO_V3 = json.loads((FIX / "info_v3.json").read_text())
CAM = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"],
       "info": {"video.codec": "av1"}}
SMALL = {**CAM, "shape": [240, 320, 3]}
CONVERT = "python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id="


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(self, request):
        raise AssertionError(f"real network call in a test: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


def info(cams: dict[str, dict] | None = None, **top) -> dict:
    out = copy.deepcopy(INFO_V3)
    out["features"] = {k: v for k, v in out["features"].items() if not k.startswith("observation.images.")}
    for key, value in (cams if cams is not None else {"wrist": CAM, "front": CAM}).items():
        out["features"][f"observation.images.{key}"] = value
    out.update(top)
    return out


def rec(repo_id: str, data: dict | None = None, **over) -> dict:
    parsed = harvest.parse_info(data or info())
    parsed.pop("total_tasks")
    return {"repo_id": repo_id, "loads_meta": True, "error": None, "downloads": None, "has_stats": True,
            "tasks": [f"pick the red cube ({repo_id})"], "n_tasks": 1, **parsed, **over}


def census() -> list[dict]:
    """A group of 6 (wrist + top), a group of 3 (wrist + front) and a group of 8 at a lower resolution."""
    top = [rec(f"top/{i}", info({"wrist": CAM, "top": CAM}), downloads=600 - i) for i in range(6)]
    front = [rec(f"front/{i}", info({"wrist": CAM, "front": CAM}), downloads=10 + i) for i in range(3)]
    small = [rec(f"small/{i}", info({"wrist": CAM, "front": SMALL})) for i in range(8)]
    return [*top, *front, *small]


STATE = {"camera_naming": {"robot_types": [
    {"robot_type": "so101_follower", "datasets": 17, "most_common_set": ["observation.images.top",
                                                                         "observation.images.wrist"],
     "most_common_set_datasets": 11}]}}


def report(target: dict, records: list[dict] | None = None, source: str = "census") -> dict:
    return check.build_report(target, source, records if records is not None else [target, *census()], STATE)


def section(result: dict, name: str) -> dict:
    return next(s for s in result["sections"] if s["name"] == name)


# ------------------------------------------------------------------ sections


def test_member_of_a_group_passes_everything():
    result = report(rec("top/0", info({"wrist": CAM, "top": CAM})))
    assert [s["status"] for s in result["sections"]] == ["PASS"] * 6
    assert result["fixes"] == []
    assert result["summary"] == "No fixes: merge-ready with 5 partners."
    merge = section(result, "merge")
    assert merge["data"]["exact_partners"] == ["top/1", "top/2", "top/3", "top/4", "top/5"]  # by downloads


def test_a_member_of_a_small_group_is_told_about_a_larger_rename_group():
    merge = section(report(rec("front/0", info({"wrist": CAM, "front": CAM}))), "merge")
    assert merge["status"] == "FIX"
    assert "Rename observation.images.front → observation.images.top to match a group of 6" in merge["lines"][0]


def test_rename_only_is_a_fix_with_the_exact_mapping_and_no_invented_command():
    result = report(rec("me/t", info({"wrist": CAM, "cam_high": CAM})))
    merge = section(result, "merge")
    assert merge["status"] == "FIX"
    text = "\n".join(merge["lines"])
    assert ("Rename observation.images.cam_high → observation.images.top to match a group of 6 datasets "
            "(e.g. top/0, top/1, top/2)") in text
    assert "lerobot 0.7.1 has no rename operation; checked in lerobot/scripts/lerobot_edit_dataset.py:280-349" in text
    assert "lerobot-edit-dataset --operation.type rename" not in text
    assert result["summary"] == "1 fix: rename 1 camera key to join 6 datasets."
    # the largest group overall is the lower-resolution one, and the card says why it is out of reach
    assert "Largest so101_follower group at 30 fps: 8 datasets" in text
    assert "camera resolution or format differs" in text and "[240, 320, 3]" in text


def test_ambiguous_mapping_is_reported_not_guessed():
    group = [rec(f"g/{i}", info({"top": CAM, "side": CAM})) for i in range(5)]
    target = rec("me/t", info({"left": CAM, "right": CAM}))
    merge = section(report(target, [target, *group]), "merge")
    assert merge["status"] == "FIX"
    text = "\n".join(merge["lines"])
    assert "ambiguous" in text
    assert "observation.images.left, observation.images.right" in text and "→" not in text.split("ambiguous")[0]
    assert merge["data"]["nearest"]["best_rename"]["ambiguous"] == [
        {"yours": ["observation.images.left", "observation.images.right"],
         "group": ["observation.images.side", "observation.images.top"]}]


def test_resolution_difference_is_info_not_a_rename():
    target = rec("me/t", info({"wrist": CAM, "front": {**CAM, "shape": [720, 1280, 3]}}))
    merge = section(report(target), "merge")
    assert merge["status"] == "INFO"
    text = "\n".join(merge["lines"])
    assert "Rename" not in text and "no rename operation" not in text
    assert "[720, 1280, 3] vs [240, 320, 3]" in text


def test_v21_dataset_gets_the_conversion_command_and_badge():
    target = rec("me/old", info(codebase_version="v2.1"))
    result = report(target)
    fmt = section(result, "format")
    assert fmt["status"] == "FIX" and fmt["fix"] == "convert to v3.0"
    assert CONVERT + "me/old" in fmt["lines"]
    assert any("--push-to-hub=false" in line for line in fmt["lines"])
    merge = section(result, "merge")
    assert merge["status"] == "INFO" and len(merge["lines"]) == 1  # merge waits for the conversion
    assert merge["data"]["nearest"] is None
    assert result["summary"].startswith("1 fix: convert to v3.0")
    assert check.badge(result) == ("[![RoboCensus: convert to v3 first](https://img.shields.io/badge/"
                                   "RoboCensus-convert%20to%20v3%20first-orange)]"
                                   "(https://github.com/izaguirre97/robocensus)")


def test_v20_dataset_says_there_is_no_converter_in_0_7_1():
    fmt = section(report(rec("me/older", info(codebase_version="v2.0"))), "format")
    assert fmt["status"] == "FIX" and any("only converts v2.1" in line for line in fmt["lines"])


def test_uninformative_tasks_fix_uses_modify_tasks_and_mentions_annotate_honestly():
    target = rec("me/t", tasks=["test", "Up"], n_tasks=2)
    tasks = section(report(target), "tasks")
    assert tasks["status"] == "FIX"
    text = "\n".join(tasks["lines"])
    assert "write a task that says what the robot does (verb + object)" in text.lower()
    assert ('lerobot-edit-dataset --repo_id me/t --operation.type modify_tasks '
            '--operation.new_task "<what the robot does>" --push_to_hub true') in text
    assert "lerobot-annotate" in text and "does not replace the task string" in text
    assert "'test': uninformative" in text and "'Up': uninformative" in text


def test_some_uninformative_tasks_are_info_and_no_tasks_is_not_measured():
    mixed = section(report(rec("me/t", tasks=["test", "pick the red cube"], n_tasks=2)), "tasks")
    assert mixed["status"] == "INFO"
    unread = section(report(rec("me/u", tasks=[], n_tasks=0, error="tasks file not found")), "tasks")
    assert unread["status"] == "INFO" and "not measured yet" in unread["lines"][0]


def test_missing_stats_and_unreadable_meta():
    assert section(report(rec("me/t", has_stats=False)), "stats")["status"] == "FIX"
    assert "not measured yet" in section(report(rec("me/t", has_stats=None)), "stats")["lines"][0]
    broken = rec("me/b", loads_meta=False, error="meta/info.json: malformed (JSONDecodeError)",
                 features_merge_key=None, feature_hashes=None, codebase_version=None)
    result = report(broken)
    assert section(result, "metadata")["status"] == "FIX"
    assert all(section(result, n)["status"] == "INFO" for n in ("format", "stats", "tasks", "merge"))


def test_camera_naming_compares_with_the_most_common_set():
    same = section(report(rec("top/0", info({"wrist": CAM, "top": CAM}))), "naming")
    assert same["status"] == "PASS" and "11 of 17" in same["lines"][0]
    other = section(report(rec("me/t", info({"wrist": CAM, "front": CAM}))), "naming")
    assert other["status"] == "INFO" and "observation.images.top" in "\n".join(other["lines"])
    koch = section(report(rec("me/k", robot_type="koch")), "naming")
    assert "not measured yet" in koch["lines"][0]


def test_badges():
    member = report(rec("top/0", info({"wrist": CAM, "top": CAM})))
    assert "RoboCensus-merge--ready%20%C2%B7%205%20partners-brightgreen" in check.badge(member)
    rename = report(rec("me/t", info({"wrist": CAM, "cam_high": CAM})))
    assert "rename%20cameras%20%C2%B7%20join%206-yellow" in check.badge(rename)
    alone = report(rec("me/alone", robot_type="koch"))
    assert "no%20merge%20partner%20yet-lightgrey" in check.badge(alone)
    assert check.shields_escape("a-b_c d") == "a--b__c%20d"


def test_never_claims_training_value():
    text = check.render_text(report(rec("me/t", info({"wrist": CAM, "cam_high": CAM}))))
    assert text.rstrip().endswith("Training utility: not measured.")
    for claim in ("better policy", "improves", "will train", "guaranteed"):
        assert claim not in text


# ------------------------------------------------------------------ CLI


def _files(tmp_path: Path, records: list[dict]) -> dict[str, Path]:
    paths = {"records": tmp_path / "census.jsonl", "state": tmp_path / "state.json"}
    paths["records"].write_text("".join(json.dumps(r) + "\n" for r in records))
    paths["state"].write_text(json.dumps(STATE))
    return paths


def _cli(paths: dict[str, Path], *extra: str) -> int:
    return cli.main(["check", *extra, "--records", str(paths["records"]), "--state", str(paths["state"])])


def _no_hub(monkeypatch) -> None:
    def make():
        raise AssertionError("the Hub must not be read")

    monkeypatch.setattr(check, "_make_hub", make)


def test_cli_census_target_json_and_badge(tmp_path, monkeypatch, capsys):
    _no_hub(monkeypatch)
    out = tmp_path / "card.json"
    records = [rec("me/t", info({"wrist": CAM, "cam_high": CAM})), *census()]
    assert _cli(_files(tmp_path, records), "Me/T", "--json", str(out), "--badge") == 0
    text = capsys.readouterr().out
    assert text.splitlines()[0] == "RoboCensus check: me/t  (census record)"
    assert text.splitlines()[1] == "1 fix: rename 1 camera key to join 6 datasets."
    assert "[FIX ] Merge" in text and "[PASS] Format" in text
    assert "[![RoboCensus: rename cameras · join 6]" in text
    data = json.loads(out.read_text())
    assert data["schema"] == "robocensus.check/v1" and data["lerobot_version"] == "0.7.1"
    assert data["badge"]["message"] == "rename cameras · join 6"


def test_cli_offline_missing_repo_fails_without_fetching(tmp_path, monkeypatch, capsys):
    _no_hub(monkeypatch)
    assert _cli(_files(tmp_path, census()), "zed/new_dataset", "--offline") == 1
    err = capsys.readouterr().err
    assert "not in the census" in err and "nothing was fetched" in err


@pytest.mark.parametrize("bad", ["not-a-repo", "a/b c", "../etc", "a/b;rm -rf ~"])
def test_cli_invalid_repo_id(tmp_path, monkeypatch, capsys, bad):
    _no_hub(monkeypatch)
    assert _cli(_files(tmp_path, census()), bad) == 2
    assert "invalid repo id" in capsys.readouterr().err


def _fake_hub(monkeypatch, files: dict[str, bytes], status: int = 200) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = "/".join(request.url.path.split("/")[6:])  # /datasets/<owner>/<name>/resolve/<rev>/<path>
        if status != 200:
            return httpx.Response(status, headers={"x-error-code": "RepoNotFound"})
        body = files.get(path)
        if body is None:
            return httpx.Response(404, headers={"x-error-code": "EntryNotFound"})
        return httpx.Response(200, content=b"" if request.method == "HEAD" else body,
                              headers={"x-repo-commit": "abc123def4567890"})

    def make() -> harvest.Hub:
        limiter = harvest.RateLimiter(sleep=lambda _s: None, clock=lambda: 0.0)
        return harvest.Hub(harvest.make_client(httpx.MockTransport(handler)), limiter)

    monkeypatch.setattr(check, "_make_hub", make)
    return seen


def test_cli_non_census_target_is_read_from_the_hub(tmp_path, monkeypatch, capsys):
    files = {"meta/info.json": json.dumps(info({"wrist": CAM, "cam_high": CAM})).encode(),
             "meta/tasks.parquet": (FIX / "tasks_v3.parquet").read_bytes(), "meta/stats.json": b"{}"}
    seen = _fake_hub(monkeypatch, files)
    out = tmp_path / "hub.json"
    assert _cli(_files(tmp_path, census()), "zed/new_dataset", "--json", str(out)) == 0
    # info.json at main, then the tasks file and the stats file at the commit it came from
    assert {(r.method, *r.url.path.split("/")[5:]) for r in seen} == {
        ("GET", "main", "meta", "info.json"), ("GET", "abc123def4567890", "meta", "tasks.parquet"),
        ("HEAD", "abc123def4567890", "meta", "stats.json")}
    assert all("authorization" not in r.headers for r in seen)
    data = json.loads(out.read_text())
    assert data["target"]["source"] == "hub" and data["target"]["revision"] == "abc123def4567890"
    assert section(data, "stats")["status"] == "PASS"
    assert section(data, "tasks")["status"] == "PASS"
    assert section(data, "merge")["status"] == "FIX"
    text = capsys.readouterr()
    assert "not in the census; read from the Hub at main (commit abc123def456)" in text.out


def test_cli_non_census_target_not_on_the_hub(tmp_path, monkeypatch, capsys):
    _fake_hub(monkeypatch, {}, status=401)
    assert _cli(_files(tmp_path, census()), "zed/missing") == 1
    assert "no public dataset with this id" in capsys.readouterr().err


def test_cli_hub_target_with_malformed_info_gets_a_card(tmp_path, monkeypatch, capsys):
    _fake_hub(monkeypatch, {"meta/info.json": b"{not json"})
    assert _cli(_files(tmp_path, census()), "zed/broken") == 0
    out = capsys.readouterr().out
    assert "[FIX ] Metadata" in out and "not valid JSON" in out


def test_kinds_have_labels():
    assert set(featurediff.KIND_LABELS) == set(featurediff.KIND_ORDER)


def test_no_rename_fix_that_calls_a_wrist_camera_a_front_camera():
    group = [rec(f"g/{i}", info({"front": CAM})) for i in range(6)]
    target = rec("me/w", info({"wrist": CAM}))
    merge = section(report(target, [target, *group]), "merge")
    assert merge["status"] == "INFO" and not merge["lines"][0].startswith("Rename")
    text = "\n".join(merge["lines"])
    assert "a rename would give a wrist-camera key a scene-camera name" in text
    assert "observation.images.wrist → observation.images.front: the key names say a wrist camera" in text
    assert "renames needed too" not in text


def test_ambiguity_note_says_when_a_camera_has_no_counterpart():
    from robocensus.checkmerge import _ambiguity_note

    even = {"yours": ["a.top", "a.side"], "group": ["g.x", "g.y"]}
    uneven = {"yours": ["a.wrist"], "group": ["g.ego", "g.ext"]}
    assert _ambiguity_note(even) == "same format; the key names do not say which is which"
    assert _ambiguity_note(uneven) == ("same format; 1 of yours vs 2 of the group's, so 1 has no "
                                       "counterpart, and the key names do not say which is which")
    three = {"yours": ["a.x"], "group": ["g.1", "g.2", "g.3"]}
    assert "so 2 have no counterpart" in _ambiguity_note(three)


def test_a_partner_with_the_same_counts_and_no_task_list_is_named_as_a_possible_copy():
    target = rec("me/orig", info({"wrist": CAM, "top": CAM}))
    reupload = rec("you/reupload", info({"wrist": CAM, "top": CAM}), tasks=None, n_tasks=None)
    result = report(target, records=[target, reupload])
    assert result["summary"] == "No fixes: merge-ready with 1 partner (1 is possibly a re-upload of the same data)."
    assert "%281%20possible%20copy%29" in check.badge(result)
    assert "[dup?]" in check.render_text(result)


def test_check_searches_the_hub_scan_for_partners_and_says_so(tmp_path, capsys, monkeypatch):
    from robocensus import hubscan, partners

    target = rec("me/orig", info({"wrist": CAM, "top": CAM}), total_episodes=9)
    records = tmp_path / "census.jsonl"
    records.write_text(json.dumps(target) + "\n", encoding="utf-8")
    scan = tmp_path / "hub-facts.jsonl.gz"
    hubscan.write_rows(scan, [{**rec("far/away", info({"wrist": CAM, "top": CAM})), "loads_meta": True}])
    monkeypatch.setattr(partners, "_make_hub", lambda: (_ for _ in ()).throw(AssertionError("no Hub")))
    code = cli.main(["check", "me/orig", "--records", str(records), "--state", str(tmp_path / "none.json"),
                     "--hub-facts", str(scan), "--offline"])
    out = capsys.readouterr().out
    assert code == 0 and "Exact partners today: 1" in out and "far/away" in out
    assert "Merge partners searched in 2 datasets (1 census records and 1 more from the Hub scan)" in out
