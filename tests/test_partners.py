"""Tests for robocensus.partners: census lookup, Hub fallback (httpx.MockTransport), errors, output.

No test reaches the network: an autouse fixture makes every real httpx transport raise.
"""
from __future__ import annotations

import copy
import json
import shlex
from pathlib import Path

import httpx
import pytest

from robocensus import cli, harvest, mix, partners

FIX = Path(__file__).parent / "fixtures"
INFO_V3 = json.loads((FIX / "info_v3.json").read_text())
PARITY = {"pairs_checked": 3160, "pairs_agree": 3160, "lerobot_version": "0.7.1"}
WORDING = ("lerobot 0.7.1's merge check would accept this group (same merge key; key parity with lerobot "
           "checked on 3,160 of 3,160 pairs)")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(self, request):
        raise AssertionError(f"real network call in a test: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


def _info(**features_over) -> dict:
    info = copy.deepcopy(INFO_V3)
    for name, value in features_over.items():
        name = name.replace("__", ".")
        if value is None:
            info["features"].pop(name, None)
        else:
            info["features"][name] = value
    return info


def rec(repo_id: str, info: dict | None = None, **over) -> dict:
    parsed = harvest.parse_info(info or INFO_V3)
    parsed.pop("total_tasks")
    # each census record has its own task text unless a test says otherwise (same counts + same tasks = [dup?])
    return {"repo_id": repo_id, "loads_meta": True, "error": None, "downloads": None, "tasks": [f"task {repo_id}"],
            **parsed, **over}


TOP_CAM = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]}
ACTION_F64 = {**INFO_V3["features"]["action"], "dtype": "float64"}


@pytest.fixture
def records() -> list[dict]:
    return [
        rec("alice/target"),
        rec("bob/partner_big"),
        rec("carol/partner_small"),
        rec("dave/old_v21", codebase_version="v2.1"),
        rec("erin/extra_cam", _info(observation__images__top=TOP_CAM)),
        rec("frank/float64", _info(action=ACTION_F64)),
        rec("gina/other_fps", fps=15),
        rec("hank/koch", robot_type="koch"),
        rec("ivy/broken", loads_meta=False, error="meta/info.json: HTTP 404 (not found)",
            features_merge_key=None),
        rec("jack/eval_so101", total_episodes=3),
    ]


DOWNLOADS = {"bob/partner_big": 500, "carol/partner_small": 10, "jack/eval_so101": 50, "alice/target": 7}


def _files(tmp_path: Path, records: list[dict]) -> dict[str, Path]:
    paths = {"records": tmp_path / "census.jsonl", "listing": tmp_path / "datasets.jsonl",
             "parity": tmp_path / "parity.json"}
    paths["records"].write_text("".join(json.dumps(r) + "\n" for r in records))
    paths["listing"].write_text("".join(json.dumps({"repo_id": k, "downloads": v}) + "\n"
                                        for k, v in DOWNLOADS.items()))
    paths["parity"].write_text(json.dumps(PARITY))
    return paths


def _cli(paths: dict[str, Path], *extra: str) -> int:
    return cli.main(["partners", *extra, "--records", str(paths["records"]),
                     "--listing", str(paths["listing"]), "--parity", str(paths["parity"]),
                     "--hub-facts", str(paths["records"].with_name("no-hub-scan.jsonl.gz"))])


def _fake_hub(monkeypatch, handler, sleeps: list[float] | None = None) -> list[httpx.Request]:
    seen: list[httpx.Request] = []
    sleeps = sleeps if sleeps is not None else []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def make() -> harvest.Hub:
        limiter = harvest.RateLimiter(sleep=sleeps.append, clock=lambda: 0.0)
        return harvest.Hub(harvest.make_client(httpx.MockTransport(wrapped)), limiter)

    monkeypatch.setattr(partners, "_make_hub", make)
    return seen


def _no_hub(monkeypatch) -> None:
    def make():
        raise AssertionError("the Hub must not be read")

    monkeypatch.setattr(partners, "_make_hub", make)


# ------------------------------------------------------------------ census hit


def test_census_hit_lists_partners_sorted_by_downloads(records):
    result = partners.find_partners(records[0], records, downloads=DOWNLOADS, parity=PARITY)
    assert [p["repo_id"] for p in result["partners"]] == ["bob/partner_big", "jack/eval_so101",
                                                          "carol/partner_small"]
    assert result["partners"][0] == {"repo_id": "bob/partner_big", "episodes": 50, "frames": 15000,
                                     "downloads": 500, "eval_like": False, "possible_duplicate_of": None,
                                     "identical_to": None}
    assert result["partners"][1]["eval_like"] is True
    assert result["target"]["source"] == "census" and result["target"]["downloads"] == 7
    assert result["merge_check"] == WORDING
    assert result["totals"] == {"partners": 3, "datasets_in_group": 4, "identical_copies": 0,
                                "episodes": 50 * 3 + 3, "frames": 15000 * 4, "near_misses": 2, "excluded_v2": 1,
                                "possible_duplicates": 0, "episodes_without_possible_duplicates": 50 * 3 + 3}
    assert result["training_utility"] == "not measured"
    # never partners: other fps, other robot, meta that does not load, the target itself
    ids = {p["repo_id"] for p in result["partners"] + result["near_misses"] + result["excluded_v2"]}
    assert not ids & {"alice/target", "gina/other_fps", "hank/koch", "ivy/broken"}


def test_cli_census_hit_prints_wording_and_never_reads_the_hub(tmp_path, records, monkeypatch, capsys):
    _no_hub(monkeypatch)
    assert _cli(_files(tmp_path, records), "alice/target") == 0
    out = capsys.readouterr().out
    assert "Target: alice/target  (census record)" in out
    assert WORDING + "." in out
    assert out.rstrip().endswith("Training utility: not measured.")
    assert "bob/partner_big" in out and "[eval?]" in out
    for claim in ("better policy", "improves", "will train"):
        assert claim not in out


def test_json_output(tmp_path, records, capsys):
    paths = _files(tmp_path, records)
    out = tmp_path / "partners.json"
    assert _cli(paths, "alice/target", "--json", str(out), "--offline") == 0
    data = json.loads(out.read_text())
    assert data["schema"] == "robocensus.partners/v1"
    assert data["lerobot_version"] == "0.7.1"
    assert data["target"]["repo_id"] == "alice/target" and data["target"]["merge_key"]
    assert data["partners"][0]["repo_id"] == "bob/partner_big"
    assert data["merge_check"] == WORDING
    assert data["recipe"] is None
    assert data["census_records"] == len(records)
    assert data["totals"]["partners"] == 3


# ------------------------------------------------------------------ Hub fallback


def test_hub_fetch_when_not_in_census(tmp_path, records, monkeypatch, capsys):
    body = json.dumps(INFO_V3).encode()
    seen = _fake_hub(monkeypatch,
                     lambda r: httpx.Response(200, content=body, headers={"x-repo-commit": "abc123"}))
    out = tmp_path / "hub.json"
    assert _cli(_files(tmp_path, records), "zed/new_dataset", "--json", str(out)) == 0
    assert [str(r.url) for r in seen] == [
        "https://huggingface.co/datasets/zed/new_dataset/resolve/main/meta/info.json"]
    assert "authorization" not in seen[0].headers  # public Hub, no token
    data = json.loads(out.read_text())
    assert data["target"]["source"] == "hub" and data["target"]["revision"] == "abc123"
    assert data["target"]["merge_key"] == harvest.features_merge_key(INFO_V3["features"])
    assert data["totals"]["partners"] == 4  # alice is a partner too now
    text = capsys.readouterr()
    assert "not in the census; read meta/info.json from the Hub at main (commit abc123)" in text.out
    assert "reading meta/info.json from the Hub" in text.err


def test_census_lookup_ignores_case_like_the_hub(tmp_path, records, monkeypatch, capsys):
    _no_hub(monkeypatch)
    out = tmp_path / "case.json"
    assert _cli(_files(tmp_path, records), "Alice/Target", "--json", str(out)) == 0
    data = json.loads(out.read_text())
    assert data["target"]["repo_id"] == "alice/target" and data["target"]["source"] == "census"
    assert "alice/target" not in {p["repo_id"] for p in data["partners"]}


def test_hub_target_is_never_its_own_partner(records):
    hub_copy = rec("ALICE/TARGET")
    result = partners.find_partners(hub_copy, records, source="hub")
    assert "alice/target" not in {p["repo_id"] for p in result["partners"]}


def test_offline_not_in_census_fails_without_fetching(tmp_path, records, monkeypatch, capsys):
    _no_hub(monkeypatch)
    assert _cli(_files(tmp_path, records), "zed/new_dataset", "--offline") == 1
    assert "not in the census" in capsys.readouterr().err


@pytest.mark.parametrize(("status", "headers", "needle"), [
    (404, {"x-error-code": "EntryNotFound"}, "no meta/info.json at main (HTTP 404): not a LeRobot dataset"),
    (404, {"x-error-code": "RevisionNotFound"}, "no 'main' branch"),
    (404, {}, "not found on the Hub (HTTP 404)"),
    (401, {}, "no public dataset with this id (HTTP 401"),
    (403, {}, "gated or forbidden"),
])
def test_hub_http_errors(tmp_path, records, monkeypatch, capsys, status, headers, needle):
    _fake_hub(monkeypatch, lambda r: httpx.Response(status, headers=headers))
    assert _cli(_files(tmp_path, records), "zed/missing") == 1
    captured = capsys.readouterr()
    assert needle in captured.err
    assert captured.out == ""


def test_hub_network_error_is_retried_then_reported(tmp_path, records, monkeypatch, capsys):
    def down(request):
        raise httpx.ConnectError("connection refused", request=request)

    sleeps: list[float] = []
    seen = _fake_hub(monkeypatch, down, sleeps)
    assert _cli(_files(tmp_path, records), "zed/new_dataset") == 1
    # harvest's retry and backoff, with no real sleep
    assert len(seen) == harvest.MAX_TRIES and len(sleeps) == harvest.MAX_TRIES
    assert "no answer from the Hub" in capsys.readouterr().err


@pytest.mark.parametrize(("body", "needle"), [
    (b"{not json", "is not valid JSON"),
    (b"\xff\xfe\x00", "is not valid JSON"),
    (b'{"codebase_version": "v3.0"}', "is not a LeRobot info file"),
])
def test_hub_invalid_info_json(tmp_path, records, monkeypatch, capsys, body, needle):
    _fake_hub(monkeypatch, lambda r: httpx.Response(200, content=body))
    assert _cli(_files(tmp_path, records), "zed/bad_json") == 1
    assert needle in capsys.readouterr().err


def test_hub_429_uses_harvest_rate_limit_backoff(records, monkeypatch):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "3"})
        return httpx.Response(200, content=json.dumps(INFO_V3).encode())

    sleeps: list[float] = []
    _fake_hub(monkeypatch, handler, sleeps)
    hub = partners._make_hub()
    target = partners.fetch_target(hub, "zed/new_dataset")
    assert target["loads_meta"] is True and target["revision"] is None
    assert sleeps == [3.0] and hub.limiter.throttled == 1


# ------------------------------------------------------------------ input validation


@pytest.mark.parametrize("bad", ["not-a-repo", "a/b c", "../etc", "a/b;rm -rf ~", "a/b/c", "x/-y", "a/$(id)"])
def test_invalid_repo_id_exits_2_without_network(tmp_path, records, monkeypatch, capsys, bad):
    _no_hub(monkeypatch)
    assert _cli(_files(tmp_path, records), bad) == 2
    assert "invalid repo id" in capsys.readouterr().err


def test_user_without_name_exits_2(tmp_path, records, capsys):
    assert _cli(_files(tmp_path, records), "alice/target", "--user", "me") == 2
    assert "both --user and --name" in capsys.readouterr().err


def test_invalid_recipe_name_exits_2(tmp_path, records, capsys):
    assert _cli(_files(tmp_path, records), "alice/target", "--user", "me", "--name", "bad name;x") == 2
    assert "invalid mix name" in capsys.readouterr().err


def test_census_target_whose_meta_does_not_load(tmp_path, records, capsys):
    assert _cli(_files(tmp_path, records), "ivy/broken", "--offline") == 1
    assert "did not load" in capsys.readouterr().err


# ------------------------------------------------------------------ v2.1, near misses


def test_v21_partner_is_excluded_with_conversion_hint(records):
    result = partners.find_partners(records[0], records)
    assert "dave/old_v21" not in {p["repo_id"] for p in result["partners"]}
    (old,) = result["excluded_v2"]
    assert old["repo_id"] == "dave/old_v21" and old["codebase_version"] == "v2.1"
    assert old["hint"] == "python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=dave/old_v21"


def test_v20_hint_says_convert_to_v21_first():
    hint = partners.convert_hint({"repo_id": "o/n", "codebase_version": "v2.0"})
    assert hint.startswith("v2.0: lerobot 0.7.1 only converts v2.1 to v3.0") and "v2.1 first" in hint


def test_near_miss_first_differing_feature(records):
    result = partners.find_partners(records[0], records)
    near = {n["repo_id"]: n for n in result["near_misses"]}
    assert near["erin/extra_cam"]["first_difference"] == {"feature": "observation.images.top",
                                                          "detail": "not in the target"}
    assert near["frank/float64"]["first_difference"] == {"feature": "action",
                                                         "detail": "dtype float32 vs float64"}
    assert near["frank/float64"]["features_differing"] == 1


def test_near_miss_shape_names_and_unrecorded_differences():
    target = rec("o/target")
    wide = rec("o/wide", _info(observation__images__front={**INFO_V3["features"]["observation.images.front"],
                                                           "shape": [240, 320, 3]}))
    renamed = rec("o/renamed", _info(action={**INFO_V3["features"]["action"], "names": ["a", "b"]}))
    hidden = rec("o/hidden", features_merge_key="0000000000000000")
    unknown = rec("o/unknown", features_merge_key="1111111111111111", features_dtype_names=None,
                  feature_hashes=None)
    diff = partners.feature_differences
    assert diff(target, wide) == [{"feature": "observation.images.front",
                                   "detail": "shape [480, 640, 3] vs [240, 320, 3]"}]
    assert diff(target, renamed)[0]["detail"].startswith("names [")
    assert diff(target, hidden) == []
    assert diff(target, unknown) is None
    result = partners.find_partners(target, [target, hidden, unknown])
    notes = {n["repo_id"]: n["difference_note"] for n in result["near_misses"]}
    assert notes == {"o/hidden": partners.NO_RECORDED_DIFF, "o/unknown": "not recorded for this dataset"}


def test_near_misses_capped_at_5_closest_first():
    target = rec("o/target")
    others = [rec(f"o/cam{i}", _info(**{f"observation__images__c{j}": TOP_CAM for j in range(i)}))
              for i in range(1, 8)]
    result = partners.find_partners(target, [target, *others])
    assert result["totals"]["near_misses"] == 7
    assert [n["repo_id"] for n in result["near_misses"]] == [f"o/cam{i}" for i in range(1, 6)]


def test_no_partners_no_wording(tmp_path, capsys):
    lonely = [rec("o/alone"), rec("o/other", fps=10)]
    paths = _files(tmp_path, lonely)
    assert _cli(paths, "o/alone", "--user", "me", "--name", "mix") == 0
    out = capsys.readouterr().out
    assert "would accept" not in out and "none: no census dataset" in out
    assert "No recipe: no partner in the census." in out


# ------------------------------------------------------------------ recipe


def test_recipe_reuses_mix_steps(tmp_path, records, capsys):
    out = tmp_path / "r.json"
    assert _cli(_files(tmp_path, records), "alice/target", "--user", "me", "--name", "so101-mix",
                "--json", str(out)) == 0
    recipe = json.loads(out.read_text())["recipe"]
    assert recipe["target_repo_id"] == "me/so101-mix"
    names = [s["name"] for s in recipe["steps"]]
    assert names[0] == "merge" and names[-1] == "train"
    merge = recipe["steps"][0]
    # the eval-like partner (jack/eval_so101) is listed but left out of the recipe
    assert merge["argv"][3] == "--operation.repo_ids=['alice/target', 'bob/partner_big', 'carol/partner_small']"
    assert shlex.split(merge["command"])[3] == merge["argv"][3]  # shell-safe
    assert merge["command"] == mix._step("merge", merge["argv"], mix.SRC_MERGE)["command"]
    text = capsys.readouterr().out
    assert "lerobot-edit-dataset" in text and "lerobot-train" in text


def test_recipe_for_rejects_unsafe_repo_ids():
    with pytest.raises(ValueError, match="invalid repo id"):
        mix.recipe_for([rec("o/a"), rec("o/b'; rm -rf ~")], user="me", name="m")


def test_v21_target_gets_partners_but_no_recipe(tmp_path, records, capsys):
    old_target = [rec("o/old", codebase_version="v2.1"), rec("o/new")]
    assert _cli(_files(tmp_path, old_target), "o/old", "--user", "me", "--name", "mix") == 0
    out = capsys.readouterr().out
    assert "o/new" in out
    assert ("reads v3.x only. Convert it, then run robocensus partners again (conversion rewrites "
            "meta/info.json): python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=o/old") in out
    assert "No recipe: convert the target to v3.0 first." in out
    assert "would accept" not in out  # lerobot 0.7.1 cannot read the v2.1 target at all


def test_listing_gz_fallback_for_downloads(tmp_path):
    import gzip

    (tmp_path / "datasets.jsonl.gz").write_bytes(gzip.compress(b'{"repo_id": "o/a", "downloads": 9}\n'))
    assert partners.load_downloads(tmp_path / "datasets.jsonl") == {"o/a": 9}
    assert partners.load_downloads(tmp_path / "missing.jsonl") == {}


def test_duplicate_hint_needs_same_counts_and_tasks_and_keeps_recipe():
    from robocensus.partners import _flag_duplicates
    target = {"repo_id": "a/t", "total_episodes": 10, "total_frames": 300, "tasks": ["pick cube"]}
    parts = [{"repo_id": "b/copy", "episodes": 10, "frames": 300, "_tasks": ("pick cube",)},
             {"repo_id": "c/sim", "episodes": 10, "frames": 300, "_tasks": ("stack cube",)},
             {"repo_id": "d/copy2", "episodes": 10, "frames": 300, "_tasks": ("stack cube",)}]
    _flag_duplicates(target, parts)
    assert [p["possible_duplicate_of"] for p in parts] == ["a/t", None, "c/sim"]
    assert all("_tasks" not in p for p in parts)


def test_verified_identical_partner_is_marked_and_left_out_of_the_recipe(tmp_path, records, capsys):
    recs = [*records, rec("zoe/target_mirror")]
    paths = _files(tmp_path, recs)
    dupes = tmp_path / "duplicates.json"
    dupes.write_text(json.dumps({"groups": [{"identical": [["alice/target", "zoe/target_mirror"]]}]}))
    out = tmp_path / "r.json"
    assert _cli(paths, "alice/target", "--user", "me", "--name", "m", "--duplicates", str(dupes),
                "--json", str(out)) == 0
    res = json.loads(out.read_text())
    mirror = next(p for p in res["partners"] if p["repo_id"] == "zoe/target_mirror")
    assert mirror["identical_to"] == "alice/target"
    assert mirror["possible_duplicate_of"] is None  # the verified mark replaces the hint
    assert "zoe/target_mirror" not in res["recipe"]["steps"][0]["argv"][3]
    assert res["totals"]["identical_copies"] == 1
    # the copy's episodes are not counted twice
    assert res["totals"]["episodes"] == sum(int(p["episodes"] or 0) for p in res["partners"]
                                            if not p["identical_to"]) + int(res["target"]["episodes"])
    text = capsys.readouterr().out
    assert "[copy]" in text and "same data-file hashes" in text


def test_identical_partners_keep_the_higher_ranked_one(records):
    recs = [*records, rec("zoe/big_mirror")]
    res = partners.find_partners(recs[0], recs, downloads=DOWNLOADS,
                                 identical={"bob/partner_big": ["zoe/big_mirror"],
                                            "zoe/big_mirror": ["bob/partner_big"]})
    marks = {p["repo_id"]: p["identical_to"] for p in res["partners"]}
    assert marks["bob/partner_big"] is None and marks["zoe/big_mirror"] == "bob/partner_big"


def test_copy_of_an_eval_like_partner_stays_in_the_recipe(records):
    # jack/eval_so101 is eval-like and leaves the recipe, so its byte-identical copy must stay
    recs = [*records, rec("zoe/jack_mirror", total_episodes=3)]
    res = partners.find_partners(recs[0], recs, downloads=DOWNLOADS,
                                 identical={"jack/eval_so101": ["zoe/jack_mirror"],
                                            "zoe/jack_mirror": ["jack/eval_so101"]})
    marks = {p["repo_id"]: p["identical_to"] for p in res["partners"]}
    assert marks["zoe/jack_mirror"] is None
    out = partners.add_recipe(res, recs[0], {r["repo_id"]: r for r in recs}, user="me", name="m")
    assert "zoe/jack_mirror" in out["recipe"]["steps"][0]["argv"][3]


def test_with_hub_rows_adds_only_datasets_outside_the_census(tmp_path):
    from robocensus import hubscan

    hub = tmp_path / "hub-facts.jsonl.gz"
    hubscan.write_rows(hub, [
        {"repo_id": "census/one", "loads_meta": True, "robot_type": "x"},
        {"repo_id": "hub/extra", "loads_meta": True, "robot_type": "x"},
        {"repo_id": "hub/gated", "loads_meta": False, "error": "401"},
    ])
    merged, n = partners.with_hub_rows([{"repo_id": "Census/One", "robot_type": "x"}], hub)
    assert n == 1 and [r["repo_id"] for r in merged] == ["Census/One", "hub/extra"]
    assert merged[1][partners.HUB_FLAG] is True
    assert partners.with_hub_rows([{"repo_id": "a/b"}], None) == ([{"repo_id": "a/b"}], 0)
    assert partners.with_hub_rows([{"repo_id": "a/b"}], tmp_path / "missing.gz")[1] == 0


def test_feature_differences_falls_back_to_feature_hashes_for_hub_scan_rows():
    # Hub scan rows keep one hash per feature, not dtype and names.
    target = {"feature_hashes": {"action": "a1", "observation.state": "s1", "observation.images.front": "c1"},
              "cameras": {"observation.images.front": [480, 640, 3]}}
    other = {"feature_hashes": {"action": "a2", "observation.state": "s1", "observation.images.front": "c2",
                                "observation.images.wrist": "c3"},
             "cameras": {"observation.images.front": [720, 1280, 3], "observation.images.wrist": [480, 640, 3]}}
    diffs = partners.feature_differences(target, other)
    assert diffs == [
        {"feature": "action", "detail": "dtype, names or shape differ"},
        {"feature": "observation.images.front", "detail": "shape [480, 640, 3] vs [720, 1280, 3]"},
        {"feature": "observation.images.wrist", "detail": "not in the target"},
    ]


def test_feature_differences_mixed_census_and_hub_rows_uses_hashes():
    target = {"features_dtype_names": {"action": {"dtype": "float32", "names": ["a"]}},
              "feature_hashes": {"action": "a1"}}
    other = {"feature_hashes": {"action": "a1", "observation.state": "s1"}}
    assert partners.feature_differences(target, other) == [
        {"feature": "observation.state", "detail": "not in the target"}]


def test_feature_differences_none_without_any_per_feature_data():
    assert partners.feature_differences({"features_merge_key": "k"}, {"feature_hashes": {"a": "1"}}) is None


def test_totals_line_names_identical_copies_left_out():
    result = {"totals": {"partners": 3, "datasets_in_group": 3, "identical_copies": 1, "episodes": 30,
                         "frames": 300}}
    line = partners._totals_line(result)
    assert line == ("Totals: target + 3 partners, less 1 identical copy = 3 datasets, 30 episodes, "
                    "300 frames.")
    result["totals"].update(identical_copies=2, datasets_in_group=2)
    assert "less 2 identical copies = 2 datasets" in partners._totals_line(result)
    result["totals"].update(identical_copies=0, datasets_in_group=4)
    assert partners._totals_line(result).startswith("Totals: target + 3 partners = 4 datasets")


def test_with_hub_rows_turns_a_truncated_or_odd_hub_file_into_value_error(tmp_path):
    import gzip
    good = tmp_path / "good.jsonl.gz"
    with gzip.open(good, "wt", encoding="utf-8") as f:
        for i in range(200):
            f.write(json.dumps({"repo_id": f"o/r{i}", "loads_meta": True, "pad": "x" * 200}) + "\n")
    cut = tmp_path / "cut.jsonl.gz"
    cut.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    with pytest.raises(ValueError, match="cut.jsonl.gz"):
        partners.with_hub_rows([], cut)
    odd = tmp_path / "odd.jsonl.gz"
    with gzip.open(odd, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"loads_meta": True}) + "\n")
    rows, n = partners.with_hub_rows([], odd)
    assert (rows, n) == ([], 0)


def test_a_hub_scan_row_with_the_same_counts_is_a_possible_duplicate_and_the_totals_say_so(records):
    target = {**records[0], "total_episodes": 50, "total_frames": 15000, "tasks": ["pick"]}
    scan_row = {**records[1], "repo_id": "zed/reupload", "tasks": None, partners.HUB_FLAG: True,
                "total_episodes": 50, "total_frames": 15000}
    result = partners.find_partners(target, [target, scan_row], downloads={}, parity=PARITY)
    assert result["partners"][0]["possible_duplicate_of"] == target["repo_id"]
    assert result["totals"]["possible_duplicates"] == 1
    assert result["totals"]["episodes_without_possible_duplicates"] == 50
    assert "Without the 1 [dup?] dataset: 1 dataset, 50 episodes." in partners.render_text(result)


def test_target_line_says_one_episode_in_the_singular():
    from robocensus.partners import _word
    assert _word(1, "episode") == "episode" and _word(2, "episode") == "episodes" and _word(None, "frame") == "frames"
