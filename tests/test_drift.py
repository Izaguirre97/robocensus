"""robocensus drift: did a dataset change between two Hub revisions, or between two copies? (no network)"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
import pytest

from robocensus import cli, drift, harvest

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex"]
STATE, ACTION = "observation.state", "action"


# ------------------------------------------------------------------ fixtures


def _info(version: str = "v3.0", *, eps: int = 2, frames: int = 200, marker: bool = False,
          cams: tuple[str, ...] = ("top",), names: list[str] | None = None, dims: int = 3) -> dict[str, Any]:
    joint_names = names if names is not None else NAMES[:dims]
    feats: dict[str, Any] = {
        STATE: {"dtype": "float32", "shape": [dims], "names": joint_names},
        ACTION: {"dtype": "float32", "shape": [dims], "names": joint_names},
        **{f"observation.images.{c}": {"dtype": "video", "shape": [480, 640, 3],
                                       "names": ["height", "width", "channels"]} for c in cams},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    }
    if marker:  # what lerobot's v2.1 -> v3.0 converter writes on every non-video feature
        for value in feats.values():
            if value["dtype"] != "video":
                value["fps"] = 30.0
    return {"codebase_version": version, "robot_type": "so100", "fps": 30, "total_episodes": eps,
            "total_frames": frames, "features": feats}


def _fs(mean: list[float], std: list[float], lo: list[float], hi: list[float], n: int = 200) -> dict[str, Any]:
    return {"mean": mean, "std": std, "min": lo, "max": hi, "count": [n]}


BASE = {
    STATE: _fs([10.0, 145.0, 144.0], [5.0, 5.0, 5.0], [-30.0, 48.0, 43.0], [70.0, 180.0, 165.0]),
    ACTION: _fs([10.5, 146.0, 143.0], [5.0, 5.0, 5.0], [-30.0, 49.0, 41.0], [71.0, 179.0, 164.0]),
}
# shoulder_lift mirrored about 90 (x -> 90 - x), elbow_flex shifted by -90: the svla_so100_pickplace pattern
RECAL = {
    STATE: _fs([10.0, -55.0, 54.0], [5.0, 5.0, 5.0], [-30.0, -90.0, -47.0], [70.0, 42.0, 75.0]),
    ACTION: _fs([10.5, -56.0, 53.0], [5.0, 5.0, 5.0], [-30.0, -89.0, -49.0], [71.0, 41.0, 74.0]),
}


def _episodes() -> bytes:
    """Two v2.1 episodes (100 frames each) whose pooled stats are exactly BASE: means -/+3, std 4 -> std 5."""
    rows = []
    for ep, sign in ((0, -1), (1, 1)):
        stats = {key: {"mean": [m + sign * 3 for m in BASE[key]["mean"]], "std": [4.0, 4.0, 4.0],
                       "min": BASE[key]["min"], "max": BASE[key]["max"], "count": [100]} for key in (STATE, ACTION)}
        stats["observation.images.top"] = {"mean": [[[0.5]], [[0.5]], [[0.5]]], "count": [100]}
        rows.append(json.dumps({"episode_index": ep, "stats": stats}))
    return ("\n".join(rows) + "\n").encode()


def _files(info: dict[str, Any], stats: dict[str, Any] | None = None, *, episodes: bytes | None = None
           ) -> dict[str, bytes]:
    out = {"meta/info.json": json.dumps(info).encode()}
    if stats is not None:
        out["meta/stats.json"] = json.dumps(stats).encode()
    if episodes is not None:
        out["meta/episodes_stats.jsonl"] = episodes
    return out


V21 = _files(_info("v2.1"), episodes=_episodes())
V30 = _files(_info("v3.0", marker=True), BASE)


class FakeHub:
    """Serves files per (repo, revision), refs and paginated commits; records every request."""

    def __init__(self, repos: dict[str, dict[str, dict[str, bytes]]], *, tags: dict[str, list[str]] | None = None,
                 commits: dict[str, list[str]] | None = None, alias: dict[str, str] | None = None) -> None:
        self.repos, self.tags, self.commits = repos, tags or {}, commits or {}
        self.alias = alias or {}  # revision -> the revision whose commit it points at
        self.seen: list[httpx.Request] = []

    def sha(self, rev: str) -> str:
        return f"sha-{self.alias.get(rev, rev)}"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        parts = [unquote(p) for p in request.url.raw_path.decode().split("?")[0].split("/")]
        if parts[1] == "api":
            return self._api(parts[3] + "/" + parts[4], parts[5], request)
        repo, rev, path = f"{parts[2]}/{parts[3]}", parts[5], "/".join(parts[6:])
        if rev.startswith("sha-"):
            rev = rev.removeprefix("sha-")
        body = self.repos.get(repo, {}).get(self.alias.get(rev, rev), {}).get(path)
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"x-repo-commit": self.sha(rev)})

    def _api(self, repo: str, what: str, request: httpx.Request) -> httpx.Response:
        if what == "refs":
            tags = [{"name": t, "ref": f"refs/tags/{t}", "targetCommit": self.sha(t)} for t in self.tags.get(repo, [])]
            return httpx.Response(200, json={"tags": tags, "branches": [
                {"name": "main", "ref": "refs/heads/main", "targetCommit": self.sha("main")}]})
        ids = self.commits.get(repo, [])
        page, limit = int(request.url.params.get("p", "0")), int(request.url.params.get("limit", "50"))
        rows = [{"id": c, "title": "commit", "date": "2025-01-01T00:00:00.000Z"}
                for c in ids[page * limit:(page + 1) * limit]]
        return httpx.Response(200, json=rows, headers={"x-total-count": str(len(ids))})


def _hub(fake: FakeHub) -> harvest.Hub:
    limiter = harvest.RateLimiter(sleep=lambda _s: None, clock=lambda: 0.0)
    return harvest.Hub(harvest.make_client(httpx.MockTransport(fake)), limiter)


def _run(repos: dict[str, dict[str, dict[str, bytes]]], **kwargs: Any) -> tuple[dict[str, Any], FakeHub]:
    fake = FakeHub(repos, tags=kwargs.pop("tags", {"me/ds": ["v2.1"]}), alias=kwargs.pop("alias", None),
                   commits=kwargs.pop("commits", None))
    return drift.compare(_hub(fake), kwargs.pop("dataset", "me/ds"), **kwargs), fake


# ------------------------------------------------------------------ verdicts


def test_conversion_with_identical_stats_is_format_only() -> None:
    res, _ = _run({"me/ds": {"v2.1": V21, "main": V30}})
    assert res["verdict"] == drift.FORMAT_ONLY
    assert res["format"]["codebase_version"] == ["v2.1", "v3.0"]
    assert res["format"]["features_changed"][STATE] == ["fps_marker"]
    assert res["from"]["stats_file"] == "meta/episodes_stats.jsonl" and res["to"]["stats_file"] == "meta/stats.json"
    assert res["stats_identical"] is True and res["flagged"] == []
    assert res["from"]["chosen"] == "tag v2.1"


def test_no_change_at_all_is_same() -> None:
    files = _files(_info(), BASE)
    res, _ = _run({"me/ds": {"v3.0": files, "main": files}}, from_rev="v3.0")
    assert res["verdict"] == drift.SAME and res["format"] == {}
    assert "Verdict: same" in drift.render_text(res)


def test_same_commit_reads_no_stats() -> None:
    res, fake = _run({"me/ds": {"main": V30}}, alias={"v2.1": "main"})
    assert res["verdict"] == drift.SAME and "same commit" in res["reason"]
    assert not any("stats" in str(r.url) for r in fake.seen)


def test_recalibration_pattern_is_calibration_changed() -> None:
    res, _ = _run({"me/ds": {"v2.1": V21, "main": _files(_info(marker=True), RECAL)}})
    assert res["verdict"] == drift.CALIBRATION_CHANGED
    assert [p["joint"] for p in res["moved_together"]] == ["shoulder_lift", "elbow_flex"]
    assert res["flagged"] == ["observation.state[1] shoulder_lift", "observation.state[2] elbow_flex",
                              "action[1] shoulder_lift", "action[2] elbow_flex"]
    lift = next(d for d in res["dims"] if d["feature"] == STATE and d["index"] == 1)
    assert lift["sign_flip"] is True and lift["fit"] == {"kind": "mirror", "c": 90.0}
    elbow = next(d for d in res["dims"] if d["feature"] == STATE and d["index"] == 2)
    assert elbow["sign_flip"] is False and elbow["fit"] == {"kind": "offset", "c": -90.0}
    text = drift.render_text(res)
    assert "consistent with a recalibration" in text and "was recalibrated" not in text
    assert "x -> 90.00 - x" in text and "x -> x - 90.00" in text


def test_different_recordings_with_the_same_counts_are_data_changed_not_calibration() -> None:
    # Two recordings of one arm (AK51/so100_test3 vs _test4 on the Hub): action follows state, so every joint
    # moves the same way in both, but the four statistics fit no single map per joint over the same frames.
    other = {key: _fs([m + 9.0 for m in BASE[key]["mean"]], [8.0, 3.0, 5.0], [lo - 2.0 for lo in BASE[key]["min"]],
                      [hi + 20.0 for hi in BASE[key]["max"]]) for key in (STATE, ACTION)}
    res, _ = _run({"me/ds": {"main": _files(_info(), BASE)}, "me/other": {"main": _files(_info(), other)}},
                  vs="me/other")
    assert res["moved_together"] == [] and res["verdict"] == drift.DATA_CHANGED
    assert all(d["fit"] is None for d in res["dims"])


def test_a_joint_that_collapsed_to_a_constant_is_data_changed_not_calibration() -> None:
    # A dead or zeroed channel on state and action: std 2 -> 0. A map with a = 0 "fits" any constant, so the
    # collapse must not count as a remap of the same frames.
    old, new = json.loads(json.dumps(BASE)), json.loads(json.dumps(BASE))
    for key in (STATE, ACTION):
        for stat, before, after in (("mean", 1.0, 5.0), ("std", 2.0, 0.0), ("min", -3.0, 5.0), ("max", 5.0, 5.0)):
            old[key][stat][0], new[key][stat][0] = before, after
    res, _ = _run({"me/ds": {"main": _files(_info(), old)}, "me/other": {"main": _files(_info(), new)}},
                  vs="me/other")
    assert res["verdict"] != drift.CALIBRATION_CHANGED and res["verdict"] == drift.DATA_CHANGED
    assert res["moved_together"] == []
    dead = next(d for d in res["dims"] if d["feature"] == STATE and d["index"] == 0)
    assert dead["changed"] is True and dead["fit"] is None
    assert _dim((1.0, 5.0), std=(2.0, 1e-7), lo=(-3.0, 5.0), hi=(5.0, 5.0000002))["fit"] is None  # float noise


def test_scale_change_fits_a_linear_map() -> None:
    to_rad = 0.017453
    row = _dim((10.0, 10.0 * to_rad), std=(5.0, 5.0 * to_rad), lo=(-30.0, -30.0 * to_rad), hi=(70.0, 70.0 * to_rad))
    assert row["changed"] is True and row["fit"] == {"kind": "scale", "a": to_rad, "c": 0.0}
    assert _dim((3.0, 3.0))["fit"] == {"kind": "identity"}


def test_recalibration_pattern_with_new_episodes_is_data_changed() -> None:
    res, _ = _run({"me/ds": {"v2.1": V21, "main": _files(_info(marker=True, frames=260), RECAL)}})
    assert res["verdict"] == drift.DATA_CHANGED and res["moved_together"]
    assert "recalibration" not in drift.render_text(res)


def test_more_frames_is_data_changed() -> None:
    res, _ = _run({"me/ds": {"v2.1": V21, "main": _files(_info(marker=True, eps=3, frames=300), BASE)}})
    assert res["verdict"] == drift.DATA_CHANGED and res["flagged"] == []
    assert res["counts"] == {"total_episodes": [2, 3], "total_frames": [200, 300]}
    text = drift.render_text(res)
    assert "the statistics changed" in text.lower() or "counts changed" in text
    assert "recalibrat" not in text


def test_one_state_dimension_moving_is_data_changed_not_calibration() -> None:
    moved = json.loads(json.dumps(BASE))
    moved[STATE]["mean"][0] = 12.6  # +0.52 std on state only
    res, _ = _run({"me/ds": {"v2.1": V21, "main": _files(_info(marker=True), moved)}})
    assert res["verdict"] == drift.DATA_CHANGED
    assert res["flagged"] == ["observation.state[0] shoulder_pan"] and res["moved_together"] == []
    assert "The statistics changed" in drift.render_text(res)


def test_different_feature_names_are_incomparable() -> None:
    other = _files(_info(marker=True, cams=("front",)), BASE)
    res, _ = _run({"me/ds": {"v2.1": V21, "main": other}})
    assert res["verdict"] == drift.INCOMPARABLE
    assert "feature names differ" in res["reason"]
    assert res["format"]["features_added"] == ["observation.images.front"]
    assert res["format"]["features_removed"] == ["observation.images.top"]


def test_state_shape_change_is_incomparable() -> None:
    four = _fs([0.0] * 4, [1.0] * 4, [-1.0] * 4, [1.0] * 4)
    other = _files(_info(marker=True, dims=4, names=["a", "b", "c", "d"]), {STATE: four, ACTION: four})
    res, _ = _run({"me/ds": {"v2.1": V21, "main": other}})
    assert res["verdict"] == drift.INCOMPARABLE and "shape" in res["reason"]


def test_missing_stats_file_is_incomparable_unless_counts_changed() -> None:
    res, _ = _run({"me/ds": {"v2.1": V21, "main": _files(_info(marker=True))}})
    assert res["verdict"] == drift.INCOMPARABLE
    assert "no readable stats file" in res["reason"] and "meta/stats.json: HTTP 404" in res["reason"]
    assert res["to"]["stats_file"] is None
    res, _ = _run({"me/ds": {"v2.1": V21, "main": _files(_info(marker=True, frames=300))}})
    assert res["verdict"] == drift.DATA_CHANGED


def test_v21_falls_back_to_stats_json_and_malformed_stats_are_reported() -> None:
    old = _files(_info("v2.1"), BASE)  # no episodes_stats.jsonl
    res, _ = _run({"me/ds": {"v2.1": old, "main": V30}})
    assert res["verdict"] == drift.FORMAT_ONLY and res["from"]["stats_file"] == "meta/stats.json"
    bad = {"meta/info.json": V30["meta/info.json"], "meta/stats.json": b'{"action": {"mean": "x"}}'}
    res, _ = _run({"me/ds": {"v2.1": V21, "main": bad}})
    assert res["verdict"] == drift.INCOMPARABLE and "malformed" in res["reason"]


# ------------------------------------------------------------------ per dimension


def _dim(mean: tuple[float, float], std: tuple[float, float] = (1.0, 1.0), lo: tuple[float, float] = (-10.0, -10.0),
         hi: tuple[float, float] = (10.0, 10.0)) -> dict[str, Any]:
    old = {"mean": mean[0], "std": std[0], "min": lo[0], "max": hi[0]}
    new = {"mean": mean[1], "std": std[1], "min": lo[1], "max": hi[1]}
    return drift.dim_report(old, new)


@pytest.mark.parametrize(("kwargs", "changed", "why"), [
    ({"mean": (0.0, 0.5)}, False, []),                         # shift exactly 0.5 std: not past the threshold
    ({"mean": (0.0, 0.5001)}, True, ["mean"]),
    ({"mean": (0.0, 0.0), "std": (1.0, 0.67)}, False, []),     # std ratio edges are inside
    ({"mean": (0.0, 0.0), "std": (1.0, 0.669)}, True, ["std"]),
    ({"mean": (0.0, 0.0), "std": (1.0, 1.5)}, False, []),
    ({"mean": (0.0, 0.0), "std": (1.0, 1.501)}, True, ["std"]),
    ({"mean": (0.0, 0.0), "hi": (10.0, 15.0)}, False, []),     # range moved by exactly 25 % of 20
    ({"mean": (0.0, 0.0), "lo": (-10.0, -15.01)}, True, ["range"]),
    ({"mean": (3.0, 3.0000001)}, False, []),                   # float noise counts as equal
])
def test_threshold_edges(kwargs: dict[str, Any], changed: bool, why: list[str]) -> None:
    row = _dim(**kwargs)
    assert row["changed"] is changed and row["why"] == why


def test_sign_flip_needs_a_large_shift() -> None:
    assert _dim((1.0, -1.0))["sign_flip"] is True      # -2 std and the sign changed
    small = _dim((0.1, -0.1))
    assert small["sign_flip"] is False and small["changed"] is False


def test_zero_std_and_constant_range_do_not_divide_by_zero() -> None:
    row = _dim((0.0, 1.0), std=(0.0, 0.0), lo=(0.0, 1.0), hi=(0.0, 1.0))
    assert row["changed"] is True and row["shift_std"] is None and row["range_move"] is None
    still = _dim((2.0, 2.0), std=(0.0, 0.0), lo=(2.0, 2.0), hi=(2.0, 2.0))
    assert still["changed"] is False and still["std_ratio"] == 1.0


def test_aggregate_episode_stats_pools_like_lerobot() -> None:
    rows = [{"stats": {ACTION: {"mean": [0.0], "std": [1.0], "min": [-2.0], "max": [2.0], "count": [100]}}},
            {"stats": {ACTION: {"mean": [4.0], "std": [2.0], "min": [0.0], "max": [9.0], "count": [300]}}}]
    out = drift.aggregate_episode_stats(rows)[ACTION]
    # mean (0*100 + 4*300)/400 = 3; var ((1 + 9)*100 + (4 + 1)*300)/400 = 6.25
    assert out["mean"] == [3.0] and out["std"] == [2.5] and out["min"] == [-2.0] and out["max"] == [9.0]
    assert out["count"] == 400


# ------------------------------------------------------------------ revisions and copies


def test_default_from_without_v21_tag_walks_the_oldest_commits() -> None:
    commits = [f"c{i}" for i in range(101)]  # newest first; c100 is the empty initial commit
    repos = {"me/ds": {"c99": _files(_info(), BASE), "main": _files(_info(), BASE)}}
    res, fake = _run(repos, tags={}, commits={"me/ds": commits})
    assert res["from"]["revision"] == "c99" and res["from"]["chosen"].startswith("oldest commit")
    pages = [r.url.params.get("p") for r in fake.seen if "/commits/" in r.url.path]
    assert pages == [None, "2", "1"]   # first page for the total, then the last two pages


def test_no_info_json_in_the_oldest_commits_is_an_error() -> None:
    with pytest.raises(drift.DriftError, match="pass --from"):
        _run({"me/ds": {"main": V30}}, tags={}, commits={"me/ds": ["c0", "c1", "c2", "c3"]})


def test_vs_compares_two_copies() -> None:
    files = _files(_info(), BASE)
    res, _ = _run({"me/ds": {"main": files}, "you/copy": {"main": files}}, vs="you/copy")
    assert res["verdict"] == drift.SAME and res["to"]["repo_id"] == "you/copy"
    res, _ = _run({"me/ds": {"main": files}, "you/copy": {"main": _files(_info(), RECAL)}}, vs="you/copy")
    assert res["verdict"] == drift.CALIBRATION_CHANGED


def test_malformed_refs_answer_is_a_clean_error() -> None:
    class Garbled(FakeHub):
        def _api(self, repo: str, what: str, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"<html>not json</html>")

    with pytest.raises(drift.DriftError, match="refs answer is malformed"):
        drift.compare(_hub(Garbled({"me/ds": {"main": V30}})), "me/ds")


@pytest.mark.parametrize("bad", ["../main", "-rf", "a b", "", "main\n", "v2.1\n"])
def test_bad_revision_is_rejected(bad: str) -> None:
    with pytest.raises(drift.DriftError, match="revision"):
        _run({"me/ds": {"main": V30}}, from_rev=bad)


def test_dataset_id_with_a_trailing_newline_is_rejected() -> None:
    with pytest.raises(drift.DriftError, match="invalid dataset id"):
        _run({"me/ds": {"main": V30}}, dataset="me/ds\n")


DEEP = b"[" * 100_000  # json.loads raises RecursionError (a RuntimeError, not a ValueError) on this


def test_json_nested_too_deeply_is_a_clean_error() -> None:
    with pytest.raises(drift.DriftError, match="malformed"):
        _run({"me/ds": {"v2.1": {"meta/info.json": DEEP}, "main": V30}})
    res, _ = _run({"me/ds": {"v2.1": V21, "main": {"meta/info.json": V30["meta/info.json"],
                                                   "meta/stats.json": DEEP}}})
    assert res["verdict"] == drift.INCOMPARABLE and "malformed" in res["reason"]

    class Deep(FakeHub):
        def _api(self, repo: str, what: str, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=DEEP)

    with pytest.raises(drift.DriftError, match="refs answer is malformed"):
        drift.compare(_hub(Deep({"me/ds": {"main": V30}})), "me/ds")


def test_missing_info_json_is_an_error() -> None:
    with pytest.raises(drift.DriftError, match="meta/info.json: HTTP 404"):
        _run({"me/ds": {"main": V30}}, from_rev="v9")


def test_cli_writes_json_and_prints_the_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeHub({"me/ds": {"v2.1": V21, "main": _files(_info(marker=True), RECAL)}}, tags={"me/ds": ["v2.1"]})
    real = harvest.make_client
    monkeypatch.setattr(harvest, "make_client", lambda transport=None: real(httpx.MockTransport(fake)))
    out = tmp_path / "drift.json"
    assert cli.main(["drift", "me/ds", "--json", str(out)]) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["verdict"] == drift.CALIBRATION_CHANGED and saved["hub_calls"]["resolvers"] == 4
    assert "calibration_changed" in capsys.readouterr().out
    assert cli.main(["drift", "me/ds", "--from", "../x"]) == 2
    assert "revision" in capsys.readouterr().err
