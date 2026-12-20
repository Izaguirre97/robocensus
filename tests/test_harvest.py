"""Offline tests for robocensus.harvest (httpx.MockTransport, no network)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import pytest

from robocensus import harvest

FIX = Path(__file__).parent / "fixtures"


def _bytes(name: str) -> bytes:
    return (FIX / name).read_bytes()


class FakeHub:
    """Routes resolve/listing URLs to fixture files; records every request."""

    def __init__(self, files: dict[str, dict[str, bytes]], pages: list[tuple[list, str | None]] | None = None,
                 statuses: dict[str, int] | None = None, ratelimit: str | None = None) -> None:
        self.files = files
        self.pages = pages or []
        self.statuses = statuses or {}
        self.ratelimit = ratelimit
        self.seen: list[httpx.Request] = []
        self.throttle_once: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        url = str(request.url)
        headers = {"ratelimit": self.ratelimit} if self.ratelimit else {}
        if url in self.throttle_once:
            self.throttle_once.discard(url)
            return httpx.Response(429, headers={"retry-after": "2"})
        if request.url.path == "/api/datasets":
            index = int(request.url.params.get("cursor", "0"))
            page, nxt = self.pages[index]
            if nxt:
                headers["link"] = f'<{nxt}>; rel="next"'
            return httpx.Response(200, json=page, headers=headers)
        parts = request.url.path.split("/")  # /datasets/<org>/<name>/resolve/<rev>/<path...>
        repo = f"{parts[2]}/{parts[3]}"
        path = "/".join(parts[6:])
        if repo in self.statuses:
            return httpx.Response(self.statuses[repo], headers=headers)
        body = self.files.get(repo, {}).get(path)
        if body is None:
            return httpx.Response(404, headers=headers)
        headers["x-repo-commit"] = "abc123"
        return httpx.Response(200, content=b"" if request.method == "HEAD" else body, headers=headers)


def _hub(fake: FakeHub, sleeps: list[float] | None = None) -> harvest.Hub:
    sleeps = sleeps if sleeps is not None else []
    limiter = harvest.RateLimiter(sleep=sleeps.append, clock=lambda: 0.0)
    return harvest.Hub(harvest.make_client(httpx.MockTransport(fake)), limiter)


V3_FILES = {
    "meta/info.json": _bytes("info_v3.json"),
    "meta/tasks.parquet": _bytes("tasks_v3.parquet"),
    "meta/stats.json": b"{}",
    "README.md": _bytes("README.md"),
}
V21_FILES = {
    "meta/info.json": _bytes("info_v21.json"),
    "meta/tasks.jsonl": _bytes("tasks_v21.jsonl"),
    "meta/episodes_stats.jsonl": b"{}\n",
}


# ------------------------------------------------------------------ parsers


def test_parse_info_v3_reads_cameras_dims_and_joint_names() -> None:
    facts = harvest.parse_info(json.loads(_bytes("info_v3.json")))
    assert facts["codebase_version"] == "v3.0"
    assert facts["robot_type"] == "so101_follower"
    assert facts["cameras"] == {"observation.images.front": [480, 640, 3],
                                "observation.images.wrist": [480, 640, 3]}
    assert (facts["state_dim"], facts["action_dim"], facts["fps"]) == (6, 6, 30)
    assert facts["joint_names"][0] == "shoulder_pan.pos"


def test_parse_info_v21_flattens_motor_names() -> None:
    facts = harvest.parse_info(json.loads(_bytes("info_v21.json")))
    assert facts["joint_names"] == ["a", "b", "c", "d", "e", "f"]
    assert list(facts["cameras"]) == ["observation.images.laptop"]


def test_parse_info_rejects_non_lerobot_file() -> None:
    with pytest.raises(ValueError):
        harvest.parse_info({"hello": 1})


def test_tasks_parquet_ordered_by_task_index() -> None:
    assert harvest.parse_tasks_parquet(_bytes("tasks_v3.parquet")) == ["pick the cube", "place it in the bin"]


def test_tasks_jsonl_ordered_by_task_index() -> None:
    tasks = harvest.parse_tasks_jsonl(_bytes("tasks_v21.jsonl").decode())
    assert tasks == ["Pick the red cube and place it in the box", "test"]


def test_front_matter_block_list_license_and_excerpt_without_yaml() -> None:
    meta, body = harvest.parse_front_matter(_bytes("README.md").decode())
    assert harvest.license_value(meta) == "apache-2.0"
    excerpt = harvest.card_excerpt(body)
    assert "task_categories" not in excerpt and "<!--" not in excerpt
    assert excerpt.startswith("This dataset was created")


@pytest.mark.parametrize(("text", "expected"), [
    ("---\nlicense: mit\n---\nbody", "mit"),
    ("---\nlicense: [mit, cc-by-4.0]\n---\n", "mit,cc-by-4.0"),
    ("---\ntags: [x]\n---\n", None),
    ("no yaml here", None),
])
def test_license_variants(text: str, expected: str | None) -> None:
    meta, _ = harvest.parse_front_matter(text)
    assert harvest.license_value(meta) == expected


def test_excerpt_is_capped() -> None:
    assert len(harvest.card_excerpt("x" * 5000)) == harvest.MAX_EXCERPT


# ------------------------------------------------------------------ facts


def test_fetch_facts_v3_full_record() -> None:
    hub = _hub(FakeHub({"me/so101_pick": V3_FILES}))
    facts = harvest.fetch_facts(hub, "me/so101_pick", "rev1")
    assert set(facts) == set(harvest.FACT_KEYS)
    assert facts["loads_meta"] is True and facts["error"] is None
    assert facts["revision"] == "rev1"
    assert facts["tasks"] == ["pick the cube", "place it in the bin"] and facts["n_tasks"] == 2
    assert facts["has_stats"] is True
    assert facts["license_declared"] == "apache-2.0"


def test_fetch_facts_v21_uses_jsonl_and_episode_stats() -> None:
    hub = _hub(FakeHub({"me/koch_test": V21_FILES}))
    facts = harvest.fetch_facts(hub, "me/koch_test")
    assert facts["revision"] == "abc123"  # from x-repo-commit when the listing gave no sha
    assert facts["tasks"][1] == "test"
    assert facts["has_stats"] is True
    assert facts["license_declared"] is None and facts["card_excerpt"] == ""


@pytest.mark.parametrize(("status", "word"), [(404, "not found"), (401, "gated")])
def test_unreadable_repo_is_recorded_not_raised(status: int, word: str) -> None:
    hub = _hub(FakeHub({}, statuses={"me/gone": status}))
    facts = harvest.fetch_facts(hub, "me/gone")
    assert facts["loads_meta"] is False and word in facts["error"]


def test_malformed_info_is_recorded() -> None:
    hub = _hub(FakeHub({"me/bad": {"meta/info.json": b"{not json"}}))
    facts = harvest.fetch_facts(hub, "me/bad")
    assert facts["loads_meta"] is False and "malformed" in facts["error"]


def test_invalid_repo_id_never_requested() -> None:
    fake = FakeHub({})
    facts = harvest.fetch_facts(_hub(fake), "../etc/passwd")
    assert facts["error"] == "invalid repo id" and fake.seen == []


# ------------------------------------------------------------------ rate limits


def test_429_backs_off_and_retries() -> None:
    fake = FakeHub({"me/so101_pick": V3_FILES})
    fake.throttle_once.add("https://huggingface.co/datasets/me/so101_pick/resolve/main/meta/info.json")
    sleeps: list[float] = []
    facts = harvest.fetch_facts(_hub(fake, sleeps), "me/so101_pick")
    assert facts["loads_meta"] is True
    assert sleeps[0] == 2.0


def test_low_remaining_budget_waits_for_window_reset() -> None:
    limiter = harvest.RateLimiter(sleep=(sleeps := []).append, clock=lambda: 100.0)
    limiter.update({"ratelimit": '"resolvers";r=3;t=42'})
    limiter.wait("resolvers")
    assert sleeps == [43.0]
    limiter.update({"ratelimit": '"api";r=400;t=10'})
    limiter.wait("api")
    assert sleeps == [43.0]


# ------------------------------------------------------------------ listing and slice


def _item(repo: str, downloads: int, tags: list[str] | None = None) -> dict:
    return {"id": repo, "downloads": downloads, "likes": 1, "lastModified": "2026-01-01",
            "tags": tags or ["LeRobot"], "sha": "s" + repo[-1]}


def test_listing_follows_link_cursor_and_sorts() -> None:
    nxt = "https://huggingface.co/api/datasets?cursor=1"
    fake = FakeHub({}, pages=[([_item("b/x", 5), _item("a/y", 9)], nxt), ([_item("c/z", 1)], None)])
    rows = harvest.list_datasets(_hub(fake))
    assert [row["repo_id"] for row in rows] == ["a/y", "b/x", "c/z"]
    assert set(rows[0]) >= {"repo_id", "downloads", "likes", "last_modified", "tags"}


def test_listing_cap() -> None:
    nxt = "https://huggingface.co/api/datasets?cursor=1"
    fake = FakeHub({}, pages=[([_item("b/x", 5), _item("a/y", 9)], nxt), ([_item("c/z", 1)], None)])
    assert len(harvest.list_datasets(_hub(fake), max_items=2)) == 2
    assert len(fake.seen) == 1


def test_listing_refuses_off_hub_next_link() -> None:
    fake = FakeHub({}, pages=[([_item("a/y", 9)], "https://evil.example/api?cursor=1")])
    with pytest.raises(harvest.ListingIncomplete) as err:
        harvest.list_datasets(_hub(fake))
    assert len(err.value.rows) == 1


def test_partial_listing_fails_and_keeps_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    nxt = "https://huggingface.co/api/datasets?cursor=1"
    fake = FakeHub({}, pages=[([_item("b/x", 5), _item("a/y", 9)], nxt)], statuses={})
    original = fake.__call__

    def broken(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("cursor") == "1":
            return httpx.Response(404)
        return original(request)

    real = harvest.make_client
    monkeypatch.setattr(harvest, "make_client", lambda: real(httpx.MockTransport(broken)))
    old = '{"repo_id": "keep/me", "downloads": 1, "likes": 0, "last_modified": null, "tags": []}\n'
    (tmp_path / "datasets.jsonl").write_text(old)
    parser = argparse.ArgumentParser()
    harvest.add_parser(parser.add_subparsers())
    args = parser.parse_args(["harvest", "--data-dir", str(tmp_path), "--max", "0"])
    assert harvest.run(args) == 2
    assert (tmp_path / "datasets.jsonl").read_text() == old
    assert "read 2 rows" in capsys.readouterr().err


def test_slice_strata_and_priority() -> None:
    rows = [harvest.listing_row(i) for i in [
        _item("lerobot/a", 1), _item("big/one", 1000), _item("big/two", 900),
        _item("me/so101_pick", 5), _item("me/koch_x", 50), _item("me/plain", 10),
        _item("me/tagged", 2, ["LeRobot", "so100"]), _item("me/robot", 1),
    ]]
    facts = {"me/robot": {"robot_type": "lekiwi"}}
    out = harvest.select_slice(rows, facts, target=6, top_n=2)
    assert [(r["repo_id"], r["stratum"]) for r in out] == [
        ("lerobot/a", "org"), ("big/one", "top"), ("big/two", "top"),
        ("me/koch_x", "family"), ("me/so101_pick", "family"), ("me/tagged", "family"),
    ]
    assert harvest.family_total(rows, facts) == 4


def test_harvest_is_resumable_and_sorted(tmp_path: Path) -> None:
    files = {"me/b": V3_FILES, "me/a": V21_FILES, "me/c": V3_FILES}
    fake = FakeHub(files)
    hub = _hub(fake)
    selected = [{"repo_id": r, "sha": None, "stratum": "top"} for r in ("me/b", "me/a")]
    path = tmp_path / "facts.jsonl"
    harvest.harvest_facts(hub, selected, path, workers=2)
    first = len(fake.seen)
    result = harvest.harvest_facts(hub, [*selected, {"repo_id": "me/c", "sha": None, "stratum": "top"}], path)
    assert result["fetched"] == 1 and result["total"] == 3
    assert len(fake.seen) - first == 4  # only me/c was read: info, tasks, stats, README
    repos = [json.loads(line)["repo_id"] for line in path.read_text().splitlines()]
    assert repos == ["me/a", "me/b", "me/c"]
    assert list(json.loads(path.read_text().splitlines()[0])) == list(harvest.FACT_KEYS)


def test_random_stratum_is_seeded_disjoint_and_sorted() -> None:
    rows = [harvest.listing_row(_item(f"o/r{i:03d}", i)) for i in range(200)]
    sel = harvest.select_slice(rows, target=10, top_n=10)
    one = harvest.add_random_stratum(rows, sel, 25)
    two = harvest.add_random_stratum(rows, sel, 25)
    assert one == two
    rand = [r["repo_id"] for r in one if r["stratum"] == "random"]
    assert len(rand) == 25 and rand == sorted(rand)
    assert not set(rand) & {r["repo_id"] for r in sel}


def test_repo_names_may_start_with_underscore() -> None:
    assert harvest.REPO_ID.match("lerobot-omx/_20261027_151007")
    assert not harvest.REPO_ID.match("_org/name")


def test_read_jsonl_falls_back_to_gzip(tmp_path: Path) -> None:
    import gzip

    (tmp_path / "x.jsonl.gz").write_bytes(gzip.compress(b'{"repo_id": "a/b"}\n'))
    assert harvest.read_jsonl(tmp_path / "x.jsonl") == [{"repo_id": "a/b"}]


# ------------------------------------------------------------------ features_merge_key (lerobot 0.7.1 parity)


def _video(**info: object) -> dict:
    base = {"video.height": 480, "video.width": 640, "video.codec": "av1", "video.pix_fmt": "yuv420p",
            "video.fps": 30, "video.channels": 3, "has_audio": False}
    base.update(info)
    return {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"], "info": base}


def _features(**cam: object) -> dict:
    return {"action": {"dtype": "float32", "shape": [6], "names": ["a", "b", "c", "d", "e", "f"]},
            "observation.images.wrist": _video(**cam)}


def test_merge_key_is_16_hex_and_order_free() -> None:
    a = _features()
    b = dict(reversed(list(a.items())))
    key = harvest.features_merge_key(a)
    assert len(key) == 16 and int(key, 16) >= 0
    assert harvest.features_merge_key(b) == key


def test_merge_key_ignores_video_encoder_settings_like_lerobot() -> None:
    # aggregate.py -> features_equal_for_merge drops VIDEO_ENCODER_INFO_KEYS (video.g, crf, preset, ...)
    plain = harvest.features_merge_key(_features())
    tuned = harvest.features_merge_key(_features(**{"video.g": 2, "video.crf": 30, "video.preset": 12,
                                                    "video.fast_decode": 0, "video.extra_options": {},
                                                    "video.video_backend": "pyav"}))
    assert tuned == plain


def test_merge_key_sees_codec_pix_fmt_and_per_feature_fps() -> None:
    plain = harvest.features_merge_key(_features())
    assert harvest.features_merge_key(_features(**{"video.codec": "h264"})) != plain
    assert harvest.features_merge_key(_features(**{"video.pix_fmt": "yuv444p"})) != plain
    with_fps = _features()
    with_fps["action"]["fps"] = 30  # the real merge failure: a per-feature fps one dataset lacks
    assert harvest.features_merge_key(with_fps) != plain


def test_merge_key_canonicalizes_depth_marker_like_lerobot() -> None:
    canonical = _features(is_depth_map=True)
    legacy_info = _features(**{"video.is_depth_map": True})
    legacy_video_info = _features()
    legacy_video_info["observation.images.wrist"]["video_info"] = {"video.is_depth_map": True}
    key = harvest.features_merge_key(canonical)
    assert harvest.features_merge_key(legacy_info) == key
    assert harvest.features_merge_key(legacy_video_info) == key
    assert harvest.features_merge_key(_features(is_depth_map=False)) == harvest.features_merge_key(_features())


def test_merge_key_treats_equal_numbers_as_python_does() -> None:
    a = _features()
    b = _features(**{"video.fps": 30.0})
    assert harvest.features_merge_key(a) == harvest.features_merge_key(b)


def test_parse_info_carries_merge_key_and_dtype_names() -> None:
    info = json.loads(_bytes("info_v3.json"))
    facts = harvest.parse_info(info)
    assert facts["features_merge_key"] == harvest.features_merge_key(info["features"])
    assert facts["features_dtype_names"]["observation.images.wrist"] == {
        "dtype": "video", "names": ["height", "width", "channels"]}
    assert facts["features_dtype_names"]["timestamp"] == {"dtype": "float32", "names": None}
    assert facts["feature_hashes"] == harvest.feature_hashes(info["features"])


def test_feature_hashes_are_per_feature_and_ignore_the_key_name() -> None:
    a = _features()
    hashes = harvest.feature_hashes(a)
    assert set(hashes) == set(a) and all(len(h) == 16 and int(h, 16) >= 0 for h in hashes.values())
    renamed = {"action": a["action"], "observation.images.top": a["observation.images.wrist"]}
    assert harvest.feature_hashes(renamed)["observation.images.top"] == hashes["observation.images.wrist"]
    assert harvest.features_merge_key(renamed) != harvest.features_merge_key(a)
    # the same normalization as the merge key: encoder settings ignored, codec seen
    assert harvest.feature_hashes(_features(**{"video.crf": 30, "video.g": 2})) == hashes
    h264 = harvest.feature_hashes(_features(**{"video.codec": "h264"}))
    assert h264["action"] == hashes["action"]
    assert h264["observation.images.wrist"] != hashes["observation.images.wrist"]
    assert harvest.feature_hashes(_features(**{"video.fps": 30.0})) == hashes


def test_refresh_features_adds_feature_hashes_to_keyed_facts(tmp_path: Path) -> None:
    info = json.loads(_bytes("info_v3.json"))
    keyed = dict(harvest.empty_facts("me/a", "rev1", None), loads_meta=True,
                 features_merge_key=harvest.features_merge_key(info["features"]),
                 features_dtype_names=harvest.features_dtype_names(info["features"]))
    del keyed["feature_hashes"]
    path = tmp_path / "facts.jsonl"
    path.write_text(json.dumps(keyed) + "\n")
    fake = FakeHub({"me/a": V3_FILES})
    result = harvest.refresh_features(_hub(fake), path)
    assert result["refreshed"] == 1
    (fact,) = harvest.read_jsonl(path)
    assert fact["feature_hashes"] == harvest.feature_hashes(info["features"])
    assert fact["features_merge_key"] == keyed["features_merge_key"]


def test_refresh_features_only_reads_info_and_is_resumable(tmp_path: Path) -> None:
    old = {k: v for k, v in harvest.empty_facts("me/a", "rev1", None).items() if k not in harvest.FEATURE_KEYS}
    rows = [dict(old, repo_id="me/a", loads_meta=True), dict(old, repo_id="me/b", loads_meta=True),
            dict(old, repo_id="me/gone", loads_meta=False, error="meta/info.json: HTTP 404 (not found)")]
    path = tmp_path / "facts.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    fake = FakeHub({"me/a": V3_FILES}, statuses={"me/b": 503})
    result = harvest.refresh_features(_hub(fake), path)
    assert {r.url.path for r in fake.seen} == {"/datasets/me/a/resolve/rev1/meta/info.json",
                                               "/datasets/me/b/resolve/rev1/meta/info.json"}
    facts = {r["repo_id"]: r for r in harvest.read_jsonl(path)}
    assert facts["me/a"]["features_merge_key"] == harvest.features_merge_key(
        json.loads(_bytes("info_v3.json"))["features"])
    assert facts["me/b"]["features_merge_key"] is None and facts["me/gone"]["features_merge_key"] is None
    assert (result["refreshed"], result["failed"]) == (1, 1)
    assert list(facts["me/a"]) == list(harvest.FACT_KEYS)
    fake.statuses = {}
    fake.files["me/b"] = V3_FILES
    fake.seen.clear()
    harvest.refresh_features(_hub(fake), path)
    assert [r.url.path for r in fake.seen] == ["/datasets/me/b/resolve/rev1/meta/info.json"]


def test_card_excerpt_redacts_emails_and_home_paths():
    from robocensus.harvest import card_excerpt, redact_personal
    text = "Contact: jane.doe@lab.example.org. Data at /Users/jane/runs/x and /home/bob/out; see /root/workdir."
    out = redact_personal(text)
    assert "jane.doe" not in out and "<email removed>" in out
    assert "/Users/<user>/runs/x" in out and "/home/<user>/out" in out and "/root/workdir" in out
    assert "<email removed>" in card_excerpt("Write to a@b.co")


def test_stats_file_present_is_none_when_the_hub_does_not_answer() -> None:
    fake = FakeHub({"me/a": V3_FILES, "me/old": V21_FILES, "me/none": {}}, statuses={"me/down": 503})
    hub = _hub(fake)
    assert harvest.stats_file_present(hub, "me/a", "main", "v3.0") is True
    assert harvest.stats_file_present(hub, "me/old", "main", "v2.1") is True  # episodes_stats.jsonl
    assert harvest.stats_file_present(hub, "me/none", "main", "v3.0") is False
    assert harvest.stats_file_present(hub, "me/down", "main", "v3.0") is None
