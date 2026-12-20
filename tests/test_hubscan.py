"""robocensus hub: one meta/info.json per listed dataset, and Hub-wide merge numbers."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from robocensus import hubscan
from robocensus.harvest import Hub, RateLimiter, make_client

FIX = Path(__file__).parent / "fixtures"
INFO_V3 = json.loads((FIX / "info_v3.json").read_text())
INFO_V21 = json.loads((FIX / "info_v21.json").read_text())


def _listing(repo: str, **over) -> dict:
    return {"repo_id": repo, "downloads": 7, "tags": ["LeRobot", "license:apache-2.0"],
            "last_modified": "2026-12-01T00:00:00.000Z", **over}


def _hub(handler) -> Hub:
    limiter = RateLimiter(sleep=lambda _s: None)
    return Hub(make_client(httpx.MockTransport(handler)), limiter)


def test_fetch_row_reads_info_json_only():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json=INFO_V3, headers={"x-repo-commit": "abc"})

    row = hubscan.fetch_row(_hub(handler), _listing("alice/ds"))
    assert seen == ["/datasets/alice/ds/resolve/main/meta/info.json"]
    assert row["loads_meta"] is True and row["error"] is None and row["revision"] == "abc"
    assert row["features_merge_key"] and row["kc"] == row["features_merge_key"] and row["m"] is False
    assert row["license"] == "apache-2.0" and row["downloads"] == 7
    assert set(row) == set(hubscan.LEAN_KEYS)


def test_fetch_row_v21_gets_the_converted_key():
    row = hubscan.fetch_row(_hub(lambda r: httpx.Response(200, json=INFO_V21)), _listing("bob/old"))
    assert row["codebase_version"] == "v2.1"
    assert row["kc"] and row["kc"] != row["features_merge_key"]


def test_fetch_row_records_gated_and_malformed_without_raising():
    gated = hubscan.fetch_row(_hub(lambda r: httpx.Response(401)), _listing("carol/gated"))
    assert gated["loads_meta"] is False and "401" in gated["error"]
    bad = hubscan.fetch_row(_hub(lambda r: httpx.Response(200, content=b"{not json")), _listing("dave/bad"))
    assert bad["loads_meta"] is False and "malformed" in bad["error"]
    assert hubscan.fetch_row(_hub(lambda r: httpx.Response(200)), _listing("../x"))["error"] == "invalid repo id"


def test_read_partial_skips_a_line_cut_by_an_interrupted_run(tmp_path):
    p = tmp_path / "partial.jsonl"
    p.write_text(json.dumps({"repo_id": "a/b", "loads_meta": True}) + "\n{\"repo_id\": \"c/", encoding="utf-8")
    assert list(hubscan.read_partial(p)) == ["a/b"]


def _row(repo, key, *, version="v3.0", robot="so101_follower", fps=30, kc=None, m=False, ep=10, fr=1000):
    return {"repo_id": repo, "loads_meta": True, "codebase_version": version, "robot_type": robot, "fps": fps,
            "features_merge_key": key, "kc": kc or key, "m": m, "total_episodes": ep, "total_frames": fr}


def _rows():
    return [
        _row("a/1", "k1"), _row("a/2", "k1"), _row("a/3", "k1"),      # a group of 3
        _row("b/1", "k2"),                                              # alone
        _row("c/1", "k1", fps=15),                                      # same features, other fps: alone
        _row("d/old", "k-old", version="v2.1", kc="k1"),                # joins k1 after conversion
        _row("e/conv", "k3", m=True),
        {"repo_id": "f/gated", "loads_meta": False, "error": "meta/info.json: HTTP 401 (gated or private)"},
        {"repo_id": "g/none", "loads_meta": False, "error": "meta/info.json: HTTP 404 (not found)"},
    ]


def test_summarize_counts_partners_groups_and_conversion_gain():
    t = hubscan.summarize(_rows())
    assert t["listed"] == 9 and t["info_read"]["n"] == 7
    assert t["not_read"] == {"gated_or_private": 1, "no_info_json": 1}
    assert t["lerobot_071_readable"]["n"] == 6
    assert t["merge_now"]["with_partner"] == {"n": 3, "pct": 50.0}
    assert t["merge_now"]["largest"][0] == {"robot_type": "so101_follower", "fps": 30, "datasets": 3, "owners": 1,
                                            "top_owner_share_pct": 100.0, "episodes": 30, "frames": 3000}
    assert t["merge_now"]["with_partner_other_owner"] == {"n": 0, "pct": 0.0}  # a/1, a/2, a/3: one owner
    assert t["merge_after_converting_v21"]["largest"][0]["datasets"] == 4
    assert t["v3_with_conversion_marker"]["n"] == 1


def test_fragmentation_needs_enough_datasets_per_robot(monkeypatch):
    monkeypatch.setattr(hubscan, "MIN_ROBOT_DATASETS", 3)
    frag = hubscan.fragmentation(_rows())
    assert frag == [{"robot_type": "so101_follower", "datasets": 6, "owners": 4, "merge_groups": 4,
                     "largest_group": 3, "largest_group_pct": 50.0, "largest_group_owners": 1}]


def test_rows_round_trip_gzipped(tmp_path):
    p = tmp_path / "hub" / "rows.jsonl.gz"
    rows = [hubscan.lean_row(_listing("z/b"), None, None, error="x", revision=None),
            hubscan.lean_row(_listing("a/b"), None, None, error="y", revision=None)]
    hubscan.write_rows(p, rows)
    back = hubscan.read_rows(p)
    assert [r["repo_id"] for r in back] == ["a/b", "z/b"]
    assert set(back[0]) == set(hubscan.LEAN_KEYS)


def test_coverage_counts_rows_and_downloads():
    listing = {"a/1": {"repo_id": "a/1", "downloads": 90}, "b/2": {"repo_id": "b/2", "downloads": 10},
               "c/3": {"repo_id": "c/3", "downloads": None}}
    cov = hubscan.coverage([{"repo_id": "a/1"}], listing)
    assert cov["rows"] == 1 and cov["listed"] == 3 and cov["complete"] is False
    assert cov["downloads_covered_pct"] == 90.0
    assert hubscan.coverage([{"repo_id": k} for k in listing], listing)["complete"] is True


def test_robot_source_says_a_partial_scan_is_partial(tmp_path):
    from robocensus import robot

    (tmp_path / "hub.json").write_text(json.dumps({"scope": {"rows": 10, "listed": 100, "complete": False,
                                                             "downloads_covered_pct": 70.0}}), encoding="utf-8")
    assert "10 of 100" in robot._hub_source(tmp_path / "hub.json")
    assert robot._hub_source(tmp_path / "missing.json") == robot.SOURCE_HUB


def test_json_nested_too_deeply_is_recorded_as_malformed_in_every_hub_reader():
    from robocensus import fitspec, harvest, partners

    deep = b"[" * 100_000
    hub = _hub(lambda r: httpx.Response(200, content=deep))
    assert "malformed" in hubscan.fetch_row(hub, _listing("eve/deep"))["error"]
    assert "malformed" in harvest.fetch_facts(hub, "eve/deep")["error"]
    assert harvest._refresh_one(hub, {"repo_id": "eve/deep", "revision": "abc"}) is None
    with pytest.raises(partners.PartnersError, match="not valid JSON"):
        partners.fetch_target(hub, "eve/deep")
    with pytest.raises(fitspec.FitError, match="not valid JSON"):
        fitspec._json(hub, "https://huggingface.co/api/models/eve/deep", "api", "eve/deep")


def test_keep_rows_in_memory_parses_once_and_rereads_a_rebuilt_file(tmp_path, monkeypatch):
    path = tmp_path / "hub-facts.jsonl.gz"
    hubscan.write_rows(path, [{"repo_id": "a/b", "loads_meta": True}])
    monkeypatch.setitem(hubscan._ROW_CACHE, "on", True)
    monkeypatch.setitem(hubscan._ROW_CACHE, "key", None)
    calls = []
    real = hubscan._parse_rows
    monkeypatch.setattr(hubscan, "_parse_rows", lambda p: calls.append(p) or real(p))
    first = hubscan.read_rows(path)
    first[0]["added_by_caller"] = True
    again = hubscan.read_rows(path)
    assert [r["repo_id"] for r in again] == ["a/b"] and "added_by_caller" not in again[0] and len(calls) == 1
    hubscan.write_rows(path, [{"repo_id": "c/d", "loads_meta": True}, {"repo_id": "e/f", "loads_meta": False}])
    assert [r["repo_id"] for r in hubscan.read_rows(path)] == ["c/d", "e/f"] and len(calls) == 2
