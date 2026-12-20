import json

import httpx

from robocensus import harvest
from robocensus.dupes import candidate_groups, data_fingerprint, find, identical_map, render_text


def rec(rid, e=10, f=300, key="k1", **over):
    return {"repo_id": rid, "loads_meta": True, "robot_type": "so101_follower", "fps": 30,
            "features_merge_key": key, "total_episodes": e, "total_frames": f, **over}


def test_candidates_need_same_key_and_counts():
    rows = [rec("a/1"), rec("b/1"), rec("c/1", f=301), rec("d/1", key="k2"), rec("e/1", loads_meta=False)]
    assert candidate_groups(rows) == [["a/1", "b/1"]]


def test_find_marks_only_equal_hash_sets_identical():
    rows = [rec("a/1"), rec("b/1"), rec("c/1")]
    prints = {"a/1": frozenset({"sha256:x"}), "b/1": frozenset({"sha256:x"}), "c/1": frozenset({"sha256:y"})}
    res = find(rows, prints.get)
    assert res["groups"][0]["identical"] == [["a/1", "b/1"]]
    assert res["totals"]["redundant_copies"] == 1 and res["totals"]["cross_owner_groups"] == 1
    assert identical_map(res)["a/1"] == ["b/1"]
    assert "byte-identical" in render_text(res)


def test_failed_listing_is_never_identical():
    rows = [rec("a/1"), rec("b/1")]
    res = find(rows, lambda r: None)
    assert res["groups"][0]["identical"] == [] and res["listing_failed"] == 2


def test_fingerprint_follows_pagination():
    pages = {
        "/api/datasets/a/1/tree/main/data": (
            [{"type": "file", "path": "data/chunk-000/file-000.parquet", "lfs": {"oid": "aa"}}],
            {"link": '<https://huggingface.co/api/datasets/a/1/tree/main/data?cursor=2>; rel="next"'}),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("cursor") == "2":
            return httpx.Response(200, json=[{"type": "file", "path": "data/x.json", "size": 5},
                                             {"type": "directory", "path": "data/chunk-001"}])
        body, headers = pages[request.url.path]
        return httpx.Response(200, json=body, headers=headers)

    hub = harvest.Hub(harvest.make_client(httpx.MockTransport(handler)))
    assert data_fingerprint(hub, "a/1") == frozenset({"sha256:aa", "x.json:5"})


def test_fingerprint_none_on_404():
    hub = harvest.Hub(harvest.make_client(httpx.MockTransport(lambda r: httpx.Response(404, json={}))))
    assert data_fingerprint(hub, "a/1") is None
    json.dumps(find([rec("a/1"), rec("b/1")], lambda r: None))  # serializable
