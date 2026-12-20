"""robocensus conversion: the per-feature fps marker written by lerobot's v2.1 -> v3.0 conversion."""
from __future__ import annotations

import json
from pathlib import Path

from robocensus import conversion, harvest

FIX = Path(__file__).parent / "fixtures"
VIDEO = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"],
         "info": {"video.fps": 30.0, "video.codec": "av1"}}
STATE = {"dtype": "float32", "shape": [6], "names": ["a", "b", "c", "d", "e", "f"]}


def _features(marker: bool) -> dict:
    extra = {"fps": 30} if marker else {}
    return {"observation.state": {**STATE, **extra}, "action": {**STATE, **extra},
            "observation.images.front": dict(VIDEO)}


def test_marker_is_only_on_non_video_features():
    assert conversion.has_marker(_features(True))
    assert not conversion.has_marker(_features(False))
    # a video feature's own fps (in info) is not the marker
    assert not conversion.has_marker({"cam": {**VIDEO, "fps": 30}})


def test_as_converted_mirrors_lerobot_convert_info():
    out = conversion.as_converted(_features(False), 30.0)
    assert out["observation.state"]["fps"] == 30 and isinstance(out["observation.state"]["fps"], int)
    assert "fps" not in out["observation.images.front"]
    assert out == _features(True)


def test_keys_for_v21_predicts_the_key_of_a_converted_dataset():
    v21 = {"codebase_version": "v2.1", "fps": 30, "features": _features(False)}
    converted = {"codebase_version": "v3.0", "fps": 30, "features": _features(True)}
    native = {"codebase_version": "v3.0", "fps": 30, "features": _features(False)}
    k21, kconv, knat = (conversion.keys_for(i) for i in (v21, converted, native))
    assert k21["kc"] == kconv["kc"] == harvest.features_merge_key(_features(True))
    assert knat["kc"] == harvest.features_merge_key(_features(False))  # v3.x keeps its own key
    assert k21["kn"] == kconv["kn"] == knat["kn"]
    assert (k21["m"], kconv["m"], knat["m"]) == (False, True, False)


def test_real_v21_fixture_gets_a_marker_only_after_conversion():
    info = json.loads((FIX / "info_v21.json").read_text())
    keys = conversion.keys_for(info)
    assert keys["m"] is False and keys["kc"] != harvest.features_merge_key(info["features"])


def _rec(repo, version, key, robot="so101_follower", fps=30):
    return {"repo_id": repo, "codebase_version": version, "features_merge_key": key, "robot_type": robot,
            "fps": fps, "loads_meta": True}


def test_summarize_counts_pairs_blocked_only_by_the_marker():
    native, conv = harvest.features_merge_key(_features(False)), harvest.features_merge_key(_features(True))
    kn = native
    records = [_rec("a/native1", "v3.0", native), _rec("b/native2", "v3.0", native),
               _rec("c/converted", "v3.0", conv), _rec("d/old", "v2.1", native),
               _rec("e/koch", "v3.0", conv, robot="koch")]
    rows = {"a/native1": {"m": False, "kc": native, "kn": kn}, "b/native2": {"m": False, "kc": native, "kn": kn},
            "c/converted": {"m": True, "kc": conv, "kn": kn}, "d/old": {"m": False, "kc": conv, "kn": kn},
            "e/koch": {"m": True, "kc": conv, "kn": kn}}
    t = conversion.summarize(records, rows)
    assert t["v3"]["with_marker"] == {"k": 2, "n": 4, "pct": 50.0}
    # so101: native1-native2 mergeable; converted-native1 and converted-native2 blocked only by the marker
    assert t["v3_pairs"] == {"mergeable_now": 1, "blocked_only_by_marker": 2, "pct_more_if_marker_ignored": 200.0}
    assert t["v3_datasets_with_no_partner_that_would_have_one"]["k"] == 1  # c/converted
    # d/old after conversion matches c/converted (same robot and fps), not the koch one
    assert t["v21"]["partner_after_conversion"]["k"] == 1
    assert t["v21"]["match_only_native_datasets"]["k"] == 0


def test_v21_that_matches_only_native_datasets_is_counted():
    native = harvest.features_merge_key(_features(False))
    conv = harvest.features_merge_key(_features(True))
    records = [_rec("a/native1", "v3.0", native), _rec("d/old", "v2.1", native)]
    rows = {"a/native1": {"m": False, "kc": native, "kn": native}, "d/old": {"m": False, "kc": conv, "kn": native}}
    t = conversion.summarize(records, rows)
    assert t["v21"]["partner_after_conversion"]["k"] == 0
    assert t["v21"]["match_only_native_datasets"]["k"] == 1


def test_converted_key_map_and_build():
    rows = {"d/old": {"m": False, "kc": "abc", "kn": "def"}}
    res = conversion.build([_rec("d/old", "v2.1", "zzz")], rows, failed=0, generated="2026-12-20T00:00:00Z")
    assert res["schema"] == "robocensus.conversion/v1" and "convert_info" in res["source"]
    assert conversion.converted_key_map(res) == {"d/old": "abc"}
    assert conversion.converted_key_map(None) == {}
    assert "Conversion marker" in conversion.render_text(res)


def test_converting_all_v21_counts_partners_among_them_and_tags():
    native = harvest.features_merge_key(_features(False))
    conv = harvest.features_merge_key(_features(True))
    records = [_rec("a/v3", "v3.0", native), _rec("d/old1", "v2.1", native), _rec("e/old2", "v2.1", native),
               _rec("f/old3", "v2.1", native, robot="koch")]
    rows = {"a/v3": {"m": False, "kc": native, "kn": native},
            "d/old1": {"m": False, "kc": conv, "kn": native, "t": True},
            "e/old2": {"m": False, "kc": conv, "kn": native, "t": False},
            "f/old3": {"m": False, "kc": conv, "kn": native, "t": None}}
    t = conversion.summarize(records, rows)
    # old1 and old2 merge with each other after conversion; old3 (koch) has nobody
    assert t["v21"]["any_partner_after_converting_all"] == {"k": 2, "n": 3, "pct": 66.7}
    assert t["v21"]["with_v21_tag"] == {"k": 1, "n": 2, "pct": 50.0}  # unknown (None) not counted
    so101 = next(g for g in t["largest_group"] if g["robot_type"] == "so101_follower")
    assert so101 == {"robot_type": "so101_follower", "now": 1, "after_conversion": 2}


def test_has_v21_tag_reads_the_refs_api():
    import httpx

    def handler(request):
        if request.url.path.endswith("/tagged/refs"):
            return httpx.Response(200, json={"tags": [{"name": "v2.1"}], "branches": []})
        if request.url.path.endswith("/untagged/refs"):
            return httpx.Response(200, json={"tags": [], "branches": [{"name": "main"}]})
        return httpx.Response(404)

    hub = harvest.Hub(harvest.make_client(httpx.MockTransport(handler)))
    assert conversion.has_v21_tag(hub, "o/tagged") is True
    assert conversion.has_v21_tag(hub, "o/untagged") is False
    assert conversion.has_v21_tag(hub, "o/missing") is None
