

def test_listing_is_read_from_gzip(tmp_path):
    import gzip
    import json as _json

    from robocensus.index import _read_listing
    with gzip.open(tmp_path / "datasets.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(_json.dumps({"repo_id": "a/b", "downloads": 7}) + "\n")
    assert _read_listing(tmp_path) == [{"repo_id": "a/b", "downloads": 7}]
    assert _read_listing(tmp_path / "missing") == []
