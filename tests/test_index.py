

def test_listing_is_read_from_gzip(tmp_path):
    import gzip
    import json as _json

    from robocensus.index import _read_listing
    with gzip.open(tmp_path / "datasets.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(_json.dumps({"repo_id": "a/b", "downloads": 7}) + "\n")
    assert _read_listing(tmp_path) == [{"repo_id": "a/b", "downloads": 7}]
    assert _read_listing(tmp_path / "missing") == []


def test_labeling_runs_count_labeled_records_per_batch_range(tmp_path):
    import json as _json

    from robocensus.index import labeling_runs
    (tmp_path / "batches").mkdir()
    for n, ids in ((1, ["a/1", "a/2"]), (2, ["a/3"])):
        (tmp_path / "batches" / f"batch-{n:03d}.json").write_text(
            _json.dumps({"datasets": [{"repo_id": i} for i in ids]}), encoding="utf-8")
    runs = {"runs": [{"id": "R1", "first_batch": 1, "last_batch": 1, "served_models": None},
                     {"id": "R2", "first_batch": 2, "last_batch": 5, "served_models": None}]}
    (tmp_path / "labeling_runs.json").write_text(_json.dumps(runs), encoding="utf-8")
    out = labeling_runs(tmp_path, {"a/1", "a/3", "z/9"})
    assert [(r["id"], r["records"]) for r in out] == [("R1", 1), ("R2", 1)]
    assert labeling_runs(tmp_path / "none", set()) == []
