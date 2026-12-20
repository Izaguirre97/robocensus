"""Tests for robocensus.site: building census.min.json and the static explorer files."""
from __future__ import annotations

import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

from robocensus import site

FIXTURES = Path(__file__).parent / "fixtures"
SITE_DIR = Path(__file__).resolve().parents[1] / "site"


def _build(tmp_path: Path, **overrides) -> dict:
    out = tmp_path / "census.min.json"
    paths = {
        "records_path": FIXTURES / "census.jsonl",
        "state_path": FIXTURES / "state.json",
        "index_stats_path": FIXTURES / "index_stats.json",
        "audit_path": tmp_path / "missing-audit.json",
    }
    paths.update(overrides)
    site.build_site(out_path=out, generated="2026-12-20T12:00:00Z", **paths)
    return json.loads(out.read_text())


def test_build_site_rows_and_facets(tmp_path):
    data = _build(tmp_path)
    assert data["schema"] == "robocensus.site/v1"
    rows = data["datasets"]
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)
    assert len(rows) == 8
    pick = next(r for r in rows if r["id"] == "alice/so101_pick_cube")
    assert pick["robot"] == "so101" and pick["loads"] is True and pick["status"] == "usable"
    assert pick["wrist"] is True and pick["scene"] is True and pick["episodes"] == 120
    assert pick["task"] == "pick cube place box"
    broken = next(r for r in rows if r["id"] == "frank/broken")
    assert broken["loads"] is False and broken["status"] is None
    assert "so101" in data["facets"]["robot"]
    assert "pick_place" in data["facets"]["skill"]


def test_build_site_indexed_counts_come_from_data(tmp_path):
    data = _build(tmp_path)
    idx = data["indexed"]
    assert idx["n"] == 8
    assert idx["loads"] == 7
    assert idx["with_llm"] == 7
    assert idx["usable"] == 3 and idx["uninformative"] == 3 and idx["multi"] == 1
    assert idx["has_stats"] == 7
    assert data["state"]["listing"]["listed"] == 91234
    assert data["headline"][0]["value"] == 91234


def test_build_site_trust_panel(tmp_path):
    data = _build(tmp_path)
    trust = data["trust"]
    assert trust["rejections"] == {"records": 1, "fields": 1}
    assert trust["abstentions"] == {"uninformative": 3, "of": 7}
    assert trust["served_models"]["accounts/fireworks/models/test-model"] == 6
    assert trust["tokens_per_second"] == 1234.5
    assert trust["wall_seconds"] == 61.2
    assert trust["audit"] is None  # missing -> the page says "not measured yet"


def test_build_site_reads_audit_when_present(tmp_path):
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps({
        "n_sampled": 60, "seed": 20261220, "auditor": "human (builder)", "date": "2026-12-20",
        "fields": {"task_label": {"raw_agreement": 0.9, "ci95": [0.8, 0.95], "n_decided": 58},
                   "camera_roles": {"raw_agreement": 0.8, "ci95": [0.7, 0.9], "n_decided": 55},
                   "task_status": {"kappa": {"applicable": True, "value": 0.7, "n": 57}}}}))
    data = _build(tmp_path, audit_path=audit_path)
    assert data["trust"]["audit"]["task_label"]["raw_agreement"] == 0.9
    assert data["trust"]["audit"]["seed"] == 20261220


def test_build_site_missing_optional_files(tmp_path):
    data = _build(tmp_path, state_path=tmp_path / "no.json", index_stats_path=tmp_path / "no2.json")
    assert data["state"] is None
    assert data["trust"]["tokens_per_second"] is None
    # served models fall back to what the records say
    assert data["trust"]["served_models"]["accounts/fireworks/models/other-model"] == 1


def test_wall_has_real_before_after_pairs(tmp_path):
    data = _build(tmp_path)
    wall = data["wall"]
    assert 1 <= len(wall) <= 20
    originals = {w["before"] for w in wall}
    assert "test" in originals and "Up" in originals
    up = next(w for w in wall if w["before"] == "Up")
    assert up["after"] is None and up["status"] == "uninformative"
    # every pair is a real row
    ids = {r["id"] for r in data["datasets"]}
    assert all(w["id"] in ids for w in wall)


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        self.tags.append((tag, d))
        if "id" in d:
            self.ids.add(d["id"])


def test_static_explorer_structure():
    html = (SITE_DIR / "index.html").read_text()
    p = _Collector()
    p.feed(html)
    assert html.startswith("<!DOCTYPE html>")
    tags = [t for t, _ in p.tags]
    assert "main" in tags and "header" in tags
    assert ("html", {"lang": "en"}) in p.tags
    for needed in ("search", "f-robot", "f-skill", "f-cams", "f-usable", "f-min-eps", "f-license",
                   "results", "wall", "trust", "headline", "result-count"):
        assert needed in p.ids, needed
    # every input has a label
    labelled = {d.get("for") for t, d in p.tags if t == "label"}
    for t, d in p.tags:
        if t in ("input", "select") and d.get("type") != "hidden":
            assert d.get("id") in labelled or d.get("aria-label"), d
    # no external resources, no build step
    assert not re.search(r'(src|href)="https?://(?!huggingface\.co)', html)
    js = (SITE_DIR / "app.js").read_text()
    assert "data/census.min.json" in js and "brand.json" in js
    assert "not measured yet" in js
    assert "innerHTML" not in js  # all untrusted text goes through textContent
    brand = json.loads((SITE_DIR / "brand.json").read_text())
    assert {"name", "tagline", "pitch", "hero", "colors", "fonts"} <= set(brand)
    assert brand["name"] == "RoboCensus"


def test_explorer_contrast_meets_wcag_aa():
    brand = json.loads((SITE_DIR / "brand.json").read_text())
    c = brand["colors"]
    assert site.contrast_ratio(c["text"], c["bg"]) >= 4.5
    assert site.contrast_ratio(c["muted"], c["bg"]) >= 4.5
    assert site.contrast_ratio(c["link"], c["bg"]) >= 4.5
    assert site.contrast_ratio(c["ok"], c["bg"]) >= 4.5
    assert site.contrast_ratio(c["bad"], c["bg"]) >= 4.5
    # the brand amber is too light for text on paper (about 1.9:1), so it is only a fill
    # behind ink text, never a text colour on paper
    assert site.contrast_ratio(c["accent_text"], c["accent"]) >= 4.5
    css = (SITE_DIR / "styles.css").read_text()
    assert not re.search(r"(?<![-\w])color:\s*var\(--accent\)", css)


def test_cli_site_build_writes_into_site_dir(tmp_path):
    from robocensus import cli

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in ("census.jsonl", "state.json", "index_stats.json"):
        shutil.copy(FIXTURES / name, data_dir / name)
    out = tmp_path / "site" / "data" / "census.min.json"
    rc = cli.main(["site", "build", "--data-dir", str(data_dir), "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text())["indexed"]["n"] == 8


def test_cli_audit_sheet_and_score(tmp_path):
    from robocensus import cli

    out_dir = tmp_path / "audit"
    rc = cli.main(["audit", "sheet", "--robocensus", str(FIXTURES / "census.jsonl"), "--out-dir", str(out_dir)])
    assert rc == 0 and (out_dir / "sheet.html").exists()
    meta = json.loads((out_dir / "sample.json").read_text())
    answers = {"schema": "robocensus.audit_answers/v1", "seed": meta["seed"], "sample_id": meta["sample_id"],
               "answers": [{"repo_id": it["repo_id"], "task": "correct", "cameras": "wrong"}
                           for it in meta["items"]]}
    (out_dir / "audit_answers.json").write_text(json.dumps(answers))
    rc = cli.main(["audit", "score", "--sample", str(out_dir / "sample.json"),
                   "--answers", str(out_dir / "audit_answers.json"), "--out-dir", str(out_dir)])
    assert rc == 0
    assert json.loads((out_dir / "audit.json").read_text())["fields"]["camera_roles"]["raw_agreement"] == 0.0


def test_trust_speed_is_null_when_no_llm_calls(tmp_path):
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({"llm": {"calls": 0, "mean_tok_per_s": None, "wall_s_total": 0}}))
    data = _build(tmp_path, index_stats_path=stats)
    assert data["trust"]["tokens_per_second"] is None
    assert data["trust"]["wall_seconds"] is None


def test_headline_does_not_say_every_or_atlas(tmp_path):
    data = _build(tmp_path)
    labels = " ".join(h["label"] for h in data["headline"])
    assert "RoboCensus" not in labels


def test_trust_shows_measured_checks_against_lerobot(tmp_path):
    parity = tmp_path / "parity.json"
    parity.write_text(json.dumps({"pairs_checked": 3160, "pairs_agree": 3160, "lerobot_version": "0.7.1",
                                  "date": "2026-12-20", "repo_ids": ["a/b"] * 80}))
    loadable = tmp_path / "loadable.json"
    loadable.write_text(json.dumps({"checked": 25, "passed": 24, "lerobot_version": "0.7.1", "date": "2026-12-20"}))
    data = _build(tmp_path, parity_path=parity, loadable_path=loadable)
    assert data["trust"]["merge_parity"]["pairs_agree"] == 3160
    assert data["trust"]["merge_parity"]["datasets"] == 80
    assert data["trust"]["loadable"] == {"checked": 25, "passed": 24, "lerobot_version": "0.7.1",
                                         "date": "2026-12-20"}
    missing = _build(tmp_path)
    assert missing["trust"]["merge_parity"] is None and missing["trust"]["loadable"] is None


def test_site_row_carries_merge_key_fps_and_codebase(tmp_path):
    records = tmp_path / "census.jsonl"
    base = dict(json.loads((FIXTURES / "census.jsonl").read_text().splitlines()[0]), downloads=None)
    rows = [dict(base, repo_id="o/v3", features_merge_key="34181d72c6279c10", fps=30, codebase_version="v3.0"),
            dict(base, repo_id="o/broken", loads_meta=False, features_merge_key=None, fps=None,
                 codebase_version=None)]
    records.write_text("".join(json.dumps(r) + "\n" for r in rows))
    listing = tmp_path / "datasets.jsonl"
    listing.write_text(json.dumps({"repo_id": "o/v3", "downloads": 321}) + "\n")
    data = _build(tmp_path, records_path=records, listing_path=listing)
    v3 = next(r for r in data["datasets"] if r["id"] == "o/v3")
    assert (v3["mk"], v3["fps"], v3["cv"]) == ("34181d72c6279c10", 30, "v3.0")
    assert v3["downloads"] == 321  # filled from the Hub listing when the record has none
    broken = next(r for r in data["datasets"] if r["id"] == "o/broken")
    assert broken["mk"] is None and broken["downloads"] is None


def test_explorer_has_accessible_partners_box():
    html = (SITE_DIR / "index.html").read_text()
    p = _Collector()
    p.feed(html)
    for needed in ("partners-form", "partners-id", "partners-status", "partners-list"):
        assert needed in p.ids, needed
    attrs = {d["id"]: d for _, d in p.tags if "id" in d}
    assert attrs["partners-status"].get("aria-live") == "polite"
    assert "partners-id" in {d.get("for") for t, d in p.tags if t == "label"}
    assert ("button", {"type": "submit", "class": "ghost"}) in p.tags  # Enter submits: keyboard works
    js = (SITE_DIR / "app.js").read_text()
    assert "partners-form" in js and "r.mk === t.mk" in js and "r.fps === t.fps" in js
    assert ("'s merge check would accept this group (same merge key; key parity with lerobot \" + how + \").\""
            in js)
    assert "checked on \" + fmtInt(mp.pairs_agree) + \" of \" + fmtInt(mp.pairs_checked) + \" pairs\"" in js
    assert "Training utility: not measured." in js


def test_committed_site_data_stays_small_and_has_merge_keys():
    path = SITE_DIR / "data" / "census.min.json"
    assert path.stat().st_size < 1_500_000
    rows = json.loads(path.read_text())["datasets"]
    assert all({"mk", "fps", "cv"} <= set(r) for r in rows)
    assert sum(1 for r in rows if r["mk"]) > 0
