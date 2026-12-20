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
    # no `human_auditor: true` in the file -> not shown as a human audit
    assert data["trust"]["audit"]["human_auditor"] is False


def _agent_audit(auditor: str, task: float, cams: float) -> dict:
    return {"schema": "robocensus.audit/v1", "auditor": auditor, "human_auditor": False, "date": "2026-12-20",
            "n_sampled": 60, "n_answered": 60, "seed": 20261220,
            "fields": {"task_label": {"raw_agreement": task, "ci95": [0.7, 0.9], "n_decided": 60, "correct": 51},
                       "camera_roles": {"raw_agreement": cams, "ci95": [0.8, 1.0], "n_decided": 59, "correct": 57},
                       "task_status": {"kappa": {"applicable": True, "value": 0.779, "n": 60}}}}


def _audit_data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    for sub, auditor, task, cams in (("audit-agent", "agent (not a human)", 0.85, 0.966),
                                     ("audit-agent-2", "agent 2 (not a human)", 1.0, 1.0)):
        (d / sub).mkdir(parents=True)
        (d / sub / "audit.json").write_text(json.dumps(_agent_audit(auditor, task, cams)))
    (d / "audit-agent" / "compare.json").write_text(json.dumps({
        "schema": "robocensus.audit_compare/v1", "seed": 20261220, "auditors": ["agent", "agent 2"],
        "note": "agreement between two auditors on the same items; neither is ground truth",
        "fields": {"task_label": {"same": 51, "n": 60, "raw_agreement": 0.85, "kappa": 0.159, "ci95": [0.74, 0.92],
                                  "disagreements": [{"repo_id": "a/b", "a": "wrong", "b": "correct"}]},
                   "camera_roles": {"same": 57, "n": 60, "raw_agreement": 0.95, "kappa": 0.0}}}))
    return d


def test_human_auditor_flag_passes_through_only_when_true(tmp_path):
    human = tmp_path / "human.json"
    human.write_text(json.dumps({**_agent_audit("human (builder)", 0.9, 0.9), "human_auditor": True}))
    assert _build(tmp_path, audit_path=human)["trust"]["audit"]["human_auditor"] is True
    agent = tmp_path / "agent.json"
    agent.write_text(json.dumps(_agent_audit("agent (not a human)", 0.85, 0.966)))
    assert _build(tmp_path, audit_path=agent)["trust"]["audit"]["human_auditor"] is False


def test_trust_carries_both_agent_audits_and_their_agreement(tmp_path):
    data = _build(tmp_path, data_dir=_audit_data_dir(tmp_path))
    trust = data["trust"]
    assert trust["audit"] is None                       # the human audit file does not exist: not done
    agents = trust["agent_audits"]
    assert [a["source"] for a in agents] == ["data/audit-agent/audit.json", "data/audit-agent-2/audit.json"]
    assert all(a["human_auditor"] is False for a in agents)
    assert agents[0]["task_label"] == {"raw_agreement": 0.85, "ci95": [0.7, 0.9], "n_decided": 60, "correct": 51}
    assert agents[1]["camera_roles"]["raw_agreement"] == 1.0
    agree = trust["agent_agreement"]
    assert agree["source"] == "data/audit-agent/compare.json"
    assert agree["task_label"] == {"same": 51, "n": 60, "raw_agreement": 0.85, "kappa": 0.159, "ci95": [0.74, 0.92]}
    assert agree["camera_roles"]["same"] == 57 and "ground truth" in agree["note"]
    assert "disagreements" not in json.dumps(agree)     # only the figures the page shows


def test_trust_without_agent_audits(tmp_path):
    trust = _build(tmp_path, data_dir=tmp_path / "no-data")["trust"]
    assert trust["agent_audits"] == [] and trust["agent_agreement"] is None


def _hub_json(complete: bool = True) -> dict:
    return {"generated_at": "2026-12-20T15:14:25Z",
            "scope": {"rows": 90884, "listed": 90884, "complete": complete},
            "totals": {"listed": 90884, "info_read": {"n": 88584, "pct": 97.5},
                       "lerobot_071_readable": {"n": 65794, "pct": 72.4},
                       "merge_now": {"datasets": 65794, "with_partner": {"n": 61340, "pct": 93.2},
                                     "with_partner_other_owner": {"n": 38446, "pct": 58.4}}}}


def test_headline_prefers_hub_wide_figures_and_names_every_denominator(tmp_path):
    hub = tmp_path / "hub.json"
    hub.write_text(json.dumps(_hub_json()))
    data = _build(tmp_path, hub_path=hub)
    assert data["hub"] == {"source": "data/hub/hub.json", "generated": "2026-12-20T15:14:25Z", "complete": True,
                           "listed": 90884, "info_read": {"n": 88584, "pct": 97.5},
                           "readable": {"n": 65794, "pct": 72.4},
                           "with_partner": {"n": 61340, "pct": 93.2, "of": 65794},
                           "with_partner_other_owner": {"n": 38446, "pct": 58.4, "of": 65794}}
    head = {h["label"]: h for h in data["headline"]}
    loads = head["meta/info.json loads (88,584 of 90,884 listed)"]
    assert loads["value"] == 97.5 and loads["scope"] == "Hub-wide" and loads["source"] == "data/hub/hub.json"
    assert head["Have stats.json (of 7 in the slice whose metadata loads)"]["value"] == 100.0
    assert head["Task text usable (of 7 labelled in the slice)"]["scope"] == "labeled slice of 8"
    # every slice figure says it is the slice
    for h in data["headline"]:
        assert h["scope"] in ("Hub-wide", "labeled slice of 8"), h
        assert h["source"].startswith("data/"), h


def test_headline_without_hub_scan_uses_the_slice_and_says_so(tmp_path):
    data = _build(tmp_path)
    assert data["hub"] is None
    head = {h["label"]: h for h in data["headline"]}
    assert head["Metadata loads (of 8 in the labeled slice)"]["value"] == 87.5
    partial = tmp_path / "hub.json"
    partial.write_text(json.dumps(_hub_json(complete=False)))
    labels = _build(tmp_path, hub_path=partial)["headline"]
    assert any(h["scope"] == "Hub scan so far (partial)" for h in labels)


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
    # no external resources, no build step (the canonical link names the page's own public URL)
    assert not re.search(r'(src|href)="https?://(?!huggingface\.co)', re.sub(r'<link rel="canonical"[^>]*>', "", html))
    js = (SITE_DIR / "app.js").read_text()
    assert "data/census.min.json" in js and "brand.json" in js
    assert "not measured yet" in js
    assert "innerHTML" not in js  # all untrusted text goes through textContent
    brand = json.loads((SITE_DIR / "brand.json").read_text())
    assert {"name", "tagline", "pitch", "hero", "colors", "fonts"} <= set(brand)
    assert brand["name"] == "RoboCensus"


PAGE_URL = "https://izaguirre97.github.io/robocensus/"


def test_explorer_meta_and_repo_link():
    html = (SITE_DIR / "index.html").read_text()
    p = _Collector()
    p.feed(html)
    assert ("link", {"rel": "canonical", "href": PAGE_URL}) in p.tags
    assert ("meta", {"property": "og:url", "content": PAGE_URL}) in p.tags
    brand_link = next(d for t, d in p.tags if t == "a" and d.get("class") == "brand")
    assert "aria-label" not in brand_link          # the visible name "RoboCensus" is the accessible name
    assert "repo-link" in p.ids
    brand = json.loads((SITE_DIR / "brand.json").read_text())
    assert brand["repo_url"] == "https://github.com/izaguirre97/robocensus"
    assert "repo_url" in (SITE_DIR / "app.js").read_text()


def test_explorer_labels_agent_audits_as_not_human():
    js = (SITE_DIR / "app.js").read_text()
    assert "Agent audit (not human)" in js and "(not human)" in js
    assert "human_auditor === true" in js            # only a flagged audit is called human
    assert "Human audit" in js and "not done" in js
    assert "not scored yet" not in js
    # "audited" appears only inside the guard that removes it from older brand texts
    guard = re.search(r"\n  function honestyGuard\(.*?\n  \}\n", js, re.DOTALL)
    assert guard and "audited" not in js.replace(guard.group(0), "").lower()
    for name in ("index.html", "brand.json", "views.js", "models.js", "robots.js", "session.js",
                 "data/nexus-mcp-session.json"):
        assert "audited" not in (SITE_DIR / name).read_text().lower(), name


def test_explorer_ignores_change_from_text_inputs_and_rescrolls_deep_links():
    app = (SITE_DIR / "app.js").read_text()
    views = (SITE_DIR / "views.js").read_text()
    # H1: `change` from the search box would re-render the list between mousedown and click
    assert "input[type=search],input[type=number],input[type=text]" in app
    # M3: camera roles are part of the searched text
    assert 'r.wrist ? "wrist camera"' in app and 'r.scene ? "scene camera"' in app
    # H2 and M4: a hash naming an element scrolls there after the data renders; the bare URL is the Datasets view
    assert "if (!name) { select(\"explore\"); return; }" in views
    assert "if ($(name)) { scrollTo(name); }" in views


# Studio palette (brand/STUDIO.md): canvas, panels, text, secondary, dim text (not Studio's #656B76: too dim), amber.
STUDIO = {"bg": "#06080B", "surface": "#0B0E13", "surface_2": "#11151C", "text": "#F3F1EC", "muted": "#A2A7B1",
          "dim": "#7D838E", "accent": "#F5A63C", "amber": "#F5A63C", "amber_hi": "#FFD38E", "amber_lo": "#D97C22",
          "cool": "#86A6FF"}
SURFACES = ("bg", "surface", "surface_2", "surface_hi")        # every background a panel or the page uses
TEXT_COLOURS = ("text", "muted", "dim", "link", "ok", "bad", "accent", "amber_hi")


def test_explorer_palette_is_studio():
    c = json.loads((SITE_DIR / "brand.json").read_text())["colors"]
    for key, value in STUDIO.items():
        assert c[key].upper() == value, key
    assert c["dim"].upper() != "#656B76"
    # the CSS defaults mirror brand.json (app.js applies brand.json at load; the defaults show before that)
    css = (SITE_DIR / "styles.css").read_text()
    for key, value in c.items():
        assert re.search(rf"--{key.replace('_', '-')}:\s*{re.escape(value)};", css, re.IGNORECASE), key


def test_explorer_contrast_meets_wcag_aa():
    """Dark page: every text colour on every surface >= 4.5:1 (AA body text); field borders and the
    focus ring >= 3:1 (AA non-text UI); dark text on the amber fill >= 4.5:1."""
    c = json.loads((SITE_DIR / "brand.json").read_text())["colors"]
    surfaces = [c[s] for s in SURFACES]
    # panels stay inside the tested range: the lightest panel tone is lighter than every other surface
    assert all(site.contrast_ratio(c["surface_hi"], "#000000") >= site.contrast_ratio(s, "#000000") for s in surfaces)
    for fg in TEXT_COLOURS:
        for bg in SURFACES:
            assert site.contrast_ratio(c[fg], c[bg]) >= 4.5, (fg, bg, round(site.contrast_ratio(c[fg], c[bg]), 2))
    for bg in SURFACES:
        assert site.contrast_ratio(c["field_border"], c[bg]) >= 3, bg
        assert site.contrast_ratio(c["amber_hi"], c[bg]) >= 3, bg              # the :focus-visible outline
    assert site.contrast_ratio(c["accent_text"], c["accent"]) >= 4.5
    assert site.contrast_ratio(c["accent_text"], c["amber_hi"]) >= 4.5        # the amber gradient fill, light end
    assert site.contrast_ratio(c["accent_text"], c["amber_lo"]) >= 4.5        # and its dark end
    css = (SITE_DIR / "styles.css").read_text()
    assert ":focus-visible { outline: 2px solid var(--amber-hi)" in css
    # the old light page is gone: no ink/paper surface colours left in the stylesheet
    for old in ("#0B1B2B", "#F6F4EF", "#FBFAF6", "#51606F", "--surface: #FFFFFF"):
        assert old.lower() not in css.lower(), old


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


def test_headline_does_not_say_every_or_old_name(tmp_path):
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


def test_wall_skips_multi_task_and_rejected_records():
    from robocensus.site import _wall
    rows = [
        {"repo_id": "a/multi", "task_status": "usable", "tasks": ["arrange flowers", "fold shirts"],
         "task_canonical": "fold shirt"},
        {"repo_id": "a/rej", "task_status": "uninformative", "tasks": ["insert toast"],
         "rejected_fields": ["task_canonical"]},
        {"repo_id": "a/one", "task_status": "usable", "tasks": ["Fold towels."], "task_canonical": "fold towel"},
        {"repo_id": "a/abst", "task_status": "uninformative", "tasks": ["test"]},
    ]
    ids = [w["id"] for w in _wall(rows)]
    assert sorted(ids) == ["a/abst", "a/one"]


def test_identical_copies_are_marked_on_rows_and_counted_in_trust(tmp_path):
    dupes = tmp_path / "duplicates.json"
    dupes.write_text(json.dumps({
        "groups": [{"identical": [["alice/so101_pick_cube", "zed/pick_mirror"]]}],
        "totals": {"identical_groups": 1, "redundant_copies": 1, "redundant_copies_pct": 12.5},
    }))
    data = _build(tmp_path, duplicates_path=dupes)
    pick = next(r for r in data["datasets"] if r["id"] == "alice/so101_pick_cube")
    assert pick["twins"] == ["zed/pick_mirror"]
    # rows without copies carry no key (keeps the payload small)
    assert all("twins" not in r for r in data["datasets"] if r["id"] != "alice/so101_pick_cube")
    assert data["trust"]["duplicates"]["redundant_copies"] == 1
    assert _build(tmp_path / "x", duplicates_path=tmp_path / "missing.json")["trust"]["duplicates"] is None


def test_explorer_partner_search_marks_identical_copies():
    js = (SITE_DIR / "app.js").read_text(encoding="utf-8")
    assert "function identicalCopies(" in js and "r.twins" in js
    assert "else if (!looksEval(r.id))" in js  # same rule as robocensus partners: an eval rollout keeps no copy out
    assert "byte-identical copy of" in js and "merge only one" in js


# --- robots view: site/data/robots.min.json ----------------------------------------------------

CAM = [480, 640, 3]


def _hub_row(repo, robot_type="so101_follower", key="k-shared", *, fps=30, version="v3.0", cams=("front", "wrist"),
             downloads=1, ep=10, fr=1000, loads=True, kc=None, license_="apache-2.0"):
    return {"repo_id": repo, "loads_meta": loads, "codebase_version": version, "robot_type": robot_type, "fps": fps,
            "features_merge_key": key, "kc": kc, "kn": None, "error": None if loads else "404",
            "cameras": {f"observation.images.{c}": CAM for c in cams}, "state_dim": 6, "action_dim": 6,
            "downloads": downloads, "total_episodes": ep, "total_frames": fr, "license": license_}


def _synthetic_hub():
    rows = [_hub_row(f"own{i % 5}/shared_{i}", downloads=100 - i) for i in range(15)]           # 5 owners
    rows += [_hub_row(f"lab/solo_{i}", key="k-lab", cams=("ego",)) for i in range(8)]            # one lab
    rows += [_hub_row(f"old/v21_{i}", key="k-old", version="v2.1", kc="k-shared") for i in range(2)]
    rows += [_hub_row(f"dead/x_{i}", loads=False) for i in range(3)]                             # not readable
    rows += [_hub_row(f"koch/z_{i}", robot_type="koch", key="k-koch") for i in range(5)]         # < 20 readable
    return rows


def _labeled():
    base = {"robot_type": "so101_follower", "normalized": True}
    return ([dict(base, repo_id=f"own0/l{i}", skill="pick_place", task_status="usable") for i in range(3)]
            + [dict(base, repo_id="own1/f", skill="fold", task_status="usable"),
               dict(base, repo_id="own2/u", skill="push", task_status="uninformative")])


def test_robots_payload_has_one_card_per_robot_with_20_readable_datasets():
    source = {"files": ["data/hub/hub-facts.jsonl.gz"], "complete": True, "rows": 33, "listed": 33}
    data = site.build_robots(_synthetic_hub(), _labeled(), source, generated="2026-12-20T12:00:00Z")
    assert data["schema"] == "robocensus.site.robots/v1"
    assert data["min_datasets"] == 20 and data["source"] == source
    assert data["labels_source"] == "data/census.jsonl"
    assert [r["robot"] for r in data["robots"]] == ["so101_follower"]  # koch has 5 readable: no card
    card = data["robots"][0]
    assert card["datasets"] == 25 and card["readable"] == 23          # the 3 unreadable rows are not counted
    assert card["episodes"] == 230 and card["frames"] == 23_000
    assert card["groups"] == 2
    assert card["with_partner"] == {"n": 23, "pct": 100.0}
    top = card["largest"][0]
    assert (top["datasets"], top["owners"], top["fps"]) == (15, 5, 30)
    assert top["example"] == "own0/shared_0"                          # most downloaded member
    assert top["cameras"] == {"observation.images.front": CAM, "observation.images.wrist": CAM}
    assert "examples" not in top                                      # one example link per group is enough
    rec = card["record_like"]
    assert rec["copy_features_from"] == "own0/shared_0"
    assert (rec["joins_datasets"], rec["joins_owners"], rec["fps"], rec["state_dim"]) == (15, 5, 30, 6)
    assert "how" not in rec                                           # the page writes the sentence
    assert card["after_v21"] == {"datasets": 17, "owners": 6, "episodes": 170}
    assert card["v21"] == 2
    assert card["fps"] == [[30, 23]]                                  # pairs keep the ranking in JS
    assert card["labels"]["labeled"] == 5
    assert card["labels"]["skills"] == {"pick_place": 3, "fold": 1}   # uninformative tasks give no skill
    assert card["licenses"] == {"apache-2.0": 25}
    assert card["most_downloaded"][0] == "own0/shared_0" and len(card["most_downloaded"]) <= 3


def test_robots_payload_says_not_measured_without_rows():
    data = site.build_robots([], [], {"files": [], "complete": False, "rows": 0, "listed": None})
    assert data["robots"] == []


def test_robots_cards_keep_only_top_n_and_stay_small():
    rows = []
    for r in range(60):  # 60 robot types x 40 datasets, every dataset its own merge group
        rows += [_hub_row(f"o{i}/robot{r}_{i}", robot_type=f"robot_{r}", key=f"k{r}-{i // 2}",
                          cams=("front", "wrist", "top", "side")) for i in range(40)]
    data = site.build_robots(rows, [], {"files": ["data/hub/hub-facts.jsonl.gz"], "complete": True})
    assert len(data["robots"]) == 60
    assert all(len(c["largest"]) <= 3 for c in data["robots"])
    assert len(json.dumps(data, separators=(",", ":"))) < 1_000_000


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_hub_rows_prefers_the_final_scan(tmp_path):
    from robocensus import hubscan
    rows = _synthetic_hub()
    hubscan.write_rows(tmp_path / "hub" / "hub-facts.jsonl.gz", rows)
    _write_jsonl(tmp_path / "hub" / "hub-facts.partial.jsonl", rows[:2])
    got, source = site.load_hub_rows(tmp_path)
    assert len(got) == len(rows)
    assert source["files"] == ["data/hub/hub-facts.jsonl.gz"] and source["complete"] is True
    assert source["rows"] == len(rows)


def test_load_hub_rows_falls_back_to_slice_plus_partial_scan(tmp_path):
    facts = [{**_hub_row("own0/shared_0"), "downloads": None, "license": None, "license_declared": "mit"},
             _hub_row("slice/only")]
    partial = [_hub_row("own0/shared_0", fps=15), _hub_row("scan/new")]
    _write_jsonl(tmp_path / "facts.jsonl", [{k: v for k, v in r.items() if k != "downloads"} for r in facts])
    (tmp_path / "hub").mkdir()
    (tmp_path / "hub" / "hub-facts.partial.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in partial) + '{"repo_id": "cut/line"', encoding="utf-8")
    listing = [{"repo_id": r, "downloads": d} for r, d in
               (("own0/shared_0", 7), ("slice/only", 3), ("scan/new", 2), ("not/read", 1))]
    _write_jsonl(tmp_path / "datasets.jsonl", listing)
    got, source = site.load_hub_rows(tmp_path)
    by_id = {r["repo_id"]: r for r in got}
    assert set(by_id) == {"own0/shared_0", "slice/only", "scan/new"}
    assert by_id["own0/shared_0"]["fps"] == 15             # the scan row wins, as in `robocensus hub scan`
    assert by_id["slice/only"]["downloads"] == 3           # slice facts get downloads from the listing
    assert source["files"] == ["data/hub/hub-facts.partial.jsonl", "data/facts.jsonl"]
    assert source["complete"] is False
    assert (source["rows"], source["listed"], source["coverage_pct"]) == (3, 4, 75.0)


def test_load_hub_rows_mid_scan_snapshot_is_partial_and_the_fresher_rows_win(tmp_path):
    from robocensus import hubscan
    rows = _synthetic_hub()
    hubscan.write_rows(tmp_path / "hub" / "hub-facts.jsonl.gz", rows[:5])
    (tmp_path / "hub" / "hub.json").write_text(json.dumps({"scope": {"rows": 5, "listed": 90, "complete": False}}))
    _write_jsonl(tmp_path / "hub" / "hub-facts.partial.jsonl", rows[:3])
    got, source = site.load_hub_rows(tmp_path)
    assert len(got) == 5 and source["files"] == ["data/hub/hub-facts.jsonl.gz"]   # snapshot holds more rows
    assert source["complete"] is False and source["listed"] == 90 and source["coverage_pct"] == 5.6
    _write_jsonl(tmp_path / "hub" / "hub-facts.partial.jsonl", rows[:12])
    got, source = site.load_hub_rows(tmp_path)
    assert len(got) == 12 and source["files"] == ["data/hub/hub-facts.partial.jsonl"]
    assert source["complete"] is False


def test_load_hub_rows_reports_the_share_of_downloads_covered(tmp_path):
    _write_jsonl(tmp_path / "facts.jsonl", [_hub_row("a/read", downloads=None)])
    _write_jsonl(tmp_path / "datasets.jsonl", [{"repo_id": "a/read", "downloads": 30},
                                               {"repo_id": "b/unread", "downloads": 10}])
    _, source = site.load_hub_rows(tmp_path)
    assert source["downloads_covered_pct"] == 75.0


def test_load_hub_rows_with_no_files(tmp_path):
    rows, source = site.load_hub_rows(tmp_path)
    assert rows == [] and source["files"] == [] and source["rows"] == 0


# --- models view: site/data/models.min.json ----------------------------------------------------

def test_models_payload_absent_says_not_measured():
    data = site.build_models(None, census_ids=(), generated="2026-12-20T12:00:00Z")
    assert data == {"schema": "robocensus.site.models/v1", "generated": "2026-12-20T12:00:00Z", "measured": False,
                    "source": "data/hub/models.json"}


def test_models_payload_from_the_summary_fixture():
    summary = json.loads((FIXTURES / "models_summary.json").read_text(encoding="utf-8"))
    data = site.build_models(summary, census_ids={"alice/so101_pick_cube"}, generated="2026-12-20T12:00:00Z")
    assert data["measured"] is True and data["source"] == "data/hub/models.json"
    assert data["source_generated"] == summary["generated_at"]
    assert data["listed"] == 1520
    assert data["config_read"] == {"n": 1400, "pct": 92.1}
    types = data["policy_types"]
    assert types[0] == {"type": "act", "n": 610} and [t["n"] for t in types] == sorted((t["n"] for t in types),
                                                                                       reverse=True)
    assert data["policy_types_distinct"] == 6
    assert data["fine_tunes"] == {"n": 480, "pct": 34.3}
    assert data["base_checkpoints"][0] == {"id": "lerobot/smolvla_base", "n": 402}
    ds = {d["id"]: d for d in data["training_datasets"]}
    assert ds["Alice/SO101_Pick_Cube"]["in_census"] is True    # Hub ids are case-insensitive
    assert ds["lerobot/pusht"]["in_census"] is False
    assert data["camera_count"] == [[0, 12], [1, 300], [2, 700], [3, 388]]
    assert "LeRobot" in data["scope"]


def test_models_payload_keeps_top_n_and_accepts_list_forms():
    summary = {"totals": {
        "listed": 9000, "config_read": 8000,
        "policy_types": [{"policy_type": f"p{i}", "models": 9000 - i} for i in range(40)],
        "top_base_checkpoints": [[f"o/base{i}", 5000 - i] for i in range(5000)],
        "top_training_datasets": [{"repo_id": f"d/set{i}", "models": 3000 - i} for i in range(5000)],
        "fine_tunes": 4000, "camera_count": {"2": 10, "1": 5}, "scope": {"library": "lerobot", "date": "2026-12-20"}}}
    data = site.build_models(summary, census_ids=())
    assert data["config_read"] == {"n": 8000, "pct": 88.9}
    assert data["fine_tunes"] == {"n": 4000, "pct": 50.0}       # share of the configs read
    assert len(data["policy_types"]) <= 13 and data["policy_types"][-1]["type"] == "other"
    assert data["policy_types_distinct"] == 40
    assert len(data["base_checkpoints"]) == 10 and len(data["training_datasets"]) == 10
    assert data["camera_count"] == [[1, 5], [2, 10]]
    assert data["scope"] == "library: lerobot · date: 2026-12-20"
    assert len(json.dumps(data)) < 20_000


def test_models_policy_type_count_leaves_out_the_none_bucket_and_scope_gets_separators():
    summary = {"totals": {"listed": 33748, "scope": "top 6000 of 33748 listed lerobot models (lerobot 0.7.1, 2026-12-20)",
                          "policy_types": {"act": 2498, "smolvla": 1441, "(none)": 9}}}
    data = site.build_models(summary)
    assert data["policy_types_distinct"] == 2
    assert data["scope"] == "top 6,000 of 33,748 listed lerobot models (lerobot 0.7.1, 2026-12-20)"


# --- `robocensus site build` writes all three files, with relative sources only ---------------------

def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _cli_data_dir(tmp_path: Path, with_models: bool) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in ("census.jsonl", "state.json", "index_stats.json"):
        shutil.copy(FIXTURES / name, data_dir / name)
    _write_jsonl(data_dir / "facts.jsonl", _synthetic_hub()[:10])
    (data_dir / "hub").mkdir()
    _write_jsonl(data_dir / "hub" / "hub-facts.partial.jsonl", _synthetic_hub()[10:])
    if with_models:
        shutil.copy(FIXTURES / "models_summary.json", data_dir / "hub" / "models.json")
    return data_dir


def test_cli_site_build_writes_robots_and_models_next_to_atlas(tmp_path, capsys):
    from robocensus import cli

    data_dir = _cli_data_dir(tmp_path, with_models=False)
    out = tmp_path / "site" / "data" / "census.min.json"
    assert cli.main(["site", "build", "--data-dir", str(data_dir), "--out", str(out)]) == 0
    robots = json.loads((out.parent / "robots.min.json").read_text())
    models = json.loads((out.parent / "models.min.json").read_text())
    assert [r["robot"] for r in robots["robots"]] == ["so101_follower"]
    assert robots["source"]["complete"] is False
    assert models["measured"] is False
    printed = capsys.readouterr().out
    assert "models: not measured yet" in printed and "robots:" in printed
    for path in out.parent.glob("*.min.json"):
        text = path.read_text()
        assert str(tmp_path) not in text
        assert not any(s.startswith("/") for s in _strings(json.loads(text))), path.name


def test_cli_site_build_with_models_summary(tmp_path):
    from robocensus import cli

    data_dir = _cli_data_dir(tmp_path, with_models=True)
    out = tmp_path / "site" / "data" / "census.min.json"
    assert cli.main(["site", "build", "--data-dir", str(data_dir), "--out", str(out)]) == 0
    models = json.loads((out.parent / "models.min.json").read_text())
    assert models["measured"] is True and models["policy_types"][0]["type"] == "act"
    ds = {d["id"]: d for d in models["training_datasets"]}
    assert ds["Alice/SO101_Pick_Cube"]["in_census"] is True     # the fixture census holds it
    assert str(tmp_path) not in (out.parent / "models.min.json").read_text()


def test_committed_robots_and_models_files_are_small():
    robots = SITE_DIR / "data" / "robots.min.json"
    models = SITE_DIR / "data" / "models.min.json"
    assert robots.stat().st_size < 1_000_000 and models.stat().st_size < 1_000_000
    payload = json.loads(robots.read_text())
    assert payload["schema"] == "robocensus.site.robots/v1" and payload["robots"]
    assert all(c["readable"] >= 0 and c["datasets"] >= 20 for c in payload["robots"])
    assert "measured" in json.loads(models.read_text())


# --- page: views, deep links, trust lines ------------------------------------------------------

def test_explorer_has_robot_and_model_views():
    html = (SITE_DIR / "index.html").read_text()
    p = _Collector()
    p.feed(html)
    for needed in ("view-tabs", "tab-datasets", "tab-robots", "tab-models", "robots", "robots-search",
                   "robots-count", "robots-list", "robots-source", "robots-more", "models", "models-body"):
        assert needed in p.ids, needed
    attrs = {d["id"]: d for _, d in p.tags if "id" in d}
    assert attrs["view-tabs"].get("role") == "tablist"
    for tab, panel in (("tab-datasets", "explore"), ("tab-robots", "robots"), ("tab-models", "models")):
        assert attrs[tab].get("role") == "tab" and attrs[tab].get("aria-controls") == panel
        assert attrs[panel].get("role") == "tabpanel" and attrs[panel].get("aria-labelledby") == tab
    assert attrs["robots-count"].get("aria-live") == "polite"
    assert "robots-search" in {d.get("for") for t, d in p.tags if t == "label"}
    scripts = [d.get("src") for t, d in p.tags if t == "script" and d.get("src")]
    assert scripts == ["app.js", "views.js", "robots.js", "models.js", "session.js"]   # helpers first, then the views
    robots_js = (SITE_DIR / "robots.js").read_text(encoding="utf-8")
    models_js = (SITE_DIR / "models.js").read_text(encoding="utf-8")
    views_js = (SITE_DIR / "views.js").read_text(encoding="utf-8")
    assert "data/robots.min.json" in robots_js and "Record to merge" in robots_js
    assert "not measured" in robots_js and "Source: " in robots_js
    assert "data/models.min.json" in models_js and "Model census: not measured yet" in models_js
    assert "Source: " in models_js
    assert "robot=" in views_js and "models" in views_js and "ArrowRight" in views_js
    session_js = (SITE_DIR / "session.js").read_text(encoding="utf-8")
    for js in (robots_js, models_js, views_js, session_js):
        assert "innerHTML" not in js


def test_build_models_reads_the_real_models_summary_shape():
    """The shape `robocensus models summary` writes: top_train_datasets with `dataset`, fine_tune_share."""
    from robocensus.site import build_models
    summary = {"generated_at": "2026-12-20T14:49:09Z", "totals": {
        "listed": 33748, "scope": "top 6000 of 33748 listed lerobot models by downloads",
        "config_read": {"n": 5763, "of": 6000, "pct": 96.0},
        "policy_types": {"act": 2498, "smolvla": 1441},
        "training_datasets": {"population": "models in scope", "strong_train_config": {"models": 4913}},
        "top_train_datasets": [{"dataset": "lerobot/libero", "models": 78, "robot_type": "panda"}],
        "top_base_checkpoints": [{"checkpoint": "lerobot/smolvla_base", "fine_tunes": 887}],
        "fine_tune_share": {"population": "models whose config.json was read",
                            "from_hub_checkpoint": {"n": 1625, "of": 5763, "pct": 28.2}},
        "camera_counts": {"1": 750, "2": 2651}}}
    out = build_models(summary, census_ids=["lerobot/libero"], generated="t")
    assert out["measured"] is True
    assert out["config_read"] == {"n": 5763, "pct": 96.0, "of": 6000}
    assert out["training_datasets"] == [{"id": "lerobot/libero", "n": 78, "in_census": True}]
    assert out["base_checkpoints"] == [{"id": "lerobot/smolvla_base", "n": 887}]
    assert out["fine_tunes"] == {"n": 1625, "pct": 28.2, "of": 5763}
    assert out["camera_count"] == [[1, 750], [2, 2651]]
