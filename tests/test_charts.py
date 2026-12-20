"""`robocensus charts`: well-formed, accessible SVGs whose numbers are the ones in state.json."""
from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from robocensus import charts
from robocensus.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
STATE = json.loads((ROOT / "data" / "state.json").read_text(encoding="utf-8"))
NS = "{http://www.w3.org/2000/svg}"
MISSING = "not measured yet"


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def _texts(svg: str) -> list[str]:
    return ["".join(el.itertext()) for el in _parse(svg).iter(f"{NS}text")]


@pytest.mark.parametrize("make", [charts.hub_usable_svg, charts.camera_fragmentation_svg])
@pytest.mark.parametrize("state", [STATE, None, {}], ids=["real", "none", "empty"])
def test_svgs_are_well_formed_with_title_and_desc(make, state):
    root = _parse(make(state))
    assert root.tag == f"{NS}svg"
    assert root.get("role") == "img" and root.get("aria-labelledby") == "chart-title chart-desc"
    assert int(root.get("width")) == 800
    title, desc = root.find(f"{NS}title"), root.find(f"{NS}desc")
    assert title is not None and title.text and title.get("id") == "chart-title"
    assert desc is not None and len(desc.text) > 40 and desc.get("id") == "chart-desc"


def test_hub_numbers_match_state():
    svg = charts.hub_usable_svg(STATE)
    texts, desc = _texts(svg), _parse(svg).find(f"{NS}desc").text
    est = STATE["hub_estimate"]
    for key, label, _ in charts.HUB_ROWS:
        pct, (lo, hi) = est[key]["pct"], est[key]["ci95"]
        assert f"{pct:.1f} %" in texts, key
        assert f"95 % CI {lo:.1f}–{hi:.1f} %" in texts, key
        assert label in texts
        assert f"{pct:.1f} % (95 % CI {lo:.1f}–{hi:.1f} %)" in desc
    assert any(f"{est['listed']:,}" in t for t in texts)
    assert f"Source: data/state.json · {STATE['generated_from']['harvested_at'][:10]}" in texts
    assert MISSING not in svg


def test_camera_numbers_match_state():
    svg = charts.camera_fragmentation_svg(STATE)
    texts = _texts(svg)
    rows = sorted(STATE["camera_naming"]["robot_types"], key=lambda r: -r["datasets"])[: charts.TOP_ROBOTS]
    assert len(rows) == charts.TOP_ROBOTS
    for row in rows:
        assert row["robot_type"] in texts
        assert f"{row['datasets']:,}" in texts
        assert f"{row['distinct_camera_key_sets']:,}" in texts
    left_out = sorted(STATE["camera_naming"]["robot_types"], key=lambda r: -r["datasets"])[charts.TOP_ROBOTS:]
    assert all(r["robot_type"] not in texts for r in left_out)
    share = STATE["camera_naming"]["same_robot_pairs_differ"]
    assert f"{share['pct']:.1f} %" in texts
    assert any(f"{share['k']:,} of {share['n']:,} pairs" in t for t in texts)
    assert MISSING not in svg


def test_missing_state_says_not_measured_yet():
    for make in (charts.hub_usable_svg, charts.camera_fragmentation_svg):
        svg = make(None)
        assert MISSING in svg
        assert "None" not in svg and "nan" not in svg
        assert "date not recorded" in svg


def test_one_missing_metric_only_blanks_its_row():
    state: dict[str, Any] = copy.deepcopy(STATE)
    del state["hub_estimate"]["readable_with_stats"]
    texts = _texts(charts.hub_usable_svg(state))
    assert texts.count(MISSING) == 1
    assert f"{STATE['hub_estimate']['meta_readable']['pct']:.1f} %" in texts


def test_robot_type_text_is_escaped():
    state = {"camera_naming": {"robot_types": [
        {"robot_type": "<b>&evil", "datasets": 9, "distinct_camera_key_sets": 3}]}}
    svg = charts.camera_fragmentation_svg(state)
    assert "<b>&evil" in _texts(svg)


def test_readme_chart_colours_keep_their_ink_card_and_contrast():
    """The charts are README images on their own ink card; the explorer moved to the Studio palette
    (site/brand.json), which the charts do not follow. Their text and marks still pass contrast on the card."""
    from robocensus.site import contrast_ratio
    assert (charts.INK, charts.AMBER, charts.PAPER) == ("#0B1B2B", "#F2A33A", "#F6F4EF")
    assert contrast_ratio(charts.PAPER, charts.INK) >= 4.5
    assert contrast_ratio(charts.MUTED, charts.INK) >= 4.5
    assert contrast_ratio(charts.AMBER, charts.INK) >= 3
    assert contrast_ratio(charts.NEUTRAL, charts.INK) >= 3


@pytest.mark.parametrize(("vmax", "expected"), [(775, [0, 200, 400, 600, 800]), (9, [0, 2.5, 5, 7.5, 10]),
                                                (0, [0, 1])])
def test_ticks(vmax, expected):
    assert charts.ticks(vmax) == pytest.approx(expected)


def test_cli_writes_both_charts(tmp_path):
    args = build_parser().parse_args(["charts", "--state", str(ROOT / "data" / "state.json"),
                                      "--out", str(tmp_path / "img")])
    assert args.func(args) == 0
    for name in (charts.HUB_FILE, charts.CAMERA_FILE):
        _parse((tmp_path / "img" / name).read_text(encoding="utf-8"))



def test_published_usable_rule_matches_taskrule_not_old_three_word_rule():
    from pathlib import Path

    import robocensus
    root = Path(robocensus.__file__).parent
    for rel in ("charts.py", "templates/hf_card.md"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "3+ words" not in text and "three words" not in text, rel
