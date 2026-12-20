"""scripts/render_docs.py: every number comes from a data file; missing ones say so."""
from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_docs.py"
spec = importlib.util.spec_from_file_location("render_docs", SCRIPT)
render_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_docs)


def test_fills_values_and_filters():
    sources = {"state": {"a": {"pct": 70.0, "ci95": [70.5, 75.8], "k": 2562}},
               "audit": {"r": 0.9, "ci": [0.8, 0.95]}}
    out = render_docs.render(
        "{{state.a.pct}} {{state.a.ci95|cip}} {{state.a.k}} {{audit.r|pct}} {{audit.ci|ci}}", sources)
    assert out == "70.0 70.5–75.8 % 2,562 90.0 % 80.0–95.0 %"


def test_missing_values_are_not_guessed():
    out = render_docs.render("{{audit.fields.task_label.raw_agreement|pct}} {{index.x}}", {"audit": None})
    assert out == "not measured yet not measured yet"


def test_templates_have_only_known_sources():
    for src in render_docs.TARGETS:
        path = SCRIPT.parents[1] / src
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for m in render_docs.PLACEHOLDER.finditer(text):
            assert m.group(1) in render_docs.SOURCES, m.group(0)
        assert "{{" not in render_docs.PLACEHOLDER.sub("", text)


def test_readme_harvest_flags_match_the_committed_slice():
    """The Reproduce step prints plain integers (argparse type=int) and they match data/state.json."""
    import json
    import re

    root = SCRIPT.parents[1]
    readme = (root / "docs" / "templates" / "README.md").read_text(encoding="utf-8")
    line = next(ln for ln in readme.splitlines() if "robocensus harvest" in ln)
    flags = dict(re.findall(r"--([a-z-]+) (\S+)", line))
    sl = json.loads((root / "data" / "state.json").read_text(encoding="utf-8"))["generated_from"]["slice"]
    assert flags == {"target": str(sl["target"]), "top-n": str(sl["top_n_by_downloads"]),
                     "random": str(sl["random_n"])}
