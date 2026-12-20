from robocensus.docfill import MISSING, render


def test_placeholder_missing_value_says_not_measured():
    assert render("x={{a.b}}", {"a": {}}) == f"x={MISSING}"


def test_if_block_kept_only_when_value_exists():
    tpl = "A<!--if:audit.n-->audited {{audit.n}}<!--end-->B"
    assert render(tpl, {"audit": {"n": 60}}) == "Aaudited 60B"
    assert render(tpl, {"audit": None}) == "AB"
    assert render(tpl, {"audit": {"n": 0}}) == "AB"


def test_ifnot_block_kept_only_when_value_missing():
    tpl = "<!--ifnot:audit.n-->audit in progress\n<!--end-->end"
    assert render(tpl, {}) == "audit in progress\nend"
    assert render(tpl, {"audit": {"n": 3}}) == "end"


def test_blocks_are_independent_and_non_greedy():
    tpl = "<!--if:a.x-->1<!--end-->-<!--ifnot:a.x-->2<!--end-->"
    assert render(tpl, {"a": {"x": True}}) == "1-"
    assert render(tpl, {"a": {}}) == "-2"


def test_lookup_indexes_lists():
    src = {"i": {"runs": [{"id": "R1", "n": 800}]}}
    assert render("{{i.runs.0.n}} {{i.runs.1.n}}", src) == f"800 {MISSING}"


def test_sci_filter_keeps_small_p_values():
    from robocensus.docfill import fmt
    assert fmt(6.103515625e-05, "sci") == "6.1e-05"
    assert fmt(0.00042724609375, "sci") == "4.3e-04"
    assert fmt(6.103515625e-05, None) == "0.0"  # the default 3-decimal form would hide it
