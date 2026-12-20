"""The 60 s promo (video/promo/promo.html) shows only committed data and real output.

Same rules as the deck (tests/test_video_deck.py): every number on screen comes from a data-src / data-path
binding into a committed file under data/, or sits in text marked data-literal. Terminal lines marked
data-runbook are real output from docs/demo-runbook.md ("Video v2"), cut only at "…". Nothing about spend,
savings, dashboards or keys, no speed claims, no remote resources.
"""
from __future__ import annotations

import json
import re
from typing import Any

import pytest
from test_video_deck import DATA, FORBIDDEN, ROOT, DeckParser, Node, check_value, resolve

PROMO_DIR = ROOT / "video" / "promo"
PROMO = PROMO_DIR / "promo.html"
PROMO_JS = PROMO_DIR / "promo.js"
RUNBOOK = ROOT / "docs" / "demo-runbook.md"
FILES = ["promo.html", "promo.js", "promo.css", "shots.js", "render-promo.js", "README.md"]
PROMO_FORBIDDEN = FORBIDDEN + [r"\bguarantee", r"will fix your robot", r"\bghp_[A-Za-z0-9]{8,}", r"\bAKIA[A-Z0-9]{12,}"]
SPEED = [r"\bfast(er|est)?\b", r"\bquick(ly)?\b", r"\binstant(ly)?\b", r"\bseconds?\b", r"\bblazing"]
TOTAL_SECONDS = 60
TRANSITION_RANGE = (0.3, 0.6)


class RawParser(DeckParser):
    """DeckParser that also keeps whitespace-only text, so terminal lines keep their spaces."""

    def __init__(self) -> None:
        super().__init__()
        self.raw: list[tuple[str, Node]] = []

    def handle_data(self, data):
        super().handle_data(data)
        self.raw.append((data, self.cur))


@pytest.fixture(scope="module")
def promo() -> RawParser:
    parser = RawParser()
    parser.feed(PROMO.read_text(encoding="utf-8"))
    parser.close()
    return parser


@pytest.fixture(scope="module")
def bindings(promo) -> list[tuple[Node, str, str, str]]:
    out = []
    for node in promo.nodes:
        if node.attrs.get("data-path") is None:
            continue
        out.append((node, node.inherited("data-src") or "", node.attrs["data-path"] or "",
                    node.attrs.get("data-format") or "raw"))
    return out


def load(file: str) -> Any:
    return json.loads((DATA / file).read_text(encoding="utf-8"))


def text_of(promo: RawParser, node: Node) -> str:
    return "".join(data for data, holder in promo.raw if node in holder.ancestors())


def segments(text: str) -> list[str]:
    """The parts of a trimmed line between the "…" cuts."""
    return [part.strip() for part in text.split("…") if part.strip()]


def in_order(parts: list[str], line: str) -> bool:
    pos = 0
    for part in parts:
        pos = line.find(part, pos)
        if pos < 0:
            return False
        pos += len(part)
    return True


def promo_formats() -> set[str]:
    js = PROMO_JS.read_text(encoding="utf-8")
    block = js.split("const FORMATS = {", 1)[1].split("\n  };", 1)[0]
    return set(re.findall(r"^\s+(\w+):", block, flags=re.MULTILINE))


def shots(promo) -> list[Node]:
    return [n for n in promo.nodes if n.tag == "section" and n.has_class("shot")]


def test_promo_has_bindings(bindings):
    paths = {path for _, _, path, _ in bindings}
    assert {"scope.listed", "pairs_agree", "pairs_checked", "totals.merged_and_reopened"} <= paths


def test_data_src_is_a_committed_json_file_under_data(bindings):
    for node, src, path, _ in bindings:
        assert src, f"<{node.tag} data-path={path!r}> has no data-src"
        assert "#" not in src, f"{src}: promo.js reads whole .json files, not rows"
        assert src.endswith(".json"), src
        assert ".." not in src and not src.startswith("/"), src
        target = (DATA / src).resolve()
        assert target.is_relative_to(DATA.resolve()) and target.is_file(), src


def test_formats_are_known(bindings):
    known = promo_formats()
    assert {"int", "raw", "errhead", "any"} <= known
    unknown = sorted({fmt for _, _, _, fmt in bindings if fmt not in known})
    assert not unknown, f"formats not in promo.js: {unknown}"


def test_every_binding_resolves(bindings):
    problems = []
    for _, src, path, fmt in bindings:
        why = check_value(fmt, resolve(load(src), path))
        if why:
            problems.append(f"{src} {path} [{fmt}]: {why}")
    assert not problems, "\n".join(problems)


def test_visible_digits_are_bound_or_literal(promo):
    loose = []
    for text, node in promo.texts:
        if not re.search(r"\d", text):
            continue
        held = any(n.attrs.get("data-path") is not None or n.has_class("v") or "data-literal" in n.attrs
                   or "data-runbook" in n.attrs for n in node.ancestors())
        if not held:
            loose.append(text.strip())
    assert not loose, f"digits typed by hand in promo.html: {loose}"


@pytest.mark.skipif(not RUNBOOK.exists(), reason="docs/demo-runbook.md is not in the public export")
def test_runbook_lines_are_real_output(promo):
    """Each data-runbook line, cut at "…", is one line of the runbook's "Video v2" section, in order."""
    section = RUNBOOK.read_text(encoding="utf-8").split("\n## Video v2", 1)[1].split("\n## ", 1)[0]
    lines = section.splitlines()
    marked = [n for n in promo.nodes if "data-runbook" in n.attrs]
    assert len(marked) >= 8
    missing = []
    for node in marked:
        parts = segments(text_of(promo, node))
        if not any(in_order(parts, line) for line in lines):
            missing.append(" … ".join(parts))
    assert not missing, "not in docs/demo-runbook.md (Video v2):\n" + "\n".join(missing)


def test_excerpts_are_cut_from_their_source(promo):
    """A literal marked data-excerpt="file:path" keeps only pieces of that value, in order."""
    marked = [n for n in promo.nodes if n.attrs.get("data-excerpt")]
    assert marked
    for node in marked:
        file, _, path = (node.attrs["data-excerpt"] or "").partition(":")
        value = resolve(load(file), path)
        assert isinstance(value, str), node.attrs["data-excerpt"]
        parts = segments(re.sub(r"^\s*\$\s*", "", text_of(promo, node)))
        assert parts and in_order(parts, value), f"{parts} not cut from {node.attrs['data-excerpt']}"


def test_honest_labels_are_on_screen(promo):
    shown = " ".join(text for text, _ in promo.raw)
    for phrase in ["Policy performance: not measured.", "training utility: not measured",
                   "metadata only", "no weights", "Illustration of", "Real output",
                   "not affiliated with or endorsed by"]:
        assert phrase in shown, phrase


@pytest.mark.parametrize("name", FILES)
def test_no_forbidden_words_or_keys(name):
    text = (PROMO_DIR / name).read_text(encoding="utf-8")
    hits = [pat for pat in PROMO_FORBIDDEN if re.search(pat, text, flags=re.IGNORECASE)]
    assert not hits, f"{name}: {hits}"


def test_no_speed_claims_on_screen(promo):
    hits = sorted({text.strip() for text, _ in promo.texts
                   if any(re.search(pat, text, flags=re.IGNORECASE) for pat in SPEED)})
    assert not hits, hits


@pytest.mark.parametrize("name", ["promo.html", "promo.css", "promo.js", "shots.js"])
def test_no_remote_resources(name):
    """No stock imagery, third-party logos or fonts pulled from the web: everything is local."""
    text = (PROMO_DIR / name).read_text(encoding="utf-8")
    assert not re.search(r"""(src|href)\s*=\s*["']?https?:|url\(\s*["']?https?:|<img\b""", text, re.IGNORECASE)


def test_timeline_is_sixty_seconds_with_short_transitions(promo):
    js = PROMO_JS.read_text(encoding="utf-8")
    trans = {k: float(v) for k, v in re.findall(r"(\w+):\s*([\d.]+)", js.split("const TRANS = {", 1)[1].split("}", 1)[0])}
    total = 0.0
    for i, shot in enumerate(shots(promo)):
        dur = float(shot.attrs["data-dur"] or 0)
        kind = shot.attrs.get("data-trans") or "cut"
        assert kind in trans, f"{shot.attrs['id']}: unknown transition {kind}"
        td = float(shot.attrs.get("data-td") or trans[kind])
        if i and kind != "cut":
            assert TRANSITION_RANGE[0] <= td <= TRANSITION_RANGE[1], f"{shot.attrs['id']}: transition {td} s"
        total += dur
    assert total == pytest.approx(TOTAL_SECONDS)


def test_animations_end_inside_their_shot(promo):
    late = []
    for shot in shots(promo):
        dur = float(shot.attrs["data-dur"] or 0)
        for node in promo.nodes:
            if shot not in node.ancestors():
                continue
            for attr in ("data-a", "data-x"):
                spec = (node.attrs.get(attr) or "").split()
                if spec and float(spec[0]) + float(spec[1]) > dur:
                    late.append(f"{shot.attrs['id']} {attr}={node.attrs[attr]!r}")
    assert not late, late


LOOK_END = "/* ================================================================== sizes per ratio */"
COLOR = r"(?<![\w-])#[0-9A-Fa-f]{3,8}\b|\b(rgb|hsl)a?\(\s*[\d.]|\b(oklch|oklab|lab|lch|color-mix)\("
FONT_NAME = r"\b(Inter|JetBrains|Roboto|Menlo|Consolas|SFMono|Georgia|Helvetica|Arial|Segoe)\b"
GENERIC_FONT = r"\b(serif|sans-serif|monospace|system-ui)\b"


def test_look_lives_in_one_token_block():
    """Colors, fonts, gradients and shadows are custom properties in the look block of promo.css, and only there,
    so the promo can be restyled by changing that block."""
    css = (PROMO_DIR / "promo.css").read_text(encoding="utf-8")
    assert "@import" not in css
    assert LOOK_END in css
    rest = re.sub(r"/\*.*?\*/", "", css.split(LOOK_END, 1)[1], flags=re.DOTALL)
    values = re.findall(r":\s*([^;{}]+)", rest)
    loose = [v.strip() for v in values if re.search(COLOR, v) or re.search(FONT_NAME, v) or re.search(GENERIC_FONT, v)]
    assert not loose, f"literal colors or fonts outside the look block: {loose}"


@pytest.mark.parametrize("name", ["promo.js", "shots.js"])
def test_scripts_name_no_color_or_font(name):
    js = (PROMO_DIR / name).read_text(encoding="utf-8")
    assert not re.search(COLOR, js), name
    assert not re.search(FONT_NAME, js), name


def test_markup_names_no_color_or_font(promo):
    assert not [n for n in promo.nodes if n.tag == "style"]
    loose = []
    for node in promo.nodes:
        for attr in ("style", "fill", "stroke", "color", "stop-color", "face"):
            value = node.attrs.get(attr) or ""
            if re.search(COLOR, value) or re.search(FONT_NAME, value):
                loose.append(f"<{node.tag} {attr}={value!r}>")
    assert not loose, loose


def test_every_one_scanned_is_true(promo):
    """The proof shot says every listed dataset was scanned: hub.json must say the scan is complete."""
    shown = " ".join(text for text, _ in promo.raw)
    if "Every one scanned" in shown:
        scope = load("hub/hub.json")["scope"]
        assert scope["complete"] is True and scope["rows"] == scope["listed"]
