"""The video deck v4 (video/deck.html) draws only committed data.

Every data-src / data-path binding must resolve to a value in a file under data/, the same way deck.js
resolves it at runtime. Digits shown on screen must come from a binding or from text marked data-literal.
The ten scenes D1-D10 have the lengths of the shared shot plan (video/README.md).
"""
from __future__ import annotations

import gzip
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "video"
DATA = ROOT / "data"
DECK = VIDEO / "deck.html"
DECK_JS = VIDEO / "deck.js"

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
NOT_SHOWN = {"script", "style", "svg", "title", "head"}  # text inside these is not deck copy
NUMERIC_FORMATS = {"int", "pct", "frac", "pad3"}
# D1..D10: seconds per scene, from the v4 shot list (total 140 s of deck inside a 3:56 cut)
SCENE_DURATIONS = [6, 18, 16, 12, 14, 14, 14, 6, 22, 18]
VIDEO_TOTAL = 248  # fallback length of the final cut (edit list v4, 4:08); deck.js scales the progress bar with it
EDL = VIDEO / "real" / "edl.json"  # the edit list of the final cut, owned by the real-footage side
FORBIDDEN = [
    r"ultra-?fast", r"tokens? per second", r"\baudited\b", r"\bspend", r"\bsaving", r"\bdashboard",
    r"\bapi[ _-]?keys?\b", r"\btokens\b", r"\bcosts?\b", r"\bprices?\b",
    r"\bfw_[A-Za-z0-9]{8,}", r"\bsk-[A-Za-z0-9]{8,}", r"\bhf_[A-Za-z0-9]{8,}",
]


class Node:
    def __init__(self, tag: str, attrs: dict[str, str | None], parent: Node | None) -> None:
        self.tag, self.attrs, self.parent = tag, attrs, parent

    def ancestors(self):
        node: Node | None = self
        while node is not None:
            yield node
            node = node.parent

    def inherited(self, name: str) -> str | None:
        return next((n.attrs[name] for n in self.ancestors() if n.attrs.get(name) is not None), None)

    def has_class(self, cls: str) -> bool:
        return cls in (self.attrs.get("class") or "").split()


class DeckParser(HTMLParser):
    """Element tree with parent links, plus the visible text chunks and the node that holds each."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.cur = self.root
        self.nodes: list[Node] = []
        self.texts: list[tuple[str, Node]] = []

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.cur)
        self.nodes.append(node)
        if tag not in VOID:
            self.cur = node

    def handle_startendtag(self, tag, attrs):
        self.nodes.append(Node(tag, dict(attrs), self.cur))

    def handle_endtag(self, tag):
        node: Node | None = self.cur
        while node is not None and node.tag != tag:
            node = node.parent
        if node is not None and node.parent is not None:
            self.cur = node.parent

    def handle_data(self, data):
        if data.strip() and not any(n.tag in NOT_SHOWN for n in self.cur.ancestors()):
            self.texts.append((data, self.cur))


@pytest.fixture(scope="module")
def deck() -> DeckParser:
    parser = DeckParser()
    parser.feed(DECK.read_text(encoding="utf-8"))
    parser.close()
    return parser


@pytest.fixture(scope="module")
def bindings(deck) -> list[tuple[Node, str, str, str]]:
    """(node, data-src, data-path, data-format) for every bound element."""
    out = []
    for node in deck.nodes:
        if node.attrs.get("data-path") is None:
            continue
        src = node.inherited("data-src") or ""
        out.append((node, src, node.attrs["data-path"] or "", node.attrs.get("data-format") or "raw"))
    return out


def deck_formats() -> set[str]:
    js = DECK_JS.read_text(encoding="utf-8")
    block = js.split("const FORMATS = {", 1)[1].split("\n  };", 1)[0]
    return set(re.findall(r"^\s+(\w+):", block, flags=re.MULTILINE))


def resolve(obj: Any, path: str) -> Any:
    """Mirror of resolvePath in deck.js: dots, numeric list indexes, @keys / @values."""
    cur = obj
    for seg in path.split("."):
        if cur is None:
            return None
        if seg == "@keys":
            cur = list(cur.keys()) if isinstance(cur, dict) else None
        elif seg == "@values":
            cur = list(cur.values()) if isinstance(cur, dict) else (list(cur) if isinstance(cur, list) else None)
        elif isinstance(cur, list):
            cur = cur[int(seg)] if seg.isdigit() and int(seg) < len(cur) else None
        elif isinstance(cur, dict):
            cur = cur.get(seg)
        else:
            return None
    return cur


def read_rows(file: Path, ids: set[str]) -> dict[str, Any]:
    """Rows of a .jsonl(.gz) keyed by repo_id, found with the same needle as deck.js; stops early."""
    needles = {rid: '"repo_id": ' + json.dumps(rid) for rid in ids}
    rows: dict[str, Any] = {}
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rt", encoding="utf-8") as fh:
        for line in fh:
            for rid, needle in needles.items():
                if rid not in rows and needle in line:
                    row = json.loads(line)
                    if row.get("repo_id") == rid:
                        rows[rid] = row
            if len(rows) == len(ids):
                break
    return rows


@pytest.fixture(scope="module")
def sources(bindings) -> dict[str, Any]:
    """Every data-src loaded once: plain JSON files, or the needed rows of a .jsonl(.gz)."""
    wanted: dict[str, set[str]] = {}
    for _, src, _, _ in bindings:
        file, _, row = src.partition("#")
        wanted.setdefault(file, set())
        if row:
            wanted[file].add(row)
    loaded: dict[str, Any] = {}
    for file, ids in wanted.items():
        path = DATA / file
        if not file or not path.is_file():
            continue
        if re.search(r"\.jsonl(\.gz)?$", file):
            loaded[file] = read_rows(path, ids)
        else:
            loaded[file] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def check_value(fmt: str, value: Any) -> str | None:
    """Why the value cannot be shown with this format, or None if it can."""
    if value is None:
        return "missing"
    if fmt in NUMERIC_FORMATS and (isinstance(value, bool) or not isinstance(value, (int, float))):
        return f"{fmt} needs a number, got {value!r}"
    if fmt == "shape" and not (isinstance(value, list) and all(isinstance(x, int) for x in value)):
        return f"shape needs a list of ints, got {value!r}"
    if fmt == "date" and not re.match(r"^\d{4}-\d{2}-\d{2}", str(value)):
        return f"date needs YYYY-MM-DD, got {value!r}"
    if fmt == "share" and not re.match(r"^\d+(\.\d+)?\s*%", str(value)):
        return f"share needs 'N %', got {value!r}"
    if fmt == "errwhere" and not re.search(r"\([^)]+\)", str(value)):
        return f"errwhere needs '(...)', got {value!r}"
    if fmt in {"raw", "name", "cam", "errhead", "cmdhl"} and not isinstance(value, (str, int, float)):
        return f"{fmt} needs text, got {type(value).__name__}"
    return None


def test_deck_has_bindings(bindings):
    assert len(bindings) > 40


def test_data_src_stays_inside_data(bindings):
    for node, src, path, _ in bindings:
        file = src.partition("#")[0]
        assert file, f"<{node.tag} data-path={path!r}> has no data-src"
        assert ".." not in file and not file.startswith("/"), file
        target = (DATA / file).resolve()
        assert target.is_relative_to(DATA.resolve()), file
        assert target.is_file(), f"{file} is not a committed file under data/"


def test_formats_are_known(bindings):
    known = deck_formats()
    assert {"int", "pct", "raw", "cmdhl"} <= known
    unknown = sorted({fmt for _, _, _, fmt in bindings if fmt not in known})
    assert not unknown, f"formats not in deck.js: {unknown}"


def test_every_binding_resolves(bindings, sources):
    problems = []
    for node, src, path, fmt in bindings:
        file, _, row = src.partition("#")
        doc = sources.get(file)
        base = doc.get(row) if (doc is not None and row) else doc
        value = resolve(base, path) if base is not None else None
        why = check_value(fmt, value)
        if why:
            problems.append(f"{src} {path} [{fmt}]: {why}")
    assert not problems, "\n".join(problems)


def test_visible_digits_are_bound_or_literal(deck):
    loose = []
    for text, node in deck.texts:
        if not re.search(r"\d", text):
            continue
        held = any(n.attrs.get("data-path") is not None or n.has_class("v") or "data-literal" in n.attrs
                   for n in node.ancestors())
        if not held:
            loose.append(text.strip())
    assert not loose, f"digits typed by hand in deck.html: {loose}"


@pytest.mark.parametrize("name", ["deck.html", "deck.js", "deck.css", "scenes.js", "render.js", "README.md"])
def test_no_forbidden_words(name):
    text = (VIDEO / name).read_text(encoding="utf-8")
    hits = [pat for pat in FORBIDDEN if re.search(pat, text, flags=re.IGNORECASE)]
    assert not hits, f"{name}: {hits}"


def test_scene_timings_match_their_steps(deck):
    scenes = [n for n in deck.nodes if n.tag == "section" and n.has_class("scene")]
    assert [s.attrs["id"] for s in scenes] == [f"scene-{i}" for i in range(1, 11)]
    assert [float(s.attrs["data-dur"] or 0) for s in scenes] == SCENE_DURATIONS
    for scene in scenes:
        dur = float(scene.attrs["data-dur"] or 0)
        auto = [float(x) for x in (scene.attrs.get("data-auto") or "").split()]
        steps = 0
        for node in deck.nodes:
            if scene not in node.ancestors():
                continue
            for attr in ("data-a", "data-x", "data-fly"):
                for spec in (node.attrs.get(attr) or "").split(";"):
                    if spec.strip():
                        steps = max(steps, int(spec.split()[0]))
        assert len(auto) == steps, f"{scene.attrs['id']}: {len(auto)} autoplay times for {steps} steps"
        assert auto == sorted(auto) and all(0 < t < dur for t in auto), scene.attrs["id"]


def test_scenes_sit_on_the_cut_timeline(deck):
    """data-vstart (where a scene starts in the final cut) and data-chapter feed the progress bar and the rail."""
    scenes = [n for n in deck.nodes if n.tag == "section" and n.has_class("scene")]
    starts = [float(s.attrs.get("data-vstart") or -1) for s in scenes]
    chapters = [int(s.attrs.get("data-chapter") or -1) for s in scenes]
    assert starts == [0, 6, 24, 46, 58, 92, 140, 182, 208, 230]
    assert all(s + d <= VIDEO_TOTAL for s, d in zip(starts, SCENE_DURATIONS))
    assert starts[-1] + SCENE_DURATIONS[-1] == VIDEO_TOTAL
    assert chapters == [0, 1, 1, 2, 2, 2, 3, 3, 4, 4]
    js = DECK_JS.read_text(encoding="utf-8")
    assert re.search(rf"const VIDEO_TOTAL = {VIDEO_TOTAL};", js)


def test_edit_list_deck_shots_match_scene_lengths():
    """The edit list cuts each deck clip from 0 to its end: its length must be the scene's length."""
    if not EDL.is_file():
        pytest.skip("no video/real/edl.json")
    shots = json.loads(EDL.read_text(encoding="utf-8")).get("shots", [])
    deck_shots = {s["deck"]: float(s["len"]) for s in shots if s.get("deck")}
    for i, dur in enumerate(SCENE_DURATIONS, start=1):
        if f"D{i}" in deck_shots:
            assert abs(deck_shots[f"D{i}"] - dur) < 0.1, f"D{i}: edit list {deck_shots[f'D{i}']} s, deck {dur} s"


def test_router_bars_use_one_model_order():
    """Scene 6 colors both runs with the model names of the first run: the order must match."""
    runs = json.loads((DATA / "labeling_runs.json").read_text(encoding="utf-8"))["runs"]
    orders = [list(run["served_models"]) for run in runs[:2]]
    assert len(orders) == 2 and orders[0] == orders[1]
