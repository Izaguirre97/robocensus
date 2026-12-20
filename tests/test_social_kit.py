"""The social kit (brand/social/) and the launch kit (docs/launch-kit.md) say only what the data says.

- Every number in an image is bound to a committed data file (`data-src` + `data-path`, filled by
  brand/social/social.js at render time); digits typed by hand must be marked `data-literal`.
- Terminal lines in the images and real-output blocks in the launch kit are copied from
  docs/demo-runbook.md (section "Video v2"); a line may be cut only at "…".
- png/manifest.json (written by render.js) still matches the data, so a PNG is never older than its numbers.
- No forbidden claim (speed, spend, "audited", endorsement), no third-party logo, every X post ≤ 280.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import struct
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOCIAL = ROOT / "brand" / "social"
KIT_TEMPLATE = ROOT / "docs" / "templates" / "launch-kit.md"
KIT = ROOT / "docs" / "launch-kit.md"
RUNBOOK = ROOT / "docs" / "demo-runbook.md"
RUNBOOK_SECTION = "## Video v2"

SOURCES: dict[str, str] = json.loads((SOCIAL / "sources.json").read_text(encoding="utf-8"))
ASSETS: dict[str, Any] = json.loads((SOCIAL / "assets.json").read_text(encoding="utf-8"))
JOBS: list[dict[str, Any]] = ASSETS["jobs"]
HTML_FILES = sorted({job["html"] for job in JOBS})

NOT_SHOWN = {"script", "style", "title", "head", "svg"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
FORMATS = {"raw", "int", "pct", "date", "host", "head"}
# a digit that starts a number: not inside a word, a version, a path, an issue ref or a key like base_0_rgb
LOOSE_DIGIT = re.compile(r"(?<![\w\-#/.:])\d")

FORBIDDEN = [
    r"ultra-?fast",
    r"\bfast(er|est)?\b",
    r"\bspeed",
    r"\binstant",
    r"\bin (a few )?seconds\b",
    r"\bblazing",
    r"\blightning",
    r"tokens? per second",
    r"\btokens\b",
    r"\bspend",
    r"\bsaving",
    r"\bdashboard",
    r"\bcosts?\b",
    r"\bprices?\b",
    r"[$€]\s?\d",
    r"\busd\b",
    r"\baudited\b",
    r"\bimprov",
    r"\bguarantee",
    r"\bendorse",
    r"\bofficial\b",
    r"\bpartnership\b",
    r"\bsponsor",
    r"\bpowered by\b",
    r"\bstate[- ]of[- ]the[- ]art\b",
    r"\bevery dataset\b",
    r"\ball datasets\b",
    r"\bapi[ _-]?keys?\b",
    r"\bfw_[a-z0-9]{8,}",
    r"\bsk-[a-z0-9]{8,}",
    r"\bhf_[a-z0-9]{8,}",
]
# the only allowed uses: the event's name, and the independence note
ALLOWED = [
    r"Fireworks Ultra-fast Buildathon",
    r"not affiliated with or endorsed by Fireworks AI or Hugging Face",
]
CREDITS = [
    "Built with Fireworks Nexus",
    "Data from the Hugging Face Hub",
    "Works with LeRobot (Hugging Face)",
]
INDEPENDENCE = (
    "Independent open-source project; not affiliated with or endorsed by Fireworks AI or Hugging Face."
)


# --- helpers ---------------------------------------------------------------------------------------------


class Node:
    def __init__(self, tag: str, attrs: dict[str, str | None], parent: Node | None) -> None:
        self.tag, self.attrs, self.parent = tag, attrs, parent
        self.children: list[Node | str] = []

    def ancestors(self):
        node: Node | None = self
        while node is not None:
            yield node
            node = node.parent

    def inherited(self, name: str) -> str | None:
        return next((n.attrs[name] for n in self.ancestors() if n.attrs.get(name) is not None), None)

    def has_class(self, cls: str) -> bool:
        return cls in (self.attrs.get("class") or "").split()

    def text(self) -> str:
        return "".join(c if isinstance(c, str) else c.text() for c in self.children)


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.cur = self.root
        self.nodes: list[Node] = []

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.cur)
        self.cur.children.append(node)
        self.nodes.append(node)
        if tag not in VOID:
            self.cur = node

    def handle_startendtag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.cur)
        self.cur.children.append(node)
        self.nodes.append(node)

    def handle_endtag(self, tag):
        node: Node | None = self.cur
        while node is not None and node.tag != tag:
            node = node.parent
        if node is not None and node.parent is not None:
            self.cur = node.parent

    def handle_data(self, data):
        self.cur.children.append(data)

    def visible(self) -> list[tuple[str, Node]]:
        out = []

        def walk(node: Node) -> None:
            if node.tag in NOT_SHOWN:
                return
            for child in node.children:
                if isinstance(child, str):
                    if child.strip():
                        out.append((child, node))
                else:
                    walk(child)

        walk(self.root)
        return out


def parse(name: str) -> Page:
    page = Page()
    page.feed((SOCIAL / name).read_text(encoding="utf-8"))
    page.close()
    return page


def load_data() -> dict[str, Any]:
    return {name: json.loads((ROOT / rel).read_text(encoding="utf-8")) for name, rel in SOURCES.items()}


DATA = load_data()


def lookup(obj: Any, path: str) -> Any:
    """Mirror of lookup() in brand/social/social.js."""
    for key in path.split("."):
        if isinstance(obj, list):
            obj = obj[int(key)] if key.isdigit() and int(key) < len(obj) else None
        elif isinstance(obj, dict):
            obj = obj.get(key)
        else:
            return None
    return obj


def fmt(value: Any, kind: str) -> str:
    """Mirror of FORMATS in brand/social/social.js (int and pct are checked for type first)."""
    if kind == "int":
        return f"{value:,}"
    if kind == "pct":
        return f"{value:.1f}\u00a0%"
    if kind == "date":
        return str(value)[:10]
    if kind == "host":
        return re.sub(r"/+$", "", re.sub(r"^https?://", "", str(value)))
    if kind == "head":
        return str(value).split(" (")[0]
    return str(value)


def js_round(x: float) -> int:
    return math.floor(x + 0.5)


def field_counts(node: Node) -> list[int]:
    """Mirror of field() in social.js: [other owner, same owner only, none] in dots of data-unit datasets."""
    src = DATA[node.inherited("data-src") or ""]
    total, any_, other = (lookup(src, node.attrs[f"data-path-{k}"] or "") for k in ("total", "any", "other"))
    unit = float(node.attrs["data-unit"] or 0)
    return [js_round(other / unit), js_round((any_ - other) / unit), js_round((total - any_) / unit)]


def bindings(page: Page) -> list[tuple[Node, str, str, str]]:
    return [
        (n, n.inherited("data-src") or "", n.attrs["data-path"] or "", n.attrs.get("data-format") or "raw")
        for n in page.nodes
        if n.attrs.get("data-path") is not None
    ]


def png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:24])


def runbook_lines() -> list[str]:
    if not RUNBOOK.is_file():
        pytest.skip("docs/demo-runbook.md is not shipped in this copy")
    text = RUNBOOK.read_text(encoding="utf-8")
    assert RUNBOOK_SECTION in text
    section = text.split(RUNBOOK_SECTION, 1)[1].split("\n## ", 1)[0]
    return section.splitlines()


def copied_from(line: str, source: list[str]) -> bool:
    """True when the pieces of `line` between "…" cuts appear, in order, in one source line."""
    pieces = [p.strip() for p in line.split("…") if p.strip()]
    if not pieces:
        return True
    for src in source:
        at = 0
        for piece in pieces:
            at = src.find(piece, at)
            if at < 0:
                break
            at += len(piece)
        else:
            return True
    return False


def forbidden_hits(text: str) -> list[str]:
    for allowed in ALLOWED:
        text = re.sub(allowed, "", text, flags=re.IGNORECASE)
    return [pat for pat in FORBIDDEN if re.search(pat, text, flags=re.IGNORECASE)]


def x_length(text: str) -> int:
    """X's weighted length (twitter-text v3: these code points count 1, all others 2). Links are counted at
    full length, which is stricter than X (23 per link)."""
    light = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))
    return sum(1 if any(a <= ord(c) <= b for a, b in light) else 2 for c in text)


def render_docs_module():
    spec = importlib.util.spec_from_file_location("render_docs", ROOT / "scripts" / "render_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- images ----------------------------------------------------------------------------------------------


def test_every_job_has_its_page_and_a_png_of_the_right_size():
    names = [job["name"] for job in JOBS]
    assert len(names) == len(set(names))
    for job in JOBS:
        assert (SOCIAL / job["html"]).is_file(), job["html"]
        png = SOCIAL / job["png"]
        assert png.is_file(), f"{job['png']} missing: run node brand/social/render.js"
        scale = job.get("scale", 1)
        assert png_size(png) == (job["width"] * scale, job["height"] * scale), job["png"]
    pdf = SOCIAL / ASSETS["pdf"]["out"]
    assert pdf.is_file() and pdf.read_bytes()[:5] == b"%PDF-"


@pytest.mark.parametrize("name", HTML_FILES)
def test_every_binding_resolves_in_the_committed_data(name):
    page = parse(name)
    for node, src, path, kind in bindings(page):
        assert src in SOURCES, f"{name}: unknown data-src {src!r} for {path}"
        assert kind in FORMATS, f"{name}: unknown data-format {kind}"
        value = lookup(DATA[src], path)
        if value is None:
            parent, _, key = path.rpartition(".")
            holder = lookup(DATA[src], parent) if parent else DATA[src]
            assert "data-optional" in node.attrs and isinstance(holder, dict) and key in holder, (
                f"{name}: {src}:{path} has no value"
            )
            continue
        if kind == "int":
            assert isinstance(value, int) and not isinstance(value, bool), f"{name}: {src}:{path} = {value!r}"
        if kind == "pct":
            assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{name}: {src}:{path}"
    for node in page.nodes:
        if node.has_class("field"):
            counts = field_counts(node)
            assert all(isinstance(c, int) and c >= 0 for c in counts) and sum(counts) > 0, name


@pytest.mark.parametrize("name", HTML_FILES)
def test_no_digit_is_typed_by_hand(name):
    loose = []
    for text, node in parse(name).visible():
        if not LOOSE_DIGIT.search(text):
            continue
        held = any(
            n.attrs.get("data-path") is not None or "data-literal" in n.attrs or "data-verbatim" in n.attrs
            for n in node.ancestors()
        )
        if not held:
            loose.append(text.strip())
    assert not loose, f"{name}: digits typed by hand (bind them or mark data-literal): {loose}"


@pytest.mark.parametrize("name", HTML_FILES)
def test_terminal_lines_are_copied_from_the_runbook(name):
    page = parse(name)
    blocks = [n for n in page.nodes if "data-verbatim" in n.attrs]
    if not blocks:
        return
    source = runbook_lines()
    for block in blocks:
        assert block.attrs["data-verbatim"] == "docs/demo-runbook.md#video-v2", name
        lines = [n.text() for n in page.nodes if n.has_class("l") and block in n.ancestors()]
        assert lines, name
        for line in lines:
            assert copied_from(line, source), f"{name}: not in the runbook: {line!r}"


@pytest.mark.parametrize("name", HTML_FILES)
def test_no_third_party_logo_and_no_network(name):
    page = parse(name)
    for node in page.nodes:
        src = node.attrs.get("src") or ""
        href = node.attrs.get("href") or ""
        if node.tag == "img":
            assert re.fullmatch(r"\.\./logo[\w-]*\.svg", src), (
                f"{name}: image {src!r} is not a RoboCensus logo"
            )
        assert not re.match(r"(https?:)?//", src) and not re.match(r"(https?:)?//", href), (
            f"{name}: remote {src or href}"
        )


@pytest.mark.parametrize("name", HTML_FILES + ["social.css", "social.js", "render.js"])
def test_no_forbidden_words_in_the_images(name):
    hits = forbidden_hits((SOCIAL / name).read_text(encoding="utf-8"))
    assert not hits, f"{name}: {hits}"


def test_credits_by_name_and_the_independence_note():
    last = " ".join(t for t, _ in parse("carousel-5.html").visible())
    last = re.sub(r"\s+", " ", last)
    for credit in CREDITS:
        assert credit in last, credit
    assert INDEPENDENCE in last
    for name in ("x-header.html", "linkedin-banner.html", "youtube-banner.html"):
        text = re.sub(r"\s+", " ", " ".join(t for t, _ in parse(name).visible()))
        assert "Built with Fireworks Nexus" in text and "Data from the Hugging Face Hub" in text, name


def test_rendered_pngs_match_the_current_data():
    """png/manifest.json records every value render.js drew. A data change without a re-render fails here."""
    manifest = json.loads((SOCIAL / "png" / "manifest.json").read_text(encoding="utf-8"))
    for job in JOBS:
        entry = manifest.get(job["name"])
        assert entry, f"{job['name']}: not rendered; run node brand/social/render.js"
        page = parse(job["html"])
        expected: dict[str, str] = {}
        for node, src, path, kind in bindings(page):
            value = lookup(DATA[src], path)
            expected[f"{src}:{path}|{kind}"] = (
                node.attrs["data-optional"] if value is None else fmt(value, kind)
            )
        assert entry["bound"] == expected, f"{job['name']}: stale PNG, re-render"
        fields = [field_counts(n) for n in page.nodes if n.has_class("field")]
        assert entry["fields"] == fields, f"{job['name']}: stale dot field, re-render"


# --- launch kit ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def kit() -> str:
    if not KIT_TEMPLATE.is_file():
        pytest.skip("docs/templates/launch-kit.md is not shipped in this copy")
    return KIT.read_text(encoding="utf-8")


def x_posts(text: str) -> list[tuple[str, int]]:
    """(post, stated length) for every block marked <!-- x-post -->."""
    found = re.findall(r"<!-- x-post -->\n```text\n(.*?)\n```\nLength: (\d+)/280", text, flags=re.DOTALL)
    return [(post, int(n)) for post, n in found]


def test_launch_kit_is_rendered_from_its_template(kit):
    mod = render_docs_module()
    assert "docs/templates/launch-kit.md" in mod.TARGETS
    expected = mod.render(KIT_TEMPLATE.read_text(encoding="utf-8"), mod.load_sources(ROOT))
    assert kit == expected, "docs/launch-kit.md is stale: run uv run python scripts/render_docs.py"
    assert mod.MISSING not in kit and "{{" not in kit


def test_launch_kit_has_no_forbidden_phrase(kit):
    assert not forbidden_hits(kit)
    assert "Fireworks Ultra-fast Buildathon" in kit  # the event's name, as it is


def test_every_x_post_fits(kit):
    posts = x_posts(kit)
    assert len(posts) == 6 == kit.count("<!-- x-post -->"), "5 thread posts + 1 single post"
    for post, stated in posts:
        n = x_length(post)
        assert n <= 280, f"{n} > 280: {post[:60]!r}"
        assert n == stated, f"stated {stated}, counted {n}: {post[:60]!r}"


def test_linkedin_post_is_150_to_200_words(kit):
    post = re.search(r"<!-- linkedin-post -->\n```text\n(.*?)\n```", kit, flags=re.DOTALL).group(1)
    body = re.sub(r"\[@[^\]]*: verify\]", "", post)
    body = "\n".join(line for line in body.splitlines() if not line.startswith("#"))
    words = re.findall(r"\S+", body)
    assert 150 <= len(words) <= 200, len(words)


def test_mentions_are_placeholders_to_verify(kit):
    for m in re.finditer(r"@\w", kit):
        start = kit.rfind("[", 0, m.start())
        end = kit.find("]", m.start())
        assert start != -1 and end != -1 and re.fullmatch(r"\[@[^\]\n]*: verify\]", kit[start : end + 1]), (
            f"handle written without [@…: verify]: {kit[max(0, m.start() - 20) : m.start() + 20]!r}"
        )


def test_real_output_blocks_are_copied_from_the_runbook(kit):
    blocks = [
        b
        for b in re.findall(r"```text\n(.*?)\n```", kit, flags=re.DOTALL)
        if b.startswith("$ uv run robocensus")
    ]
    assert len(blocks) >= 3
    source = runbook_lines()
    for block in blocks:
        for line in block.splitlines():
            assert copied_from(line, source), f"not in the runbook: {line!r}"


def test_kit_lists_every_asset_and_credits(kit):
    for job in JOBS:
        name = Path(job["png"]).name
        if not re.fullmatch(r"carousel-[2-4]\.png", name):
            assert f"`{name}`" in kit, name
    assert Path(ASSETS["pdf"]["out"]).name in kit
    for credit in CREDITS:
        assert credit in kit, credit
    assert "not affiliated with or endorsed by Fireworks AI or Hugging Face" in kit
