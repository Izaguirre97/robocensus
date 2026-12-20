"""The explorer in the Studio look: the recorded MCP session it shows, the promo video, the mark and the credits.

Offline and fast: reads the committed files under site/ and video/real/sessions/, never the network.
"""
from __future__ import annotations

import importlib.util
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "site"
SESSION = SITE_DIR / "data" / "nexus-mcp-session.json"
SCRIPT = ROOT / "scripts" / "site_session.py"
VIDEO_SCRIPT = ROOT / "docs" / "video-script.md"
PRIVATE = re.compile(r"cost|usage|token|session_id|uuid|duration|email|/home/|/tmp/", re.IGNORECASE)
MAX_MEDIA = 10_000_000


def _generator():
    spec = importlib.util.spec_from_file_location("site_session", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _tags(html: str) -> list[tuple[str, dict[str, str | None]]]:
    p = _Tags()
    p.feed(html)
    return p.tags


def _strings(payload) -> list[str]:
    """Every key and string value of a JSON payload."""
    if isinstance(payload, dict):
        return [s for k, v in payload.items() for s in [str(k), *_strings(v)]]
    if isinstance(payload, list):
        return [s for v in payload for s in _strings(v)]
    return [payload] if isinstance(payload, str) else []


# --- the recorded MCP session ------------------------------------------------------------------

def test_session_file_has_no_private_field_or_text():
    payload = json.loads(SESSION.read_text(encoding="utf-8"))
    hits = [s for s in _strings(payload) if PRIVATE.search(s)]
    assert hits == []
    assert not PRIVATE.search(SESSION.read_text(encoding="utf-8"))


def test_session_file_is_fresh_and_read_from_the_transcript():
    gen = _generator()
    assert SESSION.read_text(encoding="utf-8") == gen.render(gen.build())   # python scripts/site_session.py
    payload = json.loads(SESSION.read_text(encoding="utf-8"))
    # requested and served models come from the transcript, not from the generator
    lines = [json.loads(x) for x in (ROOT / payload["source"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    init = next(x for x in lines if x.get("type") == "system" and x.get("subtype") == "init")
    served = sorted({x["model"] for x in lines if x.get("type") == "assistant" and x.get("model")})
    assert payload["requested_model"] == init["model"] == "auto"
    assert sorted(payload["served_models"]) == served
    assert payload["prompt"]["in_transcript"] is False        # the page says the prompt is not in the file


def test_session_shows_the_key_results_denied_calls_and_the_caveat():
    payload = json.loads(SESSION.read_text(encoding="utf-8"))
    events = payload["events"]
    tools = [e for e in events if e["kind"] == "tool"]
    names = [e["name"] for e in tools]
    assert names.index("census_diff") < names.index("census_fit")
    denied = {e["name"] for e in tools if e.get("denied")}
    assert {"census_record", "census_models_for", "census_partners"} <= denied   # kept, marked, not hidden
    assert not {"census_diff", "census_fit"} & denied
    results = [" ".join(r.get("text", "") for r in e["lines"]) for e in events if e["kind"] == "result"]
    assert '"verdict": "fixable"' in results[0] and '"to": "observation.images.top"' in results[0]
    assert '"verdict": "fine_tune_only"' in results[1] and "--policy.empty_cameras=1" in results[1]
    answer = next(e for e in events if e["kind"] == "answer")["text"]
    assert "not measured" in answer
    assert payload["denied_label"] == "denied by --allowedTools"
    assert payload["label_session"]["source"] == "video/real/sessions/nexus-label.jsonl"


def test_session_generator_refuses_private_text():
    gen = _generator()
    assert gen.private_hits({"a": ["ok", {"total_cost_usd": 1}], "b": "see /tmp/x"}) == ["total_cost_usd", "see /tmp/x"]
    assert gen.private_hits({"model": "auto", "text": "not measured"}) == []


@pytest.mark.skipif(not VIDEO_SCRIPT.exists(), reason="docs/video-script.md is not in the public export")
def test_session_prompt_is_the_one_documented_for_the_recording():
    row = next(x for x in VIDEO_SCRIPT.read_text(encoding="utf-8").splitlines() if x.startswith("| 17b |"))
    assert f'prompt: "{_generator().PROMPT}"' in row


def test_session_view_renders_with_text_nodes_and_links_through_the_repo_url():
    js = (SITE_DIR / "session.js").read_text(encoding="utf-8")
    assert "data/nexus-mcp-session.json" in js and "innerHTML" not in js
    assert "RC.repoLink(" in js and "use-it-from-a-coding-agent" in js
    assert "not stored in the transcript file" in js
    app = (SITE_DIR / "app.js").read_text(encoding="utf-8")
    assert '"/blob/main/" + path' in app
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "\n## Use it from a coding agent\n" in readme                   # the anchor the page links to


# --- promo video, mark, credits ------------------------------------------------------------------

def test_promo_video_is_small_and_never_loads_or_plays_by_itself():
    html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    videos = [a for t, a in _tags(html) if t == "video"]
    assert len(videos) == 1
    v = videos[0]
    assert v.get("preload") == "none" and "controls" in v and "playsinline" in v
    assert "autoplay" not in v and "muted" not in v
    poster = SITE_DIR / str(v["poster"])
    sources = [a["src"] for t, a in _tags(html) if t == "source"]
    assert sources == ["media/promo-16x9.mp4"]
    for path in (poster, SITE_DIR / sources[0]):
        assert path.is_file() and 0 < path.stat().st_size < MAX_MEDIA, path
    assert "RoboCensus in one minute" in html
    media = sum(p.stat().st_size for p in (SITE_DIR / "media").iterdir())
    assert media < 12_000_000


def test_studio_mark_replaces_the_old_logo():
    html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    assert (SITE_DIR / "mark-studio.svg").read_bytes() == (ROOT / "brand" / "mark-studio.svg").read_bytes()
    assert (SITE_DIR / "app-icon-studio.svg").read_bytes() == (ROOT / "brand" / "app-icon-studio.svg").read_bytes()
    imgs = [a for t, a in _tags(html) if t == "img"]
    assert {"src": "mark-studio.svg", "class": "logo", "alt": "", "width": "24", "height": "24"} in imgs
    assert ("link", {"rel": "icon", "type": "image/svg+xml", "href": "app-icon-studio.svg"}) in _tags(html)
    assert "logo-bg" not in html and "dot-on" not in html


def test_footer_credits_by_name_only():
    html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    foot = html[html.index('<footer class="foot">'):]
    text = " ".join(re.sub(r"<[^>]+>", " ", foot).split())
    assert "Built with Fireworks Nexus · Data from the Hugging Face Hub (public API) · Works with LeRobot" in text
    assert ("Independent open-source project · not affiliated with or endorsed by Fireworks AI or Hugging Face"
            in text)
    assert "repo-link" in foot
    # names only: the only images in the footer are the RoboCensus mark
    assert {a.get("src") for t, a in _tags(foot) if t == "img"} == {"mark-studio.svg"}


def test_public_copy_has_no_speed_claims_and_nothing_about_nexus_spend():
    for name in ("index.html", "session.js", "brand.json"):
        text = (SITE_DIR / name).read_text(encoding="utf-8").lower()
        assert not re.search(r"\b(fast|faster|instant|instantly|ultra-fast|blazing)\b", text), name
        assert not re.search(r"\b(spend|savings|dashboard|api key|tokens)\b", text), name


def test_grain_is_static_and_reduced_motion_is_respected():
    css = (SITE_DIR / "styles.css").read_text(encoding="utf-8")
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert "@keyframes" not in css and "animation:" not in css.replace("animation: none !important", "")
    assert "seed%3D'7'" in css                                      # the social kit's grain, fixed seed
    assert "@media (forced-colors: active)" in css                   # gradient text falls back to plain text
