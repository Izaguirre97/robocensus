"""`robocensus modelcards`: what LeRobot model cards say in free text, labeled by a Nexus agent and checked by code.

Most LeRobot checkpoints do not say in machine-readable form what they were trained on (`cardData.datasets` is
often null; many cards are the unedited LeRobot template). Same agent path as `robocensus normalize`:
**export** lists the top-N models tagged `lerobot` by downloads (public Hub API, no token), reads each README
(resumable, `data/hub/model-cards.partial.jsonl`), marks unedited template cards with a deterministic check and
writes `data/model-batches/batch-NNN.json` + `INSTRUCTIONS.md`; a Nexus agent writes `data/model-answers/`.
**import** validates every answer in code and writes `data/hub/model-labels.jsonl` and `model-labels.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import string
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from robocensus import harvest
from robocensus.llm import LlmError, parse_json_object
from robocensus.normalize import NOT_REPORTED, _served_model
from robocensus.validate import MAX_TASK_LEN, MIN_CARD_CHARS, grounded, normalize_robot

LIST_URL = f"{harvest.HUB}/api/models"
# `library=lerobot` ignores the filter on /api/models; `filter=lerobot` is the tag filter.
LIST_PARAMS: list[tuple[str, str]] = [
    ("filter", "lerobot"), ("sort", "downloads"), ("direction", "-1"), ("limit", "1000"),
    ("expand[]", "downloads"), ("expand[]", "cardData"), ("expand[]", "tags"), ("expand[]", "library_name"),
]
TAG = "lerobot"
DEFAULT_TOP = 1000
BATCH_SIZE = 10
MAX_CARD_CHARS = 3500
BATCHES_DIR, ANSWERS_DIR, HUB_DIR, BATCH_GLOB = "model-batches", "model-answers", "hub", "batch-*.json"
PARTIAL_NAME, EXPORT_NAME = "model-cards.partial.jsonl", "export.json"
LABELS_NAME, SUMMARY_NAME = "model-labels.jsonl", "model-labels.json"
SCHEMA_ID = "robocensus.modelcards/1"
SCHEMA_PATH = Path(__file__).parent / "schemas" / "modelcard_answer.schema.json"
TEMPLATES = Path(__file__).parent / "templates"
TEMPLATE_PATH = TEMPLATES / "lerobot_modelcard_lines.md"
RULES_PATH = TEMPLATES / "modelcards_rules.md"
INSTRUCTIONS_PATH = TEMPLATES / "modelcards_instructions.md"
BATCH_FIELDS = ("repo_id", "downloads", "revision", "card_text", "card_truncated", "card_datasets",
                "card_base_model", "dataset_tags", "is_template")
CARD_STATUSES = ("template", "described", "empty")
LABEL_FIELDS = ("trained_on", "robot", "task", "success_claim")

# Template check. The sentences come from the LeRobot model-card template (lerobot v0.3.3 to main) and were
# checked against real cards on the Hub: the old template (until v0.5.x) and the new one (v0.6.0 and later).
TEMPLATE_SENTENCES: tuple[str, ...] = (
    "This policy has been trained and pushed to the Hub using [LeRobot](https://github.com/huggingface/lerobot).",
    "See the full documentation at [LeRobot Docs](https://huggingface.co/docs/lerobot/index).",
    "For a complete walkthrough, see the [training guide](https://huggingface.co/docs/lerobot/il_robots#train-a-policy).",
    "Below is the short version on how to train and run inference/eval:",
    "Prefix the dataset repo with **eval\\_** and supply `--policy.path` pointing to a local or hub checkpoint.",
    "The policy consumes these observation features and produces these action features.",
    "New to LeRobot? These guides cover the full workflow:",
    "_No evaluation results have been provided for this policy yet._",
    "If you use this policy, please cite the method linked in the description above, along with LeRobot:",
    "Replace the remaining `<...>` placeholders with your own values",
    "<!-- Provide a quick summary of what the model is/does. -->",
)
MIN_TEMPLATE_HITS = 3     # distinct template sentences a card must contain
MAX_AUTHOR_CHARS = 40     # letters and digits outside template lines that still count as "unedited"
MIN_TEMPLATE_LITERAL = 3  # a Jinja line needs this many literal characters to become a pattern

MIN_QUOTE_CHARS, MAX_QUOTE_CHARS = 8, 600  # a quote is one sentence or line, not a keyword
MAX_TRAINED_ON, MAX_ROBOT_LEN = 20, 60
MAX_EMPTY_CHARS = 200  # letters/digits: more than this is not "only a title or a link"

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_JINJA = re.compile(r"(\{\{.*?\}\}|\{%.*?%\})")
_URLISH = re.compile(r"https?:|www\.|[<>{}`]")
_DIGIT = re.compile(r"\d")
_STAR_ITALIC = re.compile(r"\*([^*\s](?:[^*]*[^*\s])?)\*")


def norm_ws(text: str) -> str:
    return " ".join(text.split())


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _canon(line: str) -> str:
    """Whitespace collapsed; `* item` -> `- item` and `*text*` -> `_text_` (same Markdown, other style)."""
    text = norm_ws(line)
    if text.startswith("* "):
        text = "- " + text[2:]
    italic = _STAR_ITALIC.fullmatch(text)
    return f"_{italic[1]}_" if italic else text


# --------------------------------------------------------------------------- listing


def _str_list(value: Any) -> list[str] | None:
    """`"a/b"` -> `["a/b"]`; lists keep their strings; anything else -> None."""
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if isinstance(value, list):
        items = [v.strip() for v in value if isinstance(v, str) and v.strip()]
        return items or None
    return None


def model_row(item: Mapping[str, Any]) -> dict[str, Any]:
    card = item.get("cardData") if isinstance(item.get("cardData"), Mapping) else {}
    tags = [str(t) for t in item.get("tags") or []]
    return {
        "repo_id": str(item.get("id") or ""),
        "downloads": int(item.get("downloads") or 0),
        "tags": tags,
        "library_name": item.get("library_name"),
        "card_datasets": _str_list(card.get("datasets")),
        "card_base_model": _str_list(card.get("base_model")),
        "dataset_tags": [t.split(":", 1)[1] for t in tags if t.startswith("dataset:") and t != "dataset:"],
    }


def _page(hub: harvest.Hub, url: str, params: Any, rows: list[dict[str, Any]]) -> httpx.Response:
    response = hub.request("GET", url, "api", params=params)
    if response is None or response.status_code != 200:
        raise harvest.ListingIncomplete(f"HTTP {None if response is None else response.status_code}", rows)
    return response


def list_models(hub: harvest.Hub, top: int = DEFAULT_TOP,
                log: Callable[[str], None] = lambda _m: None) -> list[dict[str, Any]]:
    """The `top` most-downloaded models tagged `lerobot`, in download order, following `Link: rel=next`."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    url, params, seen_urls = LIST_URL, LIST_PARAMS, set()
    for _ in range(harvest.MAX_PAGES):
        response = _page(hub, url, params, rows)
        try:
            page = response.json()
        except ValueError as exc:
            raise harvest.ListingIncomplete("page is not JSON", rows) from exc
        if not isinstance(page, list):
            raise harvest.ListingIncomplete("page is not a list", rows)
        for item in page:
            row = model_row(item) if isinstance(item, Mapping) and item.get("id") else None
            if row and row["repo_id"] not in seen_ids and TAG in {t.lower() for t in row["tags"]}:
                seen_ids.add(row["repo_id"])
                rows.append(row)
        log(f"listed {len(rows)} models")
        if len(rows) >= top:
            return rows[:top]
        match = harvest._NEXT.search(response.headers.get("link", ""))
        if not match:
            return rows
        if not harvest._is_hub_url(match.group(1)) or match.group(1) in seen_urls:
            raise harvest.ListingIncomplete("next link is off the Hub or repeated", rows)
        url, params = match.group(1), None
        seen_urls.add(url)
    raise harvest.ListingIncomplete(f"more than {harvest.MAX_PAGES} pages", rows)


def fetch_card(hub: harvest.Hub, repo: str) -> dict[str, Any]:
    """One model's README.md without its YAML front matter. Never raises for Hub-side problems. `Hub.resolve`
    builds dataset URLs; this uses `Hub.request` on the same `resolvers` bucket (same pacing and retries)."""
    out: dict[str, Any] = {"repo_id": repo, "status": None, "revision": None, "error": None, "body": ""}
    if not harvest.REPO_ID.match(repo) or ".." in repo:
        return {**out, "status": 0, "error": "invalid repo id"}
    response = hub.request("GET", f"{harvest.HUB}/{repo}/resolve/main/README.md", "resolvers")
    if response is None:
        return {**out, "error": "README.md: no response"}
    hops = [response, *response.history]
    revision = next((h.headers.get("x-repo-commit") for h in hops if h.headers.get("x-repo-commit")), None)
    out.update(status=response.status_code, revision=revision)
    if response.status_code != 200:
        return {**out, "error": harvest._status_error(response, "README.md")}
    try:
        text = harvest._body(response).decode("utf-8", errors="replace")
    except ValueError:
        return {**out, "error": "README.md: response too large"}
    return {**out, "body": harvest.parse_front_matter(text)[1]}


def visible_text(body: str) -> str:
    """The body as a reader sees it: no HTML comments, at most one blank line in a row."""
    return re.sub(r"\n{3,}", "\n\n", _HTML_COMMENT.sub("", body)).strip()


def card_text(body: str) -> tuple[str, bool]:
    """(text the agent reads, truncated?): visible text without e-mail addresses, at most MAX_CARD_CHARS."""
    text = harvest.redact_personal(visible_text(body))
    return text[:MAX_CARD_CHARS].rstrip(), len(text) > MAX_CARD_CHARS


def read_partial(path: Path) -> dict[str, dict[str, Any]]:
    """Cards already read. Rows without an HTTP status (no answer) are read again."""
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut by an interrupted run
            if isinstance(row, dict) and row.get("status") is not None:
                out[row["repo_id"]] = row
    return out


def fetch_cards(hub: harvest.Hub, repos: Sequence[str], partial: Path, *, workers: int = harvest.MAX_WORKERS,
                log: Callable[[str], None] = lambda _m: None) -> int:
    """Read the README of every repo in `repos` and append the rows to `partial`. Returns rows written."""
    partial.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    started = time.monotonic()
    written = 0
    with partial.open("a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max(1, min(workers, harvest.MAX_WORKERS))) as pool:
        futures = [pool.submit(fetch_card, hub, repo) for repo in repos]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            with lock:
                out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()
                written += 1
            if n % 50 == 0 or n == len(futures):
                log(f"read {n}/{len(futures)} cards in {time.monotonic() - started:.0f} s, "
                    f"slept {hub.limiter.slept:.0f} s for rate limits")
    return written


# --------------------------------------------------------------------------- template check


def jinja_line_regex(line: str) -> str | None:
    """A regular expression for one template line: `{{ x }}` -> `.*?`, `{% if %}..{% endif %}` -> optional.

    None for lines with almost no literal text (`{{card_data}}`, `{% endif %}`): they would match anything.
    """
    parts = [p for p in _JINJA.split(_canon(line)) if p]
    literal = "".join(p for p in parts if not _JINJA.fullmatch(p))
    if len(literal.replace(" ", "")) < MIN_TEMPLATE_LITERAL:
        return None
    out: list[str] = []
    depth = 0
    for part in parts:
        if not _JINJA.fullmatch(part):
            out.append(re.escape(part))
        elif part.startswith("{{"):
            out.append(".*?")
        else:
            word = part[2:-2].strip(" -").split(" ", 1)[0]
            if word in ("if", "for"):
                out.append("(?:")
                depth += 1
            elif word in ("elif", "else") and depth:
                out.append("|")
            elif word in ("endif", "endfor") and depth:
                out.append(")?" if word == "endif" else ")*")
                depth -= 1
    return "".join(out) + ")?" * depth


@lru_cache(maxsize=1)
def _template_lines() -> tuple[frozenset[str], re.Pattern[str]]:
    """(literal template lines, one pattern for the lines with Jinja), from the vendored LeRobot template."""
    literal: set[str] = set()
    patterns: list[str] = []
    for raw in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines():
        if raw.startswith("#|") or not raw.strip():
            continue
        if _JINJA.search(raw):
            pattern = jinja_line_regex(raw)
            if pattern:
                patterns.append(f"(?:{pattern})")
        else:
            literal.add(_canon(raw))
    return frozenset(literal), re.compile("|".join(patterns))


def is_template_line(line: str) -> bool:
    literal, pattern = _template_lines()
    text = _canon(line)
    return text in literal or pattern.fullmatch(text) is not None


def template_hits(body: str) -> int:
    """How many distinct LeRobot template sentences the card contains (HTML comments included)."""
    text = norm_ws(body)
    return sum(1 for sentence in TEMPLATE_SENTENCES if norm_ws(sentence) in text)


def author_chars(body: str) -> int:
    """Letters and digits on visible lines that are not LeRobot template lines."""
    return sum(len(_alnum(line)) for line in visible_text(body).splitlines()
               if line.strip() and not is_template_line(line))


def is_template(body: str) -> bool:
    """True for an unedited LeRobot template card: template sentences, and (almost) nothing else."""
    return template_hits(body) >= MIN_TEMPLATE_HITS and author_chars(body) <= MAX_AUTHOR_CHARS


def is_template_text(quote: str) -> bool:
    """True when the quote is part of one LeRobot template line (boilerplate, not the author's words)."""
    text = norm_ws(quote)
    literal, _ = _template_lines()
    return any(text in line for line in literal) or is_template_line(text)


# --------------------------------------------------------------------------- export


def _agent_text(path: Path) -> str:
    """A text for the agent from `templates/`: `$answers_dir`, `$batches_dir`, `$not_reported` filled in."""
    return string.Template(path.read_text(encoding="utf-8")).safe_substitute(
        answers_dir=ANSWERS_DIR, batches_dir=BATCHES_DIR, not_reported=NOT_REPORTED)


AGENT_RULES = _agent_text(RULES_PATH)  # the `instructions` of every batch file
AGENT_INSTRUCTIONS = _agent_text(INSTRUCTIONS_PATH)  # data/model-batches/INSTRUCTIONS.md


@lru_cache(maxsize=1)
def answer_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def batch_entry(row: Mapping[str, Any], card: Mapping[str, Any] | None) -> dict[str, Any]:
    body = (card or {}).get("body") or ""
    text, truncated = card_text(body)
    return {"repo_id": row["repo_id"], "downloads": row["downloads"], "revision": (card or {}).get("revision"),
            "card_text": text, "card_truncated": truncated, "card_datasets": row["card_datasets"],
            "card_base_model": row["card_base_model"], "dataset_tags": row["dataset_tags"],
            "is_template": is_template(body)}


def write_batches(entries: Sequence[Mapping[str, Any]], batches_dir: Path,
                  batch_size: int = BATCH_SIZE) -> list[Path]:
    """Replace every batch file with `entries`, `batch_size` per file, plus INSTRUCTIONS.md."""
    batches_dir.mkdir(parents=True, exist_ok=True)
    for stale in batches_dir.glob(BATCH_GLOB):
        stale.unlink()
    paths: list[Path] = []
    for n, start in enumerate(range(0, len(entries), batch_size), 1):
        batch_id = f"batch-{n:03d}"
        payload = {"batch_id": batch_id, "instructions": AGENT_RULES, "answer_schema": answer_schema(),
                   "answer_path": f"{ANSWERS_DIR}/{batch_id}.json",
                   "models": list(entries[start:start + batch_size])}
        path = batches_dir / f"{batch_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        paths.append(path)
    (batches_dir / "INSTRUCTIONS.md").write_text(AGENT_INSTRUCTIONS, encoding="utf-8")
    return paths


@dataclass(frozen=True)
class ExportResult:
    models: int
    batches: int
    templates: int
    readme_missing: int
    fetched: int


def export(hub: harvest.Hub, data_dir: Path, *, top: int = DEFAULT_TOP, workers: int = harvest.MAX_WORKERS,
           log: Callable[[str], None] = lambda _m: None) -> ExportResult:
    """List, read (resumable), check templates and write the batch files."""
    rows = list_models(hub, top, log)
    partial = data_dir / HUB_DIR / PARTIAL_NAME
    cards = read_partial(partial)
    todo = [r["repo_id"] for r in rows if r["repo_id"] not in cards]
    fetched = fetch_cards(hub, todo, partial, workers=workers, log=log) if todo else 0
    cards = read_partial(partial)
    entries = [batch_entry(r, cards.get(r["repo_id"])) for r in rows]
    paths = write_batches(entries, data_dir / BATCHES_DIR)
    (data_dir / ANSWERS_DIR).mkdir(parents=True, exist_ok=True)
    missing = sum(1 for r in rows if (cards.get(r["repo_id"]) or {}).get("status") != 200)
    result = ExportResult(len(entries), len(paths), sum(e["is_template"] for e in entries), missing, fetched)
    _write_export_meta(data_dir / BATCHES_DIR / EXPORT_NAME, result, top, cards, rows)
    return result


def _write_export_meta(path: Path, res: ExportResult, top: int, cards: Mapping[str, Mapping[str, Any]],
                       rows: Sequence[Mapping[str, Any]]) -> None:
    errors = Counter(str((cards.get(r["repo_id"]) or {}).get("error") or "ok").split(" (")[0] for r in rows)
    meta = {"schema": SCHEMA_ID, "exported_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": f"{LIST_URL}?filter={TAG}&sort=downloads&direction=-1 + README.md of each model "
                      "(public Hub, no token)",
            "top": top, "models": res.models, "batches": res.batches, "batch_size": BATCH_SIZE,
            "max_card_chars": MAX_CARD_CHARS, "readme": dict(sorted(errors.items())),
            "template_cards": {"n": res.templates, "of": res.models, "pct": _pct(res.templates, res.models),
                               "check": f">= {MIN_TEMPLATE_HITS} LeRobot template sentences and <= "
                                        f"{MAX_AUTHOR_CHARS} letters/digits outside template lines"}}
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- validation


@dataclass
class _Checks:
    """Rejected field names and flags of one record (each name once)."""

    rejected: list[str]
    flags: list[str]

    def reject(self, name: str) -> None:
        self.rejected += [] if name in self.rejected else [name]

    def flag(self, name: str) -> None:
        self.flags += [] if name in self.flags else [name]


def quote_ok(quote: Any, card_norm: str) -> bool:
    """A verbatim quote: a string of sensible length that is a substring of the card (whitespace-normalized)."""
    if not isinstance(quote, str):
        return False
    text = norm_ws(quote)
    return MIN_QUOTE_CHARS <= len(text) <= MAX_QUOTE_CHARS and text in card_norm


def _trained_on_item(item: Any, model: Mapping[str, Any], card_norm: str) -> tuple[str, str] | None:
    if not isinstance(item, Mapping) or not isinstance(item.get("repo_id"), str):
        return None
    repo = item["repo_id"].strip()
    not_data = {b.lower() for b in model.get("card_base_model") or []} | {str(model["repo_id"]).lower()}
    if not harvest.REPO_ID.match(repo) or ".." in repo or repo.lower() in not_data:
        return None
    if repo not in model["card_text"] or not quote_ok(item.get("quote"), card_norm):
        return None
    return repo, norm_ws(item["quote"])


def _trained_on(raw: Any, model: Mapping[str, Any], card_norm: str, known: frozenset[str],
                c: _Checks) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        c.reject("trained_on")
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        checked = _trained_on_item(item, model, card_norm)
        if checked is None:
            c.reject("trained_on")
            continue
        repo, quote = checked
        if repo.lower() not in {o["repo_id"].lower() for o in out}:
            out.append({"repo_id": repo, "quote": quote, "listed": repo.lower() in known})
    return out[:MAX_TRAINED_ON]


def _robot(raw: Any, card_norm: str, c: _Checks) -> dict[str, Any] | None:
    if raw is None:
        return None
    name = norm_ws(raw.get("name")) if isinstance(raw, Mapping) and isinstance(raw.get("name"), str) else ""
    quote = raw.get("quote") if isinstance(raw, Mapping) else None
    if not name or len(name) > MAX_ROBOT_LEN or not quote_ok(quote, card_norm) \
            or not _alnum(name) or _alnum(name) not in _alnum(str(quote)):
        c.reject("robot")
        return None
    return {"name": name, "normalized": normalize_robot(name), "quote": norm_ws(str(quote))}


def _task(raw: Any, model: Mapping[str, Any], c: _Checks) -> str | None:
    if raw is None:
        return None
    task = norm_ws(raw).lower() if isinstance(raw, str) else ""
    text = model["card_text"]
    source = {"repo_id": "", "tasks": [], "card_excerpt": text}  # grounded in the card text, not the repo id
    if not task or len(task) > MAX_TASK_LEN or len(text.strip()) < MIN_CARD_CHARS \
            or _URLISH.search(task) or not grounded(task, source):
        c.reject("task")
        return None
    return task


def _card_status(raw: Any, model: Mapping[str, Any], c: _Checks) -> str:
    hint = "template" if model["is_template"] else ("empty" if not model["card_text"].strip() else "described")
    text = model["card_text"]
    if raw not in CARD_STATUSES or (not text.strip() and raw != "empty") \
            or (raw == "empty" and len(_alnum(text)) > MAX_EMPTY_CHARS):
        c.reject("card_status")
        return hint
    if (raw == "template") != bool(model["is_template"]):
        c.flag("card_status_disagree")
    return str(raw)


def _success_claim(raw: Any, card_norm: str, c: _Checks) -> str | None:
    if raw is None:
        return None
    if not quote_ok(raw, card_norm) or not _DIGIT.search(raw) or is_template_text(raw):
        c.reject("success_claim")
        return None
    return norm_ws(raw)


def validate_answer(raw: Mapping[str, Any], model: Mapping[str, Any], known: frozenset[str],
                    served_model: str | None) -> dict[str, Any]:
    """The validated label row for `model` from the agent's record `raw`. Code decides every field."""
    c = _Checks([], [])
    card_norm = norm_ws(model["card_text"])
    trained_on = _trained_on(raw.get("trained_on") or [], model, card_norm, known, c)
    robot = _robot(raw.get("robot"), card_norm, c)
    task = _task(raw.get("task"), model, c)
    status = _card_status(raw.get("card_status"), model, c)
    claim = _success_claim(raw.get("success_claim"), card_norm, c)
    return {"repo_id": model["repo_id"], "downloads": model.get("downloads"), "is_template": model["is_template"],
            "card_status": status, "trained_on": trained_on, "robot": robot, "task": task,
            "success_claim": claim, "card_datasets": model.get("card_datasets"),
            "served_model": served_model or NOT_REPORTED, "flags": c.flags, "rejected_fields": c.rejected,
            "abstained": [f for f in LABEL_FIELDS if raw.get(f) in (None, [])]}


# --------------------------------------------------------------------------- import


def load_batches(batches_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """batch file name -> models in order."""
    return {path.name: list(json.loads(path.read_text(encoding="utf-8")).get("models") or [])
            for path in sorted(batches_dir.glob(BATCH_GLOB))}


def known_datasets(data_dir: Path) -> frozenset[str]:
    """Lower-cased repo ids of the LeRobot dataset listing (`datasets.jsonl` or its `.gz`)."""
    rows = harvest.read_jsonl(data_dir / harvest.DATASETS_NAME)
    return frozenset(str(r["repo_id"]).lower() for r in rows if isinstance(r, dict) and r.get("repo_id"))


@dataclass
class ImportResult:
    rows: dict[str, dict[str, Any]]
    answer_files: int
    foreign: int
    unreadable: list[str]
    served_models: dict[str, int]


def _import_file(path: Path, models: Sequence[Mapping[str, Any]], known: frozenset[str],
                 res: ImportResult) -> None:
    data = parse_json_object(path.read_text(encoding="utf-8"))
    items = data.get("records")
    if not isinstance(items, list):
        raise LlmError('no "records" list')
    model = _served_model(data.get("served_model"))
    by_id = {m["repo_id"]: m for m in models}
    order = [m["repo_id"] for m in models]
    for i, raw in enumerate(items):
        rid = raw.get("repo_id") if isinstance(raw, Mapping) else None
        if not isinstance(rid, str) or rid not in by_id or rid in res.rows:
            res.foreign += 1
            continue
        row = validate_answer(raw, by_id[rid], known, model)
        if i >= len(order) or order[i] != rid:
            row["rejected_fields"].insert(0, "repo_id")
        res.rows[rid] = {**row, "batch_id": path.stem}
        res.served_models[model] = res.served_models.get(model, 0) + 1


def import_answers(data_dir: Path) -> tuple[ImportResult, dict[str, list[dict[str, Any]]]]:
    batches = load_batches(data_dir / BATCHES_DIR)
    known = known_datasets(data_dir)
    answers = data_dir / ANSWERS_DIR
    files = sorted(answers.glob(BATCH_GLOB)) if answers.is_dir() else []
    res = ImportResult({}, len(files), 0, [], {})
    for path in files:
        if path.name not in batches:
            res.unreadable.append(path.name)
            continue
        try:
            _import_file(path, batches[path.name], known, res)
        except (LlmError, OSError, UnicodeDecodeError):
            res.unreadable.append(path.name)
    return res, batches


def _pct(k: int, n: int) -> float | None:
    return round(100.0 * k / n, 1) if n else None


def _share(k: int, n: int) -> dict[str, Any]:
    return {"n": k, "of": n, "pct": _pct(k, n)}


def _training_data(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    named = [r for r in rows if r["trained_on"]]
    ids = {t["repo_id"].lower(): t["listed"] for r in named for t in r["trained_on"]}
    return {"cards": len(named), "pct": _pct(len(named), len(rows)), "ids": len(ids),
            "listed": sum(ids.values()), "not_listed": len(ids) - sum(ids.values()),
            "cards_without_metadata": sum(1 for r in named if not r.get("card_datasets")),
            "listed_means": "the id is in data/datasets.jsonl(.gz), the Hub listing of datasets tagged LeRobot"}


def summarize(res: ImportResult, batches: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    exported = [m for models in batches.values() for m in models]
    rows = [res.rows[k] for k in sorted(res.rows)]
    rejections: Counter[str] = Counter()
    abstentions: Counter[str] = Counter()
    for r in rows:
        rejections.update(set(r["rejected_fields"]))
        abstentions.update(r["abstained"])
    return {
        "schema": SCHEMA_ID, "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models_exported": len(exported), "models_labeled": len(rows), "answer_files": res.answer_files,
        "missing": len(exported) - len(rows), "foreign": res.foreign, "unreadable": res.unreadable,
        "served_models": dict(sorted(res.served_models.items())),
        "template": {"code_check": _share(sum(1 for m in exported if m["is_template"]), len(exported)),
                     "agent_card_status": dict(sorted(Counter(r["card_status"] for r in rows).items())),
                     "status_disagreements": sum("card_status_disagree" in r["flags"] for r in rows)},
        "training_data_in_text": _training_data(rows),
        "success_claims": {"cards": sum(1 for r in rows if r["success_claim"]),
                           "pct": _pct(sum(1 for r in rows if r["success_claim"]), len(rows))},
        "robot_named": sum(1 for r in rows if r["robot"]), "task_labeled": sum(1 for r in rows if r["task"]),
        "rejections": dict(sorted(rejections.items())),
        "records_with_rejections": sum(1 for r in rows if r["rejected_fields"]),
        "abstentions": {f: abstentions.get(f, 0) for f in LABEL_FIELDS},
    }


def format_summary(s: Mapping[str, Any]) -> str:
    t, d, code = s["template"], s["training_data_in_text"], s["template"]["code_check"]
    served = ", ".join(f"{m} x{n}" for m, n in s["served_models"].items()) or "none"
    statuses = ", ".join(f"{k} {v}" for k, v in t["agent_card_status"].items()) or "none"
    rej = ", ".join(f"{k} {v}" for k, v in s["rejections"].items()) or "none"
    lines = [
        (f"modelcards import: {s['answer_files']} answer file(s), {s['models_labeled']}/{s['models_exported']} "
        f"models labeled ({s['missing']} missing, {s['foreign']} foreign dropped, "
        f"{len(s['unreadable'])} unreadable file(s)); served={served}"),
        (f"  template cards (code check): {code['n']}/{code['of']} ({code['pct']} %); agent card_status: {statuses}; "
        f"{t['status_disagreements']} disagreement(s)"),
        (f"  training data named in the card text: {d['cards']} card(s) ({d['pct']} %), {d['ids']} dataset id(s): "
        f"{d['listed']} listed as LeRobot datasets on the Hub, {d['not_listed']} not listed; "
        f"{d['cards_without_metadata']} of these cards have no cardData.datasets"),
        (f"  success claims quoted: {s['success_claims']['cards']} card(s) ({s['success_claims']['pct']} %); "
        f"robot named: {s['robot_named']}; task labeled: {s['task_labeled']}"),
        f"  rejections: {rej} ({s['records_with_rejections']} record(s))",
        "  abstentions: " + ", ".join(f"{k} {v}" for k, v in s["abstentions"].items()),
    ]
    return "\n".join(lines)


def write_labels(data_dir: Path, rows: Iterable[Mapping[str, Any]], summary: Mapping[str, Any]) -> None:
    out = data_dir / HUB_DIR
    out.mkdir(parents=True, exist_ok=True)
    harvest.write_jsonl(out / LABELS_NAME, rows)
    (out / SUMMARY_NAME).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- CLI


def _cmd_export(args: argparse.Namespace) -> int:
    hub = harvest.Hub(harvest.make_client())
    try:
        res = export(hub, args.data_dir, top=args.top, workers=args.workers, log=print)
    except harvest.ListingIncomplete as exc:
        print(f"error: {exc}")
        return 1
    d = args.data_dir
    print(f"export: {res.batches} batch file(s) of up to {BATCH_SIZE} models in {d / BATCHES_DIR} "
          f"(+ INSTRUCTIONS.md); {res.models} models, {res.fetched} README(s) read now, "
          f"{res.readme_missing} without a readable README; template cards {res.templates}/{res.models} "
          f"({_pct(res.templates, res.models)} %); answers go to {d / ANSWERS_DIR}")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    d: Path = args.data_dir
    if not any((d / BATCHES_DIR).glob(BATCH_GLOB)):
        print(f"error: no batch files in {d / BATCHES_DIR}; run `robocensus modelcards export` first")
        return 2
    res, batches = import_answers(d)
    summary = summarize(res, batches)
    write_labels(d, res.rows.values(), summary)
    print(format_summary(summary))
    print(f"  wrote {d / HUB_DIR / LABELS_NAME} and {d / HUB_DIR / SUMMARY_NAME}")
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("modelcards", help="model cards: export batches for the Nexus agent / import its answers")
    msub = p.add_subparsers(dest="modelcards_command", required=True)
    ex = msub.add_parser("export", help=f"list top models, read README.md, write data/{BATCHES_DIR}/")
    ex.add_argument("--top", type=int, default=DEFAULT_TOP, help="most-downloaded models tagged lerobot")
    ex.add_argument("--data-dir", type=Path, default=harvest.DATA_DIR)
    ex.add_argument("--workers", type=int, default=harvest.MAX_WORKERS)
    ex.set_defaults(func=_cmd_export)
    im = msub.add_parser("import", help=f"validate data/{ANSWERS_DIR}/ into data/{HUB_DIR}/{LABELS_NAME}")
    im.add_argument("--data-dir", type=Path, default=harvest.DATA_DIR)
    im.set_defaults(func=_cmd_import)
