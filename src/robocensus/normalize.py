"""LLM normalization of the semantic fields, 10 datasets per call, resumable.

Input: `data/facts.jsonl` (harvest). Output: `data/records.jsonl`, sorted by repo_id, one validated record per
dataset. Every LLM proposal goes through `validate.validate_record` before it is written. Per-call telemetry
is appended to `data/llm_calls.jsonl` (no prompts, no key).
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robocensus.llm import LlmClient, LlmError, LlmResult, parse_json_object
from robocensus.validate import SKILLS, validate_record

BATCH_SIZE = 10
MAX_TASKS = 20
MAX_CARD_CHARS = 1500

SYSTEM_PROMPT = f"""You label robot-learning datasets from the Hugging Face Hub. You receive JSON facts for \
several datasets. Answer with ONE JSON object and nothing else:
{{"records": [{{"repo_id": str, "task_canonical": str|null, "task_status": "usable"|"uninformative"|"multi",
"skill": str, "objects": [str], "camera_roles": {{camera_key: "wrist"|"scene"|"unknown"}},
"embodiment": str|null, "flags": [str]}}]}}
Rules:
- One record per input dataset, same repo_id. Do not add datasets.
- task_canonical: lowercase "verb object [destination]", e.g. "pick red cube place in bowl". Use only what \
the tasks or card_excerpt say. Never guess.
- If the text does not support a task label (e.g. "Up", "test", "task desc", "Hold", a bare robot name, an \
empty card), set task_status="uninformative" and task_canonical=null. Abstaining is correct and expected.
- task_status="multi" when the dataset clearly has several different tasks; task_canonical = the dominant one.
- skill: exactly one of {", ".join(SKILLS)}. Use "other" if none fits or the task is uninformative.
- objects: short lowercase nouns of manipulated objects stated in the text; [] if none are stated.
- camera_roles: only for the camera keys given in "cameras", spelled exactly. "wrist" = mounted on the \
gripper/hand; "scene" = fixed view of the workspace; "unknown" if the name and text do not tell.
- embodiment: the robot model if stated (e.g. "so101", "koch", "aloha"), else null.
- flags: short snake_case quality issues stated in the text (e.g. "failed_episodes_included", \
"simulation", "teleop_noise"); [] if none.
- Do not output a license or any field not listed."""


def facts_subset(fact: Mapping[str, Any]) -> dict[str, Any]:
    """What the LLM sees: no counts, no numbers it could copy into semantic fields."""
    cameras = fact.get("cameras") or {}
    return {
        "repo_id": fact["repo_id"],
        "robot_type": fact.get("robot_type"),
        "cameras": {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in cameras.items()},
        "tasks": [t for t in (fact.get("tasks") or []) if isinstance(t, str)][:MAX_TASKS],
        "card_excerpt": (fact.get("card_excerpt") or "")[:MAX_CARD_CHARS],
        "license_declared": fact.get("license_declared"),
    }


def build_messages(batch: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    user = json.dumps({"datasets": [facts_subset(f) for f in batch]}, ensure_ascii=False, sort_keys=True)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl_sorted(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda r: r["repo_id"])
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in ordered:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def _proposals_by_repo(result: LlmResult) -> dict[str, Mapping[str, Any]]:
    data = parse_json_object(result.text)
    items = data.get("records")
    if not isinstance(items, list):
        raise LlmError('the LLM answer has no "records" list')
    return {it["repo_id"]: it for it in items if isinstance(it, Mapping) and isinstance(it.get("repo_id"), str)}


@dataclass(frozen=True)
class NormalizeResult:
    already_done: int
    written: int
    missing: int
    failed_calls: int
    errors: list[str]
    wall_s: float


def normalize(
    facts_path: Path,
    records_path: Path,
    client: LlmClient,
    *,
    batch_size: int = BATCH_SIZE,
    limit: int | None = None,
    calls_log: Path | None = None,
    include_unloadable: bool = False,
) -> NormalizeResult:
    """Normalize pending datasets. Already present repo_ids are skipped (resumable)."""
    t0 = time.monotonic()
    done = {r["repo_id"]: r for r in read_jsonl(records_path)}
    pending = [f for f in read_jsonl(facts_path)
               if f["repo_id"] not in done and (include_unloadable or f.get("loads_meta", True))]
    pending.sort(key=lambda f: f["repo_id"])
    if limit is not None:
        pending = pending[:limit]
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    results = client.chat_many([build_messages(b) for b in batches]) if batches else []
    written = missing = failed = 0
    errors: list[str] = []
    log_rows: list[dict[str, Any]] = []
    for batch, result in zip(batches, results):
        if isinstance(result, LlmError):
            failed += 1
            errors.append(str(result))
            continue
        log_rows.append({"phase": "normalize", "batch_size": len(batch), **result.record.to_json()})
        try:
            proposals = _proposals_by_repo(result)
        except LlmError as exc:
            failed += 1
            errors.append(str(exc))
            continue
        for fact in batch:
            raw = proposals.get(fact["repo_id"])
            if raw is None:
                missing += 1  # retried on the next run
                continue
            done[fact["repo_id"]] = validate_record(raw, fact, result.record.served_model)
            written += 1
    if written or not records_path.exists():
        records_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl_sorted(records_path, done.values())
    if calls_log is not None and log_rows:
        append_calls(calls_log, log_rows)
    return NormalizeResult(len(done) - written, written, missing, failed, errors[:5],
                           round(time.monotonic() - t0, 3))


def append_calls(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({"logged_at": stamp, **row}, ensure_ascii=False, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------------------------------------
# Agent path: no API key. A Fireworks Nexus coding agent (`nexus claude`, Auto router) on another machine
# reads `data/batches/batch-XXX.json`, labels by reading, and writes `data/answers/batch-XXX.json`.
# `import_answers` applies exactly the same deterministic validation as the API path.
# ---------------------------------------------------------------------------------------------------------

NOT_REPORTED = "nexus-auto (not reported)"
MAX_SERVED_MODEL_LEN = 80
BATCH_GLOB = "batch-*.json"

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["batch_id", "served_model", "records"],
    "properties": {
        "batch_id": {"type": "string"},
        "served_model": {"type": "string", "description": f'model reported by your session, else "{NOT_REPORTED}"'},
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["repo_id", "task_canonical", "task_status", "skill", "objects", "camera_roles",
                             "embodiment", "flags"],
                "properties": {
                    "repo_id": {"type": "string"},
                    "task_canonical": {"type": ["string", "null"]},
                    "task_status": {"enum": ["usable", "uninformative", "multi"]},
                    "skill": {"enum": list(SKILLS)},
                    "objects": {"type": "array", "items": {"type": "string"}},
                    "camera_roles": {"type": "object",
                                     "additionalProperties": {"enum": ["wrist", "scene", "unknown"]}},
                    "embodiment": {"type": ["string", "null"]},
                    "flags": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}

AGENT_INSTRUCTIONS = f"""# RoboCensus labeling instructions (for the Nexus agent)

You label robot-learning datasets. Work only with the files in this folder and `../answers/`.

## Loop

1. List `batches/batch-*.json`. Skip a batch if `answers/<same name>` already exists.
2. Open the batch. It has `batch_id`, `instructions`, `answer_schema`, `answer_path` and `datasets`.
3. Read every dataset's facts **yourself** and label it following `instructions` exactly.
   Do not write a script, regex or keyword rule that produces labels: the labels must come from your reading.
4. Write ONE JSON file to `answer_path` (relative to the data folder, e.g. `answers/batch-001.json`) that
   matches `answer_schema`:
   `{{"batch_id": "...", "served_model": "...", "records": [...]}}`, one record per dataset, same `repo_id`.
5. Next batch.

## Rules

- Use only the facts in the batch. Do not browse the web, open other files or guess.
- If the text does not support a task label ("Up", "test", "task desc", an empty card), answer
  `"task_status": "uninformative"` and `"task_canonical": null`. Abstaining is correct and expected.
- `camera_roles`: only the camera keys listed in that dataset's `cameras`, spelled exactly.
- Never output a license. Never add datasets that are not in the batch.
- `served_model`: the model your session reports (e.g. from `nexus claude usage` or the session header) if you
  know it; otherwise exactly `"{NOT_REPORTED}"`. Never invent a model name.
- Valid JSON only (no comments, no trailing commas). Do not edit batch files or anything else.

Every answer is re-checked by deterministic code; contradictions with the facts are rejected and counted.
"""


def export_batches(
    facts_path: Path,
    records_path: Path,
    batches_dir: Path,
    *,
    batch_size: int = BATCH_SIZE,
    limit: int | None = None,
    include_unloadable: bool = False,
    priority: list[str] | None = None,
    append: bool = False,
) -> list[Path]:
    """Write batch files for every pending dataset (not yet in records). Stale batch files are replaced.

    ``priority`` lists repo ids in the order they should be labeled; datasets not in it come after, by repo id.
    ``append`` keeps the existing batch files, skips the datasets they hold and numbers new batches after them,
    so answers already written for batch-001.. stay valid.
    """
    done = {r["repo_id"] for r in read_jsonl(records_path)}
    existing = sorted(batches_dir.glob(BATCH_GLOB)) if append else []
    for old_batch in existing:
        done |= {d["repo_id"] for d in json.loads(old_batch.read_text(encoding="utf-8"))["datasets"]}
    first = max((int(b.stem.split("-")[1]) for b in existing), default=0) + 1
    pending = sorted((f for f in read_jsonl(facts_path)
                      if f["repo_id"] not in done and (include_unloadable or f.get("loads_meta", True))),
                     key=lambda f: f["repo_id"])
    if priority:
        rank = {repo: i for i, repo in enumerate(priority)}
        pending.sort(key=lambda f: (rank.get(f["repo_id"], len(rank)), f["repo_id"]))
    if limit is not None:
        pending = pending[:limit]
    batches_dir.mkdir(parents=True, exist_ok=True)
    if not append:
        for stale in batches_dir.glob(BATCH_GLOB):
            stale.unlink()
    paths: list[Path] = []
    for n, start in enumerate(range(0, len(pending), batch_size), first):
        batch_id = f"batch-{n:03d}"
        payload = {
            "batch_id": batch_id,
            "instructions": SYSTEM_PROMPT,
            "answer_schema": ANSWER_SCHEMA,
            "answer_path": f"answers/{batch_id}.json",
            "datasets": [facts_subset(f) for f in pending[start:start + batch_size]],
        }
        path = batches_dir / f"{batch_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(path)
    (batches_dir / "INSTRUCTIONS.md").write_text(AGENT_INSTRUCTIONS, encoding="utf-8")
    return paths


def _served_model(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return " ".join(value.split())[:MAX_SERVED_MODEL_LEN]
    return NOT_REPORTED


@dataclass(frozen=True)
class ImportResult:
    answer_files: int
    written: int
    already_done: int
    foreign: int        # repo_id not in facts, or not in the batch it claims to answer
    unreadable: list[str]
    served_models: dict[str, int]


def _batch_members(batches_dir: Path | None, name: str) -> set[str] | None:
    if batches_dir is None or not (batches_dir / name).exists():
        return None
    data = json.loads((batches_dir / name).read_text(encoding="utf-8"))
    return {d["repo_id"] for d in data.get("datasets") or []}


def import_answers(
    facts_path: Path,
    records_path: Path,
    answers_dir: Path,
    *,
    batches_dir: Path | None = None,
    overwrite: bool = False,
    calls_log: Path | None = None,
) -> ImportResult:
    """Validate agent answers against the facts and merge them into records.jsonl (sorted, resumable)."""
    facts = {f["repo_id"]: f for f in read_jsonl(facts_path)}
    done = {r["repo_id"]: r for r in read_jsonl(records_path)}
    files = sorted(answers_dir.glob(BATCH_GLOB)) if answers_dir.exists() else []
    written = already = foreign = 0
    unreadable: list[str] = []
    served: dict[str, int] = {}
    log_rows: list[dict[str, Any]] = []
    for path in files:
        try:
            data = parse_json_object(path.read_text(encoding="utf-8"))
        except (LlmError, OSError, UnicodeDecodeError):
            unreadable.append(path.name)
            continue
        items = data.get("records")
        if not isinstance(items, list):
            unreadable.append(path.name)
            continue
        model = _served_model(data.get("served_model"))
        members = _batch_members(batches_dir, path.name)
        n_written = 0
        for raw in items:
            rid = raw.get("repo_id") if isinstance(raw, Mapping) else None
            if rid not in facts or (members is not None and rid not in members):
                foreign += 1
                continue
            if rid in done and not overwrite:
                already += 1
                continue
            done[rid] = validate_record(raw, facts[rid], model)
            written += 1
            n_written += 1
        served[model] = served.get(model, 0) + n_written
        log_rows.append({"phase": "agent_import", "source": "agent", "answer_file": path.name,
                         "served_model": model, "records": n_written})
    if written or not records_path.exists():
        records_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl_sorted(records_path, done.values())
    if calls_log is not None and log_rows:
        append_calls(calls_log, log_rows)
    return ImportResult(len(files), written, already, foreign, unreadable, served)


def _read_priority(path: Path | None) -> list[str] | None:
    """One repo id per line; blank lines and '#' comments ignored."""
    if path is None:
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def _run_export(args: Any) -> int:
    d: Path = args.data_dir
    if not (d / "facts.jsonl").exists():
        print(f"error: {d / 'facts.jsonl'} not found; run the harvest first")
        return 2
    paths = export_batches(d / "facts.jsonl", d / "records.jsonl", d / "batches", batch_size=args.batch_size,
                           limit=args.limit, include_unloadable=args.include_unloadable,
                           priority=_read_priority(args.priority_file), append=args.append)
    (d / "answers").mkdir(parents=True, exist_ok=True)
    print(f"export: {len(paths)} batch file(s) in {d / 'batches'} (+ INSTRUCTIONS.md); answers go to {d / 'answers'}")
    return 0


def _run_import(args: Any) -> int:
    d: Path = args.data_dir
    if not (d / "facts.jsonl").exists():
        print(f"error: {d / 'facts.jsonl'} not found; run the harvest first")
        return 2
    res = import_answers(d / "facts.jsonl", d / "records.jsonl", d / "answers", batches_dir=d / "batches",
                         overwrite=args.overwrite, calls_log=d / "llm_calls.jsonl")
    models = ", ".join(f"{m} x{n}" for m, n in res.served_models.items()) or "none"
    print(f"import: {res.answer_files} answer file(s), {res.written} records written, {res.already_done} already "
          f"done, {res.foreign} foreign repo_ids dropped, served={models}")
    for name in res.unreadable:
        print(f"  unreadable answer file: {name}")
    return 0


def add_parser(sub: Any) -> Any:
    p = sub.add_parser("normalize", help="agent path: export batches for the Nexus agent / import its answers")
    nsub = p.add_subparsers(dest="normalize_command", required=True)
    ex = nsub.add_parser("export-batches", help="write data/batches/batch-XXX.json + INSTRUCTIONS.md")
    ex.add_argument("--data-dir", type=Path, default=Path("data"))
    ex.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ex.add_argument("--limit", type=int, default=None, help="export at most N pending datasets")
    ex.add_argument("--include-unloadable", action="store_true", help="also datasets whose meta does not load")
    ex.add_argument("--append", action="store_true",
                    help="keep existing batch files and add new ones after them (answers stay valid)")
    ex.add_argument("--priority-file", type=Path, default=None,
                    help="text file with repo ids (one per line) to label first, in that order")
    ex.set_defaults(func=_run_export)
    im = nsub.add_parser("import-answers", help="validate data/answers/batch-XXX.json into records.jsonl")
    im.add_argument("--data-dir", type=Path, default=Path("data"))
    im.add_argument("--overwrite", action="store_true", help="replace records that already exist")
    im.set_defaults(func=_run_import)
    return p
