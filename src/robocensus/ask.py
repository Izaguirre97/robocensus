"""`robocensus ask`: plain-English question -> structured filter (LLM) -> deterministic filter + ranking.

At most 2 LLM calls: (1) question -> JSON filter, (2) optional re-rank of the top 30 with one-line reasons.
The LLM never adds a dataset: the filter is validated against closed vocabularies and the re-rank can only
reorder candidates the code selected. `--llm off` uses a keyword parser, so Ask works offline.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from robocensus.llm import LlmClient, LlmError, LlmResult, parse_json_object
from robocensus.normalize import read_jsonl
from robocensus.validate import ROLES, SKILLS, SO_FAMILY, SO_MODELS, normalize_robot

RERANK_POOL = 30
DEFAULT_TOP = 12
MAX_REASON = 160
# Declared licenses that allow commercial use (declared in the card YAML, not checked).
COMMERCIAL_LICENSES = frozenset({"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc0-1.0",
                                 "cc-by-sa-4.0", "odc-by", "pddl", "unlicense", "openrail"})
TASK_STATUS_FILTERS = ("usable", "any")
# A question about SO-100 / SO-101 / "SO arm" matches so100, so101 and the generic so_follower (so_arm).
SO_ROBOTS = (*SO_MODELS, SO_FAMILY)
SO_ARM_NOTE = "so_follower is the generic SO-100/101 type"
_SO_MENTION = re.compile(r"(?<![a-z0-9])so[\s_-]?(?:100|101|arm)(?![a-z0-9])")

FILTER_PROMPT = f"""Turn a request for robot training data into ONE JSON object, nothing else:
{{"robot_types": [str], "skills": [str], "objects": [str], "min_episodes": int|null,
"camera_roles_required": [str], "license_required": "commercial"|null, "task_status": "usable"|"any"}}
- robot_types: robot models named in the request, lowercase without dashes (e.g. "so101", "koch", "aloha").
- skills: only from {", ".join(SKILLS)}.
- objects: lowercase nouns of objects named in the request.
- camera_roles_required: only from "wrist", "scene" (front/top/side cameras are "scene").
- license_required: "commercial" only if the request asks for commercial use; else null.
- task_status: "usable" unless the request explicitly accepts unlabeled data.
Use [] or null for anything the request does not say. Never invent constraints."""

RERANK_PROMPT = """You rank candidate robot datasets for a request. Answer ONE JSON object, nothing else:
{"ranking": [{"repo_id": str, "reason": str}]}
Use only repo_ids from the candidates, best first. reason: one short line based only on the given fields."""

_SKILL_WORDS = {
    "pick_place": ("pick", "place", "grasp", "grab", "put"), "push": ("push",),
    "open_close": ("open", "close", "drawer", "door", "lid"), "insert": ("insert", "peg", "plug"),
    "fold": ("fold", "towel", "cloth", "shirt"), "pour": ("pour",), "stack": ("stack",),
    "wipe": ("wipe", "clean"), "handover": ("handover", "hand over"), "navigate": ("navigate", "navigation"),
}
_ROLE_WORDS = {"wrist": ("wrist", "gripper cam", "hand cam"), "scene": ("front", "top", "overhead", "side cam",
                                                                       "scene", "third-person")}

# words that describe cameras, robots or the query itself, never a manipulated object ("wrist camera")
_QUERY_VOCAB = frozenset({"camera", "cameras", "cam", "cams", "wrist", "gripper", "hand", "front", "top", "overhead",
                          "side", "scene", "view", "robot", "arm", "dataset", "datasets", "episode", "episodes",
                          "license", "commercial", "task", "data"})


@dataclass(frozen=True)
class AskFilter:
    robot_types: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    objects: tuple[str, ...] = ()
    min_episodes: int | None = None
    camera_roles_required: tuple[str, ...] = ()
    license_required: str | None = None
    task_status: str = "usable"

    def to_json(self) -> dict[str, Any]:
        return {"robot_types": list(self.robot_types), "skills": list(self.skills), "objects": list(self.objects),
                "min_episodes": self.min_episodes, "camera_roles_required": list(self.camera_roles_required),
                "license_required": self.license_required, "task_status": self.task_status}


def expand_so_family(robots: Iterable[str]) -> tuple[str, ...]:
    """Robot types in order, with so100, so101 and so_arm added when any of them is asked for."""
    out = list(dict.fromkeys(robots))
    if any(r in SO_ROBOTS for r in out):
        out += [r for r in SO_ROBOTS if r not in out]
    return tuple(out)


def _str_list(value: Any) -> list[str]:
    return [v.strip().lower() for v in value if isinstance(v, str) and v.strip()] if isinstance(value, list) else []


def coerce_filter(raw: Mapping[str, Any]) -> tuple[AskFilter, list[str]]:
    """Deterministic check of an LLM-proposed filter. Returns the filter and the dropped values."""
    dropped: list[str] = []
    robots = []
    for r in _str_list(raw.get("robot_types")):
        norm = normalize_robot(r)
        if norm:
            robots.append(norm)
    skills = [s for s in _str_list(raw.get("skills")) if s in SKILLS or dropped.append(f"skill:{s}")]
    roles = [r for r in _str_list(raw.get("camera_roles_required"))
             if (r in ROLES and r != "unknown") or dropped.append(f"camera_role:{r}")]
    min_ep = raw.get("min_episodes")
    if not (isinstance(min_ep, int) and not isinstance(min_ep, bool) and min_ep > 0):
        if min_ep is not None:
            dropped.append("min_episodes")
        min_ep = None
    lic = raw.get("license_required")
    if lic not in (None, "commercial"):
        dropped.append(f"license:{lic}")
        lic = None
    status = raw.get("task_status", "usable")
    if status not in TASK_STATUS_FILTERS:
        dropped.append(f"task_status:{status}")
        status = "usable"
    objects = [o[:40] for o in _str_list(raw.get("objects"))][:10]
    flt = AskFilter(expand_so_family(robots), tuple(dict.fromkeys(skills)), tuple(dict.fromkeys(objects)),
                    min_ep, tuple(dict.fromkeys(roles)), lic, status)
    return flt, dropped


def keyword_filter(question: str, rows: Sequence[Mapping[str, Any]]) -> AskFilter:
    """Offline parser: robots and objects known to the robocensus, keyword skills/roles, license, episodes."""
    q = question.lower()
    known_robots = {r["embodiment"] for r in rows if r.get("embodiment")}
    known_robots |= {n for r in rows if (n := normalize_robot(r.get("robot_type")))}
    toks = re.findall(r"[a-z0-9]+", q)
    grams = {"".join(toks[i:j]) for i in range(len(toks)) for j in range(i + 1, min(i + 4, len(toks)) + 1)}
    robots = sorted(r for r in known_robots if re.sub(r"_", "", r) in grams)
    if _SO_MENTION.search(q):
        robots = sorted({*robots, *SO_ROBOTS})
    words = set(re.findall(r"[a-z0-9]+", q))
    skills = [s for s, kws in _SKILL_WORDS.items() if any((k in q) if " " in k else (k in words) for k in kws)]
    roles = [r for r, kws in _ROLE_WORDS.items() if any(k in q for k in kws)]
    known_objects = {o for r in rows for o in (r.get("objects") or [])}
    objects = sorted(o for o in known_objects - _QUERY_VOCAB
                     if o in words or f"{o}s" in words or (" " in o and o in q))
    m = re.search(r"(\d+)\s*\+?\s*episodes", q)
    lic = "commercial" if "commercial" in q else None
    status = "any" if re.search(r"\b(any task|unlabeled|uninformative)\b", q) else "usable"
    return AskFilter(expand_so_family(robots), tuple(skills), tuple(objects), int(m.group(1)) if m else None,
                     tuple(roles), lic, status)


def _row_robot(row: Mapping[str, Any]) -> str | None:
    return row.get("embodiment") or normalize_robot(row.get("robot_type"))


def _matches(row: Mapping[str, Any], f: AskFilter) -> bool:
    if not row.get("loads_meta"):
        return False
    if f.robot_types and _row_robot(row) not in f.robot_types:
        return False
    if f.min_episodes is not None and (row.get("total_episodes") or 0) < f.min_episodes:
        return False
    if f.license_required == "commercial" and (row.get("license_declared") or "").lower() not in COMMERCIAL_LICENSES:
        return False
    roles = set((row.get("camera_roles") or {}).values())
    if any(r not in roles for r in f.camera_roles_required):
        return False
    if f.task_status == "usable" and row.get("task_status") not in ("usable", "multi"):
        return False
    if f.skills and row.get("skill") not in f.skills:
        return False
    if f.objects:
        text = " ".join([*(row.get("objects") or []), row.get("task_canonical") or ""]).lower()
        if not any(o in text for o in f.objects):
            return False
    return True


def rank_key(row: Mapping[str, Any], f: AskFilter) -> tuple[int, int, int, int, str]:
    same_robot = int(bool(f.robot_types) and _row_robot(row) in f.robot_types)
    usable = int(row.get("task_status") in ("usable", "multi"))
    return (-same_robot, -usable, -(row.get("total_episodes") or 0), -(row.get("downloads") or 0),
            row["repo_id"])


def select(rows: Iterable[Mapping[str, Any]], f: AskFilter) -> list[Mapping[str, Any]]:
    return sorted((r for r in rows if _matches(r, f)), key=lambda r: rank_key(r, f))


def _candidate_view(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row.get(k) for k in ("repo_id", "embodiment", "task_canonical", "skill", "objects", "camera_roles",
                                    "total_episodes", "downloads", "license_declared", "flags")}


def apply_rerank(candidates: Sequence[Mapping[str, Any]], raw: Mapping[str, Any]) -> tuple[list[str], dict[str, str]]:
    """Order from the LLM restricted to known candidates; unknown ids dropped, missing ones appended."""
    known = [c["repo_id"] for c in candidates]
    order: list[str] = []
    reasons: dict[str, str] = {}
    for item in raw.get("ranking") or []:
        if not isinstance(item, Mapping):
            continue
        rid = item.get("repo_id")
        if rid in known and rid not in order:
            order.append(rid)
            if isinstance(item.get("reason"), str):
                reasons[rid] = item["reason"].strip().replace("\n", " ")[:MAX_REASON]
    order += [rid for rid in known if rid not in order]
    return order, reasons


@dataclass
class AskResult:
    question: str
    filter: AskFilter
    filter_source: str  # "llm" | "keywords"
    dropped: list[str]
    results: list[Mapping[str, Any]]
    reasons: dict[str, str]
    n_matches: int
    seconds: float
    calls: list[LlmResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def filter_note(self) -> str | None:
        return SO_ARM_NOTE if SO_FAMILY in self.filter.robot_types else None

    def to_json(self) -> dict[str, Any]:
        return {
            "question": self.question, "filter": self.filter.to_json(), "filter_source": self.filter_source,
            "filter_note": self.filter_note,
            "dropped": self.dropped, "n_matches": self.n_matches, "seconds": self.seconds,
            "results": [{**_candidate_view(r), "reason": self.reasons.get(r["repo_id"])} for r in self.results],
            "llm_calls": [c.record.to_json() for c in self.calls], "notes": self.notes,
        }


def ask(question: str, rows: Sequence[Mapping[str, Any]], client: LlmClient | None, *, top: int = DEFAULT_TOP,
        rerank: bool = False, clock: Any = time.perf_counter) -> AskResult:
    t0 = clock()
    calls: list[LlmResult] = []
    notes: list[str] = []
    dropped: list[str] = []
    flt, source = None, "keywords"
    if client is not None and client.enabled:
        try:
            res = client.chat([{"role": "system", "content": FILTER_PROMPT}, {"role": "user", "content": question}])
            calls.append(res)
            flt, dropped = coerce_filter(parse_json_object(res.text))
            source = "llm"
        except LlmError as exc:
            notes.append(f"LLM filter unavailable ({exc}); used the keyword parser")
    if flt is None:
        flt = keyword_filter(question, rows)
    matches = select(rows, flt)
    pool = matches[:RERANK_POOL]
    reasons: dict[str, str] = {}
    if rerank and client is not None and client.enabled and len(pool) > 1:
        payload = json.dumps({"request": question, "candidates": [_candidate_view(r) for r in pool]},
                             ensure_ascii=False, sort_keys=True)
        try:
            res = client.chat([{"role": "system", "content": RERANK_PROMPT}, {"role": "user", "content": payload}])
            calls.append(res)
            order, reasons = apply_rerank(pool, parse_json_object(res.text))
            by_id = {r["repo_id"]: r for r in pool}
            matches = [by_id[i] for i in order] + matches[RERANK_POOL:]
        except LlmError as exc:
            notes.append(f"re-rank unavailable ({exc}); kept the deterministic order")
    return AskResult(question, flt, source, dropped, matches[:top], reasons, len(matches),
                     round(clock() - t0, 3), calls, notes)


def format_result(res: AskResult) -> str:
    note = f"  (note: {res.filter_note})" if res.filter_note else ""
    lines = [f"Filter ({res.filter_source}): {json.dumps(res.filter.to_json(), sort_keys=True)}{note}"]
    if res.dropped:
        lines.append(f"Dropped from the LLM filter: {', '.join(res.dropped)}")
    lines.append(f"{res.n_matches} matching datasets (meta loads); top {len(res.results)}:")
    for i, r in enumerate(res.results, 1):
        roles = ",".join(sorted(set((r.get("camera_roles") or {}).values()))) or "-"
        lines.append(f"{i:>2}. {r['repo_id']}  robot={_row_robot(r) or '-'}  task={r.get('task_canonical') or '-'}"
                     f"  episodes={r.get('total_episodes')}  cams={roles}  license(declared)={r.get('license_declared') or 'none'}")
        if r["repo_id"] in res.reasons:
            lines.append(f"    {res.reasons[r['repo_id']]}")
    lines.extend(f"note: {n}" for n in res.notes)
    timing = f"end-to-end {res.seconds:.2f} s, {len(res.calls)} LLM call(s)"
    for c in res.calls:
        rec = c.record
        timing += (f"; {rec.source} served={rec.served_model or 'unknown'} total={rec.total_s:.2f}s "
                   f"tok/s={rec.tok_per_s if rec.tok_per_s is not None else 'n/a'}")
    lines.append(timing)
    return "\n".join(lines)


def run_ask(args: argparse.Namespace) -> int:
    from robocensus.index import RECORDS_FILE, make_client

    path = args.data_dir / RECORDS_FILE
    if not path.exists():
        print(f"error: {path} not found; run `robocensus index` first")
        return 2
    rows = list(read_jsonl(path))
    client = make_client(args)  # None for off/agent: keyword parser + deterministic ranking
    try:
        res = ask(args.question, rows, client, top=args.top, rerank=args.rerank)
    finally:
        if client is not None:
            client.close()
    print(json.dumps(res.to_json(), indent=2) if args.json else format_result(res))
    return 0


def add_parser(sub: Any) -> argparse.ArgumentParser:
    from robocensus.index import add_llm_args

    p = sub.add_parser("ask", help="Ask for robot data in plain English; get a ranked, filtered list.")
    p.add_argument("question", help='e.g. "so101, wrist + front camera, pick small objects, commercial license"')
    add_llm_args(p)
    p.add_argument("--top", type=int, default=DEFAULT_TOP, help="results to show")
    p.add_argument("--rerank", action="store_true", help="one extra LLM call to re-rank the top 30 with reasons")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.set_defaults(func=run_ask, max_calls=2)
    return p
