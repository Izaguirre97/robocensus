"""`robocensus index`: normalize (LLM) + validate + build `data/census.jsonl` and `data/index_stats.json`."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robocensus.llm import DEFAULT_CONCURRENCY, DEFAULT_MAX_CALLS, MODES, LlmClient
from robocensus.normalize import BATCH_SIZE, append_calls, normalize, read_jsonl, write_jsonl_sorted
from robocensus.validate import report

FACTS = "facts.jsonl"
RECORDS = "records.jsonl"
LISTING = "datasets.jsonl"


def _read_listing(data_dir: Path) -> list[dict[str, Any]]:
    """The Hub listing; the repo commits it gzipped (datasets.jsonl.gz)."""
    plain = data_dir / LISTING
    if plain.is_file():
        return list(read_jsonl(plain))
    gz = data_dir / (LISTING + ".gz")
    if gz.is_file():
        import gzip
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    return []
RECORDS_FILE = "census.jsonl"
STATS = "index_stats.json"
CALLS_LOG = "llm_calls.jsonl"
SEMANTIC_FIELDS = ("task_canonical", "task_status", "skill", "objects", "camera_roles", "embodiment",
                   "flags", "served_model", "rejected_fields")


def _join_row(fact: Mapping[str, Any], record: Mapping[str, Any] | None,
              listing: Mapping[str, Any] | None) -> dict[str, Any]:
    row = dict(fact)
    for key in ("downloads", "likes", "last_modified", "tags"):
        row.setdefault(key, (listing or {}).get(key))
    row["normalized"] = record is not None
    for key in SEMANTIC_FIELDS:
        row[key] = (record or {}).get(key)
    return row


def _call_stats(calls_log: Path) -> dict[str, Any]:
    rows = list(read_jsonl(calls_log))
    calls = [r for r in rows if r.get("phase") == "normalize" and r.get("source") == "live"]
    runs = [r for r in rows if r.get("phase") == "normalize_run"]
    speeds = [r["tok_per_s"] for r in calls if r.get("tok_per_s")]
    return {
        "calls": len(calls),
        "replayed_calls": sum(1 for r in rows if r.get("phase") == "normalize" and r.get("source") == "replay"),
        "served_models": dict(Counter(r.get("served_model") or "unknown" for r in calls)),
        "total_output_tokens": sum(int(r.get("output_tokens") or 0) for r in calls),
        "tokens_estimated_calls": sum(1 for r in calls if r.get("tokens_estimated")),
        "mean_tok_per_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "mean_ttft_s": (round(sum(r["ttft_s"] for r in calls if r.get("ttft_s") is not None)
                              / max(1, sum(1 for r in calls if r.get("ttft_s") is not None)), 3)
                        if calls else None),
        "agent_answer_files": sum(1 for r in rows if r.get("phase") == "agent_import"),
        "normalize_runs": len(runs),
        "wall_s_total": round(sum(float(r.get("wall_s") or 0) for r in runs), 3),
        "wall_s_last_run": runs[-1].get("wall_s") if runs else None,
    }


def build_index(data_dir: Path) -> dict[str, Any]:
    """Join facts + records (+ listing) into census.jsonl; write and return index_stats."""
    facts = list(read_jsonl(data_dir / FACTS))
    records = {r["repo_id"]: r for r in read_jsonl(data_dir / RECORDS)}
    listing = {r["repo_id"]: r for r in _read_listing(data_dir)}
    rows = [_join_row(f, records.get(f["repo_id"]), listing.get(f["repo_id"])) for f in facts]
    write_jsonl_sorted(data_dir / RECORDS_FILE, rows)
    joined = [records[f["repo_id"]] for f in facts if f["repo_id"] in records]
    stats = {
        "built_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": len(facts),
        "loads_meta": sum(1 for f in facts if f.get("loads_meta")),
        "normalized": len(joined),
        "task_status": dict(Counter(r["task_status"] for r in joined)),
        "validation": report(joined).to_json(),
        "served_models_records": dict(Counter(r.get("served_model") or "unknown" for r in joined)),
        "labeling_runs": labeling_runs(data_dir, {r["repo_id"] for r in joined}),
        "llm": _call_stats(data_dir / CALLS_LOG),
    }
    (data_dir / STATS).write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats


RUNS_FILE = "labeling_runs.json"


def labeling_runs(data_dir: Path, labeled: set[str]) -> list[dict[str, Any]]:
    """Agent labeling runs (data/labeling_runs.json) with the number of labeled records each produced.

    A run covers a range of batch files; a record belongs to the run whose batch lists it. The
    served-model shares and call counts are copied from the file as written (counted from each
    session's own logs).
    """
    path = data_dir / RUNS_FILE
    if not path.is_file():
        return []
    runs = json.loads(path.read_text(encoding="utf-8")).get("runs") or []
    out = []
    for run in runs:
        members: set[str] = set()
        for n in range(int(run["first_batch"]), int(run["last_batch"]) + 1):
            batch = data_dir / "batches" / f"batch-{n:03d}.json"
            if batch.is_file():
                data = json.loads(batch.read_text(encoding="utf-8"))
                members |= {d["repo_id"] for d in data.get("datasets") or []}
        out.append({**run, "records": len(members & labeled)})
    return out


CLI_MODES = (*MODES, "agent")
NO_CLIENT_MODES = ("off", "agent")


def add_llm_args(p: argparse.ArgumentParser, *, default_mode: str = "off") -> None:
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="data directory (default: data)")
    p.add_argument("--llm", choices=CLI_MODES, default=default_mode,
                   help="off (default): no LLM; agent: labels come from the Nexus agent via `normalize "
                        "import-answers`, no live LLM here; live: call Fireworks (needs a key) and record "
                        "cassettes; replay: cassettes only")
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help="hard cap of live LLM calls per run")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="parallel LLM calls")


def make_client(args: argparse.Namespace) -> LlmClient | None:
    if args.llm in NO_CLIENT_MODES:
        return None
    return LlmClient(mode=args.llm, cassette_dir=args.data_dir / "cassettes", max_calls=args.max_calls,
                     concurrency=args.concurrency)


def run_index(args: argparse.Namespace) -> int:
    data_dir: Path = args.data_dir
    if not (data_dir / FACTS).exists():
        print(f"error: {data_dir / FACTS} not found; run the harvest first")
        return 2
    client = make_client(args)
    if client is None and args.llm == "agent":
        print("llm: agent mode; labels come from `robocensus normalize export-batches` / `import-answers`")
    if client is not None:
        try:
            res = normalize(data_dir / FACTS, data_dir / RECORDS, client, batch_size=args.batch_size,
                            limit=args.limit, calls_log=data_dir / CALLS_LOG)
        finally:
            client.close()
        summary = client.summary()
        append_calls(data_dir / CALLS_LOG, [{"phase": "normalize_run", "wall_s": res.wall_s, **summary}])
        print(f"normalize: {res.written} new records, {res.already_done} already done, {res.missing} missing, "
              f"{res.failed_calls} failed calls in {res.wall_s:.1f} s")
        models = ", ".join(f"{m} x{n}" for m, n in summary["served_models"].items()) or "none"
        print(f"llm: mode={summary['mode']} calls={summary['calls']} live={summary['live_calls']} "
              f"served={models} output_tokens={summary['output_tokens']} mean_tok/s={summary['mean_tok_per_s']}")
        for err in res.errors:
            print(f"  error: {err}")
    stats = build_index(data_dir)
    val = stats["validation"]
    print(f"index: {stats['datasets']} datasets, {stats['normalized']} normalized -> {data_dir / RECORDS_FILE}")
    print(f"validation: abstention rate {val['abstention_rate']}, rejections {val['rejections'] or 'none'}, "
          f"role disagreements {val['role_disagreements']}")
    return 0


def add_parser(sub: Any) -> argparse.ArgumentParser:
    p = sub.add_parser("index", help="normalize semantic fields with the LLM, validate, build census.jsonl")
    add_llm_args(p)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="datasets per LLM call")
    p.add_argument("--limit", type=int, default=None, help="normalize at most N pending datasets")
    p.set_defaults(func=run_index)
    return p
