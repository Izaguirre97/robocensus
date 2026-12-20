"""`robocensus hub`: lean facts for every LeRobot dataset listed on the Hub, and Hub-wide merge numbers.

The census slice (`data/facts.jsonl`) reads five files per dataset for a few thousand datasets. This
reads one file, `meta/info.json`, for every listed dataset, so robot profiles, partners and merge
groups can cover the whole Hub. Slice datasets reuse their slice facts (no second request).

Files: `data/hub/hub-facts.jsonl.gz` (one lean row per listed dataset) and `data/hub/hub.json`
(the summary). The scan is resumable: rows go to `hub-facts.partial.jsonl` as they arrive.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robocensus import conversion, harvest

SCHEMA = "robocensus.hub/1"
HUB_DIR = "hub"
FACTS_NAME = "hub-facts.jsonl.gz"
PARTIAL_NAME = "hub-facts.partial.jsonl"
SUMMARY_NAME = "hub.json"
SOURCE = "meta/info.json of every dataset in data/datasets.jsonl (public Hub, no token)"
TOP_ROBOTS = 15
TOP_GROUPS = 10
MIN_ROBOT_DATASETS = 20
LEAN_KEYS = ("repo_id", "revision", "loads_meta", "error", "codebase_version", "robot_type", "fps",
             "total_episodes", "total_frames", "cameras", "state_dim", "action_dim", "features_merge_key",
             "feature_hashes", "m", "kc", "kn", "downloads", "license", "last_modified")


# --------------------------------------------------------------------------- rows (pure)


def license_from_tags(tags: Iterable[Any] | None) -> str | None:
    for tag in tags or ():
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag.split(":", 1)[1] or None
    return None


def lean_row(listing: Mapping[str, Any], parsed: Mapping[str, Any] | None, keys: Mapping[str, Any] | None,
             *, error: str | None, revision: str | None) -> dict[str, Any]:
    """One Hub row: listing fields, the parsed info facts (or None) and the conversion keys."""
    row: dict[str, Any] = dict.fromkeys(LEAN_KEYS)
    row.update(repo_id=listing["repo_id"], revision=revision, loads_meta=parsed is not None, error=error,
               downloads=listing.get("downloads"), license=license_from_tags(listing.get("tags")),
               last_modified=listing.get("last_modified"))
    if parsed is not None:
        row.update({k: parsed.get(k) for k in LEAN_KEYS if k in parsed})
    if keys is not None:
        row.update(m=keys.get("m"), kc=keys.get("kc"), kn=keys.get("kn"))
    return row


def from_slice(fact: Mapping[str, Any], listing: Mapping[str, Any],
               keys: Mapping[str, Any] | None) -> dict[str, Any]:
    """A Hub row from a slice facts row (same info.json, already read by `robocensus harvest`)."""
    parsed = fact if fact.get("loads_meta") else None
    return lean_row(listing, parsed, keys, error=fact.get("error") if parsed is None else None,
                    revision=fact.get("revision"))


# --------------------------------------------------------------------------- scan (network)


def fetch_row(hub: harvest.Hub, listing: Mapping[str, Any]) -> dict[str, Any]:
    """Read one dataset's meta/info.json. Never raises for Hub-side problems."""
    repo = str(listing["repo_id"])
    if not harvest.REPO_ID.match(repo) or ".." in repo:
        return lean_row(listing, None, None, error="invalid repo id", revision=None)
    response = hub.resolve(repo, "meta/info.json")
    revision = response.headers.get("x-repo-commit") if response is not None else None
    if response is None or response.status_code != 200:
        return lean_row(listing, None, None, error=harvest._status_error(response, "meta/info.json"),
                        revision=revision)
    try:
        info = harvest.loads(harvest._body(response))
        parsed = harvest.parse_info(info)
        keys = conversion.keys_for(info)
    except (ValueError, UnicodeDecodeError, AttributeError, TypeError) as exc:
        return lean_row(listing, None, None, error=f"meta/info.json: malformed ({type(exc).__name__})",
                        revision=revision)
    return lean_row(listing, parsed, keys, error=None, revision=revision)


def read_partial(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut by an interrupted run
            out[row["repo_id"]] = row
    return out


def scan(hub: harvest.Hub, todo: Sequence[Mapping[str, Any]], partial: Path, *,
         workers: int = harvest.MAX_WORKERS, log: Callable[[str], None] = lambda _m: None) -> int:
    """Fetch rows for `todo` and append them to `partial`. Returns the number written."""
    lock = threading.Lock()
    started = time.monotonic()
    written = 0
    with partial.open("a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max(1, min(workers, harvest.MAX_WORKERS))) as pool:
        futures = [pool.submit(fetch_row, hub, item) for item in todo]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            with lock:
                out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                written += 1
                if n % 1000 == 0:
                    out.flush()
                    rate = n / max(time.monotonic() - started, 1e-9)
                    log(f"hub: {n:,}/{len(todo):,} read, {rate:.1f}/s, throttled {hub.limiter.throttled}")
    return written


# --------------------------------------------------------------------------- summary (pure)


def _pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 1) if n else None


def _is_v3(row: Mapping[str, Any]) -> bool:
    v = row.get("codebase_version")
    return isinstance(v, str) and v.startswith("v3")


def _error_kind(error: str | None) -> str:
    text = error or ""
    if "401" in text or "403" in text:
        return "gated_or_private"
    if "404" in text:
        return "no_info_json"
    if "malformed" in text:
        return "malformed_info_json"
    return "no_answer" if "no answer" in text or not text else "other"


def merge_groups(rows: Iterable[Mapping[str, Any]], key: str = "features_merge_key"
                 ) -> dict[tuple, list[Mapping[str, Any]]]:
    """Datasets lerobot can merge: same robot_type, same fps, identical features (merge key)."""
    out: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get(key):
            out[(r.get("robot_type"), r.get("fps"), r[key])].append(r)
    return out


def _owner(row: Mapping[str, Any]) -> str:
    return str(row["repo_id"]).split("/", 1)[0].lower()


def _group_stats(groups: Mapping[tuple, Sequence[Mapping[str, Any]]], n: int) -> dict[str, Any]:
    sizes = sorted((len(g) for g in groups.values()), reverse=True)
    with_partner = sum(s for s in sizes if s >= 2)
    # A partner from another owner: one lab's bulk uploads do not make a shared convention.
    cross = sum(len(g) for g in groups.values() if len({_owner(r) for r in g}) >= 2)
    largest = sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))[:TOP_GROUPS]
    return {
        "datasets": n,
        "with_partner": {"n": with_partner, "pct": _pct(with_partner, n)},
        "with_partner_other_owner": {"n": cross, "pct": _pct(cross, n)},
        "groups_2_plus": sum(1 for s in sizes if s >= 2),
        "groups_5_plus": sum(1 for s in sizes if s >= 5),
        "largest": [{"robot_type": k[0], "fps": k[1], "datasets": len(g), "owners": len({_owner(r) for r in g}),
                     "top_owner_share_pct": _pct(max(Counter(_owner(r) for r in g).values()), len(g)),
                     "episodes": sum(r.get("total_episodes") or 0 for r in g),
                     "frames": sum(r.get("total_frames") or 0 for r in g)} for k, g in largest],
    }


def _after_conversion(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """v3 rows as they are, plus v2.1 rows with the merge key the official converter would leave."""
    out = [r for r in rows if _is_v3(r)]
    out += [{**r, "features_merge_key": r["kc"]} for r in rows
            if r.get("codebase_version") == conversion.CONVERTIBLE and r.get("kc")]
    return out


def fragmentation(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per robot type (≥ MIN_ROBOT_DATASETS readable v3 datasets): distinct merge groups and the share
    of datasets in the largest one."""
    by_robot: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if _is_v3(r) and r.get("robot_type") and r.get("features_merge_key"):
            by_robot[r["robot_type"]].append(r)
    out = []
    for robot, members in by_robot.items():
        if len(members) < MIN_ROBOT_DATASETS:
            continue
        groups = merge_groups(members)
        top = max(groups.values(), key=len)
        out.append({"robot_type": robot, "datasets": len(members), "owners": len({_owner(r) for r in members}),
                    "merge_groups": len(groups), "largest_group": len(top),
                    "largest_group_pct": _pct(len(top), len(members)),
                    "largest_group_owners": len({_owner(r) for r in top})})
    return sorted(out, key=lambda x: (-x["datasets"], x["robot_type"]))


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    readable = [r for r in rows if r.get("loads_meta")]
    v3 = [r for r in readable if _is_v3(r)]
    robots = Counter(r.get("robot_type") or "(none)" for r in readable)
    marker = sum(1 for r in v3 if r.get("m"))
    after = _after_conversion(readable)
    return {
        "listed": len(rows),
        "info_read": {"n": len(readable), "pct": _pct(len(readable), len(rows))},
        "not_read": dict(sorted(Counter(_error_kind(r.get("error")) for r in rows
                                        if not r.get("loads_meta")).items())),
        "codebase_versions": dict(Counter(r.get("codebase_version") or "(none)" for r in readable).most_common()),
        "lerobot_071_readable": {"n": len(v3), "pct": _pct(len(v3), len(rows))},
        "robot_types": {"distinct": len(robots), "top": dict(robots.most_common(TOP_ROBOTS))},
        "frames_v3": sum(r.get("total_frames") or 0 for r in v3),
        "episodes_v3": sum(r.get("total_episodes") or 0 for r in v3),
        "v3_with_conversion_marker": {"n": marker, "pct": _pct(marker, len(v3))},
        "merge_now": _group_stats(merge_groups(v3), len(v3)),
        "merge_after_converting_v21": _group_stats(merge_groups(after), len(after)),
        "fragmentation": fragmentation(readable),
    }


# --------------------------------------------------------------------------- files and CLI


def write_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=9) as out:
            for row in sorted(rows, key=lambda r: r["repo_id"]):
                out.write(json.dumps({k: row.get(k) for k in LEAN_KEYS}, ensure_ascii=False) + "\n")
        os.replace(tmp, path)  # readers never see a half-written file
    finally:
        tmp.unlink(missing_ok=True)


_ROW_CACHE: dict[str, Any] = {"on": False, "key": None, "rows": ()}


def keep_rows_in_memory() -> None:
    """For a long-lived process (the MCP server): parse the scan file once and reuse it until it changes."""
    _ROW_CACHE["on"] = True


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of a Hub scan file. A truncated gzip (interrupted write) raises ValueError, like bad JSON."""
    if not _ROW_CACHE["on"]:
        return _parse_rows(path)
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    if _ROW_CACHE["key"] != key:
        _ROW_CACHE.update(key=None, rows=())  # free the old rows before parsing the new file
        _ROW_CACHE.update(key=key, rows=tuple(_parse_rows(path)))
    return [dict(row) for row in _ROW_CACHE["rows"]]  # callers may add keys; nested values are shared, read-only


def _parse_rows(path: Path) -> list[dict[str, Any]]:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as src:
            return [json.loads(line) for line in src if line.strip()]
    except EOFError as exc:
        raise ValueError(f"{path}: truncated gzip ({exc}); rerun robocensus hub scan") from exc


def _slice_rows(data_dir: Path, listing: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    facts_path = data_dir / harvest.FACTS_NAME
    conv = (json.loads((data_dir / "conversion.json").read_text(encoding="utf-8")).get("rows") or {}
            if (data_dir / "conversion.json").is_file() else {})
    out = {}
    for fact in harvest.read_jsonl(facts_path):
        repo = fact.get("repo_id")
        if repo in listing and (not fact.get("loads_meta") or repo in conv):
            out[repo] = from_slice(fact, listing[repo], conv.get(repo))
    return out


def _cmd_scan(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    out_dir = data_dir / HUB_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    listing = {r["repo_id"]: r for r in harvest.read_jsonl(data_dir / harvest.DATASETS_NAME)}
    done = {**_slice_rows(data_dir, listing), **read_partial(out_dir / PARTIAL_NAME)}
    # Most downloaded first: if the Hub's rate limit stops a run early, the rows read cover the most use.
    todo = sorted((row for repo, row in listing.items() if repo not in done),
                  key=lambda r: (-(r.get("downloads") or 0), r["repo_id"]))
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"hub: {len(listing):,} listed, {len(done):,} already known, {len(todo):,} to read", flush=True)
    with harvest.make_client() as client:
        hub = harvest.Hub(client)
        scan(hub, todo, out_dir / PARTIAL_NAME, workers=args.workers,
             log=lambda m: print(m, file=sys.stderr, flush=True))
    rows = {**_slice_rows(data_dir, listing), **read_partial(out_dir / PARTIAL_NAME)}
    if len(rows) < len(listing):
        print(f"hub: {len(listing) - len(rows):,} still to read; run again to resume "
              "(or `robocensus hub summary --partial`)", flush=True)
        return 0
    return _finish(out_dir, list(rows.values()), listing)


def coverage(rows: Sequence[Mapping[str, Any]], listing: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """How much of the listing the rows cover, by count and by downloads (the scan reads the most
    downloaded first, so a partial scan covers most use)."""
    read = {r["repo_id"] for r in rows}
    total = sum(int(r.get("downloads") or 0) for r in listing.values())
    covered = sum(int(r.get("downloads") or 0) for k, r in listing.items() if k in read)
    return {"rows": len(read), "listed": len(listing), "complete": len(read) >= len(listing),
            "downloads_covered_pct": _pct(covered, total), "order": "most downloaded first, plus the census slice"}


def _finish(out_dir: Path, rows: Sequence[Mapping[str, Any]], listing: Mapping[str, Mapping[str, Any]]) -> int:
    write_rows(out_dir / FACTS_NAME, rows)
    summary = {"schema": SCHEMA, "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "source": SOURCE, "scope": coverage(rows, listing), "totals": summarize(rows)}
    (out_dir / SUMMARY_NAME).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    t, sc = summary["totals"], summary["scope"]
    print(f"hub: {sc['rows']:,} of {sc['listed']:,} listed datasets read ({sc['downloads_covered_pct']} % of downloads); "
          f"info.json parsed for {t['info_read']['n']:,}; "
          f"lerobot 0.7.1 reads {t['lerobot_071_readable']['n']:,}; "
          f"{t['merge_now']['with_partner']['pct']} % of those have a merge partner -> {out_dir / SUMMARY_NAME}")
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    out_dir = data_dir / HUB_DIR
    listing = {r["repo_id"]: r for r in harvest.read_jsonl(data_dir / harvest.DATASETS_NAME)}
    if args.partial:
        rows = {**_slice_rows(data_dir, listing), **read_partial(out_dir / PARTIAL_NAME)}
        return _finish(out_dir, list(rows.values()), listing)
    return _finish(out_dir, read_rows(out_dir / FACTS_NAME), listing)


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("hub", help="Lean facts for every listed LeRobot dataset and Hub-wide merge numbers.")
    hs = p.add_subparsers(dest="hub_cmd", required=True)
    s = hs.add_parser("scan", help="read meta/info.json of every listed dataset (resumable)")
    s.add_argument("--data-dir", default="data")
    s.add_argument("--workers", type=int, default=harvest.MAX_WORKERS)
    s.add_argument("--limit", type=int, default=None, help="read at most N new datasets this run")
    s.set_defaults(func=_cmd_scan)
    m = hs.add_parser("summary", help="recompute data/hub/hub.json from hub-facts.jsonl.gz")
    m.add_argument("--data-dir", default="data")
    m.add_argument("--partial", action="store_true",
                   help="build from the rows read so far (the scope says how much of the Hub they cover)")
    m.set_defaults(func=_cmd_summary)
