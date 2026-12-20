"""`robocensus dupes`: datasets on the Hub whose data files are byte-identical to another dataset's.

Candidates come from the census: same robot_type, fps, merge key, episode count and frame count. Same
counts are not proof (fixed-length recordings share them by construction), so each candidate's data
files are listed from the Hub (`/api/datasets/<repo>/tree/main/data`, public, no token) and compared by
their git-LFS sha256 (or path and size for non-LFS files). Two datasets are `identical` only when the
two sets of data-file hashes are equal and not empty.

Writes data/duplicates.json. Nothing is downloaded but file listings.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robocensus import harvest

SCHEMA = "robocensus.duplicates/v1"
MAX_PAGES = 30  # 30 x 1,000 files per dataset at most
DEFAULT_MAX_REPOS = 800
RULE = ("candidates: same robot_type, fps, features_merge_key, total_episodes and total_frames; "
        "identical: the sets of data/ file hashes (git-LFS sha256, else path + size) are equal and not empty")


def candidate_groups(records: Iterable[Mapping[str, Any]]) -> list[list[str]]:
    """Groups of 2+ readable datasets that share robot type, fps, merge key and counts."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    for r in records:
        e, f = r.get("total_episodes"), r.get("total_frames")
        if not r.get("loads_meta") or not r.get("features_merge_key"):
            continue
        if not (isinstance(e, int) and isinstance(f, int) and e > 0 and f > 0):
            continue
        groups[(r.get("robot_type"), r.get("fps"), r["features_merge_key"], e, f)].append(str(r["repo_id"]))
    return sorted((sorted(g) for g in groups.values() if len(g) > 1), key=lambda g: (-len(g), g[0]))


def _next_url(response: Any) -> str | None:
    link = response.headers.get("link") or ""
    for part in link.split(","):
        if 'rel="next"' in part and "<" in part and ">" in part:
            return part[part.index("<") + 1:part.index(">")]
    return None


def data_fingerprint(hub: harvest.Hub, repo: str) -> frozenset[str] | None:
    """Hashes of the files under data/ (None if the listing failed)."""
    url: str | None = f"{harvest.HUB}/api/datasets/{repo}/tree/main/data"
    params: dict[str, str] | None = {"recursive": "true"}
    out: set[str] = set()
    for _ in range(MAX_PAGES):
        if url is None:
            break
        response = hub.request("GET", url, "api", params=params)
        if response is None or response.status_code != 200:
            return None
        try:
            entries = response.json()
        except ValueError:
            return None
        if not isinstance(entries, list):
            return None
        for e in entries:
            if isinstance(e, Mapping) and e.get("type") == "file":
                lfs = e.get("lfs") or {}
                oid = lfs.get("oid") if isinstance(lfs, Mapping) else None
                out.add(f"sha256:{oid}" if oid else f"{str(e.get('path', '')).removeprefix('data/')}:{e.get('size')}")
        url, params = _next_url(response), None
    return frozenset(out)


def split_identical(repos: Sequence[str], prints: Mapping[str, frozenset[str] | None]) -> list[list[str]]:
    """Sub-groups of 2+ repos with equal, non-empty fingerprints."""
    by_print: dict[frozenset[str], list[str]] = defaultdict(list)
    for r in repos:
        fp = prints.get(r)
        if fp:
            by_print[fp].append(r)
    return sorted((sorted(g) for g in by_print.values() if len(g) > 1), key=lambda g: g[0])


def find(records: Sequence[Mapping[str, Any]], fingerprint: Callable[[str], frozenset[str] | None], *,
         max_repos: int = DEFAULT_MAX_REPOS) -> dict[str, Any]:
    groups = candidate_groups(records)
    checked: dict[str, frozenset[str] | None] = {}
    results = []
    for g in groups:
        if len(checked) + len(g) > max_repos:
            break
        for repo in g:
            checked[repo] = fingerprint(repo)
        identical = split_identical(g, checked)
        unknown = [r for r in g if checked[r] is None]
        results.append({"candidates": g, "identical": identical, "listing_failed": unknown})
    readable = sum(1 for r in records if r.get("loads_meta"))
    copies = sum(len(i) - 1 for res in results for i in res["identical"])
    involved = sum(len(i) for res in results for i in res["identical"])
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": RULE,
        "candidate_groups": len(groups),
        "candidate_groups_checked": len(results),
        "repos_listed": len(checked),
        "listing_failed": sum(1 for v in checked.values() if v is None),
        "groups": results,
        "totals": {
            "readable": readable,
            "identical_groups": sum(len(res["identical"]) for res in results),
            "datasets_in_identical_groups": involved,
            "redundant_copies": copies,
            "redundant_copies_pct": round(100 * copies / readable, 1) if readable else None,
            "cross_owner_groups": sum(1 for res in results for i in res["identical"]
                                      if len({x.split("/")[0].lower() for x in i}) > 1),
        },
    }


def identical_map(dupes: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """repo_id (lowercase) -> the other repo ids with byte-identical data files."""
    out: dict[str, list[str]] = {}
    for res in (dupes or {}).get("groups") or []:
        for group in res.get("identical") or []:
            for r in group:
                out[r.lower()] = [x for x in group if x != r]
    return out


def render_text(res: Mapping[str, Any]) -> str:
    t = res["totals"]
    lines = [(f"Duplicates: {res['candidate_groups_checked']} of {res['candidate_groups']} candidate groups checked "
              f"({res['repos_listed']} datasets listed on the Hub, {res['listing_failed']} listings failed)."),
             (f"  {t['identical_groups']} groups of byte-identical data files, {t['datasets_in_identical_groups']} "
              f"datasets; {t['redundant_copies']} redundant copies ({t['redundant_copies_pct']} % of "
              f"{t['readable']:,} readable); {t['cross_owner_groups']} groups span different owners.")]
    for res_g in res["groups"]:
        for group in res_g["identical"]:
            lines.append("  = " + ", ".join(group))
    lines.append(f"Rule: {res['rule']}.")
    return "\n".join(lines)


def _cmd(args: argparse.Namespace) -> int:
    records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines() if line.strip()]
    with harvest.make_client() as client:
        hub = harvest.Hub(client)
        res = find(records, lambda repo: data_fingerprint(hub, repo), max_repos=args.max_repos)
    Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(render_text(res))
    return 0


def add_parser(sub: Any) -> None:
    p = sub.add_parser("dupes", help="Datasets whose data files have the same hashes as another's (Hub listings).")
    p.add_argument("--records", default="data/census.jsonl")
    p.add_argument("--out", default="data/duplicates.json")
    p.add_argument("--max-repos", type=int, default=DEFAULT_MAX_REPOS, help="cap on Hub listings")
    p.set_defaults(func=_cmd)
