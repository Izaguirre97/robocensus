"""`robocensus conversion`: how lerobot's own v2.1 -> v3.0 conversion splits merge groups.

lerobot 0.7.1 `scripts/convert_dataset_v21_to_v30.py`, `convert_info` (lines 445-464), adds an `fps`
key to every non-video feature. Datasets recorded natively in v3.0 carry no such key.
`features_equal_for_merge` (`datasets/feature_utils.py:143`) compares whole feature dicts, so lerobot
refuses to merge a converted dataset with a native one, even with the same robot, cameras and fps
(measured with lerobot itself: data/mix-proof.json).

`scan` re-reads `meta/info.json` (pinned revision) of every readable census dataset and keeps three
facts per dataset:
- `m`: a non-video feature carries `fps` (the conversion marker);
- `kc`: the merge key after the official conversion (v2.1 only; other versions keep their key);
- `kn`: the merge key with `fps` removed from non-video features (what lerobot would compare if it
  ignored the per-feature `fps`, which it already checks once per dataset);
- `t` (v2.1 only): the repo has a `v2.1` git tag. The converter downloads `revision="v2.1"`
  (line 512) and fails without it (RevisionNotFoundError, data/conversion-proof.json); then the
  dataset must be downloaded first and converted with `--root`.
`summarize` counts the merges the marker blocks and the partners a v2.1 dataset gains by converting.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from robocensus import harvest

SCHEMA = "robocensus.conversion/v1"
CONVERTIBLE = "v2.1"  # convert_dataset_v21_to_v30 reads v2.1 only (validate_local_dataset_version)
SOURCE = ("lerobot 0.7.1 scripts/convert_dataset_v21_to_v30.py:445-464 (convert_info adds fps to every "
          "non-video feature); datasets/feature_utils.py:143 (features_equal_for_merge compares whole dicts)")


def _is_video(feature: Any) -> bool:
    return isinstance(feature, dict) and feature.get("dtype") == "video"


def has_marker(features: Mapping[str, Any]) -> bool:
    """True if a non-video feature carries `fps`, as lerobot's v2.1 -> v3.0 conversion writes it."""
    return any(isinstance(f, dict) and not _is_video(f) and "fps" in f for f in features.values())


def as_converted(features: Mapping[str, Any], fps: Any) -> dict[str, Any]:
    """`features` as convert_info writes them: `fps` = int(info fps) on every non-video feature."""
    out = json.loads(json.dumps(dict(features)))
    for value in out.values():
        if isinstance(value, dict) and not _is_video(value):
            value["fps"] = int(fps)
    return out


def without_marker(features: Mapping[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(dict(features)))
    for value in out.values():
        if isinstance(value, dict) and not _is_video(value):
            value.pop("fps", None)
    return out


def keys_for(info: Mapping[str, Any]) -> dict[str, Any]:
    """The three facts kept per dataset (see the module docstring)."""
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("info.json has no features")  # noqa: TRY004 - callers catch ValueError
    converted = (as_converted(features, info.get("fps"))
                 if info.get("codebase_version") == CONVERTIBLE and isinstance(info.get("fps"), (int, float))
                 else features)
    return {"m": has_marker(features), "kc": harvest.features_merge_key(converted),
            "kn": harvest.features_merge_key(without_marker(features))}


# --------------------------------------------------------------------------- scan (network)


def has_v21_tag(hub: harvest.Hub, repo: str) -> bool | None:
    """True/False if the repo has (no) `v2.1` tag; None if the Hub did not answer."""
    response = hub.request("GET", f"{harvest.HUB}/api/datasets/{repo}/refs", "api")
    if response is None or response.status_code != 200:
        return None
    try:
        tags = response.json().get("tags") or []
    except ValueError:
        return None
    return any(isinstance(t, dict) and t.get("name") == CONVERTIBLE for t in tags)


def _scan_one(hub: harvest.Hub, record: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    repo = str(record["repo_id"])
    response = hub.resolve(repo, "meta/info.json", record.get("revision") or "main")
    if response is None or response.status_code != 200:
        return repo, None
    try:
        info = json.loads(harvest._body(response).decode("utf-8"))
        row = keys_for(info)
    except (ValueError, UnicodeDecodeError, AttributeError, TypeError):
        return repo, None
    if info.get("codebase_version") == CONVERTIBLE:
        row["t"] = has_v21_tag(hub, repo)
    return repo, row


def scan(hub: harvest.Hub, records: Sequence[Mapping[str, Any]], *, workers: int = harvest.MAX_WORKERS,
         log: Callable[[str], None] = lambda _m: None) -> tuple[dict[str, dict[str, Any]], int]:
    todo = [r for r in records if r.get("loads_meta") and r.get("features_merge_key")]
    rows: dict[str, dict[str, Any]] = {}
    failed = 0
    lock = threading.Lock()
    started = time.monotonic()
    with ThreadPoolExecutor(max(1, min(workers, harvest.MAX_WORKERS))) as pool:
        futures = [pool.submit(_scan_one, hub, r) for r in todo]
        for n, future in enumerate(as_completed(futures), 1):
            repo, row = future.result()
            with lock:
                if row is None:
                    failed += 1
                else:
                    rows[repo] = row
            if n % 500 == 0:
                log(f"conversion: {n}/{len(todo)} in {time.monotonic() - started:.0f}s")
    return dict(sorted(rows.items())), failed


# --------------------------------------------------------------------------- summary (pure)


def _pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 1) if n else None


def _groups(records: Iterable[Mapping[str, Any]]) -> dict[tuple, list[Mapping[str, Any]]]:
    out: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        out[(r.get("robot_type"), r.get("fps"))].append(r)
    return out


def _is_v3(r: Mapping[str, Any]) -> bool:
    v = r.get("codebase_version")
    return isinstance(v, str) and v.startswith("v3")


def summarize(records: Sequence[Mapping[str, Any]], rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Counts over the scanned datasets. Pairs: same robot_type and fps, both codebase v3.x."""
    scanned = [{**r, **rows[r["repo_id"]]} for r in records if r.get("repo_id") in rows]
    v3 = [r for r in scanned if _is_v3(r)]
    v21 = [r for r in scanned if r.get("codebase_version") == CONVERTIBLE]
    pairs_now = pairs_marker_only = 0
    gains: set[str] = set()
    for group in _groups(v3).values():
        for a, b in combinations(group, 2):
            if a["features_merge_key"] == b["features_merge_key"]:
                pairs_now += 1
            elif a["kn"] == b["kn"]:
                pairs_marker_only += 1
        keys = defaultdict(int)
        nokeys = defaultdict(int)
        for r in group:
            keys[r["features_merge_key"]] += 1
            nokeys[r["kn"]] += 1
        gains.update(r["repo_id"] for r in group
                     if keys[r["features_merge_key"]] == 1 and nokeys[r["kn"]] > 1)
    v3_keys = defaultdict(set)
    for r in v3:
        v3_keys[(r.get("robot_type"), r.get("fps"))].add(r["features_merge_key"])
    v21_converted_partner = [r for r in v21 if r["kc"] in v3_keys[(r.get("robot_type"), r.get("fps"))]]
    v21_native_only = [r for r in v21 if r["kc"] not in v3_keys[(r.get("robot_type"), r.get("fps"))]
                       and any(x["kn"] == r["kn"] for x in _groups(v3).get((r.get("robot_type"), r.get("fps")), []))]
    marked = sum(1 for r in v3 if r["m"])
    after: dict[tuple, int] = defaultdict(int)  # every v3.x dataset as it is, every v2.1 one as converted
    for r in v3:
        after[(r.get("robot_type"), r.get("fps"), r["features_merge_key"])] += 1
    for r in v21:
        after[(r.get("robot_type"), r.get("fps"), r["kc"])] += 1
    v21_any_partner = [r for r in v21 if after[(r.get("robot_type"), r.get("fps"), r["kc"])] > 1]
    tagged = sum(1 for r in v21 if r.get("t") is True)
    untagged = sum(1 for r in v21 if r.get("t") is False)
    return {
        "scanned": len(scanned),
        "v3": {"n": len(v3), "with_marker": {"k": marked, "n": len(v3), "pct": _pct(marked, len(v3))}},
        "v3_pairs": {
            "mergeable_now": pairs_now,
            "blocked_only_by_marker": pairs_marker_only,
            "pct_more_if_marker_ignored": _pct(pairs_marker_only, pairs_now),
        },
        "v3_datasets_with_no_partner_that_would_have_one": {
            "k": len(gains), "n": len(v3), "pct": _pct(len(gains), len(v3))},
        "v21": {
            "n": len(v21),
            "partner_after_conversion": {"k": len(v21_converted_partner), "n": len(v21),
                                         "pct": _pct(len(v21_converted_partner), len(v21))},
            "match_only_native_datasets": {"k": len(v21_native_only), "n": len(v21),
                                           "pct": _pct(len(v21_native_only), len(v21))},
            "any_partner_after_converting_all": {"k": len(v21_any_partner), "n": len(v21),
                                                 "pct": _pct(len(v21_any_partner), len(v21))},
            "with_v21_tag": {"k": tagged, "n": tagged + untagged, "pct": _pct(tagged, tagged + untagged)},
        },
        "largest_group": _largest_groups(v3, v21),
    }


def _largest_groups(v3: Sequence[Mapping[str, Any]], v21: Sequence[Mapping[str, Any]],
                    top: int = 5) -> list[dict[str, Any]]:
    """Per robot type: the largest group lerobot would merge now (v3.x) and after converting every v2.1."""
    now: dict[tuple, int] = defaultdict(int)
    after: dict[tuple, int] = defaultdict(int)
    for r in v3:
        key = (r.get("robot_type"), r.get("fps"), r["features_merge_key"])
        now[key] += 1
        after[key] += 1
    for r in v21:
        after[(r.get("robot_type"), r.get("fps"), r["kc"])] += 1
    robots = {k[0] for k in after if k[0]}
    rows = [{"robot_type": robot,
             "now": max((n for k, n in now.items() if k[0] == robot), default=0),
             "after_conversion": max(n for k, n in after.items() if k[0] == robot)} for robot in robots]
    rows.sort(key=lambda x: (-(x["after_conversion"] - x["now"]), x["robot_type"]))
    return rows[:top]


def build(records: Sequence[Mapping[str, Any]], rows: Mapping[str, Mapping[str, Any]], failed: int,
          generated: str | None = None) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "generated_at": generated or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": SOURCE,
        "rule": ("m: a non-video feature has 'fps'; kc: merge key after convert_info (v2.1 only); "
                 "kn: merge key with 'fps' removed from non-video features"),
        "read_failed": failed,
        "totals": summarize(records, rows),
        "rows": dict(rows),
    }


def converted_key_map(conversion: Mapping[str, Any] | None) -> dict[str, str]:
    """repo_id -> merge key after the official conversion, for v2.1 datasets only (used by mix)."""
    return {repo: row["kc"] for repo, row in ((conversion or {}).get("rows") or {}).items()
            if isinstance(row, Mapping) and row.get("kc")}


def render_text(res: Mapping[str, Any]) -> str:
    t = res["totals"]
    p = t["v3_pairs"]
    v21 = t["v21"]
    return "\n".join([
        f"Conversion marker: {t['scanned']:,} readable datasets scanned ({res['read_failed']} reads failed).",
        (f"  v3.x datasets with a per-feature 'fps' (converted from v2.1): {t['v3']['with_marker']['k']:,} "
         f"of {t['v3']['n']:,} ({t['v3']['with_marker']['pct']} %)."),
        (f"  same robot and fps, v3.x pairs: {p['mergeable_now']:,} mergeable now; {p['blocked_only_by_marker']:,} "
         "more differ only by that key."),
        (f"  v3.x datasets with no partner now that would have one if lerobot ignored it: "
         f"{t['v3_datasets_with_no_partner_that_would_have_one']['k']:,}."),
        (f"  v2.1 datasets (lerobot 0.7.1 cannot read them): {v21['n']:,}; with a merge partner after the "
         f"official conversion: {v21['any_partner_after_converting_all']['k']:,} "
         f"({v21['any_partner_after_converting_all']['pct']} %); with a v3.x partner: "
         f"{v21['partner_after_conversion']['k']:,}; matching only natively recorded ones: "
         f"{v21['match_only_native_datasets']['k']:,}; with a v2.1 tag: {v21['with_v21_tag']['k']:,} "
         f"of {v21['with_v21_tag']['n']:,}."),
        *(f"  largest mergeable group, {g['robot_type']}: {g['now']} now -> {g['after_conversion']} after conversion"
          for g in t["largest_group"]),
        f"Source: {res['source']}.",
    ])


def _cmd(args: argparse.Namespace) -> int:
    records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    out = Path(args.out)
    if args.from_existing:
        previous = json.loads(out.read_text(encoding="utf-8"))
        rows, failed = previous["rows"], previous["read_failed"]
    else:
        hub = harvest.Hub(harvest.make_client())
        try:
            rows, failed = scan(hub, records, log=lambda m: print(m, flush=True))
        finally:
            hub.client.close()
    res = build(records, rows, failed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n",
                   encoding="utf-8")
    print(render_text(res))
    return 0


def add_parser(sub: Any) -> None:
    p = sub.add_parser("conversion", help="How lerobot's v2.1 -> v3.0 conversion splits merge groups.",
                       description=__doc__.split("\n\n")[0])
    p.add_argument("--records", default="data/facts.jsonl", help="facts with revision and merge key")
    p.add_argument("--out", default="data/conversion.json")
    p.add_argument("--from-existing", action="store_true",
                   help="recount from the rows already in --out (no network)")
    p.set_defaults(func=_cmd)
