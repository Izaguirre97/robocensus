#!/usr/bin/env python3
"""Check that RoboCensus' ``features_merge_key`` agrees with lerobot's own merge check, pair by pair.

For every repo id, read ``meta/info.json`` at the revision recorded in ``data/facts.jsonl``
(or ``main``), load it the way lerobot does (``DatasetInfo.from_dict``: shapes become tuples)
and, for every pair, compare

- lerobot: ``lerobot.datasets.feature_utils.features_equal_for_merge(a, b)`` (the features check
  in ``aggregate.py`` ``validate_all_metadata``), with
- RoboCensus: ``features_merge_key(a) == features_merge_key(b)``.

It also checks that the key recomputed now equals the one stored in ``facts.jsonl``. Writes a
JSON report with every disagreement. Needs ``lerobot`` (the version given with
``--lerobot-version`` must be the installed one) and ``httpx``; never writes outside ``--out``.

Pick the repos with ``--sample-from data/facts.jsonl`` (first ``--per-type`` meta-readable
datasets by repo id for each ``--robot-types`` value) or pass a file with ``--repos``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import itertools
import json
import platform
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))  # robocensus, without installing it in the lerobot venv

import httpx

from robocensus.harvest import HUB, REPO_ID, USER_AGENT, features_merge_key, read_jsonl

DEFAULT_TYPES = ("so101_follower", "so100", "aloha", "koch", "unitree_g1_brainco")


def pick_repos(facts: list[dict], robot_types: list[str], per_type: int) -> list[str]:
    repos: list[str] = []
    for robot in robot_types:
        group = sorted(f["repo_id"] for f in facts if f.get("loads_meta") and f.get("robot_type") == robot)
        repos += group[:per_type]
    return repos


def lerobot_features(info: dict) -> tuple[dict, str]:
    """Features as lerobot holds them after loading info.json."""
    from lerobot.datasets.utils import DatasetInfo

    try:
        return DatasetInfo.from_dict(json.loads(json.dumps(info))).features, "DatasetInfo.from_dict"
    except (TypeError, ValueError):
        features = json.loads(json.dumps(info["features"]))
        for ft in features.values():  # what DatasetInfo.__post_init__ does to each feature
            if isinstance(ft.get("shape"), list):
                ft["shape"] = tuple(ft["shape"])
        return features, "shape-to-tuple fallback"


def _relative(arg: str) -> str:
    path = Path(arg)
    if path.is_absolute() and path.resolve().is_relative_to(HERE.parent):
        return str(path.resolve().relative_to(HERE.parent))
    return arg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lerobot-version", required=True, help="expected installed lerobot version")
    parser.add_argument("--facts", type=Path, default=Path("data/facts.jsonl"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repos", type=Path, help="file with one repo id per line")
    source.add_argument("--sample-from", type=Path, help="facts.jsonl to pick repos from")
    parser.add_argument("--robot-types", nargs="+", default=list(DEFAULT_TYPES))
    parser.add_argument("--per-type", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("data/merge_key_parity.json"))
    args = parser.parse_args()

    installed = importlib.metadata.version("lerobot")
    if installed != args.lerobot_version:
        print(f"error: lerobot {installed} installed, {args.lerobot_version} requested", file=sys.stderr)
        return 2
    from lerobot.datasets.feature_utils import features_equal_for_merge

    facts = {f["repo_id"]: f for f in read_jsonl(args.facts)}
    if args.repos:
        repos = [line.strip() for line in args.repos.read_text().splitlines() if line.strip()]
        selection = f"repo ids from {args.repos}"
    else:
        repos = pick_repos(list(read_jsonl(args.sample_from)), args.robot_types, args.per_type)
        selection = (f"first {args.per_type} meta-readable datasets by repo id for each robot_type in "
                     f"{args.robot_types}, from {args.sample_from}")
    repos = [r for r in repos if REPO_ID.match(r) and ".." not in r]

    loaded: dict[str, tuple[dict, str]] = {}
    unreadable: dict[str, str] = {}
    stored_mismatch: list[str] = []
    loaders: dict[str, int] = {}
    with httpx.Client(timeout=40, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for repo in repos:
            revision = (facts.get(repo) or {}).get("revision") or "main"
            response = client.get(f"{HUB}/datasets/{repo}/resolve/{revision}/meta/info.json")
            if response.status_code != 200:
                unreadable[repo] = f"HTTP {response.status_code}"
                continue
            info = json.loads(response.content)
            key = features_merge_key(info["features"])
            stored = (facts.get(repo) or {}).get("features_merge_key")
            if stored is not None and stored != key:
                stored_mismatch.append(repo)
            features, how = lerobot_features(info)
            loaders[how] = loaders.get(how, 0) + 1
            loaded[repo] = (features, key)

    pairs = agree = mergeable = 0
    disagreements = []
    for (a, (fa, ka)), (b, (fb, kb)) in itertools.combinations(sorted(loaded.items()), 2):
        by_lerobot = bool(features_equal_for_merge(fa, fb))
        by_key = ka == kb
        pairs += 1
        agree += by_lerobot == by_key
        mergeable += by_lerobot
        if by_lerobot != by_key:
            disagreements.append({"a": a, "b": b, "lerobot": by_lerobot, "merge_key": by_key})

    report = {
        "lerobot_version": installed,
        "lerobot_function": "lerobot.datasets.feature_utils.features_equal_for_merge",
        "census_function": "robocensus.harvest.features_merge_key",
        "date": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ran_on": {"where": "cloud container (4 vCPU, no GPU), scratch venv with lerobot",
                   "platform": platform.platform(), "python": platform.python_version()},
        "selection": selection,
        "repo_ids": sorted(loaded),
        "unreadable": unreadable,
        "features_loaded_with": loaders,
        "stored_key_mismatches": stored_mismatch,
        "pairs_checked": pairs,
        "pairs_agree": agree,
        "pairs_mergeable_by_lerobot": mergeable,
        "distinct_merge_keys": len({k for _, k in loaded.values()}),
        "disagreements": disagreements,
        "command": shlex.join(["python", *[_relative(a) for a in sys.argv]]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(loaded)} datasets, {pairs} pairs, {agree} agree, {len(disagreements)} disagree -> {args.out}")
    return 0 if not disagreements and not stored_mismatch else 1


if __name__ == "__main__":
    sys.exit(main())
