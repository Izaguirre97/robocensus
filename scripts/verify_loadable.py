#!/usr/bin/env python3
"""Check that LeRobot datasets really load with the installed lerobot, and write loadable.json.

For each repo id: open ``LeRobotDatasetMetadata(repo_id)``, then read one frame, first with
``StreamingLeRobotDataset(repo_id, episodes=[0])`` and, if that fails, with
``LeRobotDataset(repo_id, episodes=[0])`` (downloads episode 0 only). Each dataset runs in its own
subprocess with a timeout, so one hang or crash does not sink the run. Signatures checked in
lerobot 0.7.1: see docs/lerobot-0.7.1-notes.md section 6.

Needs ``lerobot[dataset]``; meant for GitHub Actions (verify-mix workflow), not small machines.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HARD_CAP = 40
MAX_ERROR_CHARS = 600


def _short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]


def _describe(item: dict) -> dict:
    out = {}
    for key, value in item.items():
        shape = getattr(value, "shape", None)
        out[key] = list(shape) if shape is not None else type(value).__name__
    return out


def check_one(repo_id: str) -> dict:
    """Runs inside the child process. Returns a result dict; never raises."""
    res: dict = {"repo_id": repo_id, "ok": False, "meta_ok": False, "frame_ok": False, "method": None}
    try:
        from lerobot.datasets import LeRobotDatasetMetadata
    except Exception as exc:  # noqa: BLE001 - report any import failure
        res["error"] = f"import lerobot failed: {_short(exc)}"
        return res
    try:
        meta = LeRobotDatasetMetadata(repo_id)
        # meta.info is a DatasetInfo dataclass in 0.7.1 (io_utils.py:125, utils.py:202); use properties.
        res.update(
            meta_ok=True,
            codebase_version=str(meta.info.codebase_version),
            robot_type=meta.robot_type,
            fps=meta.fps,
            total_episodes=meta.total_episodes,
            feature_keys=sorted(meta.features),
        )
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"metadata: {_short(exc)}"
        return res

    errors = []
    try:
        from lerobot.datasets import StreamingLeRobotDataset

        ds = StreamingLeRobotDataset(repo_id, episodes=[0], shuffle=False)
        item = next(iter(ds))
        res.update(frame_ok=True, method="streaming", frame=_describe(item))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"streaming: {_short(exc)}")
    if not res["frame_ok"]:
        try:
            from lerobot.datasets import LeRobotDataset

            ds = LeRobotDataset(repo_id, episodes=[0])
            item = ds[0]
            res.update(frame_ok=True, method="episode0_download", frame=_describe(item))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"episode0_download: {_short(exc)}")
    res["ok"] = res["meta_ok"] and res["frame_ok"]
    res["error"] = None if res["ok"] else " | ".join(errors)
    if res["ok"] and errors:
        res["note"] = errors[0]
    return res


def run_child(repo_id: str, timeout: float) -> dict:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--one", repo_id],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"repo_id": repo_id, "ok": False, "error": f"timeout after {timeout:.0f} s",
                "seconds": round(time.monotonic() - t0, 1)}
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if lines:
        res = json.loads(lines[-1])
    else:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        res = {"repo_id": repo_id, "ok": False,
               "error": f"child exited {proc.returncode}: {' / '.join(tail)}"[:MAX_ERROR_CHARS]}
    res["seconds"] = round(time.monotonic() - t0, 1)
    return res


def read_repo_ids(args: argparse.Namespace) -> list[str]:
    ids: list[str] = []
    if args.repo_ids:
        ids += [x for x in args.repo_ids.replace(",", " ").split() if x]
    if args.repo_ids_file:
        for line in Path(args.repo_ids_file).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                ids.append(line)
    seen: dict[str, None] = {}
    for x in ids:
        seen.setdefault(x, None)
    return list(seen)[: min(args.max, HARD_CAP)]


def lerobot_version() -> str:
    try:
        from importlib.metadata import version

        return version("lerobot")
    except Exception:  # noqa: BLE001
        return "not installed"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo-ids", default="", help="comma or space separated repo ids")
    p.add_argument("--repo-ids-file", default=None, help="file with one repo id per line ('#' comments)")
    p.add_argument("--max", type=int, default=15, help=f"max datasets (hard cap {HARD_CAP})")
    p.add_argument("--timeout", type=float, default=240.0, help="seconds per dataset")
    p.add_argument("--budget", type=float, default=900.0, help="total seconds; the rest is skipped")
    p.add_argument("--out", default="loadable.json")
    p.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.one:
        print(json.dumps(check_one(args.one)))
        return 0

    repo_ids = read_repo_ids(args)
    if not repo_ids:
        p.error("no repo ids given")
    start = time.monotonic()
    results = []
    for repo_id in repo_ids:
        left = args.budget - (time.monotonic() - start)
        if left < 30:
            results.append({"repo_id": repo_id, "ok": False, "error": "skipped: time budget used up"})
            continue
        res = run_child(repo_id, min(args.timeout, left))
        results.append(res)
        print(f"{'PASS' if res['ok'] else 'FAIL'} {repo_id} ({res.get('seconds')} s) {res.get('error') or ''}",
              file=sys.stderr)
    now = dt.datetime.now(dt.UTC)
    report = {
        "lerobot_version": lerobot_version(),
        "date": now.date().isoformat(),
        "generated_at": now.isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "checked": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['passed']}/{report['checked']} loadable -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
