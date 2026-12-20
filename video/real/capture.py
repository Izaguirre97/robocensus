#!/usr/bin/env python3
"""Capture real terminal runs with util-linux `script` (bytes + timing), for replay in xterm.js.

    python3 video/real/capture.py            every shot
    python3 video/real/capture.py diff help  only these shots

Each shot runs once as a warm-up (output thrown away, so uv does not sync on camera), then once
under `script -q -E never --log-out raw/<name>-<n>.log --log-timing raw/<name>-<n>.timing`.
The raw files land in video/out/real/raw/ and are the only input of record_terminal.js.

The public commands run in the exported clone (/home/user/robocensus), read only. The validate shot
writes records.jsonl and census.jsonl, so it runs in a scratch copy of that clone, never in a
committed tree. UV_NATIVE_TLS is unset for the runs: it only makes uv print a deprecation warning
on this server, and every command here is --offline or local.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent.parent
RAW = ATLAS / "video" / "out" / "real" / "raw"
CLONE = Path("/home/user/robocensus")
# scratch copy for the one shot that writes files (records.jsonl, census.jsonl); override with RC_COPY
COPY = Path(os.environ.get("RC_COPY", str(Path(tempfile.gettempdir()) / "robocensus-validate-copy")))

# terminal size per shot: "large" = 24 px font, 100 columns; "dense" = 20 px, 120 columns, for the long outputs
PROFILES = {"large": (100, 28), "dense": (120, 34)}

DEMO = "Whyynnot/stack_block_tower_3_sft_20261213_215139"

# name -> (where, [commands]). The first four are the Part 3 commands of docs/demo-runbook.md, verbatim.
TERMINAL_SHOTS: dict[str, tuple[str, str, list[str]]] = {
    "diff": ("clone", "large", [f"uv run robocensus diff {DEMO} cagataydev/so101-tic-tac-toe --offline"]),
    "fix-plan": ("clone", "large", [f"uv run robocensus fix plan {DEMO} --offline"]),
    "fit-smolvla": ("clone", "dense", [f"uv run robocensus fit --policy smolvla {DEMO} --offline"]),
    "fit-pi05": ("clone", "dense", ["uv run robocensus fit --policy pi05 235210zx/nero_grab4 --offline"]),
    "help": ("clone", "dense", ["uv run robocensus --help"]),
    "validate": ("copy", "large", [
        "uv run robocensus normalize import-answers --overwrite",
        "uv run robocensus index --llm agent",
    ]),
}


def _env(cols: int, rows: int) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "UV_NATIVE_TLS"}
    env.update({"TERM": "xterm-256color", "COLUMNS": str(cols), "LINES": str(rows)})
    return env


def _make_copy() -> Path:
    """Fresh copy of the clone without .git/.venv, so the validate shot cannot touch a committed file."""
    if COPY.exists():
        shutil.rmtree(COPY)
    COPY.mkdir(parents=True)
    skip = {".git", ".venv", ".pytest_cache", ".ruff_cache"}
    with tempfile.TemporaryFile() as buf:
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for item in sorted(CLONE.iterdir()):
                if item.name not in skip:
                    tar.add(item, arcname=item.name)
        buf.seek(0)
        with tarfile.open(fileobj=buf, mode="r") as tar:
            tar.extractall(COPY, filter="data")
    return COPY


def _capture(name: str, n: int, cmd: str, cwd: Path, cols: int, rows: int) -> dict[str, str]:
    env = _env(cols, rows)
    subprocess.run(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=False)  # warm-up
    log, timing = RAW / f"{name}-{n}.log", RAW / f"{name}-{n}.timing"
    inner = f"stty cols {cols} rows {rows}; exec {cmd}"
    subprocess.run(["script", "-q", "-E", "never", "--log-out", str(log), "--log-timing", str(timing),
                    "-c", inner], cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   check=True)
    return {"cmd": cmd, "log": log.name, "timing": timing.name}


def _clean_clone() -> None:
    """Runs may leave ignored caches only; fail loudly if the clone shows any change."""
    out = subprocess.run(["git", "-C", str(CLONE), "status", "--short"], capture_output=True, text=True,
                         check=True).stdout
    if out.strip():
        sys.exit(f"capture: {CLONE} is not clean after the runs:\n{out}")


def main(argv: list[str]) -> int:
    names = argv or list(TERMINAL_SHOTS)
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names:
        where, profile, cmds = TERMINAL_SHOTS[name]
        cols, rows = PROFILES[profile]
        cwd = _make_copy() if where == "copy" else CLONE
        segs = [_capture(name, i + 1, cmd, cwd, cols, rows) for i, cmd in enumerate(cmds)]
        manifest[name] = {"where": where, "profile": profile, "cols": cols, "rows": rows, "segments": segs}
        print(f"captured {name}: " + " ; ".join(shlex.quote(s["cmd"]) for s in segs))
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    _clean_clone()
    if COPY.exists():
        shutil.rmtree(COPY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
