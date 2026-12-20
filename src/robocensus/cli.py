"""RoboCensus command line. Each module exposes ``add_parser(sub)``; modules not yet present are skipped."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

from robocensus import __version__

_MODULES = ("harvest", "state", "index", "normalize", "validate", "ask", "mix", "partners", "audit", "site",
            "export_hf", "charts", "agree", "dupes", "conversion", "mcp_server", "check",
            "hubscan", "robot", "diff", "fix", "models", "drift", "fit", "modelquery")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robocensus", description="RoboCensus: the open census of robot data and models on Hugging Face.")
    parser.add_argument("--version", action="version", version=f"robocensus {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in _MODULES:
        try:
            module = importlib.import_module(f"robocensus.{name}")
        except ModuleNotFoundError as exc:
            if exc.name == f"robocensus.{name}":
                continue
            raise
        if hasattr(module, "add_parser"):
            module.add_parser(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
