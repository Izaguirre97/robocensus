"""RoboCensus command line. Each module exposes ``add_parser(sub)``; modules not yet present are skipped.

``robocensus --help`` lists the user commands, grouped by the moment they serve. The commands that build and
publish the census still run, but are listed only by ``robocensus --help-all``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import os
import sys
import textwrap
from collections.abc import Sequence
from typing import Any

from robocensus import __version__

_MODULES = ("harvest", "state", "index", "normalize", "validate", "ask", "mix", "partners", "audit", "site",
            "export_hf", "charts", "agree", "dupes", "conversion", "mcp_server", "check",
            "hubscan", "robot", "diff", "fix", "models", "drift", "fit", "modelquery", "modelcards")

USER_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Before you merge datasets", ("check", "diff", "partners", "fix", "drift")),
    ("Before you fine-tune a checkpoint", ("fit", "models-for", "lineage")),
    ("Find data for your robot", ("robot", "ask", "mix")),
    ("For coding agents", ("mcp",)),
)
MAINTAINER_TITLE = "Maintainer: build and publish the census"
_NAME_WIDTH = 12
_LINE_WIDTH = 100


class _Registry:
    """Passes ``add_parser`` through to argparse and remembers each command's one-line help."""

    def __init__(self, sub: Any) -> None:
        self._sub = sub
        self.helps: dict[str, str] = {}

    def add_parser(self, name: str, **kwargs: Any) -> argparse.ArgumentParser:
        self.helps[name] = kwargs.get("help") or ""
        return self._sub.add_parser(name, **kwargs)


class _HelpAll(argparse.Action):
    """``--help-all``: the usual help plus the maintainer commands."""

    def __init__(self, option_strings: Sequence[str], dest: str = argparse.SUPPRESS,
                 default: Any = argparse.SUPPRESS, help: str | None = None) -> None:
        super().__init__(option_strings, dest=dest, default=default, nargs=0, help=help)
        self.listing = ""

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: Any,
                 option_string: str | None = None) -> None:
        parser.epilog = self.listing
        parser.print_help()
        parser.exit()


def _register(registry: _Registry) -> None:
    for name in _MODULES:
        try:
            module = importlib.import_module(f"robocensus.{name}")
        except ModuleNotFoundError as exc:
            if exc.name == f"robocensus.{name}":
                continue
            raise
        if hasattr(module, "add_parser"):
            module.add_parser(registry)


def _group_text(title: str, names: Sequence[str], helps: dict[str, str]) -> str:
    indent = " " * (2 + _NAME_WIDTH + 2)
    lines = [f"{title}:"]
    for name in names:
        lead = f"  {name:<{_NAME_WIDTH}}  "
        if len(lead) > len(indent):
            lines.append(lead.rstrip())
            lead = indent
        lines.append(textwrap.fill(helps.get(name, ""), width=_LINE_WIDTH, initial_indent=lead,
                                   subsequent_indent=indent))
    return "\n".join(lines)


def maintainer_commands(helps: dict[str, str]) -> list[str]:
    user = {name for _, names in USER_GROUPS for name in names}
    return [name for name in helps if name not in user]


def _listing(prog: str, helps: dict[str, str], *, maintainer: bool) -> str:
    groups = [(title, [n for n in names if n in helps]) for title, names in USER_GROUPS]
    if maintainer:
        groups.append((MAINTAINER_TITLE, maintainer_commands(helps)))
    blocks = [_group_text(title, names, helps) for title, names in groups if names]
    tail = f"Run '{prog} <command> --help' for its options."
    if not maintainer:
        tail += f" '{prog} --help-all' also lists the commands that build and publish the census."
    return "\n\n".join([*blocks, textwrap.fill(tail, width=_LINE_WIDTH)])


def _build(prog: str = "robocensus") -> tuple[argparse.ArgumentParser, dict[str, str]]:
    parser = argparse.ArgumentParser(
        prog=prog, usage="%(prog)s [-h] [--help-all] [--version] <command> ...",
        description="RoboCensus: the open census of robot data and models on Hugging Face.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    help_all = parser.add_argument("--help-all", action=_HelpAll,
                                   help="also list the commands that build and publish the census")
    parser.add_argument("--version", action="version", version=f"{prog} {__version__}")
    registry = _Registry(parser.add_subparsers(dest="command", required=True, metavar="<command>", prog=prog,
                                               help=argparse.SUPPRESS))
    _register(registry)
    parser.epilog = _listing(prog, registry.helps, maintainer=False)
    help_all.listing = _listing(prog, registry.helps, maintainer=True)
    return parser, registry.helps


def build_parser() -> argparse.ArgumentParser:
    return _build()[0]


def registered_commands() -> list[str]:
    return list(_build()[1])


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except BrokenPipeError:
        # Output piped into a reader that stopped early (`| head`): not an error.
        # Point stdout at devnull so the flush at exit does not raise again.
        with contextlib.suppress(OSError, ValueError, io.UnsupportedOperation):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
