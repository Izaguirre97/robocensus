"""Top-level help: the user commands, grouped by the moment they serve; maintainer commands only in --help-all."""

from __future__ import annotations

import re

import pytest

from robocensus import cli

USER = {"check", "diff", "partners", "fix", "drift", "fit", "models-for", "lineage", "robot", "ask", "mix", "mcp"}
MAINTAINER = {"harvest", "state", "index", "normalize", "audit", "site", "export-hf", "charts", "agree", "dupes",
              "conversion", "hub", "models", "modelcards"}


def _listed(text: str) -> set[str]:
    return {m.group(1) for m in re.finditer(r"^  ([a-z][a-z0-9-]*)\s{2,}", text, flags=re.MULTILINE)}


def _help(capsys, *argv: str) -> str:
    with pytest.raises(SystemExit) as exc:
        cli.main(list(argv))
    assert exc.value.code == 0
    return capsys.readouterr().out


def test_every_registered_command_is_either_a_user_or_a_maintainer_command():
    assert set(cli.registered_commands()) == USER | MAINTAINER


def test_help_lists_only_the_user_commands_grouped_by_moment(capsys):
    out = _help(capsys, "--help")
    assert _listed(out) == USER
    for title in ("Before you merge datasets", "Before you fine-tune a checkpoint", "Find data for your robot"):
        assert title in out
    assert out.index("Before you merge datasets") < out.index("  check ") < out.index("Before you fine-tune")
    assert "--help-all" in out


def test_help_all_also_lists_the_maintainer_commands(capsys):
    out = _help(capsys, "--help-all")
    assert _listed(out) == USER | MAINTAINER
    assert "Maintainer" in out


@pytest.mark.parametrize("command", sorted(MAINTAINER))
def test_hidden_maintainer_commands_still_run(capsys, command):
    out = _help(capsys, command, "--help")
    assert out.startswith("usage:")


def test_a_missing_command_names_the_placeholder(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2
    assert "<command>" in capsys.readouterr().err


def test_a_command_help_names_only_the_program_and_the_command(capsys):
    out = _help(capsys, "diff", "--help")
    assert out.startswith("usage: robocensus diff ")
