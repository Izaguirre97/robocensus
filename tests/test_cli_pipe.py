"""`robocensus <cmd> | head` must not print a traceback or fail when the reader stops early."""

from __future__ import annotations

import argparse

from robocensus import cli


def _parser_whose_command_hits_a_closed_pipe() -> argparse.ArgumentParser:
    def func(_args: argparse.Namespace) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    parser = argparse.ArgumentParser()
    parser.set_defaults(func=func)
    return parser


def test_closed_pipe_exits_zero_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_parser", _parser_whose_command_hits_a_closed_pipe)
    assert cli.main([]) == 0
    assert "Traceback" not in capsys.readouterr().err
