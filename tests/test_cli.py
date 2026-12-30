"""The installed command and package (CPU only)."""
from __future__ import annotations

import importlib

import pytest

from kernel_judge import cli


def test_every_command_has_a_main():
    for module, _ in cli.COMMANDS.values():
        assert callable(importlib.import_module(f"kernel_judge.{module}").main)


def test_usage_and_unknown_command(capsys):
    assert cli.main([]) == 0 and "serve" in capsys.readouterr().out
    assert cli.main(["no-such-command"]) == 2 and "no-such-command" in capsys.readouterr().err


def test_command_help_names_the_command(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--help"])
    assert e.value.code == 0 and "kernel-judge run" in capsys.readouterr().out
