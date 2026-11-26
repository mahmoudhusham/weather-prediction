"""Smoke tests: the CLI loads and every command is wired up."""

import pytest
from typer.testing import CliRunner

from foresight import __version__
from foresight.cli import app

runner = CliRunner()

COMMANDS = ["train", "ask", "predict-batch", "resolve", "report"]


def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in [*COMMANDS, "ingest", "quality", "backtest"]:
        assert command in result.output


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_stub_commands_run(command):
    args = [command, "Will it rain in London tomorrow?"] if command == "ask" else [command]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "not implemented yet" in result.output
