"""Smoke tests: the CLI loads and every command is wired up (no side effects)."""

from typer.testing import CliRunner

from foresight import __version__
from foresight.cli import app

runner = CliRunner()

COMMANDS = [
    "ingest",
    "quality",
    "backtest",
    "train",
    "fan-charts",
    "events",
    "ask",
    "parser-eval",
    "predict-batch",
    "resolve",
    "report",
    "daily",
]


def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in COMMANDS:
        assert command in result.output


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_every_command_has_help():
    for command in COMMANDS:
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0, (command, result.output)
