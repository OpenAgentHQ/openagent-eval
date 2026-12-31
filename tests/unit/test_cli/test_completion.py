"""Tests for the shell completion scripts."""

from __future__ import annotations

import re

import pytest
import typer
from typer.testing import CliRunner

from openagent_eval.cli.main import app

runner = CliRunner()


def _registered_command_names() -> list[str]:
    """Return the top-level command names registered on the Typer app."""
    click_group = typer.main.get_command(app)
    return sorted(click_group.commands)


def _lists_command(shell: str, script: str, name: str) -> bool:
    """Return True if ``script`` lists ``name`` as a command entry for ``shell``.

    Matches the entry syntax of each script, so a description that merely
    contains the word does not count.
    """
    escaped = re.escape(name)
    if shell == "bash":
        # Bash lists commands as whitespace-separated words in commands="...".
        return (
            re.search(rf'commands="(?:[^"]*\s)?{escaped}(?:\s[^"]*)?"', script)
            is not None
        )
    if shell == "zsh":
        # zsh entries look like 'name:description'.
        return re.search(rf"'{escaped}:", script) is not None
    # fish entries look like: complete ... -a name -d 'description'
    return re.search(rf"-a {escaped} -d ", script) is not None


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_completion_script_lists_every_registered_command(shell):
    """Every registered command is listed as an entry in each completion script."""
    result = runner.invoke(app, ["completion", shell])
    assert result.exit_code == 0

    for name in _registered_command_names():
        assert _lists_command(shell, result.output, name), (
            f"{shell} completion script is missing command {name!r}"
        )


def test_fish_conditions_are_quoted_and_name_their_command():
    """Every fish subcommand condition is quoted and includes its command name."""
    result = runner.invoke(app, ["completion", "fish"])
    assert result.exit_code == 0

    condition_lines = [
        line
        for line in result.output.splitlines()
        if line.startswith("complete ") and "__oaeval_using_command" in line
    ]
    assert condition_lines, "fish script has no subcommand conditions"
    for line in condition_lines:
        assert re.search(r"-n '__oaeval_using_command \S+'", line), line
    assert "-n '__oaeval_using_command run'" in result.output
    assert "-n __oaeval_using_command -a run" not in result.output
