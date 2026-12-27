"""The init wizard must show how many metrics each preset really has (#538)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from rich.text import Text
from typer.testing import CliRunner

from openagent_eval.cli.commands.init import METRIC_PRESETS
from openagent_eval.cli.main import app

_SPEC = Path(__file__).parents[3] / "docs" / "06_cli_spec.md"


def _shown_counts(text: str) -> dict[str, int]:
    rows = re.findall(r"^\s*\d\. (\w+) \((\d+) metrics\)", text, re.MULTILINE)
    return {name.lower(): int(count) for name, count in rows}


@pytest.fixture
def actual_counts() -> dict[str, int]:
    return {
        name: sum(len(metrics) for metrics in preset.values())
        for name, preset in METRIC_PRESETS.items()
    }


def test_wizard_shows_the_metric_counts(
    tmp_path: Path, actual_counts: dict[str, int]
) -> None:
    result = CliRunner().invoke(
        app,
        ["init", "--config", str(tmp_path / "config.yaml")],
        input="qa.json\n" + "\n" * 10,
    )

    assert result.exit_code == 0, result.output
    plain = Text.from_ansi(result.output).plain
    assert _shown_counts(plain) == actual_counts


def test_cli_spec_shows_the_metric_counts(actual_counts: dict[str, int]) -> None:
    assert _shown_counts(_SPEC.read_text(encoding="utf-8")) == actual_counts
