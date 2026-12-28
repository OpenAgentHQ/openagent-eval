"""Tests for oaeval init command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from openagent_eval.cli.main import app
from openagent_eval.metrics import CostEstimateMetric

if TYPE_CHECKING:
    from pathlib import Path

    from typer.testing import CliRunner


@pytest.mark.parametrize(
    ("provider_choice", "model_choice", "provider", "model"),
    [
        (3, 1, "gemini", "gemini-3.5-flash-lite"),
        (3, 2, "gemini", "gemini-3.6-flash"),
        (3, 3, "gemini", "gemini-4-neon"),
        (5, 2, "openrouter", "anthropic/claude-sonnet-4.6"),
    ],
)
def test_init_writes_provider_model_ids(
    runner: CliRunner,
    tmp_path: Path,
    provider_choice: int,
    model_choice: int,
    provider: str,
    model: str,
) -> None:
    config_path = tmp_path / "config.yaml"
    result = runner.invoke(
        app,
        ["init", "--config", str(config_path)],
        input=f"qa.json\n{provider_choice}\n{model_choice}\n\n\n\n",
    )

    assert result.exit_code == 0, result.output
    llm = yaml.safe_load(config_path.read_text(encoding="utf-8"))["llm"]
    assert llm["provider"] == provider
    assert llm["model"] == model
    cost = CostEstimateMetric().evaluate(
        provider=llm["provider"],
        model=llm["model"],
        prompt_tokens=1000,
        completion_tokens=500,
    )
    assert cost.metadata["pricing_found"] is True
    assert cost.metadata["estimated_cost_usd"] > 0


def test_init_creates_config(runner: CliRunner, tmp_path: Path) -> None:
    """init command creates a valid config.yaml file."""
    config_path = tmp_path / "config.yaml"

    result = runner.invoke(
        app, ["init", "--config", str(config_path), "--no-interactive"]
    )

    assert result.exit_code == 0
    assert config_path.exists()
    content = config_path.read_text(encoding="utf-8")
    assert "dataset:" in content
    assert "llm:" in content
    assert "provider:" in content


def test_init_force_overwrite(runner: CliRunner, tmp_path: Path) -> None:
    """init --force overwrites existing file without confirmation."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("existing content", encoding="utf-8")

    result = runner.invoke(
        app, ["init", "--config", str(config_path), "--force", "--no-interactive"]
    )

    assert result.exit_code == 0
    content = config_path.read_text(encoding="utf-8")
    assert "existing content" not in content
    assert "dataset:" in content


def test_init_creates_parent_directories(runner: CliRunner, tmp_path: Path) -> None:
    """init creates parent directories if they don't exist."""
    config_path = tmp_path / "subdir" / "config.yaml"

    result = runner.invoke(
        app, ["init", "--config", str(config_path), "--no-interactive"]
    )

    assert result.exit_code == 0
    assert config_path.exists()


def test_init_aborts_when_file_exists(runner: CliRunner, tmp_path: Path) -> None:
    """init aborts when file exists and user declines overwrite."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("existing", encoding="utf-8")

    # User declines overwrite (n)
    result = runner.invoke(app, ["init", "--config", str(config_path)], input="n\n")

    assert result.exit_code == 0
    content = config_path.read_text(encoding="utf-8")
    assert content == "existing"
