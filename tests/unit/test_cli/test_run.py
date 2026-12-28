"""Tests for the oaeval run command."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, get_type_hints
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.commands import _variants, run
from openagent_eval.cli.main import app
from openagent_eval.cli.utils import helpers
from openagent_eval.config.models import Config, DatasetConfig, LLMConfig, MetricsConfig
from openagent_eval.metrics import METRIC_REGISTRY

if TYPE_CHECKING:
    from collections.abc import Callable

runner = CliRunner()


def _make_config() -> Config:
    """Return a minimal valid configuration for run-command tests."""
    return Config(
        dataset=DatasetConfig(path="data/questions.json"),
        llm=LLMConfig(provider="openai", model="gpt-4o"),
        metrics=MetricsConfig(
            retrieval=["context_precision"],
            generation=["faithfulness"],
        ),
    )


@patch("openagent_eval.cli.commands.run.load_config_from_path")
@patch("openagent_eval.cli.commands.run.load_dataset_for_run")
@patch("openagent_eval.cli.commands.run.execute_evaluation")
@patch("openagent_eval.cli.commands.run.ReportManager")
def test_run_loads_config_exactly_once(
    mock_manager_class: MagicMock,
    mock_execute: MagicMock,
    mock_load_dataset: MagicMock,
    mock_load_config: MagicMock,
    tmp_path: Path,
) -> None:
    """Regression test for #41: config must be parsed from disk exactly once.

    The pre-fix implementation loaded the configuration a second time inside the
    Progress context, so this test patches the function ``run.py`` imports and
    asserts it is called only once for a normal (non-dry-run) invocation.
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text("dataset: data/questions.json\n", encoding="utf-8")

    config = _make_config()
    mock_load_config.return_value = config
    mock_load_dataset.return_value = [
        {
            "question": "What is Python?",
            "ground_truth": "A programming language.",
            "context": "Python is a language.",
        }
    ]
    mock_execute.return_value = MagicMock(summary={"score": 1.0})

    mock_manager = MagicMock()
    mock_manager.save_report.return_value = tmp_path / "report.json"
    mock_manager_class.return_value = mock_manager

    result = runner.invoke(app, ["--quiet", "run", str(config_path)])

    assert result.exit_code == 0, result.output
    mock_load_config.assert_called_once_with(Path(config_path))


@pytest.mark.parametrize(
    ("helper", "annotation"),
    [
        (helpers.load_config_from_path, "return"),
        (helpers.apply_output_override, "config"),
        (helpers.load_dataset_for_run, "config"),
        (helpers.execute_evaluation, "config"),
        (run._apply_metrics_override, "config"),
        (run._run_dry_run, "config"),
        (run._show_evaluation_plan, "config"),
    ],
)
def test_config_annotations_resolve_at_runtime(
    helper: Callable[..., object], annotation: str
) -> None:
    """The run helpers' configuration annotations should resolve to the Config class."""
    assert get_type_hints(helper)[annotation] is Config


@pytest.mark.parametrize(
    ("helper", "annotation"),
    [
        (helpers.load_dataset_for_run, "return"),
        (helpers.execute_evaluation, "dataset_items"),
        (_variants.run_variant_comparison, "dataset_items"),
    ],
)
def test_dataset_annotations_resolve_at_runtime(
    helper: Callable[..., object], annotation: str
) -> None:
    """The loader and both evaluation paths should agree on the dataset type."""
    assert get_type_hints(helper)[annotation] == list[dict[str, Any]]


@pytest.mark.parametrize(
    "metrics",
    [
        None,
        {},
        {"retrieval": ["recall_at_k"]},
        {"generation": ["exact_match"]},
        {"performance": ["latency"]},
        {"cost": ["token_count"]},
        {"agent": ["tool_call_correctness"]},
        {"retrieval": [], "generation": [], "performance": [], "cost": [], "agent": []},
    ],
)
@patch("openagent_eval.cli.commands.run.load_config_from_path")
@patch("openagent_eval.cli.commands.run.load_dataset_for_run")
@patch("openagent_eval.cli.commands.run.execute_evaluation")
@patch("openagent_eval.cli.commands.run.ReportManager")
@patch("openagent_eval.cli.commands.run.err_console")
def test_run_checks_each_metric_group_before_execution(
    mock_err_console: MagicMock,
    mock_manager_class: MagicMock,
    mock_execute: MagicMock,
    mock_load_dataset: MagicMock,
    mock_load_config: MagicMock,
    metrics: dict[str, list[str]] | None,
    tmp_path: Path,
) -> None:
    """Check warnings before provider execution and include all five metric groups."""
    config = _make_config()
    config.metrics = MetricsConfig(**(metrics or {}))
    mock_load_config.return_value = config
    mock_load_dataset.return_value = [{"question": "q"}]
    mock_manager_class.return_value.save_report.return_value = tmp_path / "report.json"
    config_path = tmp_path / "config.yaml"
    config_path.write_text("dataset: data/questions.json\n", encoding="utf-8")
    warning_expected = bool(metrics) and not any(metrics.values())

    def execute(*args: object) -> MagicMock:
        if warning_expected:
            mock_err_console.print.assert_called_once()
            assert "No metrics are selected" in mock_err_console.print.call_args.args[0]
        else:
            mock_err_console.print.assert_not_called()
        return MagicMock(summary={})

    mock_execute.side_effect = execute

    result = runner.invoke(app, ["--quiet", "run", str(config_path)])
    assert result.exit_code == 0, result.output
    mock_execute.assert_called_once()


@pytest.mark.parametrize("metrics", ["nope,alsonope", ",", "", " "])
@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
@patch("openagent_eval.cli.commands.run.load_config_from_path")
@patch("openagent_eval.cli.commands.run.load_dataset_for_run")
@patch("openagent_eval.cli.commands.run.execute_evaluation")
def test_run_fails_when_no_metric_is_known(
    mock_execute: MagicMock,
    mock_load_dataset: MagicMock,
    mock_load_config: MagicMock,
    tmp_path: Path,
    extra: list[str],
    metrics: str,
) -> None:
    """A --metrics list without a known name stops before any item is evaluated."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("dataset: data/questions.json\n", encoding="utf-8")
    mock_load_config.return_value = _make_config()

    result = runner.invoke(app, ["run", str(config_path), "--metrics", metrics, *extra])

    assert result.exit_code == 2, result.output
    # The list wraps at the terminal width, so compare it without line breaks.
    listed = result.stderr.split("Valid metrics:")[1].replace("\n", " ")
    assert {name.strip() for name in listed.split(",")} == set(METRIC_REGISTRY)
    mock_load_dataset.assert_not_called()
    mock_execute.assert_not_called()


def test_metrics_override_keeps_known_names(capsys: pytest.CaptureFixture[str]) -> None:
    """One known metric is enough; the unknown ones are still only a warning."""
    config = _make_config()

    run._apply_metrics_override(config, "nope,faithfulness")

    assert config.metrics.generation == ["faithfulness"]
    assert config.metrics.retrieval == []
    assert "nope" in capsys.readouterr().err
