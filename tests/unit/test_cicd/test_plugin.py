"""Unit tests for CI/CD plugin."""

import pytest

from openagent_eval.cicd.models import (
    CICDConfig,
    EvaluationGate,
    ThresholdConfig,
)
from openagent_eval.cicd.plugin import OAEvalPlugin
from openagent_eval.config.models import MetricsConfig


class TestOAEvalPlugin:
    """Tests for OAEvalPlugin class."""

    def test_plugin_class_exists(self):
        """Test that OAEvalPlugin class exists."""
        assert hasattr(OAEvalPlugin, "run_evaluation")
        assert hasattr(OAEvalPlugin, "run_evaluation_from_config")

    def test_run_evaluation_from_config_missing_path(self):
        """Test run_evaluation_from_config raises error without config_path."""
        config = CICDConfig()
        with pytest.raises(ValueError, match="config_path is required"):
            OAEvalPlugin.run_evaluation_from_config(config)

    def test_run_evaluation_nonexistent_config(self):
        """Test run_evaluation with nonexistent config file."""
        with pytest.raises(FileNotFoundError):
            OAEvalPlugin.run_evaluation(
                config_path="/nonexistent/config.yaml",
                timeout=10,
            )

    def test_parse_thresholds_invalid_format(self):
        """Test parsing invalid threshold format."""
        # This would be tested via the CLI command, but we can test the logic
        # The parsing happens in the test_command function
        pass

    def test_run_evaluation_invalid_threshold_value_preserves_cause(
        self, tmp_path, monkeypatch
    ):
        """Invalid threshold value chains the underlying ValueError (issue #303)."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("")
        monkeypatch.setattr(
            "openagent_eval.config.loader.load_config", lambda _path: object()
        )

        with pytest.raises(ValueError, match="Invalid threshold value") as exc_info:
            OAEvalPlugin.run_evaluation(
                config_path=config_file,
                thresholds=["faithfulness:gte:not_a_number"],
            )

        assert isinstance(exc_info.value.__cause__, ValueError)


class TestPluginMarkers:
    """Tests for pytest plugin markers."""

    def test_plugin_has_markers(self):
        """Test that plugin defines expected markers."""
        # The plugin registers markers via pytest_configure
        # We just verify the module structure is correct
        from openagent_eval.cicd import plugin

        assert hasattr(plugin, "pytest_addoption")
        assert hasattr(plugin, "pytest_configure")
        assert hasattr(plugin, "pytest_collection_finish")


def test_plugin_loads_with_pytest_p_flag(tmp_path):
    """``pytest -p openagent_eval.cicd.plugin`` runs tests without crashing.

    ``pytest_runtest_makereport`` yields, so it must be a hook wrapper; as a
    plain hook its generator became the report and pytest raised
    INTERNALERROR on every test.
    """
    import subprocess
    import sys

    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "openagent_eval.cicd.plugin",
            str(tmp_path / "test_sample.py"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "INTERNALERROR" not in result.stdout + result.stderr
    assert "1 passed" in result.stdout


@pytest.mark.parametrize("running_loop", [False, True])
def test_run_evaluation_cancels_on_timeout(tmp_path, monkeypatch, running_loop):
    """Both execution paths must cancel the evaluation when the timeout expires."""
    import asyncio
    from types import SimpleNamespace

    config_file = tmp_path / "config.yaml"
    config_file.write_text("")

    cancelled = False
    events = []

    class SlowEngine:
        def __init__(self, _config):
            pass

        async def run(self, _items):
            nonlocal cancelled
            events.append(asyncio.get_running_loop())
            try:
                await asyncio.sleep(3)
            except asyncio.CancelledError:
                cancelled = True
                raise

        async def aclose(self):
            await asyncio.sleep(0)
            events.append(asyncio.get_running_loop())

    monkeypatch.setattr(
        "openagent_eval.config.loader.load_config",
        lambda _path: SimpleNamespace(metrics=MetricsConfig()),
    )
    monkeypatch.setattr("openagent_eval.core.engine.Engine", SlowEngine)
    monkeypatch.setattr(
        "openagent_eval.cli.utils.helpers.load_dataset_for_run", lambda _cfg: []
    )

    async def inside_loop():
        return OAEvalPlugin.run_evaluation(config_path=config_file, timeout=1)

    if running_loop:
        result = asyncio.run(inside_loop())
    else:
        result = OAEvalPlugin.run_evaluation(config_path=config_file, timeout=1)

    assert cancelled
    assert len(events) == 2 and events[0] is events[1]
    assert result.passed is False
    assert result.summary["error"] == "Evaluation timed out after 1s"


def test_run_evaluation_closes_retriever(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from openagent_eval.providers.retrievers.mock import MockRetriever

    config = tmp_path / "config.yaml"
    data = tmp_path / "data.json"
    data.write_text('[{"question":"q","ground_truth":"a"}]')
    config.write_text(
        f"dataset: {{path: '{data.as_posix()}'}}\n"
        "llm: {provider: mock, model: mock}\n"
        "retriever: {provider: mock}\n"
        "metrics: {generation: [exact_match], retrieval: []}\n"
    )
    close = AsyncMock()
    monkeypatch.setattr(MockRetriever, "close", close, raising=False)
    result = OAEvalPlugin.run_evaluation(config_path=config)
    assert result.passed, result.summary
    close.assert_awaited_once_with()


@pytest.mark.parametrize("running_loop", [False, True])
def test_retriever_may_start_a_loop_in_its_constructor(
    tmp_path, monkeypatch, running_loop
):
    import asyncio

    from openagent_eval.providers.retrievers.mock import MockRetriever

    class LoopStartingRetriever(MockRetriever):
        def __init__(self):
            super().__init__()
            asyncio.run(asyncio.sleep(0))

    config = tmp_path / "config.yaml"
    data = tmp_path / "data.json"
    data.write_text('[{"question":"q","ground_truth":"a"}]')
    config.write_text(
        f"dataset: {{path: '{data.as_posix()}'}}\n"
        "llm: {provider: mock, model: mock}\n"
        "retriever: {provider: mock}\n"
        "metrics: {generation: [exact_match], retrieval: []}\n"
    )
    monkeypatch.setattr(
        "openagent_eval.core.engine.get_retriever", lambda _: LoopStartingRetriever()
    )

    async def inside_loop():
        return OAEvalPlugin.run_evaluation(config_path=config)

    if running_loop:
        result = asyncio.run(inside_loop())
    else:
        result = OAEvalPlugin.run_evaluation(config_path=config)
    assert result.passed, result.summary


@pytest.fixture
def evaluation_config(tmp_path, monkeypatch):
    from types import SimpleNamespace

    config_file = tmp_path / "config.yaml"
    config_file.write_text("")

    class StubEngine:
        def __init__(self, _config):
            pass

        async def run(self, _items):
            return SimpleNamespace(summary=summary)

        async def aclose(self):
            pass

    summary = {"metrics_summary": {"faithfulness": 0.4}}
    monkeypatch.setattr(
        "openagent_eval.config.loader.load_config",
        lambda _path: SimpleNamespace(metrics=MetricsConfig()),
    )
    monkeypatch.setattr("openagent_eval.core.engine.Engine", StubEngine)
    monkeypatch.setattr(
        "openagent_eval.cli.utils.helpers.load_dataset_for_run", lambda _cfg: []
    )
    return CICDConfig(config_path=str(config_file)), summary


@pytest.mark.parametrize(("fail_on_error", "passed"), [(True, False), (False, True)])
def test_failed_items_respect_error_policy(evaluation_config, fail_on_error, passed):
    config, summary = evaluation_config
    config.fail_on_error = fail_on_error
    summary["failed_evaluations"] = 1
    result = OAEvalPlugin.run_evaluation_from_config(config)
    assert result.passed is passed
    assert result.summary["metrics_summary"]["failed_evaluations"] == 1


@pytest.mark.parametrize(("behavior", "passed"), [("fail", False), ("warn", True)])
def test_run_evaluation_from_config_preserves_gates(
    evaluation_config, behavior, passed
):
    config, _ = evaluation_config
    gate = EvaluationGate(
        name="quality",
        behavior=behavior,
        thresholds=[ThresholdConfig(metric="faithfulness", value=0.8)],
    )
    config.gates.append(gate)
    result = OAEvalPlugin.run_evaluation_from_config(config)
    assert result.passed is passed
    assert result.summary["failed_gates"] == 1
    assert result.gate_results[0].gate_name == "quality"
