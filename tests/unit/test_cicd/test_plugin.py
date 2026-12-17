"""Unit tests for CI/CD plugin."""

import pytest

from openagent_eval.cicd.models import (
    CICDConfig,
)
from openagent_eval.cicd.plugin import OAEvalPlugin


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
        assert hasattr(plugin, "pytest_collection_modifyitems")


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


def test_run_evaluation_applies_timeout_without_running_loop(tmp_path, monkeypatch):
    """The timeout also bounds the normal (no running loop) path."""
    import asyncio
    import time
    from types import SimpleNamespace

    config_file = tmp_path / "config.yaml"
    config_file.write_text("")

    class SlowEngine:
        def __init__(self, _config):
            pass

        async def run(self, _items):
            await asyncio.sleep(30)

    monkeypatch.setattr(
        "openagent_eval.config.loader.load_config",
        lambda _path: SimpleNamespace(),
    )
    monkeypatch.setattr("openagent_eval.core.engine.Engine", SlowEngine)
    monkeypatch.setattr(
        "openagent_eval.cli.utils.helpers.load_dataset_for_run", lambda _cfg: []
    )

    start = time.monotonic()
    result = OAEvalPlugin.run_evaluation(config_path=config_file, timeout=1)

    assert time.monotonic() - start < 10
    assert result.passed is False
    assert result.summary["error"] == "Evaluation timed out after 1s"
