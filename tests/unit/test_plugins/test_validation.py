"""Tests for load-time plugin validation (#359)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from openagent_eval.exceptions import PluginLoadError, PluginValidationError
from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.plugins import PLUGIN_API_VERSION, PluginManager
from openagent_eval.plugins.discovery import discover_plugins
from openagent_eval.plugins.loader import PluginLoader
from openagent_eval.plugins.validation import (
    PLUGIN_BASE_CLASSES,
    expected_base_class,
    validate_plugin_class,
)
from openagent_eval.providers.llm.mock import MockLLMProvider

ENTRY_POINTS = "openagent_eval.plugins.discovery.importlib.metadata.entry_points"


class GoodMetric(BaseMetric):
    name = "good"
    description = "A valid metric"

    def evaluate(self, **kwargs: Any) -> MetricResult:
        return MetricResult(score=1.0, reason="ok")


class NotAMetric:
    name = "impostor"
    description = "Has the attributes but not the base class"

    def evaluate(self, **kwargs: Any) -> float:
        return 1.0


class HalfMetric(BaseMetric):
    name = "half"
    description = "Forgets to implement evaluate"


class NamelessMetric(BaseMetric):
    def evaluate(self, **kwargs: Any) -> MetricResult:
        return MetricResult(score=1.0, reason="ok")


class FutureMetric(GoodMetric):
    plugin_api_version = PLUGIN_API_VERSION + 1


class _ExplodingMeta(type(BaseMetric)):  # type: ignore[misc]
    @property
    def description(self) -> str:
        raise RuntimeError("lazy description failed")


class ExplodingMetric(BaseMetric, metaclass=_ExplodingMeta):
    """Runs its own code, which raises, when the checks read ``description``."""

    name = "exploding"

    def evaluate(self, **kwargs: Any) -> MetricResult:
        return MetricResult(score=1.0, reason="ok")


def _entry_point(name: str, loaded: Any) -> MagicMock:
    ep = MagicMock()
    ep.name = name
    ep.value = f"third_party:{name}"
    ep.load.return_value = loaded
    return ep


class TestValidatePluginClass:
    def test_valid_plugins_pass(self) -> None:
        assert validate_plugin_class("metrics", "good", GoodMetric) is GoodMetric
        assert validate_plugin_class("providers", "mock", MockLLMProvider) is (
            MockLLMProvider
        )

    def test_class_with_the_wrong_base_is_rejected(self) -> None:
        with pytest.raises(PluginValidationError) as err:
            validate_plugin_class("metrics", "impostor", NotAMetric)

        message = str(err.value)
        assert "'impostor'" in message
        assert "must subclass openagent_eval.metrics.base.BaseMetric" in message
        assert "Make NotAMetric inherit from BaseMetric" in message
        assert err.value.group == "metrics"
        assert err.value.plugin_name == "impostor"
        assert err.value.target.endswith(":NotAMetric")

    def test_non_class_is_rejected(self) -> None:
        def factory() -> BaseMetric:
            return GoodMetric()

        with pytest.raises(PluginValidationError, match="is a function, not a class"):
            validate_plugin_class("metrics", "factory", factory)

    def test_unimplemented_abstract_methods_are_named(self) -> None:
        with pytest.raises(PluginValidationError, match="doesn't implement evaluate"):
            validate_plugin_class("metrics", "half", HalfMetric)

    def test_missing_name_and_description(self) -> None:
        with pytest.raises(PluginValidationError, match="name, description"):
            validate_plugin_class("metrics", "nameless", NamelessMetric)

    def test_missing_attributes_can_be_allowed(self) -> None:
        assert (
            validate_plugin_class(
                "metrics", "nameless", NamelessMetric, require_attributes=False
            )
            is NamelessMetric
        )

    def test_newer_plugin_api_is_rejected(self) -> None:
        with pytest.raises(PluginValidationError, match="Upgrade openagent-eval"):
            validate_plugin_class("metrics", "future", FutureMetric)

    @pytest.mark.parametrize("version", [0, -1, "1", 1.0, True])
    def test_invalid_plugin_api_version(self, version: Any) -> None:
        cls = type("OddMetric", (GoodMetric,), {"plugin_api_version": version})

        with pytest.raises(PluginValidationError, match="positive integer"):
            validate_plugin_class("metrics", "odd", cls)

    def test_current_plugin_api_version_is_accepted(self) -> None:
        cls = type(
            "CurrentMetric", (GoodMetric,), {"plugin_api_version": PLUGIN_API_VERSION}
        )

        assert validate_plugin_class("metrics", "current", cls) is cls

    def test_unknown_group(self) -> None:
        with pytest.raises(PluginValidationError, match="Unknown plugin group"):
            validate_plugin_class("widgets", "x", GoodMetric)

    def test_every_group_resolves_to_an_abstract_base(self) -> None:
        for group in PLUGIN_BASE_CLASSES:
            assert expected_base_class(group).__abstractmethods__

    def test_is_a_plugin_load_error(self) -> None:
        assert issubclass(PluginValidationError, PluginLoadError)


class TestDiscoveryValidation:
    @patch(ENTRY_POINTS)
    def test_invalid_plugin_is_skipped_with_reason(
        self, entry_points: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        entry_points.return_value = {
            "openagent_eval.metrics": [
                _entry_point("good", GoodMetric),
                _entry_point("impostor", NotAMetric),
            ]
        }
        from loguru import logger

        handler = logger.add(caplog.handler, format="{message}")
        try:
            plugins = discover_plugins("metrics")
        finally:
            logger.remove(handler)

        assert plugins == {"good": GoodMetric}
        assert "Skipping plugin impostor" in caplog.text
        assert "must subclass" in caplog.text

    @patch(ENTRY_POINTS)
    def test_strict_mode_raises(self, entry_points: MagicMock) -> None:
        entry_points.return_value = {
            "openagent_eval.metrics": [_entry_point("half", HalfMetric)]
        }

        with pytest.raises(PluginValidationError, match="doesn't implement evaluate"):
            discover_plugins("metrics", strict=True)

    @patch(ENTRY_POINTS)
    def test_strict_mode_raises_import_errors(self, entry_points: MagicMock) -> None:
        broken = _entry_point("broken", None)
        broken.load.side_effect = ImportError("No module named 'third_party'")
        entry_points.return_value = {"openagent_eval.metrics": [broken]}

        with pytest.raises(PluginLoadError, match="Cannot import plugin 'broken'"):
            discover_plugins("metrics", strict=True)

    @patch(ENTRY_POINTS)
    def test_error_raised_during_validation_skips_only_that_plugin(
        self, entry_points: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        entry_points.return_value = {
            "openagent_eval.metrics": [
                _entry_point("exploding", ExplodingMetric),
                _entry_point("good", GoodMetric),
            ]
        }
        from loguru import logger

        handler = logger.add(caplog.handler, format="{message}")
        try:
            plugins = discover_plugins("metrics")
        finally:
            logger.remove(handler)

        assert plugins == {"good": GoodMetric}
        assert "Skipping plugin exploding" in caplog.text
        assert "lazy description failed" in caplog.text

    @patch(ENTRY_POINTS)
    def test_strict_mode_raises_errors_from_validation(
        self, entry_points: MagicMock
    ) -> None:
        entry_points.return_value = {
            "openagent_eval.metrics": [
                _entry_point("good", GoodMetric),
                _entry_point("exploding", ExplodingMetric),
            ]
        }

        with pytest.raises(
            PluginLoadError, match="Cannot validate plugin 'exploding'"
        ) as err:
            discover_plugins("metrics", strict=True)

        assert not isinstance(err.value, PluginValidationError)
        assert isinstance(err.value.original_error, RuntimeError)
        assert err.value.plugin_name == "exploding"


class TestLoaderAndManagerValidation:
    def test_loader_refuses_to_register_an_invalid_class(self) -> None:
        registry = MagicMock()
        loader = PluginLoader(registry)

        count = loader._register_plugins(
            "metrics", {"good": GoodMetric, "impostor": NotAMetric}
        )

        assert count == 1
        registry.register_metric.assert_called_once_with("good", GoodMetric)

    @patch(ENTRY_POINTS)
    def test_manager_strict_initialize_raises(self, entry_points: MagicMock) -> None:
        entry_points.return_value = {
            "openagent_eval.metrics": [_entry_point("impostor", NotAMetric)]
        }
        manager = PluginManager(MagicMock())

        with pytest.raises(PluginValidationError):
            manager.initialize(strict=True)
        assert not manager.is_initialized()

    @patch(ENTRY_POINTS)
    def test_manager_default_initialize_skips_invalid(
        self, entry_points: MagicMock
    ) -> None:
        entry_points.return_value = {
            "openagent_eval.metrics": [
                _entry_point("good", GoodMetric),
                _entry_point("impostor", NotAMetric),
            ]
        }
        registry = MagicMock()
        counts = PluginManager(registry).initialize()

        assert counts["metrics"] == 1
        registry.register_metric.assert_called_once_with("good", GoodMetric)
