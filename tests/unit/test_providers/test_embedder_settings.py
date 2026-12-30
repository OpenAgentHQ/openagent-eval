"""Tests that unknown embedder settings are reported instead of silently ignored."""

from __future__ import annotations

import logging

from openagent_eval.config.models import EmbedderConfig
from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.factory import get_embedder


class TestGetEmbedderSettings:
    def test_unknown_setting_is_reported_and_dropped(self, caplog):
        config = EmbedderConfig(
            provider="mock", settings={"model_name": "BAAI/bge-small-en-v1.5"}
        )
        with caplog.at_level(logging.WARNING):
            embedder = get_embedder(config)

        messages = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("model_name" in m for m in messages), (
            "no warning for unknown embedder setting 'model_name'"
        )
        assert isinstance(embedder, MockEmbedder)

    def test_known_setting_is_not_reported(self, caplog):
        config = EmbedderConfig(provider="mock", settings={"dimension": 8})
        with caplog.at_level(logging.WARNING):
            embedder = get_embedder(config)

        assert not [r for r in caplog.records if r.levelno == logging.WARNING]
        assert embedder.dimension == 8
