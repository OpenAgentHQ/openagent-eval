"""Tests for the per-item progress callback."""

from __future__ import annotations

import pytest

from openagent_eval.config.models import Config
from openagent_eval.core.engine import Engine


@pytest.mark.parametrize("parallel", [True, False])
async def test_on_item_done_counts_every_item(parallel: bool) -> None:
    config = Config.model_validate(
        {
            "dataset": {"path": "unused.json"},
            "llm": {"provider": "mock", "model": "m"},
            "retriever": {"provider": "mock"},
            "metrics": {
                "retrieval": [],
                "generation": ["exact_match"],
                "performance": [],
                "cost": [],
            },
            "parallel": parallel,
        }
    )
    seen: list[tuple[int, int]] = []

    await Engine(config).run(
        [{"question": f"q{i}"} for i in range(3)],
        on_item_done=lambda done, total: seen.append((done, total)),
    )

    assert seen == [(1, 3), (2, 3), (3, 3)]
