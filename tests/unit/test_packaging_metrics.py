"""Checks on the optional dependencies that metrics need."""

from __future__ import annotations

import tomllib
from pathlib import Path

_PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def _requirements(extra: str) -> str:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    return " ".join(data["project"]["optional-dependencies"][extra])


def test_evaluation_extra_installs_rouge_score() -> None:
    """``evaluate`` loads its ROUGE module only if rouge-score is installed."""
    assert "rouge-score" in _requirements("evaluation")
