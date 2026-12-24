"""Checks on the optional dependencies declared in ``pyproject.toml``."""

from __future__ import annotations

import tomllib
from pathlib import Path

_PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def _extras() -> dict[str, list[str]]:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    extras: dict[str, list[str]] = data["project"]["optional-dependencies"]
    return extras


def test_elasticsearch_extra_installs_the_async_client() -> None:
    """AsyncElasticsearch needs aiohttp, which only the async extra installs."""
    assert any(r.startswith("elasticsearch[async]") for r in _extras()["elasticsearch"])
