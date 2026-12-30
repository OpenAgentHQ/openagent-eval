"""Checks on the package metadata declared in ``pyproject.toml``."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

_PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def _extras() -> dict[str, list[str]]:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    extras: dict[str, list[str]] = data["project"]["optional-dependencies"]
    return extras


def test_elasticsearch_extra_installs_the_async_client() -> None:
    """AsyncElasticsearch needs aiohttp, which only the async extra installs."""
    assert any(r.startswith("elasticsearch[async]") for r in _extras()["elasticsearch"])


def test_elasticsearch_extra_works_with_version_8_servers() -> None:
    """Elasticsearch 8 servers reject the version 9 client."""
    (requirement,) = map(Requirement, _extras()["elasticsearch"])

    assert requirement.specifier.contains("8.19.3")
    assert not requirement.specifier.contains("9.0.0")


def test_project_declares_maintainers() -> None:
    """The PEP 621 key is case-sensitive; a capitalized key is ignored."""
    project = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert project.get("maintainers")
