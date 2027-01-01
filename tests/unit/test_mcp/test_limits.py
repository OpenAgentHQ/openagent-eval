"""Tests for what the MCP server refuses to run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from openagent_eval.config.models import Config, EmbedderConfig
from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp import limits
from openagent_eval.mcp.limits import (
    load_run_config,
    refusals,
    reports_folder,
    resolve_config_path,
)
from tests.unit.test_mcp.conftest import make_settings, write_agent, write_rag_config

if TYPE_CHECKING:
    from pathlib import Path


def test_config_is_found_or_named(project: Path) -> None:
    expected = (project / "config.yaml").resolve()

    assert resolve_config_path(None, project) == expected
    assert resolve_config_path("config.yaml", project) == expected


def test_config_outside_the_project_is_refused(project: Path) -> None:
    inner = project / "inner"
    inner.mkdir()

    for path in ("../config.yaml", str(project / "config.yaml"), None):
        with pytest.raises(MCPRequestError, match="outside the project"):
            resolve_config_path(path, inner)


def test_missing_config_is_reported(project: Path) -> None:
    with pytest.raises(MCPRequestError, match="not found"):
        resolve_config_path("other.yaml", project)


@pytest.mark.parametrize("value", ["missing.yaml", "."])
def test_broken_env_config_is_named(
    project: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """The project's config.yaml isn't used, so "no config found" misleads."""
    monkeypatch.setenv("OAEVAL_CONFIG", value)

    with pytest.raises(MCPRequestError) as error:
        resolve_config_path(None, project)
    assert f"OAEVAL_CONFIG is set to {value}, which isn't a file" in str(error.value)

    # A named config doesn't depend on the variable.
    assert resolve_config_path("config.yaml", project).is_file()


def test_env_config_outside_the_project_is_named(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inner = project / "inner"
    inner.mkdir()
    monkeypatch.setenv("OAEVAL_CONFIG", str(project / "config.yaml"))

    with pytest.raises(MCPRequestError, match="OAEVAL_CONFIG, is outside the project"):
        resolve_config_path(None, inner)
    with pytest.raises(MCPRequestError) as error:
        resolve_config_path("../config.yaml", inner)
    assert "OAEVAL_CONFIG" not in str(error.value)
    assert resolve_config_path(None, project) == (project / "config.yaml").resolve()


def test_no_config_at_all_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OAEVAL_CONFIG", raising=False)
    monkeypatch.setattr("openagent_eval.mcp.limits.find_config_file", lambda _: None)

    with pytest.raises(MCPRequestError, match="No config file found"):
        resolve_config_path(None, tmp_path)


def test_limit_only_lowers_the_configs_own_limit(project: Path) -> None:
    path = project / "config.yaml"
    assert load_run_config(path, 2).dataset.limit == 2

    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("data.json}", "data.json, limit: 1}"), "utf-8")
    assert load_run_config(path, 2).dataset.limit == 1


@pytest.mark.parametrize(
    ("provider", "items", "allowed"),
    [
        ("openai", 2, True),
        ("openai", 3, False),
        ("openai", None, True),
        ("mock", 3, True),
        ("Ollama", 3, True),
    ],
)
def test_item_limit(
    project: Path, provider: str, items: int | None, allowed: bool
) -> None:
    write_rag_config(project, provider)
    config = load_run_config(project / "config.yaml")

    reasons = refusals(config, items, make_settings(project, max_items=2))

    assert (reasons == []) is allowed


def test_agent_code_needs_permission(project: Path) -> None:
    write_agent(project, "right")
    config = load_run_config(project / "config.yaml")

    assert "--allow-agent-code" in refusals(config, 1, make_settings(project))[0]
    assert refusals(config, 1, make_settings(project, allow_agent_code=True)) == []


def test_agent_runs_are_limited_even_with_a_local_provider(project: Path) -> None:
    # The agent chooses its own model; llm.provider only sets the price.
    write_agent(project, "right")
    path = project / "config.yaml"
    path.write_text(path.read_text("utf-8").replace("openai", "mock"), "utf-8")
    settings = make_settings(project, max_items=2, allow_agent_code=True)

    assert "3 items" in refusals(load_run_config(path), 3, settings)[0]


def test_variants_are_refused(project: Path) -> None:
    path = project / "config.yaml"
    with path.open("a", encoding="utf-8") as stream:
        stream.write("variants: [{name: a}, {name: b}]\n")

    assert "oaeval run" in refusals(load_run_config(path), 1, make_settings(project))[0]


@pytest.mark.parametrize(
    ("overrides", "allowed"),
    [
        ({}, True),
        ({"retriever": {"provider": "chroma"}}, True),
        ({"retriever": {"provider": "http", "settings": {"url": "u"}}}, False),
        (
            {
                "retriever": {
                    "provider": "memory",
                    "embedder": {"provider": "sentence_transformers", "model": "m"},
                }
            },
            True,
        ),
        (
            {
                "retriever": {
                    "provider": "memory",
                    "embedder": {"provider": "hosted", "model": "m"},
                }
            },
            False,
        ),
        ({"llm": {"provider": " Mock ", "model": "m"}}, True),
    ],
)
def test_only_fully_local_runs_have_no_item_limit(
    project: Path, overrides: dict[str, object], allowed: bool
) -> None:
    config = Config.model_validate(
        {
            "dataset": {"path": "data.json"},
            "llm": {"provider": "mock", "model": "m"},
            "retriever": {"provider": "mock"},
            "metrics": {"generation": ["exact_match"]},
            **overrides,
        }
    )

    reasons = refusals(config, 3, make_settings(project, max_items=2))

    assert (reasons == []) is allowed


@pytest.mark.parametrize(
    ("uri", "allowed"),
    [
        ("./data/lancedb", True),
        (r"C:\data\lancedb", True),
        ("s3://bucket/db", False),
        ("db://my-db", False),
        ("", False),
        ("   ", False),
        (None, False),
        (42, False),
    ],
)
def test_lancedb_item_limit(project: Path, uri: object, allowed: bool) -> None:
    config = load_run_config(project / "config.yaml")
    config.retriever.provider = "lancedb"
    config.retriever.settings = {"uri": uri, "table": "docs"}
    settings = make_settings(project, max_items=2)

    assert (refusals(config, 3, settings) == []) is allowed
    assert refusals(config, 2, settings) == []


def test_local_lancedb_still_checks_the_embedder_and_plugins(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_run_config(project / "config.yaml")
    config.retriever.provider = "lancedb"
    config.retriever.settings = {"uri": "./db", "table": "docs"}
    settings = make_settings(project, max_items=2)
    config.retriever.embedder = EmbedderConfig(provider="mock", model="m")
    assert refusals(config, 3, settings) == []

    config.retriever.embedder.provider = "hosted"
    assert "3 items" in refusals(config, 3, settings)[0]

    config.retriever.embedder.provider = "mock"
    monkeypatch.setattr(
        limits,
        "has_plugin",
        lambda group, name: group == "retrievers" and name == "lancedb",
    )
    assert "3 items" in refusals(config, 3, settings)[0]


def test_metrics_that_call_a_hosted_model_are_limited(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = project / "config.yaml"
    path.write_text(path.read_text("utf-8").replace("exact_match", "faithfulness"))
    config, settings = load_run_config(path), make_settings(project, max_items=2)

    monkeypatch.setattr(limits, "is_installed", lambda _name: False)
    assert refusals(config, 3, settings) == []
    monkeypatch.setattr(limits, "is_installed", lambda name: name == "ragas")
    assert "3 items" in refusals(config, 3, settings)[0]


def test_a_plugin_that_replaces_a_local_provider_is_limited(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_run_config(project / "config.yaml")
    monkeypatch.setattr(limits, "has_plugin", lambda _group, name: name == "mock")

    assert "3 items" in refusals(config, 3, make_settings(project, max_items=2))[0]


def test_reports_folder_follows_the_current_config(project: Path) -> None:
    config, text = project / "config.yaml", ""
    settings = make_settings(project, reports_dir=None)
    text = config.read_text("utf-8")

    config.unlink()
    assert reports_folder(settings) == project.resolve() / "reports"
    config.write_text(f"{text}report: {{output_dir: runs}}\n", encoding="utf-8")
    assert reports_folder(settings) == project.resolve() / "runs"
    config.write_text(f"{text}report: {{output_dir: other}}\n", encoding="utf-8")
    assert reports_folder(settings) == project.resolve() / "other"

    config.write_text("not: valid", encoding="utf-8")
    with pytest.raises(MCPRequestError, match="reports folder"):
        reports_folder(settings)


def test_reports_folder_set_by_the_user_is_kept(project: Path) -> None:
    (project / "config.yaml").write_text("not: valid", encoding="utf-8")

    assert reports_folder(make_settings(project)) == project / "reports"
