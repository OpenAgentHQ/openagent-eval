"""Decide which evaluations the server may run."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from openagent_eval.config.discovery import broken_env_config, find_config_file
from openagent_eval.config.loader import load_config
from openagent_eval.core.preflight import has_plugin, is_installed
from openagent_eval.exceptions import OpenAgentEvalError
from openagent_eval.exceptions.mcp import MCPRequestError

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.config.models import Config
    from openagent_eval.mcp.models import ServerSettings

# These run on this machine, so their calls cost nothing.
_LOCAL_LLMS = frozenset({"mock", "ollama"})
_LOCAL_RETRIEVERS = frozenset({"mock", "bm25", "memory", "faiss", "chroma", "chromadb"})
_LOCAL_EMBEDDERS = frozenset({"mock", "sentence_transformers", "sentence-transformers"})
# Metrics that call OpenAI if this package is installed.
_HOSTED_METRICS = {
    "faithfulness": "ragas",
    "answer_relevancy": "ragas",
    "hallucination": "deepeval",
}


def resolve_config_path(config_path: str | None, project_dir: Path) -> Path:
    """Return the config to use, which must be inside the project.

    Raises:
        MCPRequestError: If there is no config, or it is outside the project.
    """
    project = project_dir.resolve()
    if config_path is None:
        found = find_config_file(project)
        if env_config := broken_env_config():
            raise MCPRequestError(
                f"OAEVAL_CONFIG is set to {env_config}, which isn't a file. "
                "Correct or remove the variable and restart the server, or pass "
                "config_path."
            )
        if found is None:
            raise MCPRequestError(
                f"No config file found in {project}. Pass config_path, "
                "or create one with 'oaeval init'."
            )
        path = found.resolve()
        if os.environ.get("OAEVAL_CONFIG") and not path.is_relative_to(project):
            raise MCPRequestError(
                f"Config {path}, set in OAEVAL_CONFIG, is outside the project "
                f"{project}. Correct or remove the variable and restart the "
                "server, or pass config_path."
            )
    else:
        path = (project / config_path).resolve()
    if not path.is_relative_to(project):
        raise MCPRequestError(f"Config {path} is outside the project {project}")
    if not path.is_file():
        raise MCPRequestError(f"Config file not found: {path}")
    return path


def load_run_config(path: Path, limit: int | None = None) -> Config:
    """Load a config, lowering its dataset limit to ``limit`` if that is smaller."""
    config = load_config(path)
    if limit is not None:
        current = config.dataset.limit
        config.dataset.limit = limit if current is None else min(limit, current)
    return config


def refusals(config: Config, items: int | None, settings: ServerSettings) -> list[str]:
    """List why the server's limits don't allow this run; empty if they do.

    ``items`` is None when the dataset's size isn't known yet.
    """
    reasons = []
    if config.variants:
        reasons.append(
            "Configs with 'variants' aren't supported here. Use 'oaeval run'."
        )
    if config.pipeline == "agent" and not settings.allow_agent_code:
        reasons.append(
            "Agent evaluations run Python code named in the config. The user can "
            "allow them by starting the server with --allow-agent-code."
        )
    if items is not None and items > settings.max_items and not _is_local(config):
        reasons.append(
            f"The dataset has {items} items and this server allows "
            f"{settings.max_items} per run. Pass limit={settings.max_items} or "
            "less, or ask the user to raise --max-items."
        )
    return reasons


def _is_local(config: Config) -> bool:
    """Whether everything the run calls is on this machine.

    An agent chooses its own model, so agent runs never count as local.
    """
    if config.pipeline != "rag":
        return False
    llm = config.llm.provider.lower().strip()
    retriever = config.retriever.provider.lower().strip()
    local_retriever = retriever in _LOCAL_RETRIEVERS
    if retriever == "lancedb":
        # Match the folder check in LanceDBRetriever._open_table.
        uri = config.retriever.settings.get("uri")
        local_retriever = (
            isinstance(uri, str) and bool(uri.strip()) and "://" not in uri
        )
    embedder = config.retriever.embedder
    hosted_metric = any(
        name in _HOSTED_METRICS and is_installed(_HOSTED_METRICS[name])
        for name in config.metrics.generation
    )
    return (
        llm in _LOCAL_LLMS
        and not has_plugin("providers", llm)
        and local_retriever
        and not has_plugin("retrievers", retriever)
        and (embedder is None or embedder.provider.lower().strip() in _LOCAL_EMBEDDERS)
        and not hosted_metric
    )


def reports_folder(settings: ServerSettings) -> Path:
    """Where reports are read and saved.

    Unless the user chose a folder, this is ``report.output_dir`` of the config
    found in the project, or ``reports`` if the project has none.

    Raises:
        MCPRequestError: If that config can't be loaded.
    """
    if settings.reports_dir is not None:
        return settings.reports_dir
    project = settings.project_dir.resolve()
    try:
        path = resolve_config_path(None, project)
    except MCPRequestError:
        return project / "reports"
    try:
        return project / load_run_config(path).report.output_dir
    except OpenAgentEvalError as e:
        raise MCPRequestError(
            f"The reports folder is set in {path}, which can't be loaded: {e.message}"
        ) from e


def folder_problem(folder: Path) -> str | None:
    """Why reports can't be saved in ``folder``, without creating it."""
    existing = folder
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if existing.is_dir() and os.access(existing, os.W_OK):
        return None
    return f"Reports can't be saved in {folder}: {existing} isn't a writable folder"
