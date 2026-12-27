"""Decide which evaluations the server may run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from openagent_eval.config.discovery import find_config_file
from openagent_eval.config.loader import load_config
from openagent_eval.exceptions.mcp import MCPRequestError

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.config.models import Config
    from openagent_eval.mcp.models import ServerSettings

# Providers that run on this machine, so their calls cost nothing.
_LOCAL_PROVIDERS = frozenset({"mock", "ollama"})


def resolve_config_path(config_path: str | None, project_dir: Path) -> Path:
    """Return the config to use, which must be inside the project.

    Raises:
        MCPRequestError: If there is no config, or it is outside the project.
    """
    project = project_dir.resolve()
    if config_path is None:
        found = find_config_file(project)
        if found is None:
            raise MCPRequestError(
                f"No config file found in {project}. Pass config_path, "
                "or create one with 'oaeval init'."
            )
        path = found.resolve()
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
    local = config.pipeline == "rag" and (
        config.llm.provider.lower() in _LOCAL_PROVIDERS
    )
    if items is not None and items > settings.max_items and not local:
        reasons.append(
            f"The dataset has {items} items and this server allows "
            f"{settings.max_items} per run. Pass limit={settings.max_items} or "
            "less, or ask the user to raise --max-items."
        )
    return reasons
