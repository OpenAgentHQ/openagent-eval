"""Plugin discovery via Python entry points.

This module handles the discovery of plugins using Python's entry point mechanism.
It discovers plugins for metrics, providers, retrievers, dataset loaders, and
report generators.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any

from loguru import logger

from openagent_eval.exceptions import PluginLoadError, PluginValidationError
from openagent_eval.plugins.validation import validate_plugin_class

# Entry point group names for each plugin type
ENTRY_POINT_GROUPS = {
    "metrics": "openagent_eval.metrics",
    "providers": "openagent_eval.providers",
    "retrievers": "openagent_eval.retrievers",
    "dataset_loaders": "openagent_eval.dataset_loaders",
    "report_generators": "openagent_eval.report_generators",
}


def discover_plugins(group_name: str, *, strict: bool = False) -> dict[str, type[Any]]:
    """Discover and validate plugins for a specific entry point group.

    Each plugin is checked with ``validate_plugin_class`` before it is
    returned. A plugin that can't be imported or fails a check is logged with
    the reason and left out, or raises when *strict* is true.

    Args:
        group_name: The entry point group name (e.g., "metrics", "providers").
        strict: Raise instead of skipping a plugin that fails to load or
            validate.

    Returns:
        Dictionary mapping plugin names to their classes.

    Raises:
        PluginLoadError: In strict mode, if a plugin can't be imported or
            raises an error while it is being validated.
        PluginValidationError: In strict mode, if a plugin fails validation.
    """
    entry_point_group = ENTRY_POINT_GROUPS.get(group_name)
    if not entry_point_group:
        logger.warning(f"Unknown plugin group: {group_name}")
        return {}

    plugins: dict[str, type[Any]] = {}
    for ep in _entry_points(entry_point_group):
        try:
            plugins[ep.name] = _load_entry_point(group_name, ep)
            logger.debug(f"Discovered plugin: {ep.name} ({ep.value})")
        except PluginLoadError as exc:
            if strict:
                raise
            logger.error(f"Skipping plugin {ep.name}: {exc}")
    return plugins


def _entry_points(entry_point_group: str) -> list[Any]:
    try:
        eps = importlib.metadata.entry_points()
    except Exception as e:  # broken package metadata must not stop the CLI
        logger.error(f"Failed to read entry points for {entry_point_group}: {e}")
        return []
    if hasattr(eps, "select"):
        return list(eps.select(group=entry_point_group))
    return list(eps.get(entry_point_group, []))


def _load_entry_point(group_name: str, ep: Any) -> type[Any]:
    try:
        plugin_class = ep.load()
    except Exception as exc:
        raise PluginLoadError(
            f"Cannot import plugin {ep.name!r} from {ep.value}: {exc}",
            plugin_name=ep.name,
            original_error=exc,
        ) from exc
    try:
        return validate_plugin_class(group_name, ep.name, plugin_class)
    except PluginValidationError:
        raise
    except Exception as exc:  # untrusted class code ran during the checks
        raise PluginLoadError(
            f"Cannot validate plugin {ep.name!r} ({ep.value}): {exc}",
            plugin_name=ep.name,
            original_error=exc,
        ) from exc


def discover_all_plugins(*, strict: bool = False) -> dict[str, dict[str, type[Any]]]:
    """Discover all plugins across all groups.

    Args:
        strict: Raise instead of skipping a plugin that fails to load or
            validate.

    Returns:
        Dictionary mapping group names to their discovered plugins.

    Raises:
        PluginLoadError: In strict mode, if a plugin can't be imported or
            raises an error while it is being validated.
        PluginValidationError: In strict mode, if a plugin fails validation.
    """
    all_plugins: dict[str, dict[str, type[Any]]] = {}

    for group_name in ENTRY_POINT_GROUPS:
        plugins = discover_plugins(group_name, strict=strict)
        if plugins:
            all_plugins[group_name] = plugins
            logger.info(f"Discovered {len(plugins)} {group_name} plugins")

    return all_plugins


def get_plugin_info() -> dict[str, list[str]]:
    """Get information about available plugins.

    Returns:
        Dictionary mapping group names to lists of plugin names.
    """
    plugin_info: dict[str, list[str]] = {}

    for group_name in ENTRY_POINT_GROUPS:
        plugins = discover_plugins(group_name)
        plugin_info[group_name] = list(plugins.keys())

    return plugin_info
