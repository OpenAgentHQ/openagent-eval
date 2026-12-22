"""Load-time checks for third-party plugins.

A plugin registered through an entry point is checked before it is
registered or used, so a malformed or incompatible plugin fails with a
clear message at load time instead of deep inside an evaluation run.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, TypedDict

from loguru import logger

from openagent_eval.exceptions import PluginValidationError

#: Plugin API version this release supports. A plugin may declare the
#: version it was written for as a ``plugin_api_version`` class attribute;
#: plugins that don't declare one are treated as version 1.
PLUGIN_API_VERSION = 1

#: The base class each plugin group must subclass, as ``module:Class``.
PLUGIN_BASE_CLASSES: dict[str, str] = {
    "metrics": "openagent_eval.metrics.base:BaseMetric",
    "providers": "openagent_eval.providers.base.llm:LLMProvider",
    "retrievers": "openagent_eval.providers.base.retriever:Retriever",
    "dataset_loaders": "openagent_eval.datasets.base:BaseDatasetLoader",
    "report_generators": "openagent_eval.reports.base:ReportGenerator",
}


class _Context(TypedDict):
    """Fields every validation error carries about the plugin."""

    group: str
    plugin_name: str
    target: str


#: Class attributes every plugin must define.
REQUIRED_ATTRIBUTES = ("name", "description")


def expected_base_class(group_name: str) -> type[Any]:
    """Return the base class plugins in *group_name* must subclass.

    Raises:
        PluginValidationError: If the group is unknown.
    """
    target = PLUGIN_BASE_CLASSES.get(group_name)
    if target is None:
        raise PluginValidationError(
            f"Unknown plugin group {group_name!r}. Known groups: "
            f"{', '.join(sorted(PLUGIN_BASE_CLASSES))}.",
            group=group_name,
        )
    module_name, class_name = target.split(":")
    base: type[Any] = getattr(importlib.import_module(module_name), class_name)
    return base


def _describe(obj: Any) -> str:
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None) or type(obj).__name__
    return f"{module}:{qualname}" if module else str(qualname)


def validate_plugin_class(
    group_name: str,
    plugin_name: str,
    plugin_class: Any,
    *,
    require_attributes: bool = True,
) -> type[Any]:
    """Check that *plugin_class* is a usable plugin for *group_name*.

    The plugin must be a class, subclass the group's base class, implement
    every abstract method, define ``name`` and ``description``, and not
    require a newer plugin API than this release supports.

    Args:
        group_name: The plugin group, such as ``metrics``.
        plugin_name: The entry point name.
        plugin_class: The object the entry point resolved to.
        require_attributes: When false, a missing ``name`` or
            ``description`` is only logged at debug level instead of
            failing the check.

    Returns:
        The validated class.

    Raises:
        PluginValidationError: With a message that says what to fix.
    """
    base = expected_base_class(group_name)
    target = _describe(plugin_class)
    context: _Context = {
        "group": group_name,
        "plugin_name": plugin_name,
        "target": target,
    }

    if not inspect.isclass(plugin_class):
        raise PluginValidationError(
            f"Plugin {plugin_name!r} ({target}) is a {type(plugin_class).__name__}, "
            f"not a class. Point the entry point at a subclass of {base.__name__}.",
            **context,
        )
    if not issubclass(plugin_class, base):
        raise PluginValidationError(
            f"Plugin {plugin_name!r} ({target}) must subclass "
            f"{base.__module__}.{base.__name__}. Make {plugin_class.__name__} "
            f"inherit from {base.__name__}.",
            **context,
        )
    _check_abstract_methods(plugin_name, plugin_class, base, context)
    _check_required_attributes(
        plugin_name, plugin_class, context, required=require_attributes
    )
    _check_api_version(plugin_name, plugin_class, context)
    return plugin_class


def _check_abstract_methods(
    plugin_name: str, plugin_class: type[Any], base: type[Any], context: _Context
) -> None:
    missing = sorted(getattr(plugin_class, "__abstractmethods__", ()))
    if missing:
        raise PluginValidationError(
            f"Plugin {plugin_name!r} ({context['target']}) doesn't implement "
            f"{', '.join(missing)} from {base.__name__}, so it can't be created.",
            **context,
        )


def _check_required_attributes(
    plugin_name: str,
    plugin_class: type[Any],
    context: _Context,
    *,
    required: bool,
) -> None:
    missing = [attr for attr in REQUIRED_ATTRIBUTES if not hasattr(plugin_class, attr)]
    if not missing:
        return
    message = (
        f"Plugin {plugin_name!r} ({context['target']}) is missing required "
        f"class attribute(s): {', '.join(missing)}."
    )
    if not required:
        logger.debug(message)
        return
    raise PluginValidationError(message, **context)


def _check_api_version(
    plugin_name: str, plugin_class: type[Any], context: _Context
) -> None:
    version = getattr(plugin_class, "plugin_api_version", PLUGIN_API_VERSION)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise PluginValidationError(
            f"Plugin {plugin_name!r} ({context['target']}) has an invalid "
            f"plugin_api_version {version!r}; it must be a positive integer.",
            **context,
        )
    if version > PLUGIN_API_VERSION:
        raise PluginValidationError(
            f"Plugin {plugin_name!r} ({context['target']}) needs plugin API "
            f"version {version}, but this openagent-eval supports version "
            f"{PLUGIN_API_VERSION}. Upgrade openagent-eval to use it.",
            **context,
        )
