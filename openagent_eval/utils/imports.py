"""Import an object named in config as ``module:attribute`` or ``file.py:attribute``."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

from openagent_eval.exceptions import ConfigurationError


def import_object(path: str, *, field: str | None = None) -> Any:
    """Import and return the object named by *path*.

    *path* is ``package.module:attribute`` for an installed or importable
    module, or ``path/to/file.py:attribute`` for a file, resolved from the
    current directory. The attribute part may be dotted (``module:Outer.Inner``).

    Raises:
        ConfigurationError: If the path is malformed, the module can't be
            imported, or the attribute doesn't exist.
    """
    module_ref, sep, attr_path = path.rpartition(":")
    if not sep or not module_ref or not attr_path:
        raise ConfigurationError(
            f"{path!r} must look like 'module:attribute' or 'file.py:attribute'",
            field=field,
        )
    obj: Any = (
        _load_file(module_ref, path, field)
        if module_ref.endswith(".py")
        else _load_module(module_ref, path, field)
    )
    for part in attr_path.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError as e:
            raise ConfigurationError(
                f"{module_ref!r} has no attribute {attr_path!r}", field=field
            ) from e
    return obj


def _load_module(module_name: str, path: str, field: str | None) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        raise ConfigurationError(
            f"Cannot import module {module_name!r} for {path}: {e}", field=field
        ) from e


def _load_file(file_ref: str, path: str, field: str | None) -> Any:
    file_path = Path(file_ref).resolve()
    if not file_path.is_file():
        raise ConfigurationError(f"File {file_ref!r} for {path} not found", field=field)
    digest = hashlib.sha256(str(file_path).encode("utf-8")).hexdigest()[:12]
    module_name = f"_oaeval_user_{file_path.stem}_{digest}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ConfigurationError(f"Cannot load {file_ref!r} for {path}", field=field)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        del sys.modules[module_name]
        raise ConfigurationError(
            f"Error while loading {file_ref!r} for {path}: {e}", field=field
        ) from e
    return module
