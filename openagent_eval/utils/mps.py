"""Keeps models from using the Apple GPU (MPS) at the same time."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

# Concurrent first use of MPS can crash even across separate model instances,
# so embedders and metrics share one lock.
_ENCODE_LOCK = threading.Lock()


def encode_guard(model: Any) -> AbstractContextManager[Any]:
    """Return the shared lock if ``model`` runs on MPS, or a no-op otherwise."""
    device = getattr(getattr(model, "device", None), "type", None)
    return _ENCODE_LOCK if device == "mps" else nullcontext()
