"""Shared document loading for retrievers that index a local corpus."""

from __future__ import annotations

import json
from typing import Any


def load_documents(path: str | None) -> list[dict[str, Any]]:
    """Load documents from a JSON list or JSONL file.

    Args:
        path: File to read. ``None`` or an empty string loads nothing.

    Returns:
        The documents, or an empty list if a JSON file doesn't hold a list.
    """
    if not path:
        return []
    with open(path, encoding="utf-8") as fh:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in fh if line.strip()]
        data = json.load(fh)
    return data if isinstance(data, list) else []


def document_id(raw: dict[str, Any]) -> Any:
    """Return the id of a raw document, with an integer id as a string.

    Corpus files often use numeric ids, but ``Document.id`` is a string. Other
    values are returned unchanged, so ``Document`` still rejects invalid ones.
    """
    value = raw.get("id")
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value
