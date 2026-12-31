"""Configuration snapshots for persisted and displayed reports."""

from typing import Any


def report_config(config: dict[str, Any]) -> dict[str, Any]:
    """Copy only reportable configuration, including nested variant overrides.

    Settings are arbitrary plugin input and may contain headers, connection
    strings or credentials under any key. Keep only the numeric retrieval depth.
    """
    snapshot: dict[str, Any] = {}
    for key, value in config.items():
        if key in {"api_key", "cache_url", "base_url"}:
            continue
        if key == "settings":
            k = value.get("k") if isinstance(value, dict) else None
            snapshot[key] = {"k": k} if isinstance(k, int) else {}
        elif isinstance(value, dict):
            snapshot[key] = report_config(value)
        elif isinstance(value, list):
            snapshot[key] = [
                report_config(v) if isinstance(v, dict) else v for v in value
            ]
        else:
            snapshot[key] = value
    return snapshot
