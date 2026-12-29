"""Shared check for API keys, so that a bad one never reaches an HTTP client.

HTTP clients quote the whole header, key included, when it contains a character
they can't send. Those errors reach logs and saved reports.
"""

from __future__ import annotations

from openagent_eval.exceptions.provider import ProviderConnectionError


def clean_api_key(key: str | None, provider_name: str) -> str | None:
    """Return *key* without the space around it, or None if nothing is left.

    Raises:
        ProviderConnectionError: If the key contains a character that can't be
            sent. The message never includes the key.
    """
    key = (key or "").strip()
    if not all("!" <= character <= "~" for character in key):
        raise ProviderConnectionError(
            message=(
                "The API key contains a space, a line break or another character "
                "that can't be sent. Check for a mistake made when copying it"
            ),
            provider_name=provider_name,
        )
    return key or None
