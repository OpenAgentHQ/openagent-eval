"""Shared handling of retriever URLs that may contain a password.

A client's message about a bad URL can quote the URL, or the piece of an
unescaped password that was read as a port or host. Errors reach logs and saved
reports, so the ones built here never repeat a URL or a client's message.
"""

from __future__ import annotations

from urllib.parse import SplitResult, urlsplit

from openagent_eval.exceptions.provider import ProviderConnectionError


def split_url(url: str, provider_name: str) -> SplitResult:
    """Split *url*, which may lack a scheme.

    Raises:
        ProviderConnectionError: If the URL can't be parsed, or an unescaped
            character in its credentials ends the host part early.
    """
    try:
        parts = urlsplit(url if "://" in url else f"//{url}")
        parts.port  # noqa: B018 - raises ValueError for a non-numeric port
    except ValueError:
        raise _bad_url_error(provider_name) from None
    # Some clients end the host part at a backslash, which urlsplit doesn't.
    if "\\" in url or "@" in f"{parts.path}{parts.query}{parts.fragment}":
        raise _bad_url_error(provider_name)
    return parts


def hidden_cause_error(exc: Exception, provider_name: str) -> ProviderConnectionError:
    """Build the error for a client failure whose message may hold credentials."""
    return ProviderConnectionError(
        message=(
            f"Failed to connect: {type(exc).__name__}. The details are left out "
            "because the URL contains credentials"
        ),
        provider_name=provider_name,
    )


def _bad_url_error(provider_name: str) -> ProviderConnectionError:
    return ProviderConnectionError(
        message=(
            "The URL could not be parsed. Percent-encode special characters in "
            "its user name and password, such as %40 for @, %2F for / and %5C for \\"
        ),
        provider_name=provider_name,
    )
