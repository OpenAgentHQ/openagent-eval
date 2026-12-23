"""Credentials in a retriever's URL never reach its errors (#460).

The clients' own messages can quote the URL, or a piece of the password that
was read as a port or host. The error text ends up in logs and saved reports.
"""

from __future__ import annotations

import sys
import traceback
from unittest.mock import MagicMock

import pytest

from openagent_eval.exceptions.provider import ProviderConnectionError
from openagent_eval.providers.retrievers.elasticsearch import ElasticsearchRetriever
from openagent_eval.providers.retrievers.weaviate import WeaviateRetriever

#: Passwords with an unescaped character that ends the host part of the URL.
_UNESCAPED = [
    "http://user:FAKE/SECRET@localhost:9200",
    "http://user:123/SECRET@localhost:9200",
    "http://user:FAKE#SECRET@localhost:9200",
    "https://user:FAKE?SECRET@localhost:9200",
    r"http://user:123\SECRET@localhost:9200",
]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand in for the elasticsearch and weaviate packages."""
    module = MagicMock()
    for name in ("elasticsearch", "weaviate"):
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("ELASTICSEARCH_HOSTS", "ELASTICSEARCH_API_KEY", "WEAVIATE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WEAVIATE_API_KEY", "key")
    return module


def _assert_hidden(error: ProviderConnectionError) -> None:
    shown = (
        f"{error} {error.original_error} {''.join(traceback.format_exception(error))}"
    )
    assert "FAKE" not in shown
    assert "SECRET" not in shown


@pytest.mark.parametrize("url", _UNESCAPED)
def test_elasticsearch_unescaped_password(client: MagicMock, url: str) -> None:
    with pytest.raises(ProviderConnectionError, match="Percent-encode") as caught:
        ElasticsearchRetriever(index="docs", hosts=["http://ok:9200", url])

    _assert_hidden(caught.value)
    client.AsyncElasticsearch.assert_not_called()


def test_elasticsearch_password_with_a_comma_in_the_environment(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ELASTICSEARCH_HOSTS", "http://user:FAKE,SECRET@localhost:9200")

    with pytest.raises(ProviderConnectionError, match="Percent-encode") as caught:
        ElasticsearchRetriever(index="docs")

    _assert_hidden(caught.value)


def test_elasticsearch_client_message_is_hidden(client: MagicMock) -> None:
    url = "http://user:FAKE-SECRET@local host:9200"
    client.AsyncElasticsearch.side_effect = ValueError(f"Could not parse URL {url!r}")

    with pytest.raises(ProviderConnectionError, match="ValueError") as caught:
        ElasticsearchRetriever(index="docs", hosts=url)

    _assert_hidden(caught.value)


def test_elasticsearch_client_message_is_kept_without_credentials(
    client: MagicMock,
) -> None:
    client.AsyncElasticsearch.side_effect = ValueError("URL must include a 'scheme'")

    with pytest.raises(ProviderConnectionError, match="must include a 'scheme'"):
        ElasticsearchRetriever(index="docs", hosts="localhost")


@pytest.mark.parametrize("url", _UNESCAPED)
def test_weaviate_unescaped_password(client: MagicMock, url: str) -> None:
    with pytest.raises(ProviderConnectionError, match="Percent-encode") as caught:
        WeaviateRetriever(collection="Docs", url=url)

    _assert_hidden(caught.value)
    client.connect_to_local.assert_not_called()
    client.connect_to_weaviate_cloud.assert_not_called()


def test_weaviate_client_message_is_hidden(client: MagicMock) -> None:
    # A variable, since the traceback quotes the line that raises.
    url = "https://user:FAKE-SECRET@host"
    client.connect_to_weaviate_cloud.side_effect = ValueError("Invalid port: 'FAKE'")

    with pytest.raises(ProviderConnectionError, match="ValueError") as caught:
        WeaviateRetriever(collection="Docs", url=url)

    _assert_hidden(caught.value)


def test_weaviate_still_asks_for_a_missing_key(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WEAVIATE_API_KEY")

    with pytest.raises(ProviderConnectionError, match="requires an api_key"):
        WeaviateRetriever(collection="Docs", url="https://user:FAKE-SECRET@host")
