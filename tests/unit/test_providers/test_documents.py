"""Tests for the document helpers shared by the local retrievers."""

import pytest

from openagent_eval.providers.retrievers._documents import document_id


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"id": 12}, "12"),
        ({"id": 0}, "0"),
        ({"id": "doc-1"}, "doc-1"),
        ({"id": None}, None),
        ({}, None),
        ({"id": True}, True),
        ({"id": 1.5}, 1.5),
    ],
)
def test_document_id_converts_only_integers(raw, expected):
    assert document_id(raw) == expected
    assert type(document_id(raw)) is type(expected)
