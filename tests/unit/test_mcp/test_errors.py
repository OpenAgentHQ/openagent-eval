"""Tests for the error text that MCP clients see."""

from __future__ import annotations

import pytest

from openagent_eval.datasets.json_loader import JSONDatasetLoader
from openagent_eval.exceptions import DatasetNotFoundError, DatasetValidationError
from openagent_eval.mcp.errors import MAX_ITEM_ERROR_CHARS, describe_error


def test_other_errors_keep_their_message() -> None:
    assert describe_error(OSError("disk")) == "disk"
    missing = DatasetNotFoundError("data.json")
    assert describe_error(missing) == missing.message
    assert describe_error(DatasetValidationError("Empty")) == "Empty"


def test_only_the_first_invalid_items_are_named() -> None:
    errors = [f"Item {i}: bad" for i in range(5)]
    text = describe_error(DatasetValidationError("Failed", validation_errors=errors))
    assert text == "Failed: Item 0: bad; Item 1: bad; Item 2: bad; and 2 more"


def test_a_long_multiline_error_is_shortened_to_one_line() -> None:
    long = "Item 0: 1 validation error\nfield\n  " + "x" * 500
    text = describe_error(DatasetValidationError("Failed", validation_errors=[long]))
    assert text.startswith("Failed: Item 0: 1 validation error field xxx")
    assert text.endswith("x…")
    assert "\n" not in text
    assert len(text) == len("Failed: ") + MAX_ITEM_ERROR_CHARS + 1


def test_the_link_to_pydantics_docs_is_left_out() -> None:
    error = "Item 0: bad\n    For further information visit https://errors.pydantic.dev"
    text = describe_error(DatasetValidationError("Failed", validation_errors=[error]))
    assert text == "Failed: Item 0: bad"


def test_dataset_values_are_left_out(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        '[{"question": "q", "metadata": "secret, input_value=x]", "context": 7}]'
    )
    with pytest.raises(DatasetValidationError) as caught:
        JSONDatasetLoader().load(path)
    text = describe_error(caught.value)
    assert "metadata Input should be a valid dictionary [type=dict_type]" in text
    assert "context Input should be a valid string [type=string_type]" in text
    assert "secret" not in text
    assert "input_value" not in text
