"""Choosing which Hugging Face split to load."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from openagent_eval.config.models import DatasetConfig
from openagent_eval.datasets.factory import load_dataset
from openagent_eval.exceptions import InvalidDatasetError

if TYPE_CHECKING:
    from pathlib import Path

datasets = pytest.importorskip("datasets")


def _split(*questions: str):
    return datasets.Dataset.from_dict({"question": list(questions)})


@pytest.fixture
def with_splits(tmp_path: Path) -> str:
    path = tmp_path / "with_splits"
    datasets.DatasetDict(
        {"train": _split("from train"), "test": _split("from test")}
    ).save_to_disk(str(path))
    return str(path)


@pytest.fixture
def without_splits(tmp_path: Path) -> str:
    path = tmp_path / "without_splits"
    _split("only rows").save_to_disk(str(path))
    return str(path)


def _questions(path: str, split: str | None = None) -> list[str]:
    config = DatasetConfig(path=path, format="hf", split=split)
    return [item["question"] for item in load_dataset(config)]


@pytest.mark.parametrize(
    ("split", "expected"), [(None, "from train"), ("test", "from test")]
)
def test_local_splits(with_splits: str, split: str | None, expected: str) -> None:
    assert _questions(with_splits, split) == [expected]


def test_local_missing_split(with_splits: str) -> None:
    with pytest.raises(InvalidDatasetError) as exc_info:
        _questions(with_splits, "validation")

    message = str(exc_info.value)
    assert "'validation'" in message
    assert "train, test" in message
    assert "dataset.split" in message


def test_local_default_split_missing(tmp_path: Path) -> None:
    path = tmp_path / "test_only"
    datasets.DatasetDict({"test": _split("q")}).save_to_disk(str(path))

    with pytest.raises(InvalidDatasetError, match=r"'train'.*test.*dataset\.split"):
        _questions(str(path))


def test_local_without_splits_loads(without_splits: str) -> None:
    assert _questions(without_splits) == ["only rows"]


@pytest.mark.parametrize("split", ["train", "test"])
def test_local_without_splits_rejects_a_split(without_splits: str, split: str) -> None:
    with pytest.raises(InvalidDatasetError, match="has no splits"):
        _questions(without_splits, split)


@pytest.mark.parametrize(("split", "expected"), [(None, "train"), ("test", "test")])
def test_hub_split(split: str | None, expected: str) -> None:
    with patch.object(datasets, "load_dataset", return_value=_split("q")) as load:
        _questions("org/test-qa", split)

    load.assert_called_once_with("org/test-qa", split=expected)


@pytest.mark.parametrize(
    "library_message",
    [
        "Unknown split \"dev\". Should be one of ['test'].",
        "Bad split: dev. Available splits: ['test']",
    ],
)
def test_hub_missing_split(library_message: str) -> None:
    error = ValueError(library_message)
    with (
        patch.object(datasets, "load_dataset", side_effect=error),
        pytest.raises(InvalidDatasetError) as exc_info,
    ):
        _questions("org/test-qa", "dev")

    message = str(exc_info.value)
    assert library_message in message
    assert "dataset.split" in message


def test_hub_other_failure_has_no_split_hint() -> None:
    error = ConnectionError("Couldn't reach the Hub")
    with (
        patch.object(datasets, "load_dataset", side_effect=error),
        pytest.raises(InvalidDatasetError) as exc_info,
    ):
        _questions("org/test-qa", "dev")

    assert "Couldn't reach the Hub" in str(exc_info.value)
    assert "dataset.split" not in str(exc_info.value)


@pytest.mark.parametrize("fmt", [None, "json"])
def test_split_needs_hf_format(tmp_path: Path, fmt: str | None) -> None:
    path = tmp_path / "data.json"
    path.write_text('[{"question": "q"}]', encoding="utf-8")

    with pytest.raises(InvalidDatasetError, match=r"dataset\.split.*hf"):
        load_dataset(DatasetConfig(path=str(path), format=fmt, split="test"))
