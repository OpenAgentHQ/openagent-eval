"""Tests for dataset factory functions."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from openagent_eval.config.models import DatasetConfig
from openagent_eval.datasets.factory import load_dataset
from openagent_eval.exceptions import DatasetNotFoundError, InvalidDatasetError

if TYPE_CHECKING:
    from pathlib import Path


def _write_json(path: Path, count: int = 5) -> Path:
    data = [{"question": f"Q{i}", "ground_truth": f"A{i}"} for i in range(count)]
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestLoadDatasetFactory:
    """Tests for load_dataset and _get_loader."""

    def test_missing_path_raises_not_found(self, tmp_path: Path) -> None:
        config = DatasetConfig(path=str(tmp_path / "missing.json"))
        with pytest.raises(DatasetNotFoundError):
            load_dataset(config)

    def test_explicit_format_overrides_extension(self, tmp_path: Path) -> None:
        data_path = _write_json(tmp_path / "questions.data", count=2)
        config = DatasetConfig(path=str(data_path), format="json")

        items = load_dataset(config)

        assert len(items) == 2
        assert [item["question"] for item in items] == ["Q0", "Q1"]

    def test_unsupported_explicit_format_raises(self, tmp_path: Path) -> None:
        data_path = _write_json(tmp_path / "questions.json", count=1)
        config = DatasetConfig(path=str(data_path), format="xml")

        with pytest.raises(InvalidDatasetError, match="Unsupported dataset format"):
            load_dataset(config)

    def test_directory_path_without_format_raises(self, tmp_path: Path) -> None:
        config = DatasetConfig(path=str(tmp_path))

        with pytest.raises(InvalidDatasetError, match="is a directory"):
            load_dataset(config)

    def test_unknown_extension_without_format_raises(self, tmp_path: Path) -> None:
        data_path = tmp_path / "questions.txt"
        data_path.write_text("hello", encoding="utf-8")
        config = DatasetConfig(path=str(data_path))

        with pytest.raises(InvalidDatasetError, match="Cannot determine dataset format"):
            load_dataset(config)

    def test_shuffle_is_repeatable(self, tmp_path: Path) -> None:
        data_path = _write_json(tmp_path / "questions.json", count=10)
        config = DatasetConfig(path=str(data_path), shuffle=True)

        first = load_dataset(config)
        second = load_dataset(config)

        assert first == second
        assert [item["question"] for item in first] != [f"Q{i}" for i in range(10)]

    def test_limit_truncates_items(self, tmp_path: Path) -> None:
        data_path = _write_json(tmp_path / "questions.json", count=5)
        config = DatasetConfig(path=str(data_path), limit=2)

        items = load_dataset(config)

        assert len(items) == 2
        assert [item["question"] for item in items] == ["Q0", "Q1"]
