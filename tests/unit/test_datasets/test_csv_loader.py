"""Tests for CSV dataset loader."""

from __future__ import annotations

import csv
import threading
from typing import TYPE_CHECKING

import pytest

from openagent_eval.datasets.csv_loader import (
    CSVDatasetLoader,
    _long_fields_allowed,
)
from openagent_eval.exceptions import (
    DatasetNotFoundError,
    DatasetValidationError,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestCSVDatasetLoader:
    """Tests for CSVDatasetLoader."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.loader = CSVDatasetLoader()

    def _write_csv(self, path: Path, rows: list[dict[str, str]]) -> None:
        """Helper to write CSV file."""
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_load_valid_csv(self, tmp_path: Path) -> None:
        """Test loading a valid CSV dataset."""
        rows = [
            {
                "question": "What is Python?",
                "ground_truth": "A language.",
                "context": "Some context.",
            },
            {
                "question": "What is RAG?",
                "ground_truth": "Retrieval-Augmented Generation.",
                "context": "RAG info.",
            },
        ]
        csv_path = tmp_path / "test.csv"
        self._write_csv(csv_path, rows)

        dataset = self.loader.load(csv_path)

        assert dataset.size == 2
        assert dataset.name == "test"
        assert dataset[0].question == "What is Python?"
        assert dataset[0].ground_truth == "A language."
        assert dataset[0].context == "Some context."
        assert dataset[1].question == "What is RAG?"

    def test_load_context_arrays(self, tmp_path: Path) -> None:
        path = tmp_path / "contexts.csv"
        row = {
            "question": "Q",
            "contexts": '["A, B"]',
            "ground_truth_contexts": '["A", "B"]',
        }
        self._write_csv(path, [row, dict(row, contexts="", ground_truth_contexts="")])
        first, second = self.loader.load(path).items
        assert first.contexts == ["A, B"]
        assert first.ground_truth_contexts == ["A", "B"]
        assert second.contexts == second.ground_truth_contexts == []

    def test_load_minimal_csv(self, tmp_path: Path) -> None:
        """Test loading CSV with only question column."""
        rows = [{"question": "Q1"}, {"question": "Q2"}]
        csv_path = tmp_path / "minimal.csv"
        self._write_csv(csv_path, rows)

        dataset = self.loader.load(csv_path)

        assert dataset.size == 2
        assert dataset[0].question == "Q1"
        assert dataset[0].ground_truth is None

    def test_load_trace_columns(self, tmp_path: Path) -> None:
        path = tmp_path / "traces.csv"
        row = {
            "question": "Search?",
            "expected_tool_calls": '[{"name":"search","arguments":{"id":1}}]',
            "actual_tool_calls": "[]",
        }
        self._write_csv(path, [row, dict(row, actual_tool_calls="")])
        recorded, missing = self.loader.load(path).items
        assert recorded.expected_tool_calls == [
            {"name": "search", "arguments": {"id": 1}}
        ]
        assert recorded.to_dict()["actual_tool_calls"] == []
        assert "actual_tool_calls" not in missing.to_dict()

    def test_load_file_not_found(self, tmp_path: Path) -> None:
        """Test loading a non-existent file."""
        csv_path = tmp_path / "nonexistent.csv"

        with pytest.raises(DatasetNotFoundError):
            self.loader.load(csv_path)

    def test_load_missing_question_column(self, tmp_path: Path) -> None:
        """Test loading CSV without question column."""
        rows = [{"ground_truth": "A1"}, {"ground_truth": "A2"}]
        csv_path = tmp_path / "no_question.csv"
        self._write_csv(csv_path, rows)

        with pytest.raises(DatasetValidationError):
            self.loader.load(csv_path)

    def test_load_empty_csv(self, tmp_path: Path) -> None:
        """Test loading an empty CSV file."""
        csv_path = tmp_path / "empty.csv"
        csv_path.write_text("", encoding="utf-8")

        with pytest.raises(DatasetValidationError):
            self.loader.load(csv_path)

    def test_load_with_metadata_json(self, tmp_path: Path) -> None:
        """Test loading CSV with JSON metadata."""
        rows = [
            {"question": "Q1", "metadata": '{"id": 1, "source": "docs"}'},
        ]
        csv_path = tmp_path / "metadata.csv"
        self._write_csv(csv_path, rows)

        dataset = self.loader.load(csv_path)

        assert dataset.size == 1
        assert dataset[0].metadata == {"id": 1, "source": "docs"}

    def test_load_with_invalid_metadata(self, tmp_path: Path) -> None:
        """Test loading CSV with invalid JSON metadata."""
        rows = [
            {"question": "Q1", "metadata": "not json"},
        ]
        csv_path = tmp_path / "bad_meta.csv"
        self._write_csv(csv_path, rows)

        dataset = self.loader.load(csv_path)

        # Invalid metadata should be stored as raw string
        assert dataset.size == 1
        assert dataset[0].metadata == {"raw": "not json"}

    def test_validate_valid_data(self) -> None:
        """Test validate with valid data."""
        data = [{"question": "Q1"}, {"question": "Q2"}]
        assert self.loader.validate(data) is True

    def test_validate_not_list(self) -> None:
        """Test validate with non-list data."""
        with pytest.raises(DatasetValidationError):
            self.loader.validate("not a list")

    def test_validate_empty_list(self) -> None:
        """Test validate with empty list."""
        with pytest.raises(DatasetValidationError):
            self.loader.validate([])

    def test_dataset_metadata(self, tmp_path: Path) -> None:
        """Test that dataset metadata is set correctly."""
        rows = [{"question": "Q1"}]
        csv_path = tmp_path / "meta.csv"
        self._write_csv(csv_path, rows)

        dataset = self.loader.load(csv_path)

        assert dataset.metadata["format"] == "csv"
        assert dataset.metadata["source"] == str(csv_path)


def test_field_longer_than_the_csv_default_limit(tmp_path: Path) -> None:
    """Long contexts load, and the process-wide csv limit is left unchanged."""
    limit = csv.field_size_limit()
    context = "x" * (limit + 1)
    path = tmp_path / "long.csv"
    path.write_text(f"question,context\nWhat?,{context}\n", encoding="utf-8")

    dataset = CSVDatasetLoader().load(path)

    assert dataset.items[0].context == context
    assert csv.field_size_limit() == limit


def test_overlapping_loads_do_not_change_the_csv_limit() -> None:
    """A second load waits, so neither restores the other's limit (#460)."""
    limit = csv.field_size_limit()
    entered = threading.Event()

    def second_load() -> None:
        with _long_fields_allowed():
            entered.set()

    thread = threading.Thread(target=second_load)
    with _long_fields_allowed():
        thread.start()
        overlapped = entered.wait(timeout=0.2)
    thread.join(timeout=5)

    assert not overlapped
    assert entered.is_set()
    assert csv.field_size_limit() == limit
