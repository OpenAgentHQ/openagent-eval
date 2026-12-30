"""CSV dataset loader.

This module implements the dataset loader for CSV format files.
The CSV should have a header row with column names.
"""

from __future__ import annotations

import csv
import json
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from openagent_eval.datasets.base import BaseDatasetLoader, Dataset, DatasetItem
from openagent_eval.datasets.models import DatasetItemModel
from openagent_eval.exceptions import DatasetValidationError, InvalidDatasetError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

# The csv module rejects fields over 131,072 characters by default. This is the
# largest limit every platform accepts (a C long is 32 bits on Windows).
_MAX_FIELD_SIZE = 2**31 - 1

# The limit is shared by the whole process, so only one load may change it at a time
_FIELD_LIMIT_LOCK = threading.Lock()


@contextmanager
def _long_fields_allowed() -> Iterator[None]:
    """Raise the csv module's process-wide field limit, then restore it."""
    with _FIELD_LIMIT_LOCK:
        previous = csv.field_size_limit(_MAX_FIELD_SIZE)
        try:
            yield
        finally:
            csv.field_size_limit(previous)


class CSVDatasetLoader(BaseDatasetLoader):
    """Loader for CSV format datasets.

    Expects a CSV file with a header row. Required column: `question`.
    Optional columns: `ground_truth`, `context`, `metadata`.
    Encode `contexts`, `ground_truth_contexts`, `expected_tool_calls` and
    `actual_tool_calls` as JSON arrays in their respective columns.

    Example CSV:
    ```csv
    question,ground_truth,context
    "What is Python?","Python is a programming language.","Python is a high-level language."
    "What is RAG?","Retrieval-Augmented Generation.","RAG combines retrieval and generation."
    ```

    Example:
        ```python
        from openagent_eval.datasets import CSVDatasetLoader
        from pathlib import Path

        loader = CSVDatasetLoader()
        dataset = loader.load(Path("data/questions.csv"))
        ```
    """

    REQUIRED_COLUMNS = {"question"}
    OPTIONAL_COLUMNS = {"ground_truth", "context", "metadata"}

    def load(self, path: Path) -> Dataset:
        """Load a dataset from a CSV file.

        Args:
            path: Path to the CSV file.

        Returns:
            Loaded Dataset object.

        Raises:
            DatasetNotFoundError: If the file does not exist.
            InvalidDatasetError: If the CSV is malformed.
            DatasetValidationError: If the data fails validation.
        """
        self._validate_path(path)

        try:
            with (
                _long_fields_allowed(),
                open(path, encoding="utf-8-sig", newline="") as f,
            ):
                reader = csv.DictReader(f)
                rows = list(reader)
        except UnicodeDecodeError as e:
            raise self._not_utf8(path, "csv") from e
        except csv.Error as e:
            raise InvalidDatasetError(
                message=f"Invalid CSV format: {e}",
                dataset_path=str(path),
                data_format="csv",
            ) from e

        return self._parse_rows(rows, path)

    def validate(self, data: Any) -> bool:
        """Validate that the data conforms to the expected CSV schema.

        Args:
            data: The data to validate (should be a list of dicts).

        Returns:
            True if valid.

        Raises:
            DatasetValidationError: If validation fails.
        """
        if not isinstance(data, list):
            raise DatasetValidationError(
                message="Dataset must be a list of entries",
                validation_errors=["Expected list, got " + type(data).__name__],
            )

        if not data:
            raise DatasetValidationError(
                message="Dataset is empty",
                validation_errors=["No rows found in CSV"],
            )

        errors: list[str] = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                errors.append(f"Row {i + 1}: Expected dict, got {type(item).__name__}")
                continue

            if "question" not in item:
                errors.append(f"Row {i + 1}: Missing required column 'question'")
            elif not isinstance(item["question"], str) or not item["question"].strip():
                errors.append(f"Row {i + 1}: 'question' must be a non-empty string")

        if errors:
            raise DatasetValidationError(
                message=f"Dataset validation failed with {len(errors)} error(s)",
                validation_errors=errors,
            )

        return True

    def _parse_rows(self, rows: list[dict[str, str]], path: Path) -> Dataset:
        """Parse CSV rows into a Dataset object.

        Args:
            rows: List of row dictionaries from the CSV reader.
            path: Path to the source file (for error reporting).

        Returns:
            Dataset object.

        Raises:
            DatasetValidationError: If parsing or validation fails.
        """
        # Validate the raw data
        self.validate(rows)

        items: list[DatasetItem] = []
        validation_errors: list[str] = []

        for i, row in enumerate(rows):
            try:
                # Build item data from CSV columns
                item_data: dict[str, Any] = {
                    "question": row.get("question", "").strip()
                }

                # Add optional fields if present
                if "ground_truth" in row and row["ground_truth"]:
                    item_data["ground_truth"] = row["ground_truth"].strip()
                if "context" in row and row["context"]:
                    item_data["context"] = row["context"].strip()
                if "metadata" in row and row["metadata"]:
                    # Try to parse metadata as JSON. A valid JSON value that is
                    # not an object (e.g. a number, array, or bool) must be kept
                    # rather than crashing the whole row.
                    try:
                        parsed = json.loads(row["metadata"])
                        item_data["metadata"] = (
                            parsed
                            if isinstance(parsed, dict)
                            else {"raw": row["metadata"]}
                        )
                    except (json.JSONDecodeError, TypeError):
                        item_data["metadata"] = {"raw": row["metadata"]}

                for field in (
                    "contexts",
                    "ground_truth_contexts",
                    "expected_tool_calls",
                    "actual_tool_calls",
                ):
                    if (row.get(field) or "").strip():
                        item_data[field] = json.loads(row[field])

                model = DatasetItemModel(**item_data)
                items.append(DatasetItem(**model.model_dump()))
            except Exception as e:
                validation_errors.append(f"Row {i + 1}: {e}")

        if validation_errors:
            raise DatasetValidationError(
                message=f"Failed to parse {len(validation_errors)} row(s)",
                dataset_path=str(path),
                validation_errors=validation_errors,
            )

        return Dataset(
            items=items,
            name=path.stem,
            metadata={"source": str(path), "format": "csv"},
        )
