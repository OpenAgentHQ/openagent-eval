"""HuggingFace dataset loader.

This module implements the dataset loader for HuggingFace datasets.
Requires the `datasets` package to be installed.

Note: This loader is optional and requires the `datasets` extra:
    pip install openagent-eval[datasets]
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from openagent_eval.datasets.base import BaseDatasetLoader, Dataset, DatasetItem
from openagent_eval.datasets.models import DatasetItemModel
from openagent_eval.exceptions import DatasetValidationError, InvalidDatasetError

if TYPE_CHECKING:
    from pathlib import Path

_QUESTION_FIELDS = ("question", "query", "input", "prompt")
# How the `datasets` library words a split that doesn't exist.
_MISSING_SPLIT_ERRORS = ("Unknown split", "Bad split")


def _answer_text(value: Any) -> str | None:
    """Return the first answer in a Hub answer field as text.

    Handles plain values, lists of answers and ``{"text": ...}`` objects.
    Numbers and booleans count, including ``0`` and ``False``.
    """
    if isinstance(value, dict):
        value = value.get("text")
    if isinstance(value, list):
        value = value[0] if value else None
        if isinstance(value, dict):
            value = value.get("text")
    if isinstance(value, bool | int | float):
        # A missing number arrives as NaN
        missing = isinstance(value, float) and math.isnan(value)
        return None if missing else str(value)
    return value if isinstance(value, str) and value else None


class HFDatasetLoader(BaseDatasetLoader):
    """Loader for HuggingFace datasets.

    This loader can load datasets from:
    - HuggingFace Hub (e.g., "squad", "natural_questions")
    - Local dataset directories

    Requires the `datasets` package:
        pip install openagent-eval[datasets]

    Example:
        ```python
        from openagent_eval.datasets import HFDatasetLoader

        loader = HFDatasetLoader()
        dataset = loader.load_from_hub("squad", split="train", limit=100)
        ```

    The `load()` method prefers existing local paths and otherwise uses the Hub.
    """

    def __init__(self, split: str | None = None) -> None:
        """Initialize the loader.

        Args:
            split: Split that `load()` reads. None means "train".
        """
        self.split = split

    def load(self, path: Path) -> Dataset:
        """Load a dataset from a local HuggingFace dataset directory or hub.

        Args:
            path: Path to the local dataset directory, or a HuggingFace Hub
                dataset name (e.g. "squad"). When the path does not exist
                locally it is treated as a hub name and loaded via
                ``load_from_hub``.

        Returns:
            Loaded Dataset object.

        Raises:
            DatasetNotFoundError: If the local directory does not exist and the
                path is not a valid hub identifier.
            InvalidDatasetError: If the dataset format is invalid or the split
                doesn't exist.
            DatasetValidationError: If the data fails validation.
        """
        # A path that exists locally is a dataset directory on disk.
        if path.exists():
            return self._load_local(path)

        # Otherwise treat the path as a HuggingFace Hub dataset name.
        return self.load_from_hub(path.as_posix(), split=self.split or "train")

    def _load_local(self, path: Path) -> Dataset:
        """Load a dataset directory written by `save_to_disk`."""
        try:
            from datasets import load_from_disk
        except ImportError as e:
            raise InvalidDatasetError(
                message=(
                    "The 'datasets' package is required for HuggingFace dataset loading. "
                    "Install it with: pip install openagent-eval[datasets]"
                ),
                dataset_path=str(path),
                data_format="hf",
            ) from e

        try:
            hf_dataset = load_from_disk(str(path))
        except Exception as e:
            raise InvalidDatasetError(
                message=f"Failed to load HuggingFace dataset: {e}",
                dataset_path=str(path),
                data_format="hf",
            ) from e

        return self._parse_hf_dataset(self._select_split(hf_dataset, path), path)

    def _select_split(self, hf_dataset: Any, path: Path) -> Any:
        """Pick the configured split of a saved dataset.

        Raises:
            InvalidDatasetError: If the split doesn't exist, or a split is set
                and the dataset was saved without splits.
        """
        # A DatasetDict (saved with splits) subclasses dict.
        if not isinstance(hf_dataset, dict):
            if self.split is None:
                return hf_dataset
            raise InvalidDatasetError(
                message=(
                    f"Cannot load split '{self.split}': the saved dataset has no "
                    "splits. Remove dataset.split from the config."
                ),
                dataset_path=str(path),
                data_format="hf",
            )

        split = self.split or "train"
        if split not in hf_dataset:
            raise InvalidDatasetError(
                message=(
                    f"Split '{split}' not found. Available splits: "
                    f"{', '.join(hf_dataset)}. Set dataset.split to one of them."
                ),
                dataset_path=str(path),
                data_format="hf",
            )
        return hf_dataset[split]

    def validate(self, data: Any) -> bool:
        """Validate that the data conforms to the expected schema.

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

        errors: list[str] = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                errors.append(f"Item {i}: Expected dict, got {type(item).__name__}")
                continue

            question_field = next(
                (key for key in _QUESTION_FIELDS if item.get(key)), None
            )
            if not any(key in item for key in _QUESTION_FIELDS):
                errors.append(f"Item {i}: Missing required field 'question'")
            elif (
                question_field is None
                or not isinstance(item[question_field], str)
                or not item[question_field].strip()
            ):
                errors.append(f"Item {i}: 'question' must be a non-empty string")

        if errors:
            raise DatasetValidationError(
                message=f"Dataset validation failed with {len(errors)} error(s)",
                validation_errors=errors,
            )

        return True

    def load_from_hub(
        self,
        dataset_name: str,
        split: str = "train",
        limit: int | None = None,
        **kwargs: Any,
    ) -> Dataset:
        """Load a dataset from the HuggingFace Hub.

        Args:
            dataset_name: Name of the dataset on HuggingFace Hub.
            split: Dataset split to load (default: "train").
            limit: Maximum number of items to load.
            **kwargs: Additional arguments to pass to `datasets.load_dataset`.

        Returns:
            Loaded Dataset object.

        Raises:
            InvalidDatasetError: If the dataset cannot be loaded.
            DatasetValidationError: If the data fails validation.
        """
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise InvalidDatasetError(
                message=(
                    "The 'datasets' package is required for HuggingFace dataset loading. "
                    "Install it with: pip install openagent-eval[datasets]"
                ),
                data_format="hf",
            ) from e

        try:
            hf_dataset = load_dataset(dataset_name, split=split, **kwargs)
        except Exception as e:
            message = f"Failed to load dataset '{dataset_name}': {e}"
            if any(marker in str(e) for marker in _MISSING_SPLIT_ERRORS):
                message += " Set dataset.split to one of the available splits."
            raise InvalidDatasetError(message=message, data_format="hf") from e

        # Convert to list and apply limit
        data = [dict(item) for item in hf_dataset]
        if limit is not None:
            data = data[:limit]

        return self._parse_data(data, dataset_name)

    def _parse_hf_dataset(self, hf_dataset: Any, path: Path) -> Dataset:
        """Parse a HuggingFace dataset object into our Dataset model.

        Args:
            hf_dataset: The HuggingFace dataset object.
            path: Path or name of the dataset.

        Returns:
            Dataset object.
        """
        data = [dict(item) for item in hf_dataset]
        return self._parse_data(data, str(path))

    def _parse_data(self, data: list[dict[str, Any]], source: str) -> Dataset:
        """Parse a list of dictionaries into a Dataset object.

        Args:
            data: List of raw data dictionaries.
            source: Source identifier (path or dataset name).

        Returns:
            Dataset object.

        Raises:
            DatasetValidationError: If parsing fails.
        """
        # Validate the raw data
        self.validate(data)

        items: list[DatasetItem] = []
        validation_errors: list[str] = []

        for i, raw_item in enumerate(data):
            try:
                # Map common HuggingFace field names to our schema
                mapped = self._map_fields(raw_item)
                model = DatasetItemModel(**mapped)
                items.append(DatasetItem(**model.model_dump()))
            except Exception as e:
                validation_errors.append(f"Item {i}: {e}")

        if validation_errors:
            raise DatasetValidationError(
                message=f"Failed to parse {len(validation_errors)} item(s)",
                validation_errors=validation_errors,
            )

        return Dataset(
            items=items,
            name=source,
            metadata={"source": source, "format": "hf"},
        )

    def _map_fields(self, raw_item: dict[str, Any]) -> dict[str, Any]:
        """Map common HuggingFace field names to our schema.

        This handles common variations in field naming across different
        HuggingFace datasets.

        Args:
            raw_item: Raw item from HuggingFace dataset.

        Returns:
            Mapped item with standardized field names.
        """
        mapped: dict[str, Any] = {}

        # Question field mappings
        for field in _QUESTION_FIELDS:
            if field in raw_item and raw_item[field]:
                mapped["question"] = str(raw_item[field])
                break

        # Ground truth field mappings
        ground_truth_fields = [
            "answer",
            "answers",
            "ground_truth",
            "target",
            "output",
            "response",
        ]
        for field in ground_truth_fields:
            answer = _answer_text(raw_item.get(field))
            if answer is not None:
                mapped["ground_truth"] = answer
                break

        # Context field mappings
        context_fields = ["context", "passage", "document", "paragraph", "text"]
        for field in context_fields:
            if field in raw_item and raw_item[field]:
                mapped["context"] = str(raw_item[field])
                break

        for field in (
            "contexts",
            "ground_truth_contexts",
            "expected_tool_calls",
            "actual_tool_calls",
        ):
            if field in raw_item:
                mapped[field] = raw_item[field]

        # Metadata - include all other fields
        metadata_fields = set(mapped.keys()) | {"question", "ground_truth", "context"}
        metadata = {k: v for k, v in raw_item.items() if k not in metadata_fields}
        if metadata:
            mapped["metadata"] = metadata

        return mapped
