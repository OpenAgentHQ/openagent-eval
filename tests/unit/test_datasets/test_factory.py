"""Tests for dataset factory dispatch and file handling."""

import json
from pathlib import Path

import pytest

from openagent_eval.config.models import DatasetConfig
from openagent_eval.datasets.factory import load_dataset
from openagent_eval.exceptions.dataset import DatasetNotFoundError, InvalidDatasetError

ROWS = [{"question": f"q{i}", "ground_truth": f"a{i}"} for i in range(5)]


def write_json(path: Path) -> Path:
    path.write_text(json.dumps(ROWS), encoding="utf-8")
    return path


@pytest.mark.parametrize("suffix", [".json", ".JSON"])
def test_loads_json_by_extension(tmp_path: Path, suffix: str) -> None:
    items = load_dataset(
        DatasetConfig(path=str(write_json(tmp_path / f"data{suffix}")))
    )
    assert [item["question"] for item in items] == [row["question"] for row in ROWS]


def test_loads_jsonl_by_extension(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS), encoding="utf-8")
    items = load_dataset(DatasetConfig(path=str(path)))
    assert len(items) == len(ROWS)


def test_loads_csv_by_extension(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    lines = ["question,ground_truth"] + [
        f"{row['question']},{row['ground_truth']}" for row in ROWS
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    items = load_dataset(DatasetConfig(path=str(path)))
    assert [item["ground_truth"] for item in items] == [
        row["ground_truth"] for row in ROWS
    ]


def test_explicit_format_overrides_extension(tmp_path: Path) -> None:
    path = write_json(tmp_path / "data.txt")
    items = load_dataset(DatasetConfig(path=str(path), format="json"))
    assert len(items) == len(ROWS)


@pytest.mark.parametrize("fmt", ["JSON", " Json "])
def test_explicit_format_is_normalized(tmp_path: Path, fmt: str) -> None:
    path = write_json(tmp_path / "data.txt")
    assert len(load_dataset(DatasetConfig(path=str(path), format=fmt))) == len(ROWS)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError, match="not found"):
        load_dataset(DatasetConfig(path=str(tmp_path / "missing.json")))


def test_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(InvalidDatasetError, match="directory"):
        load_dataset(DatasetConfig(path=str(tmp_path)))


def test_unknown_extension_raises(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(InvalidDatasetError, match="Cannot determine dataset format"):
        load_dataset(DatasetConfig(path=str(path)))


def test_unknown_explicit_format_raises(tmp_path: Path) -> None:
    path = write_json(tmp_path / "data.json")
    with pytest.raises(InvalidDatasetError, match="Unsupported dataset format"):
        load_dataset(DatasetConfig(path=str(path), format="yaml"))


def test_limit_truncates(tmp_path: Path) -> None:
    path = write_json(tmp_path / "data.json")
    items = load_dataset(DatasetConfig(path=str(path), limit=2))
    assert [item["question"] for item in items] == ["q0", "q1"]


def test_shuffle_keeps_all_items(tmp_path: Path) -> None:
    path = write_json(tmp_path / "data.json")
    items = load_dataset(DatasetConfig(path=str(path), shuffle=True))
    assert sorted(item["question"] for item in items) == [
        row["question"] for row in ROWS
    ]


def test_shuffle_is_repeatable(tmp_path: Path) -> None:
    path = write_json(tmp_path / "data.json")
    config = DatasetConfig(path=str(path), shuffle=True)
    first = [item["question"] for item in load_dataset(config)]
    second = [item["question"] for item in load_dataset(config)]
    assert first == second
    # The factory shuffles with a fixed seed of 42.
    assert first == ["q3", "q1", "q2", "q4", "q0"]


def test_shuffle_applies_before_limit(tmp_path: Path) -> None:
    path = write_json(tmp_path / "data.json")
    items = load_dataset(DatasetConfig(path=str(path), shuffle=True, limit=2))
    assert [item["question"] for item in items] == ["q3", "q1"]
