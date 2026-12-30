"""Every ``oaeval synth`` output format must load as a dataset (#460)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from openagent_eval.cli.commands.synth import _save_output
from openagent_eval.config.models import DatasetConfig
from openagent_eval.datasets.factory import load_dataset
from openagent_eval.synthesis.models import SyntheticDataset
from openagent_eval.synthesis.models import TestCase as Case

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("format_type", "name"),
    [("json", "d.json"), ("huggingface", "d.json"), ("jsonl", "d.jsonl")],
)
def test_synth_output_loads(tmp_path: Path, format_type: str, name: str) -> None:
    dataset = SyntheticDataset(
        test_cases=[
            Case(
                question="What is RAG?",
                ground_truth="Retrieval plus generation.",
                context="RAG retrieves, then generates.",
            )
        ]
    )
    path = tmp_path / name
    _save_output(dataset, str(path), format_type)

    items = load_dataset(DatasetConfig(path=str(path)))

    assert [i["question"] for i in items] == ["What is RAG?"]
    assert items[0]["ground_truth"] == "Retrieval plus generation."
