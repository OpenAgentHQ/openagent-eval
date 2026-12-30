"""Every retriever the init wizard offers must get usable settings (#460)."""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING

import pytest
import yaml
from typer.testing import CliRunner

from openagent_eval.cli.commands.init import (
    METRIC_PRESETS,
    RETRIEVER_PROVIDERS,
    _build_config,
)
from openagent_eval.cli.main import app
from openagent_eval.config.models import Config
from openagent_eval.providers.factory import _retriever_class, get_retriever

if TYPE_CHECKING:
    from pathlib import Path

_OFFERED = [name for name, _ in RETRIEVER_PROVIDERS]


def _config(retriever: str, documents_path: str | None = None) -> Config:
    text = _build_config(
        "qa.json",
        "mock",
        "mock",
        retriever,
        METRIC_PRESETS["quick"],
        "json",
        documents_path,
    )
    return Config(**yaml.safe_load(text))


@pytest.mark.parametrize("name", [*_OFFERED, "bm25"])
def test_settings_match_the_retriever(name: str) -> None:
    if name == "chroma":
        pytest.importorskip("chromadb")
    retriever = _config(name).retriever
    cls = _retriever_class(name)
    required = {
        p.name
        for p in inspect.signature(cls).parameters.values()
        if p.default is p.empty and p.kind is p.POSITIONAL_OR_KEYWORD
    }

    assert set(retriever.settings) <= cls.SETTINGS_KEYS
    assert required <= set(retriever.settings)
    needs_embedder = name in {"faiss", "lancedb", "memory", "pinecone", "qdrant"}
    assert (retriever.embedder is not None) == needs_embedder


@pytest.mark.parametrize("name", ["bm25", "memory"])
def test_local_retriever_loads_the_documents(tmp_path: Path, name: str) -> None:
    documents = tmp_path / "corpus.json"
    documents.write_text(json.dumps([{"content": "RAG"}]), encoding="utf-8")
    retriever = _config(name, str(documents)).retriever
    if retriever.embedder is not None:
        retriever.embedder.provider = "mock"

    assert get_retriever(retriever).document_count == 1


def test_wizard_writes_a_valid_lancedb_config(tmp_path: Path) -> None:
    dataset = tmp_path / "qa.json"
    dataset.write_text('[{"question": "What is RAG?"}]', encoding="utf-8")
    path = tmp_path / "config.yaml"
    choice = str(_OFFERED.index("lancedb") + 1)
    answers = [dataset.as_posix(), "1", "1", choice, "1", "1"]
    runner = CliRunner()

    result = runner.invoke(
        app, ["init", "--config", str(path)], input="\n".join(answers) + "\n"
    )

    assert result.exit_code == 0, result.output
    retriever = Config.model_validate(yaml.safe_load(path.read_text("utf-8"))).retriever
    assert retriever.provider == "lancedb"
    assert retriever.settings == {"uri": "./data/lancedb", "table": "docs"}
    assert retriever.embedder is not None
    assert retriever.embedder.provider == "sentence_transformers"
    validation = runner.invoke(app, ["validate", str(path)])
    assert validation.exit_code == 0, validation.output


def test_wizard_asks_for_the_documents_file(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    choice = str(_OFFERED.index("memory") + 1)
    answers = ["qa.json", "1", "1", choice, "docs.jsonl", "1", "1"]

    result = CliRunner().invoke(
        app, ["init", "--config", str(path)], input="\n".join(answers) + "\n"
    )

    assert result.exit_code == 0, result.output
    retriever = yaml.safe_load(path.read_text(encoding="utf-8"))["retriever"]
    assert retriever["settings"] == {"documents_path": "docs.jsonl"}
