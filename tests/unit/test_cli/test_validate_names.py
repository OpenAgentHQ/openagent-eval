"""``oaeval validate`` reports providers and metrics that don't exist (#511)."""

from __future__ import annotations

import json
import re
from importlib.metadata import EntryPoint
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.config.models import Config, MetricsConfig
from openagent_eval.config.validator import find_unknown_metrics, find_unknown_providers
from openagent_eval.metrics import METRIC_REGISTRY
from openagent_eval.providers import factory

if TYPE_CHECKING:
    from pathlib import Path


def _validate(tmp_path: Path, **sections: Any) -> tuple[int, str]:
    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps([{"question": "q"}]), encoding="utf-8")
    values = {
        "dataset": {"path": str(dataset)},
        "llm": {"provider": "mock", "model": "m"},
        "retriever": {"provider": "mock"},
        "metrics": {"generation": ["exact_match"]},
        "report": {"output_dir": str(tmp_path / "reports")},
        **sections,
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(values), encoding="utf-8")
    result = CliRunner().invoke(app, ["validate", str(config)])
    assert result.exception is None or isinstance(result.exception, SystemExit)
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    return result.exit_code, " ".join(output.split())


def _install(monkeypatch: pytest.MonkeyPatch, group: str, name: str) -> None:
    """Make *name* an installed plugin whose package can't be imported."""
    entry = EntryPoint(name=name, value="not_a_package:Plugin", group=group)
    monkeypatch.setattr(
        factory, "entry_points", lambda *, group: [entry] * (entry.group == group)
    )


@pytest.mark.parametrize(
    ("sections", "error", "valid_name"),
    [
        (
            {"llm": {"provider": "opnai", "model": "x"}},
            "Unknown LLM provider 'opnai'",
            "openai",
        ),
        (
            {"retriever": {"provider": "nosuch"}},
            "Unknown retriever 'nosuch'",
            "chroma",
        ),
        (
            {"metrics": {"generation": ["nope", "f1_score"], "cost": ["free"]}},
            "Unknown metric(s) 'nope', 'free'",
            "faithfulness",
        ),
    ],
)
def test_unknown_name_fails(
    tmp_path: Path, sections: dict[str, Any], error: str, valid_name: str
) -> None:
    code, output = _validate(tmp_path, **sections)

    summary = output.rsplit("Summary:", 1)[-1]
    assert code == 2
    assert "FAILED 1 error(s) found" in summary
    assert f"{error}. Valid names: " in summary
    assert valid_name in summary
    assert "Ready to run" not in summary


def test_every_unknown_name_is_listed(tmp_path: Path) -> None:
    code, output = _validate(
        tmp_path,
        llm={"provider": "opnai", "model": "x"},
        retriever={"provider": "nosuch"},
        metrics={"generation": ["nope"]},
    )

    assert code == 2
    assert "FAILED 3 error(s) found" in output


def test_names_are_read_like_a_run_reads_them(tmp_path: Path) -> None:
    code, output = _validate(
        tmp_path,
        llm={"provider": " Mock ", "model": "m"},
        retriever={"provider": "MOCK"},
    )

    assert code == 0, output


def test_installed_plugins_are_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, "openagent_eval.providers", "MyLLM")
    code, output = _validate(tmp_path, llm={"provider": "myllm", "model": "m"})
    assert code == 0, output
    assert "myllm" in _validate(tmp_path, llm={"provider": "x", "model": "m"})[1]

    _install(monkeypatch, "openagent_eval.retrievers", "my_store")
    code, output = _validate(tmp_path, retriever={"provider": "my_store"})
    assert code == 0, output
    # A retriever plugin doesn't make an LLM provider known.
    assert _validate(tmp_path, llm={"provider": "my_store", "model": "m"})[0] == 2


def test_each_variant_is_checked(tmp_path: Path) -> None:
    good = {"name": "good", "llm": {"provider": "mock", "model": "m"}}
    bad = {"name": "bad", "retriever": {"provider": "nosuch"}}

    code, output = _validate(tmp_path, variants=[good, bad])
    assert code == 2
    assert "Variant 'bad': Unknown retriever 'nosuch'" in output
    assert "Variant 'good'" not in output

    # The base provider is not used when every variant replaces it.
    other = {"name": "other", "llm": {"provider": "mock", "model": "m"}}
    code, output = _validate(
        tmp_path, llm={"provider": "nosuch", "model": "m"}, variants=[good, other]
    )
    assert code == 0, output


def test_a_variant_that_is_not_a_valid_config(tmp_path: Path) -> None:
    variants = [{"name": "a", "max_workers": 0}, {"name": "b"}]

    code, output = _validate(tmp_path, variants=variants)

    assert code == 2
    assert "Variant 'a' is not a valid config: max_workers" in output


def test_built_in_names_are_known() -> None:
    for name in factory._LLM_PROVIDERS:
        config = Config(llm={"provider": name, "model": "m"}, dataset={"path": "d"})
        assert find_unknown_providers(config) == []
    for name in factory._RETRIEVER_PROVIDERS:
        config = Config(
            llm={"provider": "mock", "model": "m"},
            retriever={"provider": name},
            dataset={"path": "d"},
        )
        assert find_unknown_providers(config) == []
    metrics = MetricsConfig(generation=list(METRIC_REGISTRY))
    assert find_unknown_metrics(metrics) == []


def test_an_agent_run_creates_no_provider() -> None:
    config = Config(
        pipeline="agent",
        agent={"target": "pkg:Agent"},
        dataset={"path": "d"},
        llm={"provider": "mine", "model": "m"},
        retriever={"provider": "none"},
    )
    assert find_unknown_providers(config) == []
