"""The CLI returns the exit codes documented in docs/cli.md (#508)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

from openagent_eval.cli import main
from openagent_eval.cli.main import app
from openagent_eval.cli.utils.exit_codes import exit_code_for
from openagent_eval.exceptions import (
    ConfigurationError,
    CorpusError,
    DatasetError,
    MetricError,
    OpenAgentEvalError,
    ProviderError,
)
from openagent_eval.exceptions.cli import CommandError
from openagent_eval.exceptions.synthesis import SynthesisError

runner = CliRunner()

CATEGORIES = [
    (ConfigurationError, 2),
    (DatasetError, 3),
    (ProviderError, 4),
    (MetricError, 5),
    (CorpusError, 6),
]


def _plain(text: str) -> str:
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", text).split())


def _caused_by(error: Exception, cause: BaseException) -> Exception:
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(("category", "code"), CATEGORIES)
def test_category_and_its_subclasses(category, code):
    class Special(category):
        pass

    class VerySpecial(Special):
        pass

    for cls in (category, Special, VerySpecial):
        assert exit_code_for(cls("x")) == code


@pytest.mark.parametrize(("category", "code"), CATEGORIES)
def test_a_wrapped_error_keeps_its_code(category, code):
    assert exit_code_for(_caused_by(ConfigurationError("x"), category("y"))) == code
    assert exit_code_for(_caused_by(SynthesisError("x"), category("y"))) == code


def test_errors_without_a_category():
    assert exit_code_for(OpenAgentEvalError("x")) == 1
    assert exit_code_for(RuntimeError("x")) == 1
    assert exit_code_for(CommandError("x", exit_code=2)) == 2
    # A config value that fails to parse is still a configuration error.
    assert exit_code_for(_caused_by(ConfigurationError("x"), ValueError("y"))) == 2


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Return a function that writes a config with some sections replaced."""
    monkeypatch.chdir(tmp_path)
    Path("data.json").write_text(json.dumps([{"question": "q", "ground_truth": "a"}]))
    Path("invalid.json").write_text(json.dumps([{"question": 1}]))

    def write(**changes) -> str:
        sections = {
            "dataset": {"path": "data.json"},
            "llm": {"provider": "mock", "model": "m"},
            "retriever": {"provider": "mock"},
            "metrics": {"generation": ["exact_match"]},
            "report": {"output_dir": "reports"},
            **changes,
        }
        Path("config.yaml").write_text(yaml.safe_dump(sections))
        return "config.yaml"

    return write


VARIANTS = [{"name": "a"}, {"name": "b"}]
RUN_FAILURES = [
    pytest.param({"dataset": {"path": "missing.json"}}, 3, id="dataset-missing"),
    pytest.param({"dataset": {"path": "invalid.json"}}, 3, id="dataset-invalid"),
    pytest.param({"llm": {"provider": "nosuch", "model": "m"}}, 4, id="llm"),
    pytest.param({"metrics": {"generation": ["nosuch"]}}, 5, id="metric"),
    pytest.param({"pipeline": "agent"}, 2, id="configuration"),
]


@pytest.mark.parametrize("extra", [{}, {"variants": VARIANTS}], ids=["one", "variants"])
@pytest.mark.parametrize(("changes", "code"), RUN_FAILURES)
def test_run(config, changes, code, extra):
    result = runner.invoke(app, ["run", config(**changes, **extra)])

    assert result.exit_code == code, result.output
    assert "Error:" in result.stderr


def test_run_reports_an_unexpected_failure_as_a_general_error(config, monkeypatch):
    def fail(config):
        raise RuntimeError("boom")

    monkeypatch.setattr("openagent_eval.core.engine.Engine", fail)

    result = runner.invoke(app, ["run", config()])

    assert result.exit_code == 1, result.output
    assert "boom" in _plain(result.stderr)


def test_dataset_error_of_any_type(config, monkeypatch):
    """A file that can't be read raises an OSError, not a DatasetError."""

    def fail(config):
        raise PermissionError("denied")

    monkeypatch.setattr("openagent_eval.datasets.factory.load_dataset", fail)

    for options in ([], ["--dry-run"]):
        result = runner.invoke(app, ["run", config(), *options])
        assert result.exit_code == 3, result.output


def test_audit_and_synth(tmp_path):
    (tmp_path / "a.txt").write_text("Some text.")
    provider = ["--llm-provider", "nosuch", "--llm-model", "m"]
    synth = ["synth", "--corpus", str(tmp_path), "--output", str(tmp_path / "o")]

    def code(*args):
        return runner.invoke(app, list(args)).exit_code

    assert code("audit", str(tmp_path), "--checks", "contradiction") == 6
    assert code("audit", str(tmp_path), *provider) == 4
    assert code(*synth, *provider) == 4
    assert code("audit", str(tmp_path / "missing")) == 2


@pytest.mark.parametrize(("category", "code"), CATEGORIES)
def test_an_error_no_command_handles(monkeypatch, category, code):
    def fail(*args, **kwargs):
        raise category("Install pkg[extra]", details={"hint": "[b]"})

    monkeypatch.setattr("openagent_eval.cli.commands.history.ReportManager", fail)

    result = runner.invoke(app, ["history", "mrr"])

    assert result.exit_code == code
    assert "Error: Install pkg[extra]" in _plain(result.stderr)
    assert "hint: [b]" in _plain(result.stderr)


def test_handle_error_exits_with_the_code():
    with pytest.raises(typer.Exit) as exc_info:
        main._handle_error(DatasetError("x"))
    assert exc_info.value.exit_code == 3


def test_docs_list_the_codes():
    text = Path(__file__).parents[3].joinpath("docs/cli.md").read_text(encoding="utf-8")
    table = text.split("## Exit Codes")[1].split("\n## ")[0]
    for code, name in enumerate(
        ["Configuration", "Dataset", "Provider", "Metric", "Corpus"], start=2
    ):
        row = next(
            line for line in table.splitlines() if line.startswith(f"| `{code}`")
        )
        assert f"{name.lower()} error" in row.lower()
