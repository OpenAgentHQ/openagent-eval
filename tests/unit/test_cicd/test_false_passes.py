"""CI gates must fail when the run could not measure what they check."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from typer.testing import CliRunner

from openagent_eval.cicd.plugin import OAEvalPlugin
from openagent_eval.cli.main import app
from openagent_eval.metrics.generation.exact_match import ExactMatch
from openagent_eval.providers.llm.mock import MockLLMProvider
from openagent_eval.providers.retrievers.mock import MockRetriever

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def _plain(text: str) -> str:
    """Drop colour codes, which CI forces on."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _write_config(tmp_path: Path, **overrides: Any) -> Path:
    dataset = tmp_path / "data.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "question": "What is RAG?",
                    "ground_truth": "RAG combines retrieval with generation.",
                    "context": "RAG combines retrieval with generation.",
                    "ground_truth_contexts": [
                        "RAG combines retrieval with generation."
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    config = {
        "dataset": {"path": str(dataset)},
        "llm": {"provider": "mock", "model": "mock-model"},
        "retriever": {"provider": "mock"},
        "metrics": {
            "retrieval": ["context_precision"],
            "generation": ["exact_match"],
        },
        "report": {"output_dir": str(tmp_path / "reports")},
        **overrides,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(config), encoding="utf-8")
    return path


async def _raise_connection_error(self: Any, *args: Any, **kwargs: Any) -> None:
    raise ConnectionError("vector store unreachable")


def _raise_judge_error(self: Any, **kwargs: Any) -> None:
    raise RuntimeError("judge unavailable")


class TestBrokenRetriever:
    def test_query_failure_fails_the_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(MockRetriever, "retrieve", _raise_connection_error)

        result = OAEvalPlugin.run_evaluation(
            _write_config(tmp_path), ["exact_match:gte:0.5"]
        )

        assert result.passed is False
        assert "vector store unreachable" in result.summary["failures"][0]

    def test_retrieval_metric_is_not_scored_on_fallback_context(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(MockRetriever, "retrieve", _raise_connection_error)

        result = OAEvalPlugin.run_evaluation(
            _write_config(tmp_path),
            ["context_precision:gte:0.5"],
            fail_on_error=False,
        )

        assert result.passed is False
        assert "not found" in result.gate_results[0].failure_reasons[0]

    def test_unavailable_retriever_fails_the_run(self, tmp_path):
        config = _write_config(tmp_path, retriever={"provider": "no-such-store"})

        result = OAEvalPlugin.run_evaluation(config, ["exact_match:gte:0.5"])

        assert result.passed is False
        assert "no-such-store" in result.summary["failures"][0]

    def test_no_fail_on_error_tolerates_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr(MockRetriever, "retrieve", _raise_connection_error)

        result = OAEvalPlugin.run_evaluation(
            _write_config(tmp_path), ["exact_match:gte:0.5"], fail_on_error=False
        )

        assert result.passed is True

    def test_unset_retriever_does_not_fail_generation_only_run(
        self, tmp_path, monkeypatch
    ):
        """The default retriever is not something the user asked for."""
        monkeypatch.setitem(sys.modules, "chromadb", None)
        path = _write_config(tmp_path, metrics={"generation": ["exact_match"]})
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        del config["retriever"]
        path.write_text(yaml.dump(config), encoding="utf-8")

        result = OAEvalPlugin.run_evaluation(path, ["exact_match:gte:0.5"])

        assert result.passed is True

    def test_requested_retrieval_metric_needs_the_default_retriever(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setitem(sys.modules, "chromadb", None)
        path = _write_config(tmp_path)
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        del config["retriever"]
        path.write_text(yaml.dump(config), encoding="utf-8")

        result = OAEvalPlugin.run_evaluation(path, ["exact_match:gte:0.5"])

        assert result.passed is False
        assert "Retrieval failed" in result.summary["failures"][0]

    def test_cli_reports_the_reason(self, tmp_path, monkeypatch):
        monkeypatch.setattr(MockRetriever, "retrieve", _raise_connection_error)

        result = runner.invoke(
            app,
            [
                "test",
                str(_write_config(tmp_path)),
                "-t",
                "exact_match:gte:0.5",
                "--json",
            ],
        )

        assert result.exit_code == 1
        payload = json.loads(result.stdout)
        assert payload["status"] == "failed"
        assert "vector store unreachable" in payload["summary"]["error"]


class TestCrashedMetric:
    def test_crash_fails_a_lower_is_better_gate(self, tmp_path, monkeypatch):
        """A crash scores 0.0, which reads as perfect for such metrics."""
        monkeypatch.setattr(ExactMatch, "evaluate", _raise_judge_error)

        result = OAEvalPlugin.run_evaluation(
            _write_config(tmp_path), ["exact_match:lte:0.1"]
        )

        assert result.passed is False
        assert "exact_match" in result.summary["failures"][0]

    def test_failed_item_fails_a_hallucination_gate(self, tmp_path, monkeypatch):
        """Also with thresholds only: a failed item isn't free of hallucination."""
        monkeypatch.setattr(
            MockLLMProvider, "generate_with_usage", _raise_connection_error
        )
        config = _write_config(tmp_path, metrics={"generation": ["hallucination"]})

        result = OAEvalPlugin.run_evaluation(
            config, ["hallucination:lt:0.05"], fail_on_error=False
        )

        assert result.passed is False

    def test_dataset_metadata_cannot_hide_a_crash(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ExactMatch, "evaluate", _raise_judge_error)
        config = _write_config(tmp_path)
        dataset = tmp_path / "data.json"
        items = json.loads(dataset.read_text(encoding="utf-8"))
        items[0]["metadata"] = {"failed": True}
        dataset.write_text(json.dumps(items), encoding="utf-8")

        result = OAEvalPlugin.run_evaluation(config, ["exact_match:lte:0.1"])

        assert result.passed is False

    @pytest.mark.parametrize(
        ("metric", "column", "score"),
        [("bleu", "bleu", float("nan")), ("rouge", "rouge1", 1.5)],
    )
    def test_invalid_hf_score_fails_the_run(
        self, tmp_path, monkeypatch, metric, column, score
    ):
        """Unexpected compute() results stay metric errors and fail CI."""

        class _FakeMetric:
            def compute(self, **kwargs):
                return {column: score}

        monkeypatch.setitem(
            sys.modules,
            "evaluate",
            SimpleNamespace(load=lambda name: _FakeMetric()),
        )
        config = _write_config(tmp_path, metrics={"generation": [metric]})

        result = OAEvalPlugin.run_evaluation(config, [f"{metric}:gte:0.0"])

        assert result.passed is False
        assert f"{metric} failed on 1 item" in result.summary["failures"][0]
        assert result.summary["metrics_summary"][metric] == 0.0

    def test_cli_test_exits_nonzero(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ExactMatch, "evaluate", _raise_judge_error)

        result = runner.invoke(
            app, ["test", str(_write_config(tmp_path)), "-t", "exact_match:lte:0.1"]
        )

        assert result.exit_code == 1

    def test_run_output_names_the_failed_metric(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ExactMatch, "evaluate", _raise_judge_error)

        result = runner.invoke(app, ["run", str(_write_config(tmp_path))])

        assert result.exit_code == 0
        assert "exact_match failed on 1 item" in " ".join(_plain(result.output).split())


def _run_pytest(
    tmp_path: Path, *args: str, cache: bool = False
) -> subprocess.CompletedProcess[str]:
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    pass\n")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--color=no",
            *([] if cache else ["-p", "no:cacheprovider"]),
            "-p",
            "openagent_eval.cicd.plugin",
            "test_sample.py",
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
    )


class TestPytestOptions:
    @pytest.mark.parametrize(
        ("threshold", "returncode"),
        [("exact_match:gte:0.5", 0), ("exact_match:gt:5", 1)],
    )
    def test_threshold_option_gates_the_session(self, tmp_path, threshold, returncode):
        _write_config(tmp_path)

        result = _run_pytest(
            tmp_path, "--oaeval-config=config.yaml", f"--oaeval-threshold={threshold}"
        )

        assert result.returncode == returncode, result.stdout + result.stderr
        if returncode:
            assert "exact_match: 1.0000 NOT gt 5.0000" in result.stdout
            assert "1 failed, 1 passed" in result.stdout
        else:
            assert "2 passed" in result.stdout

    def test_gate_survives_deselection(self, tmp_path):
        """``-k`` picks tests; it must not silently drop the gate."""
        _write_config(tmp_path)

        result = _run_pytest(
            tmp_path,
            "--oaeval-config=config.yaml",
            "--oaeval-threshold=exact_match:gt:5",
            "-k",
            "test_ok",
        )

        assert result.returncode == 1

    def test_gate_survives_last_failed(self, tmp_path):
        """``--lf`` filters the tests after other plugins have added theirs."""
        _write_config(tmp_path)
        flag = tmp_path / "fail"
        flag.touch()
        (tmp_path / "test_other.py").write_text(
            "import pathlib\n\n\ndef test_other():\n"
            "    assert not pathlib.Path('fail').exists()\n",
            encoding="utf-8",
        )
        first = _run_pytest(tmp_path, "test_other.py", cache=True)
        assert first.returncode == 1, first.stdout + first.stderr
        flag.unlink()

        result = _run_pytest(
            tmp_path,
            "test_other.py",
            "--lf",
            "--oaeval-config=config.yaml",
            "--oaeval-threshold=exact_match:gt:5",
            cache=True,
        )

        assert result.returncode == 1, result.stdout + result.stderr
        assert "oaeval-gate" in result.stdout

    def test_threshold_without_config_is_a_usage_error(self, tmp_path):
        result = _run_pytest(tmp_path, "--oaeval-threshold=exact_match:gte:0.5")

        assert result.returncode == 4
        assert "--oaeval-config" in result.stderr

    @pytest.mark.parametrize("threshold", ["exact_match", "a:gte:x", "a:above:1"])
    def test_invalid_threshold_is_a_usage_error(self, tmp_path, threshold):
        _write_config(tmp_path)

        result = _run_pytest(
            tmp_path, "--oaeval-config=config.yaml", f"--oaeval-threshold={threshold}"
        )

        assert result.returncode == 4
