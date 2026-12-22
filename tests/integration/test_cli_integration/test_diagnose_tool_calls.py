"""Diagnose a recorded tool-call run down to the failing step (#351)."""

import json
import shutil
from pathlib import Path

import pytest
from rich.text import Text
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.diagnosis import DiagnosisAnalyzer

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "tool-call-correctness"


def test_diagnose_names_the_failing_step(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shutil.copytree(EXAMPLE, tmp_path / "examples" / EXAMPLE.name)
    monkeypatch.chdir(tmp_path)

    run = runner.invoke(app, ["run", f"examples/{EXAMPLE.name}/config.yaml"])
    assert run.exit_code == 0, run.output
    report_path = next((tmp_path / "reports").glob("*.json"))
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert all("expected_tool_calls" in r["metadata"] for r in saved["results"])

    report = DiagnosisAnalyzer().analyze(saved["results"])
    assert report.blame_summary == {"tool_call": 2}
    assert report.failure_summary == {
        "wrong_tool_arguments": 1,
        "wrong_tool_call": 1,
    }
    assert {f.step for f in report.failures} == {1}
    assert report.overall_health == 1 / 3

    diagnosed = runner.invoke(app, ["diagnose", str(report_path), "-v"])
    assert diagnosed.exit_code == 0, diagnosed.output
    plain = Text.from_ansi(diagnosed.output).plain
    assert "Wrong Tool Arguments" in plain
    assert "Step: 1" in plain

    as_json = runner.invoke(app, ["diagnose", str(report_path), "-o", "json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["blame_summary"] == {"tool_call": 2}


def test_diagnose_prints_markup_like_arguments_literally(
    runner: CliRunner, tmp_path: Path
) -> None:
    item = {
        "question": "Post a note",
        "answer": "",
        "contexts": [],
        "metrics": {},
        "metadata": {
            "expected_tool_calls": [{"name": "post", "arguments": {"text": "hi"}}],
            "actual_tool_calls": [{"name": "post", "arguments": {"text": "[/oops]"}}],
        },
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"results": [item]}), encoding="utf-8")

    verbose = runner.invoke(app, ["diagnose", str(report_path), "-v"])
    assert verbose.exit_code == 0, verbose.output
    assert "[/oops]" in Text.from_ansi(verbose.output).plain

    as_json = runner.invoke(app, ["diagnose", str(report_path), "-o", "json"])
    assert as_json.exit_code == 0, as_json.output
    assert "[/oops]" in json.loads(as_json.output)["failures"][0]["reason"]
