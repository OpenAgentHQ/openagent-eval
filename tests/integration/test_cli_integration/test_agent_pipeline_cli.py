"""Run the bundled agent pipeline example through the public CLI (#353)."""

from pathlib import Path

import pytest
from rich.text import Text

from openagent_eval.cli.main import app

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "agent-pipeline"


@pytest.mark.parametrize(("threshold", "exit_code"), [("1", 0), ("1.01", 1)])
def test_agent_example_passes_tool_call_gate(runner, monkeypatch, threshold, exit_code):
    monkeypatch.chdir(EXAMPLE.parents[1])
    result = runner.invoke(
        app,
        [
            "test",
            str(EXAMPLE / "config.yaml"),
            "-t",
            f"tool_call_correctness:gte:{threshold}",
            "-t",
            "exact_match:gte:1",
            "--json",
        ],
    )
    assert result.exit_code == exit_code, result.output
    assert '"actual": 1.0' in Text.from_ansi(result.output).plain
