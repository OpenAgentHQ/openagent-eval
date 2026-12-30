"""``oaeval compare`` rows must stay on one line in a narrow terminal (#460)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from rich.console import Console
from typer.testing import CliRunner

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_direction_marker_does_not_wrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "openagent_eval.cli.commands.compare.console", Console(width=80)
    )
    for name, score in (("a", 0.4), ("b", 0.1)):
        report = {
            "config": {
                "dataset": {"path": "data.json"},
                "llm": {"provider": "mock", "model": "mock"},
            },
            "results": [{"question": "Q?", "metrics": {"hallucination": score}}],
        }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(report), encoding="utf-8")

    result = CliRunner().invoke(app, ["compare", "a", "b", "-d", str(tmp_path)])

    assert result.exit_code == 0, result.output
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)  # CI forces colours on
    row = next(r for r in output.splitlines() if "hallucination" in r)
    assert row.endswith("(lower is better)")
