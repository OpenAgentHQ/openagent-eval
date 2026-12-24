"""``oaeval list --sort score`` must rank by quality, not by raw scores (#460)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path


def _save(path: Path, metrics: dict[str, float], **summary: Any) -> None:
    summary["metrics_summary"] = metrics
    path.write_text(json.dumps({"summary": summary}), encoding="utf-8")


def _ids(reports: Path, *options: str) -> list[str]:
    args = ["--json", "list", "--sort", "score", "--output-dir", str(reports)]
    result = CliRunner().invoke(app, [*args, *options])
    assert result.exit_code == 0, result.output
    return [row["report_id"] for row in json.loads(result.stdout)]


@pytest.mark.parametrize(
    ("metric", "summary"),
    [
        ("hallucination", {}),  # saved before reports recorded the direction
        ("error_rate", {"lower_is_better_metrics": ["error_rate"]}),
    ],
)
def test_less_of_a_lower_is_better_metric_ranks_higher(
    tmp_path: Path, metric: str, summary: dict[str, Any]
) -> None:
    _save(tmp_path / "a_bad.json", {metric: 0.9, "f1_score": 0.5}, **summary)
    _save(tmp_path / "b_good.json", {metric: 0.1, "f1_score": 0.5}, **summary)
    _save(tmp_path / "c_bad.json", {metric: 0.8, "f1_score": 0.5}, **summary)

    assert _ids(tmp_path) == ["b_good", "c_bad", "a_bad"]
    assert _ids(tmp_path, "--reverse") == ["a_bad", "c_bad", "b_good"]
