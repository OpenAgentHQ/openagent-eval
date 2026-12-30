"""``oaeval list`` ranks scores by quality (#460) and dates by the moment (#608)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from pathlib import Path


def _save(path: Path, metrics: dict[str, float], **summary: Any) -> None:
    summary["metrics_summary"] = metrics
    path.write_text(json.dumps({"summary": summary}), encoding="utf-8")


def _ids(reports: Path, *options: str, sort: str = "score") -> list[str]:
    args = ["--json", "list", "--sort", sort, "--output-dir", str(reports)]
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


def test_dates_sort_by_the_moment_like_the_report_manager(tmp_path: Path) -> None:
    created = {
        "a": "2026-03-02T01:00:00+05:30",  # 2026-03-01T19:30:00Z
        "b": "2026-03-01T20:00:00+00:00",
        "c": "not a date",
        "d": "2026-03-01T19:45:00",  # no offset, read as UTC
        "e": "2026-03-01T15:00:00-05:00",  # the same moment as b
    }
    for report_id, created_at in created.items():
        report = {"report_id": report_id, "created_at": created_at, "summary": {}}
        (tmp_path / f"{report_id}.json").write_text(
            json.dumps(report), encoding="utf-8"
        )

    ids = _ids(tmp_path, sort="date")

    assert ids == [r["report_id"] for r in ReportManager().list_reports(tmp_path)]
    assert set(ids[:2]) == {"b", "e"}
    assert ids[2:] == ["d", "a", "c"]
    assert _ids(tmp_path, "--reverse", sort="date") == ids[::-1]
    # --limit is applied after sorting, so an unreadable date can't push out a new report
    assert _ids(tmp_path, "--limit", "2", sort="date") == ids[:2]


def test_dates_list_exports_after_saved_reports(tmp_path: Path) -> None:
    """The first report listed must be the one that ``latest`` opens."""
    saved = {"report_id": "saved", "created_at": "2026-03-01T00:00:00+00:00"}
    export = {"metadata": {"timestamp": "2026-03-02T00:00:00+00:00"}}
    for name, report in (("saved", saved), ("export", export)):
        (tmp_path / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")

    assert _ids(tmp_path, sort="date") == ["saved", "export"]
    assert _ids(tmp_path, "--reverse", sort="date") == ["export", "saved"]
