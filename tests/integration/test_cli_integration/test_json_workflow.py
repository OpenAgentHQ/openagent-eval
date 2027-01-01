"""Exercise persisted evaluation data and machine-readable CLI output."""

import json
from pathlib import Path

import pytest
from rich.text import Text

from openagent_eval.cli.main import app


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = "sample [red]" + "x" * 85 + ".json"
    Path(dataset).write_text(json.dumps([{"question": "Q", "ground_truth": "A"}] * 2))
    Path("config.yaml").write_text(
        json.dumps(
            {
                "dataset": {"path": dataset},
                "llm": {"provider": "mock", "model": "mock"},
                "retriever": {"provider": "mock"},
                "metrics": {
                    "retrieval": [],
                    "generation": ["exact_match"],
                    "performance": [],
                    "cost": [],
                },
                "report": {
                    "output": "json",
                    "output_dir": "reports",
                    "max_examples": 1,
                },
                "cache": False,
            }
        )
    )
    return "config.yaml"


def test_validate_hub_dataset_without_download(runner, config):
    path = Path(config)
    data = json.loads(path.read_text())
    data["dataset"] = {"path": "org/test-qa", "format": "HF"}
    path.write_text(json.dumps(data))
    result = runner.invoke(app, ["validate", config])
    assert result.exit_code == 0, result.output
    assert "org/test-qa" in result.output


def test_json_run_keeps_complete_history(runner, config):
    result = runner.invoke(app, ["run", config])
    assert result.exit_code == 0, result.output
    (stored,) = Path("reports").glob("*.json")
    data = json.loads(stored.read_text())
    assert data["report_id"] == stored.stem
    assert data["created_at"]
    assert len(data["results"]) == 2
    export = Path("reports/exports") / stored.name
    assert len(json.loads(export.read_text())["results"]) == 1


def test_report_reads_prior_json_exports(runner, config):
    export = {
        "configuration": json.loads(Path(config).read_text()),
        "summary": {"metrics_summary": {"exact_match": 1.0}},
        "metadata": {"timestamp": "2026-01-01T00:00:00Z"},
        "results": [],
    }
    Path("prior.json").write_text(json.dumps(export))
    result = runner.invoke(app, ["--json", "report", "prior.json"])
    assert result.exit_code == 0, result.exception
    payload = json.loads(result.stdout)
    assert payload["configuration"]["llm"]["provider"] == "mock"
    assert payload["created_at"] == export["metadata"]["timestamp"]


@pytest.mark.parametrize(
    ("change", "exit_code"),
    [
        ({"dataset": {"path": "missing.json"}}, 3),
        ({"variants": [{"name": "bad", "max_workers": 0}, {"name": "ok"}]}, 2),
    ],
)
def test_dry_run_rejects_invalid_input(runner, config, change, exit_code):
    path = Path(config)
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    result = runner.invoke(app, ["run", config, "--dry-run"])
    assert result.exit_code == exit_code, result.output
    assert "Error" in result.output
    assert not list(Path("reports").glob("*.json"))


@pytest.mark.parametrize(
    "command",
    [
        ["run", "config.yaml"],
        ["test", "config.yaml"],
        ["list"],
        ["report", "latest"],
        ["compare", "latest", "latest"],
    ],
)
def test_stdout_is_one_json_document(runner, config, command):
    initial = runner.invoke(app, ["run", config, "--output", "terminal"])
    assert initial.exit_code == 0, initial.output
    result = runner.invoke(app, ["--json", *command])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    if command[0] == "compare":
        assert data["experiment_a"]["metrics"] == {"exact_match": 1.0}
    if command[0] == "list":
        assert (
            data[0]["config"] == json.loads(Path(config).read_text())["dataset"]["path"]
        )


@pytest.mark.parametrize("sort", ["score", "cost"])
def test_sort_uses_stored_summary(runner, config, sort):
    from openagent_eval.cli.commands.list_evaluations import _sort_reports
    from openagent_eval.reports.manager import ReportManager

    reports = Path("reports")
    reports.mkdir()
    rows = [{"report_id": "low"}, {"report_id": "high"}]
    for row, value in zip(rows, [0.1, 0.8], strict=True):
        summary = {"metrics_summary": {"mrr": value}, "total_estimated_cost_usd": value}
        (reports / (row["report_id"] + ".json")).write_text(
            json.dumps({"summary": summary})
        )
    assert _sort_reports(rows, sort, False, reports, ReportManager()) == rows[::-1]


@pytest.mark.parametrize("flags", [[], ["--quiet"], ["--json"]])
@pytest.mark.parametrize("override", [False, True])
def test_run_warns_only_if_no_metrics_after_override(runner, config, flags, override):
    """An answer-only run still saves results; selecting a metric avoids the warning."""
    path = Path(config)
    data = json.loads(path.read_text())
    data["metrics"] = {"generation": []}
    path.write_text(json.dumps(data))

    command = [*flags, "run", config]
    if override:
        command.extend(["--metrics", "exact_match"])
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output

    warning = "No metrics are selected"
    assert warning not in result.stdout
    assert result.stderr.count(warning) == (0 if override else 1)
    if "--json" in flags:
        assert json.loads(result.stdout)["status"] == "success"

    (stored,) = Path("reports").glob("*.json")
    summary = json.loads(stored.read_text())["summary"]
    assert summary["successful_evaluations"] == 2
    assert summary["metrics_summary"] == ({"exact_match": 1.0} if override else {})


def test_empty_metrics_dry_run_does_not_warn_or_execute(runner, config):
    path = Path(config)
    data = json.loads(path.read_text())
    data["metrics"] = {"generation": []}
    path.write_text(json.dumps(data))

    result = runner.invoke(app, ["run", config, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Metrics (0)" in Text.from_ansi(result.stdout).plain
    assert "No metrics are selected" not in Text.from_ansi(result.stderr).plain
    assert not Path("reports").exists()


def test_empty_metrics_variant_run_warns_once(runner, config):
    path = Path(config)
    data = json.loads(path.read_text())
    data["metrics"] = {"generation": []}
    data["variants"] = [
        {"name": "first", "llm": {"model": "mock"}},
        {"name": "second", "llm": {"model": "mock"}},
    ]
    path.write_text(json.dumps(data))

    result = runner.invoke(app, ["--json", "run", config])
    assert result.exit_code == 0, result.output
    assert result.stderr.count("No metrics are selected") == 1
    payload = json.loads(result.stdout)
    assert len(payload["ranking"]) == 2
    for entry in payload["ranking"]:
        saved = json.loads(Path(entry["report_path"]).read_text())
        assert saved["summary"]["successful_evaluations"] == 2
        assert saved["summary"]["metrics_summary"] == {}
