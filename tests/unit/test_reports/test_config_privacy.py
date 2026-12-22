"""Credentials in provider settings must stay out of report snapshots."""

import json

from openagent_eval.cli.commands.report import _output_json_report
from openagent_eval.reports.json_report import JSONReport
from openagent_eval.reports.manager import ReportManager


def test_report_config_omits_private_settings(evaluation_report, tmp_path, capsys):
    config = evaluation_report.config
    marker = "example-private-value"
    config.retriever.settings = {
        "api_key": marker,
        "headers": {"Authorization": marker},
        "url": f"https://example.invalid/search?key={marker}",
        "custom": {"auth": marker},
        "k": 3,
    }
    original = config.model_dump()
    manager = ReportManager()
    saved = manager.save_report(evaluation_report, tmp_path)
    data = json.loads(saved.read_text(encoding="utf-8"))
    export = JSONReport().generate(evaluation_report)
    _output_json_report(evaluation_report, {"configuration": original})
    displayed = capsys.readouterr().out
    assert marker not in json.dumps(data)
    assert marker not in export
    assert marker not in displayed
    assert manager.reconstruct(data).config.retriever.settings["k"] == 3
    assert config.model_dump() == original
