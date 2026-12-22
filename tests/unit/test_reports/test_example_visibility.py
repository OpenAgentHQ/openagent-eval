"""The include_examples option applies to every rendered format."""

import json

from rich.console import Console

from openagent_eval.reports.html import HTMLReport
from openagent_eval.reports.json_report import JSONReport
from openagent_eval.reports.markdown import MarkdownReport
from openagent_eval.reports.terminal import TerminalReport


def test_omit_examples(evaluation_report):
    evaluation_report.config.report.include_examples = False
    question = evaluation_report.result.results[0].question
    assert json.loads(JSONReport().generate(evaluation_report))["results"] == []
    for generator in (HTMLReport(), MarkdownReport()):
        assert question not in generator.generate(evaluation_report)
    console = Console(width=120)
    with console.capture() as output:
        TerminalReport(console=console).print_report(evaluation_report)
    assert question not in output.get()
