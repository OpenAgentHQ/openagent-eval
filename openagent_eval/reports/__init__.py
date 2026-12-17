"""Report generation for OpenAgent Eval.

This package provides multiple report formats for evaluation results:
- Terminal (Rich): Styled console output
- Markdown: Structured .md files
- HTML: Styled web pages via Jinja2
- JSON: Machine-readable structured data
- Comparison: Side-by-side experiment comparison, or a ranking of 2+ runs
"""

from openagent_eval.reports.base import (
    ExperimentComparison,
    FailureInfo,
    MultiExperimentComparison,
    ReportConfig,
    ReportGenerator,
    ReportInput,
)
from openagent_eval.reports.comparison import (
    ComparisonReport,
    RankedExperiment,
    rank_experiments,
)
from openagent_eval.reports.html import HTMLReport
from openagent_eval.reports.json_report import JSONReport
from openagent_eval.reports.markdown import MarkdownReport
from openagent_eval.reports.terminal import TerminalReport

__all__ = [
    "ReportGenerator",
    "ReportConfig",
    "ReportInput",
    "FailureInfo",
    "ExperimentComparison",
    "MultiExperimentComparison",
    "RankedExperiment",
    "rank_experiments",
    "TerminalReport",
    "MarkdownReport",
    "HTMLReport",
    "JSONReport",
    "ComparisonReport",
]
