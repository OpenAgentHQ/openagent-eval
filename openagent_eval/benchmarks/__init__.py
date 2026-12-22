"""Opt-in community benchmark submissions (RFC 0001).

Nothing here runs during ``oaeval run``. A payload is only built when a user
runs ``oaeval benchmark preview`` or ``oaeval benchmark submit``.
"""

from openagent_eval.benchmarks.payload import build_payload
from openagent_eval.benchmarks.schema import (
    ALLOWED_METRICS,
    BENCHMARK_REPOSITORY,
    MIN_SAMPLE_COUNT,
    SCHEMA_VERSION,
    TASK_LABELS,
    BenchmarkConfig,
    BenchmarkPayload,
)
from openagent_eval.benchmarks.submission import (
    BENCHMARK_ISSUE_URL,
    build_issue_url,
    payload_json,
    submit,
)

__all__ = [
    "ALLOWED_METRICS",
    "BENCHMARK_ISSUE_URL",
    "BENCHMARK_REPOSITORY",
    "MIN_SAMPLE_COUNT",
    "SCHEMA_VERSION",
    "TASK_LABELS",
    "BenchmarkConfig",
    "BenchmarkPayload",
    "build_issue_url",
    "build_payload",
    "payload_json",
    "submit",
]
