"""Tests for handing a confirmed payload to the browser."""

from __future__ import annotations

import webbrowser
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from openagent_eval.benchmarks import (
    BENCHMARK_ISSUE_URL,
    build_issue_url,
    build_payload,
    submit,
)
from openagent_eval.exceptions.benchmark import BenchmarkSubmissionError


def test_issue_url_targets_only_the_benchmarks_repository(
    report: dict[str, Any],
) -> None:
    url = build_issue_url(build_payload(report, "general_qa"))

    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == BENCHMARK_ISSUE_URL
    assert BENCHMARK_ISSUE_URL == (
        "https://github.com/OpenAgentHQ/openagent-eval-benchmarks/issues/new"
    )
    query = parse_qs(parts.query)
    assert set(query) == {"title", "body"}
    assert '"task": "general_qa"' in query["body"][0]
    assert "public" in query["body"][0]


def test_submit_opens_the_issue_url(report: dict[str, Any]) -> None:
    payload = build_payload(report, "general_qa")
    opened: list[str] = []

    url = submit(payload, open_url=lambda u: opened.append(u) or True)

    assert opened == [url] == [build_issue_url(payload)]


def test_submit_reports_url_when_no_browser_opens(report: dict[str, Any]) -> None:
    payload = build_payload(report, "general_qa")

    with pytest.raises(BenchmarkSubmissionError) as excinfo:
        submit(payload, open_url=lambda _u: False)

    assert excinfo.value.details["url"] == build_issue_url(payload)


def test_submit_wraps_browser_errors(report: dict[str, Any]) -> None:
    def broken(_url: str) -> bool:
        raise webbrowser.Error("no runnable browser")

    with pytest.raises(BenchmarkSubmissionError, match="no runnable browser"):
        submit(build_payload(report, "general_qa"), open_url=broken)
