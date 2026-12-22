"""Hand a confirmed benchmark payload to the user's browser.

OpenAgent Eval makes no network request to submit. It opens a pre-filled
issue form in the benchmarks repository, and the user files it from their
own GitHub account. The payload is in the form's URL, so GitHub receives it
as soon as the browser loads the form; it becomes public only once the user
files the issue.
"""

from __future__ import annotations

import json
import webbrowser
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from openagent_eval.benchmarks.schema import BENCHMARK_REPOSITORY, BenchmarkPayload
from openagent_eval.exceptions.benchmark import BenchmarkSubmissionError

if TYPE_CHECKING:
    from collections.abc import Callable

#: The only destination submissions are prepared for.
BENCHMARK_ISSUE_URL = f"https://github.com/{BENCHMARK_REPOSITORY}/issues/new"


def payload_json(payload: BenchmarkPayload) -> str:
    """The exact JSON document a submission contains."""
    return json.dumps(payload.model_dump(mode="json"), indent=2, sort_keys=True)


def build_issue_url(payload: BenchmarkPayload) -> str:
    """Build the pre-filled issue URL for one payload."""
    title = f"Benchmark: {payload.task}, {payload.pipeline}, {payload.config.retriever}"
    body = (
        "Submitted with `oaeval benchmark submit`. This entry is public.\n\n"
        f"```json\n{payload_json(payload)}\n```\n"
    )
    return f"{BENCHMARK_ISSUE_URL}?{urlencode({'title': title, 'body': body})}"


def submit(
    payload: BenchmarkPayload,
    open_url: Callable[[str], bool] = webbrowser.open,
) -> str:
    """Open the pre-filled issue form for a payload the user confirmed.

    Args:
        payload: The validated payload.
        open_url: Opens a URL and reports whether it worked. Injected for tests.

    Returns:
        The issue URL that was opened.

    Raises:
        BenchmarkSubmissionError: If no browser could be opened. The URL is in
            the error details so the user can open it themselves.
    """
    url = build_issue_url(payload)
    try:
        opened = open_url(url)
    except (webbrowser.Error, OSError) as exc:
        raise BenchmarkSubmissionError(
            message=f"Could not open a browser: {exc}", details={"url": url}
        ) from exc
    if not opened:
        raise BenchmarkSubmissionError(
            message="Could not open a browser", details={"url": url}
        )
    return url
