"""Report builders for community benchmark tests."""

from __future__ import annotations

from typing import Any

SECRETS = (
    "What is our Q3 revenue?",
    "Revenue was $4.2M",
    "/home/alice/private/contexts.txt",
    "sk-test-secret-key-123",
    "alice-production-run",
)


def make_report(items: int = 12, **overrides: Any) -> dict[str, Any]:
    """A saved report holding raw data that must never be submitted."""
    results = [
        {
            "question": SECRETS[0],
            "answer": SECRETS[1],
            "ground_truth": SECRETS[1],
            "contexts": [SECRETS[2]],
            "metrics": {
                "faithfulness": 0.8,
                "context_precision": 0.5 + (i % 2) * 0.25,
                "latency": 123.4,
                "token_count": 512,
                "cost_estimate": 0.01,
                "my_plugin_metric": 0.9,
            },
            "metadata": {"run_name": SECRETS[4]},
        }
        for i in range(items)
    ]
    report: dict[str, Any] = {
        "report_id": SECRETS[4],
        "created_at": "2026-12-22T10:00:00+00:00",
        "config": {
            "dataset": {"path": SECRETS[2]},
            "llm": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "api_key": SECRETS[3],
            },
            "retriever": {"provider": "chromadb", "settings": {"k": 5}},
            "pipeline": "rag",
        },
        "summary": {"successful_evaluations": items, "metrics_summary": {}},
        "metadata": {"version": "0.4.11", "run_name": SECRETS[4]},
        "results": results,
        "errors": [],
    }
    report.update(overrides)
    return report
