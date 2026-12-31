"""Tests for the benchmark payload allowlist and sample-count checks."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from openagent_eval.benchmarks import (
    MIN_SAMPLE_COUNT,
    BenchmarkConfig,
    BenchmarkPayload,
    build_payload,
    payload_json,
)
from openagent_eval.exceptions.benchmark import BenchmarkPayloadError
from tests.unit.test_benchmarks.helpers import SECRETS, make_report


def test_payload_holds_only_allowlisted_fields(report: dict[str, Any]) -> None:
    payload = build_payload(report, "general_qa")

    assert payload.model_dump(mode="json") == {
        "schema_version": 1,
        "openagent_eval_version": "0.4.11",
        "task": "general_qa",
        "pipeline": "rag",
        "sample_count": 12,
        "metrics": {"context_precision": 0.62, "faithfulness": 0.8},
        "config": {"retriever": "chroma", "top_k": "4-5"},
    }


def test_payload_never_contains_raw_report_data(report: dict[str, Any]) -> None:
    text = payload_json(build_payload(report, "general_qa"))

    for secret in SECRETS:
        assert secret not in text
    for excluded in ("latency", "token_count", "cost_estimate", "my_plugin_metric"):
        assert excluded not in text
    for key in ("question", "answer", "contexts", "results", "path", "model"):
        assert f'"{key}"' not in text


def test_metric_values_are_rounded_to_two_places() -> None:
    report = make_report()
    for i, item in enumerate(report["results"]):
        item["metrics"] = {"faithfulness": 0.123456 + i * 0.0001}

    assert build_payload(report, "code").metrics == {"faithfulness": 0.12}


def test_report_below_minimum_sample_count_is_rejected() -> None:
    report = make_report(items=MIN_SAMPLE_COUNT - 1)

    with pytest.raises(BenchmarkPayloadError, match="at least 10"):
        build_payload(report, "general_qa")


def test_report_at_minimum_sample_count_is_accepted() -> None:
    payload = build_payload(make_report(items=MIN_SAMPLE_COUNT), "general_qa")

    assert payload.sample_count == MIN_SAMPLE_COUNT


def test_sample_count_uses_successful_evaluations_not_total_items() -> None:
    report = make_report(items=12)
    report["summary"]["successful_evaluations"] = 4

    with pytest.raises(BenchmarkPayloadError, match="4 successful"):
        build_payload(report, "general_qa")


def test_sample_count_falls_back_to_results_when_summary_lacks_it() -> None:
    report = make_report(items=11, summary={})

    assert build_payload(report, "general_qa").sample_count == 11


def test_metric_scored_on_too_few_items_is_dropped() -> None:
    report = make_report(items=12)
    for item in report["results"][:3]:
        item["metrics"]["hit_rate"] = 1.0

    assert "hit_rate" not in build_payload(report, "general_qa").metrics


def test_report_with_no_qualifying_metric_is_rejected() -> None:
    report = make_report()
    for item in report["results"]:
        item["metrics"] = {"latency": 10.0, "faithfulness": float("nan")}

    with pytest.raises(BenchmarkPayloadError, match="nothing to submit"):
        build_payload(report, "general_qa")


def test_boolean_metric_values_are_ignored() -> None:
    report = make_report()
    for item in report["results"]:
        item["metrics"]["exact_match"] = True

    assert "exact_match" not in build_payload(report, "general_qa").metrics


def test_unknown_task_label_is_rejected(report: dict[str, Any]) -> None:
    with pytest.raises(BenchmarkPayloadError, match="Unknown task label"):
        build_payload(report, "my secret dataset")


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("chroma", "chroma"),
        ("Qdrant", "qdrant"),
        ("OpenSearch", "opensearch"),
        ("lancedb", "other"),
        ("my-plugin", "other"),
        (None, "other"),
    ],
)
def test_retriever_outside_built_ins_is_sent_as_other(
    provider: object, expected: str
) -> None:
    report = make_report()
    report["config"]["retriever"]["provider"] = provider

    assert build_payload(report, "general_qa").config.retriever == expected


@pytest.mark.parametrize(
    ("k", "bucket"),
    [
        (1, "1-3"),
        (3, "1-3"),
        (4, "4-5"),
        (10, "6-10"),
        (20, "11-20"),
        (50, "21+"),
        (0, None),
        ("5", None),
        (True, None),
    ],
)
def test_top_k_is_bucketed(k: object, bucket: str | None) -> None:
    report = make_report()
    report["config"]["retriever"]["settings"] = {"k": k}

    assert build_payload(report, "general_qa").config.top_k == bucket


def test_malformed_version_is_replaced() -> None:
    report = make_report(metadata={"version": "../../etc/passwd"})

    assert build_payload(report, "general_qa").openagent_eval_version == "unknown"


def test_agent_pipeline_is_kept() -> None:
    report = make_report()
    report["config"]["pipeline"] = "agent"

    assert build_payload(report, "general_qa").pipeline == "agent"


def test_report_without_config_still_builds() -> None:
    report = make_report(config=None)

    payload = build_payload(report, "other")

    assert payload.config == BenchmarkConfig(retriever="other", top_k="4-5")


def test_schema_rejects_extra_fields_and_unlisted_metrics() -> None:
    base: dict[str, Any] = {
        "openagent_eval_version": "0.4.11",
        "task": "general_qa",
        "pipeline": "rag",
        "sample_count": 10,
        "metrics": {"faithfulness": 0.5},
        "config": {"retriever": "chroma"},
    }
    BenchmarkPayload(**base)

    with pytest.raises(ValidationError):
        BenchmarkPayload(**base, run_name="x")
    with pytest.raises(ValidationError):
        BenchmarkPayload(**{**base, "metrics": {"latency": 1.0}})
    with pytest.raises(ValidationError):
        BenchmarkPayload(**{**base, "sample_count": 9})


def test_payload_json_is_stable(report: dict[str, Any]) -> None:
    text = payload_json(build_payload(report, "general_qa"))

    assert json.loads(text)["schema_version"] == 1
    assert text == payload_json(build_payload(report, "general_qa"))


def test_unset_k_counts_as_the_pipeline_default_of_five() -> None:
    report = make_report()
    report["config"]["retriever"]["settings"] = {}

    assert build_payload(report, "general_qa").config.top_k == "4-5"


def test_failed_items_are_left_out_of_metric_counts_and_means() -> None:
    report = make_report(items=15)
    report["summary"]["successful_evaluations"] = 10
    for item in report["results"][:10]:
        item["metrics"] = {"faithfulness": 0.9, "hit_rate": 1.0}
    for item in report["results"][5:10]:
        del item["metrics"]["hit_rate"]
    for item in report["results"][10:]:
        item["metrics"] = {"faithfulness": 0.0, "hit_rate": 0.0}
        item["metadata"] = {"failed": True}

    metrics = build_payload(report, "general_qa").metrics

    assert metrics == {"faithfulness": 0.9}


def test_fallback_sample_count_skips_failed_items() -> None:
    report = make_report(items=12, summary={})
    for item in report["results"][:5]:
        item["metadata"] = {"failed": True}

    with pytest.raises(BenchmarkPayloadError, match="7 successful"):
        build_payload(report, "general_qa")


def test_crashed_metric_scores_are_left_out() -> None:
    """A metric that raised holds a placeholder 0.0, not a measurement."""
    report = make_report(items=12)
    for i, item in enumerate(report["results"]):
        item["metrics"] = {"faithfulness": 0.5, "hallucination": 0.0, "mrr": 1.0}
        item["metadata"] = {"metric_errors": {"hallucination": "judge down"}}
        if i == 0:
            item["metrics"]["mrr"] = 0.0
            item["metadata"]["metric_errors"]["mrr"] = "boom"

    assert build_payload(report, "general_qa").metrics == {
        "faithfulness": 0.5,
        "mrr": 1.0,
    }


def test_items_without_retrieval_are_left_out() -> None:
    """They were answered from dataset context, not by the named retriever."""
    report = make_report(items=12)
    for i, item in enumerate(report["results"]):
        item["metrics"] = {"faithfulness": 0.0 if i < 2 else 1.0}
        item["metadata"] = {"retrieval_error": "store down" if i < 2 else None}

    payload = build_payload(report, "general_qa")

    assert payload.sample_count == 10
    assert payload.metrics == {"faithfulness": 1.0}


def test_run_with_a_broken_retriever_is_rejected() -> None:
    report = make_report(items=12)
    for item in report["results"]:
        item["metadata"] = {"retrieval_error": "store down"}

    with pytest.raises(BenchmarkPayloadError, match="retrieval failed for 12"):
        build_payload(report, "general_qa")


def test_crashed_scores_do_not_count_towards_the_metric_minimum() -> None:
    report = make_report(items=12)
    for i, item in enumerate(report["results"]):
        item["metrics"] = {"faithfulness": 0.5, "mrr": 0.0 if i < 3 else 1.0}
        item["metadata"] = {"metric_errors": {"mrr": "boom"} if i < 3 else {}}

    assert build_payload(report, "general_qa").metrics == {"faithfulness": 0.5}


def test_agent_runs_do_not_name_a_retriever() -> None:
    """The saved config holds a default retriever that agent runs never use."""
    report = make_report()
    report["config"]["pipeline"] = "agent"

    payload = build_payload(report, "customer_support")

    assert payload.pipeline == "agent"
    assert payload.config == BenchmarkConfig(retriever="other", top_k=None)
