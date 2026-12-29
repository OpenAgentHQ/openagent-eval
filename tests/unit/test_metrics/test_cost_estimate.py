"""Tests for providers/pricing.py, CostEstimateMetric, and report cost summaries."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
    RetrieverConfig,
)
from openagent_eval.core.engine import Engine
from openagent_eval.metrics import METRIC_REGISTRY, CostEstimateMetric, get_metric
from openagent_eval.metrics.cost.tokens import (
    COST_PER_1M_TOKENS as TOKENS_COST_TABLE,
)
from openagent_eval.providers.models import LLMResponse, TokenUsage
from openagent_eval.providers.pricing import (
    MODEL_PRICING,
    ModelPricing,
    estimate_cost_usd,
    get_model_pricing,
    pricing_as_per_1m_table,
)
from openagent_eval.reports.html import HTMLReport
from openagent_eval.reports.json_report import JSONReport
from openagent_eval.reports.markdown import MarkdownReport
from openagent_eval.reports.terminal import TerminalReport


class TestPricingTable:
    """Tests for openagent_eval.providers.pricing."""

    def test_exact_lookup_is_case_insensitive(self) -> None:
        pricing = get_model_pricing("OpenAI", "GPT-4O")
        assert pricing == ModelPricing(prompt_per_1k=0.0025, completion_per_1k=0.01)

    @pytest.mark.parametrize(
        ("provider", "model", "prompt", "completion"),
        [
            ("gemini", "gemini-3.5-flash-lite", 0.0003, 0.0025),
            ("gemini", "gemini-4-neon", 0.003, 0.015),
            ("openrouter", "anthropic/claude-sonnet-4.6", 0.003, 0.015),
        ],
    )
    def test_init_model_rates(
        self, provider: str, model: str, prompt: float, completion: float
    ) -> None:
        assert get_model_pricing(provider, model) == ModelPricing(prompt, completion)

    def test_gemini_flash_rate_change_without_restart(self) -> None:
        model = "gemini-3.6-flash"
        with patch("openagent_eval.providers.pricing.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
            assert estimate_cost_usd(1000, 500, "gemini", model) == pytest.approx(
                0.002625
            )
            assert pricing_as_per_1m_table()["gemini"][model]["input"] == 0.75

            clock.now.return_value = datetime(2027, 1, 1, tzinfo=UTC)
            assert estimate_cost_usd(1000, 500, "gemini", model) == pytest.approx(
                0.00525
            )
            assert pricing_as_per_1m_table()["gemini"][model]["input"] == 1.5
            clock.now.assert_called_with(UTC)

    def test_snapshot_suffix_falls_back_to_longest_prefix(self) -> None:
        pricing = get_model_pricing("openai", "gpt-4o-2024-08-06")
        assert pricing == MODEL_PRICING[("openai", "gpt-4o")]

    def test_provider_snapshot_formats_keep_base_rate(self) -> None:
        assert (
            get_model_pricing("anthropic", "claude-3-haiku-20240307")
            == (MODEL_PRICING[("anthropic", "claude-3-haiku")])
        )
        assert (
            get_model_pricing("gemini", "gemini-1.5-pro-002")
            == (MODEL_PRICING[("gemini", "gemini-1.5-pro")])
        )

    @pytest.mark.parametrize(
        "model",
        ["o3-pro", "gpt-4o-audio-preview", "gpt-4o-latest", "gemini-2.5-pro-exp"],
    )
    def test_non_snapshot_variants_are_unpriced(self, model: str) -> None:
        provider = "gemini" if model.startswith("gemini") else "openai"
        assert get_model_pricing(provider, model) is None

    def test_openrouter_delegates_to_upstream_vendor_pricing(self) -> None:
        pricing = get_model_pricing("openrouter", "openai/gpt-4.1")
        assert pricing == MODEL_PRICING[("openai", "gpt-4.1")]

    def test_local_and_mock_providers_are_zero_cost(self) -> None:
        assert get_model_pricing("ollama", "llama3.2") == ModelPricing(0.0, 0.0)
        assert get_model_pricing("mock", "mock-model") == ModelPricing(0.0, 0.0)

    def test_unknown_provider_or_model_returns_none(self) -> None:
        assert get_model_pricing("custom-cloud", "unknown-1") is None
        assert get_model_pricing("", "gpt-4o") is None

    def test_estimate_cost_usd_calculation_and_clamping(self) -> None:
        # 1,000 prompt tokens * $0.0025/1K + 500 completion tokens * $0.01/1K = $0.0075
        cost = estimate_cost_usd(1000, 500, provider="openai", model="gpt-4o")
        assert cost == pytest.approx(0.0075)
        assert estimate_cost_usd(-50, 0, provider="openai", model="gpt-4o") == 0.0
        assert estimate_cost_usd(1000, 1000, provider="unknown", model="x") == 0.0

    def test_legacy_per_1m_table_is_derived_from_pricing_table(self) -> None:
        assert TOKENS_COST_TABLE["openai"]["gpt-4o"] == {
            "input": 2.50,
            "output": 10.00,
        }


class TestCostEstimateMetric:
    """Tests for CostEstimateMetric."""

    def test_registered_in_metric_registry(self) -> None:
        assert "cost_estimate" in METRIC_REGISTRY
        assert get_metric("cost_estimate") is CostEstimateMetric

    def test_invalid_budget_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            CostEstimateMetric(max_cost_usd=0.0)

    def test_known_model_returns_dollar_cost_and_rates(self) -> None:
        metric = CostEstimateMetric(max_cost_usd=1.0)
        result = metric.evaluate(
            prompt_tokens=2000,
            completion_tokens=1000,
            provider="openai",
            model="gpt-4o",
        )
        # 2 * 0.0025 + 1 * 0.01 = 0.015
        assert result.metadata["estimated_cost_usd"] == pytest.approx(0.015)
        assert result.metadata["pricing_found"] is True
        assert result.metadata["prompt_per_1k_usd"] == pytest.approx(0.0025)
        assert result.metadata["completion_per_1k_usd"] == pytest.approx(0.01)
        assert result.score == pytest.approx(0.985)
        assert "$0.015000" in result.reason

    def test_unknown_model_is_not_scored(self, caplog) -> None:
        metric = CostEstimateMetric()
        with caplog.at_level("WARNING"):
            result = metric.evaluate(
                prompt_tokens=100,
                completion_tokens=50,
                provider="unknown",
                model="mystery-model-for-test",
            )
        assert result.metadata["pricing_found"] is False
        assert result.metadata["estimated_cost_usd"] is None
        assert result.metadata["skipped"] is True
        assert "mystery-model-for-test" in caplog.text

    def test_paid_model_without_usage_is_not_scored(self) -> None:
        result = CostEstimateMetric().evaluate(
            prompt_tokens=0, completion_tokens=0, provider="openai", model="gpt-4o"
        )
        assert result.metadata["skipped"] is True
        assert result.metadata["estimated_cost_usd"] is None

    def test_free_provider_is_scored_at_zero_cost(self) -> None:
        result = CostEstimateMetric().evaluate(
            prompt_tokens=0, completion_tokens=0, provider="mock", model="mock"
        )
        assert "skipped" not in result.metadata
        assert result.score == 1.0

    def test_cached_answer_costs_nothing(self) -> None:
        result = CostEstimateMetric().evaluate(
            prompt_tokens=0,
            completion_tokens=0,
            provider="openai",
            model="gpt-4o",
            cached=True,
        )
        assert "skipped" not in result.metadata
        assert result.metadata["estimated_cost_usd"] == 0.0
        assert result.score == 1.0


class _PricedStubLLM:
    name = "openai"
    model_name = "gpt-4o"

    async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
        del prompt
        return LLMResponse(
            content="Paris",
            model=self.model_name,
            provider=self.name,
            usage=TokenUsage(
                prompt_tokens=1000, completion_tokens=500, total_tokens=1500
            ),
            latency_ms=12.0,
        )


class _StubRetriever:
    name = "mock"

    async def retrieve(self, query: str, **_: Any) -> list[Any]:
        del query
        return []


class TestEndToEndReportDollarCost:
    """Tests that Engine runs propagate dollar cost into all report formats."""

    @pytest.mark.asyncio
    async def test_engine_and_reports_surface_estimated_cost(self) -> None:
        config = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="openai", model="gpt-4o"),
            retriever=RetrieverConfig(provider="mock"),
            metrics=MetricsConfig(
                retrieval=[],
                generation=["exact_match"],
                performance=["latency"],
                cost=["token_count", "cost_estimate"],
            ),
        )
        dataset = [
            {
                "question": "Capital of France?",
                "ground_truth": "Paris",
                "context": "Paris is the capital of France.",
            },
            {
                "question": "Capital of France again?",
                "ground_truth": "Paris",
                "context": "Paris is the capital of France.",
            },
        ]

        engine = Engine(
            config,
            retriever=_StubRetriever(),
            llm=_PricedStubLLM(),
        )
        try:
            eval_report = await engine.run(dataset)
        finally:
            engine.shutdown()

        # 2 items * $0.0075/item = $0.0150
        assert eval_report.summary["total_tokens"] == 3000
        assert eval_report.summary["total_estimated_cost_usd"] == pytest.approx(0.015)

        parsed_json = json.loads(JSONReport().generate(eval_report))
        assert parsed_json["summary"]["total_estimated_cost_usd"] == pytest.approx(
            0.015
        )

        md = MarkdownReport().generate(eval_report)
        assert "Estimated Cost (USD)" in md
        assert "$0.0150" in md

        term = TerminalReport().generate(eval_report)
        assert "Estimated cost:" in term
        assert "$0.0150" in term

        html = HTMLReport().generate(eval_report)
        assert "Estimated Cost" in html
        assert "$0.0150" in html
        assert "Total Tokens" in html
        assert "3000" in html

    @pytest.mark.asyncio
    async def test_empty_dataset_reports_zero_estimated_cost(self) -> None:
        config = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="mock", model="mock"),
            retriever=RetrieverConfig(provider="mock"),
            metrics=MetricsConfig(retrieval=[], generation=[], performance=[], cost=[]),
        )
        engine = Engine(config, retriever=_StubRetriever(), llm=_PricedStubLLM())
        try:
            eval_report = await engine.run([])
        finally:
            engine.shutdown()
        assert eval_report.summary["total_estimated_cost_usd"] == 0.0


class _UnpricedStubLLM(_PricedStubLLM):
    model_name = "brand-new-model"


class _NoUsageStubLLM(_PricedStubLLM):
    async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
        del prompt
        return LLMResponse(
            content="Paris",
            model=self.model_name,
            provider=self.name,
            usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            latency_ms=12.0,
        )


def _cost_config(model: str) -> Config:
    return Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="openai", model=model),
        retriever=RetrieverConfig(provider="mock"),
        metrics=MetricsConfig(
            retrieval=[], generation=["exact_match"], performance=[], cost=[]
        ),
    )


_ONE_ITEM = [{"question": "Capital of France?", "ground_truth": "Paris"}]


class TestUnknownCost:
    """Unknown pricing or missing usage must not be reported as a known $0."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("llm_cls", [_UnpricedStubLLM, _NoUsageStubLLM])
    async def test_unknown_cost_is_reported_as_unknown(self, llm_cls: type) -> None:
        llm = llm_cls()
        engine = Engine(
            _cost_config(llm.model_name), retriever=_StubRetriever(), llm=llm
        )
        try:
            eval_report = await engine.run(_ONE_ITEM)
        finally:
            engine.shutdown()

        assert eval_report.summary["total_estimated_cost_usd"] is None
        assert eval_report.summary["unpriced_items"] == 1
        item = eval_report.result.results[0]
        assert item.metadata["estimated_cost_usd"] is None

        parsed = json.loads(JSONReport().generate(eval_report))["summary"]
        assert "total_estimated_cost_usd" not in parsed
        assert parsed["unpriced_items"] == 1
        for text in (
            MarkdownReport().generate(eval_report),
            TerminalReport().generate(eval_report),
            HTMLReport().generate(eval_report),
        ):
            assert "Unknown (1 items unpriced)" in text
            assert "$0.0000" not in text

    def test_partial_total_is_marked(self) -> None:
        summary = {"total_estimated_cost_usd": 0.0075, "unpriced_items": 2}
        assert (
            MarkdownReport._format_cost_summary(summary)
            == "$0.007500 (partial, 2 items unpriced)"
        )


class TestCostGateWithUnknownPrices:
    """Unpriced items must not pull the cost score toward a perfect 1.0."""

    @pytest.mark.asyncio
    async def test_unpriced_items_are_left_out_of_the_cost_average(self) -> None:
        from openagent_eval.core.pipeline import Pipeline

        config = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="openai", model="gpt-4o"),
            retriever=RetrieverConfig(provider="mock"),
            metrics=MetricsConfig(
                retrieval=[], generation=[], performance=[], cost=["cost_estimate"]
            ),
        )
        metric = CostEstimateMetric(max_cost_usd=0.01)
        priced = Pipeline(
            config,
            retriever=_StubRetriever(),
            llm=_PricedStubLLM(),
            metrics=[("cost_estimate", metric)],
        )
        unpriced = Pipeline(
            config,
            retriever=_StubRetriever(),
            llm=_UnpricedStubLLM(),
            metrics=[("cost_estimate", metric)],
        )

        priced_result = await priced.execute(_ONE_ITEM)
        unpriced_result = await unpriced.execute(_ONE_ITEM)

        # $0.0075 against a $0.01 budget scores 0.25.
        assert priced_result.summary["metrics"]["cost_estimate"] == pytest.approx(0.25)
        assert "cost_estimate" not in unpriced_result.summary["metrics"]
        assert unpriced_result.summary["skipped_metrics"] == {"cost_estimate": 1}
        item = unpriced_result.results[0]
        assert "cost_estimate" not in item.metrics
        assert "no price on file" in item.metadata["metric_skipped"]["cost_estimate"]
