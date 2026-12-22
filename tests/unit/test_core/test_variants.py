"""Tests for multi-variant runs and N-way ranking (#356)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
    RetrieverConfig,
    VariantConfig,
)
from openagent_eval.core.engine import Engine
from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.core.variants import (
    VariantRunError,
    run_variants,
    variant_configs,
)
from openagent_eval.exceptions import ConfigurationError
from openagent_eval.providers.models import LLMResponse, TokenUsage
from openagent_eval.reports.base import MultiExperimentComparison
from openagent_eval.reports.comparison import ComparisonReport, rank_experiments


class _FixedLLM:
    """Answers every question with the same text."""

    name = "mock"

    def __init__(self, answer: str, model: str) -> None:
        self.answer = answer
        self.model_name = model

    async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
        return LLMResponse(
            content=self.answer,
            model=self.model_name,
            provider=self.name,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1.0,
        )


def _config(variants: list[dict[str, Any]], **overrides: Any) -> Config:
    values: dict[str, Any] = {
        "dataset": DatasetConfig(path="unused.json"),
        "llm": LLMConfig(provider="mock", model="base", temperature=0.2),
        "retriever": RetrieverConfig(provider="mock"),
        "metrics": MetricsConfig(
            retrieval=[], generation=["exact_match"], performance=[], cost=[]
        ),
        "parallel": False,
        "variants": variants,
    }
    values.update(overrides)
    return Config(**values)


def _result(*scores: dict[str, float], errors: int = 0) -> PipelineResult:
    return PipelineResult(
        results=[EvaluationResult(question="q", answer="a", metrics=s) for s in scores],
        errors=[{"error": "x"}] * errors,
    )


class TestVariantConfig:
    def test_variants_override_nested_sections(self) -> None:
        config = _config(
            [
                {"name": "base"},
                {"name": "bigger", "llm": {"model": "big"}, "max_workers": 8},
            ]
        )
        built = dict(variant_configs(config))

        assert built["base"].llm.model == "base"
        assert built["bigger"].llm.model == "big"
        assert built["bigger"].llm.provider == "mock"  # merged, not replaced
        assert built["bigger"].llm.temperature == 0.2
        assert built["bigger"].max_workers == 8
        assert built["bigger"].variants == []
        assert config.variants[1].overrides == {
            "llm": {"model": "big"},
            "max_workers": 8,
        }

    def test_api_keys_survive_the_merge(self) -> None:
        config = _config(
            [{"name": "a"}, {"name": "b"}],
            llm=LLMConfig(provider="openai", model="m", api_key="sk-test-1234567890"),
        )
        built = dict(variant_configs(config))

        assert built["b"].llm.api_key is not None
        assert built["b"].llm.api_key.get_secret_value() == "sk-test-1234567890"

    @pytest.mark.parametrize(
        ("variants", "message"),
        [
            ([{"name": "only"}], "at least two"),
            ([{"name": "a"}, {"name": "a"}], "unique: a"),
            ([{"name": "a"}, {"name": "b", "metrics": {}}], "can't override metrics"),
            ([{"name": "a"}, {"name": "b", "dataset": {}}], "can't override dataset"),
            ([{"name": "a"}, {"name": "bad name"}], "pattern"),
            ([{"name": "a"}, {"llm": {}}], "name"),
        ],
    )
    def test_invalid_variant_lists(
        self, variants: list[dict[str, Any]], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            _config(variants)

    def test_invalid_merged_config_names_the_variant(self) -> None:
        config = _config([{"name": "a"}, {"name": "hot", "llm": {"temperature": 9}}])

        with pytest.raises(ConfigurationError, match="Variant 'hot'.*llm.temperature"):
            variant_configs(config)

    @pytest.mark.parametrize("key", ["retreiver", "agnet"])
    def test_unknown_override_keys_are_rejected(self, key: str) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _config([{"name": "a"}, {"name": "b", key: {"settings": {"k": 1}}}])

        message = str(excinfo.value)
        assert f"variant 'b' has unknown key(s) {key}" in message
        assert "a variant can override cache, cache_backend, cache_dir" in message
        assert "retriever" in message

    def test_a_new_provider_replaces_the_section(self) -> None:
        config = _config(
            [
                {"name": "same", "retriever": {"provider": "mock", "settings": {}}},
                {"name": "other", "retriever": {"provider": "bm25"}},
            ],
            retriever=RetrieverConfig(
                provider="mock", settings={"collection": "docs", "k": 7}
            ),
        )
        built = dict(variant_configs(config))

        assert built["same"].retriever.settings == {"collection": "docs", "k": 7}
        assert built["other"].retriever.provider == "bm25"
        assert built["other"].retriever.settings == {}

    def test_a_new_llm_provider_doesnt_keep_the_base_settings(self) -> None:
        config = _config(
            [{"name": "a"}, {"name": "b", "llm": {"provider": "openai", "model": "m"}}]
        )
        built = dict(variant_configs(config))

        assert built["a"].llm.temperature == 0.2
        assert built["b"].llm.provider == "openai"
        assert (
            built["b"].llm.temperature == LLMConfig(provider="x", model="m").temperature
        )

    def test_no_variants(self) -> None:
        with pytest.raises(ConfigurationError, match="No variants"):
            variant_configs(_config([]))

    def test_variant_config_is_exported(self) -> None:
        assert VariantConfig(name="x", llm={"model": "m"}).overrides == {
            "llm": {"model": "m"}
        }


class TestRanking:
    def test_ranks_by_mean_of_common_metrics(self) -> None:
        ranked = rank_experiments(
            ["a", "b", "c"],
            [
                {"m1": 0.5, "m2": 0.5, "only_a": 1.0},
                {"m1": 0.9, "m2": 0.7},
                {"m1": 0.1, "m2": 0.3},
            ],
            [0, 0, 0],
            [2, 2, 2],
        )

        assert [r.name for r in ranked] == ["b", "a", "c"]
        assert [r.rank for r in ranked] == [1, 2, 3]
        assert ranked[0].overall == pytest.approx(0.8)
        # only_a isn't scored by every variant, so it isn't in the overall.
        assert ranked[1].overall == pytest.approx(0.5)

    def test_ties_share_a_rank_and_errors_break_ties(self) -> None:
        ranked = rank_experiments(
            ["a", "b", "c"],
            [{"m": 0.5}, {"m": 0.5}, {"m": 0.5}],
            [1, 0, 0],
            [2, 2, 2],
        )

        assert [(r.name, r.rank) for r in ranked] == [("b", 1), ("c", 1), ("a", 3)]

    def test_no_common_metrics(self) -> None:
        ranked = rank_experiments(["a", "b"], [{"x": 1.0}, {"y": 1.0}], [0, 0], [1, 1])

        assert all(r.overall is None for r in ranked)
        assert [r.name for r in ranked] == ["a", "b"]

    def test_report_renders_ranking_and_metrics(self) -> None:
        comparison = MultiExperimentComparison(
            names=["base", "tuned", "cheap"],
            results=[
                _result({"exact_match": 0.5}, {"exact_match": 0.5}),
                _result({"exact_match": 1.0}, {"exact_match": 1.0}),
                _result({"exact_match": 0.0}, {"exact_match": 1.0}, errors=1),
            ],
        )
        text = ComparisonReport().generate(comparison)

        assert "Variant Comparison Report" in text
        assert ">> WINNER: tuned" in text
        ranking = text.split("RANKING")[1].split("METRICS")[0]
        assert ranking.index("tuned") < ranking.index("base") < ranking.index("cheap")
        assert "1/2" in ranking
        assert "1.0000*" in text

    def test_report_says_when_nothing_is_comparable(self) -> None:
        comparison = MultiExperimentComparison(
            names=["a", "b"], results=[_result({"x": 1.0}), _result({"y": 1.0})]
        )
        text = ComparisonReport().generate(comparison)

        assert "no winner" in text
        assert "(not in overall)" in text

    def test_names_and_results_must_match(self) -> None:
        with pytest.raises(ValueError, match="2 names for 1 results"):
            MultiExperimentComparison(names=["a", "b"], results=[_result()])

    def test_two_way_report_is_unchanged(self) -> None:
        from openagent_eval.reports.base import ExperimentComparison

        text = ComparisonReport().generate(
            ExperimentComparison(
                baseline_name="old",
                experiment_name="new",
                baseline_results=_result({"m": 0.2}),
                experiment_results=_result({"m": 0.4}),
            )
        )
        assert "Experiment Comparison Report" in text
        assert ">> WINNER: new" in text


class TestRunVariants:
    async def test_each_variant_runs_on_the_same_items_and_is_ranked(self) -> None:
        answers = {"good": "Paris", "half": "Paris", "bad": "Lyon"}
        seen: list[tuple[str, str]] = []

        def factory(name: str, config: Config) -> Engine:
            seen.append((name, config.llm.model))
            answer = answers[name]
            if name == "half":
                return Engine(config, llm=_HalfLLM(), retriever=None)
            return Engine(
                config, llm=_FixedLLM(answer, config.llm.model), retriever=None
            )

        config = _config(
            [
                {"name": "bad", "llm": {"model": "small"}},
                {"name": "good", "llm": {"model": "large"}},
                {"name": "half"},
            ]
        )
        items = [
            {"question": "Capital of France?", "ground_truth": "Paris"},
            {"question": "Capital of France, again?", "ground_truth": "Paris"},
        ]
        run = await run_variants(config, items, engine_factory=factory)

        assert seen == [("bad", "small"), ("good", "large"), ("half", "base")]
        assert list(run.reports) == ["bad", "good", "half"]
        assert [r.name for r in run.ranking] == ["good", "half", "bad"]
        assert run.ranking[0].overall == 1.0
        assert run.ranking[1].overall == 0.5
        assert run.reports["good"].metadata["variant"] == "good"
        assert all(r.summary["total_items"] == 2 for r in run.reports.values())
        assert ">> WINNER: good" in run.render()

    async def test_invalid_variant_fails_before_anything_runs(self) -> None:
        built: list[str] = []

        def factory(name: str, config: Config) -> Engine:
            built.append(name)
            return Engine(config, llm=_FixedLLM("x", "m"), retriever=None)

        config = _config([{"name": "a"}, {"name": "b", "max_workers": 0}])
        with pytest.raises(ConfigurationError, match="Variant 'b'"):
            await run_variants(config, [{"question": "q"}], engine_factory=factory)
        assert built == []

    async def test_engine_that_cant_be_built_fails_before_anything_runs(
        self,
    ) -> None:
        engines: list[_TrackedEngine] = []

        def factory(name: str, config: Config) -> Engine:
            if name == "broken":
                raise RuntimeError("no API key")
            engine = _TrackedEngine(config, llm=_FixedLLM("x", "m"), retriever=None)
            engines.append(engine)
            return engine

        config = _config([{"name": "a"}, {"name": "broken"}, {"name": "c"}])
        with pytest.raises(VariantRunError, match="'broken' could not be set up") as e:
            await run_variants(config, [{"question": "q"}], engine_factory=factory)

        assert e.value.variant == "broken"
        assert e.value.run.reports == {}
        assert [engine.ran for engine in engines] == [False]
        assert [engine.shut_down for engine in engines] == [True]

    async def test_failed_variant_keeps_the_finished_reports(self) -> None:
        engines: list[_TrackedEngine] = []

        def factory(name: str, config: Config) -> Engine:
            engine = _TrackedEngine(
                config,
                llm=_FixedLLM("Paris", "m"),
                retriever=None,
                fail=name == "b",
            )
            engines.append(engine)
            return engine

        config = _config([{"name": "a"}, {"name": "b"}, {"name": "c"}])
        items = [{"question": "q", "ground_truth": "Paris"}]
        with pytest.raises(VariantRunError, match="Variant 'b' failed: boom") as e:
            await run_variants(config, items, engine_factory=factory)

        assert e.value.variant == "b"
        assert list(e.value.run.reports) == ["a"]
        assert e.value.run.reports["a"].metadata["variant"] == "a"
        assert [engine.ran for engine in engines] == [True, True, False]
        assert all(engine.shut_down for engine in engines)


class _TrackedEngine(Engine):
    def __init__(self, *args: Any, fail: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fail = fail
        self.ran = False
        self.shut_down = False

    async def run(self, dataset: list[dict[str, Any]]) -> Any:
        self.ran = True
        if self.fail:
            raise RuntimeError("boom")
        return await super().run(dataset)

    def shutdown(self) -> None:
        self.shut_down = True
        super().shutdown()


class _HalfLLM:
    name = "mock"
    model_name = "base"

    def __init__(self) -> None:
        self.calls = 0

    async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            content="Paris" if self.calls == 1 else "Nice",
            model=self.model_name,
            provider=self.name,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1.0,
        )


@pytest.mark.parametrize(
    ("key", "value"), [("pipeline", "agent"), ("agent", {"max_steps": 3})]
)
def test_variant_cannot_override_pipeline_or_agent(key: str, value: Any) -> None:
    """Every variant runs the same pipeline, so these sections are fixed."""
    with pytest.raises(ValidationError, match=f"can't override {key}"):
        _config([{"name": "a"}, {"name": "b", key: value}])
