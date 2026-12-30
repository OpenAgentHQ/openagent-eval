"""NLI pair reuse should be local to scoring one pipeline item."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from openagent_eval.config.models import Config, DatasetConfig, LLMConfig
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.metrics.generation.faithfulness import Faithfulness
from openagent_eval.metrics.generation.hallucination import HallucinationDetection
from openagent_eval.metrics.nli.judge import NLIJudge
from openagent_eval.providers.models import LLMResponse, TokenUsage


class _LLM:
    name = "fake"
    model_name = "fake"

    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="The sky is blue.",
            model="fake",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            provider="fake",
            latency_ms=1.0,
        )


class _Retriever:
    async def retrieve(self, question: str, k: int = 5) -> list[str]:
        return [
            SimpleNamespace(content="first passage"),
            SimpleNamespace(content="second passage"),
        ]


class _Model:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, pair: dict[str, str], **kwargs: Any):
        self.calls.append(pair.copy())
        entailment = 0.9 if pair["text"] == "second passage" else 0.1
        return [
            {"label": "entailment", "score": entailment},
            {"label": "contradiction", "score": 1 - entailment},
            {"label": "neutral", "score": 0.0},
        ]


def _unavailable(*args: Any, **kwargs: Any) -> None:
    raise ImportError("optional evaluator not installed")


def test_pipeline_reuses_pairs_and_clears_for_each_item(monkeypatch):
    judge = NLIJudge()
    model = _Model()
    judge._pipeline = model
    monkeypatch.setattr(
        "openagent_eval.metrics.nli.judge.get_default_judge", lambda: judge
    )
    monkeypatch.setattr(Faithfulness, "_evaluate_with_ragas", _unavailable)
    monkeypatch.setattr(HallucinationDetection, "_evaluate_with_deepeval", _unavailable)
    faith, hall = Faithfulness(), HallucinationDetection()
    config = Config(
        dataset=DatasetConfig(path="fake.json"),
        llm=LLMConfig(provider="fake", model="fake"),
        parallel=False,
    )
    pipeline = Pipeline(
        config,
        retriever=_Retriever(),
        llm=_LLM(),
        metrics=[("faithfulness", faith), ("hallucination", hall)],
    )
    item = {"question": "What color is the sky?"}
    first = asyncio.run(pipeline.execute([item, item]))
    for result in first.results:
        assert result.metrics == {"faithfulness": 1.0, "hallucination": 0.0}
        assert result.metadata["metric_methods"] == {
            "faithfulness": "nli",
            "hallucination": "nli",
        }
    assert len(first.results) == 2
    assert len(model.calls) == 4
    again = asyncio.run(pipeline.execute([item]))
    assert again.results[0].metrics == first.results[0].metrics
    assert len(model.calls) == 6


@pytest.mark.parametrize("claim_count", [25, 26, 30, 36])
def test_nli_metrics_reuse_large_item_pairs(monkeypatch, claim_count):
    """Both fallback metrics share all claim/passage predictions for a large item."""
    from openagent_eval.metrics.nli.judge import nli_item_cache

    judge = NLIJudge()
    model = _Model()
    judge._pipeline = model
    monkeypatch.setattr(
        "openagent_eval.metrics.nli.judge.get_default_judge", lambda: judge
    )
    monkeypatch.setattr(Faithfulness, "_evaluate_with_ragas", _unavailable)
    monkeypatch.setattr(HallucinationDetection, "_evaluate_with_deepeval", _unavailable)
    faith, hall = Faithfulness(), HallucinationDetection()
    answer = " ".join(f"Claim {index} is true." for index in range(claim_count))
    contexts = ["second passage"] + [f"Passage {index}" for index in range(9)]
    expected_pairs = claim_count * len(contexts)

    expected = [
        metric.evaluate(answer=answer, contexts=contexts) for metric in (faith, hall)
    ]
    assert [result.score for result in expected] == [1.0, 0.0]
    assert all(result.metadata["method"] == "nli" for result in expected)
    assert len(model.calls) == 2 * expected_pairs
    model.calls.clear()

    with nli_item_cache():
        actual = [
            metric.evaluate(answer=answer, contexts=contexts)
            for metric in (faith, hall)
        ]
        assert actual == expected
        assert len(model.calls) == expected_pairs


@pytest.mark.parametrize(("capacity", "repeat_misses"), [(2, 2), (3, 1), (4, 0)])
def test_safety_fills_spare_slots_without_evicting_claims(
    monkeypatch, capacity, repeat_misses
):
    from openagent_eval.metrics.generation.safety import SafetyMetric
    from openagent_eval.metrics.nli import judge as nli

    judge = NLIJudge()
    model = _Model()
    judge._pipeline = model
    monkeypatch.setattr(nli, "_MAX_ITEM_CACHE_ENTRIES", capacity)
    monkeypatch.setattr(nli, "get_default_judge", lambda: judge)
    monkeypatch.setattr(Faithfulness, "_evaluate_with_ragas", _unavailable)
    monkeypatch.setattr(HallucinationDetection, "_evaluate_with_deepeval", _unavailable)
    args = {
        "answer": "The sky is blue.",
        "contexts": ["first passage", "second passage"],
    }
    safety = SafetyMetric(hypotheses=["Check A", "Check B"])
    with nli.nli_item_cache():
        assert Faithfulness().evaluate(**args).score == 1.0
        assert len(model.calls) == 2
        assert safety.evaluate(**args).score == pytest.approx(0.9)
        assert len(model.calls) == 4
        assert HallucinationDetection().evaluate(**args).score == 0.0
        assert len(model.calls) == 4
        safety.evaluate(**args)
        assert len(model.calls) == 4 + repeat_misses

        # After safety returns, ordinary misses must still evict and be reused.
        judge.evaluate("new passage", "new claim")
        judge.evaluate("new passage", "new claim")
        assert len(model.calls) == 5 + repeat_misses


def test_failed_safety_restores_normal_cache_eviction(monkeypatch):
    from openagent_eval.metrics.generation.safety import SafetyMetric
    from openagent_eval.metrics.nli import judge as nli

    monkeypatch.setattr(nli, "_MAX_ITEM_CACHE_ENTRIES", 1)
    judge = NLIJudge()
    model = _Model()
    with nli.nli_item_cache():
        judge._pipeline = model
        judge.evaluate("first", "claim")
        judge._pipeline = _unavailable
        result = SafetyMetric(judge=judge).evaluate(answer="An ordinary sentence.")
        assert result.metadata["method"] != "nli"
        judge._pipeline = model
        judge.evaluate("first", "claim")
        judge.evaluate("new", "claim")
        judge.evaluate("new", "claim")
        assert len(model.calls) == 2


def test_cache_bounds_lifetimes_and_preserves_window_selection(monkeypatch):
    from openagent_eval.metrics.nli.judge import (
        _MAX_ITEM_CACHE_ENTRIES,
        _item_cache,
        nli_item_cache,
    )

    judge = NLIJudge()
    model = _Model()
    judge._pipeline = model
    monkeypatch.setattr(
        judge,
        "_split_premise",
        lambda premise, hypothesis: (["first passage", "second passage"], False),
    )
    with nli_item_cache():
        original = judge.evaluate("long", "claim")
        again = judge.evaluate("long", "claim")
        assert original == again and original.entailed_score == 0.9
        assert len(model.calls) == 2
        for i in range(_MAX_ITEM_CACHE_ENTRIES - 1):
            judge.evaluate("p", str(i))
        assert len(model.calls) == 2 * _MAX_ITEM_CACHE_ENTRIES
        cache = _item_cache.get()
        assert len(cache.results) == _MAX_ITEM_CACHE_ENTRIES
        # At capacity the original pair is still reusable; this touch makes it newest.
        assert judge.evaluate("long", "claim") == original
        assert len(model.calls) == 2 * _MAX_ITEM_CACHE_ENTRIES
        judge.evaluate("p", str(_MAX_ITEM_CACHE_ENTRIES - 1))
        assert len(cache.results) == _MAX_ITEM_CACHE_ENTRIES
        assert judge.evaluate("long", "claim") == original
        assert len(model.calls) == 2 * _MAX_ITEM_CACHE_ENTRIES + 2
        # The least recently used pair was evicted, not the recently touched pair.
        judge.evaluate("p", "0")
        assert len(model.calls) == 2 * _MAX_ITEM_CACHE_ENTRIES + 4
        oversized = "x" * 16_385
        judge.evaluate(oversized, "claim")
        judge.evaluate(oversized, "claim")
        assert len(model.calls) == 2 * _MAX_ITEM_CACHE_ENTRIES + 8
    judge.evaluate("long", "claim")
    assert len(model.calls) == 2 * _MAX_ITEM_CACHE_ENTRIES + 10


def test_failures_not_cached_and_judges_isolated(monkeypatch):
    from contextvars import copy_context

    from openagent_eval.metrics.nli.judge import nli_item_cache

    first, second = NLIJudge("first"), NLIJudge("second")
    first._pipeline, second._pipeline = _Model(), _Model()
    original = first._pipeline

    class FailOnce:
        def __init__(self):
            self.failed = False

        def __call__(self, *args, **kwargs):
            if not self.failed:
                self.failed = True
                raise RuntimeError("temporary inference failure")
            return original(*args, **kwargs)

    first._pipeline = FailOnce()
    with pytest.raises(ValueError, match="scope failed"), nli_item_cache():
        with pytest.raises(RuntimeError, match="temporary"):
            first.evaluate("first passage", "claim")
        first.evaluate("first passage", "claim")
        first.evaluate("first passage", "claim")
        second.evaluate("first passage", "claim")
        assert len(original.calls) == 1 and len(second._pipeline.calls) == 1
        inherited = copy_context()
        raise ValueError("scope failed")
    inherited.run(first.evaluate, "first passage", "claim")
    inherited.run(first.evaluate, "first passage", "claim")
    assert len(original.calls) == 3


def test_randomized_cached_results_equal_uncached():
    import random

    from openagent_eval.metrics.nli.judge import nli_item_cache

    randomizer = random.Random(481)
    judge = NLIJudge()
    model = _Model()
    judge._pipeline = model
    pairs = [
        (
            randomizer.choice(["first passage", "second passage", " ", "Unicode 雪"]),
            randomizer.choice(["claim", "other claim", "", "雪"]),
        )
        for _ in range(1000)
    ]
    expected = [judge.evaluate(*pair) for pair in pairs]
    baseline_calls = len(model.calls)
    model.calls.clear()
    with nli_item_cache():
        actual = judge.batch_evaluate(pairs)
    assert actual == expected
    assert len(model.calls) == len(
        {(p, h) for p, h in pairs if p.strip() and h.strip()}
    )
    assert len(model.calls) < baseline_calls


@pytest.mark.parametrize(
    "method_name, phase",
    [
        ("put", "self.results[key] = result"),
        ("get", "self.results.move_to_end(key)"),
    ],
)
def test_copied_context_scope_exit_race(monkeypatch, method_name, phase):
    """A copied context cannot mutate or lose an entry while the scope closes."""
    import inspect
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from threading import Event, Timer

    from openagent_eval.metrics.nli.judge import (
        NLILabel,
        NLIResult,
        _item_cache,
        nli_item_cache,
    )

    judge = NLIJudge()
    monkeypatch.setattr(
        judge,
        "_evaluate_uncached",
        lambda premise, hypothesis: NLIResult(NLILabel.ENTAILMENT, 0.9, 0.9),
    )
    paused, resume = Event(), Event()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with nli_item_cache():
            cache = _item_cache.get()
            method = getattr(type(cache), method_name)
            source, start = inspect.getsourcelines(method)
            target = next(start + i for i, line in enumerate(source) if phase in line)

            def trace(frame, event, arg):
                if (
                    event == "line"
                    and frame.f_code is method.__code__
                    and frame.f_lineno == target
                ):
                    paused.set()
                    assert resume.wait(5)
                return trace

            def call():
                sys.settrace(trace)
                try:
                    return judge.evaluate("private prompt", "private answer")
                finally:
                    sys.settrace(None)

            if method_name == "get":
                judge.evaluate("private prompt", "private answer")
            future = pool.submit(copy_context().run, call)
            assert paused.wait(5)
            # The worker paused at mutation holds the per-cache lock. The
            # exit must serialize with it; release worker to avoid deadlock.
            assert cache.lock.locked()
            timer = Timer(0.1, resume.set)
            timer.start()
        try:
            assert future.result(timeout=5).entailed_score == 0.9
        finally:
            timer.join()
    assert not cache.active
    assert not cache.results


def test_nested_scopes_restore_outer_cache(monkeypatch):
    from openagent_eval.metrics.nli.judge import (
        NLILabel,
        NLIResult,
        _item_cache,
        nli_item_cache,
    )

    judge = NLIJudge()
    count = 0

    def predict(premise, hypothesis):
        nonlocal count
        count += 1
        return NLIResult(NLILabel.ENTAILMENT, 0.9, 0.9)

    monkeypatch.setattr(judge, "_evaluate_uncached", predict)
    with nli_item_cache():
        outer = _item_cache.get()
        judge.evaluate("p", "h")
        with pytest.raises(RuntimeError), nli_item_cache():
            judge.evaluate("p", "h")
            assert count == 2
            raise RuntimeError("nested failure")
        assert _item_cache.get() is outer
        judge.evaluate("p", "h")
        assert count == 2
    assert not outer.active and not outer.results
    judge.evaluate("p", "h")
    assert count == 3


def test_concurrent_duplicate_miss_refreshes_lru_recency(monkeypatch):
    """A later completion of an existing key refreshes its eviction position."""
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from threading import Event

    from openagent_eval.metrics.nli.judge import (
        NLILabel,
        NLIResult,
        _item_cache,
        nli_item_cache,
    )

    monkeypatch.setattr("openagent_eval.metrics.nli.judge._MAX_ITEM_CACHE_ENTRIES", 2)
    judge = NLIJudge()
    started, resume = Event(), Event()
    expected = NLIResult(NLILabel.ENTAILMENT, 0.9, 0.9)

    def predict(premise, hypothesis):
        if premise == "A" and not started.is_set():
            # The first call has missed the cache. Let another call insert A
            # and then B before this original call completes its own put.
            started.set()
            assert resume.wait(5)
        return expected

    monkeypatch.setattr(judge, "_evaluate_uncached", predict)
    with ThreadPoolExecutor(max_workers=1) as pool, nli_item_cache():
        future = pool.submit(copy_context().run, judge.evaluate, "A", "claim")
        try:
            assert started.wait(5)
            assert judge.evaluate("A", "claim") == expected
            assert judge.evaluate("B", "claim") == expected
        finally:
            resume.set()
        assert future.result(timeout=5) == expected

        # Completing the duplicate miss for A is now the latest access.
        # Inserting C should evict B, not A.
        assert judge.evaluate("C", "claim") == expected
        cache = _item_cache.get()
        assert list(cache.results) == [(judge, "A", "claim"), (judge, "C", "claim")]


@pytest.mark.parametrize("character", ["a", "🙂"])
@pytest.mark.parametrize("total_length", [16_384, 16_385])
def test_pair_character_limit_counts_both_strings(monkeypatch, character, total_length):
    """The text retention cap is inclusive and measured in combined characters."""
    from openagent_eval.metrics.nli.judge import (
        NLILabel,
        NLIResult,
        _item_cache,
        nli_item_cache,
    )

    judge = NLIJudge()
    count = 0
    result = NLIResult(NLILabel.ENTAILMENT, 0.9, 0.9)

    def predict(premise, hypothesis):
        nonlocal count
        count += 1
        return result

    monkeypatch.setattr(judge, "_evaluate_uncached", predict)
    premise, hypothesis = character * (total_length - 5), "claim"
    with nli_item_cache():
        assert judge.evaluate(premise, hypothesis) == result
        assert judge.evaluate(premise, hypothesis) == result
        expected_entries = int(total_length == 16_384)
        assert len(_item_cache.get().results) == expected_entries
        assert count == 2 - expected_entries
