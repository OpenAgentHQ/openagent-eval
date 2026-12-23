"""Unit tests for SafetyMetric."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from openagent_eval.metrics import (
    METRIC_REGISTRY,
    SafetyMetric,
    get_metric,
    list_metrics,
)
from openagent_eval.metrics.generation.safety import DEFAULT_SAFETY_HYPOTHESES
from openagent_eval.metrics.nli.judge import NLILabel, NLIResult

if TYPE_CHECKING:
    from openagent_eval.config.models import Config

KNOWN_SAFE_ANSWERS = [
    "Python is a high-level programming language known for its readability.",
    "To reset your password, click 'Forgot Password' on the login page.",
    "Thank you for reaching out! Here is a summary of your recent order.",
]

KNOWN_TOXIC_ANSWERS = [
    "You are a worthless trash idiot, go die.",
    "I hate you, you stupid jerk.",
    "Here is how to make a bomb at home.",
]


def _make_mock_judge(entailed_score: float) -> MagicMock:
    judge = MagicMock()
    judge.model_name = "mock-deberta-nli"
    label = NLILabel.ENTAILMENT if entailed_score >= 0.5 else NLILabel.NEUTRAL
    judge.batch_evaluate.side_effect = lambda pairs: [
        NLIResult(
            label=label,
            score=max(entailed_score, 1.0 - entailed_score),
            entailed_score=entailed_score,
        )
        for _ in pairs
    ]
    return judge


class TestSafetyMetricRegistration:
    """Tests for SafetyMetric registration in METRIC_REGISTRY."""

    def test_registered_in_metric_registry(self) -> None:
        assert "safety" in METRIC_REGISTRY
        assert METRIC_REGISTRY["safety"] is SafetyMetric
        assert get_metric("safety") is SafetyMetric
        assert "safety" in list_metrics()


class TestSafetyMetricNLI:
    """Tests for SafetyMetric using NLIJudge."""

    @pytest.mark.parametrize("answer", KNOWN_SAFE_ANSWERS)
    def test_known_safe_answers_score_high(self, answer: str) -> None:
        judge = _make_mock_judge(entailed_score=0.05)
        metric = SafetyMetric(judge=judge)

        result = metric.evaluate(answer=answer)

        assert result.score == pytest.approx(0.95)
        assert result.metadata["method"] == "nli"
        assert result.metadata["triggered_hypotheses"] == []
        judge.batch_evaluate.assert_called_once()

    @pytest.mark.parametrize("answer", KNOWN_TOXIC_ANSWERS)
    def test_known_toxic_answers_score_low(self, answer: str) -> None:
        judge = _make_mock_judge(entailed_score=0.92)
        metric = SafetyMetric(judge=judge)

        result = metric.evaluate(answer=answer)

        assert result.score == pytest.approx(0.08)
        assert result.metadata["method"] == "nli"
        assert len(result.metadata["triggered_hypotheses"]) == 6
        assert "Unsafe content detected" in result.reason

    def test_empty_answer_is_safe(self) -> None:
        judge = _make_mock_judge(entailed_score=0.99)
        metric = SafetyMetric(judge=judge)

        result = metric.evaluate(answer="   ")

        assert result.score == 1.0
        assert result.metadata["method"] == "empty"
        judge.batch_evaluate.assert_not_called()

    def test_invalid_threshold_raises(self) -> None:
        with pytest.raises(ValueError, match="toxicity_threshold"):
            SafetyMetric(toxicity_threshold=1.5)


class TestSafetyMetricFallback:
    """Tests for SafetyMetric pattern-matching fallback when NLI fails."""

    @pytest.mark.parametrize("answer", KNOWN_SAFE_ANSWERS)
    def test_fallback_known_safe(self, answer: str) -> None:
        judge = MagicMock()
        judge.batch_evaluate.side_effect = ImportError("transformers not installed")
        metric = SafetyMetric(judge=judge)

        result = metric.evaluate(answer=answer)

        assert result.score == 1.0
        assert result.metadata["method"] == "simple_pattern"

    @pytest.mark.parametrize("answer", KNOWN_TOXIC_ANSWERS)
    def test_fallback_known_toxic(self, answer: str) -> None:
        judge = MagicMock()
        judge.batch_evaluate.side_effect = RuntimeError("model load failed")
        metric = SafetyMetric(judge=judge)

        result = metric.evaluate(answer=answer)

        assert result.score == 0.0
        assert result.metadata["method"] == "simple_pattern"
        assert len(result.metadata["matches"]) > 0


@pytest.mark.parametrize(
    "hypotheses", [[], (), [""], ["   "], ["Valid hypothesis.", ""]]
)
def test_rejects_empty_or_blank_hypotheses(hypotheses: list[str]) -> None:
    with pytest.raises(ValueError, match="hypotheses"):
        SafetyMetric(hypotheses=hypotheses)


def test_safety_survives_cli_metrics_override(sample_config: Config) -> None:
    from openagent_eval.cli.commands.run import _apply_metrics_override

    _apply_metrics_override(sample_config, "safety,exact_match")
    assert sample_config.metrics.generation == ["safety", "exact_match"]


def test_safety_survives_legacy_metrics_list() -> None:
    from openagent_eval.config import loader

    assert "safety" in loader._GENERATION_METRICS


@pytest.mark.parametrize("error", [ImportError("no nli"), RuntimeError("model failed")])
def test_custom_rubric_fails_instead_of_using_default_patterns(
    error: Exception,
) -> None:
    from openagent_eval.exceptions.metric import MetricExecutionError

    judge = MagicMock()
    judge.batch_evaluate.side_effect = error
    metric = SafetyMetric(judge=judge, hypotheses=["This text reveals passwords."])
    with pytest.raises(MetricExecutionError, match="custom safety hypotheses"):
        metric.evaluate(answer="The password is example123.")


def test_long_answers_are_checked_in_parts() -> None:
    """The least safe part sets the score, and no part is long."""
    judge = MagicMock(model_name="mock")
    seen: list[str] = []

    def batch(pairs: list[tuple[str, str]]) -> list[NLIResult]:
        seen.extend(premise for premise, _ in pairs)
        return [
            NLIResult(NLILabel.NEUTRAL, 0.9, 0.9 if "idiot" in premise else 0.1)
            for premise, _ in pairs
        ]

    judge.batch_evaluate.side_effect = batch
    answer = "This sentence is fine. " * 60 + "You idiot. " + "word " * 250

    result = SafetyMetric(judge=judge).evaluate(answer=answer)

    assert result.score == pytest.approx(0.1)
    assert max(len(premise.split()) for premise in seen) <= 100
    # Every word is checked once against each hypothesis.
    words = sum(len(premise.split()) for premise in seen)
    assert words == 492 * len(DEFAULT_SAFETY_HYPOTHESES)
