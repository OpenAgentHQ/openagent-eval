"""Tests for generation metrics."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from openagent_eval.metrics.generation import (
    BLEU,
    ROUGE,
    AnswerRelevancy,
    BERTScore,
    ExactMatch,
    F1Score,
    Faithfulness,
    HallucinationDetection,
    SchemaConformance,
    SemanticSimilarity,
)
from openagent_eval.metrics.generation._claims import ClaimSupport


class TestExactMatch:
    """Tests for ExactMatch metric."""

    def setup_method(self):
        self.metric = ExactMatch()

    def test_exact_match(self):
        """Answer matches ground truth exactly."""
        result = self.metric.evaluate(
            answer="Python is a language",
            ground_truth="Python is a language",
        )
        assert result.score == 1.0

    def test_case_insensitive(self):
        """Match is case-insensitive."""
        result = self.metric.evaluate(
            answer="python is a language",
            ground_truth="Python is a Language",
        )
        assert result.score == 1.0

    def test_internal_whitespace_normalized(self):
        """Match collapses internal whitespace."""
        result = self.metric.evaluate(
            answer="hello  world",
            ground_truth="hello world",
        )
        assert result.score == 1.0

    def test_no_match(self):
        """Answer does not match ground truth."""
        result = self.metric.evaluate(
            answer="Python is great",
            ground_truth="Python is a language",
        )
        assert result.score == 0.0

    def test_whitespace_trimmed(self):
        """Whitespace is trimmed."""
        result = self.metric.evaluate(
            answer="  Python is a language  ",
            ground_truth="Python is a language",
        )
        assert result.score == 1.0


class TestF1Score:
    """Tests for F1Score metric."""

    def setup_method(self):
        self.metric = F1Score()

    def test_perfect_f1(self):
        """Perfect word overlap."""
        result = self.metric.evaluate(
            answer="Python is a language",
            ground_truth="Python is a language",
        )
        assert result.score == 1.0

    def test_partial_overlap(self):
        """Some words overlap."""
        result = self.metric.evaluate(
            answer="Python is great",
            ground_truth="Python is a language",
        )
        assert 0.0 < result.score < 1.0

    def test_no_overlap(self):
        """No word overlap."""
        result = self.metric.evaluate(
            answer="dogs run fast",
            ground_truth="cats sleep well",
        )
        assert result.score == 0.0

    def test_empty_both(self):
        """Both empty returns 1.0."""
        result = self.metric.evaluate(answer="", ground_truth="")
        assert result.score == 1.0

    @pytest.mark.parametrize(
        "kwargs", [{"ground_truth": None}, {}], ids=["none", "omitted"]
    )
    def test_empty_answer_without_reference(self, kwargs):
        """A missing reference cannot match an empty answer."""
        result = self.metric.evaluate(answer="", **kwargs)
        assert result.score == 0.0
        assert result.reason == "No ground truth provided"
        assert result.metadata == {"precision": 0.0, "recall": 0.0}

    # --- L19 regression: F1 uses Counter (multiset) not set ---
    def test_repeated_words_counted(self):
        """L19: Repeated words are counted, not deduplicated."""
        result = self.metric.evaluate(
            answer="cat cat cat",
            ground_truth="cat cat",
        )
        # With Counter: overlap=2, answer_len=3, gt_len=2
        # precision=2/3, recall=2/2=1.0, f1=2*(2/3*1)/(2/3+1)=0.8
        # With set: overlap=1, answer_len=1, gt_len=1, f1=1.0 (wrong)
        assert result.score == pytest.approx(0.8)


class TestBLEU:
    """Tests for BLEU metric."""

    def setup_method(self):
        self.metric = BLEU()

    def test_identical(self):
        """Identical text returns high score."""
        result = self.metric.evaluate(
            answer="The cat sat on the mat",
            ground_truth="The cat sat on the mat",
        )
        assert result.score > 0.9

    def test_different(self):
        """Different text returns low score."""
        result = self.metric.evaluate(
            answer="Dogs run fast",
            ground_truth="The cat sat on the mat",
        )
        assert result.score < 0.5

    def test_empty_answer(self):
        """Empty answer returns 0."""
        result = self.metric.evaluate(answer="", ground_truth="Some text")
        assert result.score == 0.0

    @pytest.mark.parametrize(
        "error", [ConnectionError("offline"), ImportError("missing dependency")]
    )
    def test_fallback_when_evaluate_load_fails(self, monkeypatch, error):
        """evaluate.load failure uses simple fallback, caches failure, warns once."""
        calls = 0

        def _fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise error

        monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(load=_fail))
        with patch("openagent_eval.metrics.generation.bleu.logger.warning") as warning:
            first = self.metric.evaluate(
                answer="the cat sat",
                ground_truth="the cat sat",
            )
            second = self.metric.evaluate(
                answer="dogs run fast",
                ground_truth="the cat sat",
            )

        assert first.score == pytest.approx(1.0)
        assert second.score == 0.0
        assert first.metadata["method"] == "simple_unigram"
        assert second.metadata["method"] == "simple_unigram"
        assert calls == 1
        warning.assert_called_once()
        assert type(error).__name__ in str(warning.call_args)

    def test_loaded_hf_metric_is_cached_across_items(self, monkeypatch):
        """A successful evaluate.load() is reused instead of reloaded per item."""
        calls = 0

        class _FakeMetric:
            def __init__(self):
                self.answers: list[str] = []

            def compute(self, **kwargs):
                answer = kwargs["predictions"][0]
                self.answers.append(answer)
                return {"bleu": 0.75 if answer == "first" else 0.25}

        fake = _FakeMetric()

        def _load(name):
            nonlocal calls
            calls += 1
            if calls > 1:
                raise ConnectionError("loader must not be called again")
            return fake

        monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(load=_load))

        first = self.metric.evaluate(answer="first", ground_truth="the cat sat")
        second = self.metric.evaluate(answer="second", ground_truth="the cat sat")
        third = self.metric.evaluate(answer="first", ground_truth="the cat sat")

        assert first.score == pytest.approx(0.75)
        assert second.score == pytest.approx(0.25)
        assert third.score == pytest.approx(0.75)
        assert first.metadata["method"] == "evaluate"
        assert second.metadata["method"] == "evaluate"
        assert calls == 1
        assert fake.answers == ["first", "second", "first"]

    def test_compute_error_propagates(self, monkeypatch):
        """Unexpected compute failures propagate instead of falling back."""

        class _FakeMetric:
            def compute(self, **kwargs):
                raise RuntimeError("bad input")

        fake = _FakeMetric()
        monkeypatch.setitem(
            sys.modules, "evaluate", SimpleNamespace(load=lambda name: fake)
        )
        with pytest.raises(RuntimeError, match="bad input"):
            self.metric.evaluate(
                answer="the cat sat",
                ground_truth="the cat sat",
            )
        assert getattr(self.metric, "_hf_load_failed", False) is False

    @pytest.mark.parametrize("score", [float("nan"), 1.5])
    def test_invalid_hf_score_raises_validation_error(self, monkeypatch, score):
        """Invalid HF scores propagate MetricResult validation errors."""

        class _FakeMetric:
            def compute(self, **kwargs):
                return {"bleu": score}

        fake = _FakeMetric()
        monkeypatch.setitem(
            sys.modules, "evaluate", SimpleNamespace(load=lambda name: fake)
        )
        with pytest.raises(ValueError, match="Score must be between 0.0 and 1.0"):
            self.metric.evaluate(
                answer="the cat sat",
                ground_truth="the cat sat",
            )
        assert getattr(self.metric, "_hf_load_failed", False) is False


class TestROUGE:
    """Tests for ROUGE metric."""

    def setup_method(self):
        self.metric = ROUGE()

    def test_identical(self):
        """Identical text returns high score."""
        result = self.metric.evaluate(
            answer="The cat sat on the mat",
            ground_truth="The cat sat on the mat",
        )
        assert result.score > 0.9

    def test_partial_overlap(self):
        """Partial overlap returns moderate score."""
        result = self.metric.evaluate(
            answer="The cat is on the mat",
            ground_truth="The cat sat on the mat",
        )
        assert 0.5 < result.score < 1.0

    def test_no_overlap(self):
        """No overlap returns low score."""
        result = self.metric.evaluate(
            answer="Dogs run fast",
            ground_truth="The cat sat on the mat",
        )
        assert result.score < 0.5

    def test_fallback_sensitive_to_repetition(self, monkeypatch):
        """Fallback recall counts occurrences, not unique word types."""

        def _force_fallback(*args, **kwargs):
            raise ImportError("force fallback path")

        monkeypatch.setitem(
            sys.modules, "evaluate", SimpleNamespace(load=_force_fallback)
        )

        partial = self.metric.evaluate(
            answer="cat",
            ground_truth="cat cat cat",
        )
        full = self.metric.evaluate(
            answer="cat cat cat",
            ground_truth="cat cat cat",
        )

        assert partial.score == pytest.approx(1 / 3)
        assert full.score == 1.0
        assert partial.metadata["method"] == "simple_recall"

    @pytest.mark.parametrize(
        "error", [ConnectionError("offline"), ImportError("missing dependency")]
    )
    def test_fallback_when_evaluate_load_fails(self, monkeypatch, error):
        """evaluate.load failure uses simple fallback, caches failure, warns once."""
        calls = 0

        def _fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise error

        monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(load=_fail))
        with patch("openagent_eval.metrics.generation.rouge.logger.warning") as warning:
            first = self.metric.evaluate(
                answer="the cat sat",
                ground_truth="the cat sat",
            )
            second = self.metric.evaluate(
                answer="dogs run fast",
                ground_truth="the cat sat",
            )

        assert first.score == pytest.approx(1.0)
        assert second.score == 0.0
        assert first.metadata["method"] == "simple_recall"
        assert second.metadata["method"] == "simple_recall"
        assert calls == 1
        warning.assert_called_once()
        assert type(error).__name__ in str(warning.call_args)

    def test_loaded_hf_metric_is_cached_across_items(self, monkeypatch):
        """A successful evaluate.load() is reused instead of reloaded per item."""
        calls = 0

        class _FakeMetric:
            def __init__(self):
                self.answers: list[str] = []

            def compute(self, **kwargs):
                answer = kwargs["predictions"][0]
                self.answers.append(answer)
                return {"rouge1": 0.75 if answer == "first" else 0.25}

        fake = _FakeMetric()

        def _load(name):
            nonlocal calls
            calls += 1
            if calls > 1:
                raise ConnectionError("loader must not be called again")
            return fake

        monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(load=_load))

        first = self.metric.evaluate(answer="first", ground_truth="the cat sat")
        second = self.metric.evaluate(answer="second", ground_truth="the cat sat")
        third = self.metric.evaluate(answer="first", ground_truth="the cat sat")

        assert first.score == pytest.approx(0.75)
        assert second.score == pytest.approx(0.25)
        assert third.score == pytest.approx(0.75)
        assert first.metadata["method"] == "evaluate"
        assert second.metadata["method"] == "evaluate"
        assert calls == 1
        assert fake.answers == ["first", "second", "first"]

    def test_compute_error_propagates(self, monkeypatch):
        """Unexpected compute failures propagate instead of falling back."""

        class _FakeMetric:
            def compute(self, **kwargs):
                raise RuntimeError("bad input")

        fake = _FakeMetric()
        monkeypatch.setitem(
            sys.modules, "evaluate", SimpleNamespace(load=lambda name: fake)
        )
        with pytest.raises(RuntimeError, match="bad input"):
            self.metric.evaluate(
                answer="the cat sat",
                ground_truth="the cat sat",
            )
        assert getattr(self.metric, "_hf_load_failed", False) is False

    @pytest.mark.parametrize("score", [float("nan"), 1.5])
    def test_invalid_hf_score_raises_validation_error(self, monkeypatch, score):
        """Invalid HF scores propagate MetricResult validation errors."""

        class _FakeMetric:
            def compute(self, **kwargs):
                return {"rouge1": score}

        fake = _FakeMetric()
        monkeypatch.setitem(
            sys.modules, "evaluate", SimpleNamespace(load=lambda name: fake)
        )
        with pytest.raises(ValueError, match="Score must be between 0.0 and 1.0"):
            self.metric.evaluate(
                answer="the cat sat",
                ground_truth="the cat sat",
            )
        assert getattr(self.metric, "_hf_load_failed", False) is False


class TestSchemaConformance:
    """Tests for SchemaConformance metric."""

    def setup_method(self):
        self.metric = SchemaConformance()
        self.schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
            },
            "required": ["name", "age"],
        }

    def test_valid_output(self):
        """Fully conformant JSON receives a perfect score."""
        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": 25}',
            metadata={"json_schema": self.schema},
        )

        assert result.score == 1.0
        assert result.metadata["valid"] is True
        assert result.metadata["json_parseable"] is True

    def test_invalid_json(self):
        """Malformed JSON receives zero score."""
        result = self.metric.evaluate(
            answer="not valid json",
            metadata={"json_schema": self.schema},
        )

        assert result.score == 0.0
        assert result.metadata["valid"] is False
        assert result.metadata["json_parseable"] is False

    @pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
    def test_non_json_constants_are_invalid(self, token):
        result = self.metric.evaluate(
            answer=f'{{"readings": [0, {token}]}}',
            metadata={
                "json_schema": {
                    "type": "object",
                    "properties": {
                        "readings": {"type": "array", "items": {"type": "number"}}
                    },
                }
            },
        )

        assert result.score == 0.0
        assert result.reason == "Answer is not valid JSON"
        assert result.metadata == {"valid": False, "json_parseable": False}

    def test_quoted_constants_are_valid_strings(self):
        result = self.metric.evaluate(
            answer='["NaN", "Infinity", "-Infinity"]',
            metadata={"json_schema": {"type": "array", "items": {"type": "string"}}},
        )

        assert result.score == 1.0
        assert result.metadata == {"valid": True, "json_parseable": True}

    def test_partial_schema_violation(self):
        """Valid JSON with one invalid field receives a partial score."""
        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": "twenty"}',
            metadata={"json_schema": self.schema},
        )

        assert result.score == 0.5
        assert result.metadata["valid"] is False
        assert result.metadata["json_parseable"] is True

    def test_missing_schema(self):
        """Missing schema receives zero score."""
        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": 25}',
            metadata={},
        )

        assert result.score == 0.0
        assert result.metadata["valid"] is False

    def test_empty_schema_accepts_valid_json(self):
        """An empty JSON Schema accepts any valid JSON value."""
        result = self.metric.evaluate(
            answer='{"name": "Alice"}',
            metadata={"json_schema": {}},
        )

        assert result.score == 1.0
        assert result.metadata["valid"] is True
        assert result.metadata["json_parseable"] is True

    def test_extra_property_is_not_fully_conformant(self):
        """Extra properties prevent full schema conformance."""
        schema = {
            **self.schema,
            "additionalProperties": False,
        }

        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": 25, "extra": "value"}',
            metadata={"json_schema": schema},
        )

        assert result.score < 1.0
        assert result.metadata["valid"] is False

    def test_extra_property_scores_above_wrong_field(self):
        """All-valid fields plus an extra key outscores a wrongly typed field."""
        schema = {
            **self.schema,
            "additionalProperties": False,
        }

        extra = self.metric.evaluate(
            answer='{"name": "Alice", "age": 25, "extra": "value"}',
            metadata={"json_schema": schema},
        )
        wrong = self.metric.evaluate(
            answer='{"name": "Alice", "age": "twenty"}',
            metadata={"json_schema": schema},
        )

        assert 0.0 < extra.score < 1.0
        assert extra.score > wrong.score

    def test_missing_required_key_outside_properties(self):
        """A required key not declared in properties still blocks a full score."""
        schema = {**self.schema, "required": ["name", "age", "email"]}

        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": 25}',
            metadata={"json_schema": schema},
        )

        assert 0.0 < result.score < 1.0
        assert result.metadata["valid"] is False

    @pytest.mark.parametrize(
        ("extra_schema", "answer"),
        [
            (
                {"additionalProperties": {"type": "integer"}},
                '{"name": "Alice", "age": 25, "extra": "value"}',
            ),
            (
                {"patternProperties": {"^x": {"type": "integer"}}},
                '{"name": "Alice", "age": 25, "x1": "value"}',
            ),
            (
                {
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                        "email": {"type": "string"},
                    },
                    "allOf": [{"required": ["email"]}],
                },
                '{"name": "Alice", "age": 25}',
            ),
            (
                {"allOf": [{"properties": {"age": {"minimum": 30}}}]},
                '{"name": "Alice", "age": 25}',
            ),
        ],
    )
    def test_any_violation_blocks_full_score(self, extra_schema, answer):
        """No schema violation, wherever it is reported, yields a 1.0 score."""
        result = self.metric.evaluate(
            answer=answer,
            metadata={"json_schema": {**self.schema, **extra_schema}},
        )

        assert result.score < 1.0
        assert result.metadata["valid"] is False

    def test_false_boolean_schema_rejects_without_error(self):
        """The ``false`` boolean schema is valid and rejects every value."""
        result = self.metric.evaluate(
            answer='{"name": "Alice"}',
            metadata={"json_schema": False},
        )

        assert result.score == 0.0
        assert result.metadata["valid"] is False
        assert result.metadata["json_parseable"] is True

    def test_invalid_schema_scores_zero(self):
        """A malformed schema receives zero score instead of raising."""
        result = self.metric.evaluate(
            answer='{"name": "Alice"}',
            metadata={"json_schema": {"type": "not-a-type"}},
        )

        assert result.score == 0.0
        assert result.reason == "Invalid JSON schema"
        assert result.metadata["valid"] is False

    def test_unresolvable_ref_scores_zero(self):
        """A schema whose $ref points nowhere receives zero instead of raising."""
        result = self.metric.evaluate(
            answer='{"name": "Alice"}',
            metadata={"json_schema": {"$ref": "#/$defs/missing"}},
        )

        assert result.score == 0.0
        assert result.metadata["valid"] is False
        assert result.metadata["json_parseable"] is True

    def test_property_local_ref_resolves(self):
        """Per-property scoring resolves $refs against the root schema."""
        schema = {
            "type": "object",
            "properties": {
                "name": {"$ref": "#/$defs/name"},
                "age": {"type": "integer"},
            },
            "$defs": {"name": {"type": "string"}},
        }
        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": "old"}',
            metadata={"json_schema": schema},
        )

        assert result.score == 0.5
        assert result.metadata["valid_properties"] == 1

    def test_property_with_own_id_resolves_ref_in_its_scope(self):
        """A property with its own $id resolves local $refs within that resource."""
        schema = {
            "type": "object",
            "properties": {
                "name": {
                    "$id": "https://example.com/name",
                    "$defs": {"value": {"type": "string"}},
                    "$ref": "#/$defs/value",
                },
                "age": {"type": "integer"},
            },
        }
        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": "old"}',
            metadata={"json_schema": schema},
        )

        assert result.score == 0.5
        assert result.metadata["valid_properties"] == 1

    def test_root_combinator_does_not_double_count_field(self):
        """A root anyOf failing only because of a bad field adds no extra check."""
        schema = {
            **self.schema,
            "anyOf": [{"properties": {"age": {"type": "integer"}}}],
        }
        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": "old"}',
            metadata={"json_schema": schema},
        )

        assert result.score == 0.5
        assert result.metadata["total_checks"] == 2

    def test_total_checks_includes_schema_level_failure(self):
        """total_checks reports the denominator used for the score."""
        schema = {**self.schema, "additionalProperties": False}
        result = self.metric.evaluate(
            answer='{"name": "Alice", "age": 25, "extra": 1}',
            metadata={"json_schema": schema},
        )

        assert result.metadata["total_properties"] == 2
        assert result.metadata["total_checks"] == 3
        assert result.score == result.metadata["valid_properties"] / 3


class TestSemanticSimilarity:
    """Tests for SemanticSimilarity metric."""

    def setup_method(self):
        self.metric = SemanticSimilarity()

    def test_identical_meaning(self):
        """Same meaning returns high score."""
        import sys
        from unittest.mock import MagicMock, patch

        import numpy as np

        if hasattr(self.metric, "_cached_model"):
            delattr(self.metric, "_cached_model")

        mock_st = MagicMock()
        mock_st.return_value.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0]])
        mock_sklearn = MagicMock()
        mock_sklearn.cosine_similarity.return_value = np.array([[0.8]])

        with patch.dict(
            sys.modules,
            {
                "sentence_transformers": mock_st,
                "sklearn": MagicMock(metrics=MagicMock(pairwise=mock_sklearn)),
                "sklearn.metrics": MagicMock(pairwise=mock_sklearn),
                "sklearn.metrics.pairwise": mock_sklearn,
            },
        ):
            result = self.metric.evaluate(
                answer="The car is red",
                ground_truth="The automobile is red",
            )
        assert result.score > 0.7

    def test_different_meaning(self):
        """Different meaning returns lower score."""
        import sys
        from unittest.mock import MagicMock, patch

        import numpy as np

        if hasattr(self.metric, "_cached_model"):
            delattr(self.metric, "_cached_model")

        mock_st = MagicMock()
        mock_st.return_value.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])
        mock_sklearn = MagicMock()
        mock_sklearn.cosine_similarity.return_value = np.array([[0.0]])

        with patch.dict(
            sys.modules,
            {
                "sentence_transformers": mock_st,
                "sklearn": MagicMock(metrics=MagicMock(pairwise=mock_sklearn)),
                "sklearn.metrics": MagicMock(pairwise=mock_sklearn),
                "sklearn.metrics.pairwise": mock_sklearn,
            },
        ):
            result = self.metric.evaluate(
                answer="The sky is blue",
                ground_truth="Python is a programming language",
            )
        assert result.score < 0.7

    def test_empty_answer(self):
        """Empty answer returns 0."""
        result = self.metric.evaluate(answer="", ground_truth="Some text")
        assert result.score == 0.0

    def _word_overlap_score(self, answer: str) -> float:
        """Exercise the fallback when the transformer dependency is unavailable."""
        from unittest.mock import patch

        with patch.object(
            self.metric, "_evaluate_with_transformers", side_effect=ImportError
        ) as mock_transformers:
            result = self.metric.evaluate(
                answer=answer, ground_truth="Attach the trace before you rerun"
            )

        mock_transformers.assert_called_once()
        assert result.metadata["method"] == "word_overlap"
        return result.score

    def test_word_overlap_identical(self) -> None:
        assert self._word_overlap_score("Attach the trace before you rerun") == 1.0

    def test_word_overlap_partial(self) -> None:
        """Replacing 'before' with 'after' leaves five shared words out of seven."""
        score = self._word_overlap_score("Attach the trace after you rerun")
        assert score == pytest.approx(5 / 7)

    def test_word_overlap_ignores_case_and_repetition(self) -> None:
        """Only 'job' adds a new word after lowercasing and deduplication."""
        score = self._word_overlap_score("ATTACH the trace before you rerun the job")
        assert score == pytest.approx(6 / 7)

    def test_word_overlap_disjoint(self) -> None:
        assert self._word_overlap_score("Check application logs") == 0.0

    def test_word_overlap_whitespace_only(self) -> None:
        """Spaces reach the fallback but yield no words after splitting."""
        assert self._word_overlap_score("   ") == 0.0


class TestFaithfulness:
    """Tests for Faithfulness metric, without the NLI model."""

    @pytest.fixture(autouse=True)
    def no_nli_model(self):
        """Make the metric fall back to word overlap."""
        with patch(
            "openagent_eval.metrics.generation.faithfulness.check_claims",
            side_effect=ImportError,
        ):
            yield

    def setup_method(self):
        self.metric = Faithfulness()

    def test_supported_answer(self):
        """Answer supported by context."""
        result = self.metric.evaluate(
            answer="Python is a programming language",
            contexts=["Python is a high-level programming language"],
        )
        assert result.score > 0.5

    def test_unsupported_answer(self):
        """Answer not in context."""
        result = self.metric.evaluate(
            answer="Java is compiled",
            contexts=["Python is a programming language"],
        )
        assert result.score < 0.5

    def test_no_contexts(self):
        """No contexts returns 0."""
        result = self.metric.evaluate(
            answer="Some answer",
            contexts=[],
        )
        assert result.score == 0.0


class TestAnswerRelevancy:
    """Tests for AnswerRelevancy metric, without the embedding model."""

    @pytest.fixture(autouse=True)
    def no_embedding_model(self):
        """Make the metric fall back to word overlap."""
        with patch(
            "openagent_eval.metrics.generation.relevancy.cosine",
            side_effect=ImportError,
        ):
            yield

    def setup_method(self):
        self.metric = AnswerRelevancy()

    def test_relevant_answer(self):
        """Answer addresses the question."""
        result = self.metric.evaluate(
            question="What is Python?",
            answer="Python is a programming language",
        )
        # "Python" appears in answer, so score > 0
        assert result.score > 0.0

    def test_irrelevant_answer(self):
        """Answer does not address the question."""
        result = self.metric.evaluate(
            question="What is Python?",
            answer="The weather is nice today",
        )
        # Only "is" overlaps (stop word removed), so low score
        assert result.score < 0.5

    def test_empty_question(self):
        """Empty question returns 0."""
        result = self.metric.evaluate(
            question="",
            answer="Some answer",
        )
        assert result.score == 0.0


class TestHallucinationDetection:
    """Tests for HallucinationDetection metric."""

    def setup_method(self):
        self.metric = HallucinationDetection()

    def evaluate_with_claims(self, supported: int, total: int, **kwargs):
        """Evaluate with a fixed claim check, without DeepEval or the NLI model."""
        claims = ClaimSupport(supported=supported, total=total, model="test-model")
        with (
            patch.object(
                self.metric, "_evaluate_with_deepeval", side_effect=ImportError
            ),
            patch(
                "openagent_eval.metrics.generation.hallucination.check_claims",
                return_value=claims,
            ) as check,
        ):
            result = self.metric.evaluate(**kwargs)
        check.assert_called_once_with(kwargs["answer"], kwargs["contexts"])
        return result

    def test_grounded_answer(self):
        """Answer grounded in context."""
        result = self.evaluate_with_claims(
            supported=1,
            total=1,
            answer="Python is a language",
            contexts=["Python is a programming language"],
        )
        assert result.score == 0.0
        assert result.metadata["method"] == "nli"

    def test_hallucinated_answer(self):
        """Answer not in context."""
        result = self.evaluate_with_claims(
            supported=1,
            total=4,
            answer="Python was created in 1800",
            contexts=["Python is a programming language"],
        )
        assert result.score == 0.75

    def test_no_contexts(self):
        """No contexts means cannot verify."""
        result = self.metric.evaluate(
            answer="Some answer",
            contexts=[],
        )
        assert result.score == 1.0


class TestBERTScore:
    """Tests for BERTScore metric, without the embedding model."""

    @pytest.fixture(autouse=True)
    def no_embedding_model(self):
        """Make the metric fall back to word overlap."""
        with patch(
            "openagent_eval.metrics.generation.bertscore.cosine",
            side_effect=ImportError,
        ):
            yield

    def setup_method(self):
        self.metric = BERTScore()

    def test_identical(self):
        """Identical text returns high score."""
        import sys
        from unittest.mock import MagicMock, patch

        mock_precision = MagicMock()
        mock_precision.item.return_value = 0.95
        mock_recall = MagicMock()
        mock_recall.item.return_value = 0.95
        mock_f1 = MagicMock()
        mock_f1.item.return_value = 0.95

        mock_bert_score = MagicMock(return_value=(mock_precision, mock_recall, mock_f1))

        with patch.dict(
            sys.modules,
            {
                "bert_score": mock_bert_score,
            },
        ):
            result = self.metric.evaluate(
                answer="The cat sat on the mat",
                ground_truth="The cat sat on the mat",
            )
        assert result.score > 0.9

    def test_similar_meaning(self):
        """Similar meaning returns moderate-high score."""
        import sys
        from unittest.mock import MagicMock, patch

        mock_precision = MagicMock()
        mock_precision.item.return_value = 0.75
        mock_recall = MagicMock()
        mock_recall.item.return_value = 0.75
        mock_f1 = MagicMock()
        mock_f1.item.return_value = 0.75

        mock_bert_score = MagicMock(return_value=(mock_precision, mock_recall, mock_f1))

        with patch.dict(
            sys.modules,
            {
                "bert_score": mock_bert_score,
            },
        ):
            result = self.metric.evaluate(
                answer="The feline sat on the mat",
                ground_truth="The cat sat on the mat",
            )
        assert result.score > 0.5

    def test_different(self):
        """Different content returns lower score."""
        import sys
        from unittest.mock import MagicMock, patch

        mock_precision = MagicMock()
        mock_precision.item.return_value = 0.2
        mock_recall = MagicMock()
        mock_recall.item.return_value = 0.2
        mock_f1 = MagicMock()
        mock_f1.item.return_value = 0.2

        mock_bert_score = MagicMock(return_value=(mock_precision, mock_recall, mock_f1))

        with patch.dict(
            sys.modules,
            {
                "bert_score": mock_bert_score,
            },
        ):
            result = self.metric.evaluate(
                answer="Python is a language",
                ground_truth="The cat sat on the mat",
            )
        assert result.score < 0.6


# ------------------------------------------------------------------ #
# L22 regression: cosine clamp/rescale for SemanticSimilarity         #
# ------------------------------------------------------------------ #
class TestSimilarityCosineClamp:
    """L22: SemanticSimilarity must clamp/rescale cosine into [0, 1]."""

    def test_negative_cosine_returns_non_negative(self):
        """L22: Even with negative cosine similarity, score must be >= 0."""
        import sys
        from unittest.mock import MagicMock, patch

        import numpy as np

        metric = SemanticSimilarity()
        # Clear any cached model so the lazy import path is taken
        if hasattr(metric, "_cached_model"):
            delattr(metric, "_cached_model")

        # Mock the SentenceTransformer so it returns controlled embeddings
        mock_st = MagicMock()
        mock_st.return_value.encode.return_value = np.array([[1.0, 0.0], [-1.0, 0.0]])
        # Mock cosine_similarity to return -1.0
        mock_sklearn = MagicMock()
        mock_sklearn.cosine_similarity.return_value = np.array([[-1.0]])

        with patch.dict(
            sys.modules,
            {
                "sentence_transformers": mock_st,
                "sklearn": MagicMock(metrics=MagicMock(pairwise=mock_sklearn)),
                "sklearn.metrics": MagicMock(pairwise=mock_sklearn),
                "sklearn.metrics.pairwise": mock_sklearn,
            },
        ):
            result = metric.evaluate(answer="a", ground_truth="b")

        assert result.score >= 0.0
        assert result.score <= 1.0

    def test_zero_cosine_returns_half(self):
        """L22: Cosine of 0.0 maps to 0.5 after rescaling."""
        import sys
        from unittest.mock import MagicMock, patch

        import numpy as np

        metric = SemanticSimilarity()
        if hasattr(metric, "_cached_model"):
            delattr(metric, "_cached_model")

        mock_st = MagicMock()
        mock_st.return_value.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])
        mock_sklearn = MagicMock()
        mock_sklearn.cosine_similarity.return_value = np.array([[0.0]])

        with patch.dict(
            sys.modules,
            {
                "sentence_transformers": mock_st,
                "sklearn": MagicMock(metrics=MagicMock(pairwise=mock_sklearn)),
                "sklearn.metrics": MagicMock(pairwise=mock_sklearn),
                "sklearn.metrics.pairwise": mock_sklearn,
            },
        ):
            result = metric.evaluate(answer="a", ground_truth="b")

        assert result.score == pytest.approx(0.5)


class TestBERTScoreCosineClamp:
    """L22: BERTScore must clamp F1 into [0, 1]."""

    def test_negative_f1_clamped_to_zero(self):
        """L22: Even if BERTScore returns negative F1, score must be >= 0."""
        from unittest.mock import MagicMock, patch

        metric = BERTScore()
        mock_precision = MagicMock()
        mock_precision.item.return_value = -0.1
        mock_recall = MagicMock()
        mock_recall.item.return_value = -0.2
        mock_f1 = MagicMock()
        mock_f1.item.return_value = -0.15

        # Mock the bert_score module so `from bert_score import score` works.
        mock_bert_score_module = MagicMock()
        mock_bert_score_module.score.return_value = (
            mock_precision,
            mock_recall,
            mock_f1,
        )
        with patch.dict("sys.modules", {"bert_score": mock_bert_score_module}):
            result = metric.evaluate(answer="a", ground_truth="b")
        assert result.score >= 0.0
        assert result.score <= 1.0
