"""Unit tests for NLI-based scoring module.

Tests NLIJudge, ClaimExtractor, EvidenceFinder, and LLMJudgeMetric.
"""

from __future__ import annotations

import re
import sys
from unittest.mock import MagicMock, patch

import pytest

from openagent_eval.exceptions.metric import MetricExecutionError
from openagent_eval.metrics.generation._claims import check_claims
from openagent_eval.metrics.generation.llm_judge import (
    FAITHFULNESS_CRITERIA,
    RELEVANCY_CRITERIA,
    LLMJudgeMetric,
)
from openagent_eval.metrics.nli import (
    Claim,
    ClaimExtractor,
    EvidenceFinder,
    EvidenceMatch,
    NLIJudge,
    NLILabel,
    NLIResult,
)

# ============================================================
# NLIResult Tests
# ============================================================


class TestNLIResult:
    """Tests for NLIResult dataclass."""

    def test_valid_result(self):
        result = NLIResult(
            label=NLILabel.ENTAILMENT,
            score=0.95,
            entailed_score=0.95,
        )
        assert result.label == NLILabel.ENTAILMENT
        assert result.score == 0.95
        assert result.entailed_score == 0.95

    def test_invalid_score_too_high(self):
        with pytest.raises(ValueError, match="Score must be between"):
            NLIResult(
                label=NLILabel.ENTAILMENT,
                score=1.5,
                entailed_score=0.9,
            )

    def test_invalid_score_too_low(self):
        with pytest.raises(ValueError, match="Score must be between"):
            NLIResult(
                label=NLILabel.ENTAILMENT,
                score=-0.1,
                entailed_score=0.9,
            )

    def test_invalid_entailed_score(self):
        with pytest.raises(ValueError, match="Entailed score must be between"):
            NLIResult(
                label=NLILabel.ENTAILMENT,
                score=0.9,
                entailed_score=1.5,
            )


# ============================================================
# Claim Tests
# ============================================================


class TestClaim:
    """Tests for Claim dataclass."""

    def test_valid_claim(self):
        claim = Claim(text="Python is open source", index=0)
        assert claim.text == "Python is open source"
        assert claim.index == 0

    def test_claim_immutable(self):
        claim = Claim(text="Test", index=0)
        with pytest.raises(AttributeError):
            claim.text = "Changed"  # type: ignore[misc]


# ============================================================
# ClaimExtractor Tests
# ============================================================


class TestClaimExtractor:
    """Tests for ClaimExtractor."""

    def setup_method(self):
        self.extractor = ClaimExtractor()

    def test_extract_empty_answer(self):
        claims = self.extractor.extract("")
        assert claims == []

    def test_extract_whitespace_only(self):
        claims = self.extractor.extract("   ")
        assert claims == []

    def test_extract_single_sentence(self):
        claims = self.extractor.extract("Python was created in 1991.")
        assert len(claims) >= 1
        assert "1991" in claims[0].text

    def test_extract_multiple_sentences(self):
        text = "Python was created in 1991. It is open source. It supports multiple paradigms."
        claims = self.extractor.extract(text)
        assert len(claims) >= 2

    def test_extract_compound_sentence(self):
        text = "Python is popular, and it is easy to learn."
        claims = self.extractor.extract(text)
        # Should split on ", and"
        assert len(claims) >= 1

    @pytest.mark.parametrize(
        "answer",
        [
            "The app supports English, Hindi, and Tamil",
            "The app supports **English, Hindi, and Tamil**",
            "Delivery is available in Delhi, Mumbai, and Navi Mumbai",
            "English, Hindi, and Tamil are supported",
            "The plan includes email, chat, and support that is open all day",
            "Orders of 5,000 dollars, 10,000 dollars, and 20,000 dollars are reviewed",
            "It imports the data, trains a model, and exports the results",
            "The account is locked, logged, and will be closed",
            "The plan is fast, but expensive",
        ],
    )
    def test_extract_keeps_lists_in_one_claim(self, answer):
        """A list item on its own is not a claim that a context can support."""
        assert [c.text for c in self.extractor.extract(f"{answer}.")] == [answer]

    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            (
                "Python is popular, and it is easy to learn.",
                ["Python is popular", "it is easy to learn"],
            ),
            (
                "Returns are free, but refunds take five days.",
                ["Returns are free", "refunds take five days"],
            ),
            (
                "It supports English, Hindi, and Tamil, and it is free.",
                ["It supports English, Hindi, and Tamil", "it is free"],
            ),
            (
                "Returns are free in Delhi, Mumbai, and Pune, but shipping is not free.",
                ["Returns are free in Delhi, Mumbai, and Pune", "shipping is not free"],
            ),
            (
                "In 1991, Python was released, and the project is still active.",
                ["In 1991, Python was released", "the project is still active"],
            ),
        ],
    )
    def test_extract_still_splits_joined_statements(self, answer, expected):
        assert [c.text for c in self.extractor.extract(answer)] == expected

    def test_extract_claims_have_indices(self):
        text = "First claim. Second claim. Third claim."
        claims = self.extractor.extract(text)
        for i, claim in enumerate(claims):
            assert claim.index == i

    def test_extract_with_context(self):
        answer = "Python is open source."
        contexts = ["Python is a programming language.", "Java is compiled."]
        paired = self.extractor.extract_with_context(answer, contexts)
        assert len(paired) >= 1
        assert paired[0][0].text  # Claim text not empty
        assert paired[0][1]  # Context not empty

    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            # List markers at the start of a line
            ("1. Alpha.\n2. Beta.\n3. Gamma.", ["Alpha", "Beta", "Gamma"]),
            ("1) Alpha.\n2) Beta.", ["Alpha", "Beta"]),
            ("- Alpha.\n* Beta.\n  \u2022 Gamma.", ["Alpha", "Beta", "Gamma"]),
            ("3. Gamma.\n4. Delta.", ["Gamma", "Delta"]),
            ("1. Alpha.", ["Alpha"]),
            ("1. Alpha? No.\n2. Beta.", ["Alpha", "No", "Beta"]),
            # Numbered items without full stops stay separate claims
            ("1. Alpha\r\n2. Beta", ["Alpha", "Beta"]),
            ("Details:\n\n1. Alpha\n2. Beta", ["Details: Alpha", "Beta"]),
            # List markers after a sentence end
            ("Sure! 1. Alpha. 2. Beta.", ["Sure", "Alpha", "Beta"]),
            ("Steps: 1. Alpha. 2. Beta.", ["Steps: Alpha", "Beta"]),
            ("Alpha. - Beta. \u2022 Gamma.", ["Alpha", "Beta", "Gamma"]),
        ],
    )
    def test_extract_ignores_list_markers(self, answer, expected):
        claims = [claim.text for claim in self.extractor.extract(answer)]
        assert claims == expected

    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            ("1998", ["1998"]),
            ("1998.", ["1998"]),
            ("[1, 2]", ["[1, 2]"]),
            ("It sold 3.5 million.", ["It sold 3.5 million"]),
            (
                "It opened in 1998. The city grew.",
                ["It opened in 1998", "The city grew"],
            ),
            ("8. They orbit the Sun.", ["8", "They orbit the Sun"]),
            (
                "It ends Dec. 1. Shop Dec. 2. Bye.",
                ["It ends Dec", "1", "Shop Dec", "2", "Bye"],
            ),
            ("Score: 1. Rank: 2.", ["Score: 1", "Rank: 2"]),
            ("-5 degrees is well-known.", ["-5 degrees is well-known"]),
            ("It was cold. -5 degrees.", ["It was cold", "-5 degrees"]),
            ("Prices [in USD] rose.", ["Prices [in USD] rose"]),
            ("The law [1998] passed.", ["The law [1998] passed"]),
            ("Use items[0] first.", ["Use items[0] first"]),
            # Citations need the contexts, so check_claims handles them
            ("Refunds are paid [2].", ["Refunds are paid [2]"]),
        ],
    )
    def test_extract_keeps_numbers_and_brackets(self, answer, expected):
        claims = [claim.text for claim in self.extractor.extract(answer)]
        assert claims == expected


# ============================================================
# check_claims Tests (with mocked NLI)
# ============================================================


def _checked_claims(answer: str, contexts: list[str]) -> list[str]:
    """Return the claims that check_claims passes to the NLI model."""
    with (
        patch("openagent_eval.metrics.nli.judge.get_default_judge"),
        patch.object(EvidenceFinder, "score_faithfulness") as score,
    ):
        score.return_value = (0.0, [])
        check_claims(answer, contexts)
    return [claim.text for claim in score.call_args.args[0]]


class TestCheckClaimsCitations:
    """check_claims removes citations of its contexts, but not bracketed values."""

    CONTEXTS = [
        "Shipping is free.",
        "Refunds are paid to the original card.",
        "Refunds take from 1 to 5 days.",
    ]

    @pytest.mark.parametrize(
        ("answer", "source"),
        [
            ("The function returns [1, 2, 3].", "The function returns [1, 2]."),
            ("The valid range is [1, 10].", "The valid range is [1, 5]."),
            (
                "The retries setting accepts values in [1, 10].",
                "The retries setting accepts values in [1, 5].",
            ),
            (
                "Sorting the sample list prints [9, 5, 1].",
                "Sorting the sample list prints [1, 5, 9].",
            ),
            (
                "sorted([3, 1, 2]) returns [3, 2, 1].",
                "sorted([3, 1, 2]) returns [1, 2, 3].",
            ),
            ("The answer is stored in row[2].", "The answer is stored in row[1]."),
            ("The bug is in items[3].", "The bug is in items[1]."),
            ("The normal range is [10-20] mg.", "The normal range is [5-8] mg."),
            ("The function returns [1].", "The function returns [ -0.5, 2 ]."),
        ],
    )
    def test_keeps_values_when_a_context_has_brackets(self, answer, source):
        contexts = ["Unrelated text.", "More text.", source]
        assert _checked_claims(answer, contexts) == [answer.rstrip(".")]

    @pytest.mark.parametrize(
        "answer",
        [
            # Numbers that no context has, or in an order citations don't use
            "The valid range is [1, 10].",
            "The retries setting accepts values in [1, 10].",
            "The normal range is [10-20] mg.",
            "Sorting the sample list prints [9, 5, 1].",
            "sorted([3, 1, 2]) returns [3, 2, 1].",
            "The function returns [2, 2].",
            "The function returns [0, 1].",
            "Refunds are paid [4].",
            "Refunds are paid [2-4].",
            "Refunds are paid [1][4].",
            # Indexes and links
            "The answer is stored in row[2].",
            "The bug is in items[3].",
            "The bug is in grid[2][3].",
            "The policy [2](https://example.com) applies.",
            # The text before the bracket can't end there
            "The valid range is [1, 3].",
            "It's [2].",
            "The retries setting accepts values in [1, 3].",
            "The server picks the [2] option.",
            "The valid range is **[1, 3]**.",
            "Its value is x = [3].",
            "[1, 2] is the output.",
        ],
    )
    def test_keeps_values_when_contexts_use_words(self, answer):
        assert _checked_claims(answer, self.CONTEXTS) == [answer.rstrip(".")]

    @pytest.mark.parametrize(
        "answer",
        ["Which one is prime? [2]", "It prints this:\n[2, 3]", "- [2, 3]\n- [1, 3]"],
    )
    def test_keeps_values_that_stand_alone(self, answer):
        claims = " ".join(_checked_claims(answer, self.CONTEXTS))
        assert re.findall(r"\[.*?\]", claims) == re.findall(r"\[.*?\]", answer)

    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            (
                "Refunds are paid to the original card [2].",
                ["Refunds are paid to the original card"],
            ),
            ("Paid to the card. [2]", ["Paid to the card"]),
            ("Paid to the card.[2] It is free.", ["Paid to the card", "It is free"]),
            ("Refunds are paid [2] to the card.", ["Refunds are paid to the card"]),
            ("Customers get refunds [2].", ["Customers get refunds"]),
            (
                "Refunds are paid [2], and shipping is free [1][3].",
                ["Refunds are paid", "shipping is free"],
            ),
            ("Paid to the card [1, 3].", ["Paid to the card"]),
            ("Paid to the card [1-3].", ["Paid to the card"]),
            ("Paid to the card [1\u20133].", ["Paid to the card"]),
            (
                "\u9000\u6b3e\u4f1a\u9000\u56de\u539f\u5361[2]\u3002",
                ["\u9000\u6b3e\u4f1a\u9000\u56de\u539f\u5361\u3002"],
            ),
        ],
    )
    def test_removes_citations(self, answer, expected):
        assert _checked_claims(answer, self.CONTEXTS) == expected


# ============================================================
# EvidenceFinder Tests (with mocked NLI)
# ============================================================


class TestEvidenceFinder:
    """Tests for EvidenceFinder with mocked NLI judge."""

    def setup_method(self):
        self.mock_judge = MagicMock(spec=NLIJudge)
        self.finder = EvidenceFinder(judge=self.mock_judge)

    def test_find_evidence_empty_contexts(self):
        claim = Claim(text="Test claim", index=0)
        result = self.finder.find_evidence(claim, [])
        assert result is None

    def test_find_evidence_best_match(self):
        claim = Claim(text="Python is open source", index=0)
        contexts = [
            "Python is a compiled language.",
            "Python is open source and free.",
        ]

        # Mock NLI results: second context entails better
        self.mock_judge.evaluate.side_effect = [
            NLIResult(label=NLILabel.NEUTRAL, score=0.6, entailed_score=0.3),
            NLIResult(label=NLILabel.ENTAILMENT, score=0.9, entailed_score=0.9),
        ]

        result = self.finder.find_evidence(claim, contexts)
        assert result is not None
        assert result.evidence == contexts[1]
        assert result.nli_result.entailed_score == 0.9

    def test_score_faithfulness_all_supported(self):
        claims = [
            Claim(text="Claim 1", index=0),
            Claim(text="Claim 2", index=1),
        ]
        contexts = ["Context 1", "Context 2"]

        self.mock_judge.evaluate.return_value = NLIResult(
            label=NLILabel.ENTAILMENT, score=0.95, entailed_score=0.95
        )

        score, matches = self.finder.score_faithfulness(claims, contexts)
        assert score == 1.0
        assert len(matches) == 2

    def test_score_faithfulness_none_supported(self):
        claims = [
            Claim(text="Claim 1", index=0),
            Claim(text="Claim 2", index=1),
        ]
        contexts = ["Context 1"]

        self.mock_judge.evaluate.return_value = NLIResult(
            label=NLILabel.CONTRADICTION, score=0.9, entailed_score=0.05
        )

        score, matches = self.finder.score_faithfulness(claims, contexts, threshold=0.5)
        assert score == 0.0

    def test_score_faithfulness_empty_claims(self):
        score, matches = self.finder.score_faithfulness([], ["context"])
        assert score == 1.0
        assert matches == []


# ============================================================
# NLIJudge Tests (with mocked pipeline)
# ============================================================


class TestNLIJudge:
    """Tests for NLIJudge with mocked pipeline."""

    def setup_method(self):
        self.judge = NLIJudge(model_name="test-model")

    def test_model_name_property(self):
        assert self.judge.model_name == "test-model"
        default_judge = NLIJudge()
        assert default_judge.model_name == NLIJudge.DEFAULT_MODEL

    def test_empty_premise(self):
        result = self.judge.evaluate(premise="", hypothesis="test")
        assert result.label == NLILabel.NEUTRAL
        assert result.entailed_score == 0.0

    def test_empty_hypothesis(self):
        result = self.judge.evaluate(premise="test", hypothesis="")
        assert result.label == NLILabel.NEUTRAL
        assert result.entailed_score == 0.0

    def test_evaluate_entailment(self):
        mock_pipe = MagicMock()
        mock_pipe.return_value = [
            {"label": "entailment", "score": 0.95},
            {"label": "neutral", "score": 0.03},
            {"label": "contradiction", "score": 0.02},
        ]

        judge = NLIJudge()
        judge._pipeline = mock_pipe

        result = judge.evaluate(
            premise="The sky is blue.", hypothesis="The sky has a color."
        )
        assert result.label == NLILabel.ENTAILMENT
        assert result.entailed_score == 0.95
        mock_pipe.assert_called_once_with(
            {"text": "The sky is blue.", "text_pair": "The sky has a color."},
            truncation="only_first",
        )

    def test_evaluate_contradiction(self):
        mock_pipe = MagicMock()
        mock_pipe.return_value = [
            {"label": "entailment", "score": 0.05},
            {"label": "neutral", "score": 0.1},
            {"label": "contradiction", "score": 0.85},
        ]

        judge = NLIJudge()
        judge._pipeline = mock_pipe

        result = judge.evaluate(
            premise="The sky is blue.", hypothesis="The sky is red."
        )
        assert result.label == NLILabel.CONTRADICTION
        assert result.score == 0.85

    def test_rejects_unrecognized_labels(self):
        self.judge._pipeline = MagicMock(
            return_value=[{"label": "LABEL_0", "score": 1.0}]
        )

        with pytest.raises(ValueError, match="unexpected labels"):
            self.judge.evaluate("A premise", "A claim")

    def test_batch_evaluate(self):
        with patch.object(NLIJudge, "evaluate") as mock_eval:
            mock_eval.return_value = NLIResult(
                label=NLILabel.ENTAILMENT, score=0.9, entailed_score=0.9
            )
            judge = NLIJudge()
            results = judge.batch_evaluate(
                [
                    ("premise1", "hyp1"),
                    ("premise2", "hyp2"),
                ]
            )
            assert len(results) == 2
            assert all(r.label == NLILabel.ENTAILMENT for r in results)


# ============================================================
# LLMJudgeMetric Tests (with mocked provider)
# ============================================================


class TestLLMJudgeMetric:
    """Tests for LLMJudgeMetric with mocked LLM provider."""

    def setup_method(self):
        self.mock_provider = MagicMock()
        self.mock_provider.name = "test_provider"
        self.mock_provider.generate = MagicMock(return_value="0.85")

    def test_judge_criteria_defaults(self):
        criteria = FAITHFULNESS_CRITERIA
        assert criteria.name == "faithfulness"
        assert criteria.passing_threshold == 0.7

    def test_llm_judge_metric_name(self):
        metric = LLMJudgeMetric(
            provider=self.mock_provider,
            criteria=RELEVANCY_CRITERIA,
        )
        assert metric.name == "llm_judge_relevancy"

    def test_llm_judge_missing_inputs(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        result = metric.evaluate(premise="", hypothesis="test")
        assert result.score == 0.0
        assert "Missing" in result.reason

    def test_llm_judge_parse_score_decimal(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score('{"score": 0.85}')
        assert score == 0.85

    def test_llm_judge_parse_score_plain_decimal_backward_compat(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score("0.92")
        assert score == 0.92

    def test_llm_judge_parse_score_labeled_fallback(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score("Score: 0.85")
        assert score == 0.85

    def test_llm_judge_parse_score_case_insensitive_json_key(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score('{"Score": 0.77}')
        assert score == 0.77

    def test_llm_judge_parse_score_empty_response(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score("   ")

    def test_llm_judge_parse_score_invalid_json_value(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score('{"score": "high"}')

    @pytest.mark.parametrize(
        "response",
        [
            '{"score": "NaN"}',
            '{"score": "Infinity"}',
            '{"score": "-Infinity"}',
            '{"score": NaN}',
        ],
    )
    def test_llm_judge_parse_score_non_finite_json_value(self, response: str) -> None:
        """Non-finite scores are not usable scores."""
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score(response)

    def test_llm_judge_parse_score_nan_falls_back_to_labeled(self) -> None:
        """Use the labeled score when the JSON score is NaN."""
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score('{"score": "NaN"}\n\nScore: 0.85')
        assert score == 0.85

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ('{"score": "-Infinity"} Score: 0.85e-1', 0.085),
            ("Score: 8.5e-1", 0.85),
            ("Score: 8.5e-2", 0.085),
        ],
    )
    def test_llm_judge_parse_labeled_score_in_scientific_notation(
        self, response: str, expected: float
    ) -> None:
        """Read the full exponent of a labeled score."""
        metric = LLMJudgeMetric(provider=self.mock_provider)
        assert metric._parse_score(response) == expected

    def test_llm_judge_labeled_score_overflow_is_not_a_score(self) -> None:
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score("Score: 1e400")

    def test_llm_judge_parse_score_malformed_json_falls_back(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score('{"score" 0.85}')

    def test_llm_judge_parse_score_malformed_json_falls_back_to_labeled(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score('{"score" 0.85} Score: 0.85')
        assert score == 0.85

    def test_llm_judge_parse_score_ten_point_scale(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score('{"score": 8.5}')
        assert score == 0.85

    def test_llm_judge_parse_score_json_with_fence(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score('```json\n{"score": 0.72}\n```')
        assert score == 0.72

    def test_llm_judge_parse_score_percentage(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score('{"score": 85}')
        assert score == 0.85  # 85 / 100

    def test_llm_judge_parse_score_keyword_yes(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score("Yes, the answer is excellent")

    def test_llm_judge_parse_score_keyword_no(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score("No, not at all")

    def test_llm_judge_parse_score_avoids_false_keyword_match(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score("This is not excellent but acceptable")

    def test_llm_judge_parse_score_prefers_json_over_ambiguous_text(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        score = metric._parse_score(
            'There are 5 reasons why this is a score of 9 {"score": 0.9}'
        )
        assert score == 0.9

    def test_llm_judge_parse_score_neutral(self):
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(ValueError, match="no score"):
            metric._parse_score("some random text")

    def test_llm_judge_evaluate_success(self):
        self.mock_provider.generate.return_value = '{"score": 0.92}'
        metric = LLMJudgeMetric(provider=self.mock_provider)
        result = metric.evaluate(premise="context", hypothesis="answer")
        assert result.score == 0.92
        assert result.metadata["method"] == "llm_judge"

    def test_llm_judge_evaluate_failure(self):
        self.mock_provider.generate.side_effect = Exception("API error")
        metric = LLMJudgeMetric(provider=self.mock_provider)
        with pytest.raises(MetricExecutionError, match="API error"):
            metric.evaluate(premise="context", hypothesis="answer")


# ============================================================
# MetricResult Integration Tests
# ============================================================


class TestMetricResultNLI:
    """Test that NLI-based metrics return proper MetricResult."""

    def test_nli_result_is_frozen(self):
        result = NLIResult(
            label=NLILabel.ENTAILMENT,
            score=0.9,
            entailed_score=0.9,
        )
        with pytest.raises(AttributeError):
            result.score = 0.5  # type: ignore[misc]

    def test_claim_is_frozen(self):
        claim = Claim(text="test", index=0)
        with pytest.raises(AttributeError):
            claim.text = "changed"  # type: ignore[misc]

    def test_evidence_match_is_frozen(self):
        match = EvidenceMatch(
            claim=Claim(text="test", index=0),
            evidence="context",
            nli_result=NLIResult(
                label=NLILabel.ENTAILMENT,
                score=0.9,
                entailed_score=0.9,
            ),
            all_scores=(),
        )
        with pytest.raises(AttributeError):
            match.evidence = "changed"  # type: ignore[misc]


def test_model_loads_in_full_precision_with_a_token_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Half precision and uncut premises made long texts take minutes."""
    pipe = MagicMock()
    pipe.tokenizer.model_max_length = 10**30
    load = MagicMock(return_value=pipe)
    monkeypatch.setitem(sys.modules, "transformers", MagicMock(pipeline=load))

    assert NLIJudge().pipeline.tokenizer.model_max_length == 512
    assert load.call_args.kwargs["dtype"] == "float32"


class _WordTokenizer:
    """One token per word, with character offsets like a fast tokenizer."""

    is_fast = True
    model_max_length = 512

    def __call__(self, text: str, **kwargs: object) -> dict[str, list]:
        spans = [match.span() for match in re.finditer(r"\S+", text)]
        return {"input_ids": [0] * len(spans), "offset_mapping": spans}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 3


class _CuttingPipeline:
    """Cuts long premises like the real pipeline, and finds the word EVIDENCE."""

    def __init__(self) -> None:
        self.tokenizer = _WordTokenizer()
        self.calls: list[tuple[str, str, object]] = []

    def __call__(
        self, inputs: dict[str, str], truncation: object
    ) -> list[dict[str, object]]:
        premise, hypothesis = inputs["text"], inputs["text_pair"]
        self.calls.append((premise, hypothesis, truncation))
        room = self.tokenizer.model_max_length - len(hypothesis.split()) - 3
        if truncation == "only_first":
            if room <= 0:
                raise ValueError("Sequence to truncate too short")
            premise = " ".join(premise.split()[:room])
        entailed = 0.9 if "EVIDENCE" in premise else 0.1
        return [
            {"label": "entailment", "score": entailed},
            {"label": "neutral", "score": 1.0 - entailed},
            {"label": "contradiction", "score": 0.0},
        ]


def _judge_with(pipe: _CuttingPipeline) -> NLIJudge:
    judge = NLIJudge()
    judge._pipeline = pipe
    return judge


@pytest.mark.parametrize("position", [0, 1000, 1999])
def test_evidence_anywhere_in_a_long_premise_is_found(position: int) -> None:
    words = [f"w{i}" for i in range(2000)]
    words[position] = "EVIDENCE"

    result = _judge_with(_CuttingPipeline()).evaluate(" ".join(words), "A claim.")

    assert result.entailed_score == 0.9
    assert result.label == NLILabel.ENTAILMENT


def test_windows_cover_a_long_premise_with_overlap() -> None:
    pipe = _CuttingPipeline()
    premise = " ".join(f"w{i}" for i in range(2000))

    _judge_with(pipe).evaluate(premise, "A claim.")

    windows = [call[0] for call in pipe.calls]
    assert all(window in premise for window in windows)
    assert max(len(window.split()) for window in windows) <= 512 - 2 - 3
    for start in range(2000 - 63):
        sentence = " " + " ".join(f"w{i}" for i in range(start, start + 64)) + " "
        assert any(sentence in f" {window} " for window in windows), start


def test_premise_that_fits_takes_one_unchanged_call() -> None:
    pipe = _CuttingPipeline()
    premise = "  " + "word " * 507

    _judge_with(pipe).evaluate(premise, "A claim.")

    assert pipe.calls == [(premise, "A claim.", "only_first")]


@pytest.mark.parametrize("premise_words", [5, 1000])
def test_hypothesis_over_the_limit_is_not_cut(premise_words: int) -> None:
    pipe = _CuttingPipeline()
    premise = "word " * premise_words + "EVIDENCE"
    hypothesis = "claim " * 600

    result = _judge_with(pipe).evaluate(premise, hypothesis)

    assert result.entailed_score == 0.9
    assert {(call[1], call[2]) for call in pipe.calls} == {(hypothesis, False)}


def test_slow_tokenizer_reads_the_whole_premise() -> None:
    """Without character offsets the premise can't be split, so it isn't cut."""
    pipe = _CuttingPipeline()
    pipe.tokenizer.is_fast = False
    premise = "word " * 1000 + "EVIDENCE"

    result = _judge_with(pipe).evaluate(premise, "A claim.")

    assert result.entailed_score == 0.9
    assert pipe.calls == [(premise, "A claim.", False)]
