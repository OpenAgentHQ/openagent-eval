"""Tests for retrieval metrics."""

from __future__ import annotations

import pytest

from openagent_eval.metrics.retrieval import (
    MRR,
    NDCG,
    ContextPrecision,
    ContextRecall,
    HitRate,
    PrecisionAtK,
    RecallAtK,
)


class TestContextPrecision:
    """Tests for ContextPrecision metric."""

    def setup_method(self):
        self.metric = ContextPrecision()

    def test_perfect_precision(self):
        """All retrieved contexts are relevant."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx2"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 1.0

    def test_zero_precision(self):
        """No retrieved contexts are relevant."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx_b"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 0.0

    def test_partial_precision(self):
        """Some retrieved contexts are relevant."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx_a"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 0.5

    def test_no_retrieved_contexts(self):
        """No contexts retrieved returns 0."""
        result = self.metric.evaluate(
            retrieved_contexts=[],
            ground_truth_contexts=["ctx1"],
        )
        assert result.score == 0.0

    def test_no_ground_truth(self):
        """No ground truth returns 0."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1"],
            ground_truth_contexts=[],
        )
        assert result.score == 0.0


class TestContextRecall:
    """Tests for ContextRecall metric."""

    def setup_method(self):
        self.metric = ContextRecall()

    def test_perfect_recall(self):
        """All ground truth contexts retrieved."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx2", "ctx3"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 1.0

    def test_zero_recall(self):
        """No ground truth contexts retrieved."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx_b"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 0.0

    def test_partial_recall(self):
        """Some ground truth contexts retrieved."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx_a"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 0.5

    def test_no_ground_truth(self):
        """No ground truth returns 0."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1"],
            ground_truth_contexts=[],
        )
        assert result.score == 0.0

    def test_no_retrieved(self):
        """No retrieved contexts returns 0."""
        result = self.metric.evaluate(
            retrieved_contexts=[],
            ground_truth_contexts=["ctx1"],
        )
        assert result.score == 0.0


class TestRecallAtK:
    """Tests for RecallAtK metric."""

    def setup_method(self):
        self.metric = RecallAtK()

    def test_hit_in_top_k(self):
        """Relevant context found in top-K."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx1", "ctx_b"],
            ground_truth_contexts=["ctx1"],
            k=2,
        )
        assert result.score == 1.0
        assert result.metadata["relevant_in_top_k"] == 1
        assert result.metadata["relevant_total"] == 1

    def test_miss_in_top_k(self):
        """No relevant context in top-K."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx_b", "ctx1"],
            ground_truth_contexts=["ctx1"],
            k=2,
        )
        assert result.score == 0.0
        assert result.metadata["relevant_in_top_k"] == 0
        assert result.metadata["relevant_total"] == 1

    def test_partial_recall(self):
        """Recall reflects the fraction of relevant contexts recovered."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx_x"],
            ground_truth_contexts=["ctx1", "ctx2", "ctx3"],
            k=2,
        )
        # 1 of 3 relevant contexts in top-2 -> 1/3
        assert result.score == pytest.approx(1 / 3)
        assert result.metadata["relevant_in_top_k"] == 1
        assert result.metadata["relevant_total"] == 3

    def test_default_k(self):
        """Default K uses all retrieved contexts."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1"],
            ground_truth_contexts=["ctx1"],
        )
        assert result.score == 1.0


class TestPrecisionAtK:
    """Tests for PrecisionAtK metric."""

    def setup_method(self):
        self.metric = PrecisionAtK()

    def test_perfect_precision_at_k(self):
        """All top-K contexts are relevant."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx2"],
            ground_truth_contexts=["ctx1", "ctx2"],
            k=2,
        )
        assert result.score == 1.0

    def test_partial_precision_at_k(self):
        """Some top-K contexts are relevant."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx_a"],
            ground_truth_contexts=["ctx1", "ctx2"],
            k=2,
        )
        assert result.score == 0.5

    def test_k_zero(self):
        """K=0 returns 0."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1"],
            ground_truth_contexts=["ctx1"],
            k=0,
        )
        assert result.score == 0.0


class TestHitRate:
    """Tests for HitRate metric."""

    def setup_method(self):
        self.metric = HitRate()

    def test_hit(self):
        """At least one relevant context found."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx1"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 1.0
        assert result.metadata["hit"] is True

    def test_miss(self):
        """No relevant context found."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx_b"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 0.0
        assert result.metadata["hit"] is False


class TestMRR:
    """Tests for MRR metric."""

    def setup_method(self):
        self.metric = MRR()

    def test_first_rank(self):
        """Relevant context at rank 1."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx_a"],
            ground_truth_contexts=["ctx1"],
        )
        assert result.score == 1.0

    def test_second_rank(self):
        """Relevant context at rank 2."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx1"],
            ground_truth_contexts=["ctx1"],
        )
        assert result.score == 0.5

    def test_third_rank(self):
        """Relevant context at rank 3."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx_b", "ctx1"],
            ground_truth_contexts=["ctx1"],
        )
        assert pytest.approx(result.score) == 1.0 / 3.0

    def test_no_relevant(self):
        """No relevant context found."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx_b"],
            ground_truth_contexts=["ctx1"],
        )
        assert result.score == 0.0


class TestNDCG:
    """Tests for NDCG metric."""

    def setup_method(self):
        self.metric = NDCG()

    def test_perfect_ranking(self):
        """All relevant contexts at top positions."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx2"],
            ground_truth_contexts=["ctx1", "ctx2"],
        )
        assert result.score == 1.0

    def test_imperfect_ranking(self):
        """Relevant context not at top position with multiple relevant docs."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx1", "ctx2"],
            ground_truth_contexts=["ctx1", "ctx2"],
            k=3,
        )
        # 2 relevant in top-3 but ctx_a (irrelevant) is at position 1
        # Ideal would have ctx1, ctx2 at positions 1,2
        assert 0.0 < result.score < 1.0

    def test_no_relevant(self):
        """No relevant contexts."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx_a", "ctx_b"],
            ground_truth_contexts=["ctx1"],
        )
        assert result.score == 0.0

    def test_ndcg_penalizes_missed_relevant_docs(self):
        """H7: when retrieval misses many relevant docs, NDCG must be < 1.

        k=5, only 1 of 10 relevant docs retrieved. The ideal ranking places 5
        relevant docs in the top-5, so NDCG should be well below 1.0 (the old
        code built the ideal from the retrieved set and reported 1.0).
        """
        ground_truth = [f"r{i}" for i in range(1, 11)]
        result = self.metric.evaluate(
            retrieved_contexts=["r1", "x", "x", "x", "x"],
            ground_truth_contexts=ground_truth,
            k=5,
        )
        assert result.score < 1.0
        assert result.score > 0.0

    # -------------------------------------------------------------- #
    # #223 regression: DCG discount is off by one                     #
    # -------------------------------------------------------------- #
    def test_dcg_discount_single_relevant_by_rank(self):
        """#223: single relevant doc among 3 (k=3) must score by position.

        With exactly one relevant document the ideal DCG is 1/log2(2) = 1.0,
        so NDCG equals the position discount of the retrieved relevant doc:
            rank 1: 1/log2(2) = 1.0
            rank 2: 1/log2(3) = 0.63093
            rank 3: 1/log2(4) = 0.5
        The old off-by-one discount gave rank 2 a divisor of log2(2) = 1.0,
        making it indistinguishable from rank 1 (both 1.0).
        """
        gt = ["rel"]
        rank1 = self.metric.evaluate(
            retrieved_contexts=["rel", "x", "y"], ground_truth_contexts=gt, k=3
        )
        rank2 = self.metric.evaluate(
            retrieved_contexts=["x", "rel", "y"], ground_truth_contexts=gt, k=3
        )
        rank3 = self.metric.evaluate(
            retrieved_contexts=["x", "y", "rel"], ground_truth_contexts=gt, k=3
        )
        assert rank1.score == pytest.approx(1.0)
        assert rank2.score == pytest.approx(0.6309297535714575)
        assert rank3.score == pytest.approx(0.5)

    def test_duplicate_hits_keep_their_rank_but_only_score_once(self):
        result = self.metric.evaluate(
            retrieved_contexts=["a", " A ", "b"], ground_truth_contexts=["a", "b"]
        )
        assert result.metadata["relevant_in_top_k"] == 2
        assert result.metadata["dcg"] == pytest.approx(1.5)
        assert result.score == pytest.approx(0.9197207891)

    def test_dcg_ndcg_strictly_decreases_with_rank(self):
        """#223: NDCG must strictly decrease as the relevant doc moves down."""
        gt = ["rel"]
        scores = [
            self.metric.evaluate(
                retrieved_contexts=(["x"] * i + ["rel"] + ["x"] * (2 - i)),
                ground_truth_contexts=gt,
                k=3,
            ).score
            for i in range(3)
        ]
        assert scores[0] > scores[1] > scores[2]

    def test_idcg_normalization_perfect_ranking_is_one(self):
        """#223: the fixed discount is used for IDCG too, so a perfectly
        ranked result (all relevant docs at the top) still scores exactly 1.0.
        """
        result = self.metric.evaluate(
            retrieved_contexts=["a", "b", "c"],
            ground_truth_contexts=["a", "b", "c"],
            k=3,
        )
        assert result.score == pytest.approx(1.0)


# ------------------------------------------------------------------ #
# L20 regression: RecallAtK uses distinct ground truth count           #
# ------------------------------------------------------------------ #
class TestRecallAtKRegression:
    """Regression tests for RecallAtK metric."""

    def setup_method(self):
        self.metric = RecallAtK()

    def test_duplicate_ground_truth_uses_distinct_count(self):
        """L20: Duplicate items in ground_truth_contexts should be counted
        once each for the denominator."""
        result = self.metric.evaluate(
            retrieved_contexts=["ctx1", "ctx_x"],
            ground_truth_contexts=["ctx1", "ctx1"],  # duplicate
            k=2,
        )
        # 1 distinct relevant in top-2, 1 distinct relevant total -> 1.0
        # (old code: denominator was len(set(retrieved) & set(gt)) which
        # would be 1/1=1.0 anyway, but the real bug was when gt had dupes
        # and retrieved missed one — denominator was len(retrieved) not
        # len(set(gt)).)
        assert result.score == 1.0
        assert result.metadata["relevant_total"] == 1


# ------------------------------------------------------------------ #
# L21 regression: retrieval metrics normalise whitespace               #
# ------------------------------------------------------------------ #
class TestRetrievalNormalization:
    """L21: Whitespace-normalised matching for retrieval metrics."""

    def test_context_precision_whitespace_insensitive(self):
        """L21: ContextPrecision matches on normalised content."""
        metric = ContextPrecision()
        result = metric.evaluate(
            retrieved_contexts=["  hello   world  "],
            ground_truth_contexts=["hello world"],
        )
        assert result.score == 1.0

    def test_context_recall_whitespace_insensitive(self):
        """L21: ContextRecall matches on normalised content."""
        metric = ContextRecall()
        result = metric.evaluate(
            retrieved_contexts=["hello   world"],
            ground_truth_contexts=["  hello world  "],
        )
        assert result.score == 1.0

    def test_hit_rate_whitespace_insensitive(self):
        """L21: HitRate matches on normalised content."""
        metric = HitRate()
        result = metric.evaluate(
            retrieved_contexts=["doc_a", "  hello  world  "],
            ground_truth_contexts=["hello world"],
        )
        assert result.score == 1.0

    def test_mrr_whitespace_insensitive(self):
        """L21: MRR matches on normalised content."""
        metric = MRR()
        result = metric.evaluate(
            retrieved_contexts=["irrelevant", " hello  world "],
            ground_truth_contexts=["hello world"],
        )
        assert result.score == 0.5


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (ContextPrecision(), 0.5),
        (ContextRecall(), 1.0),
        (PrecisionAtK(), 0.5),
        (RecallAtK(), 1.0),
        (HitRate(), 1.0),
        (MRR(), 0.5),
        (NDCG(), 0.6309297535714575),
    ],
)
def test_blank_references_never_match_or_change_rank(metric, expected):
    blank = metric.evaluate(
        retrieved_contexts=["\t"], ground_truth_contexts=["", "  ", "\u00a0"]
    )
    assert blank.score == 0.0

    mixed = metric.evaluate(
        retrieved_contexts=["\t", "Real  passage"],
        ground_truth_contexts=["  ", "real passage"],
    )
    assert mixed.score == pytest.approx(expected)


@pytest.mark.parametrize("metric", [ContextRecall(), RecallAtK(), NDCG()])
def test_blank_references_do_not_inflate_relevant_count(metric):
    result = metric.evaluate(
        retrieved_contexts=["source", "other"],
        ground_truth_contexts=["source", "\n"],
    )
    assert result.score == 1.0
