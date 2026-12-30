"""NLI Judge using DeBERTa Natural Language Inference model.

Provides NLI-based scoring for faithfulness, hallucination and safety metrics.
Uses a pretrained DeBERTa model fine-tuned on NLI tasks to determine
whether a hypothesis is entailed by a premise.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Iterator


class NLILabel(StrEnum):
    """NLI prediction labels."""

    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"


@dataclass(frozen=True)
class NLIResult:
    """Result of an NLI evaluation.

    Attributes:
        label: The NLI prediction (entailment, contradiction, neutral).
        score: Confidence score for the prediction (0.0 to 1.0).
        entailed_score: Score specifically for entailment label.
    """

    label: NLILabel
    score: float
    entailed_score: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Score must be between 0.0 and 1.0, got {self.score}")
        if not 0.0 <= self.entailed_score <= 1.0:
            raise ValueError(
                f"Entailed score must be between 0.0 and 1.0, got {self.entailed_score}"
            )


# Keep common large claim/context workloads reusable across sequential metrics,
# while retaining a finite per-item memory bound.
_MAX_ITEM_CACHE_ENTRIES = 2_048


class _ItemCache:
    """Bounded, temporary cache shared by built-in NLI judges for one item."""

    def __init__(self) -> None:
        self.results: OrderedDict[tuple[NLIJudge, str, str], NLIResult] = OrderedDict()
        self.active = True
        # A copied Context may be used on another thread by a metric plugin.
        self.lock = Lock()

    def get(self, key: tuple[NLIJudge, str, str]) -> NLIResult | None:
        with self.lock:
            if not self.active:
                return None
            result = self.results.get(key)
            if result is not None:
                self.results.move_to_end(key)
            return result

    def put(self, key: tuple[NLIJudge, str, str], result: NLIResult) -> None:
        with self.lock:
            if self.active:
                # A safety batch can use spare capacity, but a single eviction
                # can make the next full scan of the shared claims miss every pair.
                if (
                    len(self.results) >= _MAX_ITEM_CACHE_ENTRIES
                    and _protected_cache.get() is self
                    and key not in self.results
                ):
                    return
                self.results[key] = result
                self.results.move_to_end(key)
                if len(self.results) > _MAX_ITEM_CACHE_ENTRIES:
                    self.results.popitem(last=False)

    def close(self) -> None:
        with self.lock:
            self.active = False
            self.results.clear()


_item_cache: ContextVar[_ItemCache | None] = ContextVar("nli_item_cache", default=None)

_protected_cache: ContextVar[_ItemCache | None] = ContextVar(
    "nli_protected_cache", default=None
)


@contextmanager
def preserve_item_cache() -> Iterator[None]:
    """Prevent eviction in this context without affecting other item scopes."""
    token = _protected_cache.set(_item_cache.get())
    try:
        yield
    finally:
        _protected_cache.reset(token)


@contextmanager
def nli_item_cache() -> Iterator[None]:
    """Share successful pair results only while a single item is scored."""
    cache = _ItemCache()
    token = _item_cache.set(cache)
    try:
        yield
    finally:
        cache.close()
        _item_cache.reset(token)


class NLIJudge:
    """NLI-based judge using DeBERTa model for natural language inference.

    Uses a pretrained NLI model to determine whether a hypothesis is
    entailed by a premise. This provides more accurate scoring than
    word-overlap methods.

    Example:
        ```python
        judge = NLIJudge()
        result = judge.evaluate(
            premise="The sky is blue and clear today.",
            hypothesis="The sky is blue."
        )
        print(result.label)  # NLILabel.ENTAILMENT
        print(result.entailed_score)  # 0.98
        ```
    """

    DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    MAX_TOKENS = 512
    # Tokens shared by neighbouring windows, so a sentence stays whole in one.
    WINDOW_OVERLAP = 64

    def __init__(self, model_name: str | None = None) -> None:
        """Initialize the NLI judge.

        Args:
            model_name: HuggingFace model name. Defaults to DeBERTa MNLI.
        """
        self._model_name = model_name or self.DEFAULT_MODEL
        self._pipeline: Any = None

    @property
    def model_name(self) -> str:
        """Public accessor for the configured HuggingFace model name."""
        return self._model_name

    @property
    def pipeline(self) -> Any:
        """Lazily load the NLI pipeline (heavy import)."""
        if self._pipeline is None:
            logger.debug("Loading NLI model: {}", self._model_name)
            from transformers import pipeline as hf_pipeline

            self._pipeline = hf_pipeline(
                "text-classification",
                model=self._model_name,
                top_k=None,
                device=-1,  # CPU; use 0 for GPU if available
                # The model is stored in half precision, which CPUs run about
                # nine times slower.
                dtype="float32",
            )
            # Some tokenizers set no limit, so long texts would never be split.
            tokenizer = self._pipeline.tokenizer
            tokenizer.model_max_length = min(
                tokenizer.model_max_length, self.MAX_TOKENS
            )
            logger.debug("NLI model loaded successfully")
        return self._pipeline

    def evaluate(self, premise: str, hypothesis: str) -> NLIResult:
        """Evaluate NLI between premise and hypothesis.

        A premise that is too long for the model is read in overlapping parts,
        and the part that best entails the hypothesis gives the result.

        Args:
            premise: The context/premise text.
            hypothesis: The claim/hypothesis to verify.

        Returns:
            NLIResult with label, score, and entailed_score.
        """
        if not premise.strip() or not hypothesis.strip():
            return NLIResult(
                label=NLILabel.NEUTRAL,
                score=1.0,
                entailed_score=0.0,
            )

        cache = _item_cache.get()
        # Cache only the built-in deterministic judge, and bound retained text
        # as well as entry count. Oversized pairs are still evaluated normally.
        if (
            cache is None
            or type(self) is not NLIJudge
            or len(premise) + len(hypothesis) > 16_384
        ):
            return self._evaluate_uncached(premise, hypothesis)
        key = (self, premise, hypothesis)
        result = cache.get(key)
        if result is not None:
            return result
        # Do not hold the cache lock while the model is running.
        result = self._evaluate_uncached(premise, hypothesis)
        cache.put(key, result)
        return result

    def _evaluate_uncached(self, premise: str, hypothesis: str) -> NLIResult:
        windows, truncation = self._split_premise(premise, hypothesis)
        return max(
            (self._predict(window, hypothesis, truncation) for window in windows),
            key=lambda result: result.entailed_score,
        )

    def _split_premise(
        self, premise: str, hypothesis: str
    ) -> tuple[list[str], str | bool]:
        """Split a long premise into parts that fit, with the truncation to use."""
        tokenizer = getattr(self.pipeline, "tokenizer", None)
        limit = getattr(tokenizer, "model_max_length", None)
        if tokenizer is None or not isinstance(limit, int):
            return [premise], "only_first"
        # Splitting needs character offsets, so a slow tokenizer reads it all.
        if not tokenizer.is_fast:
            return [premise], False

        def encode(text: str) -> Any:
            return tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )

        offsets = encode(premise)["offset_mapping"]
        room = limit - tokenizer.num_special_tokens_to_add(pair=True)
        room -= len(encode(hypothesis)["input_ids"])
        # A hypothesis that leaves too little room is kept whole, over the limit.
        smallest = 2 * self.WINDOW_OVERLAP
        truncation: str | bool = "only_first" if room >= smallest else False
        if len(offsets) <= max(room, smallest):
            return [premise], truncation

        # A part can gain a token or two when tokenized alone, so leave a margin.
        size = max(room - 8, smallest)
        starts = [*range(0, len(offsets) - size, size - self.WINDOW_OVERLAP)]
        starts.append(len(offsets) - size)
        windows = [premise[offsets[i][0] : offsets[i + size - 1][1]] for i in starts]
        return windows, truncation

    def _predict(
        self, premise: str, hypothesis: str, truncation: str | bool
    ) -> NLIResult:
        """Run the model once on a premise and hypothesis."""
        predictions = self.pipeline(
            {"text": premise, "text_pair": hypothesis},
            truncation=truncation,
        )
        # Transformers returns a flat list for one dictionary input.
        score_map = {pred["label"].lower(): pred["score"] for pred in predictions}
        if not all(label.value in score_map for label in NLILabel):
            raise ValueError(
                f"NLI model {self.model_name!r} returned unexpected labels"
            )
        scores = {label: score_map[label.value] for label in NLILabel}
        entailed_score = scores[NLILabel.ENTAILMENT]

        winning_label = max(scores, key=scores.get)  # type: ignore[arg-type]
        winning_score = scores[winning_label]

        return NLIResult(
            label=winning_label,
            score=winning_score,
            entailed_score=entailed_score,
        )

    def batch_evaluate(self, pairs: list[tuple[str, str]]) -> list[NLIResult]:
        """Evaluate multiple premise-hypothesis pairs.

        Args:
            pairs: List of (premise, hypothesis) tuples.

        Returns:
            List of NLIResult, one per pair.
        """
        return [self.evaluate(premise, hyp) for premise, hyp in pairs]


@lru_cache(maxsize=1)
def get_default_judge() -> NLIJudge:
    """Get a cached default NLI judge instance.

    Returns:
        Cached NLIJudge instance.
    """
    return NLIJudge()
