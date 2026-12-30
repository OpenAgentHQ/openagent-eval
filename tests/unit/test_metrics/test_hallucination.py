"""Tests for the hallucination metric (C4: score direction must not invert)."""

from __future__ import annotations

import sys
import types
from importlib.metadata import PackageNotFoundError

import pytest
from loguru import logger

from openagent_eval.metrics.generation import hallucination
from openagent_eval.metrics.generation._claims import ClaimSupport
from openagent_eval.metrics.generation.hallucination import HallucinationDetection


@pytest.fixture(autouse=True)
def no_nli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the NLI model out of these tests, even when it is installed."""

    def _missing(*_: object) -> None:
        raise ImportError("No module named 'transformers'")

    monkeypatch.setattr(hallucination, "check_claims", _missing)


class _FakeHallucinationMetric:
    """Stand-in for deepeval.metrics.HallucinationMetric.

    Mirrors DeepEval's contract: ``score`` is the degree of hallucination,
    0.0 = no hallucination, 1.0 = fully hallucinated (lower is better).
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.score = 0.0

    def measure(self, test_case: object) -> None:
        # DeepEval rejects test cases without ``context``.
        if not getattr(test_case, "context", None):
            raise ValueError("'context' cannot be None")
        # Simulate DeepEval reporting a fully faithful answer as 0.0.
        self.score = 0.0


def _install_fake_deepeval() -> None:
    """Inject fake deepeval modules so the DeepEval branch can run offline."""
    fake_metrics = types.ModuleType("deepeval.metrics")
    fake_metrics.HallucinationMetric = _FakeHallucinationMetric
    fake_tc = types.ModuleType("deepeval.test_case")

    class _FakeLLMTestCase:
        def __init__(self, **kwargs: object) -> None:  # noqa: D107
            self.__dict__.update(kwargs)

    fake_tc.LLMTestCase = _FakeLLMTestCase
    fake_root = types.ModuleType("deepeval")
    fake_root.metrics = fake_metrics
    fake_root.test_case = fake_tc
    sys.modules.setdefault("deepeval", fake_root)
    sys.modules.setdefault("deepeval.metrics", fake_metrics)
    sys.modules.setdefault("deepeval.test_case", fake_tc)


@pytest.fixture
def fake_deepeval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace deepeval modules with fakes so the DeepEval branch runs offline."""
    monkeypatch.setattr(hallucination, "_deepeval_version", lambda: (4, 1))
    # Save originals so we can restore them after the test.
    originals = {}
    for mod_name in ("deepeval", "deepeval.metrics", "deepeval.test_case"):
        originals[mod_name] = sys.modules.pop(mod_name, None)

    _install_fake_deepeval()
    yield
    # Restore originals (or remove if there were none).
    for mod_name, original in originals.items():
        if original is not None:
            sys.modules[mod_name] = original
        else:
            sys.modules.pop(mod_name, None)


def test_deepeval_path_does_not_invert_score(fake_deepeval: None) -> None:
    """C4: a faithful answer (DeepEval score 0.0) must report 0.0, not 1.0."""
    metric = HallucinationDetection()
    result = metric.evaluate(
        answer="Python is a programming language.",
        contexts=["Python is a programming language."],
    )
    assert result.score == 0.0
    assert result.metadata["method"] == "deepeval"


def test_simple_fallback_no_hallucination_is_zero() -> None:
    """The simple fallback must also report 0.0 when the answer is supported."""
    metric = HallucinationDetection()
    result = metric.evaluate(
        answer="Python is a programming language.",
        contexts=["Python is a programming language."],
    )
    assert result.score == 0.0


def test_simple_fallback_unsupported_words_score_above_zero() -> None:
    """Unsupported words should yield a positive hallucination score."""
    metric = HallucinationDetection()
    result = metric.evaluate(
        answer="The moon is made of green cheese.",
        contexts=["Python is a programming language."],
    )
    assert result.score > 0.0


@pytest.fixture
def no_deepeval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make importing deepeval fail, so the word-coverage fallback runs."""
    monkeypatch.setitem(sys.modules, "deepeval", None)
    monkeypatch.setitem(sys.modules, "deepeval.metrics", None)


@pytest.mark.parametrize(
    ("answer", "context"),
    [
        ("The drug is safe for children.", "The drug is not safe for children."),
        ("The drug is not safe for children.", "The drug is safe for children."),
    ],
)
def test_fallback_flags_negated_answer(
    no_deepeval: None, answer: str, context: str
) -> None:
    """An answer that flips a negation used to score 0.0 (no hallucination)."""
    result = HallucinationDetection().evaluate(answer=answer, contexts=[context])

    assert result.score == 1.0
    assert "negation" in result.reason


def test_fallback_is_labelled_approximate_and_warns_once(no_deepeval: None) -> None:
    """Word coverage must not be presented as a hallucinated-claims rate."""
    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        metric = HallucinationDetection()
        for _ in range(2):
            result = metric.evaluate(
                answer="Python is a language.", contexts=["Python is a language."]
            )
    finally:
        logger.remove(handler_id)

    assert result.score == 0.0
    assert result.reason.startswith("Approximate")
    assert len([m for m in messages if "approximate word coverage" in m]) == 1


def test_deepeval_without_a_score_falls_back(
    fake_deepeval: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A DeepEval run that leaves ``score`` as None uses the local fallback."""

    def _measure_without_score(
        self: _FakeHallucinationMetric, test_case: object
    ) -> None:
        self.score = None

    monkeypatch.setattr(_FakeHallucinationMetric, "measure", _measure_without_score)
    metric = HallucinationDetection()
    result = metric.evaluate(
        answer="Python is a programming language.",
        contexts=["Python is a programming language."],
    )
    assert result.metadata["method"] == "word_coverage"
    assert result.score == 0.0


@pytest.mark.parametrize(("version", "expected"), [((4, 1), 0.0), ((4, 2), 1.0)])
def test_deepeval_score_direction_depends_on_its_version(
    fake_deepeval: None,
    monkeypatch: pytest.MonkeyPatch,
    version: tuple[int, int],
    expected: float,
) -> None:
    """DeepEval's 0.0 means no hallucination before 4.2.

    From DeepEval 4.2 a score of 0.0 means fully hallucinated.
    """
    monkeypatch.setattr(hallucination, "_deepeval_version", lambda: version)

    result = HallucinationDetection().evaluate(answer="A.", contexts=["C."])

    assert result.score == expected
    assert result.metadata["method"] == "deepeval"


def test_nli_is_used_without_deepeval(
    no_deepeval: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        hallucination, "check_claims", lambda *_: ClaimSupport(1, 4, "model")
    )

    result = HallucinationDetection().evaluate(answer="A.", contexts=["C."])

    assert (result.score, result.metadata["method"]) == (0.75, "nli")


def test_fallback_warning_names_the_real_reasons(
    fake_deepeval: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _measure(self: _FakeHallucinationMetric, test_case: object) -> None:
        raise RuntimeError("401: invalid API key")

    monkeypatch.setattr(_FakeHallucinationMetric, "measure", _measure)
    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        HallucinationDetection().evaluate(answer="A.", contexts=["C."])
    finally:
        logger.remove(handler_id)

    assert "DeepEval: 401: invalid API key" in messages[0]
    assert "NLI: No module named 'transformers'" in messages[0]


def _fallback_warning() -> str:
    """Return the warning logged when an answer falls back to word coverage."""
    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        HallucinationDetection().evaluate(answer="A.", contexts=["C."])
    finally:
        logger.remove(handler_id)
    assert len(messages) == 1
    return messages[0]


def test_warning_suggests_the_nli_extra_when_nothing_is_installed(
    no_deepeval: None,
) -> None:
    warning = _fallback_warning()

    assert "NLI: No module named 'transformers'" in warning
    assert "pip install 'openagent-eval[nli]'" in warning
    assert "OPENAI_API_KEY" not in warning


def test_warning_does_not_mix_the_nli_extra_into_deepeval(
    fake_deepeval: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _measure(self: _FakeHallucinationMetric, test_case: object) -> None:
        raise RuntimeError("401: invalid API key")

    monkeypatch.setattr(_FakeHallucinationMetric, "measure", _measure)

    warning = _fallback_warning()

    assert "DeepEval: 401: invalid API key" in warning
    assert "OPENAI_API_KEY" in warning
    assert "separate environment" in warning
    assert "pip install" not in warning


def test_warning_gives_no_install_advice_when_nli_fails_to_run(
    no_deepeval: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _offline(*_: object) -> None:
        raise OSError("Could not download the model")

    monkeypatch.setattr(hallucination, "check_claims", _offline)

    warning = _fallback_warning()

    assert "DeepEval: " in warning
    assert "NLI: Could not download the model" in warning
    assert "pip install" not in warning
    assert "[nli]" not in warning


@pytest.mark.parametrize(
    ("installed", "expected"),
    [("4.2.0", (4, 2)), ("4.1.1", (4, 1)), ("4.10.0rc1", (4, 10))],
)
def test_deepeval_version_is_read_as_numbers(
    monkeypatch: pytest.MonkeyPatch, installed: str, expected: tuple[int, int]
) -> None:
    monkeypatch.setattr(hallucination, "version", lambda _: installed)

    assert hallucination._deepeval_version() == expected


def test_deepeval_version_without_deepeval_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr(hallucination, "version", _missing)

    with pytest.raises(PackageNotFoundError):
        hallucination._deepeval_version()
