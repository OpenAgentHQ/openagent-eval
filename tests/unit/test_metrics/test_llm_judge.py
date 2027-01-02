"""Unit tests for the LLM-as-Judge metric.

Regression coverage for issue #71: ``LLMJudgeMetric.evaluate`` must resolve an
async provider's coroutine whether it is called from a plain synchronous
context OR from inside an already-running asyncio event loop. The previous
implementation used ``asyncio.get_event_loop().run_until_complete(...)``, which
raises ``RuntimeError`` when a loop is already running.
"""

from __future__ import annotations

import asyncio

import pytest

from openagent_eval.exceptions.metric import MetricExecutionError
from openagent_eval.metrics.generation.llm_judge import (
    COMPREHENSIVENESS_CRITERIA,
    FAITHFULNESS_CRITERIA,
    RELEVANCY_CRITERIA,
    AsyncLLMJudgeMetric,
    JudgeCriteria,
    LLMJudgeMetric,
)
from openagent_eval.providers.base.llm import LLMProvider


class _AsyncProvider(LLMProvider):
    """Minimal async LLM provider whose ``generate`` returns a coroutine."""

    name = "async_stub"
    description = "async stub provider"

    def __init__(self, reply: str = "0.9") -> None:
        self._reply = reply
        self.calls = 0
        self.prompts: list[str] = []

    async def generate(self, prompt: str, **kwargs: object) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        return self._reply

    async def get_token_count(self, text: str) -> int:  # pragma: no cover
        return len(text.split())


class _SyncProvider:
    """Provider whose ``generate`` returns a plain string (not a coroutine)."""

    name = "sync_stub"
    description = "sync stub provider"

    def __init__(self, reply: str = "0.8") -> None:
        self._reply = reply

    def generate(self, prompt: str, **kwargs: object) -> str:
        return self._reply

    async def get_token_count(self, text: str) -> int:  # pragma: no cover
        return len(text.split())


def _judge(
    provider: object, criteria: JudgeCriteria = RELEVANCY_CRITERIA
) -> LLMJudgeMetric:
    return LLMJudgeMetric(provider=provider, criteria=criteria)


def test_evaluate_async_provider_from_sync_context() -> None:
    """Async provider resolved from a plain sync call (no running loop)."""
    provider = _AsyncProvider(reply="0.9")
    result = _judge(provider).evaluate(
        premise="What color is the sky?",
        hypothesis="The sky is blue.",
    )

    assert provider.calls == 1
    assert result.score == 0.9
    assert "error" not in result.metadata
    assert result.metadata["provider"] == "async_stub"


def test_evaluate_async_provider_inside_running_loop() -> None:
    """Regression for #71: evaluate() must work inside a running event loop.

    Before the fix this raised RuntimeError ("... event loop is already
    running"), which was swallowed by the generic except and returned 0.0.
    """

    async def driver() -> object:
        # We are now inside asyncio.run(...), i.e. a running event loop —
        # exactly the async-pipeline scenario described in issue #71.
        return _judge(_AsyncProvider(reply="0.75")).evaluate(
            premise="What color is the sky?",
            hypothesis="The sky is blue.",
        )

    result = asyncio.run(driver())

    # The coroutine must have been driven to completion, not error out.
    assert result.score == 0.75, result.reason
    assert result.reason.startswith("LLM judge (relevancy)")


def test_evaluate_sync_provider_from_sync_context() -> None:
    """A synchronous provider (non-coroutine generate) still works."""
    result = _judge(_SyncProvider(reply="0.8")).evaluate(
        premise="What color is the sky?",
        hypothesis="The sky is blue.",
    )

    assert result.score == 0.8
    assert result.reason.startswith("LLM judge (relevancy)")


def test_faithfulness_uses_all_pipeline_contexts_and_answer() -> None:
    """Keep retrieved passages in order with a blank line between them."""
    provider = _AsyncProvider(reply='{"score": 0.85}')
    judge = LLMJudgeMetric(provider=provider, criteria=FAITHFULNESS_CRITERIA)
    upload_rule = "CI automatically uploads the original Playwright trace."
    retry_rule = (
        "Attach a copy of the trace to the investigation ticket before rerunning."
    )
    answer = "Attach the original trace to the ticket first, then rerun the job."
    question = "Can I rerun a timed-out CI job immediately?"
    ground_truth = "The engineer must preserve the trace on the ticket before retrying."

    result = judge.evaluate(
        question=question,
        contexts=[upload_rule, retry_rule],
        answer=answer,
        ground_truth=ground_truth,
    )

    assert len(provider.prompts) == 1, result.reason
    prompt = provider.prompts[0]
    assert f"Context: {upload_rule}\n\n{retry_rule}" in prompt
    assert f"Answer: {answer}" in prompt
    assert question not in prompt
    assert ground_truth not in prompt
    assert result.score == 0.85


def test_faithfulness_ignores_blank_passages_between_valid_contexts() -> None:
    """Only the two usable passages should reach the judge, in retrieval order."""
    provider = _AsyncProvider(reply='{"score": 0.85}')
    judge = _judge(provider, criteria=FAITHFULNESS_CRITERIA)
    # Preserve the indentation and trailing spaces in nonblank passages.
    upload_rule = "    CI uploads the original trace."
    retry_rule = "Attach it to the ticket before rerunning.  "
    answer = "Attach the trace first."

    result = judge.evaluate(
        question="Can I rerun the job immediately?",
        contexts=["", upload_rule, "\t", retry_rule, "   "],
        answer=answer,
    )

    expected_prompt = FAITHFULNESS_CRITERIA.scoring_prompt.format(
        premise=f"{upload_rule}\n\n{retry_rule}", hypothesis=answer
    )
    assert result.score == 0.85
    assert provider.prompts == [expected_prompt]


@pytest.mark.parametrize(
    "contexts",
    [
        pytest.param(None, id="none"),
        pytest.param([], id="no-passages"),
        pytest.param([""], id="one-empty-passage"),
        pytest.param(["", ""], id="two-empty-passages"),
        pytest.param(["   "], id="spaces-only"),
        pytest.param([" ", "\t"], id="space-and-tab"),
    ],
)
def test_faithfulness_without_usable_context_returns_zero(
    contexts: list[str] | None,
) -> None:
    """Blank passages provide no evidence for the judge to evaluate."""
    provider = _AsyncProvider(reply='{"score": 0.85}')
    judge = _judge(provider, criteria=FAITHFULNESS_CRITERIA)

    result = judge.evaluate(
        question="Can I rerun a timed-out CI job immediately?",
        contexts=contexts,
        answer="Attach the original trace to the ticket first, then rerun the job.",
    )

    assert provider.prompts == []
    assert result.score == 0.0
    assert result.reason == "Missing premise or hypothesis"
    assert result.metadata.get("skipped") is not True


@pytest.mark.parametrize(
    ("criteria", "premise_label"),
    [
        pytest.param(RELEVANCY_CRITERIA, "Question", id="relevancy"),
        pytest.param(COMPREHENSIVENESS_CRITERIA, "Topic", id="comprehensiveness"),
    ],
)
def test_judge_uses_pipeline_question_and_answer(
    criteria: JudgeCriteria, premise_label: str
) -> None:
    """Both criteria should judge the generated answer against the user's question."""
    provider = _AsyncProvider(reply='{"score": 0.85}')
    judge = LLMJudgeMetric(provider=provider, criteria=criteria)
    question = "Can I rerun a timed-out CI job immediately?"
    answer = "Attach the original trace to the ticket first, then rerun the job."
    context = "CI automatically uploads the original Playwright trace."
    ground_truth = "The engineer must preserve the trace on the ticket before retrying."

    result = judge.evaluate(
        question=question,
        contexts=[context],
        answer=answer,
        ground_truth=ground_truth,
    )

    assert len(provider.prompts) == 1, result.reason
    prompt = " ".join(provider.prompts[0].split())
    assert f"{premise_label}: {question} Answer: {answer}" in prompt
    assert context not in prompt
    assert ground_truth not in prompt
    assert result.score == 0.85


@pytest.mark.parametrize("premise_source", ["ground_truh", "answer"])
def test_judge_criteria_rejects_invalid_premise_source(premise_source: str) -> None:
    """Reject a misspelt source or a comparison of the answer with itself."""
    with pytest.raises(ValueError, match=premise_source):
        JudgeCriteria(
            name="correctness",
            description="Compare the generated answer with the reference answer.",
            scoring_prompt="Reference: {premise}\nGenerated answer: {hypothesis}",
            # Deliberately pass an invalid source to test runtime validation.
            premise_source=premise_source,  # type: ignore[arg-type]
        )


def _correctness_criteria() -> JudgeCriteria:
    return JudgeCriteria(
        name="correctness",
        description="Whether the generated answer agrees with the reference answer.",
        scoring_prompt="Reference: {premise}\nGenerated answer: {hypothesis}",
        premise_source="ground_truth",
    )


def test_custom_criterion_uses_ground_truth_as_premise() -> None:
    """A custom criterion can compare the generated answer with a reference answer."""
    provider = _AsyncProvider(reply='{"score": 0.85}')
    judge = LLMJudgeMetric(provider=provider, criteria=_correctness_criteria())
    ground_truth = "The engineer must preserve the trace on the ticket before retrying."
    answer = "Attach the original trace to the ticket first, then rerun the job."

    result = judge.evaluate(
        question="Can I rerun a timed-out CI job immediately?",
        contexts=["CI automatically uploads the original Playwright trace."],
        answer=answer,
        ground_truth=ground_truth,
    )

    expected_prompt = f"Reference: {ground_truth}\nGenerated answer: {answer}"
    assert provider.prompts == [expected_prompt], result.reason
    assert result.score == 0.85


@pytest.mark.parametrize(
    "reference_inputs",
    [
        pytest.param({}, id="omitted"),
        pytest.param({"ground_truth": None}, id="pipeline-none"),
    ],
)
def test_custom_criterion_missing_ground_truth_returns_zero(
    reference_inputs: dict[str, str | None],
) -> None:
    """Neither the question nor the retrieved context can replace a missing reference."""
    provider = _AsyncProvider()
    judge = LLMJudgeMetric(provider=provider, criteria=_correctness_criteria())

    result = judge.evaluate(
        question="Can I rerun a timed-out CI job immediately?",
        contexts=["CI automatically uploads the original Playwright trace."],
        answer="Attach the original trace to the ticket first, then rerun the job.",
        **reference_inputs,
    )

    assert result.score == 0.0
    assert result.reason == "Missing premise or hypothesis"
    assert result.metadata.get("skipped") is not True
    assert provider.prompts == []


def test_custom_criterion_without_premise_source_requires_explicit_premise() -> None:
    """A custom criterion must opt in to using a pipeline field as its premise."""
    criteria = JudgeCriteria(
        name="runbook_compliance",
        description="Whether the answer follows the supplied runbook rule.",
        scoring_prompt="Rule: {premise}\nAnswer: {hypothesis}",
    )
    provider = _AsyncProvider(reply='{"score": 0.85}')
    judge = _judge(provider, criteria=criteria)
    answer = "Attach the trace to the ticket before retrying."
    inputs = {
        "question": "Can I rerun a timed-out CI job immediately?",
        "contexts": ["CI automatically uploads the original Playwright trace."],
        "ground_truth": "Save a copy of the trace before rerunning.",
        "answer": answer,
    }

    result = judge.evaluate(**inputs)

    assert provider.prompts == []
    assert result.score == 0.0
    assert result.reason == "Missing premise or hypothesis"
    assert result.metadata.get("skipped") is not True

    rule = "Attach the original trace to the ticket before rerunning."
    explicit = judge.evaluate(premise=rule, **inputs)

    assert provider.prompts == [f"Rule: {rule}\nAnswer: {answer}"]
    assert explicit.score == 0.85


@pytest.mark.parametrize(
    ("explicit_inputs", "expected_premise", "expected_hypothesis"),
    [
        pytest.param(
            {"premise": "Can I retry now?", "hypothesis": "Attach the trace first."},
            "Can I retry now?",
            "Attach the trace first.",
            id="both-explicit",
        ),
        pytest.param(
            {"premise": "Can I retry now?"},
            "Can I retry now?",
            "Open a ticket first.",
            id="explicit-premise-only",
        ),
        pytest.param(
            {"hypothesis": "Attach the trace first."},
            "What should I do before rerunning?",
            "Attach the trace first.",
            id="explicit-hypothesis-only",
        ),
    ],
)
def test_judge_prefers_explicit_inputs_over_pipeline_values(
    explicit_inputs: dict[str, str], expected_premise: str, expected_hypothesis: str
) -> None:
    """Only omitted inputs should be filled from the pipeline."""
    provider = _AsyncProvider(reply='{"score": 0.85}')
    result = _judge(provider).evaluate(
        question="What should I do before rerunning?",
        answer="Open a ticket first.",
        **explicit_inputs,
    )

    expected_prompt = RELEVANCY_CRITERIA.scoring_prompt.format(
        premise=expected_premise, hypothesis=expected_hypothesis
    )
    assert provider.prompts == [expected_prompt], result.reason
    assert result.score == 0.85


@pytest.mark.parametrize(
    ("premise", "hypothesis"),
    [
        pytest.param("", "Attach the trace first.", id="empty-premise"),
        pytest.param("Can I retry now?", "", id="empty-hypothesis"),
    ],
)
def test_judge_preserves_explicit_empty_inputs(premise: str, hypothesis: str) -> None:
    """An explicitly empty input should still prevent a call to the provider."""
    provider = _AsyncProvider()
    result = _judge(provider).evaluate(
        premise=premise,
        hypothesis=hypothesis,
        question="What should I do before rerunning?",
        answer="Open a ticket first.",
    )

    assert result.score == 0.0
    assert result.reason == "Missing premise or hypothesis"
    assert provider.prompts == []


def test_evaluate_missing_inputs_returns_zero() -> None:
    """Missing premise/hypothesis short-circuits to a 0.0 result."""
    result = _judge(_AsyncProvider()).evaluate(premise="", hypothesis="")
    assert result.score == 0.0
    assert result.reason == "Missing premise or hypothesis"


class _LoopBoundProvider(_AsyncProvider):
    """Fails like an HTTP client whose connections belong to another loop."""

    loop: asyncio.AbstractEventLoop | None = None

    async def generate(self, prompt: str, **kwargs: object) -> str:
        running = asyncio.get_running_loop()
        self.loop = self.loop or running
        if self.loop is not running:
            raise RuntimeError("Event loop is closed")
        return "0.9"


def test_repeated_calls_share_one_event_loop() -> None:
    judge = _judge(_LoopBoundProvider())

    scores = [judge.evaluate(premise="Q?", hypothesis="A.").score for _ in range(3)]

    assert scores == [0.9, 0.9, 0.9]


@pytest.mark.parametrize("reply", ["", "I cannot rate this."])
def test_reply_without_a_score_is_an_error(reply: str) -> None:
    """These replies used to score 0.5, which looked like a real score."""
    judge = AsyncLLMJudgeMetric(
        provider=_AsyncProvider(reply=reply), criteria=RELEVANCY_CRITERIA
    )

    with pytest.raises(MetricExecutionError, match="no score"):
        judge.evaluate(premise="Q?", hypothesis="A.")
    with pytest.raises(MetricExecutionError, match="no score"):
        asyncio.run(judge.evaluate_async(premise="Q?", hypothesis="A."))


@pytest.mark.parametrize(
    "reply",
    [
        '{"score": 0.0, "example": {"score": 1.0}}',
        '{"example": {"score": 1.0}, "Score": 0.0}',
        '```json\n{"score": 0.0, "example": {"score": 1.0}}\n```',
        'The answer omits the opening `{`. Verdict: {"score": 0.0, "reason": "Example score: 1.0"}',
        'Using {context}, verdict: {"score": 0.0}',
        'Passing score: 0.8\nEvidence:\n```json\n["trace"]\n```\nVerdict: {"score": 0.0}',
        'Passing score: 0.8. The answer is cut off at `{"name": "Al`. Verdict: {"score": 0.0}',
        'Draft {"name": "Al\nscore: 0.8 is an example\n{"score": 0.0}',
        'Passing score: 0.8. The answer {"name": "Al"} is wrong. Verdict: {"score": 0.0}',
        '{"score": 0.0, "reason": "A score: 1.0 needs citations.\nThere are none."}',
        '{"score": 0.0, "reason": "bad\nscore: 1.0 would be good"}',
        '{"example": {"score": 0.8}} then {"score": 0.0}, score: 0.8',
        '{"score": 0.0, "reason": "Example score: 1.0",}',
        '```json\n{"example":{"score":1}}\n```\n```json\n{"SCORE":0}\n```',
        'Evidence: ["Score: 1.0"] Verdict: {"score": 0, "reason": "literal ,} and ]", }',
        '{"score": 1} then ```json\n{"score": 0}\n```',
        '{"example": {"score": 1}, "score": 0, "reason": "{", }',
        'Verdict: {"score": 0.0, "example": {"score": 1.0}}.',
    ],
)
async def test_judge_uses_outer_score(reply: str) -> None:
    judge = AsyncLLMJudgeMetric(provider=_AsyncProvider(reply))
    assert judge.evaluate(premise="Q?", hypothesis="A.").score == 0.0
    result = await judge.evaluate_async(premise="Q?", hypothesis="A.")
    assert result.score == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        '{"result": {"score": 0.9}}',
        '{"reason": "Example score: 1.0", "score": }',
        '{"reason":"score: 1.0',
        '{"broken": true, "example": {"score": 1.0}, "score": }',
        '[{"score": 1.0},]',
        '["score: 1.0",]',
        '{"score": NaN}',
        '{"score": "Infinity"}',
        '{score: 0.9, "example": {"score": 1}}',
        'Score: {"example": {"score": 1}} 0.9',
        'Examples: ["Score: 1.0"]',
        '{"example": {"score": 1.0},}',
        'Verdict: [{"score": 1.0}]',
        '{"Verdict": {"score": 1.0}, "score": }',
        '{verdict: {"score": 1.0}, "score": }',
        '{"note": 0,\nverdict: {"score": 1.0}, "score": }',
        'See [1]. Verdict: [[{"score": 1.0}]]',
        '[{"score": 1.0}]',
        '```json\n[{"score": 1.0}]\n```',
        '{"score": true}',
        '{"score": false}',
        '{"example": {"score": 1.0}}',
        '{"score": null, "example": {"score": 1.0}}',
        '{"score": false, "reason": "Example score: 1.0"}',
        '```json\n{"example": {"score": 1.0}}\n```',
    ],
)
async def test_judge_rejects_unusable_outer_score(reply: str) -> None:
    judge = AsyncLLMJudgeMetric(provider=_AsyncProvider(reply))
    with pytest.raises(MetricExecutionError, match="no score"):
        judge.evaluate(premise="Q?", hypothesis="A.")
    with pytest.raises(MetricExecutionError, match="no score"):
        await judge.evaluate_async(premise="Q?", hypothesis="A.")


def test_judge_falls_back_only_to_labels_outside_json() -> None:
    reply = '{"score": null, "reason": "Example score: 1.0"}\nScore: 0.4'
    result = _judge(_AsyncProvider(reply)).evaluate(premise="Q?", hypothesis="A.")
    assert result.score == 0.4


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('[{"score": 1.0}]\nScore: 0.4', 0.4),
        ('Verdict: [{"reason": "Score: 1.0"}] Score: 0.4', 0.4),
        ('{"score": 0.3, "reason": "[", }', 0.3),
        ('Citation [1]: {"score": 0.8}', 0.8),
        ('Examples: ["Score: 1.0"]\nFinal score: 0.25', 0.25),
        ('See [1] and ["Score: 1.0"] before ["score: 0.9"]. Score: 0.3', 0.3),
        ('Examples: ["Score: 1.0"]\n```json\n[]\n```\nScore: 0.25', 0.25),
        ('{"reason": "Score: 1.0", "score": } Final score: 0.4', 0.4),
        ('[note] Verdict: {"score": 0.8}', 0.8),
    ],
)
async def test_judge_distinguishes_arrays_from_prose_brackets(
    reply: str, expected: float
) -> None:
    judge = AsyncLLMJudgeMetric(provider=_AsyncProvider(reply))
    assert judge.evaluate(premise="Q?", hypothesis="A.").score == expected
    result = await judge.evaluate_async(premise="Q?", hypothesis="A.")
    assert result.score == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            'Passing score: 0.8. The answer is cut off at `{"name": "Al"`. Verdict: {"score": 0.0}',
            0.0,
        ),
        (
            'Passing score: 0.2. The answer is cut off at `{"name": "Al"`. Verdict: {"score": 1.0}',
            1.0,
        ),
        ('Draft {"name":"Al\nVerdict: [{"score": 1.0}]\nScore: 0.4', 0.4),
        ('Draft {"name":"Al\nVerdict: [[{"score": 1.0}]]\nScore: 0.4', 0.4),
        ('Draft {"name":"Al\nVerdict: ["Score: 1.0"]\nScore: 0.4', 0.4),
    ],
)
async def test_judge_recovers_after_truncated_draft(
    reply: str, expected: float
) -> None:
    judge = AsyncLLMJudgeMetric(provider=_AsyncProvider(reply))
    assert judge.evaluate(premise="Q?", hypothesis="A.").score == expected
    assert (await judge.evaluate_async(premise="Q?", hypothesis="A.")).score == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"score":0.0,"reason":"Citations: [1]","example":{"score":1.0},}', 0.0),
        ('{"score":1.0,"reason":"Citations: [1]","example":{"score":0.0},}', 1.0),
        ('["Citations: [1]",",",{"score":1.0},]\nScore: 0.4', 0.4),
        ('{"score":0,"reason":"Refs: [1","example":{"score":1}, }', 0.0),
        (
            '{"reason":"Refs: [[1], [2]]","example":{"score":1},"score": } Score: 0.4',
            0.4,
        ),
        (r'{"reason":"Refs: [1] \"Score: 1\"","example":{"score":1},} Score: 0.4', 0.4),
        ('Draft {"name":"Al\nVerdict: [[1], {"score":1}]\nScore: 0.4', 0.4),
    ],
)
async def test_judge_distinguishes_quoted_citations_from_verdict_arrays(
    reply: str, expected: float
) -> None:
    judge = AsyncLLMJudgeMetric(provider=_AsyncProvider(reply))
    assert judge.evaluate(premise="Q?", hypothesis="A.").score == expected
    assert (await judge.evaluate_async(premise="Q?", hypothesis="A.")).score == expected


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ('["}",{"score":1.0}]', 0.4),
        ("[2]", 1.0),
        ('["}",{"score":0.0}]', 1.0),
    ],
)
async def test_independent_score_after_truncated_draft(
    evidence: str, expected: float
) -> None:
    reply = f'Draft {{"name":"Al\nVerdict: [1]\nScore: {expected}\nEvidence: {evidence}'
    judge = AsyncLLMJudgeMetric(provider=_AsyncProvider(reply))
    assert judge.evaluate(premise="Q?", hypothesis="A.").score == expected
    assert (await judge.evaluate_async(premise="Q?", hypothesis="A.")).score == expected


@pytest.mark.parametrize("literal", ["}", "]", "text"])
@pytest.mark.parametrize("nested", [0.0, 1.0])
async def test_ambiguous_nested_evidence_fails_closed(
    literal: str, nested: float
) -> None:
    reply = (
        'Draft {"name":"Al\nVerdict: [1]\nScore: 0.4\n'
        f'Evidence: ["{literal}" {{"score":{nested}}}'
    )
    judge = AsyncLLMJudgeMetric(provider=_AsyncProvider(reply))
    with pytest.raises(MetricExecutionError):
        judge.evaluate(premise="Q?", hypothesis="A.")
    with pytest.raises(MetricExecutionError):
        await judge.evaluate_async(premise="Q?", hypothesis="A.")
