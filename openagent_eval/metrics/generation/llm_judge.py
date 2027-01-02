"""Generic LLM-as-Judge metric for custom quality dimensions.

Provides a flexible metric that uses an LLM to evaluate any custom
quality dimension, returning a score based on LLM judgment.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

from loguru import logger

from openagent_eval.exceptions.metric import MetricExecutionError
from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.utils.background_loop import run_blocking

if TYPE_CHECKING:
    from openagent_eval.providers.base.llm import LLMProvider

_JSON_SCORE_INSTRUCTION = 'Respond with ONLY a JSON object on a single line: {{"score": <number from 0.0 to 1.0>}}'
# Skip prose such as [note] and {context}. Only a complete fence gets priority.
_JSON_START_RE = re.compile(
    r"""(?P<fence>```(?:json)?\s*)?
        (?P<container>
            \{ (?=\s* (?: ["'}] | \w+\s*: ))          # object or unquoted key
          | \[ (?=\s* (?: ["'\[\]{}0-9-] | true | false | null | NaN | Infinity ))
        )""",
    re.IGNORECASE | re.VERBOSE,
)
_OBJECT_START_RE = re.compile(r'\{\s*"[^"]*"\s*:')
_VERDICT_BOUNDARY_RE = re.compile(r"[.`!?][ \t]*(?:final[ \t]+)?verdict\s*:\s*$", re.I)
_TRAILING_COMMA_RE = re.compile(r",[ \t\r\n]*([}\]])")
_VERDICT_ARRAY_RE = re.compile(r"(?im)^[ \t]*(?:final[ \t]+)?verdict[ \t]*:[ \t]*\Z")
_FENCE_END_RE = re.compile(r"\s*```")
_SCORE_LABEL_RE = re.compile(r"score\s*[:=]\s*(\d+\.?\d*(?:e[+-]?\d+)?)", re.IGNORECASE)
_BARE_DECIMAL_RE = re.compile(r"^\s*(\d+\.?\d*)\s*$")


def _decode_container(
    decoder: json.JSONDecoder, text: str, start: int
) -> tuple[Any, int]:
    """Allow one trailing comma only if the entire outer container then decodes."""
    try:
        return decoder.raw_decode(text, start)
    except json.JSONDecodeError as exc:
        # Python versions point at either the comma or the closing delimiter.
        comma = exc.pos
        if text[comma : comma + 1] != ",":
            comma = start + len(text[start:comma].rstrip(" \t\r\n")) - 1
        if comma <= start or text[comma] != ",":
            raise
        close = _TRAILING_COMMA_RE.match(text, comma)
        if not close:
            raise
        value = decoder.decode(text[start:comma] + close[1])
        return value, close.end()


def _fragment_end(text: str, start: int) -> int:
    """Find the boundary of a malformed container without decoding its children."""
    depth = 1
    quoted = escaped = False
    array_start: int | None = None
    array_depth = 0
    for i in range(start + 1, len(text)):
        char = text[i]
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            # A balanced [1] before the closing quote is part of the string.
            # A quote inside an open array can start a new verdict after a
            # truncated draft. Resume at the outer array, never a child.
            if array_start is not None:
                if array_depth:
                    return array_start
                array_start = None
            quoted = not quoted
        elif array_start is not None and array_depth:
            if char == "[":
                array_depth += 1
            elif char == "]":
                array_depth -= 1
        elif char in "[{":
            if depth == 1 and _JSON_START_RE.match(text, i):
                # Resume at the container itself, never at an array's first
                # object. A prose verdict label is distinct from a JSON key.
                if not quoted and _VERDICT_BOUNDARY_RE.search(text, start, i):
                    return i
                if (
                    quoted
                    and char == "["
                    and text[start:i].rstrip(" \t").endswith(("\n", ":", "`"))
                ):
                    # An explicit verdict line can restart a truncated string
                    # even when its array contains no quotes (e.g. [1]).
                    if _VERDICT_ARRAY_RE.search(text, start, i):
                        return i
                    array_start = i
                    array_depth = 1
                if _OBJECT_START_RE.match(text, i) and (
                    quoted or text[start:i].rstrip()[-1] not in ":,[{"
                ):
                    if text[start] == "[" and not quoted:
                        # A missing separator inside an array does not turn
                        # its next object into an independent verdict.
                        raise ValueError(
                            "no score: ambiguous object in malformed array"
                        )
                    return i
            if not quoted:
                depth += 1
        elif not quoted and char in "]}":
            depth -= 1
            if depth == 0:
                return i + 1
    return array_start if array_start is not None else len(text)


_PremiseSource = Literal["question", "contexts", "ground_truth"]


@dataclass(frozen=True)
class JudgeCriteria:
    """Define what the judge compares and how it scores the answer.

    Attributes:
        name: Name of the quality dimension.
        description: What this criterion measures.
        scoring_prompt: Prompt template with ``{premise}`` for the comparison
            text and ``{hypothesis}`` for the answer being scored.
        passing_threshold: Minimum score to consider passing.
        premise_source: Pipeline field to use when ``premise`` is omitted.
            Choose ``"question"``, ``"contexts"`` or ``"ground_truth"``.
            The default (``None``) requires an explicit ``premise``.

    Raises:
        ValueError: If ``premise_source`` is unsupported.
    """

    name: str
    description: str
    scoring_prompt: str
    passing_threshold: float = 0.7
    premise_source: _PremiseSource | None = None

    def __post_init__(self) -> None:
        """Reject unsupported premise sources before evaluation starts."""
        sources = get_args(_PremiseSource)
        if self.premise_source is not None and self.premise_source not in sources:
            raise ValueError(
                f"Unsupported premise source {self.premise_source!r}. "
                f"Expected one of {', '.join(sources)} or None."
            )


# Pre-defined criteria templates
FAITHFULNESS_CRITERIA = JudgeCriteria(
    name="faithfulness",
    description="Whether the answer is supported by the context",
    premise_source="contexts",
    scoring_prompt=(
        "Rate how well the following answer is supported by the context. "
        "Score from 0.0 (not supported at all) to 1.0 (fully supported).\n\n"
        "Context: {premise}\n\n"
        "Answer: {hypothesis}\n\n"
        f"{_JSON_SCORE_INSTRUCTION}"
    ),
)

RELEVANCY_CRITERIA = JudgeCriteria(
    name="relevancy",
    description="Whether the answer addresses the question",
    premise_source="question",
    scoring_prompt=(
        "Rate how well the following answer addresses the question. "
        "Score from 0.0 (completely irrelevant) to 1.0 (fully addresses the question).\n\n"
        "Question: {premise}\n\n"
        "Answer: {hypothesis}\n\n"
        f"{_JSON_SCORE_INSTRUCTION}"
    ),
)

COMPREHENSIVENESS_CRITERIA = JudgeCriteria(
    name="comprehensiveness",
    description="How comprehensive and thorough the answer is",
    premise_source="question",
    scoring_prompt=(
        "Rate how comprehensive and thorough the following answer is. "
        "Consider whether it covers all important aspects. "
        "Score from 0.0 (very incomplete) to 1.0 (fully comprehensive).\n\n"
        "Topic: {premise}\n\n"
        "Answer: {hypothesis}\n\n"
        f"{_JSON_SCORE_INSTRUCTION}"
    ),
)


class LLMJudgeMetric(BaseMetric):
    r"""Score a generated answer against a criterion using an LLM.

    Faithfulness compares the answer with the retrieved passages. Relevancy
    and comprehensiveness compare it with the question. For a custom criterion,
    set ``premise_source`` to select the comparison text.

    The judge needs its own provider instance, separate from the pipeline's,
    because a provider's connections belong to the event loop that opened them.

    Example:
        With a configured ``judge_provider``, compare a generated answer with a
        reference. Here ``ground_truth`` fills ``{premise}`` and ``answer`` fills
        ``{hypothesis}``.

        ```python
        from openagent_eval.metrics import JudgeCriteria, LLMJudgeMetric

        correctness = JudgeCriteria(
            name="correctness",
            description="How closely the answer matches the reference.",
            premise_source="ground_truth",
            scoring_prompt=(
                "Rate how well the answer matches the reference.\n"
                "Reference: {premise}\nAnswer: {hypothesis}\n"
                'Return only a JSON object with a numeric "score" from 0 to 1.'
            ),
        )
        judge = LLMJudgeMetric(provider=judge_provider, criteria=correctness)
        result = judge.evaluate(
            ground_truth="Record both the timeout and the passing retry.",
            answer="Record the passing retry.",
        )
        ```

        Read the score from ``result.score``. For a pipeline run, supply
        ``ground_truth`` on each dataset item. The pipeline supplies ``answer``.
        ``Engine(config, metrics=[(judge.name, judge)])`` runs this judge alone,
        replacing the metrics selected in the configuration.
    """

    def __init__(
        self,
        provider: LLMProvider,
        criteria: JudgeCriteria | None = None,
    ) -> None:
        """Initialize the LLM judge metric.

        Args:
            provider: LLM provider for scoring.
            criteria: Scoring criteria. Defaults to faithfulness.
        """
        self._provider = provider
        self._criteria = criteria or FAITHFULNESS_CRITERIA
        self.name = f"llm_judge_{self._criteria.name}"
        self.description = self._criteria.description

    def evaluate(self, **kwargs: Any) -> MetricResult:
        """Score an answer using explicit inputs or pipeline fields.

        Explicit ``premise`` and ``hypothesis`` values take precedence independently,
        even when empty. Only omitted arguments use the pipeline fields.

        Args:
            premise: Comparison text. Defaults to the field selected by
                ``JudgeCriteria.premise_source``.
            hypothesis: Text to score. Defaults to ``answer``.
            question: The user's question.
            contexts: List of retrieved passages. The judge joins nonblank
                passages in retrieval order with a blank line between them.
            ground_truth: Reference answer.
            answer: Generated answer.

        Returns:
            A ``MetricResult`` with the judge's score. If either input is missing
            or empty after mapping, the score is 0.0 and the provider is not called.

        Raises:
            MetricExecutionError: If the judge fails or its reply has no score.
        """
        prompt = self._build_prompt(kwargs)
        if prompt is None:
            return self._missing_inputs()
        try:
            response: Any = self._provider.generate(prompt)
            if inspect.iscoroutine(response):
                response = run_blocking(response)
            return self._scored(response)
        except Exception as e:
            raise self._failure(e) from e

    def _build_prompt(self, inputs: dict[str, Any]) -> str | None:
        """Fill in the scoring prompt, or return None if an input is missing."""
        source = self._criteria.premise_source
        if "premise" in inputs:
            premise = inputs["premise"]
        elif source in ("question", "ground_truth"):
            premise = inputs.get(source)
        elif source == "contexts":
            contexts = inputs.get("contexts") or []
            premise = "\n\n".join(passage for passage in contexts if passage.strip())
        else:
            premise = None

        hypothesis = inputs.get("hypothesis", inputs.get("answer", ""))
        if not premise or not hypothesis:
            return None
        return self._criteria.scoring_prompt.format(
            premise=premise, hypothesis=hypothesis
        )

    def _missing_inputs(self) -> MetricResult:
        return MetricResult(
            score=0.0,
            reason="Missing premise or hypothesis",
            metadata={"method": "llm_judge", "criteria": self._criteria.name},
        )

    def _scored(self, response: str) -> MetricResult:
        score = self._parse_score(response)
        return MetricResult(
            score=score,
            reason=f"LLM judge ({self._criteria.name}): {score:.4f}",
            metadata={
                "method": "llm_judge",
                "criteria": self._criteria.name,
                "provider": self._provider.name,
            },
        )

    def _failure(self, error: Exception) -> MetricExecutionError:
        return MetricExecutionError(
            f"LLM judge failed: {error}", metric_name=self.name, original_error=error
        )

    def _parse_score(self, response: str) -> float:
        """Parse numeric score from LLM response text.

        Raises:
            ValueError: If the text has no usable score.
        """
        text = response.strip()

        payload, prose = self._extract_json(text)
        if isinstance(payload, dict):
            normalized = {str(key).lower(): value for key, value in payload.items()}
            if "score" in normalized and not isinstance(normalized["score"], bool):
                try:
                    score = float(normalized["score"])
                except (TypeError, ValueError, OverflowError):
                    logger.warning(
                        "LLM judge: invalid JSON score value in response: {}",
                        response[:200],
                    )
                else:
                    if math.isfinite(score):
                        return self._clamp_normalized_score(score)

        label_match = _SCORE_LABEL_RE.search(prose)
        if label_match:
            score = float(label_match.group(1))
            if math.isfinite(score):
                logger.warning(
                    "LLM judge: parsed score from non-JSON labeled response: {}",
                    response[:200],
                )
                return self._clamp_normalized_score(score)

        bare_match = _BARE_DECIMAL_RE.match(text)
        if bare_match:
            logger.warning(
                "LLM judge: parsed score from bare numeric response: {}",
                response[:200],
            )
            return self._clamp_normalized_score(float(bare_match.group(1)))

        raise ValueError(f"the reply has no score: {text[:200]!r}")

    @staticmethod
    def _extract_json(text: str) -> tuple[Any, str]:
        """Prefer a fenced verdict, then the first outer score, then prose."""
        try:
            return json.loads(text, strict=False), ""
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder(strict=False)
        payload = None
        fenced_payload = None
        prose: list[str] = []
        end = 0
        while match := _JSON_START_RE.search(text, end):
            start = match.start("container")
            prose.append(text[end : match.start()])
            try:
                value, end = _decode_container(decoder, text, start)
            except json.JSONDecodeError:
                # Mask the entire broken fragment, including nested examples.
                end = _fragment_end(text, start)
                continue

            # In a truncated string, a later array element containing "}"
            # can accidentally close the draft under strict=False.
            if text.startswith('"', end) and "\n" in text[start:end]:
                boundary = _fragment_end(text, start)
                if boundary < end:
                    end = boundary
                    continue

            if not isinstance(value, dict) or not any(
                key.lower() == "score" for key in value
            ):
                continue
            if match.group("fence") and _FENCE_END_RE.match(text, end):
                if fenced_payload is None:
                    fenced_payload = value
            elif payload is None:
                payload = value
        prose.append(text[end:])
        # A label and number on opposite sides of JSON are unrelated.
        return fenced_payload or payload, " ... ".join(prose)

    @staticmethod
    def _clamp_normalized_score(score: float) -> float:
        if score > 1.0:
            if score <= 10.0:
                score = score / 10.0
            elif score <= 100.0:
                score = score / 100.0
            else:
                score = min(score / 100.0, 1.0)
        return max(0.0, min(1.0, score))


class AsyncLLMJudgeMetric(LLMJudgeMetric):
    """Async version of LLMJudgeMetric for use in async pipelines.

    The judge needs its own provider instance, separate from the pipeline's,
    because a provider's connections belong to the event loop that opened them.
    """

    async def evaluate_async(self, **kwargs: Any) -> MetricResult:
        """Score an answer asynchronously using the same mapping as ``evaluate``.

        Args:
            **kwargs: Explicit ``premise`` and ``hypothesis`` values override the
                selected pipeline field (``question``, ``contexts`` or ``ground_truth``)
                and ``answer``, respectively.

        Returns:
            A ``MetricResult`` with the judge's score. If either input is missing
            or empty after mapping, the score is 0.0 and the provider is not called.

        Raises:
            MetricExecutionError: If the judge fails or its reply has no score.
        """
        prompt = self._build_prompt(kwargs)
        if prompt is None:
            return self._missing_inputs()
        try:
            return self._scored(await self._provider.generate(prompt))
        except Exception as e:
            raise self._failure(e) from e
