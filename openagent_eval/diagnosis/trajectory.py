"""Blame attribution for multi-step agent trajectories.

Compares the tool calls an agent made with the calls a dataset item expects,
step by step, and reports the first step that went wrong as the cause of the
failure. Works with recorded traces (``expected_tool_calls`` and
``actual_tool_calls``) and with the ``trajectory`` saved by the agent
pipeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from openagent_eval.diagnosis.models import (
    BlameResult,
    BlameTarget,
    FailureInstance,
    FailureMode,
)

TRACE_FIELDS = ("expected_tool_calls", "actual_tool_calls", "trajectory")
STEP_LIMIT_STOP_REASON = "max_steps"

# Confidence per failure mode. A wrong tool is a clearer mistake than an
# extra call, which can be a harmless lookup.
_CONFIDENCE = {
    FailureMode.WRONG_TOOL: 0.9,
    FailureMode.WRONG_TOOL_ARGUMENTS: 0.85,
    FailureMode.MISSING_TOOL_CALL: 0.8,
    FailureMode.TOOL_ERROR: 0.7,
    FailureMode.STEP_LIMIT_REACHED: 0.65,
    FailureMode.EXTRA_TOOL_CALL: 0.6,
}


@dataclass(frozen=True)
class TrajectoryStep:
    """One step of an agent run, as far as blame attribution needs it.

    Attributes:
        tool: Name of the tool called, or ``""`` when the call has no name.
        arguments: Arguments of the tool call.
        tool_error: Error the tool call produced, if any.
    """

    tool: str
    arguments: dict[str, Any]
    tool_error: str | None = None


@dataclass(frozen=True)
class AgentTrace:
    """Expected and actual tool use for one evaluated item."""

    expected: list[TrajectoryStep]
    actual: list[TrajectoryStep]
    has_expected: bool
    stop_reason: str | None = None


def has_trace(item: dict[str, object]) -> bool:
    """Whether an evaluation result carries tool-call trace data."""
    metadata = item.get("metadata")
    sources = [item, metadata] if isinstance(metadata, dict) else [item]
    return any(
        isinstance(source.get(name), list)
        for source in sources
        for name in TRACE_FIELDS
    )


def extract_trace(item: dict[str, object]) -> AgentTrace:
    """Read the expected and actual tool calls from an evaluation result.

    ``actual_tool_calls`` are the actual calls when present, because they are
    what ``tool_call_correctness`` scored. The agent pipeline's
    ``trajectory`` is used when they're absent, and adds tool errors when it
    records the same calls. Like ``has_trace``, each field is read from the
    result itself or from its ``metadata``.
    """
    metadata = item.get("metadata")
    meta: dict[str, Any] = metadata if isinstance(metadata, dict) else {}
    expected_raw = _first_list(item, meta, "expected_tool_calls")
    recorded = _first_list(item, meta, "actual_tool_calls")
    trajectory = _first_list(item, meta, "trajectory")
    steps = (
        [step for step in (_from_step(raw) for raw in trajectory) if step]
        if trajectory is not None
        else None
    )
    if recorded is None:
        actual = steps or []
    else:
        # The recorded calls are what tool_call_correctness scored, so they
        # decide the comparison. A trajectory only adds its tool errors when
        # it records exactly the same calls.
        actual = [_from_call(raw) for raw in recorded]
        if steps is not None and _same_calls(steps, actual):
            actual = steps
    stop_reason = meta.get("stop_reason", item.get("stop_reason"))
    return AgentTrace(
        expected=[_from_call(raw) for raw in expected_raw or []],
        actual=actual,
        has_expected=expected_raw is not None,
        stop_reason=stop_reason if isinstance(stop_reason, str) else None,
    )


def _first_list(
    item: dict[str, object], meta: dict[str, Any], name: str
) -> list[Any] | None:
    for source in (item, meta):
        value = source.get(name)
        if isinstance(value, list):
            return value
    return None


def _tool_name(raw: Any) -> str:
    return "" if raw is None else str(raw)


def _from_call(raw: Any) -> TrajectoryStep:
    if not isinstance(raw, dict):
        return TrajectoryStep(tool=_tool_name(raw), arguments={})
    arguments = raw.get("arguments")
    return TrajectoryStep(
        tool=_tool_name(raw.get("name")),
        arguments=arguments if isinstance(arguments, dict) else {},
    )


def _from_step(raw: Any) -> TrajectoryStep | None:
    """A trajectory step's tool call, or ``None`` for an answer step."""
    if not isinstance(raw, dict) or not isinstance(raw.get("tool_call"), dict):
        return None
    call = _from_call(raw["tool_call"])
    error = raw.get("tool_error")
    return TrajectoryStep(
        tool=call.tool,
        arguments=call.arguments,
        tool_error=str(error) if error is not None else None,
    )


def _same_calls(a: list[TrajectoryStep], b: list[TrajectoryStep]) -> bool:
    return len(a) == len(b) and all(
        x.tool == y.tool and not _arguments_diff(x.arguments, y.arguments)
        for x, y in zip(a, b, strict=True)
    )


def _same_json(expected: Any, actual: Any) -> bool:
    """JSON equality, as ``tool_call_correctness`` uses (true is not 1)."""
    return bool(Draft202012Validator({"const": expected}).is_valid(actual))


def _arguments_diff(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    keys = sorted(expected.keys() | actual.keys())
    return [
        key
        for key in keys
        if key not in expected
        or key not in actual
        or not _same_json(expected[key], actual[key])
    ]


def _label(tool: str) -> str:
    return tool or "an unnamed tool"


def _calls(count: int) -> str:
    return f"{count} call" if count == 1 else f"{count} calls"


def _show(arguments: dict[str, Any]) -> str:
    text = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    return text if len(text) <= 120 else text[:117] + "..."


class TrajectoryBlame:
    """Attribute an agent failure to a specific step of its trajectory.

    Usage::

        result = TrajectoryBlame().analyze(question, extract_trace(item))
        print(result.step, result.reason)
    """

    def analyze(self, question: str, trace: AgentTrace) -> BlameResult:
        """Compare the trajectory with the expected calls, step by step.

        Returns:
            A ``BlameResult`` blaming ``tool_call`` with ``step`` set to the
            first step that went wrong, or ``none`` when nothing did.
        """
        failures = self.find_failures(question, trace)
        if not failures:
            return BlameResult(
                target=BlameTarget.NONE,
                confidence=1.0,
                reason="The agent's tool calls match the expected calls.",
            )
        first = failures[0]
        return BlameResult(
            target=BlameTarget.TOOL_CALL,
            confidence=first.confidence,
            reason=first.reason,
            failure_modes=failures,
            step=first.step,
        )

    def find_failures(self, question: str, trace: AgentTrace) -> list[FailureInstance]:
        """Return every step-level failure, earliest step first."""
        failures: list[FailureInstance] = []
        matched: set[int] = set()
        if trace.has_expected:
            length = max(len(trace.expected), len(trace.actual))
            for index in range(length):
                failure = self._compare_step(question, trace, index)
                if failure is None:
                    matched.add(index)
                else:
                    failures.append(failure)
        for index, step in enumerate(trace.actual):
            # A call that matches the expected call can fail on purpose, such
            # as a lookup of an order that doesn't exist, so its error is not
            # blamed.
            if step.tool_error and index not in matched:
                failures.append(
                    self._failure(
                        FailureMode.TOOL_ERROR,
                        question,
                        index,
                        f"Step {index + 1}: the call to {_label(step.tool)} "
                        f"failed ({step.tool_error}).",
                    )
                )
        if trace.stop_reason == STEP_LIMIT_STOP_REASON:
            failures.append(
                self._failure(
                    FailureMode.STEP_LIMIT_REACHED,
                    question,
                    len(trace.actual) - 1 if trace.actual else 0,
                    "The agent reached its step limit after "
                    f"{_calls(len(trace.actual))} without answering.",
                )
            )
        failures.sort(key=lambda f: (f.step or 0, -f.confidence))
        return failures

    def _compare_step(
        self, question: str, trace: AgentTrace, index: int
    ) -> FailureInstance | None:
        step_no = index + 1
        if index >= len(trace.actual):
            expected = trace.expected[index]
            made = (
                "no tool calls were recorded"
                if not trace.actual
                else f"the agent stopped after {_calls(len(trace.actual))}"
            )
            return self._failure(
                FailureMode.MISSING_TOOL_CALL,
                question,
                index,
                f"Step {step_no}: expected a call to {_label(expected.tool)}, "
                f"but {made}.",
            )
        actual = trace.actual[index]
        if index >= len(trace.expected):
            allowed = (
                f"only {_calls(len(trace.expected))} "
                f"{'was' if len(trace.expected) == 1 else 'were'} expected"
                if trace.expected
                else "no tool calls were expected"
            )
            return self._failure(
                FailureMode.EXTRA_TOOL_CALL,
                question,
                index,
                f"Step {step_no}: the agent called {_label(actual.tool)}, but "
                f"{allowed}.",
            )
        expected = trace.expected[index]
        if expected.tool != actual.tool:
            return self._failure(
                FailureMode.WRONG_TOOL,
                question,
                index,
                f"Step {step_no}: the agent called {_label(actual.tool)} "
                f"instead of {_label(expected.tool)}.",
            )
        differing = _arguments_diff(expected.arguments, actual.arguments)
        if differing:
            return self._failure(
                FailureMode.WRONG_TOOL_ARGUMENTS,
                question,
                index,
                f"Step {step_no}: {_label(actual.tool)} was called with "
                f"{_show(actual.arguments)} instead of {_show(expected.arguments)} "
                f"(differs in: {', '.join(differing)}).",
            )
        return None

    @staticmethod
    def _failure(
        mode: FailureMode, question: str, index: int, reason: str
    ) -> FailureInstance:
        return FailureInstance(
            mode=mode,
            blame=BlameTarget.TOOL_CALL,
            confidence=_CONFIDENCE[mode],
            reason=reason,
            question=question,
            evidence={"step": float(index + 1)},
            step=index + 1,
        )
