"""Tests for the multi-step agent pipeline (#353)."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from openagent_eval.config.models import (
    AgentConfig,
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
)
from openagent_eval.core.agent_pipeline import AgentPipeline
from openagent_eval.core.engine import Engine
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.exceptions import ConfigurationError, MetricExecutionError
from openagent_eval.providers.base.agent import Agent
from openagent_eval.types.agent import AgentStep, AgentTask
from openagent_eval.types.tool_call import ToolCall

if TYPE_CHECKING:
    from collections.abc import Sequence

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "agent-pipeline"


class ScriptedAgent(Agent):
    """Plays back a fixed list of steps, one per call."""

    name = "scripted"
    description = "Replays a script"

    def __init__(self, script: Sequence[AgentStep] = ()) -> None:
        self.script = list(script)
        self.seen: list[tuple[AgentTask, tuple[AgentStep, ...]]] = []

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        self.seen.append((task, tuple(trajectory)))
        return self.script[len(trajectory)]


class LoopingAgent(Agent):
    name = "looping"
    description = "Never answers"

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        return AgentStep(tool_call=ToolCall(name="ping"))


class CrashingAgent(Agent):
    name = "crashing"
    description = "Raises on the first step"

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        raise RuntimeError("model unavailable")


class WrongTypeAgent(Agent):
    name = "wrong"
    description = "Returns a dict"

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> Any:
        return {"answer": "x"}


class NotAnAgent:
    name = "nope"


def _call(name: str, **arguments: Any) -> AgentStep:
    return AgentStep(tool_call=ToolCall(name=name, arguments=arguments))


def _config(**overrides: Any) -> Config:
    values: dict[str, Any] = {
        "dataset": DatasetConfig(path="unused.json"),
        "llm": LLMConfig(provider="mock", model="mock-model"),
        "metrics": MetricsConfig(
            retrieval=[],
            generation=["exact_match"],
            performance=["latency"],
            cost=["token_count"],
            agent=["tool_call_correctness"],
        ),
        "pipeline": "agent",
        "parallel": False,
    }
    values.update(overrides)
    return Config(**values)


async def _run(agent: Agent, items: list[dict[str, Any]], **kwargs: Any) -> Any:
    engine = Engine(_config(**kwargs.pop("config", {})), agent=agent, **kwargs)
    try:
        return await engine.run(items)
    finally:
        engine.shutdown()


WEATHER_ITEM = {
    "question": "Weather in Paris?",
    "ground_truth": "Sunny",
    "expected_tool_calls": [{"name": "weather", "arguments": {"city": "Paris"}}],
    "metadata": {"source": "unit"},
}


class TestAgentStep:
    def test_needs_exactly_one_action(self) -> None:
        with pytest.raises(ValidationError, match="exactly one"):
            AgentStep()
        with pytest.raises(ValidationError, match="exactly one"):
            AgentStep(answer="x", tool_call=ToolCall(name="t"))

    def test_extra_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AgentStep(answer="x", reward=1.0)


class TestAgentPipelineRun:
    async def test_end_to_end_trajectory_and_scores(self) -> None:
        agent = ScriptedAgent(
            [_call("weather", city="Paris"), AgentStep(answer="Sunny")]
        )
        calls: list[dict[str, Any]] = []

        async def weather(city: str) -> str:
            calls.append({"city": city})
            return "sunny, 21C"

        report = await _run(agent, [WEATHER_ITEM], tools={"weather": weather})
        item = report.result.results[0]

        assert calls == [{"city": "Paris"}]
        assert item.answer == "Sunny"
        assert item.metrics["exact_match"] == 1.0
        assert item.metrics["tool_call_correctness"] == 1.0
        assert {"latency", "token_count"} <= set(item.metrics)
        assert item.metadata["pipeline"] == "agent"
        assert item.metadata["steps"] == 2
        assert item.metadata["stop_reason"] == "answer"
        assert item.metadata["source"] == "unit"
        assert item.metadata["actual_tool_calls"] == [
            {"name": "weather", "arguments": {"city": "Paris"}}
        ]
        assert (
            item.metadata["expected_tool_calls"] == WEATHER_ITEM["expected_tool_calls"]
        )
        assert item.metadata["trajectory"][0]["tool_output"] == "sunny, 21C"
        assert report.summary["metrics_summary"]["tool_call_correctness"] == 1.0
        assert report.metadata["pipeline"] == "agent"
        assert report.metadata["agent"] == "scripted"
        # The agent saw the tool output before it answered.
        _, seen_trajectory = agent.seen[1]
        assert seen_trajectory[0].tool_output == "sunny, 21C"
        assert agent.seen[0][0].metadata == {"source": "unit"}
        json.dumps(item.metadata)  # reports must be able to save it

    async def test_wrong_arguments_lower_tool_call_score(self) -> None:
        agent = ScriptedAgent(
            [_call("weather", city="London"), AgentStep(answer="Sunny")]
        )
        report = await _run(agent, [WEATHER_ITEM], tools={"weather": lambda city: "ok"})

        assert report.result.results[0].metrics["tool_call_correctness"] == 0.5

    async def test_unknown_and_failing_tools_are_shown_to_the_agent(self) -> None:
        def broken(**_: Any) -> None:
            raise ValueError("backend down")

        agent = ScriptedAgent(
            [_call("search"), _call("broken"), AgentStep(answer="gave up")]
        )
        report = await _run(agent, [WEATHER_ITEM], tools={"broken": broken})
        trajectory = report.result.results[0].metadata["trajectory"]

        assert trajectory[0]["tool_error"] == "Unknown tool 'search' (tools: broken)"
        assert trajectory[1]["tool_error"] == "ValueError: backend down"
        assert report.result.errors == []
        assert agent.seen[2][1][1].tool_error == "ValueError: backend down"

    async def test_agent_run_tools_are_not_run_again(self) -> None:
        ran: list[str] = []
        step = AgentStep(tool_call=ToolCall(name="weather"), tool_output="cached")
        agent = ScriptedAgent([step, AgentStep(answer="Sunny")])
        report = await _run(
            agent, [WEATHER_ITEM], tools={"weather": lambda: ran.append("x")}
        )

        assert ran == []
        assert report.result.results[0].metadata["trajectory"][0]["tool_output"] == (
            "cached"
        )

    @pytest.mark.parametrize("field", ["tool_output", "tool_error"])
    async def test_agent_run_tools_returning_none_are_not_run_again(
        self, field: str
    ) -> None:
        ran: list[str] = []
        step = AgentStep(tool_call=ToolCall(name="weather"), **{field: None})
        agent = ScriptedAgent([step, AgentStep(answer="Sunny")])
        report = await _run(
            agent, [WEATHER_ITEM], tools={"weather": lambda: ran.append("x")}
        )
        recorded = report.result.results[0].metadata["trajectory"][0]

        assert ran == []
        assert recorded["tool_output"] is None
        assert recorded["tool_error"] is None

    async def test_agent_run_unknown_tool_is_not_an_error(self) -> None:
        step = AgentStep(tool_call=ToolCall(name="own_tool"), tool_output=None)
        agent = ScriptedAgent([step, AgentStep(answer="Sunny")])
        report = await _run(agent, [WEATHER_ITEM])

        assert report.result.results[0].metadata["trajectory"][0]["tool_error"] is None

    async def test_sync_tools_run_off_the_event_loop(self) -> None:
        loop_thread = threading.get_ident()
        tool_threads: list[int] = []
        # Released only when all four calls overlap concurrently; fails if run sequentially.
        barrier = threading.Barrier(4, timeout=5.0)

        def slow() -> str:
            tool_threads.append(threading.get_ident())
            barrier.wait()
            return "done"

        items = [{"question": f"q{i}", "ground_truth": "ok"} for i in range(4)]
        try:
            report = await _run(
                ScriptedAgent([_call("slow"), AgentStep(answer="ok")]),
                items,
                tools={"slow": slow},
                config={"parallel": True, "max_workers": 4},
            )
            assert not barrier.broken
        finally:
            barrier.abort()

        assert report.summary["metrics_summary"]["exact_match"] == 1.0
        assert len(tool_threads) == 4
        assert loop_thread not in tool_threads

    async def test_timeout_covers_sync_tools(self) -> None:
        release = threading.Event()

        def hang() -> str:
            release.wait(5)
            return "late"

        try:
            with pytest.raises(MetricExecutionError, match="timed out"):
                await asyncio.wait_for(
                    _run(
                        ScriptedAgent([_call("hang"), AgentStep(answer="ok")]),
                        [WEATHER_ITEM, WEATHER_ITEM],
                        tools={"hang": hang},
                        config={"parallel": True, "timeout": 1.0},
                    ),
                    timeout=4,
                )
        finally:
            release.set()

    async def test_async_callable_objects_are_awaited(self) -> None:
        class Weather:
            async def __call__(self, city: str) -> str:
                return f"sunny in {city}"

        agent = ScriptedAgent([_call("weather", city="Paris"), AgentStep(answer="x")])
        report = await _run(agent, [WEATHER_ITEM], tools={"weather": Weather()})

        output = report.result.results[0].metadata["trajectory"][0]["tool_output"]
        assert output == "sunny in Paris"

    async def test_metrics_that_need_contexts_are_skipped(self) -> None:
        agent = ScriptedAgent(
            [_call("weather", city="Paris"), AgentStep(answer="Sunny")]
        )
        report = await _run(
            agent,
            [WEATHER_ITEM],
            tools={"weather": lambda city: "sun"},
            config={
                "metrics": MetricsConfig(
                    retrieval=["context_precision", "context_recall", "mrr"],
                    generation=["faithfulness", "answer_relevancy"],
                    performance=["latency"],
                    cost=["token_count"],
                    agent=["tool_call_correctness"],
                )
            },
        )
        item = report.result.results[0]
        context_metrics = {
            "context_precision",
            "context_recall",
            "mrr",
            "faithfulness",
        }
        reason = "Not scored: agent run has no retrieved contexts"

        assert context_metrics.isdisjoint(item.metrics)
        assert {
            name: item.metadata["metric_skipped"][name] for name in context_metrics
        } == dict.fromkeys(context_metrics, reason)
        assert item.metrics["tool_call_correctness"] == 1.0
        assert {"answer_relevancy", "latency", "token_count"} <= set(item.metrics)
        assert context_metrics.isdisjoint(report.summary["metrics_summary"])

    @pytest.mark.parametrize(
        ("agent", "expected_score"),
        [
            (
                ScriptedAgent(
                    [_call("weather", city="Paris"), AgentStep(answer="Sunny")]
                ),
                1.0,
            ),
            (CrashingAgent(), 0.0),
        ],
    )
    async def test_agent_only_does_not_enable_omitted_metric_groups(
        self, agent: Agent, expected_score: float
    ) -> None:
        report = await _run(
            agent,
            [WEATHER_ITEM],
            tools={"weather": lambda city: "sun"},
            config={"metrics": MetricsConfig(agent=["tool_call_correctness"])},
        )
        item = report.result.results[0]

        assert item.metrics == {"tool_call_correctness": expected_score}
        assert item.metadata["metric_skipped"] == {}
        assert report.summary["metrics_summary"] == {
            "tool_call_correctness": expected_score
        }

    async def test_non_json_tool_output_is_kept_as_text(self) -> None:
        agent = ScriptedAgent([_call("now"), AgentStep(answer="done")])
        report = await _run(agent, [WEATHER_ITEM], tools={"now": object})

        output = report.result.results[0].metadata["trajectory"][0]["tool_output"]
        assert isinstance(output, str) and output.startswith("<object object")

    async def test_step_limit_stops_the_agent(self) -> None:
        report = await _run(
            LoopingAgent(),
            [WEATHER_ITEM],
            tools={"ping": lambda: "pong"},
            config={"agent": AgentConfig(max_steps=3)},
        )
        item = report.result.results[0]

        assert item.metadata["stop_reason"] == "max_steps"
        assert item.metadata["steps"] == 3
        assert item.answer == ""
        assert item.metrics["exact_match"] == 0.0
        assert report.result.errors == []

    @pytest.mark.parametrize(
        ("agent", "error_type"),
        [(CrashingAgent(), "RuntimeError"), (WrongTypeAgent(), "TypeError")],
    )
    async def test_agent_errors_fail_the_item(
        self, agent: Agent, error_type: str
    ) -> None:
        report = await _run(agent, [WEATHER_ITEM])
        item = report.result.results[0]

        assert report.summary["failed_evaluations"] == 1
        assert item.metadata["failed"] is True
        assert item.metadata["error_type"] == error_type
        assert item.metrics == {"exact_match": 0.0, "tool_call_correctness": 0.0}
        assert set(item.metadata["metric_skipped"]) == {"latency", "token_count"}
        assert item.metadata["pipeline"] == "agent"
        assert item.metadata["trajectory"] == []

    async def test_failed_item_keeps_the_trajectory_so_far(self) -> None:
        class FailsLater(Agent):
            name = "fails-later"
            description = "Calls a tool, then raises"

            async def step(
                self, task: AgentTask, trajectory: Sequence[AgentStep]
            ) -> AgentStep:
                if not trajectory:
                    return _call("weather", city="Paris")
                raise RuntimeError("model unavailable")

        report = await _run(
            FailsLater(),
            [WEATHER_ITEM],
            tools={"weather": lambda city: f"sun in {city}"},
            config={
                "metrics": MetricsConfig(
                    retrieval=["context_precision", "context_recall", "mrr"],
                    generation=["exact_match"],
                    performance=["latency"],
                    cost=["token_count"],
                )
            },
        )
        item = report.result.results[0]

        assert item.metadata["failed"] is True
        assert item.metadata["pipeline"] == "agent"
        assert item.metadata["steps"] == 1
        assert item.metadata["trajectory"][0]["tool_output"] == "sun in Paris"
        assert item.metrics == {"exact_match": 0.0}
        assert item.metadata["metric_skipped"]["mrr"] == (
            "Not scored: agent run has no retrieved contexts"
        )
        json.dumps(item.metadata)

    async def test_reported_tokens_and_latency_are_summed(self) -> None:
        agent = ScriptedAgent(
            [
                AgentStep(
                    tool_call=ToolCall(name="weather"),
                    latency_ms=10.0,
                    prompt_tokens=100,
                    completion_tokens=20,
                ),
                AgentStep(
                    answer="Sunny",
                    latency_ms=5.0,
                    prompt_tokens=50,
                    completion_tokens=5,
                ),
            ]
        )
        report = await _run(agent, [WEATHER_ITEM], tools={"weather": lambda: "sun"})
        meta = report.result.results[0].metadata

        assert meta["latency_ms"] == 15.0
        assert meta["total_tokens"] == 175
        assert report.summary["total_tokens"] == 175

    async def test_items_run_in_parallel_with_one_agent(self) -> None:
        class EchoAgent(Agent):
            name = "echo"
            description = "Answers with the question"

            async def step(
                self, task: AgentTask, trajectory: Sequence[AgentStep]
            ) -> AgentStep:
                if not trajectory:
                    return AgentStep(tool_call=ToolCall(name="noop"))
                return AgentStep(answer=task.question)

        items = [{"question": f"q{i}", "ground_truth": f"q{i}"} for i in range(6)]
        report = await _run(
            EchoAgent(),
            items,
            tools={"noop": lambda: None},
            config={"parallel": True, "max_workers": 3},
        )

        assert [r.answer for r in report.result.results] == [f"q{i}" for i in range(6)]
        assert report.summary["metrics_summary"]["exact_match"] == 1.0


class TestEngineAgentMode:
    def test_rag_stays_the_default(self) -> None:
        config = _config(pipeline="rag")

        assert (
            Config(
                dataset=DatasetConfig(path="x.json"),
                llm=LLMConfig(provider="mock", model="m"),
            ).pipeline
            == "rag"
        )
        engine = Engine(config, llm=object(), retriever=None)
        try:
            assert type(engine.pipeline) is Pipeline
        finally:
            engine.shutdown()

    def test_agent_mode_builds_no_llm_or_retriever(self) -> None:
        config = _config(llm=LLMConfig(provider="openai", model="gpt-4o-mini"))
        engine = Engine(config, agent=ScriptedAgent())
        try:
            assert isinstance(engine.pipeline, AgentPipeline)
            assert engine._llm is None
            assert engine._retriever is None
        finally:
            engine.shutdown()

    def test_agent_and_tools_from_config(self) -> None:
        config = _config(
            agent=AgentConfig(
                target=f"{EXAMPLE / 'support_agent.py'}:SupportAgent",
                tools=f"{EXAMPLE / 'support_agent.py'}:TOOLS",
                settings={"refund_damaged": False},
                max_steps=4,
            )
        )
        engine = Engine(config)
        try:
            pipeline = engine.pipeline
            assert isinstance(pipeline, AgentPipeline)
            assert pipeline.max_steps == 4
            assert engine._agent is not None
            assert engine._agent.refund_damaged is False  # type: ignore[attr-defined]
            assert set(pipeline._tools) == {"lookup_order", "refund"}
        finally:
            engine.shutdown()

    def test_module_paths_work_too(self) -> None:
        config = _config(agent=AgentConfig(target=f"{__name__}:ScriptedAgent"))
        engine = Engine(config)
        try:
            assert isinstance(engine._agent, ScriptedAgent)
        finally:
            engine.shutdown()

    @pytest.mark.parametrize(
        ("agent_config", "message"),
        [
            (None, "needs an agent"),
            (AgentConfig(), "needs an agent"),
            (AgentConfig(target="no_such_module_xyz:Agent"), "Cannot import module"),
            (AgentConfig(target=f"{__name__}:Missing"), "has no attribute"),
            (AgentConfig(target=f"{__name__}:NotAnAgent"), "must be a subclass"),
            (AgentConfig(target=f"{__name__}:Agent"), "doesn't implement step"),
            (AgentConfig(target="missing/file.py:Agent"), "not found"),
            (
                AgentConfig(target=f"{__name__}:ScriptedAgent", settings={"bad": 1}),
                "Could not create agent",
            ),
            (
                AgentConfig(
                    target=f"{__name__}:ScriptedAgent", tools=f"{__name__}:_config"
                ),
                "must be a dict",
            ),
            (
                AgentConfig(
                    target=f"{__name__}:ScriptedAgent", tools=f"{__name__}:BAD_TOOLS"
                ),
                "not a callable",
            ),
        ],
    )
    def test_bad_agent_config(
        self, agent_config: AgentConfig | None, message: str
    ) -> None:
        with pytest.raises(ConfigurationError, match=message):
            Engine(_config(agent=agent_config))

    @pytest.mark.parametrize("path", ["no_colon", ":Class", "module:", "a.py:"])
    def test_import_paths_are_validated(self, path: str) -> None:
        with pytest.raises(ValidationError, match="module:attribute"):
            AgentConfig(target=path)

    def test_max_steps_bounds(self) -> None:
        with pytest.raises(ValidationError):
            AgentConfig(max_steps=0)
        with pytest.raises(ValidationError):
            AgentConfig(max_steps=101)

    def test_unknown_pipeline_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _config(pipeline="graph")


BAD_TOOLS = {"lookup": "not callable"}
