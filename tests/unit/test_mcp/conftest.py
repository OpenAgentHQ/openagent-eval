"""Projects and reports for the MCP server tests."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.mcp.models import ServerSettings

if TYPE_CHECKING:
    from pathlib import Path

RAG_CONFIG = """\
dataset: {path: data.json}
llm: {provider: PROVIDER, model: test-model}
retriever: {provider: mock}
metrics:
  retrieval: [context_precision]
  generation: [exact_match]
  performance: [latency]
  cost: [token_count]
"""

AGENT_CONFIG = """\
pipeline: agent
agent: {target: "my_agent.py:MyAgent"}
dataset: {path: data.json}
llm: {provider: openai, model: test-model}
metrics: {retrieval: [], generation: [exact_match], performance: [], cost: []}
"""

AGENT_CODE = """\
import time
from openagent_eval.providers.base.agent import Agent
from openagent_eval.types.agent import AgentStep

print("this must not reach the protocol")


class MyAgent(Agent):
    name = "mine"
    description = "test agent"

    async def step(self, task, trajectory):
        time.sleep(SLEEP)
        return AgentStep(answer="ANSWER")
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project with a three-item dataset, used as the current directory."""
    monkeypatch.delenv("OAEVAL_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    items = [
        {"question": f"q{i}", "ground_truth": "right", "ground_truth_contexts": ["c"]}
        for i in range(3)
    ]
    (tmp_path / "data.json").write_text(json.dumps(items), encoding="utf-8")
    write_rag_config(tmp_path)
    return tmp_path


def write_rag_config(project: Path, provider: str = "mock") -> None:
    text = RAG_CONFIG.replace("PROVIDER", provider)
    (project / "config.yaml").write_text(text, encoding="utf-8")


def write_agent(project: Path, answer: str, sleep: float = 0) -> None:
    (project / "config.yaml").write_text(AGENT_CONFIG, encoding="utf-8")
    code = AGENT_CODE.replace("ANSWER", answer).replace("SLEEP", str(sleep))
    (project / "my_agent.py").write_text(code, encoding="utf-8")


def make_settings(project: Path, **overrides: Any) -> ServerSettings:
    values = {"project_dir": project, "reports_dir": project / "reports", **overrides}
    return ServerSettings(**values)


def make_item(question: str, metrics: dict[str, float], **extra: Any) -> dict[str, Any]:
    return {
        "question": question,
        "answer": "a",
        "ground_truth": "t",
        "contexts": ["c"],
        "metrics": metrics,
        "metadata": {},
        **extra,
    }


def make_report(items: list[dict[str, Any]], **summary: Any) -> dict[str, Any]:
    return {
        "report_id": "r",
        "created_at": "2026-12-27T00:00:00+00:00",
        "config": {"llm": {"provider": "mock", "model": "m"}},
        "summary": {"total_items": len(items), **summary},
        "results": items,
        "errors": [],
    }
