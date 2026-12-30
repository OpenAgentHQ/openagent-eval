"""End-to-end test of ``oaeval mcp`` as a client starts it."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("fastmcp")

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from tests.unit.test_mcp.conftest import write_agent
from tests.unit.test_mcp.test_server import call

if TYPE_CHECKING:
    from pathlib import Path


async def test_stdio_server_survives_code_that_prints(project: Path) -> None:
    write_agent(project, "right")
    transport = StdioTransport(
        sys.executable,
        [
            "-c",
            "from openagent_eval.cli.main import app; app()",
            "mcp",
            "--project-dir",
            str(project),
            "--allow-agent-code",
        ],
    )
    async with Client(transport) as client:
        started = await call(client, "start_evaluation")
        status = started
        while status["state"] == "running":
            status = await call(client, "get_run", run_id=started["run_id"])

    assert status["state"] == "finished", status
    assert status["report"]["metrics"]["exact_match"] == 1.0
