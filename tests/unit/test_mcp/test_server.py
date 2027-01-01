"""Tests for the MCP tools, called the way a client calls them."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("fastmcp")

from fastmcp import Client
from fastmcp.exceptions import ToolError

from openagent_eval.mcp.runs import RunManager
from openagent_eval.mcp.server import EvalTools, create_server
from tests.unit.test_mcp.conftest import (
    make_item,
    make_report,
    make_settings,
    write_agent,
    write_rag_config,
)

if TYPE_CHECKING:
    from pathlib import Path

READ_TOOLS = {
    "check_config",
    "get_run",
    "list_reports",
    "get_report",
    "compare_reports",
    "diagnose_report",
}


async def call(client: Client[Any], tool: str, **arguments: Any) -> Any:
    result = await client.call_tool(tool, arguments)
    content = result.structured_content
    assert content is not None
    return content


def save(project: Path, name: str, score: float, day: int) -> None:
    folder = project / "reports"
    folder.mkdir(exist_ok=True)
    report = make_report(
        [make_item("q", {"mrr": score})], metrics_summary={"mrr": score}
    )
    report["created_at"] = f"2026-12-{day:02}T00:00:00+00:00"
    (folder / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")


async def test_only_run_tools_are_not_read_only(project: Path) -> None:
    async with Client(create_server(make_settings(project))) as client:
        tools = await client.list_tools()

    read_only = {
        t.name for t in tools if t.annotations and t.annotations.read_only_hint
    }
    assert read_only == READ_TOOLS
    assert {t.name for t in tools} - read_only == {"start_evaluation", "cancel_run"}


async def test_read_only_server_cannot_run(project: Path) -> None:
    server = create_server(make_settings(project, read_only=True))
    async with Client(server) as client:
        assert {t.name for t in await client.list_tools()} == READ_TOOLS
        assert (await call(client, "check_config"))["can_run"] is False


async def test_whole_loop(project: Path) -> None:
    async with Client(create_server(make_settings(project))) as client:
        check = await call(client, "check_config")
        assert (check["items"], check["can_run"]) == (3, True)

        for _ in range(2):
            started = await call(client, "start_evaluation")
            status = started
            while status["state"] == "running":
                status = await call(client, "get_run", run_id=started["run_id"])
            assert status["state"] == "finished", status
            assert status["report"]["report_id"] == started["run_id"]

        report = await call(client, "get_report")
        assert report["report_id"] == started["run_id"]
        assert report["metrics"]["exact_match"] == 1.0
        assert (await call(client, "compare_reports"))["regressed_count"] == 0
        assert (await call(client, "diagnose_report"))["report_id"]
        assert len((await call(client, "list_reports"))["result"]) == 2


async def test_check_config_explains_what_blocks_a_run(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    write_rag_config(project, "openai")
    async with Client(create_server(make_settings(project, max_items=2))) as client:
        check = await call(client, "check_config")

    assert check["can_run"] is False
    assert check["missing_api_keys"] == ["OPENAI_API_KEY"]
    assert "limit=2" in check["problems"][0]
    assert not (project / "reports").exists()


async def test_check_config_names_a_broken_env_config(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OAEVAL_CONFIG", str(project / "missing.yaml"))
    async with Client(create_server(make_settings(project))) as client:
        with pytest.raises(ToolError, match="OAEVAL_CONFIG is set to .*missing.yaml"):
            await client.call_tool("check_config", {})


async def test_check_config_says_that_a_config_is_a_mapping(project: Path) -> None:
    (project / "config.yaml").write_text("- dataset\n- llm\n", encoding="utf-8")
    async with Client(create_server(make_settings(project))) as client:
        with pytest.raises(ToolError, match="must be a mapping .* contains a list"):
            await client.call_tool("check_config", {})


async def test_check_config_shows_a_retriever_only_if_it_is_used(project: Path) -> None:
    server = create_server(make_settings(project, allow_agent_code=True))
    async with Client(server) as client:
        assert (await call(client, "check_config"))["retriever"] == "mock"
        write_agent(project, "right")
        check = await call(client, "check_config")

    assert (check["pipeline"], check["retriever"]) == ("agent", None)


async def test_check_config_reports_a_missing_dataset(project: Path) -> None:
    (project / "data.json").unlink()
    async with Client(create_server(make_settings(project))) as client:
        check = await call(client, "check_config")

    assert (check["items"], check["can_run"]) == (None, False)
    assert "can't be loaded" in check["problems"][0]


async def test_check_config_names_the_invalid_dataset_item(project: Path) -> None:
    items = [{"question": "q", "ground_truth": 5}, {"question": "r"}]
    (project / "data.json").write_text(json.dumps(items), encoding="utf-8")
    async with Client(create_server(make_settings(project))) as client:
        check = await call(client, "check_config")

    problem = check["problems"][0]
    assert problem.startswith("Dataset can't be loaded: Failed to parse 1 item(s): ")
    assert "Item 0" in problem
    assert "ground_truth Input should be a valid string" in problem


async def test_agent_run_is_refused_by_default(project: Path) -> None:
    write_agent(project, "right")
    async with Client(create_server(make_settings(project))) as client:
        with pytest.raises(ToolError, match="--allow-agent-code"):
            await client.call_tool("start_evaluation", {})


async def test_reports_are_compared_and_listed_newest_first(project: Path) -> None:
    save(project, "old", 0.2, day=1)
    save(project, "new", 0.9, day=2)
    async with Client(create_server(make_settings(project))) as client:
        listed = (await call(client, "list_reports"))["result"]
        compared = await call(client, "compare_reports")

    assert [entry["report_id"] for entry in listed] == ["new", "old"]
    assert compared["metrics"][0]["result"] == "better"


@pytest.mark.parametrize(
    ("report_id", "message"),
    [
        ("../secret", "not a path"),
        ("C:secret", "not a path"),
        ("missing", "Report not found"),
        ("broken", "isn't valid JSON"),
        ("list", "isn't an evaluation report"),
    ],
)
async def test_bad_report_ids_are_refused(
    project: Path, report_id: str, message: str
) -> None:
    save(project, "ok", 1.0, day=1)
    (project / "reports" / "broken.json").write_text("{", encoding="utf-8")
    (project / "reports" / "list.json").write_text("[]", encoding="utf-8")
    async with Client(create_server(make_settings(project))) as client:
        with pytest.raises(ToolError, match=message):
            await client.call_tool("get_report", {"report_id": report_id})


async def test_reading_without_reports_does_not_create_the_folder(
    project: Path,
) -> None:
    async with Client(create_server(make_settings(project))) as client:
        assert (await call(client, "list_reports"))["result"] == []
        with pytest.raises(ToolError, match="No reports found"):
            await client.call_tool("get_report", {})

    assert not (project / "reports").exists()


async def test_reports_are_saved_where_the_current_config_says(project: Path) -> None:
    settings = make_settings(project, reports_dir=None)
    config = project / "config.yaml"
    text = config.read_text("utf-8")
    async with Client(create_server(settings)) as client:
        config.write_text(f"{text}report: {{output_dir: runs}}\n", encoding="utf-8")
        started = await call(client, "start_evaluation")
        # A finished run's report is still found after the folder changes.
        config.write_text(f"{text}report: {{output_dir: later}}\n", encoding="utf-8")
        status = await call(client, "get_run", run_id=started["run_id"])
        assert status["report"]["report_id"] == started["run_id"], status
        assert (await call(client, "list_reports"))["result"] == []

    assert (project / "runs" / f"{started['run_id']}.json").is_file()


async def test_check_config_gives_the_reason_for_read_only(project: Path) -> None:
    server = create_server(make_settings(project, read_only=True))
    async with Client(server) as client:
        assert "--read-only" in (await call(client, "check_config"))["problems"][0]


async def test_config_problems_are_found_before_a_run(project: Path) -> None:
    config = project / "config.yaml"
    text = config.read_text("utf-8").replace(
        "provider: mock}\nmetrics", "provider: http}\nmetrics"
    )
    config.write_text(text, encoding="utf-8")
    async with Client(create_server(make_settings(project))) as client:
        check = await call(client, "check_config")
        with pytest.raises(ToolError, match="url"):
            await client.call_tool("start_evaluation", {})

    assert check["can_run"] is False
    assert "url" in check["problems"][0]


async def test_check_config_reports_an_unusable_reports_folder(project: Path) -> None:
    (project / "file").write_text("", encoding="utf-8")
    settings = make_settings(project, reports_dir=project / "file" / "reports")
    async with Client(create_server(settings)) as client:
        check = await call(client, "check_config")

    assert check["can_run"] is False
    assert "Reports can't be saved" in check["problems"][0]


async def test_report_links_that_leave_the_folder_are_refused(project: Path) -> None:
    save(project, "ok", 1.0, day=1)
    outside = project / "outside.json"
    outside.write_text((project / "reports" / "ok.json").read_text("utf-8"), "utf-8")
    try:
        (project / "reports" / "link.json").symlink_to(outside)
    except OSError:
        pytest.skip("creating links needs extra rights on this system")
    async with Client(create_server(make_settings(project))) as client:
        with pytest.raises(ToolError, match="outside the reports folder"):
            await client.call_tool("get_report", {"report_id": "link"})


@pytest.mark.parametrize(
    "content", ["OPENAI_API_KEY=x".encode("utf-16"), b"FASTMCP_LOG_LEVEL=trace"]
)
def test_server_ignores_the_projects_env_file(project: Path, content: bytes) -> None:
    (project / ".env").write_bytes(content)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FASTMCP_")}
    code = (
        "import os, openagent_eval.mcp.server; print('FASTMCP_ENV_FILE' in os.environ)"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert (result.returncode, result.stdout.strip()) == (0, "False"), result.stderr


async def test_unreadable_report_does_not_hide_the_others(project: Path) -> None:
    save(project, "ok", 1.0, day=2)
    text = '{"created_at": "2026-12-01T00:00:00+00:00", "summary": [1], "results": []}'
    (project / "reports" / "broken.json").write_text(text, encoding="utf-8")
    async with Client(create_server(make_settings(project))) as client:
        listed = (await call(client, "list_reports"))["result"]
        with pytest.raises(ToolError, match="isn't a readable evaluation report"):
            await client.call_tool("get_report", {"report_id": "broken"})

    assert [entry["report_id"] for entry in listed] == ["ok", "broken"]
    assert listed[0]["measurement_problems"] == []
    assert "isn't a readable" in listed[1]["measurement_problems"][0]


async def test_report_with_nan_can_be_listed(project: Path) -> None:
    save(project, "nan", float("nan"), day=1)
    async with Client(create_server(make_settings(project))) as client:
        listed = (await call(client, "list_reports"))["result"]

    assert listed[0]["metrics"] == {}


async def test_cancelled_start_leaves_no_run_behind(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_agent(project, "right", sleep=60)
    settings = make_settings(project, allow_agent_code=True)
    runs = RunManager(settings)
    launching, launched = threading.Event(), threading.Event()
    launch = runs._launch

    def slow_launch(*args: Any) -> Any:
        launching.set()
        run = launch(*args)
        time.sleep(0.3)
        launched.set()
        return run

    monkeypatch.setattr(runs, "_launch", slow_launch)
    try:
        request = asyncio.create_task(EvalTools(settings, runs).start_evaluation())
        await asyncio.to_thread(launching.wait, 30)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await asyncio.to_thread(launched.wait, 30)

        deadline = time.monotonic() + 30
        while not (states := [runs.status(run_id).state for run_id in runs._runs]) or (
            "running" in states
        ):
            assert time.monotonic() < deadline, "the run is still going"
            await asyncio.sleep(0.05)
        assert states == ["cancelled"]
    finally:
        runs.close()
