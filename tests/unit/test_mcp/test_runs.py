"""Tests that run real evaluation processes with offline providers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp.runs import RunManager
from tests.unit.test_mcp.conftest import make_settings, write_agent, write_rag_config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from openagent_eval.mcp.models import RunStatus

_DEADLINE = 60


@pytest.fixture
def start_runs(project: Path) -> Iterator[Callable[..., RunManager]]:
    managers = []

    def create(**overrides: Any) -> RunManager:
        managers.append(RunManager(make_settings(project, **overrides)))
        return managers[-1]

    yield create
    for manager in managers:
        manager.close()


def wait_until(check: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _DEADLINE
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def finish(runs: RunManager, run_id: str) -> RunStatus:
    wait_until(lambda: runs.status(run_id).state != "running")
    return runs.status(run_id)


def test_run_saves_a_report_under_its_own_id(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    runs = start_runs()
    run_id = runs.start(project / "config.yaml", limit=2)

    status = finish(runs, run_id)

    assert (status.state, status.done, status.total) == ("finished", 2, 2)
    assert (project / "reports" / f"{run_id}.json").is_file()


def test_run_uses_code_edited_since_the_last_run(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    runs = start_runs(allow_agent_code=True)
    scores = []
    for answer in ("wrong", "right"):
        write_agent(project, answer)
        # Python reuses compiled code if the file's size and time (to the second)
        # match, so make two quick edits look the same.
        os.utime(project / "my_agent.py", (1_700_000_000, 1_700_000_000))
        run_id = runs.start(project / "config.yaml")
        assert finish(runs, run_id).state == "finished"
        report = json.loads((project / "reports" / f"{run_id}.json").read_text("utf-8"))
        scores.append(report["summary"]["metrics_summary"]["exact_match"])

    assert scores == [0.0, 1.0]


def test_worker_checks_the_item_limit_before_any_model_call(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    write_rag_config(project, "openai")
    runs = start_runs(max_items=2)

    status = finish(runs, runs.start(project / "config.yaml"))

    assert status.state == "failed"
    assert status.total is None
    assert "3 items" in (status.error or "")
    assert not (project / "reports").exists()


def test_crash_is_reported_with_the_log(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    write_agent(project, "right")
    (project / "my_agent.py").write_text(
        "import os\nprint('last words', flush=True)\nos._exit(3)\n", encoding="utf-8"
    )
    runs = start_runs(allow_agent_code=True)

    status = finish(runs, runs.start(project / "config.yaml"))

    assert status.state == "failed"
    assert "exit code 3" in (status.error or "")
    assert "last words" in (status.log_tail or "")


def test_cancel_stops_the_process_and_allows_another_run(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    write_agent(project, "right", sleep=60)
    runs = start_runs(allow_agent_code=True)
    run_id = runs.start(project / "config.yaml")
    wait_until(lambda: runs.status(run_id).total == 3)

    with pytest.raises(MCPRequestError, match="still going"):
        runs.start(project / "config.yaml")
    assert runs.cancel(run_id).state == "cancelled"

    assert not (project / "reports").exists()
    write_agent(project, "right")
    next_id = runs.start(project / "config.yaml")
    assert finish(runs, next_id).state == "finished"
    assert runs.cancel(next_id).state == "finished"


def test_ended_runs_release_their_pipe(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    runs = start_runs()
    first = runs.start(project / "config.yaml")
    runs._runs[first].process.wait(timeout=_DEADLINE)

    second = runs.start(project / "config.yaml")

    assert runs._runs[first].process.stdin.closed
    assert finish(runs, second).state == "finished"
    assert runs._runs[second].process.stdin.closed


def test_cancel_removes_a_report_that_was_being_saved(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    write_agent(project, "right", sleep=60)
    runs = start_runs(allow_agent_code=True)
    run_id = runs.start(project / "config.yaml")
    wait_until(lambda: runs.status(run_id).total == 3)
    report = project / "reports" / f"{run_id}.json"
    report.parent.mkdir()
    report.write_text('{"report_id": ', encoding="utf-8")

    assert runs.cancel(run_id).state == "cancelled"

    assert not report.exists()


def test_worker_refuses_a_config_outside_the_project(
    project: Path,
    start_runs: Callable[..., RunManager],
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    outside = tmp_path_factory.mktemp("outside") / "config.yaml"
    outside.write_text((project / "config.yaml").read_text("utf-8"), encoding="utf-8")
    runs = start_runs()

    status = finish(runs, runs.start(outside))

    assert status.state == "failed"
    assert "outside the project" in (status.error or "")


def test_unknown_run_is_refused(start_runs: Callable[..., RunManager]) -> None:
    with pytest.raises(MCPRequestError, match="Unknown run"):
        start_runs().status("nope")


def test_worker_stops_when_the_server_is_killed(project: Path) -> None:
    write_agent(project, "right")
    # Leaves proof that it is alive, from a thread that outlasts the server.
    beat = project / "beat"
    (project / "my_agent.py").write_text(
        f"import time\nwhile True:\n    open({str(beat)!r}, 'a').write('x')\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    server = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, os, time\n"
            "from pathlib import Path\n"
            "from openagent_eval.mcp.runs import RunManager\n"
            "from openagent_eval.mcp.models import ServerSettings\n"
            "p = Path(sys.argv[1])\n"
            "s = ServerSettings(project_dir=p, reports_dir=p, allow_agent_code=True)\n"
            "runs = RunManager(s)\n"
            "runs.start(p / 'config.yaml')\n"
            f"while not os.path.exists({str(beat)!r}): time.sleep(0.05)\n"
            "os._exit(1)\n",
            str(project),
        ]
    )
    try:
        assert server.wait(timeout=_DEADLINE) == 1
    finally:
        server.kill()

    def stopped() -> bool:
        size = beat.stat().st_size
        time.sleep(0.5)
        return beat.stat().st_size == size

    wait_until(stopped)
