"""Tests that run real evaluation processes with offline providers."""

from __future__ import annotations

import json
import os
import py_compile
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp.runs import RunManager
from openagent_eval.mcp.worker import EVENTS_FILE
from tests.unit.test_mcp.conftest import make_settings, write_agent, write_rag_config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from openagent_eval.mcp.models import RunStatus

_DEADLINE = 20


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


@pytest.mark.parametrize("fail", [False, True])
async def test_worker_closes_retriever(
    project: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    from unittest.mock import AsyncMock

    from openagent_eval.mcp import worker
    from openagent_eval.mcp.models import RunRequest
    from openagent_eval.providers.retrievers.mock import MockRetriever

    monkeypatch.setattr(worker, "_always_compile_user_code", lambda: None)
    close = AsyncMock()
    monkeypatch.setattr(MockRetriever, "close", close, raising=False)
    request = RunRequest(
        run_id="test",
        config_path=project / "config.yaml",
        reports_dir=project / "reports",
        settings=make_settings(project),
    )
    if fail:
        monkeypatch.setattr(
            "openagent_eval.core.engine.Engine.run",
            AsyncMock(side_effect=RuntimeError("run failed")),
        )
        with pytest.raises(RuntimeError, match="run failed"):
            await worker._evaluate(request, project)
    else:
        await worker._evaluate(request, project)
    close.assert_awaited_once_with()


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


def test_failed_run_names_the_invalid_dataset_item(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    items = [{"question": "q", "ground_truth": 5}, {"question": "r"}]
    (project / "data.json").write_text(json.dumps(items), encoding="utf-8")
    runs = start_runs()

    status = finish(runs, runs.start(project / "config.yaml"))

    assert status.state == "failed"
    error = status.error or ""
    assert error.startswith("DatasetValidationError: Failed to parse 1 item(s): Item 0")
    assert "ground_truth Input should be a valid string" in error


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

    assert not list((project / "reports").glob("*"))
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
    report.parent.mkdir(exist_ok=True)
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


def kill_server_when(project: Path, exists: Path) -> None:
    """Start a run in another server, and end that server once ``exists`` does."""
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
            "while not os.path.exists(sys.argv[2]): time.sleep(0.05)\n"
            "os._exit(1)\n",
            str(project),
            str(exists),
        ]
    )
    try:
        assert server.wait(timeout=_DEADLINE) == 1
    finally:
        server.kill()


def test_worker_stops_when_the_server_is_killed(project: Path) -> None:
    write_agent(project, "right")
    # Leaves proof that it is alive, from a thread that outlasts the server.
    beat = project / "beat"
    (project / "my_agent.py").write_text(
        f"import time\nwhile True:\n    open({str(beat)!r}, 'a').write('x')\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    kill_server_when(project, beat)

    wait_until(lambda: not keeps_growing(beat))


def score(project: Path, run_id: str) -> float:
    report = json.loads((project / "reports" / f"{run_id}.json").read_text("utf-8"))
    return float(report["summary"]["metrics_summary"]["exact_match"])


def add_to_agent(project: Path, code: str) -> None:
    """Write an agent that answers correctly, with ``code`` run on import."""
    write_agent(project, "right")
    path = project / "my_agent.py"
    path.write_text(code + "\n" + path.read_text("utf-8"), encoding="utf-8")


def keeps_growing(path: Path) -> bool:
    size = path.stat().st_size
    time.sleep(0.5)
    return path.stat().st_size != size


def test_finished_report_is_kept_when_the_run_files_disappear(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    runs = start_runs()
    first = runs.start(project / "config.yaml")
    assert finish(runs, first).state == "finished"
    shutil.rmtree(runs._runs[first].folder)

    second = runs.start(project / "config.yaml")
    assert finish(runs, second).state == "finished"
    assert runs.status(first).state == "finished"
    runs.close()
    runs.close()

    assert (project / "reports" / f"{first}.json").is_file()
    assert (project / "reports" / f"{second}.json").is_file()


def test_run_finishes_while_user_code_has_a_thread_open(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    add_to_agent(
        project,
        "import threading, time\n"
        f"threading.Thread(target=time.sleep, args=({_DEADLINE * 2},)).start()",
    )
    runs = start_runs(allow_agent_code=True)
    run_id = runs.start(project / "config.yaml")

    assert finish(runs, run_id).state == "finished"

    assert runs._runs[run_id].process.poll() is not None
    assert score(project, run_id) == 1.0


def test_new_run_can_start_when_nobody_checked_the_last_one(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    add_to_agent(
        project,
        "import threading, time\n"
        f"threading.Thread(target=time.sleep, args=({_DEADLINE * 2},)).start()",
    )
    runs = start_runs(allow_agent_code=True)
    first = runs.start(project / "config.yaml")
    wait_until((project / "reports" / f"{first}.json").is_file)
    wait_until(
        lambda: "finished" in (runs._runs[first].folder / EVENTS_FILE).read_text()
    )

    second = runs.start(project / "config.yaml")

    assert finish(runs, second).state == "finished"
    assert runs.status(first).state == "finished"


def test_log_has_what_was_printed_before_a_sudden_exit(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    add_to_agent(project, "import os\nprint('last words')\nos._exit(7)")
    runs = start_runs(allow_agent_code=True)

    status = finish(runs, runs.start(project / "config.yaml"))

    assert "last words" in (status.log_tail or "")


def test_log_ends_with_the_traceback(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    add_to_agent(project, "print('debug ' * 1000)\nimport nope_xyz")
    runs = start_runs(allow_agent_code=True)

    status = finish(runs, runs.start(project / "config.yaml"))

    assert "nope_xyz" in (status.log_tail or "")


def test_user_code_keeps_the_systems_file_encoding(
    project: Path,
    start_runs: Callable[..., RunManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    show = "import sys; print(sys.flags.utf8_mode, end='')"
    expected = subprocess.check_output([sys.executable, "-c", show], text=True)
    add_to_agent(
        project,
        "import sys\nprint('caf\\xe9')\n"
        "open('mode', 'w').write(str(sys.flags.utf8_mode))",
    )
    runs = start_runs(allow_agent_code=True)

    assert finish(runs, runs.start(project / "config.yaml")).state == "finished"

    assert (project / "mode").read_text() == expected


def test_run_ignores_code_compiled_by_another_tool(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    same_time = (1_700_000_000, 1_700_000_000)
    agent = project / "my_agent.py"
    write_agent(project, "wrong")
    os.utime(agent, same_time)
    compiled = Path(py_compile.compile(str(agent)))
    before = compiled.read_bytes()
    write_agent(project, "right")
    os.utime(agent, same_time)
    runs = start_runs(allow_agent_code=True)

    run_id = runs.start(project / "config.yaml")

    assert finish(runs, run_id).state == "finished"
    assert score(project, run_id) == 1.0
    assert compiled.read_bytes() == before


def test_error_text_can_always_be_sent(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    add_to_agent(project, "raise ValueError('bad \\udce9 name')")
    runs = start_runs(allow_agent_code=True)

    status = finish(runs, runs.start(project / "config.yaml"))

    assert status.state == "failed"
    assert "bad ? name" in (status.error or "")
    status.model_dump_json()


def add_child_process(project: Path) -> Path:
    """Make the agent start a process that writes to the returned file."""
    beat = project / "child_beat"
    child = (
        "import time\n"
        f"while True: open({str(beat)!r}, 'a').write('x'); time.sleep(0.05)"
    )
    add_to_agent(
        project,
        f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {child!r}])"
        f"\ntime.sleep({_DEADLINE * 2})",
    )
    return beat


def test_cancel_stops_processes_started_by_user_code(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    beat = add_child_process(project)
    runs = start_runs(allow_agent_code=True)
    run_id = runs.start(project / "config.yaml")
    wait_until(beat.exists)

    runs.cancel(run_id)

    wait_until(lambda: not keeps_growing(beat))


def test_processes_started_by_user_code_stop_with_a_killed_server(
    project: Path,
) -> None:
    beat = add_child_process(project)
    kill_server_when(project, beat)

    wait_until(lambda: not keeps_growing(beat))


def test_unusable_reports_folder_stops_the_run_before_any_item(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    (project / "file").write_text("", encoding="utf-8")
    runs = start_runs(reports_dir=project / "file")

    status = finish(runs, runs.start(project / "config.yaml"))

    assert (status.state, status.done) == ("failed", 0)
    assert "Reports can't be saved" in (status.error or "")


def test_unavailable_retriever_stops_the_run_before_any_item(
    project: Path, start_runs: Callable[..., RunManager]
) -> None:
    path = project / "config.yaml"
    text = path.read_text("utf-8").replace(
        "{provider: mock}\nmetrics",
        "{provider: http, settings: {}}\nmetrics",
    )
    path.write_text(text, encoding="utf-8")
    runs = start_runs()

    status = finish(runs, runs.start(path))

    assert (status.state, status.done) == ("failed", 0)
    assert "retriever" in (status.error or "")
