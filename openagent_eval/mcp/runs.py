"""Start, follow and stop evaluation processes."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp.limits import reports_folder
from openagent_eval.mcp.models import RunRequest, RunStatus
from openagent_eval.mcp.processes import stop_tree
from openagent_eval.mcp.run_files import RunFolder
from openagent_eval.mcp.saved import sendable_text
from openagent_eval.mcp.worker import EVENTS_FILE, LOG_FILE, REQUEST_FILE

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.mcp.models import ServerSettings

_LOG_TAIL_CHARS = 2000
# User code may leave a thread open, which would keep a finished process going.
_EXIT_SECONDS = 3


@dataclass
class _Run:
    process: subprocess.Popen[bytes]
    folder: Path
    report: Path
    cancelled: bool = False
    done_at: float | None = None
    """When the worker was first seen to have reported its result."""
    final: RunStatus | None = None
    """How the run ended. Kept, because its files can disappear."""


class RunManager:
    """Runs one evaluation at a time, each in its own process."""

    def __init__(self, settings: ServerSettings) -> None:
        self._settings = settings
        self._folder = RunFolder()
        self._runs: dict[str, _Run] = {}
        # Reentrant, because a stop signal can call close() while it is running.
        self._lock = threading.RLock()

    def start(self, config_path: Path, limit: int | None = None) -> str:
        """Start an evaluation and return its run ID, also used as the report ID.

        Raises:
            MCPRequestError: If another evaluation is still running.
        """
        with self._lock:
            for run_id, run in self._runs.items():
                if self._update(run_id, run) is None and run.done_at is not None:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        run.process.wait(timeout=_EXIT_SECONDS)
                    self._update(run_id, run)
                if run.final is None:
                    raise MCPRequestError(
                        f"Run {run_id} is still going. Wait for it with get_run, "
                        "or stop it with cancel_run."
                    )
            run_id = str(uuid.uuid4())
            request = RunRequest(
                run_id=run_id,
                config_path=config_path,
                limit=limit,
                reports_dir=reports_folder(self._settings),
                settings=self._settings,
            )
            self._runs[run_id] = self._launch(request)
            return run_id

    def status(self, run_id: str) -> RunStatus:
        """Return a run's state, without its report.

        Raises:
            MCPRequestError: If this server didn't start the run.
        """
        run = self._get(run_id)
        with self._lock:
            final = self._update(run_id, run)
        if final is not None:
            return final.model_copy()
        progress = _progress(run)
        return RunStatus(
            run_id=run_id,
            state="running",
            done=progress.get("done", 0),
            total=progress.get("total"),
        )

    def cancel(self, run_id: str) -> RunStatus:
        """Stop a run. A run that has already ended keeps its state."""
        run = self._get(run_id)
        if self.status(run_id).state == "running":
            run.cancelled = True
            stop_tree(run.process)
        return self.status(run_id)

    def close(self) -> None:
        """Stop any running evaluation and delete the run files. Safe to repeat."""
        with self._lock:
            for run_id, run in self._runs.items():
                if run.final is None:
                    stop_tree(run.process)
                    self._update(run_id, run)
            self._folder.remove()

    def _update(self, run_id: str, run: _Run) -> RunStatus | None:
        """Return how a run ended, or None while it is still going."""
        if run.final is not None:
            return run.final
        # Check the process first: events written before it ended are then visible.
        exit_code = run.process.poll()
        progress = _progress(run)
        if exit_code is None:
            if "state" not in progress:
                return None
            run.done_at = run.done_at or time.monotonic()
            if time.monotonic() - run.done_at < _EXIT_SECONDS:
                return None
        stop_tree(run.process)
        if run.process.stdin is not None:
            run.process.stdin.close()
        run.final = _describe_end(run_id, run, progress, exit_code)
        if run.final.state != "finished":
            # The run may have been stopped while, or just after, saving it.
            with contextlib.suppress(OSError):
                run.report.unlink()
        return run.final

    def report_dir(self, run_id: str) -> Path:
        """Where a run saves its report, even if the config has changed since."""
        return self._get(run_id).report.parent

    def _get(self, run_id: str) -> _Run:
        run = self._runs.get(run_id)
        if run is None:
            raise MCPRequestError(
                f"Unknown run {run_id!r}. Runs are forgotten when the server "
                "stops; finished ones are in list_reports."
            )
        return run

    def _launch(self, request: RunRequest) -> _Run:
        folder = self._folder.path / request.run_id
        folder.mkdir()
        (folder / REQUEST_FILE).write_text(request.model_dump_json(), encoding="utf-8")
        with (folder / LOG_FILE).open("wb") as log:
            process = subprocess.Popen(
                # -P keeps the project folder off the import path, as for
                # `oaeval run`, so a folder like ./datasets can't hide a package.
                # -u keeps its output in order, and complete if it stops suddenly.
                [
                    sys.executable,
                    "-P",
                    "-u",
                    "-m",
                    "openagent_eval.mcp.worker",
                    str(folder),
                ],
                cwd=self._settings.project_dir,
                # Closes when this process ends, which tells the worker to stop.
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                # Lets stop_tree() find what the worker started.
                start_new_session=True,
            )
        report = request.reports_dir / f"{request.run_id}.json"
        return _Run(process=process, folder=folder, report=report)


def _describe_end(
    run_id: str, run: _Run, progress: dict[str, Any], exit_code: int | None
) -> RunStatus:
    status = RunStatus(
        run_id=run_id,
        state="finished",
        done=progress.get("done", 0),
        total=progress.get("total"),
    )
    if progress.get("state") == "finished":
        return status
    if run.cancelled:
        status.state = "cancelled"
        return status
    status.state = "failed"
    status.error = sendable_text(
        progress.get("error")
        or f"The evaluation process stopped unexpectedly (exit code {exit_code})"
    )
    status.log_tail = _tail(run.folder / LOG_FILE)
    return status


def _progress(run: _Run) -> dict[str, Any]:
    """The latest value of each field the worker has reported."""
    progress: dict[str, Any] = {}
    for event in _read_events(run.folder / EVENTS_FILE):
        progress.update(event)
    return progress


def _read_events(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except FileNotFoundError:
        return []
    # The last line may still be being written.
    return [json.loads(line) for line in lines if line.endswith("\n")]


def _tail(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")[-_LOG_TAIL_CHARS:]
