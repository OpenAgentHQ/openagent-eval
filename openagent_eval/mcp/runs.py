"""Start, follow and stop evaluation processes."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp.models import RunRequest, RunStatus
from openagent_eval.mcp.run_files import RunFolder
from openagent_eval.mcp.worker import EVENTS_FILE, LOG_FILE, REQUEST_FILE

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.mcp.models import ServerSettings

_LOG_TAIL_CHARS = 2000
_STOP_SECONDS = 10


@dataclass
class _Run:
    process: subprocess.Popen[bytes]
    folder: Path
    cancelled: bool = False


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
                if run.process.poll() is None:
                    raise MCPRequestError(
                        f"Run {run_id} is still going. Wait for it with get_run, "
                        "or stop it with cancel_run."
                    )
                self._settle(run_id, run)
            run_id = str(uuid.uuid4())
            request = RunRequest(
                run_id=run_id,
                config_path=config_path,
                limit=limit,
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
        # Check the process first: events written before it ended are then visible.
        exit_code = run.process.poll()
        progress = _progress(run)
        done, total = progress.get("done", 0), progress.get("total")
        state = progress.get("state")
        if exit_code is None:
            return RunStatus(run_id=run_id, state="running", done=done, total=total)
        self._settle(run_id, run)
        if state == "finished":
            return RunStatus(run_id=run_id, state="finished", done=done, total=total)
        if run.cancelled:
            return RunStatus(run_id=run_id, state="cancelled", done=done, total=total)
        return RunStatus(
            run_id=run_id,
            state="failed",
            done=done,
            total=total,
            error=progress.get("error")
            or f"The evaluation process stopped unexpectedly (exit code {exit_code})",
            log_tail=_tail(run.folder / LOG_FILE),
        )

    def cancel(self, run_id: str) -> RunStatus:
        """Stop a run. A run that has already ended keeps its state."""
        run = self._get(run_id)
        if run.process.poll() is None:
            run.cancelled = True
            _stop(run.process)
        return self.status(run_id)

    def close(self) -> None:
        """Stop any running evaluation and delete the run files."""
        with self._lock:
            for run_id, run in self._runs.items():
                _stop(run.process)
                self._settle(run_id, run)
            self._folder.remove()

    def _settle(self, run_id: str, run: _Run) -> None:
        """Clean up after a process that has ended. Safe to repeat."""
        if run.process.stdin is not None:
            run.process.stdin.close()
        if _progress(run).get("state") != "finished":
            # The run may have been stopped while, or just after, saving it.
            with contextlib.suppress(OSError):
                (self._settings.reports_dir / f"{run_id}.json").unlink()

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
                [sys.executable, "-P", "-m", "openagent_eval.mcp.worker", str(folder)],
                cwd=self._settings.project_dir,
                env={**os.environ, "PYTHONUTF8": "1"},
                # Closes when this process ends, which tells the worker to stop.
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return _Run(process=process, folder=folder)


def _stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=_STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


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
