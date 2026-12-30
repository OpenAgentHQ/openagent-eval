"""Run one evaluation in its own process.

Started by ``runs.py`` as ``python -P -m openagent_eval.mcp.worker RUN_DIR``. A new
process per run means edited user code is always loaded again, and nothing the
evaluation prints can reach the server's protocol stream.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import site
import sys
import tempfile
import threading
import traceback
from contextlib import aclosing
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

from openagent_eval.config.validator import uses_retriever
from openagent_eval.exceptions import OpenAgentEvalError
from openagent_eval.exceptions.mcp import RunRefusedError
from openagent_eval.mcp.limits import load_run_config, refusals, resolve_config_path
from openagent_eval.mcp.models import RunRequest
from openagent_eval.mcp.processes import end_this_tree, tie_children_to_this_process

REQUEST_FILE = "request.json"
EVENTS_FILE = "events.jsonl"
LOG_FILE = "worker.log"


def _stop_with_server() -> None:
    """Exit when the server does, even if it was killed.

    The server holds the other end of stdin, so reading it ends when the
    server is gone. Stdin itself is replaced, because on Windows a pending read
    can block libraries that inspect it.
    """
    server = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)

    def wait() -> None:
        while os.read(server, 1024):
            pass
        end_this_tree()

    threading.Thread(target=wait, daemon=True).start()


def _write_log_as_utf8() -> None:
    """Let the server read this process's output, whatever the system encoding.

    PYTHONUTF8 would do the same, but also change how user code opens files, and
    so its scores.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def _always_compile_user_code() -> None:
    """Ignore the compiled files that Python keeps for user code.

    Two quick edits can leave a file with the same size and time (to the second),
    and Python would then run the code compiled before the last edit. Installed
    packages keep their compiled files, as they are slow to compile.
    """
    installed = tuple(
        os.path.normcase(os.path.join(os.path.realpath(folder), ""))
        for folder in (sys.prefix, sys.base_prefix, site.getusersitepackages())
    )
    path_stats = SourceFileLoader.path_stats

    def only_installed(self: SourceFileLoader, path: str) -> Any:
        if not os.path.normcase(os.path.realpath(path)).startswith(installed):
            # Tells the import system that there is no compiled file to use or write.
            raise OSError(f"{path} is always compiled")
        return path_stats(self, path)

    SourceFileLoader.path_stats = only_installed  # type: ignore[method-assign]


async def _evaluate(request: RunRequest, run_dir: Path) -> None:
    # Imported here so a failure is reported as an event, not a lost traceback.
    from openagent_eval.core.engine import Engine
    from openagent_eval.datasets.factory import load_dataset
    from openagent_eval.reports.manager import ReportManager

    _always_compile_user_code()

    # Checked again in case the path now leads somewhere else.
    path = resolve_config_path(str(request.config_path), request.settings.project_dir)
    config = load_run_config(path, request.limit)
    # Before loading a dataset, which may be a large download.
    _refuse(refusals(config, None, request.settings))
    items = load_dataset(config.dataset)
    _refuse(refusals(config, len(items), request.settings))

    # A run that can't be saved, or measured, shouldn't cost anything.
    _check_can_save(request.reports_dir)
    async with aclosing(await Engine.create(config)) as engine:
        if engine.retriever_error and uses_retriever(config):
            raise RunRefusedError(
                f"The retriever isn't available: {engine.retriever_error}"
            )

        _write_event(run_dir, done=0, total=len(items))
        report = await engine.run(
            items,
            on_item_done=lambda done, total: _write_event(
                run_dir, done=done, total=total
            ),
        )
    ReportManager().save_report(report, request.reports_dir, request.run_id)


def _check_can_save(folder: Path) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as e:
        raise RunRefusedError(f"Reports can't be saved in {folder}: {e}") from e


def _refuse(reasons: list[str]) -> None:
    if reasons:
        raise RunRefusedError(" ".join(reasons))


def _write_event(run_dir: Path, **event: Any) -> None:
    with (run_dir / EVENTS_FILE).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def main(run_dir: Path) -> int:
    """Run the evaluation described in ``run_dir`` and record how it ended."""
    _write_log_as_utf8()
    tie_children_to_this_process()
    _stop_with_server()
    request = RunRequest.model_validate_json(
        (run_dir / REQUEST_FILE).read_text(encoding="utf-8")
    )
    try:
        asyncio.run(_evaluate(request, run_dir))
    except Exception as e:
        traceback.print_exc()
        message = e.message if isinstance(e, OpenAgentEvalError) else str(e)
        _write_event(run_dir, state="failed", error=f"{type(e).__name__}: {message}")
        return 1
    _write_event(run_dir, state="finished")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
