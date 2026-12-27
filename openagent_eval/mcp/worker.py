"""Run one evaluation in its own process.

Started by ``runs.py`` as ``python -P -m openagent_eval.mcp.worker RUN_DIR``. A new
process per run means edited user code is always loaded again, and nothing the
evaluation prints can reach the server's protocol stream.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from openagent_eval.exceptions import OpenAgentEvalError
from openagent_eval.exceptions.mcp import RunRefusedError
from openagent_eval.mcp.limits import load_run_config, refusals, resolve_config_path
from openagent_eval.mcp.models import RunRequest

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
        os._exit(1)

    threading.Thread(target=wait, daemon=True).start()


async def _evaluate(request: RunRequest, run_dir: Path) -> None:
    # Imported here so a failure is reported as an event, not a lost traceback.
    from openagent_eval.core.engine import Engine
    from openagent_eval.datasets.factory import load_dataset
    from openagent_eval.reports.manager import ReportManager

    # Two quick edits can leave a file with the same size and time (to the second),
    # and Python would then reuse the code compiled for an earlier run. Set after
    # the imports above, so those are still cached.
    sys.dont_write_bytecode = True

    # Checked again in case the path now leads somewhere else.
    path = resolve_config_path(str(request.config_path), request.settings.project_dir)
    config = load_run_config(path, request.limit)
    # Before loading a dataset, which may be a large download.
    _refuse(refusals(config, None, request.settings))
    items = load_dataset(config.dataset)
    _refuse(refusals(config, len(items), request.settings))

    _write_event(run_dir, done=0, total=len(items))
    report = await Engine(config).run(
        items,
        on_item_done=lambda done, total: _write_event(run_dir, done=done, total=total),
    )
    ReportManager().save_report(report, request.settings.reports_dir, request.run_id)


def _refuse(reasons: list[str]) -> None:
    if reasons:
        raise RunRefusedError(" ".join(reasons))


def _write_event(run_dir: Path, **event: Any) -> None:
    with (run_dir / EVENTS_FILE).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def main(run_dir: Path) -> int:
    """Run the evaluation described in ``run_dir`` and record how it ended."""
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
