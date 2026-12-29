"""Tests for deleting the server's temporary files."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING

import pytest

from openagent_eval.mcp.run_files import RunFolder

if TYPE_CHECKING:
    from pathlib import Path

_SERVE = """
import sys
from pathlib import Path
from openagent_eval.mcp.models import ServerSettings
from openagent_eval.mcp.server import serve
folder = Path(sys.argv[1])
serve(ServerSettings(project_dir=folder, reports_dir=folder))
"""


@pytest.fixture
def temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(folder))
    return folder


def make_old(folder: Path) -> None:
    hour_ago = time.time() - 3600
    os.utime(folder / "server.lock", (hour_ago, hour_ago))


def abandon(temp_dir: Path) -> Path:
    """A folder whose server was killed before it could clean up."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os\n"
            "from openagent_eval.mcp.run_files import RunFolder\n"
            "folder = RunFolder()\n"
            "(folder.path / 'worker.log').write_text('output')\n"
            "os._exit(1)\n",
        ],
        check=False,
        timeout=60,
    )
    (folder,) = temp_dir.iterdir()
    return folder


def test_remove_deletes_the_folder_and_can_be_repeated(temp_dir: Path) -> None:
    folder = RunFolder()
    folder.remove()
    folder.remove()

    assert not list(temp_dir.iterdir())


def test_next_server_deletes_an_abandoned_folder(temp_dir: Path) -> None:
    left = abandon(temp_dir)
    make_old(left)

    folder = RunFolder()

    assert list(temp_dir.iterdir()) == [folder.path]
    folder.remove()


def test_folder_of_a_running_server_is_kept(temp_dir: Path) -> None:
    running = RunFolder()
    make_old(running.path)

    RunFolder().remove()

    assert list(temp_dir.iterdir()) == [running.path]
    running.remove()


def test_new_and_unknown_folders_are_kept(temp_dir: Path) -> None:
    new = abandon(temp_dir)
    unknown = temp_dir / "oaeval-mcp-without-lock"
    unknown.mkdir()

    RunFolder().remove()

    assert set(temp_dir.iterdir()) == {new, unknown}


@pytest.mark.skipif(sys.platform == "win32", reason="Windows sends no signal")
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_stop_signal_deletes_the_folder(
    temp_dir: Path, tmp_path: Path, name: str
) -> None:
    import signal

    server = subprocess.Popen(
        [sys.executable, "-c", _SERVE, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        assert server.stdin is not None
        assert server.stdout is not None
        # An answer shows that the server is running, not still starting.
        server.stdin.write(b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n')
        server.stdin.flush()
        assert server.stdout.readline()
        assert list(temp_dir.iterdir())

        server.send_signal(getattr(signal, name))

        assert server.wait(timeout=30) == 128 + getattr(signal, name)
        assert not list(temp_dir.iterdir())
    finally:
        server.kill()
        server.communicate()
