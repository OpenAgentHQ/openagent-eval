"""The server's temporary folder, and cleanup of those that were left behind."""

from __future__ import annotations

import contextlib
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import IO

_PREFIX = "oaeval-mcp-"
_LOCK_FILE = "server.lock"
# A server that has just created its folder may not have locked it yet.
_NEW_SECONDS = 60


class RunFolder:
    """A temporary folder that stays locked for as long as its server runs.

    The system releases the lock when the server ends, even if it was killed, so
    the next server can tell which folders are no longer used.
    """

    def __init__(self) -> None:
        _remove_abandoned(Path(tempfile.gettempdir()))
        self.path = Path(tempfile.mkdtemp(prefix=_PREFIX))
        self._lock = (self.path / _LOCK_FILE).open("wb")
        _try_lock(self._lock)

    def remove(self) -> None:
        """Delete the folder. Safe to repeat."""
        # Windows can't delete an open file.
        self._lock.close()
        shutil.rmtree(self.path, ignore_errors=True)


def _remove_abandoned(parent: Path) -> None:
    for folder in parent.glob(f"{_PREFIX}*"):
        # Another user's folder can't be opened, and another server may be
        # deleting the same one.
        with contextlib.suppress(OSError):
            if folder.is_symlink():
                continue
            lock_path = folder / _LOCK_FILE
            if time.time() - lock_path.stat().st_mtime < _NEW_SECONDS:
                continue
            with lock_path.open("r+b") as lock:
                abandoned = _try_lock(lock)
            if abandoned:
                shutil.rmtree(folder, ignore_errors=True)


def _try_lock(file: IO[bytes]) -> bool:
    """Lock a file until it is closed. Returns False if it is already locked."""
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True
