"""Stop an evaluation process together with every process it started."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys

_STOP_SECONDS = 10


def stop_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop a worker and the processes it started. Safe to repeat.

    The worker must have been started with ``start_new_session=True``, which has
    no effect on Windows. There, ``tie_children_to_this_process`` does the rest.
    """
    if process.poll() is None:
        _ask_to_stop(process)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=_STOP_SECONDS)
    if sys.platform != "win32":
        # The group is gone if nothing was left, and macOS refuses to signal
        # one whose processes have all ended.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    if process.poll() is None:
        process.kill()
        process.wait()


def _ask_to_stop(process: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        process.terminate()
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGTERM)


def tie_children_to_this_process() -> None:
    """On Windows, end the processes this one starts when it ends itself.

    Puts this process in a job that Windows closes, with everything in it, once
    the process is gone. Other systems use a process group instead.
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kill_on_job_close, extended_limit_information = 0x2000, 9
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = kill_on_job_close
        # The handle is never closed, so the job lasts as long as this process.
        job = wintypes.HANDLE(kernel32.CreateJobObjectW(None, None))
        done = kernel32.SetInformationJobObject(
            job, extended_limit_information, ctypes.byref(limits), ctypes.sizeof(limits)
        ) and kernel32.AssignProcessToJobObject(
            job, wintypes.HANDLE(kernel32.GetCurrentProcess())
        )
        if not done:
            error = ctypes.WinError(ctypes.get_last_error())
            print(f"Processes started by this run may outlive it: {error}")


def end_this_tree() -> None:
    """End this process, and those it started, without any cleanup."""
    if sys.platform != "win32" and os.getpgrp() == os.getpid():
        os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(1)
