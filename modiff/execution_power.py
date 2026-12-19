"""Best-effort, worker-bound idle sleep prevention during graph execution."""

from contextlib import contextmanager
import logging
import os
import subprocess
import sys


logger = logging.getLogger("modiff")


def _windows_state():
    import ctypes

    set_state = ctypes.WinDLL("kernel32").SetThreadExecutionState
    set_state.argtypes = [ctypes.c_uint]
    set_state.restype = ctypes.c_uint
    return set_state


def _stop_helper(process):
    try:
        if process.stdin is not None:
            process.stdin.close()
        elif process.poll() is None:
            process.terminate()
    finally:
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=0.5)


def _request():
    if sys.platform == "win32":
        # SetThreadExecutionState is thread-scoped. Restore the previous flags
        # on this same model executor thread before accepting another task.
        continuous, system_required = 0x80000000, 0x00000001
        set_state = _windows_state()
        previous = set_state(continuous | system_required)
        if not previous:
            raise OSError("Windows declined the system power request")

        def restore():
            if not set_state(continuous | previous):
                # Clear our request if Windows refused the original flags.
                if not previous & system_required:
                    set_state(continuous)
                raise OSError("Windows declined the previous thread power state")

        return restore

    if sys.platform == "darwin":
        # -s protects unattended work on AC power. -i covers user idle sleep.
        # -w also releases the assertion after a forced worker replacement.
        command = ["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())]
        stdin = subprocess.DEVNULL
    elif sys.platform.startswith("linux"):
        # Inhibit logind idle handling only. EOF releases the lock even when
        # the supervisor forcibly kills the worker during a blocked model call.
        command = ["/usr/bin/systemd-inhibit", "--what=idle", "--mode=block",
                   "--who=MoDiff", "--why=Running a workflow", "/usr/bin/cat"]
        stdin = subprocess.PIPE
    else:
        return None
    process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"})
    return lambda: _stop_helper(process)


@contextmanager
def prevent_idle_sleep():
    """Never modify persistent power settings or make a missing helper fatal."""
    release = None
    if os.environ.get("MODIFF_ALLOW_IDLE_SLEEP") != "1":
        try:
            release = _request()
        except (OSError, AttributeError) as exc:
            logger.debug("Could not inhibit idle sleep: %s", exc)
    try:
        yield
    finally:
        if release is not None:
            try:
                release()
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.warning("Could not release the workflow power request: %s", exc)
