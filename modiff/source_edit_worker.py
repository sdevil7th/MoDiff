"""Stop media processing owned by a source editor when its HTTP client leaves."""

import asyncio
from contextvars import ContextVar
import subprocess
import threading
import time


class SourceEditCancelled(Exception):
    pass


_stop = ContextVar("source_editor_stop", default=None)


def check_source_edit():
    stop = _stop.get()
    if stop is not None and stop.is_set():
        raise SourceEditCancelled()


async def run_source_edit(request, function, *args):
    def disconnected():
        transport = request.transport
        return transport is None or transport.is_closing()

    if disconnected():
        raise SourceEditCancelled()
    stop = threading.Event()

    def render():
        token = _stop.set(stop)
        try:
            check_source_edit()
            return function(*args)
        finally:
            _stop.reset(token)

    worker = asyncio.create_task(asyncio.to_thread(render))
    try:
        while not worker.done():
            await asyncio.wait({worker}, timeout=0.1)
            if disconnected():
                stop.set()
        return worker.result()
    finally:
        stop.set()
        # Hold the shared render slot until this worker has cleaned up.
        if not worker.done():
            await asyncio.gather(worker, return_exceptions=True)


def run_source_codec(command, *, timeout):
    check_source_edit()
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ) as child:
        try:
            while True:
                check_source_edit()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    return child.wait(timeout=min(remaining, 0.1))
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
