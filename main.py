# Derived from cubiq/Mellon@5fd242921d13bff9fb03f4de405fdd39c2335e1f; modified by MoDiff.

import os
import sys
from pathlib import Path

from modiff.runtime_environment import (
    configure_allocator,
    configure_launch_profile,
    configure_model_loading,
    prepare_worker_environment,
)

if __name__ == "__main__" and "--worker" in sys.argv:
    prepare_worker_environment(project=Path(__file__).resolve().parent)

configure_allocator()
# Diffusers captures its loader flag during import. Apply both official loader
# defaults before configuration or worker node imports; operator choices win.
configure_model_loading()
# The Hub SDK can fetch its telemetry registry while building headers even for
# a cache-only lookup. Apply its opt-out before import, honoring operator settings.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Bind source provenance before the replaceable worker imports any executable
# backend or node module. The same cached claim is emitted with runtime and
# completion receipts; the supervisor process deliberately does not attest.
if "--worker" in sys.argv:
    from modiff.backend_source_identity import capture_process_backend_source_identity

    capture_process_backend_source_identity()

from modiff.config import CONFIG, ColorCodes

# Keep every Hugging Face consumer on the cache selected in MoDiff's settings.
# Download/install helpers already receive this path explicitly, but Diffusers
# and Modular Diffusers resolve repository components through huggingface_hub
# directly. Without the process-level setting, a model installed by the app on
# another drive can be downloaded again into the user's default C: cache.
if CONFIG.hf.get("cache_dir"):
    os.environ["HF_HUB_CACHE"] = str(CONFIG.hf["cache_dir"])

import logging
import asyncio
import signal
import subprocess
import threading
import time

logger = logging.getLogger('modiff')

SUPERVISED_RESTART_EXIT_CODE = 75
MAX_RAPID_WORKER_FAILURES = 5
STABLE_WORKER_SECONDS = 60.0


def handle_loop_exception(loop, context):
    exception = context.get("exception")
    handle_text = repr(context.get("handle", ""))
    message = str(context.get("message", ""))
    is_windows_disconnect = (
        sys.platform.startswith("win")
        and isinstance(exception, ConnectionResetError)
        and getattr(exception, "winerror", None) == 10054
        and ("_ProactorBasePipeTransport" in handle_text or "_call_connection_lost" in handle_text or "_call_connection_lost" in message)
    )

    if is_windows_disconnect:
        logger.debug(f"Ignoring Windows client disconnect during connection teardown: {exception}")
        return

    loop.default_exception_handler(context)


async def worker_main():
    # Import heavyweight model/runtime modules only inside the replaceable
    # worker. The small parent supervisor must never own accelerator state.
    from modiff.optimization_packages import activate_runtime_overlay

    # Plain-path activation is stdlib-only and fresh-validates the sealed
    # overlay before any worker import can transitively load Torch/Diffusers.
    activate_runtime_overlay()
    from modiff.server import server

    await server.run()
    try:
        await asyncio.Future()
    except asyncio.CancelledError:
        logger.info("Shutdown initiated. Waiting for server to cleanup...")
    finally:
        logger.info("If there are any outstanding tasks, this might take a few seconds.")
        await server.cleanup()


def run_worker():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.set_exception_handler(handle_loop_exception)

    logger.info(f"""{ColorCodes.BLUE}
╭──────────────────────╮
│  Welcome to MoDiff!  │
╰──────────────────────╯
Speak Friend and Enter: {CONFIG.server['scheme']}://{CONFIG.server['ip']}:{CONFIG.server['port']}""")

    main_task = loop.create_task(worker_main())

    def request_shutdown():
        # The terminal and the supervisor can both signal this worker. A second
        # cancellation would interrupt the cleanup started by the first one.
        if not main_task.cancelling():
            main_task.cancel()

    previous_interrupt = None
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, request_shutdown)
    except NotImplementedError:
        # The Windows Proactor loop has no add_signal_handler. Raising the
        # default KeyboardInterrupt here would close the loop during cleanup.
        previous_interrupt = signal.signal(
            signal.SIGINT, lambda *_: loop.call_soon_threadsafe(request_shutdown)
        )

    try:
        loop.run_until_complete(main_task)
    finally:
        if previous_interrupt is not None:
            signal.signal(signal.SIGINT, previous_interrupt)
        loop.close()
        logger.info(f"{ColorCodes.BLUE}Namárië!")


def worker_process_command(worker_env):
    """Launch the process that owns execution, retaining the managed venv."""
    configure_launch_profile(worker_env, venv=Path(sys.prefix), project=Path(__file__).resolve().parent)
    executable = sys.executable
    if sys.platform == "win32" and sys.prefix != sys.base_prefix:
        # Windows venv python.exe is a redirector: Popen otherwise owns its
        # launcher PID, not the child that writes queue state and holds models.
        # Use CPython's own venv-launcher handoff to start that child directly.
        executable = getattr(sys, "_base_executable", None)
        if not executable:
            raise RuntimeError("The Windows virtual environment has no base Python executable.")
        worker_env["__PYVENV_LAUNCHER__"] = sys.executable
    # -B is an interpreter flag, not an environment setting inherited by Popen.
    # Preserve it for source evaluation and other immutable package runtimes.
    flags = ["-B"] if sys.dont_write_bytecode else []
    return [executable, *flags, os.path.abspath(__file__), "--worker"]


def wait_for_worker(worker):
    if sys.platform != "win32":
        return worker.wait()
    # A Windows infinite process wait defers Python signal handlers until the
    # child exits. A bounded wait lets a second Ctrl+C stop a stuck worker.
    while True:
        try:
            return worker.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            continue


def run_supervisor():
    from modiff.supervisor_control import SupervisorController, SupervisorControlServer

    worker = None
    shutting_down = False
    interrupt_seen = False
    shutdown_event = threading.Event()
    rapid_failures = 0
    control_port = int(os.environ.get("MODIFF_SUPERVISOR_CONTROL_PORT", str(int(CONFIG.server["port"]) + 1)))
    requested_control_host = str(os.environ.get("MODIFF_SUPERVISOR_CONTROL_HOST", "127.0.0.1"))
    if requested_control_host not in {"127.0.0.1", "localhost"}:
        logger.warning(
            "Ignoring non-loopback supervisor control host %s; privileged control is local-only.",
            requested_control_host,
        )
    control_host = "127.0.0.1"
    queue_state_path = Path(CONFIG.paths["data"]) / "runtime" / "supervisor-queue.json"
    controller = SupervisorController(queue_state_path)
    # Bind the singleton control port before touching persisted state. A
    # mistakenly launched second supervisor must fail without rewriting the
    # live supervisor's active queue.
    control_server = SupervisorControlServer(controller, control_host, control_port)
    # A prior supervisor may itself have been terminated after a native model
    # runtime crash. Recover that worker's last durable queue snapshot before
    # advertising or starting any new work.
    if controller.reconcile_interrupted_worker():
        logger.warning("Recovered tasks left behind by a previously interrupted backend worker.")
    control_server.start()
    logger.info(
        "Supervisor control plane listening at http://%s:%s",
        control_host,
        control_port,
    )

    def forward_signal(signum, _frame):
        nonlocal shutting_down, interrupt_seen
        if signum == signal.SIGINT:
            # Only the supervisor can distinguish a second terminal interrupt
            # from the first signal also delivered to the foreground worker.
            if interrupt_seen:
                if worker is not None:
                    worker.kill()  # Popen skips an already-exited child.
                return
            interrupt_seen = True
        shutting_down = True
        shutdown_event.set()
        controller.set_shutting_down()
        if signum == signal.SIGINT and sys.platform == "win32":
            # This child inherits our console and already receives its Ctrl+C.
            # Windows Popen cannot send SIGINT to an individual process.
            return
        if worker is not None and worker.poll() is None:
            worker.send_signal(signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, forward_signal)

    try:
        while True:
            worker_env = os.environ.copy()
            worker_env["MODIFF_WORKER_SUPERVISED"] = "1"
            worker_env["MODIFF_SUPERVISOR_QUEUE_STATE"] = str(queue_state_path)
            # Advertise the listener actually bound by this supervisor. Port
            # overrides (including an ephemeral port in tests) must not make
            # the browser guess the backend port plus one.
            worker_env["MODIFF_SUPERVISOR_CONTROL_ADDRESS"] = (
                f"http://127.0.0.1:{control_server.server.server_address[1]}"
            )
            worker_started_at = time.monotonic()
            worker = subprocess.Popen(worker_process_command(worker_env), env=worker_env)
            controller.set_worker(worker)
            return_code = wait_for_worker(worker)
            restart_requested = controller.consume_restart_request()
            worker_pid = worker.pid
            controller.set_worker(None)
            if shutting_down:
                return return_code
            if return_code == SUPERVISED_RESTART_EXIT_CODE or restart_requested:
                logger.warning("Replacing the backend worker after a forced run cancellation.")
                continue
            if return_code != 0:
                controller.reconcile_interrupted_worker(
                    worker_pid=worker_pid,
                    return_code=return_code,
                )
                if time.monotonic() - worker_started_at >= STABLE_WORKER_SECONDS:
                    rapid_failures = 0
                rapid_failures += 1
                if rapid_failures >= MAX_RAPID_WORKER_FAILURES:
                    logger.error(
                        "Backend worker failed %s times without a stable run; automatic replacement stopped. "
                        "Review the worker error and available memory before restarting MoDiff.", rapid_failures,
                    )
                    return return_code
                delay = min(2 ** (rapid_failures - 1), 16)
                logger.error(
                    "Backend worker %s exited unexpectedly with code %s; replacement in %ss (failure %s/%s).",
                    worker_pid,
                    return_code,
                    delay, rapid_failures, MAX_RAPID_WORKER_FAILURES,
                )
                if shutdown_event.wait(delay):
                    return return_code
                continue
            return return_code
    finally:
        controller.set_shutting_down()
        control_server.close()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        run_worker()
    else:
        raise SystemExit(run_supervisor())
