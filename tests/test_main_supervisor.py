import asyncio
import builtins
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock, patch


MAIN_PATH = Path(__file__).resolve().parents[1] / "main.py"


def load_main_module():
    spec = importlib.util.spec_from_file_location("modiff_main_supervisor_test", MAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MainSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.test_data = TemporaryDirectory(prefix="modiff-supervisor-test-")
        self.addCleanup(self.test_data.cleanup)
        # A port-zero supervisor is not filesystem-isolated. Startup recovery
        # otherwise rewrites the real worker's durable queue during unit tests.
        module = load_main_module()
        data_patch = patch.dict(module.CONFIG.paths, {"data": self.test_data.name})
        data_patch.start()
        self.addCleanup(data_patch.stop)

    def test_duplicate_worker_shutdown_signal_allows_cleanup_to_finish(self):
        module = load_main_module()
        loop = asyncio.new_event_loop()
        handlers = {}
        cleaned = []

        async def worker():
            loop.call_soon(handlers[signal.SIGINT])
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                # A foreground worker receives both terminal Ctrl+C and the
                # supervisor's forwarded signal while draining its resources.
                loop.call_soon(handlers[signal.SIGINT])
                await asyncio.sleep(0)
                cleaned.append(True)

        with (
            patch.object(module, "worker_main", worker),
            patch.object(module.asyncio, "new_event_loop", return_value=loop),
            patch.object(module.asyncio, "set_event_loop"),
            patch.object(loop, "add_signal_handler", side_effect=handlers.__setitem__),
        ):
            module.run_worker()
        self.assertEqual(cleaned, [True])

    def test_proactor_worker_drains_tasks_before_closing_the_loop(self):
        module = load_main_module()
        loop = asyncio.new_event_loop()
        handlers = {}
        original = object()
        cleaned = []

        def set_handler(signum, handler):
            previous = handlers.get(signum, original)
            handlers[signum] = handler
            return previous

        async def worker():
            loop.call_soon(handlers[signal.SIGINT], signal.SIGINT, None)
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await asyncio.sleep(0)
                cleaned.append(True)

        with (
            patch.object(module, "worker_main", worker),
            patch.object(module.asyncio, "new_event_loop", return_value=loop),
            patch.object(module.asyncio, "set_event_loop"),
            patch.object(loop, "add_signal_handler", side_effect=NotImplementedError),
            patch.object(module.signal, "signal", side_effect=set_handler) as registration,
        ):
            module.run_worker()
        self.assertEqual(cleaned, [True])
        registration.assert_called_with(signal.SIGINT, original)

    def test_windows_supervisor_allows_console_shutdown_then_forces_stuck_worker(self):
        module = load_main_module()
        handlers = {}
        worker = Mock(pid=4567, poll=Mock(return_value=None))

        def wait(timeout):
            self.assertGreater(timeout, 0)
            if worker.wait.call_count == 1:
                handlers[signal.SIGINT](signal.SIGINT, None)
                worker.kill.assert_not_called()
                raise subprocess.TimeoutExpired("worker", timeout)
            handlers[signal.SIGINT](signal.SIGINT, None)
            return 1

        worker.wait.side_effect = wait
        with (
            patch.object(module.sys, "platform", "win32"),
            patch.object(module.subprocess, "Popen", return_value=worker),
            patch.object(module.signal, "signal", side_effect=handlers.__setitem__),
            patch.dict(os.environ, {"MODIFF_SUPERVISOR_CONTROL_PORT": "0"}),
        ):
            self.assertEqual(module.run_supervisor(), 1)
        worker.send_signal.assert_not_called()
        worker.kill.assert_called_once_with()

    @unittest.skipUnless(os.name == "posix", "POSIX terminal signal handling")
    def test_supervisor_second_interrupt_forces_an_unresponsive_worker(self):
        module = load_main_module()
        handlers = {}
        worker = Mock(pid=4567, poll=Mock(return_value=None))

        def wait():
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            handlers[signal.SIGINT](signal.SIGINT, None)
            worker.kill.assert_not_called()
            handlers[signal.SIGINT](signal.SIGINT, None)
            return -signal.SIGKILL

        worker.wait.side_effect = wait
        with (
            patch.object(module.subprocess, "Popen", return_value=worker),
            patch.object(module.signal, "signal", side_effect=handlers.__setitem__),
            patch.dict(os.environ, {"MODIFF_SUPERVISOR_CONTROL_PORT": "0"}),
        ):
            self.assertEqual(module.run_supervisor(), -signal.SIGKILL)
        self.assertEqual([call.args[0] for call in worker.send_signal.call_args_list], [signal.SIGTERM, signal.SIGINT])
        worker.kill.assert_called_once_with()

    def test_windows_loading_defaults_precede_configuration_and_model_imports(self):
        real_import = builtins.__import__
        observed = []
        config = ModuleType("modiff.config")
        config.CONFIG = SimpleNamespace(hf={})
        config.ColorCodes = SimpleNamespace(BLUE="")

        def observe_import(name, *args, **kwargs):
            self.assertNotIn(name.split(".", 1)[0], {"torch", "diffusers", "transformers", "peft"})
            if name == "modiff.config":
                observed.append((os.environ.get("HF_ENABLE_PARALLEL_LOADING"),
                                 os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")))
            return real_import(name, *args, **kwargs)

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.dict(sys.modules, {"modiff.config": config}),
            patch.object(sys, "platform", "win32"),
            patch("builtins.__import__", side_effect=observe_import),
        ):
            os.environ.pop("HF_ENABLE_PARALLEL_LOADING", None)
            os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
            load_main_module()
        self.assertEqual(observed, [("0", "1")])

    def test_supervisor_uses_isolated_test_queue(self):
        module = load_main_module()
        worker = Mock(wait=Mock(return_value=0))
        worker.poll.return_value = None
        with (
            patch.object(module.subprocess, "Popen", return_value=worker),
            patch.object(module.signal, "signal"),
            patch("modiff.supervisor_control.SupervisorController") as controller_class,
            patch("modiff.supervisor_control.SupervisorControlServer") as server_class,
        ):
            server_class.return_value.server.server_address = ("127.0.0.1", 43001)
            controller_class.return_value.consume_restart_request.return_value = False
            self.assertEqual(module.run_supervisor(), 0)
        self.assertEqual(
            controller_class.call_args.args[0],
            Path(self.test_data.name) / "runtime" / "supervisor-queue.json",
        )

    def test_windows_worker_launch_uses_base_python_with_venv_identity(self):
        module = load_main_module()
        worker_env = {"MODIFF_WORKER_SUPERVISED": "1"}
        with (
            patch.object(module.sys, "platform", "win32"),
            patch.object(module.sys, "prefix", "venv"),
            patch.object(module.sys, "base_prefix", "base"),
            patch.object(module.sys, "executable", "venv-python.exe"),
            patch.object(module.sys, "_base_executable", "base-python.exe"),
            patch.object(module.sys, "dont_write_bytecode", False),
        ):
            self.assertEqual(
                module.worker_process_command(worker_env),
                ["base-python.exe", str(MAIN_PATH), "--worker"],
            )
        self.assertEqual(worker_env, {
            "MODIFF_WORKER_SUPERVISED": "1",
            "__PYVENV_LAUNCHER__": "venv-python.exe",
        })

    def test_other_worker_launches_keep_the_current_python_and_environment(self):
        module = load_main_module()
        for platform, prefix in (("linux", "venv"), ("darwin", "venv"), ("win32", "base")):
            with (
                self.subTest(platform=platform, prefix=prefix),
                patch.object(module.sys, "platform", platform),
                patch.object(module.sys, "prefix", prefix),
                patch.object(module.sys, "base_prefix", "base"),
                patch.object(module.sys, "executable", "current-python"),
                patch.object(module.sys, "dont_write_bytecode", False),
            ):
                worker_env = {"MODIFF_WORKER_SUPERVISED": "1"}
                self.assertEqual(
                    module.worker_process_command(worker_env),
                    ["current-python", str(MAIN_PATH), "--worker"],
                )
                self.assertEqual(worker_env, {"MODIFF_WORKER_SUPERVISED": "1"})

    def test_worker_preserves_no_bytecode_on_each_platform(self):
        module = load_main_module()
        for platform, prefix, executable in (
            ("linux", "venv", "current-python"),
            ("darwin", "venv", "current-python"),
            ("win32", "base", "current-python"),
            ("win32", "venv", "base-python"),
        ):
            with (
                self.subTest(platform=platform, prefix=prefix),
                patch.object(module.sys, "platform", platform),
                patch.object(module.sys, "prefix", prefix),
                patch.object(module.sys, "base_prefix", "base"),
                patch.object(module.sys, "executable", "current-python"),
                patch.object(module.sys, "_base_executable", "base-python"),
                patch.object(module.sys, "dont_write_bytecode", True),
            ):
                self.assertEqual(
                    module.worker_process_command({}),
                    [executable, "-B", str(MAIN_PATH), "--worker"],
                )

    def test_worker_exec_reads_profile_from_reused_ryzen_environment(self):
        module = load_main_module()
        venv = Path(self.test_data.name)
        (venv / "modiff-profile.json").write_text('{"profile":"amd-rocm-linux"}', encoding="utf-8")
        sdk = venv / "sdk"
        (sdk / "lib").mkdir(parents=True)
        worker_env = {"ROCM_PATH": str(sdk)}
        with patch.object(module.sys, "platform", "linux"), patch.object(module.sys, "prefix", str(venv)):
            module.worker_process_command(worker_env)
        self.assertEqual(worker_env["LD_LIBRARY_PATH"], str((sdk / "lib").resolve()))
        self.assertEqual(worker_env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"], "1")

    def test_windows_worker_launch_rejects_missing_base_python(self):
        module = load_main_module()
        with (
            patch.object(module.sys, "platform", "win32"),
            patch.object(module.sys, "prefix", "venv"),
            patch.object(module.sys, "base_prefix", "base"),
            patch.object(module.sys, "_base_executable", None),
        ):
            with self.assertRaisesRegex(RuntimeError, "no base Python executable"):
                module.worker_process_command({})

    @unittest.skipUnless(
        sys.platform == "win32" and sys.prefix != sys.base_prefix,
        "requires a real Windows virtual environment",
    )
    def test_windows_worker_owns_queue_and_stop_preserves_virtual_environment(self):
        from modiff.supervisor_control import SupervisorController

        module = load_main_module()
        directory = Path(self.test_data.name)
        probe = directory / "worker_probe.py"
        probe.write_text(
            "import importlib.util, json, os, sys\n"
            "from pathlib import Path\n"
            "state = json.loads(os.environ['MODIFF_PROBE_STATE'])\n"
            "state['workerPid'] = os.getpid()\n"
            "Path(os.environ['MODIFF_SUPERVISOR_QUEUE_STATE']).write_text(json.dumps(state))\n"
            "identity = dict(pid=os.getpid(), executable=sys.executable, prefix=sys.prefix, "
            "no_bytecode=sys.dont_write_bytecode, "
            "torch=importlib.util.find_spec('torch').origin)\n"
            # Publish only a complete JSON file. Existence alone cannot signal
            # completion while write_text is still filling a newly created file.
            "identity_path = Path(os.environ['MODIFF_PROBE_IDENTITY'])\n"
            "identity_path.with_suffix('.tmp').write_text(json.dumps(identity))\n"
            "identity_path.with_suffix('.tmp').replace(identity_path)\n"
            "sys.stdin.readline()\n",
            encoding="utf-8",
        )
        for has_current in (True, False):
            with self.subTest(has_current=has_current):
                state_path = directory / f"queue-{has_current}.json"
                identity_path = directory / f"identity-{has_current}.json"
                current = {"task_id": "active", "status": "running"} if has_current else None
                queued = {"next": {"task_id": "next", "status": "queued"}}
                worker_env = os.environ.copy()
                worker_env.pop("PYTHONDONTWRITEBYTECODE", None)
                worker_env.update(
                    MODIFF_SUPERVISOR_QUEUE_STATE=str(state_path),
                    MODIFF_PROBE_IDENTITY=str(identity_path),
                    MODIFF_PROBE_STATE=json.dumps({"current": current, "queued": queued}),
                )
                with (
                    patch.object(module, "__file__", str(probe)),
                    patch.object(module.sys, "dont_write_bytecode", True),
                ):
                    command = module.worker_process_command(worker_env)
                worker = subprocess.Popen(
                    command, env=worker_env, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                try:
                    deadline = time.monotonic() + 10
                    while not identity_path.exists() and time.monotonic() < deadline:
                        if worker.poll() is not None:
                            break
                        time.sleep(0.01)
                    self.assertTrue(identity_path.exists(), "worker did not publish its identity")
                    identity = json.loads(identity_path.read_text())
                    controller = SupervisorController(state_path)
                    controller.set_worker(worker)
                    self.assertEqual(controller.queue()["current"], current)
                    self.assertEqual(controller.queue()["queued"], queued)
                    self.assertEqual(worker.pid, identity["pid"])
                    self.assertEqual(identity["executable"], sys.executable)
                    self.assertEqual(identity["prefix"], sys.prefix)
                    self.assertTrue(identity["no_bytecode"])
                    self.assertEqual(identity["torch"], importlib.util.find_spec("torch").origin)
                    status, response = controller.stop()
                    self.assertEqual(status, 200)
                    self.assertFalse(response["snapshot_recovery"])
                    self.assertEqual(response["cancelled_queued_task_ids"], ["next"])
                    self.assertNotEqual(worker.wait(timeout=5), 0)
                    persisted = json.loads(state_path.read_text())
                    self.assertIsNone(persisted["current"])
                    self.assertEqual(persisted["queued"], {})
                    self.assertEqual(len(persisted["recent"]), 2 if has_current else 1)
                    self.assertTrue(all(task["status"] == "cancelled" for task in persisted["recent"]))
                finally:
                    # Let both launcher and child exit even when the original
                    # PID mismatch makes an assertion fail before Stop.
                    worker.communicate(input="\n" if worker.poll() is None else None, timeout=5)

    def test_importing_supervisor_never_activates_runtime_overlay(self):
        optimization_module = ModuleType("modiff.optimization_packages")
        activation = Mock(side_effect=AssertionError("supervisor imported an overlay"))
        optimization_module.activate_runtime_overlay = activation
        with patch.dict(
            sys.modules, {"modiff.optimization_packages": optimization_module}
        ):
            load_main_module()
        activation.assert_not_called()

    def test_worker_activates_overlay_before_server_run(self):
        module = load_main_module()
        events = []
        started = None

        async def scenario():
            nonlocal started
            started = asyncio.Event()
            optimization_module = ModuleType("modiff.optimization_packages")
            optimization_module.activate_runtime_overlay = lambda: events.append(
                "overlay"
            )

            async def server_run():
                events.append("server")
                started.set()

            async def cleanup():
                events.append("cleanup")

            server_module = ModuleType("modiff.server")
            server_module.server = SimpleNamespace(run=server_run, cleanup=cleanup)
            with patch.dict(
                sys.modules,
                {
                    "modiff.optimization_packages": optimization_module,
                    "modiff.server": server_module,
                },
            ):
                task = asyncio.create_task(module.worker_main())
                await asyncio.wait_for(started.wait(), timeout=2)
                task.cancel()
                await asyncio.wait_for(task, timeout=2)

        asyncio.run(scenario())
        self.assertEqual(events, ["overlay", "server", "cleanup"])

    def test_supervisor_control_plane_ignores_non_loopback_bind_requests(self):
        module = load_main_module()
        worker = Mock(wait=Mock(return_value=0))
        worker.poll.return_value = None
        control_server = Mock()
        control_server.server.server_address = ("127.0.0.1", 43001)
        with (
            patch.object(module.subprocess, "Popen", return_value=worker),
            patch.object(module.signal, "signal"),
            patch("modiff.supervisor_control.SupervisorControlServer", return_value=control_server) as server_class,
            patch.dict(
                os.environ,
                {
                    "MODIFF_SUPERVISOR_CONTROL_PORT": "0",
                    "MODIFF_SUPERVISOR_CONTROL_HOST": "0.0.0.0",
                },
            ),
        ):
            self.assertEqual(module.run_supervisor(), 0)

        self.assertEqual(server_class.call_args.args[1], "127.0.0.1")
        control_server.start.assert_called_once_with()
        control_server.close.assert_called_once_with()

    def test_forced_cancel_exit_replaces_worker_and_normal_exit_stops(self):
        module = load_main_module()
        workers = [
            Mock(wait=Mock(return_value=module.SUPERVISED_RESTART_EXIT_CODE)),
            Mock(wait=Mock(return_value=0)),
        ]
        for worker in workers:
            worker.poll.return_value = None

        with (
            patch.object(module.subprocess, "Popen", side_effect=workers) as popen,
            patch.object(module.signal, "signal"),
            patch.dict(os.environ, {"MODIFF_SUPERVISOR_CONTROL_PORT": "0"}),
        ):
            self.assertEqual(module.run_supervisor(), 0)

        self.assertEqual(popen.call_count, 2)
        for call in popen.call_args_list:
            command = call.args[0]
            worker_env = call.kwargs["env"]
            self.assertEqual(command[-1], "--worker")
            self.assertEqual(worker_env["MODIFF_WORKER_SUPERVISED"], "1")
            address = worker_env["MODIFF_SUPERVISOR_CONTROL_ADDRESS"]
            self.assertRegex(address, r"^http://127\.0\.0\.1:[1-9][0-9]*$")
            self.assertNotEqual(address, "http://127.0.0.1:0")

    def test_unexpected_worker_exit_is_reconciled_and_replaced(self):
        module = load_main_module()
        workers = [
            Mock(pid=4242, wait=Mock(return_value=-9)),
            Mock(pid=4243, wait=Mock(return_value=0)),
        ]
        for worker in workers:
            worker.poll.return_value = None

        with (
            patch.object(module.subprocess, "Popen", side_effect=workers) as popen,
            patch.object(module.signal, "signal"),
            patch("modiff.supervisor_control.SupervisorController") as controller_class,
            patch("modiff.supervisor_control.SupervisorControlServer") as server_class,
            patch.dict(os.environ, {"MODIFF_SUPERVISOR_CONTROL_PORT": "0"}),
        ):
            controller = controller_class.return_value
            server_class.return_value.server.server_address = ("127.0.0.1", 43001)
            controller.consume_restart_request.return_value = False
            controller.reconcile_interrupted_worker.side_effect = [False, True]
            self.assertEqual(module.run_supervisor(), 0)

        self.assertEqual(popen.call_count, 2)
        controller.reconcile_interrupted_worker.assert_any_call(worker_pid=4242, return_code=-9)
        server_class.return_value.close.assert_called_once_with()

    def test_repeated_rapid_crashes_stop_after_a_bounded_backoff_budget(self):
        module = load_main_module()
        workers = [Mock(pid=5000 + i, wait=Mock(return_value=-9)) for i in range(5)]
        with (
            patch.object(module.subprocess, "Popen", side_effect=workers) as popen,
            patch.object(module.signal, "signal"),
            patch.object(module.time, "monotonic", return_value=10),
            patch.object(module.threading, "Event") as event,
            patch("modiff.supervisor_control.SupervisorController") as controller_class,
            patch("modiff.supervisor_control.SupervisorControlServer") as server_class,
        ):
            event.return_value.wait.return_value = False
            server_class.return_value.server.server_address = ("127.0.0.1", 43001)
            controller = controller_class.return_value
            controller.consume_restart_request.return_value = False
            self.assertEqual(module.run_supervisor(), -9)
        self.assertEqual(popen.call_count, 5)
        self.assertEqual([call.args[0] for call in event.return_value.wait.call_args_list], [1, 2, 4, 8])
        self.assertEqual(controller.reconcile_interrupted_worker.call_count, 6)
        server_class.return_value.close.assert_called_once_with()

    @unittest.skipIf(os.name == "nt", "POSIX abrupt-exit signal; Windows has separate owned-worker tests")
    def test_real_abrupt_worker_death_preserves_queue_and_clean_replacement_starts(self):
        module = load_main_module()
        marker = Path(self.test_data.name) / "crash-probe.json"
        code = '''
import json, os, signal, sys
from pathlib import Path
signal.alarm(5)
marker = Path(sys.argv[1])
queue = Path(os.environ["MODIFF_SUPERVISOR_QUEUE_STATE"])
if not marker.exists():
    marker.write_text("started")
    queue.parent.mkdir(parents=True, exist_ok=True)
    queue.write_text(json.dumps({"workerPid": os.getpid(),
        "current": {"task_id": "crashed", "workflow_snapshot": {"user_value": "preserve"}},
        "queued": {"next": {"task_id": "next"}}, "recent": []}))
    os.kill(os.getpid(), signal.SIGKILL)
state = json.loads(queue.read_text())
records = {task["task_id"]: task for task in state["recent"]}
assert state["current"] is None and state["queued"] == {}
assert records["crashed"]["status"] == "failed"
assert records["crashed"]["workflow_snapshot"]["user_value"] == "preserve"
assert records["next"]["status"] == "cancelled"
marker.write_text(json.dumps({"replacementStarted": True, "previousWorker": state["workerPid"]}))
'''
        with patch.object(module, "worker_process_command", return_value=[sys.executable, "-c", code, str(marker)]), \
             patch.object(module.signal, "signal"), \
             patch.dict(os.environ, {"MODIFF_SUPERVISOR_CONTROL_PORT": "0"}):
            self.assertEqual(module.run_supervisor(), 0)
        self.assertTrue(json.loads(marker.read_text())["replacementStarted"])

    def test_stable_worker_resets_crash_budget_and_shutdown_interrupts_backoff(self):
        module = load_main_module()
        workers = [Mock(pid=6000 + i, wait=Mock(return_value=-9)) for i in range(3)]
        with (
            patch.object(module.subprocess, "Popen", side_effect=workers) as popen,
            patch.object(module.signal, "signal"),
            patch.object(module.time, "monotonic", side_effect=[0, 1, 2, 70, 71, 72]),
            patch.object(module.threading, "Event") as event,
            patch("modiff.supervisor_control.SupervisorController") as controller_class,
            patch("modiff.supervisor_control.SupervisorControlServer") as server_class,
        ):
            server_class.return_value.server.server_address = ("127.0.0.1", 43001)
            event.return_value.wait.side_effect = [False, False, True]
            controller_class.return_value.consume_restart_request.return_value = False
            self.assertEqual(module.run_supervisor(), -9)
        self.assertEqual(popen.call_count, 3)
        self.assertEqual([call.args[0] for call in event.return_value.wait.call_args_list], [1, 1, 2])

    def test_shutdown_signal_is_forwarded_to_the_active_worker(self):
        module = load_main_module()
        worker = Mock()
        worker.poll.return_value = None
        captured_handlers = {}

        def remember_handler(sig, handler):
            captured_handlers[sig] = handler

        def wait(timeout=None):
            captured_handlers[signal.SIGTERM](signal.SIGTERM, None)
            return 0

        worker.wait.side_effect = wait
        with (
            patch.object(module.subprocess, "Popen", return_value=worker),
            patch.object(module.signal, "signal", side_effect=remember_handler),
            patch.dict(os.environ, {"MODIFF_SUPERVISOR_CONTROL_PORT": "0"}),
        ):
            self.assertEqual(module.run_supervisor(), 0)

        worker.send_signal.assert_called_once_with(signal.SIGTERM)
        self.assertNotIn("MODIFF_WORKER_SUPERVISED", os.environ)
