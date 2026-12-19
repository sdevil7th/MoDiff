"""The execution worker owns the power assertion and records distinct clocks."""
from types import SimpleNamespace
from unittest.mock import Mock, call
import asyncio
import os
import subprocess
import time

import pytest


@pytest.mark.parametrize("wall_delta,cached,canvas", [
    (3, False, None), (85, False, None), (-5, False, None), (3, True, None),
    (3, False, "modules.DiffusersImage"), (3, False, "modules.VideoConditioning"),
    (3, True, "modules.DiffusersImage"),
])
def test_graph_reports_dispatched_wall_time_and_excludes_clock_jumps(tmp_path, monkeypatch, wall_delta, cached, canvas):
    import modiff.server as server_module
    from modiff.supervisor_control import compact_task_history

    app = server_module.WebServer(modules={"unit": {}}, work_dir=str(tmp_path), data_dir=str(tmp_path))
    app.current_task = {"task_id": "two-clocks", "started_at": 100.0, "progress": 0}
    app.interrupt_flag = False
    app.queue_message = Mock()
    app._runtime_fingerprint = lambda: {"fingerprint": "test"}
    app._reset_runtime_measurement = Mock()
    app._runtime_measurement = lambda *, elapsed_seconds: {"elapsedSeconds": elapsed_seconds}
    app._record_auto_resource_success = Mock()
    app._record_optimization_observations = Mock(return_value=[])
    clocks = Mock(wraps=time)
    clocks.time.return_value = 110.0
    clocks.monotonic.return_value = 300.0
    monkeypatch.setattr(server_module, "time", clocks)

    def compute(node_id, *_args, **_kwargs):
        if node_id == "canvas":
            app.node_cache[node_id] = Mock(_cache_reason="unchanged_inputs")
            return
        if cached:
            app.node_cache["x"] = Mock(_cache_reason="unchanged_inputs")
        clocks.monotonic.return_value += 3.0
        clocks.time.return_value += wall_delta

    app.execute_node = compute
    nodes = {}
    if canvas:
        nodes["canvas"] = {"module": canvas, "action": "OutpaintCanvas", "params": {}}
    nodes["x"] = {"module": "modules.DiffusersImage", "action": "Generate", "params": {}}
    app._execute_graph({"sid": "test", "paths": [list(nodes)], "nodes": nodes})
    completed = next(args.args[0] for args in app.queue_message.call_args_list
                     if args.args[0]["type"] == "graph_completed")
    event = completed["runtimeMeasurement"]
    assert event["elapsedSeconds"] == 3.0
    assert event["wallSeconds"] == 10.0 + wall_delta
    assert event["attemptWallSeconds"] == max(0, wall_delta)
    assert completed["executionTime"] == max(0, wall_delta)
    if cached:
        assert event["timingExcludedReason"] == "cached_generation"
        app._record_auto_resource_success.assert_not_called()
        app._record_optimization_observations.assert_not_called()
    elif wall_delta == 3:
        assert "clockDiscontinuitySeconds" not in event
        # Never train optimization selection on queue or preflight time.
        for record in (app._record_auto_resource_success, app._record_optimization_observations):
            record.assert_called_once()
            assert record.call_args.args[2] == {"elapsedSeconds": 3.0}
    else:
        assert event["clockDiscontinuitySeconds"] == wall_delta - 3.0
        app._record_auto_resource_success.assert_not_called()
        app._record_optimization_observations.assert_not_called()
    clocks.time.return_value += 0.25
    terminal = app._record_terminal_task("completed")
    measurement = terminal["runtimeMeasurement"]
    assert measurement["wallSeconds"] == terminal["completed_at"] - terminal["started_at"]
    assert event["wallSeconds"] == 10.0 + wall_delta
    assert compact_task_history([terminal])[0]["runtimeMeasurement"] == measurement


@pytest.mark.parametrize("failure", [None, InterruptedError(), ValueError(), asyncio.CancelledError(), SystemExit()])
def test_worker_requests_power_only_while_running_and_restores_prior_state(tmp_path, monkeypatch, failure):
    from modiff import execution_power as power
    from modiff.server import WebServer

    state = Mock(return_value=0x80000002)
    monkeypatch.delenv("MODIFF_ALLOW_IDLE_SLEEP", raising=False)
    monkeypatch.setattr(power, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(power, "_windows_state", lambda: state)
    app = WebServer(modules={"unit": {}}, work_dir=str(tmp_path), data_dir=str(tmp_path))
    app._capture_execution_process_state = Mock(return_value={})
    app._restore_execution_process_state = Mock()

    def execute(graph):
        state.assert_called_once_with(0x80000001)
        if failure:
            raise failure
        return "output"

    app._execute_graph = execute
    state.assert_not_called()
    if failure:
        with pytest.raises(type(failure)):
            app.execute_graph({"nodes": {}})
    else:
        assert app.execute_graph({"nodes": {}}) == "output"
    assert state.call_args_list == [call(0x80000001), call(0x80000002)]
    app._restore_execution_process_state.assert_called_once()


def test_worker_releases_request_on_capture_and_cleanup_failures(tmp_path, monkeypatch):
    from modiff import execution_power as power
    from modiff.server import WebServer

    release = Mock()
    monkeypatch.delenv("MODIFF_ALLOW_IDLE_SLEEP", raising=False)
    monkeypatch.setattr(power, "_request", lambda: release)
    app = WebServer(modules={"unit": {}}, work_dir=str(tmp_path), data_dir=str(tmp_path))
    app._capture_execution_process_state = Mock(side_effect=RuntimeError("capture"))
    app._execute_graph = Mock()
    app._restore_execution_process_state = Mock(side_effect=RuntimeError("cleanup"))
    with pytest.raises(RuntimeError, match="capture"):
        app.execute_graph({"nodes": {}})
    release.assert_called_once()
    app._execute_graph.assert_not_called()
    app._restore_execution_process_state.assert_not_called()
    app._capture_execution_process_state.side_effect = None
    with pytest.raises(RuntimeError, match="cleanup"):
        app.execute_graph({"nodes": {}})
    assert release.call_count == 2


def test_declined_windows_restore_clears_own_inhibitor_without_masking_failure(monkeypatch):
    from modiff import execution_power as power

    state = Mock(side_effect=[0x80000002, 0, 0x80000001])
    monkeypatch.delenv("MODIFF_ALLOW_IDLE_SLEEP", raising=False)
    monkeypatch.setattr(power, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(power, "_windows_state", lambda: state)
    with pytest.raises(ValueError, match="original"):
        with power.prevent_idle_sleep():
            raise ValueError("original")
    assert state.call_args_list == [call(0x80000001), call(0x80000002), call(0x80000000)]


def test_lingering_helper_termination_is_bounded(monkeypatch):
    from modiff import execution_power as power

    monkeypatch.setattr(power, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.delenv("MODIFF_ALLOW_IDLE_SLEEP", raising=False)
    process = Mock(stdin=None)
    process.poll.return_value = None
    process.wait.side_effect = subprocess.TimeoutExpired("helper", 0.5)
    monkeypatch.setattr(power.subprocess, "Popen", Mock(return_value=process))
    with pytest.raises(InterruptedError):
        with power.prevent_idle_sleep():
            raise InterruptedError()
    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.call_args_list == [call(timeout=0.5), call(timeout=0.5)]


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_platform_guard_lifetime_tied_to_worker_and_safe_without_helper(monkeypatch, platform):
    from modiff import execution_power as power

    monkeypatch.setattr(power, "sys", SimpleNamespace(platform=platform))
    monkeypatch.delenv("MODIFF_ALLOW_IDLE_SLEEP", raising=False)
    popen = Mock()
    process = popen.return_value
    if platform == "darwin":
        process.stdin = None
    process.poll.return_value = None
    monkeypatch.setattr(power.subprocess, "Popen", popen)
    with pytest.raises(InterruptedError):
        with power.prevent_idle_sleep():
            command = popen.call_args.args[0]
            kwargs = popen.call_args.kwargs
            assert not kwargs.get("shell") and "HF_TOKEN" not in kwargs["env"]
            if platform == "darwin":
                assert command == ["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())]
            else:
                assert "--what=idle" in command and command[-1] == "/usr/bin/cat"
                assert kwargs["stdin"] == subprocess.PIPE
            process.wait.assert_not_called()
            raise InterruptedError()
    if platform == "darwin":
        process.terminate.assert_called_once()
    else:
        process.stdin.close.assert_called_once()
    process.wait.assert_called_once()
    popen.side_effect = FileNotFoundError()
    with power.prevent_idle_sleep():
        pass
    assert popen.call_count == 2
    monkeypatch.setenv("MODIFF_ALLOW_IDLE_SLEEP", "1")
    with power.prevent_idle_sleep():
        pass
    assert popen.call_count == 2
