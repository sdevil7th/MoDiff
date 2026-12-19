"""An idle Metal allocation is only reclaimable after an actual executor recheck."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


GIB = 2**30


def snapshot(free, total=16, kind="mps"):
    return {
        "system": {"ram_available": free * GIB, "ram_total": total * GIB},
        "devices": [{"type": kind, "device": f"{kind}:0", "memory_kind": "unified"},
                    {"type": "cpu", "device": "cpu:0"}],
    }


@pytest.mark.parametrize("case", [
    "recovered", "exact_floor", "unchanged", "changed_capacity", "missing_snapshot",
    "overreported", "other_device", "trim_failed", "wrong_thread", "queued", "cancelled",
    "family_change", "recipe_change", "unavailable", "no_live_tensors", "cpu", "used", "healthy",
    "arrived", "larger_ram_floor", "non_apple", "delayed", "cancel_wait",
])
def test_mps_ram_pressure_requires_owned_executor_and_fresh_observation(tmp_path, monkeypatch, case):
    import modiff.server as server

    app = server.WebServer(modules={"unit": {}}, work_dir=str(tmp_path), data_dir=str(tmp_path))
    app.node_cache = {"loader": object()}
    app.current_task = {"task_id": "active", "name": "Graph execution", "interrupt_requested": case == "cancelled"}
    app._workflow_auto_allocator_budget = {"used": case == "used"}
    if case == "queued":
        app.queued_tasks["other"] = {}
    hints = {"resourceMode": "expert", "modelType": "StableDiffusionPipeline", "dtype": "float16"}
    app._last_auto_model_family = hints["modelType"]
    app._last_auto_resource_signature = app._auto_candidate_cache_signature(hints)
    if case == "family_change":
        hints["modelType"] = "DDPMPipeline"
    if case == "recipe_change":
        hints["dtype"] = "float32"
    low = snapshot(5 if case == "healthy" else 2, kind="cpu" if case == "cpu" else "mps")
    if case == "larger_ram_floor":
        low = snapshot(3, 64)
    refreshed = {
        "unchanged": low, "changed_capacity": snapshot(9, 32), "overreported": snapshot(17),
        "other_device": snapshot(8, kind="cuda"), "exact_floor": snapshot(4),
        "missing_snapshot": RuntimeError("probe"), "larger_ram_floor": snapshot(5, 64),
    }.get(case, snapshot(8))
    repeats = 4 if case in {"unchanged", "larger_ram_floor"} else 0
    probe = Mock(side_effect=[low, low, refreshed] if case in {"delayed", "cancel_wait"}
                 else [low, refreshed] + [refreshed] * repeats)
    sleep = Mock()
    if case == "cancel_wait":
        sleep.side_effect = lambda _: app.current_task.update(interrupt_requested=True)
    monkeypatch.setattr(server.time, "sleep", sleep)
    monkeypatch.setattr(server, "get_hardware_snapshot", probe)
    monkeypatch.setattr(server.platform, "system", lambda: "Linux" if case == "non_apple" else "Darwin")
    mps = Mock()
    mps.is_available.return_value = case != "unavailable"
    mps.current_allocated_memory.return_value = 0 if case == "no_live_tensors" else 2 * GIB
    mps.driver_allocated_memory.return_value = 9 * GIB
    if case == "trim_failed":
        mps.empty_cache.side_effect = RuntimeError("trim")
    if case == "arrived":
        mps.empty_cache.side_effect = lambda: app.queued_tasks.update(other={})
    monkeypatch.setattr(server, "sys", SimpleNamespace(modules={"torch": SimpleNamespace(mps=mps)}))
    app._release_runtime_caches_for_retry = Mock(return_value={})
    app.queue_message = Mock()

    async def prepare():
        app.loop = asyncio.get_running_loop()
        async with app._node_cache_lock:
            def run():
                return app._prepare_auto_runtime_for_graph(hints)
            if case == "wrong_thread":
                return run()
            return await app._run_executor_callback(run, serialize_model_io=True)

    try:
        result = asyncio.run(prepare())
    finally:
        if app._model_executor:
            app._model_executor.shutdown()
    attempted = case in {"recovered", "exact_floor", "unchanged", "changed_capacity",
                         "missing_snapshot", "overreported", "other_device", "trim_failed",
                         "arrived", "larger_ram_floor", "delayed", "cancel_wait"}
    assert mps.empty_cache.call_count == int(attempted)
    assert probe.call_count == 1 + int(attempted and case != "trim_failed") + repeats + int(case == "delayed")
    assert sleep.call_count == repeats + int(case in {"delayed", "cancel_wait"})
    if attempted:
        receipt = result["allocatorRefresh"]
        assert app._workflow_auto_allocator_budget["used"] is True
        assert receipt["beforeAvailableRamBytes"] == low["system"]["ram_available"]
        assert receipt["capacityObserved"] is (case in {"recovered", "exact_floor", "unchanged", "larger_ram_floor", "delayed"})
        if not receipt["capacityObserved"]:
            assert receipt["afterAvailableRamBytes"] is None
    if case in {"recovered", "exact_floor", "healthy", "delayed"}:
        assert not result["performed"] and not result["reasons"]
        assert result["availableRamBytes"] == {"recovered": 8, "exact_floor": 4, "healthy": 5, "delayed": 8}[case] * GIB
        app._release_runtime_caches_for_retry.assert_not_called()
    else:
        app._release_runtime_caches_for_retry.assert_called_once()
        assert result["performed"] and "available system memory is below the safety floor" in result["reasons"]
