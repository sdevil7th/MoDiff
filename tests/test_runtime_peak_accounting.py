"""Graph high-water marks must survive the existing per-node counter resets."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modiff.server import WebServer
from modiff.auto_resource import _normalized_measurement


def runtime(kind="cuda"):
    peaks = {0: [100, 120], 1: [200, 240]}
    accelerator = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        reset_peak_memory_stats=lambda index=0: peaks.__setitem__(index, [10, 12]),
        max_memory_allocated=lambda index=0: peaks[index][0],
        max_memory_reserved=lambda index=0: peaks[index][1],
        memory_allocated=lambda index=0: 10,
        memory_reserved=lambda index=0: 12,
    )
    torch = SimpleNamespace(
        cuda=accelerator if kind == "cuda" else SimpleNamespace(is_available=lambda: False),
        xpu=accelerator if kind == "xpu" else None,
        version=SimpleNamespace(hip="test" if kind == "cuda" else None),
    )
    return torch, accelerator, peaks


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_graph_peak_survives_node_reset_and_attempt_reset_isolated(kind):
    server = object.__new__(WebServer)
    torch, accelerator, peaks = runtime(kind)
    with patch("modiff.server.import_module", return_value=torch), patch(
        "modiff.server.reset_memory_stats", side_effect=lambda: accelerator.reset_peak_memory_stats(0)
    ):
        server._reset_runtime_measurement()
        peaks[0] = [300, 400]
        peaks[1] = [500, 600]
        server._reset_node_runtime_measurement()
        assert peaks[0] == [10, 12]
        result = server._runtime_measurement(elapsed_seconds=2)
        assert result["peakAllocatedBytes"] == 300
        assert result["peakReservedBytes"] == 400
        assert result["allocatedBytes"] == 10
        assert result["peakMeasurementVersion"] == 2
        assert server._runtime_memory_peaks[f"{kind}:1"]["peakAllocatedBytes"] == 500
        server._reset_runtime_measurement()
        result = server._runtime_measurement(elapsed_seconds=0)
        assert result["peakAllocatedBytes"] == 10
        assert result["peakReservedBytes"] == 12


def test_last_node_peak_is_not_lost_without_a_following_reset():
    server = object.__new__(WebServer)
    torch, _, peaks = runtime()
    with patch("modiff.server.import_module", return_value=torch):
        server._reset_runtime_measurement()
        peaks[0] = [700, 800]
        result = server._runtime_measurement(elapsed_seconds=1)
    assert result["peakAllocatedBytes"] == 700
    assert result["peakReservedBytes"] == 800


def test_failed_checkpoint_cannot_publish_a_misleading_graph_peak():
    server = object.__new__(WebServer)
    torch, accelerator, _ = runtime()
    with patch("modiff.server.import_module", return_value=torch):
        server._reset_runtime_measurement()
        with patch.object(accelerator, "max_memory_allocated", side_effect=RuntimeError("allocator unavailable")), patch(
            "modiff.server.reset_memory_stats"
        ):
            server._reset_node_runtime_measurement()
        result = server._runtime_measurement(elapsed_seconds=1)
    assert "peakAllocatedBytes" not in result
    assert "peakReservedBytes" not in result
    assert "allocator unavailable" in result["acceleratorMeasurementError"]


def test_non_graph_node_reset_does_not_create_a_phantom_attempt():
    server = object.__new__(WebServer)
    with patch("modiff.server.import_module", side_effect=AssertionError("no active measurement")), patch(
        "modiff.server.reset_memory_stats"
    ) as reset:
        server._reset_node_runtime_measurement()
    reset.assert_called_once_with()
    assert not hasattr(server, "_runtime_memory_peaks")


def test_resource_history_preserves_the_accounting_version():
    assert _normalized_measurement({"peakMeasurementVersion": 2, "peakAllocatedBytes": 300}) == {
        "peakMeasurementVersion": 2, "peakAllocatedBytes": 300,
    }


def test_mps_samples_capture_an_allocation_freed_before_the_end_without_claiming_allocator_peaks():
    from threading import Event

    server = object.__new__(WebServer)
    seen = Event()
    memory = [0, 4]

    def driver_bytes():
        value = memory[1]
        if value == 350:
            seen.set()
        return value

    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(current_allocated_memory=lambda: memory[0], driver_allocated_memory=driver_bytes),
    )
    with patch('modiff.server.import_module', return_value=torch):
        server._reset_runtime_measurement()
        try:
            memory[:] = [300, 350]
            assert seen.wait(timeout=2)
            memory[:] = [0, 10]
        finally:
            sampled = server._finish_mps_memory_sampling()
        result = {**server._runtime_measurement(elapsed_seconds=1), **sampled}
        assert result['allocatedBytes'] == 0
        assert result['sampledPeakAllocatedBytes'] == 300
        assert result['sampledPeakDriverAllocatedBytes'] == 350
        assert result['memorySampleCount'] >= 3
        assert result['memorySampleIntervalMs'] > 0
        assert result['memoryPeakMethod'] == 'mps-periodic-samples-v1'
        assert 'peakAllocatedBytes' not in result and 'peakReservedBytes' not in result
        assert _normalized_measurement(result)['sampledPeakAllocatedBytes'] == 300
        assert server._finish_mps_memory_sampling() == {}
        server._reset_runtime_measurement()
        assert server._finish_mps_memory_sampling()['sampledPeakAllocatedBytes'] == 0


def test_mps_sample_read_failure_omits_high_water_without_failing_the_graph():
    def unavailable():
        raise RuntimeError('MPS driver unavailable')

    server = object.__new__(WebServer)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(current_allocated_memory=lambda: 99, driver_allocated_memory=unavailable),
    )
    with patch('modiff.server.import_module', return_value=torch):
        server._reset_runtime_measurement()
        result = server._finish_mps_memory_sampling()
    assert 'MPS driver unavailable' in result['memorySampleError']
    assert 'sampledPeakAllocatedBytes' not in result
