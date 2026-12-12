import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modiff.hardware import SCHEMA_VERSION, get_hardware_snapshot  # noqa: E402


GIB = 1024**3


def _raise(message):
    raise RuntimeError(message)


def _fake_torch(*, cuda, xpu=None, mps_backend=None, mps_runtime=None, cuda_version=None, hip_version=None):
    return types.SimpleNamespace(
        __version__="test-torch",
        version=types.SimpleNamespace(cuda=cuda_version, hip=hip_version),
        cuda=cuda,
        xpu=xpu,
        backends=types.SimpleNamespace(mps=mps_backend),
        mps=mps_runtime,
    )


class HardwareSnapshotTests(unittest.TestCase):
    def test_darwin_reports_unified_ram_without_sc_avphys_pages(self):
        from modiff.hardware import _posix_memory_snapshot

        values = {"SC_PAGE_SIZE": 16384, "SC_PHYS_PAGES": 1048576}
        with (
            patch("modiff.hardware.sys.platform", "darwin"),
            patch("modiff.hardware.os.sysconf", side_effect=values.__getitem__, create=True),
            patch("modiff.hardware._macos_page_counts", return_value=(100, 300)) as counts,
        ):
            snapshot = _posix_memory_snapshot()
            self.assertEqual(snapshot["total_bytes"], 16 * GIB)
            self.assertEqual(snapshot["free_bytes"], 100 * 16384)
            self.assertEqual(snapshot["available_bytes"], 400 * 16384)
            counts.side_effect = OSError("VM counters unavailable")
            snapshot = _posix_memory_snapshot()
            self.assertEqual(snapshot["total_bytes"], 16 * GIB)
            self.assertIsNone(snapshot["available_bytes"])

    def test_torch_build_backend_versions_are_reported(self):
        snapshot = get_hardware_snapshot(
            torch_module=_fake_torch(
                cuda=types.SimpleNamespace(is_available=lambda: False),
                mps_backend=types.SimpleNamespace(is_built=lambda: False, is_available=lambda: False),
                cuda_version=None,
                hip_version="7.2.0",
            )
        )

        self.assertIsNone(snapshot["torch"]["cuda_version"])
        self.assertEqual(snapshot["torch"]["hip_version"], "7.2.0")

    def test_torch_unavailable_returns_cpu_fallback(self):
        snapshot = get_hardware_snapshot(torch_module=None)

        self.assertFalse(snapshot["torch"]["available"])
        self.assertEqual(snapshot["torch"]["cuda_device_count"], 0)
        self.assertEqual([device["type"] for device in snapshot["devices"]], ["cpu"])
        self.assertEqual(snapshot["devices"][0]["device"], "cpu:0")
        self.assertEqual(snapshot["default_device"], "cpu:0")

    def test_partial_backend_probe_failures_remain_nonfatal(self):
        cuda = types.SimpleNamespace(
            is_available=lambda: _raise("cuda availability failed"),
        )
        mps_backend = types.SimpleNamespace(
            is_built=lambda: _raise("mps build probe failed"),
            is_available=lambda: _raise("mps availability failed"),
        )
        mps_runtime = types.SimpleNamespace(
            is_available=lambda: _raise("mps runtime probe failed"),
        )

        snapshot = get_hardware_snapshot(
            torch_module=_fake_torch(
                cuda=cuda,
                mps_backend=mps_backend,
                mps_runtime=mps_runtime,
            )
        )

        self.assertEqual([device["type"] for device in snapshot["devices"]], ["cpu"])
        self.assertEqual(snapshot["default_device"], "cpu:0")
        errors = snapshot["torch"]["errors"]
        self.assertIn("cuda_available", errors)
        self.assertIn("mps_built", errors)
        self.assertIn("mps_available", errors)
        self.assertIn("mps_runtime_available", errors)

    def test_cuda_count_failure_does_not_claim_a_detected_accelerator(self):
        cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: _raise("cuda count failed"),
        )
        snapshot = get_hardware_snapshot(
            torch_module=_fake_torch(
                cuda=cuda,
                mps_backend=types.SimpleNamespace(is_built=lambda: False, is_available=lambda: False),
                mps_runtime=None,
            )
        )

        self.assertFalse(snapshot["torch"]["cuda_available"])
        self.assertEqual(snapshot["torch"]["cuda_device_count"], 0)
        self.assertEqual(snapshot["default_device"], "cpu:0")
        self.assertIn("cuda_device_count", snapshot["torch"]["errors"])

    def test_multiple_cuda_devices_survive_per_device_memory_failure(self):
        class FakeCuda:
            def is_available(self):
                return True

            def device_count(self):
                return 2

            def get_device_name(self, index):
                return f"Mock CUDA {index}"

            def get_device_properties(self, index):
                return types.SimpleNamespace(total_memory=(index + 1) * 8 * GIB)

            def mem_get_info(self, index):
                if index == 1:
                    raise RuntimeError("memory query failed")
                return 6 * GIB, 8 * GIB

            def memory_allocated(self, index):
                return (index + 1) * GIB

            def memory_reserved(self, index):
                return (index + 2) * GIB

        mps_backend = types.SimpleNamespace(
            is_built=lambda: False,
            is_available=lambda: False,
        )
        snapshot = get_hardware_snapshot(
            torch_module=_fake_torch(
                cuda=FakeCuda(),
                mps_backend=mps_backend,
                mps_runtime=None,
            )
        )

        self.assertEqual(
            [device["device"] for device in snapshot["devices"]],
            ["cuda:0", "cuda:1", "cpu:0"],
        )
        self.assertEqual(snapshot["torch"]["cuda_device_count"], 2)
        self.assertEqual(snapshot["default_device"], "cuda:0")
        self.assertEqual(snapshot["devices"][0]["vram_free"], 6 * GIB)
        second = snapshot["devices"][1]
        self.assertEqual(second["vram_total"], 16 * GIB)
        self.assertIsNone(second["vram_free"])
        self.assertEqual(second["torch_vram_total"], 16 * GIB)
        self.assertIn("memory", second["errors"])

    def test_mps_is_represented_before_cpu(self):
        cuda = types.SimpleNamespace(is_available=lambda: False)
        mps_backend = types.SimpleNamespace(
            is_built=lambda: True,
            is_available=lambda: True,
        )
        snapshot = get_hardware_snapshot(
            torch_module=_fake_torch(
                cuda=cuda,
                mps_backend=mps_backend,
                mps_runtime=None,
            )
        )

        self.assertTrue(snapshot["torch"]["mps_built"])
        self.assertTrue(snapshot["torch"]["mps_available"])
        self.assertEqual(
            [device["device"] for device in snapshot["devices"]],
            ["mps:0", "cpu:0"],
        )
        self.assertEqual(snapshot["devices"][0]["type"], "mps")
        self.assertEqual(snapshot["default_device"], "mps:0")

    def test_intel_xpu_is_a_first_class_accelerator(self):
        class FakeXpu:
            def is_available(self):
                return True

            def device_count(self):
                return 1

            def get_device_name(self, _index):
                return "Mock Intel Arc"

            def get_device_properties(self, _index):
                return types.SimpleNamespace(total_memory=16 * GIB)

            def mem_get_info(self, _index):
                return 12 * GIB, 16 * GIB

            def memory_allocated(self, _index):
                return 2 * GIB

            def memory_reserved(self, _index):
                return 3 * GIB

        with patch(
            "modiff.hardware.system_memory_snapshot",
            return_value={
                "source": "unit-test",
                "total_bytes": 64 * GIB,
                "free_bytes": 32 * GIB,
                "available_bytes": 32 * GIB,
                "page_file_total_bytes": 0,
                "page_file_available_bytes": 0,
            },
        ):
            snapshot = get_hardware_snapshot(
                torch_module=_fake_torch(
                    cuda=types.SimpleNamespace(is_available=lambda: False),
                    xpu=FakeXpu(),
                    mps_backend=types.SimpleNamespace(is_built=lambda: False, is_available=lambda: False),
                )
            )

        self.assertTrue(snapshot["torch"]["xpu_available"])
        self.assertEqual(snapshot["torch"]["xpu_device_count"], 1)
        self.assertEqual([item["device"] for item in snapshot["devices"]], ["xpu:0", "cpu:0"])
        self.assertEqual(snapshot["default_device"], "xpu:0")
        self.assertEqual(snapshot["devices"][0]["vram_free"], 12 * GIB)

    def test_rocm_apu_uses_local_vram_for_planning_instead_of_the_gtt_aperture(self):
        class FakeRocm:
            def is_available(self):
                return True

            def device_count(self):
                return 1

            def get_device_name(self, _index):
                return "AMD Radeon(TM) Graphics"

            def get_device_properties(self, _index):
                return types.SimpleNamespace(total_memory=96 * GIB, gcnArchName="gfx1151:sramecc-")

            def mem_get_info(self, _index):
                return 80 * GIB, 96 * GIB

            def memory_allocated(self, _index):
                return 1 * GIB

            def memory_reserved(self, _index):
                return 2 * GIB

        regions = [{"vram_total": 2 * GIB, "vram_used": GIB, "gtt_total": 96 * GIB, "gtt_used": 4 * GIB}]
        with patch("modiff.hardware._linux_amd_memory_regions", return_value=regions):
            snapshot = get_hardware_snapshot(
                torch_module=_fake_torch(
                    cuda=FakeRocm(),
                    mps_backend=types.SimpleNamespace(is_built=lambda: False, is_available=lambda: False),
                    hip_version="7.2.0",
                )
            )

        device = snapshot["devices"][0]
        self.assertEqual(device["backend"], "rocm")
        self.assertEqual(device["memory_kind"], "shared")
        self.assertEqual(device["planning_memory_total"], 2 * GIB)
        self.assertEqual(device["vram_total"], 2 * GIB)
        self.assertEqual(device["torch_vram_total"], 96 * GIB)
        self.assertEqual(device["shared_memory_total"], 96 * GIB)

    def test_rocm_discrete_vram_near_host_ram_is_not_misclassified_as_shared(self):
        cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda _: "AMD Instinct MI300X VF",
            get_device_properties=lambda _: types.SimpleNamespace(total_memory=192 * GIB, gcnArchName="gfx942"),
            mem_get_info=lambda _: (190 * GIB, 192 * GIB),
            memory_allocated=lambda _: 0,
            memory_reserved=lambda _: 0,
        )
        regions = [{"vram_total": 192 * GIB, "vram_used": 2 * GIB, "gtt_total": 120 * GIB, "gtt_used": GIB}]
        with (
            patch("modiff.hardware._linux_amd_memory_regions", return_value=regions),
            patch("modiff.hardware.system_memory_snapshot", return_value={"total_bytes": 240 * GIB}),
        ):
            snapshot = get_hardware_snapshot(torch_module=_fake_torch(cuda=cuda, hip_version="7.14.0"))
        device = snapshot["devices"][0]
        self.assertEqual(device["memory_kind"], "dedicated")
        self.assertEqual(device["planning_memory_total"], 192 * GIB)
        self.assertEqual(device["planning_memory_free"], 190 * GIB)
        self.assertEqual(device["shared_memory_total"], 120 * GIB)

    def test_rocm_reordered_devices_match_pci_slots_before_reporting_memory(self):
        names = ["Radeon 8060S Graphics", "AMD Instinct MI300X VF"]
        properties = [
            types.SimpleNamespace(pci_domain_id=0, pci_bus_id=197, pci_device_id=0, total_memory=48 * GIB),
            types.SimpleNamespace(pci_domain_id=0, pci_bus_id=33, pci_device_id=0, total_memory=192 * GIB),
        ]
        cuda = types.SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 2, get_device_name=names.__getitem__,
            get_device_properties=properties.__getitem__,
            mem_get_info=lambda index: (20 * GIB, properties[index].total_memory),
            memory_allocated=lambda _: 0, memory_reserved=lambda _: 0,
        )
        regions = [
            {"pci_slot": "0000:21:00", "vram_total": 192 * GIB, "vram_used": 10 * GIB},
            {"pci_slot": "0000:c5:00", "vram_total": 2 * GIB, "vram_used": GIB},
        ]
        with (
            patch("modiff.hardware._linux_amd_memory_regions", return_value=regions),
            patch("modiff.hardware.system_memory_snapshot", return_value={"total_bytes": 240 * GIB}),
        ):
            snapshot = get_hardware_snapshot(torch_module=_fake_torch(cuda=cuda, hip_version="7.14.0"))
        self.assertEqual(
            [(row["memory_kind"], row["dedicated_memory_free"]) for row in snapshot["devices"] if row["type"] == "cuda"],
            [("shared", GIB), ("dedicated", 182 * GIB)],
        )

    def test_snapshot_schema_has_stable_system_and_devices_shape(self):
        snapshot = get_hardware_snapshot(torch_module=None)

        self.assertEqual(snapshot["schema_version"], SCHEMA_VERSION)
        self.assertEqual(
            set(snapshot),
            {"schema_version", "system", "torch", "devices", "default_device", "disk"},
        )
        self.assertEqual(
            set(snapshot["system"]),
            {
                "os",
                "os_name",
                "platform",
                "architecture",
                "python_version",
                "python_executable",
                "pytorch_version",
                "argv",
                "ram_total",
                "ram_free",
                "ram_available",
                "pytorch_alloc_conf",
                "pytorch_cuda_alloc_conf",
                "environment",
            },
        )
        self.assertIsInstance(snapshot["devices"], list)
        self.assertGreaterEqual(len(snapshot["devices"]), 1)
        self.assertEqual(
            set(snapshot["devices"][0]),
            {
                "type",
                "index",
                "device",
                "name",
                "vendor",
                "backend",
                "architecture",
                "compute_capability",
                "memory_kind",
                "dedicated_memory_total",
                "dedicated_memory_free",
                "shared_memory_total",
                "shared_memory_free",
                "planning_memory_total",
                "planning_memory_free",
                "vram_total",
                "vram_free",
                "torch_vram_total",
                "torch_vram_free",
                "torch_allocated",
                "torch_reserved",
            },
        )
        self.assertEqual(
            set(snapshot["disk"]),
            {"path", "total_bytes", "free_bytes", "used_bytes", "source", "error"},
        )
        json.dumps(snapshot)


if __name__ == "__main__":
    unittest.main()
