import asyncio
import unittest
from unittest.mock import Mock, patch

from modiff.attention_probe import (
    classify_sdpa_operators, normalize_attention_device, optional_attention_check, probe_device_attention,
)


class AttentionDeviceTests(unittest.TestCase):
    def test_real_cpu_check_compares_both_masks_and_preserves_rng(self):
        import torch
        before = torch.get_rng_state()
        result = probe_device_attention("cpu")
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(result["scope"], "device_probe")
        self.assertEqual([case["masked"] for case in result["cases"]], [False, True])
        for case in result["cases"]:
            self.assertTrue(case["matchesMath"])
            if case["providers"]:
                self.assertEqual(case["status"], "passed")
            else:
                self.assertEqual(case["status"], "failed")

    def test_optional_probe_failure_preserves_base_installation(self):
        with patch("modiff.attention_probe.probe_device_attention", side_effect=RuntimeError):
            report = optional_attention_check("cuda:0")
        self.assertEqual(report["cases"], [])
        self.assertIn("unavailable", report["error"])
        with patch("modiff.attention_probe.probe_device_attention", side_effect=ValueError("GPU unavailable")):
            self.assertEqual(optional_attention_check("cuda:0")["error"], "GPU unavailable")

    def test_installer_retains_optional_results_and_survives_worker_exit(self):
        import json
        from modiff.install import _installer_attention_check
        result = {"scope": "device_probe", "device": "cuda:0", "cases": []}
        for stdout, code in ((json.dumps(result), 0), ("incomplete", 0), ("", None)):
            with self.subTest(code=code, stdout=stdout), patch("modiff.install._command",
                    return_value={"stdout": stdout, "returncode": code}) as command:
                record = _installer_attention_check("selected-python", "cuda:0", {"SELECTED": "yes"})
                self.assertEqual(command.call_args.args[0][0], "selected-python")
                self.assertEqual(command.call_args.kwargs["env"], {"SELECTED": "yes"})
                if stdout == json.dumps(result):
                    self.assertEqual(record, result)
                else:
                    self.assertIn("error", record)

    def test_only_specific_observed_ops_identify_a_provider(self):
        self.assertEqual(classify_sdpa_operators(["aten::scaled_dot_product_attention"]), [])
        self.assertEqual(classify_sdpa_operators([
            "aten::_scaled_dot_product_flash_attention_for_cpu",
            "aten::_scaled_dot_product_efficient_attention",
            "aten::_efficient_attention_forward",
            "aten::_scaled_dot_product_cudnn_attention",
        ]), ["_native_cudnn", "_native_efficient", "cpu_flash"])

    def test_metal_is_single_device_and_never_silently_falls_back(self):
        self.assertEqual(normalize_attention_device("mps:0"), "mps")
        self.assertEqual(normalize_attention_device("mps"), "mps")
        with self.assertRaises(ValueError):
            normalize_attention_device("mps:1")
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "MPS"):
                probe_device_attention("mps")
        op = "aten::_scaled_dot_product_attention_math_for_mps"
        self.assertEqual(classify_sdpa_operators([op]), ["_native_math"])

    def test_device_is_bounded_before_loading_torch(self):
        self.assertEqual(normalize_attention_device("cpu:0"), "cpu")
        for value in ("cpu", "cuda", "cuda:0", "cuda:12"):
            self.assertEqual(normalize_attention_device(value), value)
        for value in (None, 0, {}, "cuda:-1", "other:0", "cuda:0\n", "cuda:100000"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_attention_device(value)


class AttentionDeviceEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_busy_refuses_without_running_probe(self):
        from modiff.server import WebServer
        server = Mock(spec=WebServer)
        server.current_task = {"task_id": "other"}
        server.queued_tasks = {}
        with patch("modiff.attention_probe.probe_device_attention") as probe:
            response = await WebServer.runtime_attention_check(server, None)
        self.assertEqual(response.status, 409)
        probe.assert_not_called()

    async def test_probe_uses_graph_cache_lease_and_returns_measured_scope(self):
        import json
        from unittest.mock import AsyncMock
        from modiff.server import WebServer
        server = Mock(spec=WebServer)
        server.current_task = None
        server.queued_tasks = {}
        server._node_cache_lock = asyncio.Lock()
        server._with_action_lease = WebServer._with_action_lease.__get__(server)
        server._with_node_cache_lease = WebServer._with_node_cache_lease.__get__(server)
        server._strict_runtime_control_json = AsyncMock(return_value={"device": "cuda:0"})
        def probe(device):
            self.assertTrue(server._node_cache_lock.locked())
            return {"scope": "device_probe", "device": device}
        with patch("modiff.attention_probe.probe_device_attention", side_effect=probe):
            response = await WebServer.runtime_attention_check(server, None)
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.text)["scope"], "device_probe")
        self.assertFalse(server._node_cache_lock.locked())
