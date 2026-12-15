from unittest import TestCase
from unittest.mock import patch

from modiff.NodeBase import NodeBase
from modiff.huggingface_cluster_runtime import _assert_device
from modiff.server import WebServer
from modules.HuggingFaceTransformers import main as text


class MpsDeviceChoicesTests(TestCase):
    def test_catalog_keeps_declared_spelling_and_disables_unavailable_devices(self):
        server = WebServer(modules={}, work_dir=".", data_dir="data")
        for spelling in ("mps", "mps:0"):
            for available in (["cpu", "mps"], ["cpu"]):
                with (
                    self.subTest(spelling=spelling, available=available),
                    patch.object(server, "_available_runtime_devices", return_value=available),
                ):
                    field = {"options": {spelling: {"label": "Apple GPU"}, "mps:1": "Second device"}}
                    options = server.describe_node_params({"device": field})["device"]["options"]
                    self.assertEqual(set(options), {spelling, "mps:1", "cpu"})
                    self.assertEqual(options[spelling]["label"], "Apple GPU")
                    self.assertEqual(options[spelling]["compatibility"],
                                     "compatible" if "mps" in available else "incompatible")
                    self.assertEqual(options["mps:1"]["compatibility"], "incompatible")

    def test_executor_restores_saved_alias_for_device_fields_only(self):
        class SelectDevice(NodeBase):
            def execute(self, **values):
                self.received = values
                return {}

        module = ".".join(SelectDevice.__module__.split(".")[:-1])
        fields = {key: {"type": "string", "default": "cpu", "options": ["cpu", "mps:0"]}
                  for key in ("execution_device", "preset")}
        fields["custom_device"] = {"type": "int", "default": 1, "options": ["1", "2"]}
        with patch("modiff.NodeBase._module_map", return_value={module: {"SelectDevice": {"params": fields}}}):
            node = SelectDevice("saved-device")
            saved_inputs = {"execution_device": "mps", "preset": "cpu", "custom_device": "2"}
            node(**saved_inputs)
            self.assertEqual(node.received, {"execution_device": "mps:0", "preset": "cpu", "custom_device": 2})
            self.assertEqual(saved_inputs["execution_device"], "mps")
            node(**{**saved_inputs, "execution_device": "cpu:0"})
            self.assertEqual(node.received["execution_device"], "cpu")
            for changed in ({"execution_device": "mps:1"}, {"preset": "mps"},
                            {"execution_device": "cpu:1"}, {"preset": "cpu:0"}):
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "Invalid option"):
                    node(**{**saved_inputs, **changed})

    def test_cpu_choices_preserve_catalog_identity_and_execute_with_the_declared_spelling(self):
        class EdgeFilter(NodeBase):
            def execute(self, **values):
                self.received = values
                return {}

        module = ".".join(EdgeFilter.__module__.split(".")[:-1])
        server = WebServer(modules={}, work_dir=".", data_dir="data")
        fields = {"device": {"type": "string", "default": "cpu:0", "options": {"cpu:0": "CPU"}}}
        with (
            patch.object(server, "_available_runtime_devices", return_value=["cpu", "cpu:0"]),
            patch("modiff.NodeBase._module_map", return_value={module: {"EdgeFilter": {"params": fields}}}),
        ):
            options = server.describe_node_params(fields)["device"]["options"]
            self.assertEqual(list(options), ["cpu:0", "cpu"])
            for device in options:
                with self.subTest(device=device):
                    stage = EdgeFilter("edge-test")
                    stage(device=device)
                    self.assertEqual(stage.received["device"], "cpu:0")

    def test_transformers_accepts_either_spelling_only_for_a_discovered_mps_device(self):
        for devices in ({"cpu:0", "mps:0"}, {"cpu:0"}):
            with patch.object(text, "DEVICE_LIST", devices):
                for spelling in ("mps", "mps:0", "mps:1", "mps:-1", "cuda:1"):
                    with self.subTest(spelling=spelling, devices=devices):
                        if "mps:0" in devices and spelling in ("mps", "mps:0"):
                            self.assertEqual(text._normalized_device(spelling), "mps:0")
                        else:
                            with self.assertRaisesRegex(ValueError, "devices discovered"):
                                text._normalized_device(spelling)

    def test_expert_recipe_checks_both_spellings_against_the_physical_device(self):
        for spelling in ("mps", "mps:0"):
            with self.subTest(spelling=spelling):
                _assert_device({"device": spelling}, {"torch": {"mps_available": True}})
                with self.assertRaisesRegex(ValueError, "MPS device is unavailable"):
                    _assert_device({"device": spelling}, {"torch": {"mps_available": False}})
        with self.assertRaisesRegex(ValueError, "requested device is invalid"):
            _assert_device({"device": "mps:1"}, {"torch": {"mps_available": True}})
