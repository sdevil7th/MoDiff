import unittest
from unittest.mock import patch

import modules
from modiff.server import WebServer


class RuntimeOptionCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = WebServer(modules=modules.MODULE_MAP, work_dir=".", data_dir="data")

    def test_every_registered_option_has_a_descriptor_and_declared_default(self):
        malformed = []
        invalid_defaults = []
        # Catalog integrity must not depend on the CI host's accelerator or
        # optional packages. Runtime compatibility is covered separately by
        # test_runtime_status.py.
        with patch.object(self.server, "_runtime_choice_compatibility", return_value=(True, None)):
            for module, actions in self.server.modules.items():
                for action, values in actions.items():
                    params = self.server.describe_node_params(values.get("params", {}))
                    for field_name, field in params.items():
                        options = field.get("options") if isinstance(field, dict) else None
                        if not isinstance(options, (list, dict)):
                            continue
                        entries = list(options.values()) if isinstance(options, dict) else options
                        descriptors = [
                            entry
                            for entry in entries
                            if isinstance(entry, dict) and entry.get("schemaVersion") == 1
                        ]
                        for descriptor in descriptors:
                            if descriptor.get("value") == "[object Object]" or str(
                                descriptor.get("label", "")
                            ).startswith("['"):
                                malformed.append(f"{module}.{action}.{field_name}")

                        default = field.get("default")
                        defaults = default if isinstance(default, list) else [default]
                        for item in defaults:
                            if item in (None, "") or not descriptors:
                                continue
                            selected = next(
                                (descriptor for descriptor in descriptors if descriptor.get("value") == str(item)),
                                None,
                            )
                            if selected is None:
                                invalid_defaults.append(f"{module}.{action}.{field_name}={item}")

        self.assertEqual(malformed, [])
        self.assertEqual(invalid_defaults, [])

    def test_every_live_node_option_uses_the_validator_supported_container_contract(self):
        malformed = []
        for module, actions in self.server.modules.items():
            for action, values in actions.items():
                for field_name, field in values.get("params", {}).items():
                    if not isinstance(field, dict) or "options" not in field:
                        continue
                    if not isinstance(field["options"], (list, dict)):
                        malformed.append(f"{module}.{action}.{field_name}")
        self.assertEqual(malformed, [])

    def test_runtime_option_scope_is_server_owned_and_keeps_dynamic_providers_separate(self):
        params = {
            "device": {"type": "string", "options": ["cpu"]},
            "dtype": {"type": "string", "options": ["float32", "float16"]},
            "attention_backend": {"options": ["auto", "_native_efficient"]},
            "model": {"options": ["first"], "runtimeOptions": "choices"},
            "empty": {"runtimeOptions": "choices"},
            "provided": {"options": ["first"], "optionsSource": {}, "runtimeOptions": "choices"},
        }
        with patch.object(self.server, "_available_runtime_devices", return_value=["cpu", "cuda:0"]):
            described = self.server.describe_node_params(params)
        self.assertEqual(described["device"]["runtimeOptions"], "choices")
        self.assertEqual(described["dtype"]["runtimeOptions"], "availability")
        self.assertEqual(described["attention_backend"]["runtimeOptions"], "availability")
        self.assertNotIn("runtimeOptions", described["model"])
        self.assertNotIn("runtimeOptions", described["empty"])
        self.assertNotIn("runtimeOptions", described["provided"])
        self.assertEqual(params["model"]["runtimeOptions"], "choices")
        self.assertEqual([row["value"] for row in described["device"]["options"]], ["cpu", "cuda:0"])

    def test_scoped_attention_is_live_only_on_the_execution_recipe(self):
        from modiff.attention_observation import SCOPED_ATTENTION_BACKENDS
        from modiff.server import RUNTIME_ATTENTION_BACKENDS

        actions = self.server.modules["modules.DiffusersRuntime"]
        authored = actions["DiffusersExecutionRecipe"]["params"]
        options = {name: {"available": name == "mps_slice_4", "reason": "Wrong device"}
                   for name in SCOPED_ATTENTION_BACKENDS}
        for capabilities in ({}, {"attention_backends": options}):
            with patch.object(self.server, "_runtime_choice_capabilities", return_value=capabilities):
                field = self.server.describe_node_params(authored)["attention_backend"]
                self.assertEqual(field["runtimeOptions"], "choices")
                rows = {row["value"]: row["compatibility"] for row in field["options"]}
                for name in SCOPED_ATTENTION_BACKENDS:
                    self.assertIn(name, RUNTIME_ATTENTION_BACKENDS)
                    self.assertEqual(rows[name], "compatible" if capabilities and name == "mps_slice_4"
                                     else "incompatible")
                    self.assertNotIn(name, actions["ApplyPipelineRuntimeConfig"]["params"]["attention_backend"]["options"])


if __name__ == "__main__":
    unittest.main()
