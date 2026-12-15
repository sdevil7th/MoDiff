import importlib.util
import json
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.DiffusersAudio.main import Generate as _Generate  # noqa: E402,F401
from modiff.NodeBase import NodeBase, deep_equal, node_message_context  # noqa: E402


class NodeBaseDeepEqualTests(unittest.TestCase):
    def test_blank_optional_models_do_not_trigger_inventory_refresh(self):
        class Loader(NodeBase):
            def execute(self, **params):
                self.received = params
                return {}

        module = '.'.join(Loader.__module__.split('.')[:-1])
        definition = {module: {'Loader': {'params': {
            key: {'display': 'modelselect', 'type': 'string'}
            for key in ('model_id', 'conditioning_model_id')
        }}}}
        with (
            patch('modiff.NodeBase._module_map', return_value=definition),
            patch('modiff.NodeBase.modelstore') as store,
            patch('modiff.NodeBase._server') as server,
        ):
            store.is_hf_cached.side_effect = lambda name: name == 'example/model'
            store.is_local_cached.return_value = False
            node = Loader('optional-selector')
            for value in ('', {'source': 'local', 'value': ''}):
                node(model_id='example/model', conditioning_model_id=value)
                self.assertEqual(node.received['conditioning_model_id']['value'], '')
            store.update_hf.assert_not_called()
            store.update_local.assert_not_called()
            server.return_value.queue_message.assert_not_called()
            node(model_id='example/model', conditioning_model_id='example/guide')
            store.update_hf.assert_called_once_with()
            node(model_id='example/model', conditioning_model_id={'source': 'local', 'value': 'guide.safetensors'})
            store.update_local.assert_called_once_with()
            self.assertEqual([call.args[0]['type'] for call in server.return_value.queue_message.call_args_list],
                             ['hf_cache_update', 'local_cache_update'])

    def test_legacy_empty_multiple_selection_is_empty_without_accepting_invalid_options(self):
        class ComponentConsumer(NodeBase):
            def execute(self, **kwargs):
                self.received = kwargs['components']
                return {}

        module = '.'.join(ComponentConsumer.__module__.split('.')[:-1])
        definition = {module: {'ComponentConsumer': {'params': {
            'components': {'type': 'string', 'options': ['transformer', 'vae'],
                           'fieldOptions': {'multiple': True}, 'default': []},
        }}}}
        with patch('modiff.NodeBase._module_map', return_value=definition):
            for value in ('', [], None, ['transformer']):
                with self.subTest(value=value):
                    node = ComponentConsumer('legacy-empty-components')
                    supplied = {'components': value}
                    node(**supplied)
                    self.assertEqual(node.received, ['transformer'] if value == ['transformer'] else [])
                    self.assertEqual(supplied, {'components': value})
            for value in ('invalid', ' ', ['transformer', 'invalid']):
                with self.subTest(value=value):
                    node = ComponentConsumer('invalid-components')
                    with self.assertRaisesRegex(ValueError, 'Invalid option for components'):
                        node(components=value)
                    self.assertFalse(hasattr(node, 'received'))

    def test_declared_empty_option_and_single_selector_are_not_normalized_to_empty_lists(self):
        class SelectorConsumer(NodeBase):
            def execute(self, **kwargs):
                self.received = kwargs['choice']
                return {}

        module = '.'.join(SelectorConsumer.__module__.split('.')[:-1])
        for multiple in (False, True):
            with self.subTest(multiple=multiple):
                definition = {module: {'SelectorConsumer': {'params': {
                    'choice': {'type': 'string', 'options': ['', 'selected'],
                               'fieldOptions': {'multiple': multiple}, 'default': 'selected'},
                }}}}
                with patch('modiff.NodeBase._module_map', return_value=definition):
                    node = SelectorConsumer('declared-empty-option')
                    node(choice='')
                    self.assertEqual(node.received, '')

    def test_snapshot_bounds_branching_cycles_and_detects_nested_edits(self):
        from modiff.node_cache_identity import input_snapshot
        value = {'items': [1]}
        value['left'] = value
        value['right'] = value
        before = input_snapshot(value)
        self.assertEqual(input_snapshot(value), before)
        value['items'].append(2)
        self.assertNotEqual(input_snapshot(value), before)

    def test_cache_detects_in_place_inputs_and_replaced_implementation(self):
        import torch
        from PIL import Image

        class Consumer(NodeBase):
            def execute(self, **kwargs):
                self.calls += 1
                return {"result": self.calls}

        module = '.'.join(Consumer.__module__.split('.')[:-1])
        definition = {module: {'Consumer': {'skipParamsCheck': True, 'params': {}}}}
        with patch('modiff.NodeBase._module_map', return_value=definition):
            node = Consumer('consumer')
        node.calls = 0
        tensor = torch.zeros(2)
        array = np.zeros(2)
        image = Image.new('RGB', (2, 2))
        value = {'nested': [1], 'tensor': tensor, 'array': array, 'image': image}
        node(value=value)
        node(value=value)
        self.assertEqual(node.calls, 1)
        for mutate in (
            lambda: value['nested'].append(2), lambda: tensor.add_(1),
            lambda: array.fill(1), lambda: image.putpixel((0, 0), (1, 2, 3)),
        ):
            before = node.calls
            mutate()
            node(value=value)
            self.assertEqual(node.calls, before + 1)
            node(value=value)
            self.assertEqual(node.calls, before + 1)
        def replacement(self, **kwargs):
            self.calls += 1
            return {'result': 'new implementation'}
        with patch.object(Consumer, 'execute', replacement):
            self.assertEqual(node(value=value)['result'], 'new implementation')

    def test_optional_outputs_cache_success_but_not_failed_or_invalid_results(self):
        class OptionalNode(NodeBase):
            def execute(self, mode):
                self.calls += 1
                if self.fail:
                    raise ValueError('retry this execution')
                if self.invalid:
                    return {'wrong': None}
                return {'images': 1 if mode == 'image' else None,
                        'latents': 2 if mode == 'latent' else None}

        module = '.'.join(OptionalNode.__module__.split('.')[:-1])
        definition = {module: {'OptionalNode': {'params': {
            'mode': {'type': 'string'},
            'images': {'type': 'int', 'display': 'output'},
            'latents': {'type': 'int', 'display': 'output'},
        }}}}
        with patch('modiff.NodeBase._module_map', return_value=definition):
            node = OptionalNode('optional')
            node.calls, node.fail, node.invalid = 0, False, False
            for count, mode in enumerate(('image', 'latent'), 1):
                first = node(mode=mode)
                self.assertEqual(node(mode=mode), first)
                self.assertFalse(node._has_changed)
                self.assertEqual(node.calls, count)
            node.invalidate_cache()
            node.fail = True
            with self.assertRaisesRegex(RuntimeError, 'retry this execution'):
                node(mode='latent')
            node.fail = False
            node.invalid = True
            with self.assertRaisesRegex(ValueError, 'Output keys do not match'):
                node(mode='latent')
            node.invalid = False
            self.assertEqual(node(mode='latent')['latents'], 2)
            self.assertEqual(node.calls, 5)
            node(mode='latent')
            self.assertEqual(node.calls, 5)
            node.invalidate_cache()
            node(mode='latent')
            self.assertEqual(node.calls, 6)

    def test_zero_output_node_executes_once_even_with_empty_inputs(self):
        class EmptyNode(NodeBase):
            def execute(self):
                self.calls += 1
                return {}

        module = '.'.join(EmptyNode.__module__.split('.')[:-1])
        with patch('modiff.NodeBase._module_map', return_value={module: {'EmptyNode': {'params': {}}}}):
            node = EmptyNode('empty')
            node.calls = 0
            self.assertEqual(node(), {})
            self.assertEqual(node(), {})
            self.assertEqual(node.calls, 1)

    def test_invalid_selector_retains_value_and_fails_before_execution_instead_of_empty_container(self):
        class SelectorConsumer(NodeBase):
            def execute(self, **kwargs):
                raise AssertionError('An invalid selector must not reach model or tensor execution')

        module_name = '.'.join(SelectorConsumer.__module__.split('.')[:-1])
        for options in (['cpu:0', 'cuda:0'], {'cpu:0': {'label': 'CPU'}, 'cuda:0': {'label': 'GPU'}}):
            with self.subTest(options=options):
                definition = {module_name: {'SelectorConsumer': {'params': {
                    'device': {'type': 'string', 'options': options, 'default': 'cpu:0'},
                }}}}
                with patch('modiff.NodeBase._module_map', return_value=definition):
                    node = SelectorConsumer('invalid-selector')
                    for invalid in ('cpu:1', 'cuda:1', 'unknown'):
                        with self.subTest(device=invalid):
                            supplied = {'device': invalid}
                            with self.assertRaisesRegex(ValueError, 'Invalid option for device.*cpu:0'):
                                node(**supplied)
                            self.assertEqual(supplied, {'device': invalid})

    def test_device_selector_accepts_cpu_alias_without_rewriting_the_saved_input(self):
        class SelectorConsumer(NodeBase):
            def execute(self, device):
                self.received = device
                return {}

        module_name = '.'.join(SelectorConsumer.__module__.split('.')[:-1])
        for options in (['cpu:0', 'cuda:0'], {'cpu:0': {'label': 'CPU'}, 'cuda:0': {'label': 'GPU'}}):
            definition = {module_name: {'SelectorConsumer': {'params': {
                'device': {'type': 'string', 'options': options, 'default': 'cpu:0'},
            }}}}
            with patch('modiff.NodeBase._module_map', return_value=definition):
                for device in ('cpu', 'cpu:0', 'cuda:0'):
                    with self.subTest(options=options, device=device):
                        node = SelectorConsumer('declared-device')
                        supplied = {'device': device}
                        node(**supplied)
                        self.assertEqual(node.received, 'cpu:0' if device == 'cpu' else device)
                        self.assertEqual(supplied, {'device': device})

    def test_dispatch_captures_normalized_postprocessed_inputs_without_replaying_them(self):
        from modiff.server import WebServer

        processed, calls = [], []

        def select_seed(value, _params):
            processed.append(value)
            return value + 7

        class NumericConsumer(NodeBase):
            def execute(self, width, seed, prompt):
                calls.append((width, seed, list(prompt)))
                # A callback must not be able to rewrite its captured inputs.
                prompt.append("runtime mutation")
                return {"result": width}

        module_name = ".".join(NumericConsumer.__module__.split(".")[:-1])
        definition = {module_name: {"NumericConsumer": {"params": {
            "width": {"type": "int"}, "seed": {"type": "int", "postProcess": select_seed},
            "prompt": {"type": "string"}, "result": {"type": "int", "display": "output"},
        }}}}
        graph_node = {"module": module_name, "action": "NumericConsumer", "params": {
            "width": {"value": "1024"}, "seed": {"value": "42"}, "prompt": {"value": ["original"]},
        }}
        with patch("modiff.NodeBase._module_map", return_value=definition):
            server = object.__new__(WebServer)
            server.modules = definition
            server.current_task = {"task_id": "numeric-run", "attempt_index": 0}
            server.node_cache = {"generate": NumericConsumer("generate")}
            server.execute_node("generate", graph_node, "test", quiet=True)
        fields = server._resolved_input_records["generate"]["fields"]
        self.assertEqual(fields["width"]["value"], 1024)
        self.assertEqual(fields["seed"]["value"], 49)
        self.assertEqual(fields["prompt"]["value"], ["original"])
        self.assertEqual(processed, [42])
        self.assertEqual(calls, [(1024, 49, ["original"])])

    def test_cached_adapter_receipt_keeps_effective_values_not_unconsumed_form_fields(self):
        from modiff.server import WebServer

        calls = []

        class AdapterConsumer(NodeBase):
            def execute(self, **kwargs):
                values = {"width": int(kwargs["width"])}
                self.record_generation_inputs(values)
                calls.append(values)
                return {"result": values["width"]}

        module_name = ".".join(AdapterConsumer.__module__.split(".")[:-1])
        definition = {module_name: {"AdapterConsumer": {"skipParamsCheck": True, "params": {
            "width": {"type": "int"}, "height": {"type": "int"},
            "result": {"type": "int", "display": "output"},
        }}}}
        graph_node = {"module": module_name, "action": "AdapterConsumer", "params": {
            "width": {"value": "1024"}, "height": {"value": "unused"},
        }}
        with patch("modiff.NodeBase._module_map", return_value=definition):
            server = object.__new__(WebServer)
            server.modules = definition
            server.current_task = {"task_id": "first", "attempt_index": 0}
            server.node_cache = {"generate": AdapterConsumer("generate")}
            server.execute_node("generate", graph_node, "test", quiet=True)
            server.current_task = {"task_id": "cached", "attempt_index": 1}
            server.execute_node("generate", graph_node, "test", quiet=True)
        self.assertEqual(calls, [{"width": 1024}])
        self.assertEqual(server._resolved_input_records["generate"]["fields"], {
            "width": {"value": 1024, "source": "literal"},
        })

    def test_dispatch_captures_connected_generation_inputs_after_resolution_and_scopes_attempts(self):
        from modiff.server import WebServer

        class PromptConsumer(NodeBase):
            def execute(self, prompt):
                return {"result": prompt}

        module_name = ".".join(PromptConsumer.__module__.split(".")[:-1])
        definition = {module_name: {"PromptConsumer": {"params": {
            "prompt": {"type": "string"}, "result": {"type": "string", "display": "output"},
        }}}}
        graph_node = {"module": module_name, "action": "PromptConsumer", "params": {
            "prompt": {"value": "fallback", "sourceId": "text", "sourceKey": "output"},
        }}
        with patch("modiff.NodeBase._module_map", return_value=definition):
            server = object.__new__(WebServer)
            server.modules = definition
            server.current_task = {"task_id": "run", "attempt_index": 0}
            server.node_cache = {
                "text": SimpleNamespace(output={"output": "actually connected"}, _has_changed=True),
                "encode": PromptConsumer("encode"),
            }
            server.execute_node("encode", graph_node, "test", quiet=True)
            self.assertEqual(server.node_cache["encode"].output["result"], "actually connected")
            self.assertEqual(server._resolved_input_records["encode"]["fields"]["prompt"]["value"], "actually connected")
            self.assertEqual(server._resolved_input_records["encode"]["fields"]["prompt"]["source"], "connected")
            self.assertEqual(graph_node["params"]["prompt"]["value"], "fallback")
            server._resolved_input_records["prior-attempt"] = {}
            server.current_task["attempt_index"] = 1
            server.execute_node("encode", graph_node, "test", quiet=True, param_overrides={"prompt": "override"})
            self.assertEqual(server._resolved_input_context, ("run", 1))
            self.assertNotIn("prior-attempt", server._resolved_input_records)
            self.assertEqual(server._resolved_input_records["encode"]["fields"]["prompt"], {"value": "override", "source": "override"})

    def test_dynamic_node_messages_carry_workflow_ownership_and_target_the_originating_session(self):
        class DynamicNode(NodeBase):
            pass

        module_name = ".".join(DynamicNode.__module__.split(".")[:-1])
        definition = {module_name: {"DynamicNode": {"params": {}}}}
        with patch("modiff.NodeBase._module_map", return_value=definition):
            node = DynamicNode("dynamic-node")
        node._sid = "browser-session"
        messages = []
        current_server = SimpleNamespace(
            _current_dynamic_message_identity_payload=lambda: {
                "task_id": "graph-task",
                "workflow_tab_id": "graph-workflow",
                "workflow_canvas_epoch": 4,
            },
            queue_message=lambda message, sid=None: messages.append((message, sid)),
        )

        with patch("modiff.NodeBase._server", return_value=current_server):
            node.set_field_value({"dtype": "float16"})
            with node_message_context(
                {
                    "workflow_tab_id": "field-workflow",
                    "workflow_canvas_epoch": 9,
                }
            ):
                node.set_field_visibility({"dtype": True})

        graph_message, graph_sid = messages[0]
        self.assertEqual(graph_message["task_id"], "graph-task")
        self.assertEqual(graph_message["workflow_tab_id"], "graph-workflow")
        self.assertEqual(graph_message["workflow_canvas_epoch"], 4)
        self.assertEqual(graph_message["sid"], "browser-session")
        self.assertEqual(graph_sid, "browser-session")

        field_message, field_sid = messages[1]
        self.assertNotIn("task_id", field_message)
        self.assertEqual(field_message["workflow_tab_id"], "field-workflow")
        self.assertEqual(field_message["workflow_canvas_epoch"], 9)
        self.assertEqual(field_sid, "browser-session")

    def test_memory_manager_execution_without_node_identity_accepts_default_arguments(self):
        class BareNode(NodeBase):
            pass

        module_name = ".".join(BareNode.__module__.split(".")[:-1])
        definition = {module_name: {"BareNode": {"params": {}}}}
        with patch("modiff.NodeBase._module_map", return_value=definition):
            node = BareNode()

        self.assertEqual(node.mm_exec(lambda: "ok", "cpu"), "ok")
        self.assertEqual(
            node.mm_exec(
                lambda value, *, suffix: f"{value}{suffix}",
                "cpu",
                args=["run"],
                kwargs={"suffix": "-ok"},
            ),
            "run-ok",
        )

    def test_unchanged_deterministic_node_reuses_its_cached_output(self):
        class CachedNode(NodeBase):
            def __init__(self):
                self.execution_count = 0
                super().__init__("cached-node")

            def execute(self, value):
                self.execution_count += 1
                return {"result": value * 2}

        module_name = ".".join(CachedNode.__module__.split(".")[:-1])
        definition = {
            module_name: {
                "CachedNode": {
                    "params": {
                        "value": {"type": "int", "default": 0},
                        "result": {"type": "int", "display": "output"},
                    }
                }
            }
        }
        with patch("modiff.NodeBase._module_map", return_value=definition):
            node = CachedNode()
            self.assertEqual(node(value=4), {"result": 8})
            self.assertTrue(node._has_changed)
            self.assertEqual(node(value=4), {"result": 8})
            self.assertFalse(node._has_changed)
            self.assertEqual(node.execution_count, 1)
            self.assertEqual(node._cache_reason, "unchanged_inputs")
            self.assertEqual(node(value=5), {"result": 10})
            self.assertEqual(node._cache_reason, "inputs_changed")
            node.invalidate_cache()
            self.assertEqual(node(value=5), {"result": 10})
            self.assertEqual(node._cache_reason, "invalidated")
            self.assertTrue(node._has_changed)
            self.assertEqual(node.execution_count, 3)

    def test_changed_upstream_node_invalidates_consumer_of_same_mutable_object(self):
        from modiff.server import WebServer

        class ConsumerNode(NodeBase):
            def __init__(self, node_id):
                self.execution_count = 0
                super().__init__(node_id)

            def execute(self, pipeline):
                self.execution_count += 1
                return {"result": pipeline["adapter_scale"]}

        module_name = ".".join(ConsumerNode.__module__.split(".")[:-1])
        definition = {
            module_name: {
                "ConsumerNode": {
                    "params": {
                        "pipeline": {"type": "pipeline", "required": True},
                        "result": {"type": "float", "display": "output"},
                    }
                }
            }
        }
        pipeline = {"adapter_scale": 0.5}
        source = SimpleNamespace(
            _has_changed=True,
            module_name="modules.DiffusersImage",
            class_name="LoadAdapter",
            output={"pipeline": pipeline},
        )
        graph_node = {
            "module": module_name,
            "action": "ConsumerNode",
            "params": {
                "pipeline": {
                    "sourceId": "adapter",
                    "sourceKey": "pipeline",
                }
            },
        }

        with patch("modiff.NodeBase._module_map", return_value=definition):
            consumer = ConsumerNode("generate")
            server = object.__new__(WebServer)
            server.modules = definition
            server.node_cache = {"adapter": source, "generate": consumer}

            server.execute_node("generate", graph_node, "test", quiet=True)
            self.assertEqual(consumer.execution_count, 1)

            pipeline["adapter_scale"] = 0.8
            source._has_changed = True
            server.execute_node("generate", graph_node, "test", quiet=True)
            self.assertEqual(consumer.output, {"result": 0.8})
            self.assertEqual(consumer.execution_count, 2)

            source._has_changed = False
            server.execute_node("generate", graph_node, "test", quiet=True)
            self.assertEqual(consumer.execution_count, 2)

    def test_execute_node_replaces_a_document_local_id_with_the_current_action(self):
        from modiff.server import WebServer

        class PriorAction(NodeBase):
            def execute(self, value):
                return {"result": f"prior:{value}"}

        class CurrentAction(NodeBase):
            def execute(self, value):
                return {"result": f"current:{value}"}

        module_name = ".".join(CurrentAction.__module__.split(".")[:-1])
        definition = {
            module_name: {
                "PriorAction": {
                    "params": {
                        "value": {"type": "string", "default": ""},
                        "result": {"type": "string", "display": "output"},
                    }
                },
                "CurrentAction": {
                    "params": {
                        "value": {"type": "string", "default": ""},
                        "result": {"type": "string", "display": "output"},
                    }
                },
            }
        }
        graph_node = {
            "module": module_name,
            "action": "CurrentAction",
            "params": {"value": {"value": "selected"}},
        }

        with (
            patch("modiff.NodeBase._module_map", return_value=definition),
            patch(
                "modiff.server.import_module",
                return_value=SimpleNamespace(CurrentAction=CurrentAction),
            ),
            patch("modiff.server.assert_optional_runtime_ready"),
        ):
            prior = PriorAction("shared-node-id")
            server = object.__new__(WebServer)
            server.modules = definition
            server.node_cache = {"shared-node-id": prior}

            server.execute_node("shared-node-id", graph_node, "test", quiet=True)

        replacement = server.node_cache["shared-node-id"]
        self.assertIsInstance(replacement, CurrentAction)
        self.assertIsNot(replacement, prior)
        self.assertEqual(replacement.output, {"result": "current:selected"})

    def test_cache_ignored_semantic_change_reuses_resident_output_and_invalidates_consumer(self):
        from modiff.server import WebServer

        class ResidentLoader(NodeBase):
            cache_ignored_params = frozenset({"mode"})

            def __init__(self, node_id):
                self.execution_count = 0
                self.pipeline = {"mode": None}
                super().__init__(node_id)

            def __call__(self, **kwargs):
                result = super().__call__(**kwargs)
                result["pipeline"]["mode"] = kwargs["mode"]
                return result

            def execute(self, mode):
                self.execution_count += 1
                return {"pipeline": self.pipeline}

        class ContractConsumer(NodeBase):
            def __init__(self, node_id):
                self.execution_count = 0
                super().__init__(node_id)

            def execute(self, pipeline):
                self.execution_count += 1
                return {"result": pipeline["mode"]}

        module_name = ".".join(ResidentLoader.__module__.split(".")[:-1])
        definition = {
            module_name: {
                "ResidentLoader": {
                    "params": {
                        "mode": {"type": "string", "default": "generate"},
                        "pipeline": {"type": "pipeline", "display": "output"},
                    }
                },
                "ContractConsumer": {
                    "params": {
                        "pipeline": {"type": "pipeline", "required": True},
                        "result": {"type": "string", "display": "output"},
                    }
                },
            }
        }
        graph_node = {
            "module": module_name,
            "action": "ContractConsumer",
            "params": {
                "pipeline": {
                    "sourceId": "loader",
                    "sourceKey": "pipeline",
                }
            },
        }

        with patch("modiff.NodeBase._module_map", return_value=definition):
            loader = ResidentLoader("loader")
            consumer = ContractConsumer("consumer")
            server = object.__new__(WebServer)
            server.modules = definition
            server.node_cache = {"loader": loader, "consumer": consumer}

            first = loader(mode="generate")
            server.execute_node("consumer", graph_node, "test", quiet=True)
            self.assertTrue(loader._has_changed)
            self.assertEqual(loader.execution_count, 1)
            self.assertEqual(consumer.output, {"result": "generate"})

            second = loader(mode="edit")
            server.execute_node("consumer", graph_node, "test", quiet=True)
            self.assertIs(first["pipeline"], second["pipeline"])
            self.assertTrue(loader._has_changed)
            self.assertEqual(loader.execution_count, 1)
            self.assertTrue(consumer._has_changed)
            self.assertEqual(consumer.execution_count, 2)
            self.assertEqual(consumer.output, {"result": "edit"})

            third = loader(mode="edit")
            server.execute_node("consumer", graph_node, "test", quiet=True)
            self.assertIs(second["pipeline"], third["pipeline"])
            self.assertFalse(loader._has_changed)
            self.assertEqual(loader.execution_count, 1)
            self.assertFalse(consumer._has_changed)
            self.assertEqual(consumer.execution_count, 2)

    def test_typed_numeric_value_matches_string_keyed_option_contract(self):
        class NumericOptionNode(NodeBase):
            def execute(self, sample_rate):
                return {"result": sample_rate}

        module_name = ".".join(NumericOptionNode.__module__.split(".")[:-1])
        definition = {
            module_name: {
                "NumericOptionNode": {
                    "params": {
                        "sample_rate": {
                            "type": "int",
                            "default": 48000,
                            "options": {
                                "44100": "44.1 kHz",
                                "48000": "48 kHz",
                            },
                        },
                        "result": {"type": "int", "display": "output"},
                    }
                }
            }
        }

        with patch("modiff.NodeBase._module_map", return_value=definition):
            node = NumericOptionNode("numeric-option-node")
            self.assertEqual(node(sample_rate=44100), {"result": 44100})
            self.assertEqual(node.params["sample_rate"], 44100)

    def test_structured_model_selection_preserves_typed_receipt_metadata(self):
        class ModelSelectionNode(NodeBase):
            def execute(self, model_id):
                return {"result": model_id}

        module_name = ".".join(ModelSelectionNode.__module__.split(".")[:-1])
        definition = {
            module_name: {
                "ModelSelectionNode": {
                    "params": {
                        "model_id": {
                            "type": "string",
                            "display": "modelselect",
                            "fieldOptions": {"noValidation": True, "sources": ["hub"]},
                        },
                        "result": {"type": "object", "display": "output"},
                    }
                }
            }
        }
        selection = {
            "source": "hub",
            "value": "nateraw/real-esrgan/RealESRGAN_x2plus.pth",
            "revision": "42efb9c3eeed1f5c0c8a626cf5f7f4481dfbb094",
            "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
            "byteSize": 67_061_725,
        }

        with (
            patch("modiff.NodeBase._module_map", return_value=definition),
            patch("modiff.NodeBase.modelstore.is_hf_cached", return_value=True),
        ):
            node = ModelSelectionNode("model-selection-node")
            self.assertEqual(node(model_id=selection), {"result": selection})
            self.assertIsInstance(node.params["model_id"]["byteSize"], int)

    def test_pipeline_callback_without_node_identity_preserves_diffusers_kwargs(self):
        node = _Generate()
        callback_kwargs = {"latents": object()}
        self.assertIs(node.pipe_callback(object(), 0, None, callback_kwargs), callback_kwargs)

    def test_pipeline_callback_interrupts_at_the_completed_step_boundary(self):
        node = _Generate("interrupt-test")
        node._interrupt = True
        pipe = type("Pipeline", (), {"_interrupt": False, "_num_timesteps": 30})()

        with self.assertRaisesRegex(InterruptedError, "after the current model step"):
            node.pipe_callback(pipe, 2, None, {})

        self.assertTrue(pipe._interrupt)

    def test_pipeline_callback_stops_at_the_configured_runtime_limit(self):
        node = _Generate("runtime-limit-test")
        pipe = type("Pipeline", (), {"_interrupt": False, "_num_timesteps": 30})()
        task = {
            "started_at": time.time() - 120,
            "runtimeHints": {"maxRuntimeSeconds": 60},
        }

        with (
            patch("modiff.NodeBase._server", return_value=SimpleNamespace(current_task=task)),
            self.assertRaisesRegex(TimeoutError, "configured 60 second runtime limit"),
        ):
            node.pipe_callback(pipe, 2, None, {})

        self.assertTrue(pipe._interrupt)

    def test_pipeline_callback_eta_uses_measured_step_intervals(self):
        node = _Generate("eta-test")
        pipe = type("Pipeline", (), {"_interrupt": False, "_num_timesteps": 40})()
        task = {"started_at": 1, "runtimeHints": {}}

        with (
            patch("modiff.NodeBase._server", return_value=SimpleNamespace(current_task=task)),
            patch("modiff.NodeBase.time.time", side_effect=[100.0, 700.0]),
            patch.object(node, "progress") as progress,
        ):
            node.pipe_callback(pipe, 0, None, {})
            node.pipe_callback(pipe, 1, None, {})

        first = progress.call_args_list[0]
        self.assertIsNone(first.kwargs["average_step_seconds"])
        self.assertIsNone(first.kwargs["eta_seconds"])
        second = progress.call_args_list[1]
        self.assertEqual(second.kwargs["average_step_seconds"], 600.0)
        self.assertEqual(second.kwargs["eta_seconds"], 22_800.0)

    def test_sequence_progress_context_preserves_shot_local_cfg_cutoff(self):
        node = _Generate("sequence-cfg-test")
        node._progress_started_at = 100.0
        pipe = SimpleNamespace(_num_timesteps=2, _cfg_cutoff_step=0.5, _guidance_scale=5.0)
        payload = {"prompt_embeds": ["negative", "positive"], "pooled_prompt_embeds": ["negative", "positive"]}
        with (
            patch("modiff.NodeBase._server", return_value=SimpleNamespace(current_task={})),
            patch("modiff.NodeBase.time.time", return_value=150.0),
            patch.object(node, "progress") as progress,
        ):
            self.assertIs(node.pipe_callback(
                pipe, 1, None, payload, progress_step_offset=2,
                progress_total_steps=6, progress_message="Shot 2/3: denoising 2/2",
            ), payload)
        self.assertEqual(pipe._guidance_scale, 0.0)
        self.assertEqual(payload["prompt_embeds"], ["positive"])
        self.assertEqual(payload["pooled_prompt_embeds"], ["positive"])
        self.assertEqual(progress.call_args.kwargs["current_step"], 4)
        self.assertEqual(progress.call_args.kwargs["total_steps"], 6)
        self.assertEqual(progress.call_args.kwargs["message"], "Shot 2/3: denoising 2/2")

    @unittest.skipUnless(
        importlib.util.find_spec("transformers"),
        "requires the staged optional Transformers runtime",
    )
    def test_diffusers_loader_progress_reports_components_and_nested_shards(self):
        from transformers import core_model_loading
        from diffusers.utils import logging as diffusers_logging
        from transformers.utils import logging as transformers_logging

        class LoaderNode(NodeBase):
            pass

        module_name = ".".join(LoaderNode.__module__.split(".")[:-1])
        definition = {
            module_name: {
                "LoaderNode": {
                    "params": {},
                }
            }
        }
        original_tqdm = diffusers_logging.tqdm
        original_transformers_tqdm = transformers_logging.tqdm
        original_core_loading_tqdm = core_model_loading.tqdm
        with patch("modiff.NodeBase._module_map", return_value=definition):
            node = LoaderNode("loader-progress")

        with patch.object(node, "progress") as progress:
            with node.diffusers_loading_progress():
                background = threading.Thread(
                    target=lambda: list(
                        diffusers_logging.tqdm(
                            [object()],
                            desc="Background model download",
                            disable=True,
                        )
                    )
                )
                background.start()
                background.join()
                for component in diffusers_logging.tqdm(
                    [("transformer", object()), ("vae", object())],
                    desc="Loading pipeline components...",
                    disable=True,
                ):
                    if component[0] == "transformer":
                        with diffusers_logging.tqdm(
                            total=2,
                            desc="Loading checkpoint shards",
                            disable=True,
                        ) as shard_progress:
                            shard_progress.update(1)
                            shard_progress.update(1)
                        with core_model_loading.tqdm(
                            total=2,
                            desc="Loading weights",
                            disable=True,
                        ) as weight_progress:
                            weight_progress.update(1)
                            weight_progress.update(1)

        self.assertIs(diffusers_logging.tqdm, original_tqdm)
        self.assertIs(transformers_logging.tqdm, original_transformers_tqdm)
        self.assertIs(core_model_loading.tqdm, original_core_loading_tqdm)
        messages = [call.kwargs["message"] for call in progress.call_args_list]
        self.assertIn("Loading pipeline component 1/2: transformer", messages)
        self.assertIn("Loading checkpoint shards 1/2", messages)
        self.assertIn("Loading checkpoint shards 2/2", messages)
        self.assertIn("Loading weights 1/2", messages)
        self.assertIn("Loading weights 2/2", messages)
        self.assertIn("Loading pipeline component 2/2: vae", messages)
        self.assertFalse(any("Background model download" in message for message in messages))
        values = [call.args[0] for call in progress.call_args_list]
        self.assertEqual(values, sorted(values))
        self.assertLessEqual(max(values), 99)
        shard_call = next(
            call
            for call in progress.call_args_list
            if call.kwargs["message"] == "Loading weights 2/2"
        )
        self.assertEqual(shard_call.kwargs["current_step"], 2)
        self.assertEqual(shard_call.kwargs["total_steps"], 2)
        self.assertEqual(shard_call.kwargs["phase"], "shard_loading")
        component_call = next(
            call
            for call in progress.call_args_list
            if call.kwargs["message"] == "Loading pipeline component 2/2: vae"
        )
        self.assertEqual(component_call.kwargs["phase"], "component_loading")

    def test_fast_weight_loading_bounds_updates_but_keeps_initial_and_terminal_counts(self):
        from modiff.NodeBase import _StructuredLoadingProgress

        for iterable in (True, False):
            with self.subTest(iterable=iterable):
                reports = []
                bar = range(1000) if iterable else SimpleNamespace(n=0, update=lambda _amount: None)
                progress = _StructuredLoadingProgress(
                    bar,
                    lambda value, message, current, total: reports.append((value, current, total)),
                    description="Loading weights",
                    total=1000,
                )
                with patch("modiff.NodeBase.time.monotonic", return_value=10.0):
                    if iterable:
                        self.assertEqual(list(progress), list(range(1000)))
                    else:
                        for _ in range(1000):
                            progress.update(1)
                self.assertEqual(reports[0][1], 0 if iterable else 1)
                self.assertEqual(reports[-1], (99, 1000, 1000))
                self.assertLessEqual(len(reports), 3, "Rapid weight updates must not flood the browser.")

    def test_loading_progress_reports_latest_count_after_interval_and_always_finishes(self):
        from modiff.NodeBase import _StructuredLoadingProgress

        reports = []
        progress = _StructuredLoadingProgress(
            SimpleNamespace(n=0, update=lambda _amount: None),
            lambda value, message, current, total: reports.append(current),
            description="Loading weights", total=5,
        )
        with patch("modiff.NodeBase.time.monotonic", side_effect=[10.0, 10.1, 10.3, 10.31]):
            progress.update(1)
            progress.update(1)
            progress.update(1)
            progress.update(2)
        self.assertEqual(reports, [1, 3, 5])

    def test_structured_loader_progress_publishes_count_finalized_on_close(self):
        from modiff.NodeBase import _StructuredLoadingProgress

        class CloseFinalizingBar:
            desc = "Loading checkpoint shards"
            n = 4
            total = 5

            def close(self):
                self.n = self.total
                return None

        reports = []
        progress = _StructuredLoadingProgress(
            CloseFinalizingBar(),
            lambda value, message, current, total: reports.append((value, message, current, total)),
        )

        progress.close()

        self.assertEqual(reports[-1], (99, "Loading checkpoint shards 5/5", 5, 5))

    def test_structured_loader_progress_names_outer_model_component(self):
        from diffusers.utils import logging as diffusers_logging
        from modiff.NodeBase import _StructuredLoadingProgress

        reports = []
        progress = _StructuredLoadingProgress(
            diffusers_logging.tqdm(["transformer"], disable=True),
            lambda value, message, current, total: reports.append((value, message, current, total)),
            description="Loading model components",
            total=1,
        )

        list(progress)

        self.assertIn((0, "Loading model component 1/1: transformer", 1, 1), reports)

    def test_nested_audio_arrays_compare_without_image_attributes(self):
        left = {"audio": {"samples": np.zeros((2, 480), dtype=np.float32), "sample_rate": 48000}}
        right = {"audio": {"samples": np.zeros((2, 480), dtype=np.float32), "sample_rate": 48000}}

        self.assertTrue(deep_equal(left, right))

        right["audio"]["samples"][0, 10] = 0.5
        self.assertFalse(deep_equal(left, right))

    def test_direct_node_base_imports_preserve_complete_module_registry(self):
        script = """
import json
import tempfile
from modiff.custom_extensions import ExtensionStore

# This is a cold built-in registry test. It must not execute or disable the
# operator's approved extensions when the child has only the base runtime.
directory = tempfile.TemporaryDirectory(prefix='modiff-registry-test-')
original_init = ExtensionStore.__init__
def isolated_init(self, root=None):
    original_init(self, root if root is not None else directory.name)
ExtensionStore.__init__ = isolated_init

from modiff.NodeBase import NodeBase
import modules
assert not any(name.startswith('custom.') for name in modules.MODULE_MAP)
print(json.dumps({
    "module_count": len(modules.MODULE_MAP),
    "node_count": modules.total_nodes,
    "recomputed_node_count": sum(len(nodes) for nodes in modules.MODULE_MAP.values()),
    "module_names": sorted(modules.MODULE_MAP),
}))
directory.cleanup()
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["module_count"], len(payload["module_names"]))
        self.assertEqual(payload["node_count"], payload["recomputed_node_count"])
        self.assertGreater(payload["node_count"], 0)
        self.assertTrue(
            {"modules.DiffusersImage", "modules.ModularDiffusers"}.issubset(payload["module_names"])
        )

    def test_startup_registry_count_includes_enabled_extensions(self):
        script = """
from modiff.custom_extensions import ExtensionStore
def load_fixture(self, registry):
    registry['custom.RegistryCountFixture'] = {'First': {}, 'Second': {}}
ExtensionStore.load_enabled = load_fixture
from modiff.NodeBase import NodeBase
import modules
assert len(modules.MODULE_MAP['custom.RegistryCountFixture']) == 2
assert modules.total_nodes == sum(len(nodes) for nodes in modules.MODULE_MAP.values())
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
