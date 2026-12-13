"""Ordinary stage drafts must use the reviewed runtime's actual wires."""

import unittest
from unittest.mock import patch

from modules import MODULE_MAP
from modiff.operation_catalog import build_operation_catalog


class OperationStarterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contracts, _ = build_operation_catalog(MODULE_MAP, [], catalog_resolver=lambda: {})

    def resolve(self, pipeline, task):
        from modiff.operation_starters import resolve_operation_starter

        return resolve_operation_starter(MODULE_MAP, self.contracts, {"pipelineClass": pipeline, "task": task})

    def test_raw_model_cards_are_pinned_before_field_actions(self):
        from copy import deepcopy

        from modiff.model_artifact_catalog import require_catalog_revision
        from modiff.server import WebServer

        server = object.__new__(WebServer)
        action = "LoadPipeline"
        for module in ("modules.DiffusersVideo", "modules.DiffusersImage", "modules.DiffusersAudio"):
            with self.subTest(module=module):
                definition = MODULE_MAP[module][action]
                prior = deepcopy(definition["params"]["revision"])
                fields = server._describe_registered_node(module, action, definition)["params"]
                repo = fields["model_id"]["value"]["value"]
                self.assertEqual(fields["revision"].get("value"), require_catalog_revision(repo))
                self.assertEqual(definition["params"]["revision"], prior)
                # Only a fresh, unbound library card should receive this default.
                bound = server._describe_registered_node(module, action, {**definition, "operation": {}})
                self.assertEqual(bound["params"]["revision"].get("value"), prior.get("value"))
                for source, pinned in (("local", ""), ("hub", "a" * 40)):
                    changes = deepcopy(definition["params"])
                    changes["model_id"]["value"]["source"] = source
                    changes["revision"]["value"] = pinned
                    described = server._describe_registered_node(module, action, {**definition, "params": changes})
                    self.assertEqual(described["params"]["revision"]["value"], pinned)

    def test_new_sdxl_starter_and_library_loader_choose_supported_device_offload(self):
        from modiff.operation_starters import resolve_operation_starter
        from modiff.server import WebServer

        module = "modules.ModularDiffusers"
        action = "ModelsLoader"
        definition = MODULE_MAP[module][action]
        server = object.__new__(WebServer)
        for device, mode, enabled in (("mps:0", "none", False), ("mps", "none", False),
                                      ("cpu:0", "model_cpu", True), ("xpu:0", "model_cpu", True),
                                      ("cuda:0", "model_cpu", True)):
            with self.subTest(device=device), patch.dict(definition["params"]["device"], value=device):
                starter = resolve_operation_starter(MODULE_MAP, self.contracts, {
                    "pipelineClass": "StableDiffusionXLModularPipeline", "task": "text_to_image",
                    "executionProfileId": "sdxl-base:modular",
                })
                loader = next(node for node in starter["nodes"] if node["action"] == action)
                self.assertEqual(loader["values"].get("offload_mode", loader["params"]["offload_mode"]["value"]), mode)
                self.assertIs(loader["values"].get("auto_offload", loader["params"]["auto_offload"]["value"]), enabled)
                for fields in (loader["params"], server._describe_registered_node(module, action, definition)["params"]):
                    self.assertEqual(fields["offload_mode"]["value"], mode)
                    self.assertIs(fields["auto_offload"]["value"], enabled)
                self.assertEqual(definition["params"]["offload_mode"]["value"], "model_cpu")
                self.assertIs(definition["params"]["auto_offload"]["value"], True)

    def test_fresh_offload_does_not_override_fixed_bindings_or_offer_unsupported_placement(self):
        from modiff.operation_catalog import fresh_device_offload_defaults

        module = "modules.ModularDiffusers"
        params = {"device": {"value": "mps:0"}, "auto_offload": {"value": True},
                  "offload_mode": {"value": "model_cpu", "options": ["none", "model_cpu"]}}
        for binding in ({"auto_offload": True}, {"offload_mode": "model_cpu"}):
            self.assertEqual(fresh_device_offload_defaults(module, params, binding), {})
        self.assertEqual(fresh_device_offload_defaults("modules.UserExtension", params), {})
        params["offload_mode"]["options"] = ["model_cpu"]
        self.assertEqual(fresh_device_offload_defaults(module, params), {})

        from modiff.operation_starters import resolve_operation_starter

        loader = MODULE_MAP["modules.DiffusersImage"]["LoadPipeline"]
        with patch.dict(loader["params"]["device"], value="mps:0"):
            starter = resolve_operation_starter(MODULE_MAP, self.contracts, {
                "pipelineClass": "FluxPipeline", "task": "text_to_image", "executionProfileId": "flux-dev:direct",
            })
        bound = next(n for n in starter["nodes"] if n["action"] == "LoadPipeline")["params"]
        self.assertEqual(bound["offload_mode"]["value"], "model_cpu")
        self.assertIs(bound["auto_offload"]["value"], True)

    def test_reference_edit_starters_retain_both_declared_wrapper_binding_edges(self):
        from modiff.operation_starters import resolve_operation_starter
        from modules.ModularDiffusers import modular_utils
        registry = modular_utils._get_registry_instance()
        configs = registry.get_all()
        names = {owner.__name__ for owner in configs}
        # Schema-only identity fixtures on the ordinary release; never model classes.
        for name, config in (('Flux3ModularPipeline', modular_utils.FLUX_3_PIPELINE_CONFIG),
                             ('Flux3DistilledModularPipeline', modular_utils.FLUX_3_DISTILLED_PIPELINE_CONFIG)):
            if name not in names:
                configs[type(name, (), {})] = config
        def resolve(pipeline, task):
            profile = ('flux3-klein-base:official-provider:v1' if pipeline == 'Flux3ModularPipeline'
                       else 'flux3-klein:official-provider:v1')
            return resolve_operation_starter(MODULE_MAP, contracts, {
                'pipelineClass': pipeline, 'task': task, 'executionProfileId': profile,
            })
        with patch.object(registry, 'get_all', return_value=configs), patch(
            'modiff.diffusers_evaluation_runtime.selected_diffusers_evaluation_authoring_profile_ids',
            return_value=('flux3-klein-base:modular', 'flux3-klein:modular'),
        ):
            contracts, _ = build_operation_catalog(MODULE_MAP, [], catalog_resolver=lambda: {})
            # A stale E authoring selector cannot revive a retired ID for a new graph.
            for pipeline, retired in (
                ('Flux3ModularPipeline', 'flux3-klein-base:modular'),
                ('Flux3DistilledModularPipeline', 'flux3-klein:modular'),
            ):
                with self.subTest(retired=retired), self.assertRaisesRegex(ValueError, 'public authoring replacement'):
                    resolve_operation_starter(MODULE_MAP, contracts, {
                        'pipelineClass': pipeline, 'task': 'edit_image', 'executionProfileId': retired,
                    })
            self._assert_reference_edit_starter_bindings(resolve)

    def _assert_reference_edit_starter_bindings(self, resolve):
        from modiff.operation_catalog import operation_port_compatibility
        for pipeline in ('Flux3ModularPipeline', 'Flux3DistilledModularPipeline'):
            with self.subTest(pipeline=pipeline), patch(
                'modiff.NodeBase.NodeBase.__init__', side_effect=AssertionError('constructed')
            ), patch('socket.socket.connect', side_effect=AssertionError('network')):
                starter = resolve(pipeline, 'edit_image')
                nodes = {node['operation']['operationId']: node for node in starter['nodes']}
                self.assertEqual(starter['workflowId'], 'image_conditioned')
                for target in ('diffusion.encode_prompt', 'diffusion.denoise'):
                    expected = {'source': 'diffusion.encode_image', 'sourceHandle': 'reference_binding',
                                'target': target, 'targetHandle': 'reference_binding'}
                    self.assertIn(expected, starter['edges'])
                    output = next(port for port in nodes['diffusion.encode_image']['operation']['ports']
                                  if port['name'] == 'reference_binding')
                    input_ = next(port for port in nodes[target]['operation']['ports']
                                  if port['name'] == 'reference_binding')
                    self.assertEqual(operation_port_compatibility(output, input_), 'runtime_validation')
                    self.assertEqual(input_['semantics']['scope'], pipeline)
                    self.assertEqual(input_['types'], ['reference_conditioning'])
                text = resolve(pipeline, 'text_to_image')
                self.assertFalse(any(edge['sourceHandle'] == 'reference_binding' for edge in text['edges']))
                for selected in (starter, text):
                    guiders = [node for node in selected['nodes'] if node['action'] == 'Guider']
                    if pipeline == 'Flux3ModularPipeline':
                        self.assertEqual(len(guiders), 1)
                        self.assertEqual(guiders[0]['values']['model_type'], pipeline)
                        self.assertEqual(guiders[0]['values']['guidance_scale'], 3.5)
                        self.assertEqual(guiders[0]['params']['guider']['value'], 'ClassifierFreeGuidance')
                        self.assertIn({'source': 'diffusion.guidance', 'sourceHandle': 'guider_out',
                                       'target': 'diffusion.denoise', 'targetHandle': 'guider'}, selected['edges'])
                    else:
                        self.assertEqual(guiders, [])

    def test_exact_profile_selects_shared_pipeline_model_without_constructing_nodes(self):
        from modiff.operation_starters import resolve_operation_starter
        from modiff.diffusers_profiles import resolve_execution_profiles_for_loader

        for identity, repository in (
            ("flux-schnell:direct", "black-forest-labs/FLUX.1-schnell"),
            ("flux-krea:direct", "black-forest-labs/FLUX.1-Krea-dev"),
        ):
            with (
                self.subTest(profile=identity),
                patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("constructed")),
            ):
                result = resolve_operation_starter(
                    MODULE_MAP,
                    self.contracts,
                    {
                        "pipelineClass": "FluxPipeline",
                        "task": "text_to_image",
                        "executionProfileId": identity,
                    },
                )
                loader = result["nodes"][0]
                self.assertEqual(loader["params"]["model_id"]["value"], {"source": "hub", "value": repository})
                self.assertRegex(loader["params"]["revision"]["value"], r"^[0-9a-f]{40}$")
                profiles, reason = resolve_execution_profiles_for_loader(
                    loader["module"], loader["action"], loader["values"]
                )
                self.assertIsNone(reason)
                self.assertEqual([p.id for p in profiles], [identity])
                self.assertNotIn("executionProfileId", result, "Keep the existing response envelope compatible")

    def test_connected_guider_hides_unused_denoise_guidance(self):
        from modiff.operation_starters import resolve_operation_starter

        for profile in ("sdxl-base:modular", "sdxl-pag:modular", "sdxl-turbo:modular"):
            with self.subTest(profile=profile):
                result = resolve_operation_starter(MODULE_MAP, self.contracts, {
                    "pipelineClass": "StableDiffusionXLModularPipeline",
                    "task": "text_to_image", "executionProfileId": profile,
                })
                nodes = {node["operation"]["operationId"]: node for node in result["nodes"]}
                edges = [edge for edge in result["edges"] if edge["targetHandle"] == "guider"]
                self.assertTrue(edges)
                for edge in edges:
                    self.assertTrue(nodes[edge["target"]]["params"]["guidance_scale"]["hidden"])
                if profile == "sdxl-turbo:modular":
                    guidance = nodes[edges[0]["source"]]["params"]["guidance_scale"]
                    self.assertEqual(guidance["value"], 0)
                    self.assertEqual(guidance["min"], 0)

    def test_profile_selection_rejects_unrelated_unknown_and_invalid_identities(self):
        from modiff.operation_starters import resolve_operation_starter

        for identity in ("ace-step-audio:direct", "unknown", [], None, " flux-dev:direct"):
            with self.subTest(profile=identity), self.assertRaises(ValueError):
                resolve_operation_starter(
                    MODULE_MAP,
                    self.contracts,
                    {
                        "pipelineClass": "FluxPipeline",
                        "task": "text_to_image",
                        "executionProfileId": identity,
                    },
                )

    def test_exact_artifact_variant_binds_without_model_construction(self):
        from modiff.operation_starters import resolve_operation_starter
        selection = {
            "pipelineClass": "FluxModularPipeline", "task": "text_to_image",
            "executionProfileId": "flux-dev:modular", "repository": "black-forest-labs/FLUX.1-dev-FP8",
        }
        with patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("constructed")):
            result = resolve_operation_starter(MODULE_MAP, self.contracts, selection)
        loader = result["nodes"][0]
        self.assertEqual(loader["values"]["repo_id"]["value"], selection["repository"])
        self.assertRegex(loader["values"]["revision"], r"^[0-9a-f]{40}$")
        for repository in ("unreviewed/arbitrary", None, [], " black-forest-labs/FLUX.1-dev-FP8"):
            with self.subTest(repository=repository), self.assertRaises(ValueError):
                resolve_operation_starter(MODULE_MAP, self.contracts, {**selection, "repository": repository})

    def test_native_starter_uses_reviewed_artifact_precision_and_step_defaults(self):
        from modiff.operation_starters import resolve_operation_starter
        result = resolve_operation_starter(MODULE_MAP, self.contracts, {
            "pipelineClass": "ErnieImageModularPipeline", "task": "text_to_image",
            "executionProfileId": "ernie-image-turbo:official-modular-workflow",
        })
        self.assertEqual(result["nodes"][0]["params"]["dtype"]["value"], "bfloat16")
        denoise = next(node for node in result["nodes"] if node["operation"]["operationId"] == "diffusion.denoise")
        self.assertEqual(denoise["params"]["num_inference_steps"]["value"], 8)
        self.assertNotIn("guidance_scale", denoise["params"], "Turbo fixes guidance internally, not as an editable field")

    def test_workflow_scoped_qwen_artifact_variant_is_a_real_starter_choice(self):
        from modiff.operation_starters import resolve_operation_starter
        repository = "unsloth/Qwen-Image-2512-unsloth-bnb-4bit"
        selection = {
            "pipelineClass": "QwenImageModularPipeline", "task": "text_to_image",
            "executionProfileId": "qwen-image:modular", "repository": repository,
        }
        result = resolve_operation_starter(MODULE_MAP, self.contracts, selection)
        loader = result["nodes"][0]
        self.assertEqual(loader["values"]["reviewed_variant"], repository)
        self.assertEqual(loader["values"]["revision"], "f50b8c24fe21e9265509b15113b7cca82d0a4443")
        with self.assertRaisesRegex(ValueError, "exact reviewed artifact"):
            resolve_operation_starter(MODULE_MAP, self.contracts, {**selection, "task": "image_to_image"})

    def test_existing_direct_alias_uses_its_resolved_loader_class_without_a_stage_grant(self):
        from modiff.operation_starters import resolve_operation_starter
        from modiff.diffusers_profiles import public_execution_profiles
        with patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("constructed")):
            contracts, _ = build_operation_catalog(
                MODULE_MAP, public_execution_profiles(), catalog_resolver=lambda: {}
            )
            result = resolve_operation_starter(MODULE_MAP, contracts, {
                "pipelineClass": "ZImageModularPipeline", "task": "edit_image",
                "executionProfileId": "z-image:img2img-direct",
            })
        self.assertEqual(len(result["nodes"]), 2)
        self.assertEqual(result["nodes"][0]["values"]["pipeline_class"], "ZImageImg2ImgPipeline")
        self.assertEqual(result["nodes"][0]["values"]["execution_profile_id"], "z-image:img2img-direct")
        self.assertEqual([row["operation"]["decomposition"] for row in result["nodes"]], ["loader", "pipeline"])
        self.assertEqual(result["nodes"][1]["action"], "Edit")
        self.assertEqual(len(result["edges"]), 1)
        self.assertEqual(result["edges"][0]["sourceHandle"], "pipeline")
        self.assertEqual(result["edges"][0]["targetHandle"], "pipeline")

    def test_every_advertised_profile_task_binds_without_constructing_models(self):
        from modiff.operation_starters import resolve_operation_starter
        from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES, public_execution_profiles

        contracts, support = build_operation_catalog(
            MODULE_MAP, public_execution_profiles(), catalog_resolver=lambda: {}
        )
        checked = 0
        with patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("constructed")):
            for pipeline in support:
                for task in pipeline["tasks"]:
                    if not task["operationIds"]:
                        continue
                    for identity in task["executionProfileIds"]:
                        with self.subTest(pipeline=pipeline["pipelineClass"], task=task["task"], profile=identity):
                            result = resolve_operation_starter(
                                MODULE_MAP,
                                contracts,
                                {
                                    "pipelineClass": pipeline["pipelineClass"],
                                    "task": task["task"],
                                    "executionProfileId": identity,
                                },
                            )
                            loader = result["nodes"][0]
                            field = "repo_id" if loader["action"] == "ModelsLoader" else "model_id"
                            if loader["operation"]["decomposition"] == "integrated":
                                from modiff.integrated_operation_contracts import integrated_operation_values

                                self.assertEqual(loader["values"], integrated_operation_values(
                                    loader["operation"], profile=DIFFUSERS_EXECUTION_PROFILES[identity]
                                ))
                                if DIFFUSERS_EXECUTION_PROFILES[identity].execution_path != "builtin-image-operation":
                                    self.assertRegex(loader["values"][field]["revision"], r"^[0-9a-f]{40}$")
                            else:
                                self.assertEqual(
                                    loader["values"][field]["value"], DIFFUSERS_EXECUTION_PROFILES[identity].default_repo
                                )
                                self.assertRegex(loader["values"]["revision"], r"^[0-9a-f]{40}$")
                            checked += 1
        self.assertGreater(checked, 150)

    def test_four_stages_are_an_ordinary_draft_with_exact_state_and_component_wires(self):
        with patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("Constructed node")):
            result = self.resolve("AnimaModularPipeline", "text_to_image")
        self.assertEqual(len(result["nodes"]), 4)
        self.assertEqual(len(result["edges"]), 5)
        self.assertNotIn("receipt", result)
        self.assertTrue(all(n["operation"]["task"] == "text_to_image" for n in result["nodes"]))
        self.assertTrue(
            any(e["sourceHandle"] == "state_out" and e["targetHandle"] == "state_in" for e in result["edges"])
        )

    def test_task_switch_uses_upstream_rules_and_exposes_required_image(self):
        text = self.resolve("FluxModularPipeline", "text_to_image")
        image = self.resolve("FluxModularPipeline", "image_to_image")
        edit = self.resolve("FluxKontextModularPipeline", "edit_image")
        self.assertEqual(len(text["nodes"]), 5)
        self.assertEqual(len(image["nodes"]), 6)
        for starter in (text, image, edit):
            self.assertTrue(any(n["operation"]["operationId"] == "diffusion.guidance" for n in starter["nodes"]))
        self.assertEqual(image["workflowId"], "image2image")
        self.assertEqual(edit["workflowId"], "image_conditioned")
        self.assertTrue(any(i["field"] == "image" for i in image["requiredInputs"]))
        self.assertTrue(any(e["sourceHandle"] == "out_width" and e["targetHandle"] == "width" for e in image["edges"]))
        with self.assertRaises(ValueError):
            self.resolve("FluxModularPipeline", "edit_image")

    def test_task_required_media_is_declared_on_each_operation_port(self):
        for pipeline, task in sorted({(c['pipelineClass'], c['task']) for c in self.contracts
                                      if c['task'] and c['nodeKey'].startswith('modules.ModularDiffusers.')}):
            result = self.resolve(pipeline, task)
            nodes = {n['operation']['operationId']: n for n in result['nodes']}
            for required in result['requiredInputs']:
                node = nodes[required['operationId']]
                ports = node['operation']['ports']
                port = next(p for p in ports if p['name'] == required['field'] and p['direction'] == 'input')
                if port['semantics']['kind'] == 'media':
                    with self.subTest(pipeline=pipeline, task=task, field=required['field']):
                        if not port['required']:
                            # An authored selector may require one media port
                            # while the reusable operation keeps its other
                            # media inputs optional. Require the declared rule
                            # and its exact selected value, not a blanket pass.
                            when = node['params'][required['field']].get('requiredWhen')
                            self.assertIsInstance(when, dict)
                            self.assertEqual(set(when), {'field', 'equals'})
                            selector = node['params'][when['field']]
                            selected = node['values'].get(when['field'], selector.get('default'))
                            self.assertEqual(selected, when['equals'])
        image = self.resolve('StableDiffusionXLModularPipeline', 'image_to_image')
        encode = next(n for n in image['nodes'] if n['operation']['operationId'] == 'diffusion.encode_image')
        self.assertFalse(next(p for p in encode['operation']['ports'] if p['name'] == 'mask_image')['required'])

    def test_required_component_contract_completes_denoise_vae_wiring(self):
        # The SDXL runtime requires a managed VAE even for text-to-image.
        # Admission's minimal component edges alone do not describe this input.
        result = self.resolve("StableDiffusionXLModularPipeline", "text_to_image")
        edge = {
            "source": "diffusion.load_models",
            "sourceHandle": "vae_out",
            "target": "diffusion.denoise",
            "targetHandle": "vae",
        }
        self.assertIn(edge, result["edges"])
        for task in ('image_to_image', 'inpaint'):
            with self.subTest(task=task):
                selected = self.resolve('StableDiffusionXLModularPipeline', task)
                self.assertIn(edge, selected['edges'])
                denoise = next(n['operation'] for n in selected['nodes']
                               if n['operation']['operationId'] == 'diffusion.denoise')
                vae = next(p for p in denoise['ports'] if p['name'] == 'vae')
                self.assertEqual([m['name'] for m in vae['semantics']['members']], ['vae'])
        image = self.resolve("StableDiffusionXLModularPipeline", "image_to_image")
        self.assertEqual(
            [group for group in image["sharedInputs"] if group["name"] == "seed"],
            [
                {
                    "name": "seed",
                    "members": [
                        {"operationId": "diffusion.encode_image", "field": "seed"},
                        {"operationId": "diffusion.denoise", "field": "seed"},
                    ],
                }
            ],
        )
        self.assertEqual(result["sharedInputs"], [])
        for task in ('image_to_image', 'inpaint'):
            selected = self.resolve('StableDiffusionXLModularPipeline', task)
            encoder = next(n for n in selected['nodes'] if n['operation']['operationId'] == 'diffusion.encode_image')
            for dimension in ('width', 'height'):
                self.assertEqual(encoder['params'][dimension]['default'], 1024)
                group = next(g for g in selected['sharedInputs'] if g['name'] == dimension)
                self.assertEqual(group['members'], [
                    {'operationId': 'diffusion.encode_image', 'field': dimension},
                    {'operationId': 'diffusion.denoise', 'field': dimension},
                ])
        # These adapters do not declare that denoiser component dependency.
        for pipeline in ("FluxModularPipeline", "QwenImageModularPipeline"):
            self.assertNotIn(edge, self.resolve(pipeline, "text_to_image")["edges"])

    def test_standard_fallback_is_a_load_and_call_and_keeps_audio_contract(self):
        result = self.resolve("StableAudioPipeline", "text_to_audio")
        self.assertEqual(len(result["nodes"]), 2)
        self.assertEqual(len(result["edges"]), 1)
        self.assertEqual(result["edges"][0]["targetHandle"], "pipeline")

    def test_standard_loader_starters_do_not_require_an_execution_recipe_override(self):
        # All ordinary loaders can use their own resource fields. A connected
        # starter must not ask Fix to add an optional recipe source.
        from modiff.operation_catalog import resolve_operation

        checked = set()
        for contract in self.contracts:
            if not contract.get("nodeKey", "").endswith(".LoadPipeline"):
                continue
            node = resolve_operation(
                MODULE_MAP,
                self.contracts,
                {
                    "pipelineClass": contract["pipelineClass"],
                    "task": contract["task"],
                    "operationId": contract["operationId"],
                },
            )
            if "execution_recipe" not in node["params"]:
                continue
            with self.subTest(pipeline=contract["pipelineClass"], task=contract["task"]):
                self.assertIs(node["params"]["execution_recipe"].get("required"), False)
            checked.add(node["module"])
        self.assertEqual(
            checked,
            {"modules.DiffusersImage", "modules.DiffusersVideo", "modules.DiffusersAudio", "modules.DiffusersThreeD"},
        )

    def test_unconditional_starters_keep_the_reviewed_resident_float32_recipe(self):
        # These upstream samplers do not share the text-to-image loader's
        # bfloat16/model-offload recipe. Check individual insertion as well as
        # the connected starter; existing generic schemas must stay unchanged.
        from copy import deepcopy
        from modiff.operation_catalog import resolve_operation

        original = deepcopy(MODULE_MAP["modules.DiffusersImage"]["LoadPipeline"])
        for pipeline in ("DDPMPipeline", "DDIMPipeline", "ConsistencyModelPipeline"):
            with self.subTest(pipeline=pipeline):
                draft = self.resolve(pipeline, "unconditional_image")
                loader = next(n for n in draft["nodes"] if n["action"] == "LoadPipeline")
                single = resolve_operation(
                    MODULE_MAP,
                    self.contracts,
                    {
                        "pipelineClass": pipeline,
                        "task": "unconditional_image",
                        "operationId": loader["operation"]["operationId"],
                    },
                )
                for node in (loader, single):
                    for field, expected in {"dtype": "float32", "auto_offload": False, "offload_mode": "none"}.items():
                        self.assertEqual(node["values"].get(field), expected)
                        self.assertEqual(node["params"][field]["value"], expected)
                    self.assertEqual(node["values"].get("conditioning_model_id"), "")
                    self.assertEqual(node["values"].get("conditioning_revision"), "")
        self.assertEqual(MODULE_MAP["modules.DiffusersImage"]["LoadPipeline"], original)

    def test_loader_defaults_keep_conditioned_models_and_other_task_recipes(self):
        from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS

        device_field = MODULE_MAP["modules.DiffusersImage"]["LoadPipeline"]["params"]["device"]
        for pipeline, task in (("FluxPipeline", "text_to_image"), ("FluxControlNetPipeline", "control_image")):
            with self.subTest(pipeline=pipeline), patch.dict(device_field, value="cpu:0"):
                loader = next(n for n in self.resolve(pipeline, task)["nodes"] if n["action"] == "LoadPipeline")
                self.assertEqual(loader["values"]["dtype"], "bfloat16")
                self.assertEqual(loader["params"]["dtype"]["value"], "bfloat16")
                self.assertNotIn("offload_mode", loader["values"])
                auxiliary = IMAGE_PIPELINE_ADAPTERS[pipeline].default_conditioning_repo
                self.assertEqual(
                    loader["values"]["conditioning_model_id"],
                    {"source": "hub", "value": auxiliary} if auxiliary else "",
                )
                if auxiliary:
                    self.assertEqual(len(loader["values"]["conditioning_revision"]), 40)

    def test_all_task_drafts_have_existing_visible_endpoints_and_one_writer(self):
        with (
            patch("socket.socket.connect", side_effect=AssertionError("Network during authoring")),
            patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("Constructed node")),
        ):
            for pipeline, task in sorted({(c["pipelineClass"], c["task"]) for c in self.contracts if c["task"]}):
                with self.subTest(pipeline=pipeline, task=task):
                    result = self.resolve(pipeline, task)
                    nodes = {n["operation"]["operationId"]: n for n in result["nodes"]}
                    targets = set()
                    for edge in result["edges"]:
                        self.assertIn(edge["sourceHandle"], nodes[edge["source"]]["params"])
                        self.assertIn(edge["targetHandle"], nodes[edge["target"]]["params"])
                        target = edge["target"], edge["targetHandle"]
                        self.assertNotIn(target, targets)
                        targets.add(target)

    def test_invalid_selection_is_rejected_without_mutation(self):
        from modiff.operation_starters import resolve_operation_starter

        for selection in (
            None,
            {},
            {"pipelineClass": "__proto__", "task": "text_to_image"},
            {"pipelineClass": "FluxModularPipeline", "task": None},
            {"pipelineClass": "FluxModularPipeline", "task": "text_to_image", "code": "x"},
        ):
            with self.assertRaises(ValueError):
                resolve_operation_starter(MODULE_MAP, self.contracts, selection)


def test_every_reviewed_starter_wire_retains_compatible_semantic_direction_and_component_names():
    from modules import MODULE_MAP
    from modiff.operation_catalog import build_operation_catalog
    from modiff.operation_starters import resolve_operation_starter

    contracts, _ = build_operation_catalog(MODULE_MAP, [], catalog_resolver=lambda: {})
    for pipeline, task in sorted({(c['pipelineClass'], c['task']) for c in contracts
                                  if c['task'] and c['nodeKey'].startswith('modules.ModularDiffusers.')}):
        starter = resolve_operation_starter(MODULE_MAP, contracts, {'pipelineClass': pipeline, 'task': task})
        nodes = {n['operation']['operationId']: n['operation'] for n in starter['nodes']}
        for edge in starter['edges']:
            left = next(p for p in nodes[edge['source']]['ports'] if p['name'] == edge['sourceHandle'] and p['direction'] == 'output')['semantics']
            right = next(p for p in nodes[edge['target']]['ports'] if p['name'] == edge['targetHandle'] and p['direction'] == 'input')['semantics']
            assert (left['kind'], left['scope']) == (right['kind'], right['scope']), (pipeline, task, edge)
            if right['state'] is not None:
                assert left['state'] == right['state'], (pipeline, task, edge)
            if left['kind'] == 'component' and left['members'] and right['members']:
                assert {m['name'] for m in right['members']} <= {m['name'] for m in left['members']}, (pipeline, task, edge)
