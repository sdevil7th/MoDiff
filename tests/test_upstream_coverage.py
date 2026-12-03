import hashlib
from copy import deepcopy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modiff.modular_contract_only_registry import CURRENT_PIN_CONTRACT_ONLY_MODULAR_BY_NAME
from modiff.modular_workflow_contracts import PINNED_DIFFUSERS_REVISION
from modiff.optional_runtimes import (
    OPTIONAL_RUNTIME_PROFILES,
    TRANSFORMERS_MAIN_COMMIT,
    TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
)
from modiff.studio_execution_specs import STUDIO_EXECUTION_SPEC_DEFINITIONS
from modiff.source_text import canonical_python_source
from modiff.upstream_coverage import (
    TRANSFORMERS_REVIEWED_MAIN_REVISION,
    TRANSFORMERS_REVIEWED_MAIN_VERSION,
    UPSTREAM_COVERAGE_PATH,
    UPSTREAM_COVERAGE_STATUSES,
    UpstreamCoverageError,
    _load_reviewed_gallery_manifest,
    _load_public_templates,
    _node_action_evidence,
    _template_execution_coverage,
    _workflow_and_template_coverage,
    is_builtin_sound_mix_template,
    _transformers_coverage_scope,
    _transformers_reference_contract,
    build_upstream_coverage,
    load_upstream_coverage,
    render_upstream_coverage,
)


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_MANIFEST = ROOT / "data" / "workflow-library-manifest.json"
TEMPLATE_BUNDLE = ROOT / "web" / "assets" / "studio-templates.js"
GALLERY_MANIFEST = ROOT / "web" / "template-gallery" / "manifest.json"


def _canonical_json_sha256(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class UpstreamCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger = load_upstream_coverage()

    def test_nine_scene_film_has_its_own_canonical_graph_instead_of_the_audio_only_recipe(self):
        template_id = "ace_step_lyric_music_video"
        variant_id = "AceStepAudioPipeline:text_to_audio:ace_step_lyric_music_video"
        workflows = {row["id"]: row for row in self.ledger["canonicalWorkflows"]}
        template = next(row for row in self.ledger["publicTemplates"] if row["id"] == template_id)
        self.assertEqual(template["canonicalWorkflowId"], variant_id)
        self.assertEqual(workflows[variant_id]["publicTemplateIds"], [template_id])
        base = workflows["AceStepAudioPipeline:text_to_audio"]
        self.assertNotIn(template_id, base["publicTemplateIds"])
        self.assertIn("ace_step_text_to_audio", base["publicTemplateIds"])
        self.assertEqual(sum(template_id in row["publicTemplateIds"] for row in workflows.values()), 1)

    def test_h3_scene_has_a_reviewed_example_and_keeps_its_experimental_contract(self):
        workflow = next(row for row in self.ledger["canonicalWorkflows"]
                        if row["id"] == "MiniMaxH3ImageModularPipeline:text_to_image:minimax_h3_image_old_town_cat")
        template = next(row for row in self.ledger["publicTemplates"]
                        if row["id"] == "minimax_h3_image_old_town_cat")
        self.assertEqual(workflow["status"], "contract-only")
        self.assertEqual(workflow["qualificationStatus"], "graph-qualified-gallery-review-pending")
        self.assertEqual(workflow["publicTemplateIds"], [template["id"]])
        self.assertEqual(template["status"], "contract-only")
        self.assertTrue(template["galleryExamplePresent"])
        self.assertTrue(template["reviewedGalleryExample"])
        self.assertEqual(template["galleryVerificationStatus"], "reviewed")
        self.assertEqual(template["verificationStatus"], "unverified")
        self.assertEqual(template["executionSelection"]["memoryPolicy"], "custom_experimental")

    def test_template_inventory_handles_eager_browser_store_imports_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "catalog.mjs"
            bundle.write_text(
                "if (window.location.hostname !== 'localhost' || localStorage.getItem('private') !== null) throw Error('environment');"
                "export const templates = [{id:'test',modelType:'AudioLDM2Pipeline',mode:'text_to_audio',verificationStatus:'unverified'}];",
                encoding="utf-8",
            )
            self.assertEqual(_load_public_templates(bundle)[0]["id"], "test")
            bundle.write_text("await fetch('https://example.invalid'); export const templates = [];", encoding="utf-8")
            with self.assertRaisesRegex(UpstreamCoverageError, "must not perform network"):
                _load_public_templates(bundle)

    def test_template_inventory_retains_the_actual_primary_artifact(self):
        artifact = {"source": "hub", "value": "reviewed/model", "revision": "a" * 40}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "catalog.mjs"
            source.write_text("export const templates = " + json.dumps([{
                "id": "example", "modelType": "ImagePipeline", "mode": "text_to_image",
                "verificationStatus": "unverified", "modelArtifact": artifact,
            }]) + ";", encoding="utf-8")
            self.assertEqual(_load_public_templates(source)[0]["modelArtifact"], artifact)

    def test_template_inventory_includes_reviewed_recipes_with_nested_example_status(self):
        regular = {"id": "regular", "modelType": "ImagePipeline", "mode": "text_to_image",
                   "verificationStatus": "unverified"}
        retained = {"id": "retained", "modelType": "MarigoldDepthPipeline", "mode": "depth_estimation",
                    "example": {"status": "unverified"}}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "catalog.mjs"
            source.write_text(
                "export const subset = " + json.dumps([regular]) + ";"
                "export const templates = " + json.dumps([regular, retained]) + ";",
                encoding="utf-8",
            )
            self.assertEqual(
                [(row["id"], row["verificationStatus"]) for row in _load_public_templates(source)],
                [("regular", "unverified"), ("retained", "unverified")],
            )

    def test_selected_native_template_binds_backend_recipe_without_promoting_historical_proof(self):
        selection = {"schemaVersion": 1, "pipelineClass": "FluxModularPipeline", "task": "text_to_image",
                     "executionProfileId": "flux-schnell:modular", "implementation": "native_stages",
                     "bindingSpec": {"modelType": "FluxModularPipeline", "mode": "text_to_image"}}
        result = _template_execution_coverage(selection)
        self.assertEqual(result["executionSelection"], selection)
        self.assertEqual(result["executionRecipeSource"], "backend_operation_starter")
        self.assertEqual(result["canonicalWorkflowRole"], "historical_creator_recipe_reference")
        self.assertEqual(result["galleryExecutionCompatibility"], "historical_reference_requires_new_execution_evidence")
        self.assertEqual(_template_execution_coverage(None), {})
        for field, value in (("pipelineClass", "FluxPipeline"), ("task", "inpaint"),
                             ("executionProfileId", "not-reviewed"), ("implementation", "whole_pipeline")):
            with self.subTest(field=field):
                with self.assertRaises(UpstreamCoverageError):
                    _template_execution_coverage({**selection, field: value})
        wrong_binding = deepcopy(selection)
        wrong_binding["bindingSpec"]["modelType"] = "FluxDevPipeline"
        with self.assertRaises(UpstreamCoverageError):
            _template_execution_coverage(wrong_binding)

    def test_published_experimental_template_keeps_contract_only_canonical_scope(self):
        template = {
            "id": "reviewed-experimental-example",
            "modelType": "Flux3DistilledModularPipeline", "mode": "text_to_image",
            "verificationStatus": "unverified", "readinessPolicy": "runnable", "evidencePolicy": "strict",
            "modelArtifact": {"source": "hub", "value": "black-forest-labs/flux-3-image-klein",
                              "revision": "8454017f9ebaada30c998fccd9f67a80c7580f68"},
            "executionSelection": {
                "schemaVersion": 1, "pipelineClass": "Flux3DistilledModularPipeline", "task": "text_to_image",
                "executionProfileId": "flux3-klein:official-provider:v1", "implementation": "native_stages",
                "memoryPolicy": "custom_experimental",
                "bindingSpec": {"modelType": "Flux3DistilledModularPipeline", "mode": "text_to_image"},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            gallery = Path(directory) / "manifest.json"
            gallery.write_text(json.dumps({"examples": [{"templateId": template["id"],
                                "verificationStatus": "reviewed", "qualityReviewStatus": "approved_reviewed"}]}))
            with patch("modiff.upstream_coverage._load_public_templates", return_value=[template]):
                workflows, templates, _ = _workflow_and_template_coverage(ROOT, gallery_manifest=gallery)
            self.assertEqual(templates[0]["status"], "contract-only")
            self.assertTrue(templates[0]["reviewedGalleryExample"])
            workflow = next(item for item in workflows if item["id"] == templates[0]["canonicalWorkflowId"])
            self.assertEqual(workflow["status"], "contract-only")
            self.assertEqual(sum(item["status"] == "executable" for item in workflows), 209)
            for field, value in (("memoryPolicy", "auto"), ("executionProfileId", "private-fixture"),
                                 ("schemaVersion", True), ("task", "edit_image"),
                                 ("bindingSpec", {"modelType": template["modelType"], "mode": "edit_image"})):
                changed = deepcopy(template)
                changed["executionSelection"][field] = value
                with self.subTest(field=field), patch("modiff.upstream_coverage._load_public_templates", return_value=[changed]):
                    with self.assertRaises(UpstreamCoverageError):
                        _workflow_and_template_coverage(ROOT, gallery_manifest=gallery)
            for field, value in (("revision", "main"), ("value", "private/unreviewed-model")):
                changed = deepcopy(template)
                changed["modelArtifact"][field] = value
                with self.subTest(field=field), patch("modiff.upstream_coverage._load_public_templates", return_value=[changed]):
                    with self.assertRaises(UpstreamCoverageError):
                        _workflow_and_template_coverage(ROOT, gallery_manifest=gallery)

    def test_checked_in_ledger_has_exact_reviewed_counts(self):
        self.assertEqual(
            self.ledger["summary"],
            {
                "canonicalWorkflowCount": 225,
                "canonicalWorkflowsWithPublicTemplates": 195,
                "canonicalWorkflowsWithoutPublicTemplates": 30,
                "diffusersPipelineSymbolCount": 340,
                "pipelineStatusCounts": {
                    "contract-only": 5,
                    "equivalent": 8,
                    "executable": 147,
                    "intentionally-excluded": 59,
                    "research-blocked": 116,
                    "unreviewed": 5,
                },
                "publicTemplateCount": 217,
                "reviewedGalleryTemplateCount": 213,
                "templateStatusCounts": {
                    "contract-only": 11,
                    "equivalent": 0,
                    "executable": 206,
                    "intentionally-excluded": 0,
                    "research-blocked": 0,
                    "unreviewed": 0,
                },
                "transformersProductionSupportedSemanticCount": 6,
                "transformersReferenceSupportedSemanticCount": 6,
                "transformersSemanticCount": 7,
                "transformersSemanticStatusCounts": {
                    "contract-only": 0,
                    "equivalent": 0,
                    "executable": 5,
                    "intentionally-excluded": 0,
                    "research-blocked": 2,
                    "unreviewed": 0,
                },
                "workflowStatusCounts": {
                    "contract-only": 16,
                    "equivalent": 0,
                    "executable": 209,
                    "intentionally-excluded": 0,
                    "research-blocked": 0,
                    "unreviewed": 0,
                },
            },
        )

    def test_every_diffusers_export_is_unique_and_explicitly_classified(self):
        items = self.ledger["diffusersPipelines"]
        names = [item["name"] for item in items]
        self.assertEqual(names, sorted(names))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 340)
        self.assertTrue({item["status"] for item in items}.issubset(UPSTREAM_COVERAGE_STATUSES))

        by_name = {item["name"]: item for item in items}
        self.assertEqual(by_name["FluxPipeline"]["status"], "executable")
        self.assertEqual(by_name["FluxModularPipeline"]["status"], "executable")
        self.assertEqual(by_name["MiniMaxMusic3ModularPipeline"]["status"], "executable")
        self.assertEqual(by_name["Krea2Pipeline"]["status"], "research-blocked")
        self.assertEqual(by_name["StableAudio3Pipeline"]["status"], "research-blocked")
        self.assertEqual(by_name["StableAudio3Pipeline"]["genericTaskContract"]["mode"], "text_to_audio")
        self.assertEqual(by_name["DiffusionPipeline"]["status"], "intentionally-excluded")
        self.assertEqual(by_name["AltDiffusionPipeline"]["status"], "intentionally-excluded")
        self.assertEqual(
            by_name["AltDiffusionPipeline"]["reviewDecision"],
            "pinned-diffusers-non-video-source-triage",
        )
        self.assertNotIn("Lumina2Text2ImgPipeline", by_name)
        self.assertNotIn("LuminaText2ImgPipeline", by_name)
        self.assertEqual(by_name["ZImageOmniPipeline"]["status"], "research-blocked")
        self.assertEqual(
            by_name["ZImageOmniPipeline"]["reviewDecision"],
            "pinned-diffusers-non-video-source-triage",
        )
        reviewed_non_video = [
            item for item in items if item["reviewDecision"] == "pinned-diffusers-non-video-source-triage"
        ]
        self.assertEqual(len(reviewed_non_video), 75)
        self.assertEqual(
            {
                status: sum(item["status"] == status for item in reviewed_non_video)
                for status in UPSTREAM_COVERAGE_STATUSES
            },
            {
                "contract-only": 0,
                "equivalent": 0,
                "executable": 0,
                "intentionally-excluded": 43,
                "research-blocked": 32,
                "unreviewed": 0,
            },
        )

        for definition in STUDIO_EXECUTION_SPEC_DEFINITIONS.values():
            if definition["profile"].get("public") is False:
                continue  # Private future definitions do not grant executable coverage.
            pipeline_class = definition["profile"]["pipeline_class"]
            if pipeline_class in by_name:
                self.assertEqual(by_name[pipeline_class]["status"], "executable", pipeline_class)
        for pipeline_class in CURRENT_PIN_CONTRACT_ONLY_MODULAR_BY_NAME:
            self.assertEqual(by_name[pipeline_class]["status"], "contract-only", pipeline_class)

    def test_new_image_admissions_replace_their_research_decisions(self):
        by_name = {item["name"]: item for item in self.ledger["diffusersPipelines"]}
        expected_specs = {
            "HunyuanDiTPAGPipeline": "hunyuan-dit-v1-2-distilled-pag:text-to-image:v1",
            "LatentConsistencyModelImg2ImgPipeline": "lcm-dreamshaper-v7:edit-image:v1",
            "PixArtSigmaPAGPipeline": "pixart-sigma-1024-pag:text-to-image:v1",
            "SanaPAGPipeline": "sana-600m-pag:text-to-image:v1",
            "StableDiffusionPAGImg2ImgPipeline": "sd15-pag:edit-image:v1",
            "StableDiffusionPAGInpaintPipeline": "sd15-pag:inpaint:v1",
        }
        for pipeline_class, spec_id in expected_specs.items():
            item = by_name[pipeline_class]
            self.assertEqual(item["status"], "executable", pipeline_class)
            self.assertEqual([spec["id"] for spec in item["exactExecutionSpecs"]], [spec_id])
            self.assertIsNone(item["reviewDecision"], pipeline_class)

    def test_existing_video_triage_and_exact_new_export_gaps_are_preserved(self):
        by_name = {item["name"]: item for item in self.ledger["diffusersPipelines"]}
        equivalent = {
            "LTX2ImageToVideoPipeline": ["LTX2ConditionPipeline"],
            "LTXImageToVideoPipeline": ["LTXConditionPipeline"],
            "LTXPipeline": ["LTXConditionPipeline"],
        }
        intentionally_excluded = {
            "I2VGenXLPipeline",
            "PIAPipeline",
            "TextToVideoSDPipeline",
            "TextToVideoZeroPipeline",
            "TextToVideoZeroSDXLPipeline",
            "VideoToVideoSDPipeline",
        }
        research_blocked = {
            "AnimateDiffSDXLPipeline",
            "AnimateDiffSparseControlNetPipeline",
            "CogVideoXFunControlPipeline",
            "CogVideoXImageToVideoPipeline",
            "HunyuanSkyreelsImageToVideoPipeline",
            "HunyuanVideoImageToVideoPipeline",
            "HunyuanVideoPipeline",
            "LTX2HDRPipeline",
            "LTX2LatentUpsamplePipeline",
            "LTXLatentUpsamplePipeline",
            "MotifVideoImage2VideoPipeline",
            "MotifVideoPipeline",
        }
        self.assertEqual(len(equivalent) + len(intentionally_excluded) + len(research_blocked), 21)
        for name, targets in equivalent.items():
            self.assertEqual(by_name[name]["status"], "equivalent", name)
            self.assertEqual(by_name[name]["equivalentTo"], targets, name)
            self.assertIsNone(by_name[name]["reviewDecision"], name)
        exact_pairs = {
            (definition["profile"]["pipeline_class"], definition["mode"])
            for definition in STUDIO_EXECUTION_SPEC_DEFINITIONS.values()
        }
        self.assertIn(("LTXConditionPipeline", "text_to_video"), exact_pairs)
        self.assertIn(("LTXConditionPipeline", "image_to_video"), exact_pairs)
        self.assertIn(("LTX2ConditionPipeline", "image_to_video"), exact_pairs)
        self.assertIn(("LTX2InContextPipeline", "in_context_to_video"), exact_pairs)
        for name in intentionally_excluded:
            self.assertEqual(by_name[name]["status"], "intentionally-excluded", name)
            self.assertEqual(by_name[name]["reviewDecision"], "pinned-diffusers-video-source-triage", name)
        for name in research_blocked:
            self.assertEqual(by_name[name]["status"], "research-blocked", name)
            self.assertEqual(by_name[name]["reviewDecision"], "pinned-diffusers-video-source-triage", name)
        reviewed_video = [
            item for item in by_name.values() if item["reviewDecision"] == "pinned-diffusers-video-source-triage"
        ]
        self.assertEqual(len(reviewed_video), 18)
        self.assertEqual({item["name"] for item in reviewed_video}, intentionally_excluded | research_blocked)
        self.assertEqual(
            {item["name"] for item in by_name.values() if item["status"] == "unreviewed"},
            {
                "EchoModularPipeline", "Kandinsky6SRPipeline",
                "QwenImage21ModularPipeline", "QwenImage21TurboModularPipeline", "SanaWMPipeline",
            },
        )

    def test_diffusers_scope_is_the_exact_dependency_pin(self):
        scope = self.ledger["scope"]["diffusers"]
        self.assertEqual(scope["revision"], PINNED_DIFFUSERS_REVISION)
        self.assertEqual(scope["verifiedSourceRevision"], PINNED_DIFFUSERS_REVISION)
        self.assertEqual(scope["version"], "0.41.0.dev0")
        self.assertRegex(scope["exportModuleSha256"], r"^[0-9a-f]{64}$")

    def test_transformers_main_reference_and_current_base_are_not_conflated(self):
        scope = self.ledger["scope"]["transformers"]
        self.assertEqual(
            TRANSFORMERS_REVIEWED_MAIN_REVISION,
            "96fe6dce36cc929a5ffd3e34296554c4cb6b669e",
        )
        self.assertEqual(TRANSFORMERS_REVIEWED_MAIN_REVISION, TRANSFORMERS_MAIN_COMMIT)
        self.assertEqual(scope["reviewedMainRevision"], TRANSFORMERS_REVIEWED_MAIN_REVISION)
        self.assertEqual(scope["reviewedMainVersion"], TRANSFORMERS_REVIEWED_MAIN_VERSION)
        self.assertFalse(scope["reviewedMainDeliveredInProduction"])
        reference = scope["reviewedReferenceRuntime"]
        self.assertEqual(scope["productionRuntime"], reference)
        self.assertEqual(scope["legacyProductionFieldScope"], "historical_reference_wheel_only")
        self.assertEqual(reference["evidenceScope"], "historical_reference_wheel")
        self.assertFalse(reference["currentSetupDependency"])
        self.assertFalse(scope["currentBaseCoverageVerified"])
        self.assertEqual(scope["currentBaseRuntime"]["delivery"], "base")
        self.assertIn("transformers>=5.18.0", scope["currentBaseRuntime"]["dependencies"])
        self.assertIn("peft>=0.21.2", scope["currentBaseRuntime"]["dependencies"])
        self.assertEqual(reference["runtimeProfileId"], TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID)
        self.assertEqual(reference["version"], "5.14.1")
        self.assertEqual(
            reference["sha256"],
            "9db974c4079ede2d1a3ea7ca5a240df33f2cc26fc2b36ba64c5f2a4f43b6e725",
        )
        profile = OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID]
        package = next(item for item in profile.packages if item.distribution == "transformers")
        self.assertEqual(package.version, reference["version"])
        self.assertEqual(profile.spec_digest, reference["runtimeProfileSpecDigest"])

    def test_transformers_scope_declares_current_base_without_observing_installed_packages(self):
        reference = _transformers_reference_contract()
        with (
            patch("importlib.metadata.version", side_effect=AssertionError("must not inspect installed versions")),
            patch("importlib.metadata.distribution", side_effect=AssertionError("must not inspect installed packages")),
        ):
            scope = _transformers_coverage_scope(reference, main_version=TRANSFORMERS_REVIEWED_MAIN_VERSION)
        self.assertEqual(scope["reviewedReferenceRuntime"], reference)
        self.assertEqual(scope["productionRuntime"], reference)
        self.assertEqual(reference["version"], "5.14.1")
        self.assertFalse(reference["currentSetupDependency"])
        self.assertFalse(scope["currentBaseCoverageVerified"])
        self.assertIn("transformers>=5.18.0", scope["currentBaseRuntime"]["dependencies"])
        self.assertIn("peft>=0.21.2", scope["currentBaseRuntime"]["dependencies"])
        self.assertNotIn("transformers==5.14.1", scope["currentBaseRuntime"]["dependencies"])

    def test_transformers_semantic_inventory_is_finite_and_honest(self):
        items = self.ledger["transformersSemantics"]
        by_id = {item["id"]: item for item in items}
        self.assertEqual(
            set(by_id),
            {
                "speech-recognition",
                "bounded-depth-estimation",
                "bounded-causal-text-generation",
                "bounded-image-video-to-text",
                "any-to-any-generation",
                "emu3-native-image-generation",
                "cosmos3-edge-reasoner-orchestration",
            },
        )
        for semantic_id in (
            "speech-recognition",
            "bounded-depth-estimation",
            "bounded-causal-text-generation",
            "bounded-image-video-to-text",
            "any-to-any-generation",
        ):
            self.assertEqual(by_id[semantic_id]["status"], "executable")
            self.assertTrue(by_id[semantic_id]["nodeKeys"])
            self.assertTrue(by_id[semantic_id]["productionWheelSupport"])
        for semantic_id in (
            "emu3-native-image-generation",
            "cosmos3-edge-reasoner-orchestration",
        ):
            self.assertEqual(by_id[semantic_id]["status"], "research-blocked")
            self.assertEqual(by_id[semantic_id]["nodeKeys"], [])
        self.assertFalse(by_id["cosmos3-edge-reasoner-orchestration"]["productionWheelSupport"])
        self.assertTrue(all(not item["publicTemplateEligible"] for item in items))
        for item in items:
            self.assertEqual(item["evidenceScope"], "historical_reference_wheel")
            self.assertFalse(item["currentBaseCoverageVerified"])
            self.assertEqual(item["referenceWheelSupport"], item["productionWheelSupport"])
            self.assertEqual(item["referenceWheelEvidence"], item["productionWheelEvidence"])
            self.assertEqual(item["referenceWheelAbsentPaths"], item["productionWheelAbsentPaths"])
            for evidence in item["nodeEvidence"]:
                actual_hash = hashlib.sha256(
                    canonical_python_source((ROOT / evidence["path"]).read_bytes())
                ).hexdigest()
                self.assertEqual(actual_hash, evidence["sha256"], item["id"])

    def test_node_evidence_normalizes_newlines_and_retains_source_and_action_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "modules" / "Example" / "main.py"
            source.parent.mkdir(parents=True)
            body = b"class LoadExample:\n    pass\n"
            source.write_bytes(body)
            expected = _node_action_evidence(root, ["modules.Example.LoadExample"])
            for newline_body in (body.replace(b"\n", b"\r\n"), b"class LoadExample:\r\n    pass\n"):
                source.write_bytes(newline_body)
                self.assertEqual(_node_action_evidence(root, ["modules.Example.LoadExample"]), expected)
                self.assertEqual(
                    hashlib.sha256(canonical_python_source(source.read_bytes())).hexdigest(),
                    expected[0]["sha256"],
                )
            source.write_bytes(body + b"EXTRA = True\n")
            self.assertNotEqual(_node_action_evidence(root, ["modules.Example.LoadExample"]), expected)
            with self.assertRaisesRegex(UpstreamCoverageError, "actions are missing"):
                _node_action_evidence(root, ["modules.Example.MissingExample"])

    def test_all_canonical_workflows_and_public_templates_are_inventoried(self):
        manifest = json.loads(WORKFLOW_MANIFEST.read_text(encoding="utf-8"))
        supported = {item["id"]: item for item in manifest["workflows"]}
        experimental = {item["id"]: item for item in manifest["experimentalWorkflows"]}
        ledger_workflows = {item["id"]: item for item in self.ledger["canonicalWorkflows"]}
        self.assertEqual(set(ledger_workflows), set(supported) | set(experimental))
        for workflow_id, item in ledger_workflows.items():
            expected_status = "executable" if workflow_id in supported else "contract-only"
            self.assertEqual(item["status"], expected_status, workflow_id)
            graph_path = ROOT / "data" / "graphs" / item["graphPath"]
            self.assertEqual(_canonical_json_sha256(graph_path), item["graphHash"], workflow_id)

        templates = self.ledger["publicTemplates"]
        self.assertEqual(len({item["id"] for item in templates}), 217)
        standalone = [item for item in templates if item["canonicalWorkflowId"] is None]
        self.assertEqual([item["id"] for item in standalone], ["wan_22_ti2v_5b_seed_vault"])
        mix = standalone[0]
        self.assertTrue(is_builtin_sound_mix_template(mix))
        self.assertFalse(is_builtin_sound_mix_template({**mix, "builtinTemplateActions": []}))
        self.assertFalse(is_builtin_sound_mix_template({**mix, "modelType": "WanTI2VPipeline"}))
        self.assertTrue(all(item["canonicalWorkflowId"] in ledger_workflows for item in templates if item not in standalone))
        self.assertEqual(sum(item["galleryExamplePresent"] for item in templates), 213)
        for template_id in (
            "flux_lora_cinematic_octane_3d", "minimax_music3_chamber_pop", "wan_video_long_showcase",
        ):
            item = next(row for row in templates if row["id"] == template_id)
            self.assertTrue(item["reviewedGalleryExample"])
            self.assertEqual(item["galleryVerificationStatus"], "reviewed")
            self.assertEqual(item["galleryExecutionCompatibility"], "historical_reference_requires_new_execution_evidence")
        self.assertEqual(sum(item["reviewedGalleryExample"] for item in templates), 213)
        self.assertEqual(sum(bool(item["publicTemplateIds"]) for item in ledger_workflows.values()), 195)
        for template_id, workflow_id in (
            ("flux_canny_black_ink_cube", "FluxCannyPipeline:control_edit_image"),
            ("flux_depth_marine_teal_bow_edit", "FluxDepthPipeline:control_edit_image"),
        ):
            item = next(row for row in templates if row["id"] == template_id)
            self.assertEqual(item["canonicalWorkflowId"], workflow_id)
            self.assertEqual(item["galleryQualityReviewStatus"], "approved_reviewed")
            self.assertIn(template_id, ledger_workflows[workflow_id]["publicTemplateIds"])
        contract_only = [item for item in templates if item["status"] == "contract-only"]
        self.assertEqual(len(contract_only), 11)
        self.assertEqual(sum(item["reviewedGalleryExample"] for item in contract_only), 11)
        for item in contract_only:
            self.assertIn(item["canonicalWorkflowId"], experimental)
            self.assertEqual(item["verificationStatus"], "unverified")
            self.assertEqual(item["executionSelection"]["memoryPolicy"], "custom_experimental")
            self.assertEqual(item["galleryExamplePresent"], item["reviewedGalleryExample"])

        experimental_public_pairs = {
            "flux2_dev_text_to_image": (
                "Flux2ModularPipeline:text_to_image", "flux2:modular",
            ),
            "cosmos3_super_text_to_image": (
                "Cosmos3OmniModularPipeline:text_to_image",
                "cosmos3-super-text-to-image:official-modular-workflow",
            ),
        }
        public_by_id = {item["id"]: item for item in templates}
        retained_public_pairs = {
            "marigold_depth_synthetic_ramp": "MarigoldDepthPipeline:depth_estimation",
            "smollm2_rain_gauge": "HuggingFaceTextGenerationModel:text_generation",
            "spandrel_x2_synthetic_gradient": "SpandrelImageUpscale:image_upscale",
            "whisper_tiny_blue_cup_transcription": "HuggingFaceSpeechRecognitionModel:speech_to_text",
            "wav2vec2_station_announcement": "HuggingFaceCTCSpeechRecognitionModel:speech_to_text",
            "lcm_dawn_alpine_lake": "LatentConsistencyModelPipeline:edit_image",
            "sana_sprint_monochrome_tiger": "SanaSprintPipeline:edit_image",
            "alpine_lake_in_oils": "StableDiffusionPipeline:edit_image",
            "bookshop_at_blue_hour": "ErnieImagePipeline:text_to_image",
            "flowers_after_rain": "OvisImagePipeline:text_to_image",
            "forest_ferns": "GlmImagePipeline:text_to_image",
            "ochre_paper_pavilion": "CogView3PlusPipeline:text_to_image",
            "quiet_current": "CogView4Pipeline:text_to_image",
            "persimmon_glaze": "SanaPAGPipeline:text_to_image",
            "porcelain_on_slate_linen": "LatentConsistencyModelPipeline:text_to_image",
            "salt_marsh_from_above": "AuraFlowPipeline:text_to_image",
            "cobalt_jug_and_lemons": "StableDiffusionPipeline:text_to_image",
            "copper_hour_dunes": "PRXPipeline:text_to_image",
            "glasshouse_rain": "StableDiffusionXLPipeline:text_to_image",
            "pomegranate_on_blue_linen": "StableDiffusionPAGPipeline:text_to_image",
            "canal_lantern_in_warm_light": "SanaSprintPipeline:text_to_image",
            "the_glasshouse_seed_tray": "StableDiffusionXLPAGPipeline:text_to_image",
            "quiet_kiln_at_daybreak": "NucleusMoEImagePipeline:text_to_image",
            "restoring_the_studio_backdrop": "StableDiffusionPipeline:inpaint",
            "janus_reykjavik_travel_note": "HuggingFaceAnyToAnyModel:text_generation",
            "janus_red_triangle_caption": "HuggingFaceAnyToAnyModel:image_to_text",
            "janus_red_enamel_teapot": "HuggingFaceAnyToAnyModel:text_to_image",
            "lumina_opal_pendant_in_limestone": "LuminaPipeline:text_to_image",
            "ddim_cifar10_preview": "DDIMPipeline:unconditional_image",
            "sdxl_clear_cobalt_backdrop": "StableDiffusionXLPipeline:inpaint",
            "sdxl_turbo_orange_caps": "StableDiffusionXLTurboPipeline:text_to_image",
            "whisper_small_an_open_door": "HuggingFaceSpeechRecognitionModel:speech_translation",
            "smolvlm_red_triangle": "HuggingFaceImageTextToTextModel:image_to_text",
            "kandinsky3_ginkgo_on_slate": "Kandinsky3Pipeline:text_to_image",
        }
        for template_id, workflow_id in retained_public_pairs.items():
            item = public_by_id[template_id]
            self.assertEqual(item["canonicalWorkflowId"], workflow_id)
            self.assertTrue(item["reviewedGalleryExample"])
            self.assertEqual(ledger_workflows[workflow_id]["publicTemplateIds"], [template_id])
            expected_observation = (
                "observed-on-recorded-platform" if workflow_id == "SpandrelImageUpscale:image_upscale" else "unqualified"
            )
            self.assertEqual(supported[workflow_id]["runtimeQualificationStatus"], expected_observation)
            self.assertEqual(supported[workflow_id]["qualifiedRuntimeProfiles"], [])
        historical_templates = [
            item for item in templates
            if item["id"] not in experimental_public_pairs and item["id"] not in retained_public_pairs
            and item.get("executionRecipeSource") == "backend_operation_starter"
            and item["status"] != "contract-only"
        ]
        self.assertEqual(len(historical_templates), 77)
        self.assertEqual(
            sum(supported[item["canonicalWorkflowId"]]["mediaKind"] == "image"
                for item in historical_templates),
            54,
        )
        self.assertEqual(
            sum({**supported, **experimental}[item["canonicalWorkflowId"]]["mediaKind"] == "image"
                for item in templates if item["canonicalWorkflowId"] is not None),
            154,
        )
        for template_id, (workflow_id, profile_id) in experimental_public_pairs.items():
            item = public_by_id[template_id]
            self.assertEqual(item["canonicalWorkflowId"], workflow_id)
            self.assertEqual(item["verificationStatus"], "unverified")
            self.assertTrue(item["galleryExamplePresent"])
            self.assertTrue(item["reviewedGalleryExample"])
            self.assertEqual(item["galleryVerificationStatus"], "reviewed")
            self.assertEqual(
                item["galleryExecutionCompatibility"],
                "historical_reference_requires_new_execution_evidence",
            )
            self.assertEqual(item["executionSelection"]["executionProfileId"], profile_id)
            self.assertEqual(item["executionSelection"]["implementation"], "native_stages")
            self.assertEqual(item["executionSelection"]["memoryPolicy"], "custom_experimental")
            self.assertEqual(item["executionRecipeSource"], "backend_operation_starter")
            self.assertEqual(
                ledger_workflows[workflow_id]["qualificationStatus"],
                "graph-qualified-execution-pending",
            )
            self.assertEqual(supported[workflow_id]["runtimeQualificationStatus"], "unqualified")
            self.assertEqual(supported[workflow_id]["optimizationQualificationStatus"], "unqualified")
            self.assertEqual(supported[workflow_id]["qualifiedRuntimeProfiles"], [])

    def test_template_and_gallery_source_fingerprints_remain_current(self):
        expected_bundle_hash = hashlib.sha256(TEMPLATE_BUNDLE.read_bytes()).hexdigest()
        self.assertEqual(self.ledger["scope"]["templateBundleSha256"], expected_bundle_hash)
        ledger_gallery_ids = {item["id"] for item in self.ledger["publicTemplates"] if item["galleryExamplePresent"]}
        if GALLERY_MANIFEST.is_file():
            gallery = json.loads(GALLERY_MANIFEST.read_text(encoding="utf-8"))
            gallery_ids = {item["templateId"] for item in gallery["examples"]}
            self.assertEqual(ledger_gallery_ids, gallery_ids)
        else:
            source = json.loads((ROOT / "web" / "assets" / "template-asset-source.v1.json").read_text())
            self.assertEqual(source["mode"], "huggingface")
            self.assertRegex(source["revision"], r"^[0-9a-f]{40}$")
            self.assertRegex(source["assetSetId"], r"^sha256:canonical-json:[0-9a-f]{64}$")
            self.assertEqual(len(ledger_gallery_ids), 213)

    def test_remote_asset_build_requires_an_explicit_reviewed_gallery_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(UpstreamCoverageError, r"--gallery-manifest"):
                _load_reviewed_gallery_manifest(root, None)

            reviewed_manifest = root / "reviewed-gallery.json"
            reviewed_manifest.write_text('{"schemaVersion":2,"examples":[]}\n', encoding="utf-8")
            self.assertEqual(
                _load_reviewed_gallery_manifest(root, reviewed_manifest),
                {"schemaVersion": 2, "examples": []},
            )

    def test_generator_matches_when_reviewed_sources_are_available(self):
        diffusers_source = os.environ.get("MODIFF_DIFFUSERS_SOURCE")
        transformers_source = os.environ.get("MODIFF_TRANSFORMERS_SOURCE")
        transformers_wheel = os.environ.get("MODIFF_TRANSFORMERS_WHEEL")
        gallery_manifest = os.environ.get("MODIFF_TEMPLATE_GALLERY_MANIFEST")
        if gallery_manifest is None and GALLERY_MANIFEST.is_file():
            gallery_manifest = str(GALLERY_MANIFEST)
        if not all((diffusers_source, transformers_source, transformers_wheel, gallery_manifest)):
            self.skipTest(
                "Set the reviewed MODIFF_*_SOURCE/WHEEL and MODIFF_TEMPLATE_GALLERY_MANIFEST variables to run "
                "upstream source drift checks."
            )
        generated = build_upstream_coverage(
            ROOT,
            diffusers_source=Path(diffusers_source),
            transformers_source=Path(transformers_source),
            transformers_wheel=Path(transformers_wheel),
            gallery_manifest=Path(gallery_manifest),
        )
        self.assertEqual(render_upstream_coverage(generated), UPSTREAM_COVERAGE_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
