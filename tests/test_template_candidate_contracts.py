import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from modiff.template_candidate_contracts import (
    TemplateCandidateContractError,
    _coverage_partition,
    _workflow_records,
    build_template_candidate_contract_ledger,
    render_template_candidate_contract_ledger,
    validate_template_candidate_contract_ledger,
)


ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "data" / "template-candidate-contracts.v1.json"
MANIFEST_PATH = ROOT / "data" / "workflow-library-manifest.json"
COVERAGE_PATH = ROOT / "data" / "upstream-coverage.v1.json"
COMFY_PATH = ROOT / "data" / "research" / "comfy-workflow-catalog.v1.json"
MANIFEST_BINDING_FIELDS = (
    "pipelineClasses",
    "requiredArtifacts",
    "requiredInputs",
    "qualificationStatus",
    "graphQualificationStatus",
    "runtimeQualificationStatus",
    "optimizationQualificationStatus",
    "qualifiedRuntimeProfiles",
    "qualificationScope",
)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _reseal(value):
    semantic = dict(value)
    semantic.pop("contentHash", None)
    encoded = json.dumps(
        semantic,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    value["contentHash"] = "sha256:" + hashlib.sha256(encoded).hexdigest()


def _needs_input_examples(required_inputs):
    if isinstance(required_inputs, list):
        return bool(required_inputs)
    return any(required_inputs.get(field) for field in ("requiredImages", "requiredVideos", "requiredAudio"))


class TemplateCandidateContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger = _load(LEDGER_PATH)
        cls.manifest = _load(MANIFEST_PATH)
        cls.coverage = _load(COVERAGE_PATH)
        cls.comfy = _load(COMFY_PATH)

    def test_checked_in_ledger_is_deterministic_and_valid(self):
        validated = validate_template_candidate_contract_ledger(self.ledger, root=ROOT)
        self.assertEqual(validated, self.ledger)
        self.assertEqual(build_template_candidate_contract_ledger(ROOT), self.ledger)
        self.assertEqual(render_template_candidate_contract_ledger(self.ledger), LEDGER_PATH.read_text())
        self.assertEqual(
            self.ledger["summary"],
            {
                "canonicalWorkflowCount": 225,
                "publicTemplateCount": 217,
                "canonicalWorkflowsWithPublicTemplates": 195,
                "canonicalWorkflowsWithExecutablePublicTemplates": 184,
                "candidateContractCount": 41,
                "mediaKindCounts": {"audio": 3, "image": 29, "json": 3, "video": 6},
                "contractsRequiringInputExamples": 26,
                "contractsWithComfyResearchRecords": 0,
                "comfyResearchRecordCount": 0,
                "comfyMappingStatusCounts": {},
            },
        )

    def test_previously_admitted_workflows_keep_their_exact_public_or_candidate_binding(self):
        registered = {
            "hunyuan_pag_burgundy_knight": "HunyuanDiTPAGPipeline:text_to_image",
            "sd15_pag_mountain_lake_watercolor": "StableDiffusionPAGPipeline:edit_image",
            "sd15_pag_cobalt_studio_repair": "StableDiffusionPAGPipeline:inpaint",
            "spandrel_tram_shelter_video_2x": "SpandrelVideoUpscale:video_upscale",
            "flux_canny_black_ink_cube": "FluxCannyPipeline:control_edit_image",
            "flux_depth_marine_teal_bow_edit": "FluxDepthPipeline:control_edit_image",
            "pixart_sigma_terracotta_herbs": "PixArtSigmaPipeline:text_to_image",
            "pixart_sigma_pag_pink_mascot": "PixArtSigmaPAGPipeline:text_to_image",
            "ddpm_cifar32_technical_preview": "DDPMPipeline:unconditional_image",
            "consistency_64_technical_preview": "ConsistencyModelPipeline:unconditional_image",
            "shap_e_traffic_cone_turntable": "ShapEPipeline:text_to_3d",
        }
        expected = {
            "BuiltinAudioOperation:audio_trim",
            "BuiltinAudioOperation:audio_join",
            "BuiltinAudioOperation:audio_loudness_match",
            "BuiltinDataOperation:text_select",
            "BuiltinDataOperation:data_conversion",
            "BuiltinDataOperation:graph_utility",
            "BuiltinVideoOperation:frame_interpolation",
            "BuiltinImageOperation:image_stitch",
        }
        contracts_by_id = {row["canonicalWorkflowId"]: row for row in self.ledger["contracts"]}
        public_by_id = {row["id"]: row for row in self.coverage["publicTemplates"]}

        for template_id, workflow_id in registered.items():
            self.assertNotIn(workflow_id, contracts_by_id)
            template = public_by_id[template_id]
            self.assertEqual(template["canonicalWorkflowId"], workflow_id)
            self.assertTrue(template["reviewedGalleryExample"])
        self.assertTrue(expected <= contracts_by_id.keys())
        for workflow_id in expected:
            contract = contracts_by_id[workflow_id]
            self.assertEqual(contract["publicationState"], "hidden_candidate")
            self.assertEqual(contract["assetState"], "not_generated")
            self.assertEqual(contract["assets"], [])
            self.assertEqual(contract["evidenceState"]["maximumClaim"], "canonical_graph_binding_only")

    def test_experimental_public_media_cannot_reseal_an_executable_coverage_claim(self):
        records, supported = _workflow_records(ROOT, self.manifest)
        for field in ("publicTemplates", "canonicalWorkflows"):
            changed = copy.deepcopy(self.coverage)
            target = next(row for row in changed[field] if row["status"] == "contract-only")
            target["status"] = "executable"
            _reseal(changed)
            with self.subTest(field=field), self.assertRaises(TemplateCandidateContractError):
                _coverage_partition(changed, records, supported)

    def test_standalone_sound_edit_cannot_drop_its_action_contract_or_claim_a_model_workflow(self):
        records, supported = _workflow_records(ROOT, self.manifest)
        for change in ({"builtinTemplateActions": []}, {"canonicalWorkflowId": "WanTI2VPipeline:text_to_video"}):
            changed = copy.deepcopy(self.coverage)
            mix = next(row for row in changed["publicTemplates"] if row["canonicalWorkflowId"] is None)
            mix.update(change)
            _reseal(changed)
            with self.subTest(change=change), self.assertRaises(TemplateCandidateContractError):
                _coverage_partition(changed, records, supported)

    def test_candidates_are_the_exact_complement_of_executable_public_template_workflows(self):
        manifest_by_id = {
            row["id"]: row
            for row in [*self.manifest["workflows"], *self.manifest["experimentalWorkflows"]]
        }
        public_templates = self.coverage["publicTemplates"]
        public_workflow_ids = {row["canonicalWorkflowId"] for row in public_templates if row["status"] == "executable" and row["canonicalWorkflowId"] is not None}
        coverage_public_workflow_ids = {
            row["id"] for row in self.coverage["canonicalWorkflows"] if row["publicTemplateIds"] and row["status"] == "executable"
        }
        contracts_by_id = {row["canonicalWorkflowId"]: row for row in self.ledger["contracts"]}

        self.assertEqual(len(public_templates), 217)
        experimental_public_ids = {row["canonicalWorkflowId"] for row in public_templates if row["status"] == "contract-only"}
        self.assertEqual(len(experimental_public_ids), 11)
        self.assertTrue(experimental_public_ids <= set(contracts_by_id))
        self.assertEqual(len(public_workflow_ids), 184)
        self.assertIn("AceStepAudioPipeline:text_to_audio:ace_step_lyric_music_video", public_workflow_ids)
        self.assertIn("HuggingFaceSpeechRecognitionModel:speech_to_text", public_workflow_ids)
        self.assertIn("LatentConsistencyModelPipeline:edit_image", public_workflow_ids)
        self.assertIn("SanaSprintPipeline:edit_image", public_workflow_ids)
        self.assertIn("SanaPAGPipeline:text_to_image", public_workflow_ids)
        self.assertEqual(public_workflow_ids, coverage_public_workflow_ids)
        self.assertEqual(len(contracts_by_id), len(self.ledger["contracts"]))
        self.assertEqual(set(contracts_by_id), set(manifest_by_id) - public_workflow_ids)
        self.assertFalse(set(contracts_by_id) & public_workflow_ids)
        self.assertEqual(len(contracts_by_id), 41)
        experimental_public_pairs = {
            "flux2_dev_text_to_image": "Flux2ModularPipeline:text_to_image",
            "cosmos3_super_text_to_image": "Cosmos3OmniModularPipeline:text_to_image",
        }
        public_by_id = {row["id"]: row for row in public_templates}
        sana = public_by_id["sana_sprint_monochrome_tiger"]
        self.assertEqual(sana["canonicalWorkflowId"], "SanaSprintPipeline:edit_image")
        self.assertEqual(sana["status"], "executable")
        for template_id, workflow_id in experimental_public_pairs.items():
            self.assertEqual(public_by_id[template_id]["canonicalWorkflowId"], workflow_id)
            self.assertNotIn(workflow_id, contracts_by_id)


        for workflow_id, contract in contracts_by_id.items():
            manifest = manifest_by_id[workflow_id]
            for field in ("modelType", "mode", "mediaKind", "graphPath", "graphHash", *MANIFEST_BINDING_FIELDS):
                self.assertEqual(contract[field], manifest[field], f"{workflow_id} field {field}")

    def test_public_ctc_recipe_keeps_canonical_runtime_qualification_unchanged(self):
        workflow_id = "HuggingFaceCTCSpeechRecognitionModel:speech_to_text"
        template = next(row for row in self.coverage["publicTemplates"] if row["id"] == "wav2vec2_station_announcement")
        self.assertEqual(template["canonicalWorkflowId"], workflow_id)
        self.assertEqual(template["status"], "executable")
        self.assertEqual(template["readinessPolicy"], "requires_input")
        self.assertEqual(template["mode"], "speech_to_text")
        self.assertTrue(template["reviewedGalleryExample"])
        self.assertFalse(any(row["canonicalWorkflowId"] == workflow_id for row in self.ledger["contracts"]))
        manifest = next(row for row in self.manifest["workflows"] if row["id"] == workflow_id)
        self.assertEqual(manifest["mediaKind"], "json")
        self.assertEqual(manifest["pipelineClasses"], ["AutoModelForCTC"])
        self.assertEqual(manifest["requiredArtifacts"], ["facebook/wav2vec2-base-960h"])
        self.assertEqual(manifest["requiredInputs"]["requiredAudio"], ["sourceAudio"])
        self.assertEqual(manifest["runtimeQualificationStatus"], "unqualified")
        self.assertEqual(manifest["optimizationQualificationStatus"], "unqualified")
        self.assertEqual(manifest["qualifiedRuntimeProfiles"], [])

    def test_authoring_assets_publication_and_evidence_remain_pending(self):
        self.assertEqual(
            self.ledger["boundary"],
            {
                "studioVisible": False,
                "publicTemplate": False,
                "importsComfyGraphs": False,
                "executesComfyNodes": False,
                "downloadsModelsOrMedia": False,
                "generatesMedia": False,
                "allowsZeroAssets": True,
                "comfyMappingMeaning": "semantic_comparison_candidate_only",
                "qualificationMetadataMeaning": "exact_manifest_binding_not_candidate_evidence",
                "maximumEvidenceClaim": "canonical_graph_binding_only",
                "publicPreviewsQualifyCanonicalGraphs": False,
            },
        )
        forbidden_claim_fields = {
            "verificationStatus",
            "readinessPolicy",
            "qualityReviewStatus",
            "executionEvidence",
            "runtimeEvidence",
            "qualityEvidence",
            "publicTemplateIds",
        }
        manifest_by_id = {
            row["id"]: row
            for row in [*self.manifest["workflows"], *self.manifest["experimentalWorkflows"]]
        }
        for contract in self.ledger["contracts"]:
            self.assertTrue(forbidden_claim_fields.isdisjoint(contract))
            self.assertEqual(contract["publicationState"], "hidden_candidate")
            self.assertEqual(contract["assetState"], "not_generated")
            self.assertEqual(contract["assets"], [])
            self.assertEqual(
                contract["evidenceState"],
                {
                    "maximumClaim": "canonical_graph_binding_only",
                    "execution": "not_claimed",
                    "runtime": "not_claimed",
                    "quality": "not_claimed",
                },
            )
            authoring = contract["authoringState"]
            self.assertEqual(authoring["status"], "authoring_required")
            self.assertEqual(authoring["prompt"], "required_if_applicable")
            self.assertEqual(authoring["defaults"], "required")
            expected_input_state = (
                "required"
                if _needs_input_examples(manifest_by_id[contract["canonicalWorkflowId"]]["requiredInputs"])
                else "not_applicable"
            )
            self.assertEqual(authoring["inputExamples"], expected_input_state)

        # The real checked-in ledger is the zero-asset case: validation must not
        # require fabricated thumbnails, examples, hashes, or media paths.
        self.assertEqual(validate_template_candidate_contract_ledger(self.ledger, root=ROOT), self.ledger)

    def test_every_applicable_comfy_mapping_is_preserved_without_graph_payloads(self):
        candidate_ids = {row["canonicalWorkflowId"] for row in self.ledger["contracts"]}
        expected = {workflow_id: [] for workflow_id in candidate_ids}
        for record_type, field in (("template", "templates"), ("blueprint", "blueprints")):
            for row in self.comfy[field]:
                target = row.get("candidateMapping", {}).get("moDiffWorkflowId")
                if target in candidate_ids:
                    expected[target].append(
                        {
                            "recordType": record_type,
                            "id": row["id"],
                            "mappingStatus": row["mappingStatus"],
                        }
                    )
        for rows in expected.values():
            rows.sort(key=lambda item: (item["recordType"], item["id"]))
        actual = {row["canonicalWorkflowId"]: row["comfyResearchRecords"] for row in self.ledger["contracts"]}
        self.assertEqual(actual, expected)
        self.assertEqual(sum(bool(rows) for rows in actual.values()), 0)
        self.assertEqual(sum(len(rows) for rows in actual.values()), 0)

        forbidden_keys = {"edges", "graph", "links", "nodes", "workflow"}

        def visit(value):
            if isinstance(value, dict):
                self.assertTrue(forbidden_keys.isdisjoint(value))
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(self.ledger)

    def test_source_provenance_is_bound_to_exact_checked_in_bytes(self):
        source_paths = {
            "workflowManifest": MANIFEST_PATH,
            "upstreamCoverage": COVERAGE_PATH,
            "comfyResearchCatalog": COMFY_PATH,
        }
        for source_name, path in source_paths.items():
            expected = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(self.ledger["sources"][source_name]["sha256"], expected)

        self.assertEqual(
            self.ledger["sources"]["upstreamCoverage"]["contentHash"],
            self.coverage["contentHash"],
        )
        self.assertEqual(
            self.ledger["sources"]["comfyResearchCatalog"]["revision"],
            self.comfy["source"]["revision"],
        )

    def test_self_consistent_tampering_still_fails_against_current_sources(self):
        mutations = []

        publication = copy.deepcopy(self.ledger)
        publication["contracts"][0]["publicationState"] = "public"
        mutations.append(publication)

        graph = copy.deepcopy(self.ledger)
        graph["contracts"][0]["graphHash"] = "0" * 64
        mutations.append(graph)

        public_overlap = copy.deepcopy(self.ledger)
        public_overlap["contracts"][0]["canonicalWorkflowId"] = self.coverage["publicTemplates"][0][
            "canonicalWorkflowId"
        ]
        mutations.append(public_overlap)

        unrelated_comfy_record = copy.deepcopy(self.ledger)
        reference = self.comfy["templates"][0]
        unrelated_comfy_record["contracts"][0]["comfyResearchRecords"].append(
            {"recordType": "template", "id": reference["id"], "mappingStatus": reference["mappingStatus"]}
        )
        mutations.append(unrelated_comfy_record)

        source_hash = copy.deepcopy(self.ledger)
        source_hash["sources"]["workflowManifest"]["sha256"] = "sha256:" + "0" * 64
        mutations.append(source_hash)

        for mutated in mutations:
            _reseal(mutated)
            with self.subTest(workflow=mutated["contracts"][0]["canonicalWorkflowId"]):
                with self.assertRaises(TemplateCandidateContractError):
                    validate_template_candidate_contract_ledger(mutated, root=ROOT)

    def test_cli_checks_and_validates_without_external_sources(self):
        for option in ("--check", "--validate"):
            result = subprocess.run(
                [sys.executable, "scripts/generate_template_candidate_contracts.py", option],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
