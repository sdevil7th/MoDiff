import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from modiff.public_template_reconciliation import (
    BUCKET_CURRENT,
    BUCKET_NEVER,
    BUCKET_STALE,
    BUCKET_UNMAPPED,
    PublicTemplateReconciliationError,
    build_public_template_reconciliation,
    classify_public_template,
    write_public_template_reconciliation,
)


ROOT = Path(__file__).resolve().parents[1]


def _template(
    template_id,
    *,
    workflow="FluxPipeline:text_to_image",
    historical=None,
    last_run=None,
    missing=None,
    eligible=False,
):
    return {
        "id": template_id,
        "label": template_id.replace("_", " "),
        "canonicalWorkflowId": workflow,
        "modelType": "FluxPipeline",
        "mode": "text_to_image",
        "historicalEvidence": historical,
        "lastSuccessfulRealRun": last_run,
        "missingReleaseEvidence": missing or [],
        "releaseEligible": eligible,
        "reviewedExampleQualityReviewStatus": None if historical is None else "approved_reviewed",
        "reviewedExampleVerificationStatus": None if historical is None else "reviewed",
    }


class PublicTemplateReconciliationTests(unittest.TestCase):
    def test_reviewed_native_sound_edit_keeps_its_receipt_without_a_model_workflow(self):
        output = "sha256:bytes:" + "a" * 64
        graph = "sha256:canonical-graph-v1:" + "b" * 64
        receipt = {
            "templateId": "mix", "proofKind": "native_template_replay",
            "evidenceMatch": "exact_reviewed_template_replay", "graphHash": graph,
            "outputHash": output, "provenanceHash": "sha256:" + "c" * 64, "modelRevision": None,
        }
        template = {**_template("mix", workflow=None, last_run=receipt, eligible=True),
                    "modelType": "BuiltinVideoOperation", "graphHash": graph,
                    "qualificationReceiptScope": receipt["evidenceMatch"], "exactModelRevision": None}
        self.assertEqual(classify_public_template(template)["bucket"], BUCKET_CURRENT)
        for changes in ({"modelType": "WanVideoPipeline"}, {"graphHash": "different"},
                        {"lastSuccessfulRealRun": None}, {"qualificationReceiptScope": None},
                        {"missingReleaseEvidence": ["graph_hash"]}, {"releaseEligible": False}):
            with self.subTest(changes=changes), self.assertRaises(PublicTemplateReconciliationError):
                classify_public_template({**template, **changes})

        scope = "reviewed_shots_and_assembly"
        model = "example/film@" + "e" * 40
        film = {**template, "modelType": "WanVideoPipeline", "canonicalWorkflowId": "WanVideoPipeline:text_to_video",
                "qualificationReceiptScope": scope, "exactModelRevision": model,
                "lastSuccessfulRealRun": {**receipt, "modelRevision": model, "evidenceMatch": scope,
                                          "proofKind": "native_shots_and_assembly"}}
        self.assertEqual(classify_public_template(film)["action"], "keep_reviewed_native_template")
        with self.assertRaises(PublicTemplateReconciliationError):
            classify_public_template({**film, "exactModelRevision": "different"})

    def test_unmapped_historical_template_remains_held_without_a_canary(self):
        template = _template(
            "held_template",
            workflow=None,
            historical={"status": "no_canonical_workflow", "reasons": ["canonical_workflow"]},
            missing=["graph_hash", "successful_real_run_receipt"],
        )
        ledger = build_public_template_reconciliation(
            ROOT,
            release_contract={
                "templates": [template],
                "coverage": {"currentHistoricalEvidenceCount": 0, "historicalEvidenceCount": 1},
            },
        )
        item = ledger["items"][0]
        self.assertEqual(item["bucket"], "canonical_workflow_required")
        self.assertEqual(item["action"], "establish_canonical_workflow_before_canary")
        self.assertIsNone(item["canonicalWorkflowId"])
        self.assertFalse(item["releaseEligible"])
        self.assertTrue(item["doNotRerunHere"])
        self.assertEqual(ledger["summary"]["canonicalWorkflowRequiredCount"], 1)
        self.assertEqual(ledger["summary"]["currentKeepCount"], 0)
        self.assertEqual(ledger["summary"]["staleCanaryCount"], 0)

    def test_unmapped_template_rejects_contradictory_or_malformed_authority(self):
        valid = _template(
            "held_template",
            workflow=None,
            historical={"status": "no_canonical_workflow", "reasons": ["canonical_workflow"]},
            missing=["graph_hash"],
        )
        for changes in (
            {"releaseEligible": True},
            {"lastSuccessfulRealRun": {"capturedAt": "2026-11-03"}},
            {"missingReleaseEvidence": []},
            {"canonicalWorkflowId": ""},
            {"canonicalWorkflowId": 42},
            {"historicalEvidence": {"status": "current"}},
            {"canonicalWorkflowId": "FluxPipeline:text_to_image"},
        ):
            with self.subTest(changes=changes), self.assertRaises(PublicTemplateReconciliationError):
                classify_public_template({**valid, **changes})

    def test_unmapped_first_example_is_held_and_missing_key_is_not_authority(self):
        template = _template("new_template", workflow=None, missing=["graph_hash"])
        item = classify_public_template(template)
        self.assertEqual(item["bucket"], BUCKET_UNMAPPED)
        del template["canonicalWorkflowId"]
        with self.assertRaisesRegex(PublicTemplateReconciliationError, "missing canonicalWorkflowId"):
            classify_public_template(template)

    def test_classifies_current_stale_and_never_had_example(self):
        current = classify_public_template(
            _template(
                "keep_me",
                historical={"status": "current", "reasons": [], "missingBackendNodes": []},
                last_run={"capturedAt": "2026-07-28T00:00:00Z", "verificationStatus": "reviewed"},
            )
        )
        stale = classify_public_template(
            _template(
                "stale_me",
                historical={
                    "status": "stale",
                    "reasons": ["canonical_workflow_node_contract_mismatch"],
                    "missingBackendNodes": [],
                },
            )
        )
        missing = classify_public_template(_template("never_me", historical=None, missing=["approved_gallery_example"]))
        self.assertEqual(current["bucket"], BUCKET_CURRENT)
        self.assertEqual(current["action"], "keep_historical_example")
        self.assertEqual(stale["bucket"], BUCKET_STALE)
        self.assertEqual(stale["action"], "plan_canary_rerun_on_qualification_host")
        self.assertEqual(missing["bucket"], BUCKET_NEVER)
        self.assertEqual(missing["action"], "plan_first_example_canary_on_qualification_host")
        self.assertTrue(current["doNotRerunHere"])

    def test_current_without_a_real_run_is_rejected(self):
        with self.assertRaisesRegex(PublicTemplateReconciliationError, "without lastSuccessfulRealRun"):
            classify_public_template(_template("broken", historical={"status": "current", "reasons": []}))

    def test_private_recipe_can_supersede_stale_media_without_releasing_it(self):
        recipe = {
            **_template("private_recipe", eligible=True, historical={"status": "stale", "reasons": []}),
            "graphHash": "current-graph", "exactModelRevision": "pinned-model", "preview": "withheld",
            "qualificationReceiptScope": "research_academic_only", "reviewedExampleReleaseApproved": False,
            "lastSuccessfulRealRun": {
                "proofKind": "real_backend_private_workflow", "evidenceMatch": "exact_private_template",
                "canonicalWorkflowHash": "current-graph", "modelRevision": "pinned-model", "templateId": "private_recipe",
            },
        }
        for historical in (None, recipe["historicalEvidence"]):
            item = classify_public_template({**recipe, "historicalEvidence": historical})
            self.assertEqual(item["bucket"], BUCKET_CURRENT)
            self.assertEqual(item["action"], "keep_private_execution_withhold_preview")
        for change in ({"graphHash": "other"}, {"exactModelRevision": "variant"}, {"preview": "published"},
                       {"reviewedExampleReleaseApproved": True}, {"qualificationReceiptScope": "unreviewed"},
                       {"id": "different"}):
            with self.subTest(change=change), self.assertRaisesRegex(PublicTemplateReconciliationError, "private execution"):
                classify_public_template({**recipe, **change})

    def test_legacy_current_status_remains_readable(self):
        current = classify_public_template(
            _template(
                "legacy_keep",
                historical={"status": "legacy_node_contract_match", "reasons": [], "missingBackendNodes": []},
                last_run={"capturedAt": "2026-07-28T00:00:00Z", "verificationStatus": "reviewed"},
            )
        )
        self.assertEqual(current["bucket"], BUCKET_CURRENT)

    def test_reviewed_retained_proof_keeps_the_registered_example(self):
        scope = "current_reviewed_retained_recipe"
        graph = "sha256:workflow-graph-v1:" + "a" * 64
        template = {
            **_template("retained_example", eligible=True),
            "graphHash": graph,
            "qualificationReceiptScope": scope,
            "reviewedExampleReleaseApproved": True,
            "lastSuccessfulRealRun": {
                "proofKind": "reviewed_retained_template_execution",
                "templateId": "retained_example",
                "evidenceMatch": scope,
                "canonicalWorkflowHash": graph,
                "qualityReviewStatus": "approved_reviewed",
            },
        }
        with TemporaryDirectory() as directory:
            ledger = build_public_template_reconciliation(
                Path(directory),
                release_contract={
                    "templates": [template],
                    "coverage": {"currentHistoricalEvidenceCount": 1, "historicalEvidenceCount": 0},
                },
            )
        self.assertEqual(ledger["items"][0]["action"], "keep_reviewed_retained_example")
        self.assertEqual(ledger["summary"]["currentKeepCount"], 1)
        self.assertEqual(ledger["summary"]["neverHadExampleCount"], 0)
        for changes in (
            {"qualificationReceiptScope": None},
            {"lastSuccessfulRealRun": None},
            {"graphHash": "different"},
            {"reviewedExampleReleaseApproved": False},
            {"releaseEligible": False},
            {"missingReleaseEvidence": ["approved_gallery_example"]},
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(
                PublicTemplateReconciliationError, "inconsistent reviewed retained Gallery evidence",
            ):
                classify_public_template({**template, **changes})

    def test_ledger_counts_and_refuses_to_rerun(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            contract = {
                "coverage": {
                    "currentHistoricalEvidenceCount": 1,
                    "historicalEvidenceCount": 2,
                },
                "templates": [
                    _template(
                        "keep_me",
                        historical={
                            "status": "legacy_node_contract_match",
                            "reasons": [],
                            "missingBackendNodes": [],
                        },
                        last_run={"capturedAt": "2026-07-28T00:00:00Z", "verificationStatus": "reviewed"},
                    ),
                    _template(
                        "stale_me",
                        workflow="AceStepAudioPipeline:audio_repaint",
                        historical={
                            "status": "stale",
                            "reasons": ["canonical_workflow_node_contract_mismatch"],
                            "missingBackendNodes": [],
                        },
                    ),
                    _template("never_me", workflow="AceStepAudioPipeline:text_to_audio", historical=None),
                ],
            }
            ledger = build_public_template_reconciliation(root, release_contract=contract)
            self.assertEqual(ledger["kind"], "public_template_reconciliation")
            self.assertTrue(ledger["boundary"]["blanketRerunForbidden"])
            self.assertFalse(ledger["boundary"]["graphsSubmitted"])
            self.assertEqual(
                ledger["summary"],
                {
                    "templateCount": 3,
                    "currentKeepCount": 1,
                    "staleCanaryCount": 1,
                    "neverHadExampleCount": 1,
                    "canonicalWorkflowRequiredCount": 0,
                    "staleReasonCounts": {"canonical_workflow_node_contract_mismatch": 1},
                    "localTechnicalReceiptOverlapCount": 0,
                },
            )

    def test_write_emits_json_and_html_without_submitting_graphs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            contract = {
                "coverage": {"currentHistoricalEvidenceCount": 0, "historicalEvidenceCount": 0},
                "templates": [_template("never_me", historical=None)],
            }
            (root / "data" / "release-contract.v1.json").write_text(json.dumps(contract), encoding="utf-8")
            ledger = write_public_template_reconciliation(root)
            pending = root / "review-pending" / "public-templates"
            self.assertTrue((pending / "reconciliation.v1.json").is_file())
            html = (pending / "index.html").read_text(encoding="utf-8")
            self.assertIn("Never had an example", html)
            self.assertIn("never_me", html)
            self.assertEqual(ledger["summary"]["neverHadExampleCount"], 1)

    def test_overlap_with_local_receipts_is_fail_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            receipts = root / "data" / "qualification" / "local-review"
            receipts.mkdir(parents=True)
            (receipts / "technical-candidates.v1.json").write_text(
                json.dumps({"receipts": [{"workflowId": "FluxPipeline:text_to_image"}]}),
                encoding="utf-8",
            )
            contract = {
                "coverage": {"currentHistoricalEvidenceCount": 0, "historicalEvidenceCount": 0},
                "templates": [_template("never_me", historical=None)],
            }
            with self.assertRaisesRegex(PublicTemplateReconciliationError, "overlap public templates"):
                build_public_template_reconciliation(root, release_contract=contract)


class PublicTemplateReconciliationLiveLedgerTests(unittest.TestCase):
    def test_local_release_contract_partitions_every_actual_historical_receipt(self):
        path = ROOT / "data" / "release-contract.v1.json"
        if not path.is_file():
            self.skipTest("Local release-contract ledger is not present.")
        ledger = build_public_template_reconciliation(ROOT)
        # This is an optional local evidence ledger, not a frozen fixture.
        # Installing the pinned Gallery or regenerating exact contracts changes
        # these counts legitimately. Verify every classification against its
        # actual source instead of hard-coding one machine's older inventory.
        templates = json.loads(path.read_text(encoding="utf-8"))["templates"]
        expected = {BUCKET_CURRENT: set(), BUCKET_STALE: set(), BUCKET_NEVER: set(), BUCKET_UNMAPPED: set()}
        for template in templates:
            evidence = template.get("historicalEvidence")
            if template.get("qualificationReceiptScope") in {"exact_reviewed_template_replay", "reviewed_shots_and_assembly"}:
                receipt = template["lastSuccessfulRealRun"]
                self.assertTrue(template["releaseEligible"])
                self.assertEqual(receipt["evidenceMatch"], template["qualificationReceiptScope"])
                self.assertEqual(receipt["graphHash"], template["graphHash"])
                self.assertEqual(receipt["templateId"], template["id"])
                expected[BUCKET_CURRENT].add(template["id"])
            elif template["canonicalWorkflowId"] is None:
                self.assertIsNone(template["lastSuccessfulRealRun"])
                self.assertFalse(template["releaseEligible"])
                self.assertIn("graph_hash", template["missingReleaseEvidence"])
                expected[BUCKET_UNMAPPED].add(template["id"])
            elif template.get("qualificationReceiptScope") == "current_reviewed_retained_recipe":
                self.assertTrue(template["releaseEligible"])
                self.assertTrue(template["reviewedExampleReleaseApproved"])
                self.assertEqual(template["lastSuccessfulRealRun"]["proofKind"], "reviewed_retained_template_execution")
                expected[BUCKET_CURRENT].add(template["id"])
            elif (template.get("lastSuccessfulRealRun") or {}).get("evidenceMatch") == "exact_private_template":
                self.assertTrue(template["releaseEligible"])
                self.assertFalse(template["reviewedExampleReleaseApproved"])
                self.assertEqual(template["preview"], "withheld")
                self.assertEqual(template["lastSuccessfulRealRun"]["canonicalWorkflowHash"], template["graphHash"])
                expected[BUCKET_CURRENT].add(template["id"])
            elif evidence is None:
                expected[BUCKET_NEVER].add(template["id"])
            elif evidence["status"] == "stale":
                expected[BUCKET_STALE].add(template["id"])
            else:
                self.assertIn(evidence["status"], {"current", "legacy_node_contract_match"})
                self.assertIsInstance(template["lastSuccessfulRealRun"], dict)
                expected[BUCKET_CURRENT].add(template["id"])
        self.assertEqual(len(ledger["items"]), len(templates))
        self.assertEqual(ledger["summary"]["templateCount"], len(templates))
        for bucket, count_key in (
            (BUCKET_CURRENT, "currentKeepCount"),
            (BUCKET_STALE, "staleCanaryCount"),
            (BUCKET_NEVER, "neverHadExampleCount"),
            (BUCKET_UNMAPPED, "canonicalWorkflowRequiredCount"),
        ):
            self.assertEqual(ledger["summary"][count_key], len(expected[bucket]))
            self.assertEqual(
                {item["templateId"] for item in ledger["items"] if item["bucket"] == bucket}, expected[bucket]
            )
        self.assertEqual(ledger["summary"]["localTechnicalReceiptOverlapCount"], 0)
        self.assertTrue(ledger["policy"]["blanketRerunForbidden"])


if __name__ == "__main__":
    unittest.main()
