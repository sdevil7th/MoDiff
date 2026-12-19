import json
import os
import subprocess
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from modiff import optimization_packages as optimizations
from modiff import runtime_overlays
from modiff.optional_runtimes import (
    AITER_KERNELS_RUNTIME_PROFILE_ID,
    DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID,
    METAL_KERNELS_RUNTIME_PROFILE_ID,
)


class OptimizationPackageTests(unittest.TestCase):
    ACTIVE_ENVIRONMENT_ID = "runtime-9-cafebabe"

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        # macOS /var and Windows short-name TEMP paths can be aliases. The
        # mocked package root must match the canonical paths used in production.
        root = Path(self.temporary.name).resolve(strict=True)
        self.path_patchers = [
            mock.patch.object(optimizations, "OPTIMIZATION_ROOT", root),
            mock.patch.object(optimizations, "ENVIRONMENTS_DIR", root / "environments"),
            mock.patch.object(optimizations, "STAGING_DIR", root / "staging"),
            mock.patch.object(optimizations, "ARTIFACTS_DIR", root / "artifacts"),
            mock.patch.object(optimizations, "MANAGED_ROOT", root),
            mock.patch.object(optimizations, "STATE_PATH", root / "state.json"),
            mock.patch.object(optimizations, "RECEIPTS_PATH", root / "receipts.json"),
            mock.patch.object(optimizations, "PROMOTION_PATH", root / "promotion.json"),
        ]
        for patcher in self.path_patchers:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.path_patchers):
            patcher.stop()
        self.temporary.cleanup()

    def create_environment(self, environment_id):
        root = optimizations.ENVIRONMENTS_DIR / environment_id
        site_packages = root / "site-packages"
        site_packages.mkdir(parents=True)
        (root / "manifest.json").write_text(
            json.dumps({"id": environment_id, "capabilities": ["torchao"]}),
            encoding="utf-8",
        )
        (root / "validation.json").write_text(
            json.dumps({"status": "passed"}),
            encoding="utf-8",
        )
        return root

    def set_active_environment(self, environment_id):
        state = optimizations._default_state()
        state["activeEnvironmentId"] = environment_id
        state["activeTrustClass"] = "legacy_optimization"
        optimizations._write_state(state)

    @staticmethod
    def lease():
        return SimpleNamespace(cancel_event=threading.Event())

    def test_catalog_is_profile_gated_and_disabled_by_default(self):
        catalog = optimizations.public_catalog(
            runtime_profile={"installed": "amd-rocm-linux"},
            hardware={"torch": {"version": "2.9.1+rocm7.2"}, "amd_architectures": ["gfx1151"]},
        )
        by_id = {item["id"]: item for item in catalog["capabilities"]}
        self.assertNotIn("aiter", by_id)
        self.assertTrue(by_id["torchao"]["compatible"])
        self.assertFalse(by_id["hub_attention_kernels"]["compatible"])
        self.assertFalse(by_id["torchao"]["enabled"])
        self.assertFalse(by_id["torchao"]["canInstall"])
        self.assertFalse(by_id["torchao"]["canEnable"])
        self.assertFalse(by_id["torchao"]["deliveryQualified"])
        self.assertFalse(by_id["torchao"]["availableForExecution"])
        self.assertIn("immutable artifact lock", by_id["torchao"]["disabledReason"])

    def test_reviewed_nvidia_base_bitsandbytes_is_execution_available(self):
        native = optimizations.OPTIMIZATION_ROOT / "native-site"
        package = native / "bitsandbytes"
        metadata = native / "bitsandbytes-0.50.0.dist-info"
        package.mkdir(parents=True)
        metadata.mkdir()
        (package / "__init__.py").write_text("# Origin fixture; not imported", encoding="utf-8")
        distribution = SimpleNamespace(version="0.50.0", _path=metadata)
        module_spec = SimpleNamespace(origin=str(package / "__init__.py"),
                                      submodule_search_locations=[str(package)])
        with (
            mock.patch.object(optimizations, "_package_version", return_value="0.50.0"),
            mock.patch.object(optimizations, "_normalized_platform", return_value="linux"),
            mock.patch.object(optimizations.importlib.metadata, "distribution", return_value=distribution),
            mock.patch.object(optimizations.importlib.util, "find_spec", return_value=module_spec),
            mock.patch.object(optimizations.sysconfig, "get_paths", return_value={"purelib": str(native), "platlib": str(native)}),
        ):
            catalog = optimizations.public_catalog(
                runtime_profile={"installed": "nvidia-cuda"},
                hardware={"torch": {"version": "2.8.0"}},
            )
        bitsandbytes = next(item for item in catalog["capabilities"] if item["id"] == "bitsandbytes")
        self.assertTrue(bitsandbytes["compatible"])
        self.assertTrue(bitsandbytes["deliveryQualified"])
        self.assertEqual(bitsandbytes["delivery"], "base_profile")
        self.assertTrue(bitsandbytes["availableForExecution"])
        self.assertIsNone(bitsandbytes["disabledReason"])

    def test_active_qualified_quanto_overlay_is_execution_available(self):
        profile_id = optimizations.TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID
        runtime_catalog = {
            "profiles": [
                {
                    "id": profile_id,
                    "contractState": "qualified",
                    "cutoverReady": True,
                    "overlayStatus": "active",
                }
            ]
        }
        with (
            mock.patch.object(optimizations, "_package_version", return_value="0.2.7"),
            mock.patch.object(optimizations, "_normalized_platform", return_value="linux"),
        ):
            catalog = optimizations.public_catalog(
                runtime_profile={"installed": "amd-rocm-linux"},
                hardware={"torch": {"version": "2.9.1+rocm7.2"}},
                optional_runtime_catalog=runtime_catalog,
            )
        quanto = next(item for item in catalog["capabilities"] if item["id"] == "optimum_quanto")
        self.assertTrue(quanto["compatible"])
        self.assertTrue(quanto["deliveryQualified"])
        self.assertEqual(quanto["delivery"], "optional_overlay")
        self.assertTrue(quanto["availableForExecution"])
        self.assertEqual(quanto["optionalRuntimeProfileId"], profile_id)
        self.assertIsNone(quanto["disabledReason"])

    def sealed_package_catalog(self, provider_id, mutate=None):
        torchao = provider_id == optimizations.TORCHAO_RUNTIME_PROFILE_ID
        platform, package, version = ("linux", "torchao", "0.17.0") if torchao else ("windows", "bitsandbytes", "0.50.0")
        declared = optimizations.OPTIONAL_RUNTIME_PROFILES[
            provider_id if torchao else optimizations.TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_RUNTIME_PROFILE_ID
        ]
        provider = optimizations.OPTIONAL_RUNTIME_PROFILES[provider_id]
        site = optimizations.ENVIRONMENTS_DIR / self.ACTIVE_ENVIRONMENT_ID / "site-packages"
        site.mkdir(parents=True, exist_ok=True)
        fixture = {
            "packageRoot": site,
            "state": {
                "_storageStatus": "ok",
                "activeEnvironmentId": self.ACTIVE_ENVIRONMENT_ID,
                "activeTrustClass": "artifact_locked_optional",
            },
            "catalog": {
                "schemaVersion": 1,
                "profiles": [{
                    "id": declared.id, "specDigest": declared.spec_digest,
                    "status": "present_unqualified", "contractState": "qualified",
                    "cutoverReady": True, "installActionAvailable": True,
                    "activationAvailable": True, "platform": platform,
                    "machine": "x86_64", "overlayStatus": "active",
                }],
                "overlay": {
                    "processLoadStatus": "active",
                    "state": {"activeEnvironmentId": self.ACTIVE_ENVIRONMENT_ID,
                              "activeStatus": "active"},
                },
            },
            "inspection": {
                "status": "recorded", "sitePackages": str(site),
                "validation": {"status": "passed"},
                "manifest": {
                    "trustClass": "artifact_locked_optional",
                    "specs": [{"kind": "optional_runtime", "id": provider.id,
                               "specDigest": provider.spec_digest}],
                },
            },
            "environment": {
                "MODIFF_RUNTIME_OVERLAY_STATUS": "active",
                "MODIFF_OPTIMIZATION_ENVIRONMENT": self.ACTIVE_ENVIRONMENT_ID,
            },
        }
        if mutate is not None:
            mutate(fixture)
        with (
            mock.patch.dict(os.environ, fixture["environment"]),
            mock.patch("modiff.optional_runtimes.optional_runtime_target", return_value=(platform, "x86_64")),
            mock.patch.object(optimizations, "read_state", return_value=fixture["state"]),
            mock.patch.object(optimizations, "_normalized_platform", return_value=platform),
            mock.patch.object(optimizations, "_package_version", return_value=version),
            mock.patch.object(optimizations, "_verified_top_level_package_root",
                              side_effect=lambda name, actual: fixture["packageRoot"] if (name, actual) == (package, version) else None),
            mock.patch.object(optimizations, "_environment_inspection", return_value=fixture["inspection"]),
        ):
            catalog = optimizations.public_catalog(
                runtime_profile={"installed": "amd-rocm-linux" if torchao else "nvidia-cuda"},
                optional_runtime_catalog=deepcopy(fixture["catalog"]),
            )
        return next(item for item in catalog["capabilities"] if item["id"] == package)

    def test_torchao_checks_its_own_sealed_installation(self):
        def use_foreign_package(fixture):
            fixture["packageRoot"] = optimizations.OPTIMIZATION_ROOT / "foreign-site"

        profile = optimizations.TORCHAO_RUNTIME_PROFILE_ID
        self.assertTrue(self.sealed_package_catalog(profile)["availableForExecution"])
        self.assertFalse(self.sealed_package_catalog(profile, use_foreign_package)["availableForExecution"])

    def test_current_bitsandbytes_overlay_accepts_exact_standalone_and_composite(self):
        for provider_id in (
            optimizations.TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_RUNTIME_PROFILE_ID,
            DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID,
        ):
            with self.subTest(provider=provider_id):
                item = self.sealed_package_catalog(provider_id)
                self.assertTrue(item["deliveryQualified"])
                self.assertTrue(item["availableForExecution"])
                self.assertEqual(item["delivery"], "optional_overlay")
                self.assertFalse(item["enabled"])
                self.assertIsNone(item["disabledReason"])

    def test_bitsandbytes_fixture_canonicalizes_aliased_temporary_roots(self):
        target = optimizations.OPTIMIZATION_ROOT / "canonical-temp"
        target.mkdir()
        alias = optimizations.OPTIMIZATION_ROOT / "temporary-alias"
        try:
            alias.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Directory links are unavailable: {error}")
        temporary_directory = tempfile.TemporaryDirectory
        nested = OptimizationPackageTests()
        with mock.patch.object(tempfile, "TemporaryDirectory", side_effect=lambda: temporary_directory(dir=alias)):
            nested.setUp()
        try:
            self.assertEqual(optimizations.MANAGED_ROOT, optimizations.MANAGED_ROOT.resolve(strict=True))
            item = nested.sealed_package_catalog(DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID)
            self.assertTrue(item["deliveryQualified"])
        finally:
            nested.tearDown()

    def test_bitsandbytes_composite_does_not_bypass_current_delivery_guards(self):
        def set_path(path, value):
            def mutate(fixture):
                target = fixture
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
            return mutate

        cases = {
            "wrong provider digest": (("inspection", "manifest", "specs", 0, "specDigest"), "sha256:" + "0" * 64),
            "wrong required digest": (("catalog", "profiles", 0, "specDigest"), "sha256:" + "0" * 64),
            "undeclared provider": (("inspection", "manifest", "specs", 0, "id"), "unreviewed-provider"),
            "inactive worker": (("environment", "MODIFF_RUNTIME_OVERLAY_STATUS"), "base"),
            "different worker selection": (("environment", "MODIFF_OPTIMIZATION_ENVIRONMENT"), "runtime-8-deadbeef"),
            "inactive catalog": (("catalog", "overlay", "state", "activeStatus"), "staged"),
            "unqualified target": (("catalog", "profiles", 0, "contractState"), "candidate_unqualified"),
            "foreign package root": (("packageRoot",), optimizations.OPTIMIZATION_ROOT / "foreign-site"),
            "unverified environment": (("inspection", "status"), "repair_required"),
            "failed validation": (("inspection", "validation", "status"), "failed"),
            "unlocked manifest": (("inspection", "manifest", "trustClass"), "legacy_optimization"),
        }
        for label, (path, value) in cases.items():
            with self.subTest(case=label):
                item = self.sealed_package_catalog(
                    DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID, set_path(path, value),
                )
                self.assertFalse(item["deliveryQualified"])
                self.assertFalse(item["availableForExecution"])
                self.assertFalse(item["enabled"])

    def test_obsolete_aiter_attention_is_not_advertised_or_recorded(self):
        catalog = optimizations.public_catalog(
            runtime_profile={"installed": "amd-rocm-linux"},
            hardware={"torch": {"version": "2.9.1+rocm7.2"}, "amd_architectures": ["gfx942"]},
        )
        self.assertNotIn("aiter", {item["id"] for item in catalog["capabilities"]})
        for backend in ("aiter", "aiter_fa2_hub"):
            with self.subTest(backend=backend):
                self.assertEqual(
                    optimizations.optimization_selections_from_graph(
                        {"nodes": [{"attention_backend": backend}]}
                    ),
                    [],
                )

    def test_hub_attention_requires_the_matching_active_local_kernel(self):
        for target, machine, runtime, profile_id, backend in (
            ("macos", "arm64", "apple-mps", METAL_KERNELS_RUNTIME_PROFILE_ID, "metal_flash_hub"),
            ("linux", "x86_64", "amd-rocm-linux", AITER_KERNELS_RUNTIME_PROFILE_ID, "aiter_flash_hub"),
        ):
            declared = optimizations.OPTIONAL_RUNTIME_PROFILES[profile_id]
            profile = {
                "id": profile_id, "platform": target, "machine": machine,
                "specDigest": declared.spec_digest, "contractState": "qualified",
                "cutoverReady": True, "installActionAvailable": True, "activationAvailable": True,
                "overlayStatus": "active", "status": "present_unqualified",
            }
            for change, ready, explanation in (
                ({}, True, None),
                ({}, False, "Repair"),
                ({"overlayStatus": "missing"}, True, "Install"),
                ({"overlayStatus": "staged_unchecked"}, True, "Activate"),
                ({"overlayStatus": "repair_required"}, True, "Repair"),
                ({"specDigest": "sha256:" + "0" * 64}, True, "Automatic"),
                ({"installActionAvailable": False}, True, "Automatic"),
            ):
                with (
                    self.subTest(target=target, change=change, ready=ready),
                    mock.patch.object(optimizations, "_normalized_platform", return_value=target),
                    mock.patch.object(optimizations, "_package_version", return_value="0.16.0"),
                    mock.patch("modiff.optional_runtimes.optional_runtime_target", return_value=(target, machine)),
                    mock.patch("modiff.hub_kernel_artifacts.kernel_ready", return_value=ready) as check,
                    mock.patch("modiff.hub_kernel_artifacts.load_kernel", side_effect=AssertionError("imported")),
                ):
                    catalog = optimizations.public_catalog(
                        runtime_profile={"installed": runtime},
                        hardware={"torch": {"version": "2.9.1+rocm7.2.0.git7e1940d4" if target == "linux" else "2.11.0"}},
                        optional_runtime_catalog={"schemaVersion": 1, "profiles": [{**profile, **change}]},
                    )
                    item = next(i for i in catalog["capabilities"] if i["id"] == "hub_attention_kernels")
                    self.assertFalse(item["automaticEligible"])
                    self.assertFalse(item["canEnable"])
                    self.assertFalse(item["canInstall"])
                    self.assertIn("SD 1.5", item["summary"])
                    self.assertEqual(item["availableForExecution"], explanation is None)
                    self.assertEqual(item["deliveryQualified"], explanation is None)
                    if explanation is None:
                        self.assertTrue(item["compatible"])
                        self.assertIsNone(item["disabledReason"])
                        self.assertFalse(item["requiresRestart"])
                        self.assertEqual(item["delivery"], "optional_overlay")
                    else:
                        self.assertIn(explanation, item["disabledReason"])
                    if explanation != "Automatic":
                        self.assertEqual(item["optionalRuntimeProfileId"], profile_id)
                    if not change:
                        check.assert_called_once_with(backend)
                    else:
                        check.assert_not_called()

    def test_hub_attention_declines_an_unreviewed_machine_even_with_kernels_present(self):
        for target, runtime in (("windows", "nvidia-cuda"), ("linux", "apple-mps"), ("macos", "amd-rocm-linux")):
            with (
                self.subTest(target=target, runtime=runtime),
                mock.patch.object(optimizations, "_normalized_platform", return_value=target),
                mock.patch.object(optimizations, "_package_version", return_value="0.16.0"),
                mock.patch("modiff.hub_kernel_artifacts.kernel_ready") as check,
            ):
                catalog = optimizations.public_catalog(runtime_profile={"installed": runtime})
                item = next(i for i in catalog["capabilities"] if i["id"] == "hub_attention_kernels")
                self.assertFalse(item["compatible"])
                self.assertFalse(item["availableForExecution"])
                self.assertFalse(item["deliveryQualified"])
                self.assertIsNone(item["optionalRuntimeProfileId"])
                self.assertIn("Automatic", item["disabledReason"])
                check.assert_not_called()

    def test_hub_attention_explicit_selection_is_observed_but_never_promoted_to_auto(self):
        common = {
            "runtime_fingerprint": "runtime-a", "model_type": "sd15", "mode": "text_to_image",
            "artifact": "sd15", "workload_key": "workload-a",
        }
        for provider in ("metal_flash_hub", "aiter_flash_hub"):
            with self.subTest(provider=provider):
                selections = optimizations.optimization_selections_from_graph(
                    {"nodes": [{"fields": {"attention_backend": provider}}]}
                )
                self.assertEqual(selections, [{"capabilityId": "hub_attention_kernels", "attentionBackend": provider}])
                receipt = optimizations.record_workload_observation(
                    capability_id="hub_attention_kernels", **common,
                    selection={"attentionBackend": provider}, measurement={"elapsedSeconds": 2.0},
                )
                with self.assertRaisesRegex(ValueError, "not eligible"):
                    optimizations.qualify_receipt(receipt["id"], output_reviewed=True)
                # A stale enabled flag and a pre-existing receipt cannot re-enable a manual-only provider.
                with (
                    mock.patch.object(optimizations, "read_state", return_value={"enabledCapabilities": ["hub_attention_kernels"]}),
                    mock.patch.object(optimizations, "read_receipts", return_value={
                        "receipts": [{**receipt, "status": "qualified", "autoEligible": True}],
                    }),
                ):
                    self.assertEqual(optimizations.qualified_auto_overrides(**common), {})

    def test_locked_requirements_keep_windows_file_hash_out_of_url_path(self):
        wheel = optimizations.OPTIMIZATION_ROOT / "demo_pkg-1.0.0-py3-none-any.whl"
        wheel.write_bytes(b"wheel")
        digest = "a" * 64
        body = optimizations._locked_requirements_body(
            [{"distribution": "demo-pkg", "sha256": digest}],
            [wheel],
        ).decode("utf-8")
        self.assertIn("demo-pkg @ file:///", body)
        self.assertIn(f" --hash=sha256:{digest}\n", body)
        self.assertNotIn(".whl#sha256=", body)

    def test_overlay_installer_never_links_staged_files_to_a_shared_cache(self):
        source = Path(optimizations.__file__).read_text(encoding="utf-8")
        command = source[source.index('command = [') : source.index('install_result =', source.index('command = ['))]
        self.assertIn('"--link-mode",\n            "copy",', command)

    @staticmethod
    def promotion_inspection(environment_id, *, environment_root, **_kwargs):
        candidate = environment_root / environment_id
        if not candidate.is_dir():
            return {"status": "repair_required"}
        return {
            "status": "ready",
            "manifest": {"schemaVersion": 2, "id": environment_id},
            "validation": {"schemaVersion": 2, "environmentId": environment_id},
        }

    def test_prepared_promotion_journal_recovers_exact_staged_environment(self):
        environment_id = "runtime-9-cafebabe"
        staged = optimizations.STAGING_DIR / environment_id
        destination = optimizations.ENVIRONMENTS_DIR / environment_id
        (staged / "site-packages").mkdir(parents=True)
        optimizations.ENVIRONMENTS_DIR.mkdir()
        (staged / "site-packages" / "proof.txt").write_text("reviewed", encoding="utf-8")
        inspection = self.promotion_inspection(
            environment_id,
            environment_root=optimizations.STAGING_DIR,
        )
        anchor = optimizations._promotion_anchor(inspection)
        optimizations._write_promotion_record(
            environment_id,
            phase="prepared",
            anchor=anchor,
        )
        lease = runtime_overlays.InstallLease(
            token="recovery",
            owner_kind="test",
            owner_id=environment_id,
            cancel_event=threading.Event(),
        )
        with (
            mock.patch.object(runtime_overlays, "MANAGED_ROOT", optimizations.MANAGED_ROOT),
            mock.patch.object(runtime_overlays, "_ACTIVE_INSTALL", lease),
            mock.patch.object(
                optimizations,
                "_environment_inspection",
                side_effect=self.promotion_inspection,
            ),
        ):
            recovered = optimizations._reconcile_promotion(lease)
        self.assertEqual(recovered, environment_id)
        self.assertTrue(lease.committed)
        self.assertFalse(staged.exists())
        self.assertEqual((destination / "site-packages" / "proof.txt").read_text(), "reviewed")
        self.assertFalse(optimizations.PROMOTION_PATH.exists())

    def test_prepared_journal_acknowledges_crash_after_exact_rename(self):
        environment_id = "runtime-9-cafebabe"
        destination = optimizations.ENVIRONMENTS_DIR / environment_id
        destination.mkdir(parents=True)
        inspection = self.promotion_inspection(
            environment_id,
            environment_root=optimizations.ENVIRONMENTS_DIR,
        )
        optimizations._write_promotion_record(
            environment_id,
            phase="prepared",
            anchor=optimizations._promotion_anchor(inspection),
        )
        lease = self.lease()
        with (
            mock.patch.object(
                optimizations,
                "_environment_inspection",
                side_effect=self.promotion_inspection,
            ),
            mock.patch.object(optimizations, "promote_staged_environment") as promote,
            mock.patch.object(runtime_overlays, "MANAGED_ROOT", optimizations.MANAGED_ROOT),
        ):
            self.assertEqual(optimizations._reconcile_promotion(lease), environment_id)
        promote.assert_not_called()
        self.assertTrue(destination.is_dir())
        self.assertFalse(optimizations.PROMOTION_PATH.exists())

    def test_ambiguous_promotion_journal_fails_closed_without_mutation(self):
        environment_id = "runtime-9-cafebabe"
        staged = optimizations.STAGING_DIR / environment_id
        destination = optimizations.ENVIRONMENTS_DIR / environment_id
        staged.mkdir(parents=True)
        destination.mkdir(parents=True)
        inspection = self.promotion_inspection(
            environment_id,
            environment_root=optimizations.STAGING_DIR,
        )
        optimizations._write_promotion_record(
            environment_id,
            phase="prepared",
            anchor=optimizations._promotion_anchor(inspection),
        )
        with self.assertRaisesRegex(RuntimeError, "ambiguous filesystem state"):
            optimizations._reconcile_promotion(self.lease())
        self.assertTrue(staged.is_dir())
        self.assertTrue(destination.is_dir())
        self.assertTrue(optimizations.PROMOTION_PATH.is_file())

    def test_malformed_promotion_journal_never_downgrades_to_no_record(self):
        optimizations.OPTIMIZATION_ROOT.mkdir(parents=True, exist_ok=True)
        optimizations.PROMOTION_PATH.write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "environmentId": "../escape",
                    "phase": "prepared",
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "promotion journal requires repair"):
            optimizations._reconcile_promotion(self.lease())
        self.assertTrue(optimizations.PROMOTION_PATH.is_file())

    def test_legacy_activation_is_unqualified_and_rollback_deactivates_to_base(self):
        self.set_active_environment("runtime-1-deadbeef")
        with self.assertRaisesRegex(RuntimeError, "unqualified"):
            optimizations.activate_environment("runtime-2-feedface")
        with (
            mock.patch.object(
                optimizations, "reserve_install", side_effect=lambda *_args: self.lease()
            ),
            mock.patch.object(optimizations, "release_install"),
        ):
            rolled_back = optimizations.rollback_environment()
        self.assertIsNone(rolled_back["state"]["activeEnvironmentId"])
        self.assertTrue(rolled_back["restartRequired"])

    def test_fresh_optional_environment_can_replace_stale_environment_of_same_trust_class(self):
        current = "runtime-1-deadbeef"
        target = "runtime-2-feedface"
        state = optimizations._default_state()
        state.update(
            {
                "activeEnvironmentId": current,
                "activeTrustClass": "artifact_locked_optional",
                "_storageStatus": "ok",
            }
        )

        def inspect(environment_id, *, verify_integrity=True, **_kwargs):
            if environment_id == target:
                return {
                    "status": "ready",
                    "manifest": {"trustClass": "artifact_locked_optional"},
                }
            if environment_id == current:
                return {"status": "repair_required"}
            raise AssertionError(environment_id)

        with (
            mock.patch.object(optimizations, "reserve_install", side_effect=lambda *_args: self.lease()),
            mock.patch.object(optimizations, "release_install"),
            mock.patch.object(optimizations, "_reconcile_promotion"),
            mock.patch.object(optimizations, "read_state", return_value=state),
            mock.patch.object(optimizations, "_environment_inspection", side_effect=inspect),
            mock.patch.object(optimizations, "_fresh_validation_matches", return_value=True),
            mock.patch.object(optimizations, "_write_state", side_effect=lambda value: value),
        ):
            result = optimizations._activate_environment_transaction(
                target,
                expected_trust_class="artifact_locked_optional",
            )

        self.assertEqual(result["state"]["activeEnvironmentId"], target)
        self.assertEqual(result["state"]["previousEnvironmentId"], current)
        self.assertTrue(result["restartRequired"])

    def test_stale_environment_owned_by_another_trust_class_still_blocks_activation(self):
        current = "runtime-1-deadbeef"
        target = "runtime-2-feedface"
        state = optimizations._default_state()
        state.update(
            {
                "activeEnvironmentId": current,
                "activeTrustClass": "legacy_optimization",
                "_storageStatus": "ok",
            }
        )

        def inspect(environment_id, *, verify_integrity=True, **_kwargs):
            if environment_id == target:
                return {
                    "status": "ready",
                    "manifest": {"trustClass": "artifact_locked_optional"},
                }
            if environment_id == current:
                return {"status": "repair_required"}
            raise AssertionError(environment_id)

        with (
            mock.patch.object(optimizations, "reserve_install", side_effect=lambda *_args: self.lease()),
            mock.patch.object(optimizations, "release_install"),
            mock.patch.object(optimizations, "_reconcile_promotion"),
            mock.patch.object(optimizations, "read_state", return_value=state),
            mock.patch.object(optimizations, "_environment_inspection", side_effect=inspect),
            mock.patch.object(optimizations, "_fresh_validation_matches", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "another class"):
                optimizations._activate_environment_transaction(
                    target,
                    expected_trust_class="artifact_locked_optional",
                )

    def test_startup_never_imports_or_inserts_a_legacy_overlay(self):
        self.set_active_environment("runtime-1-deadbeef")
        original_path = list(optimizations.sys.path)
        with (
            mock.patch.object(
                optimizations, "reserve_install", side_effect=lambda *_args: self.lease()
            ),
            mock.patch.object(optimizations, "release_install"),
            mock.patch.object(
                optimizations,
                "_safe_environment_path",
                side_effect=AssertionError("legacy overlay must not be inspected for import"),
            ) as safe_path,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            self.assertIsNone(optimizations.activate_runtime_overlay())
            self.assertEqual(
                os.environ.get("MODIFF_RUNTIME_OVERLAY_STATUS"), "repair_required"
            )
        safe_path.assert_not_called()
        self.assertEqual(optimizations.sys.path, original_path)

    def test_startup_archives_obsolete_core_only_overlay_without_importing_it(self):
        environment_id = 'runtime-1-deadbeef'
        state = optimizations._default_state()
        state.update(activeEnvironmentId=environment_id, activeTrustClass='artifact_locked_optional')
        optimizations._write_state(state)
        from modiff.optional_runtimes import TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID
        recorded = {'status': 'recorded', 'manifest': {
            'packageContracts': [{'distribution': 'transformers'}, {'distribution': 'peft'}],
            'specs': [{'kind': 'optional_runtime', 'id': TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID}],
        }}
        original_path = list(optimizations.sys.path)
        with (
            mock.patch('modiff.base_runtime.base_runtime_status', return_value={'verified': True}),
            mock.patch.object(optimizations, 'reserve_install', side_effect=lambda *_args: self.lease()),
            mock.patch.object(optimizations, 'release_install'),
            mock.patch.object(optimizations, '_environment_inspection', return_value=recorded) as inspect,
            mock.patch.object(optimizations, '_safe_environment_path', side_effect=AssertionError('core overlay must not import')),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            self.assertIsNone(optimizations.activate_runtime_overlay())
            self.assertEqual(os.environ['MODIFF_RUNTIME_OVERLAY_STATUS'], 'base')
        inspect.assert_called_once_with(environment_id, verify_integrity=False)
        archived = optimizations.read_state()
        self.assertIsNone(archived['activeEnvironmentId'])
        self.assertEqual(archived['previousEnvironmentId'], environment_id)
        self.assertEqual(archived['previousTrustClass'], 'artifact_locked_optional')
        self.assertEqual(optimizations.sys.path, original_path)

    def test_startup_keeps_additional_optional_package_overlay_recovery_gate(self):
        environment_id = 'runtime-1-deadbeef'
        state = optimizations._default_state()
        state.update(activeEnvironmentId=environment_id, activeTrustClass='artifact_locked_optional')
        optimizations._write_state(state)
        recorded = {'status': 'recorded', 'manifest': {
            'packageContracts': [{'distribution': 'transformers'}, {'distribution': 'optimum-quanto'}],
            'specs': [{'kind': 'optional_runtime', 'id': optimizations.TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID}],
        }}
        original_path = list(optimizations.sys.path)
        with (
            mock.patch('modiff.base_runtime.base_runtime_status', return_value={'verified': True}),
            mock.patch.object(optimizations, 'reserve_install', side_effect=lambda *_args: self.lease()),
            mock.patch.object(optimizations, 'release_install'),
            mock.patch.object(optimizations, '_environment_inspection', return_value=recorded),
            mock.patch.object(optimizations, '_safe_environment_path', side_effect=AssertionError('obsolete mixed overlay must not import')),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            self.assertIsNone(optimizations.activate_runtime_overlay())
            self.assertEqual(os.environ['MODIFF_RUNTIME_OVERLAY_STATUS'], 'repair_required')
        self.assertEqual(optimizations.read_state()['activeEnvironmentId'], environment_id)
        self.assertEqual(optimizations.sys.path, original_path)

    def test_public_catalog_marks_only_mandatory_core_profiles_as_base_included(self):
        from modiff.optional_runtimes import GALLERY_MEDIA_RUNTIME_PROFILE_ID, OPTIONAL_RUNTIME_PROFILES
        with (
            mock.patch('modiff.base_runtime.base_runtime_status', return_value={'verified': True}),
            mock.patch('modiff.optional_runtimes.optional_runtime_target', return_value=('linux', 'x86_64')),
        ):
            profiles = optimizations.public_optional_runtime_catalog()['profiles']
        for profile in profiles:
            roots = [package.distribution for package in OPTIONAL_RUNTIME_PROFILES[profile['id']].packages
                     if package.role == 'runtime_root']
            core_only = profile['id'] == GALLERY_MEDIA_RUNTIME_PROFILE_ID or (bool(roots) and set(roots) <= {'transformers', 'peft'})
            with self.subTest(profile=profile['id']):
                self.assertEqual(profile['baseIncluded'], core_only)
                if core_only:
                    self.assertFalse(profile['installActionAvailable'])
                    self.assertFalse(profile['activationAvailable'])
        quanto = next(profile for profile in profiles if profile['id'] == optimizations.TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID)
        self.assertFalse(quanto['baseIncluded'])

    def test_missing_peft_does_not_offer_obsolete_core_overlay_installation(self):
        from modiff.optional_runtimes import (
            TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID, TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
            TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID,
        )
        with mock.patch('modiff.base_runtime.base_runtime_status', return_value={
            'verified': False, 'issues': ['Missing required package: peft.'],
        }):
            profiles = optimizations.public_optional_runtime_catalog()['profiles']
        core_ids = {
            TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
            TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
            TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID,
        }
        for profile in profiles:
            if profile['id'] in core_ids:
                with self.subTest(profile=profile['id']):
                    self.assertTrue(profile['baseIncluded'])
                    self.assertFalse(profile['installActionAvailable'])
                    self.assertFalse(profile['activationAvailable'])

    def test_schema_one_environment_requires_repair(self):
        self.create_environment("legacy-v1")
        self.assertEqual(
            optimizations._environment_inspection("legacy-v1")["status"],
            "repair_required",
        )

    def test_existing_corrupt_state_is_recovery_only_and_explicit_rollback_repairs_it(self):
        corrupt_documents = {
            "malformed": b"{",
            "duplicate": b'{"schemaVersion":2,"schemaVersion":2}',
            "oversized": b" " * (32 * 1024 * 1024 + 1),
        }
        for label, body in corrupt_documents.items():
            with self.subTest(label=label):
                optimizations.STATE_PATH.write_bytes(body)
                self.assertEqual(
                    optimizations.read_state()["_storageStatus"], "repair_required"
                )
                with (
                    mock.patch.object(
                        optimizations,
                        "reserve_install",
                        side_effect=lambda *_args: self.lease(),
                    ),
                    mock.patch.object(optimizations, "release_install"),
                    mock.patch.dict(os.environ, {}, clear=False),
                ):
                    self.assertIsNone(optimizations.activate_runtime_overlay())
                    self.assertEqual(
                        os.environ.get("MODIFF_RUNTIME_OVERLAY_STATUS"),
                        "repair_required",
                    )
                    repaired = optimizations.rollback_environment()
                self.assertIsNone(repaired["state"]["activeEnvironmentId"])
                self.assertEqual(optimizations.read_state()["_storageStatus"], "ok")

    def test_semantically_noncanonical_state_is_always_recovery_only(self):
        active = "runtime-1-deadbeef"
        cases = {}
        wrong_schema = optimizations._default_state()
        wrong_schema["schemaVersion"] = 999
        cases["wrong schema"] = wrong_schema
        extra_key = optimizations._default_state()
        extra_key["privatePath"] = "C:/private"
        cases["extra key"] = extra_key
        invalid_id = optimizations._default_state()
        invalid_id.update(
            {"activeEnvironmentId": "../escape", "activeTrustClass": "legacy_optimization"}
        )
        cases["invalid id"] = invalid_id
        duplicate_capability = optimizations._default_state()
        duplicate_capability["enabledCapabilities"] = ["regional_compile", "regional_compile"]
        cases["duplicate capability"] = duplicate_capability
        unknown_capability = optimizations._default_state()
        unknown_capability["enabledCapabilities"] = ["unknown_capability"]
        cases["unknown capability"] = unknown_capability
        too_many = optimizations._default_state()
        too_many["enabledCapabilities"] = ["regional_compile"] * 65
        cases["too many capabilities"] = too_many
        invalid_time = optimizations._default_state()
        invalid_time["updatedAt"] = "C:/private/time"
        cases["invalid timestamp"] = invalid_time
        same_ids = optimizations._default_state()
        same_ids.update(
            {
                "activeEnvironmentId": active,
                "previousEnvironmentId": active,
                "activeTrustClass": "artifact_locked_optional",
                "previousTrustClass": "artifact_locked_optional",
            }
        )
        cases["same active and previous"] = same_ids

        for label, document in cases.items():
            with self.subTest(label=label):
                optimizations.STATE_PATH.write_text(json.dumps(document), encoding="utf-8")
                state = optimizations.read_state()
                self.assertEqual(state["_storageStatus"], "repair_required")
                with mock.patch.dict(os.environ, {}, clear=False):
                    catalog = optimizations.public_optional_runtime_catalog()
                self.assertEqual(
                    catalog["overlay"]["processLoadStatus"], "repair_required"
                )
                with self.assertRaisesRegex(RuntimeError, "corrupt runtime state"):
                    optimizations.set_capability_enabled("regional_compile", True)

    def test_state_symlink_reset_never_touches_external_target(self):
        external = Path(self.temporary.name) / "outside-state.json"
        external.write_text("external-sentinel", encoding="utf-8")
        try:
            optimizations.STATE_PATH.symlink_to(external)
        except OSError as exc:
            self.skipTest(f"state symlink unavailable: {exc}")
        self.assertEqual(optimizations.read_state()["_storageStatus"], "repair_required")
        with (
            mock.patch.object(
                optimizations, "reserve_install", side_effect=lambda *_args: self.lease()
            ),
            mock.patch.object(optimizations, "release_install"),
        ):
            optimizations.rollback_environment()
        self.assertEqual(external.read_text(encoding="utf-8"), "external-sentinel")
        self.assertFalse(optimizations.STATE_PATH.is_symlink())
        self.assertEqual(optimizations.read_state()["_storageStatus"], "ok")

    def test_state_hardlink_reset_never_overwrites_external_target(self):
        external = Path(self.temporary.name) / "outside-hardlink-state.json"
        sentinel = json.dumps(optimizations._default_state(), sort_keys=True)
        external.write_text(sentinel, encoding="utf-8")
        os.link(external, optimizations.STATE_PATH)
        self.assertEqual(optimizations.read_state()["_storageStatus"], "repair_required")
        with (
            mock.patch.object(
                optimizations, "reserve_install", side_effect=lambda *_args: self.lease()
            ),
            mock.patch.object(optimizations, "release_install"),
        ):
            optimizations.rollback_environment()
        self.assertEqual(external.read_text(encoding="utf-8"), sentinel)
        self.assertEqual(optimizations.read_state()["_storageStatus"], "ok")

    @unittest.skipUnless(os.name == "nt", "Windows junction regression")
    def test_optimization_root_junction_is_never_read_or_reset(self):
        base = Path(self.temporary.name) / "junction-case"
        managed = base / "managed"
        outside = base / "outside"
        linked = managed / "optimizations"
        managed.mkdir(parents=True)
        outside.mkdir()
        sentinel = json.dumps(optimizations._default_state(), sort_keys=True)
        (outside / "state.json").write_text(sentinel, encoding="utf-8")
        created = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(linked), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        if created.returncode != 0:
            self.skipTest(f"junction creation unavailable: {created.stderr}")
        try:
            with (
                mock.patch.object(optimizations, "MANAGED_ROOT", managed),
                mock.patch.object(optimizations, "OPTIMIZATION_ROOT", linked),
                mock.patch.object(optimizations, "STATE_PATH", linked / "state.json"),
            ):
                self.assertEqual(
                    optimizations.read_state()["_storageStatus"], "repair_required"
                )
                with (
                    mock.patch.object(
                        optimizations,
                        "reserve_install",
                        side_effect=lambda *_args: self.lease(),
                    ),
                    mock.patch.object(optimizations, "release_install"),
                    self.assertRaises(OSError),
                ):
                    optimizations.rollback_environment()
            self.assertEqual((outside / "state.json").read_text(encoding="utf-8"), sentinel)
        finally:
            os.rmdir(linked)

    def test_catalog_prioritizes_active_and_previous_and_redacts_forged_fields(self):
        optimizations.ENVIRONMENTS_DIR.mkdir(parents=True)
        active = "runtime-1-deadbeef"
        previous = "runtime-2-feedface"
        state = optimizations._default_state()
        state.update(
            {
                "activeEnvironmentId": active,
                "previousEnvironmentId": previous,
                "activeTrustClass": "legacy_optimization",
                "previousTrustClass": "legacy_optimization",
            }
        )
        optimizations._write_state(state)
        for index in range(40):
            (optimizations.ENVIRONMENTS_DIR / f"runtime-{index + 10}-aaaaaaaa").mkdir()
        (optimizations.ENVIRONMENTS_DIR / active).mkdir()
        (optimizations.ENVIRONMENTS_DIR / previous).mkdir()

        inspection = {
            "status": "recorded",
            "manifest": {
                "trustClass": "legacy_optimization",
                "createdAt": "C:/private/path",
                "specs": [{"kind": "optimization", "id": "torchao"}],
            },
            "validation": {
                "status": "C:/private/status",
                "validatedAt": "C:/private/time",
                "bindingDigest": "C:/private/digest",
            },
        }
        with (
            mock.patch.object(
                optimizations, "_environment_inspection", return_value=inspection
            ) as inspect_environment,
            mock.patch.object(
                optimizations,
                "overlay_file_seal_matches",
                side_effect=AssertionError("status GET must not hash an overlay"),
            ),
            mock.patch.object(
                optimizations,
                "verify_artifact_anchored_overlay",
                side_effect=AssertionError("status GET must not hash wheel archives"),
            ),
        ):
            catalog = optimizations.public_catalog(
                runtime_profile={"installed": "amd-rocm-linux"},
                hardware={"torch": {"version": "2.9.1+rocm7.2"}},
            )
            optional_catalog = optimizations.public_optional_runtime_catalog()
        self.assertTrue(inspect_environment.call_args_list)
        self.assertTrue(
            all(
                call.kwargs.get("verify_integrity") is False
                for call in inspect_environment.call_args_list
            )
        )
        by_id = {item["id"]: item for item in catalog["environments"]}
        self.assertIn(active, by_id)
        self.assertIn(previous, by_id)
        self.assertTrue(catalog["environmentScan"]["truncated"])
        self.assertEqual(by_id[active]["status"], "legacy_unqualified")
        self.assertIsNone(by_id[active]["createdAt"])
        self.assertIsNone(by_id[active]["validation"]["status"])
        self.assertIsNone(by_id[active]["validation"]["validatedAt"])
        self.assertIsNone(by_id[active]["validation"]["bindingDigest"])
        optional_ids = {
            item["id"] for item in optional_catalog["overlay"]["environments"]
        }
        self.assertIn(active, optional_ids)
        self.assertIn(previous, optional_ids)

    def test_failed_stage_never_changes_active_environment(self):
        self.set_active_environment(self.ACTIVE_ENVIRONMENT_ID)
        with (
            mock.patch.object(optimizations, "reserve_install") as reserve,
            mock.patch.object(optimizations, "_install_reviewed_overlay") as install,
            self.assertRaisesRegex(RuntimeError, "immutable artifact lock"),
        ):
            optimizations.install_capability(
                "torchao",
                runtime_profile={"installed": "amd-rocm-linux"},
                hardware={"torch": {"version": "2.9.1+rocm7.2"}},
            )
        reserve.assert_not_called()
        install.assert_not_called()
        self.assertEqual(
            optimizations.read_state()["activeEnvironmentId"], self.ACTIVE_ENVIRONMENT_ID
        )

    def test_legacy_source_package_rejects_before_staging(self):
        self.set_active_environment(self.ACTIVE_ENVIRONMENT_ID)
        with (
            mock.patch.object(optimizations, "reserve_install") as reserve,
            mock.patch.object(optimizations, "_install_reviewed_overlay") as install,
            self.assertRaisesRegex(RuntimeError, "immutable artifact lock"),
        ):
            optimizations.install_capability(
                "flash_attention_2",
                runtime_profile={"installed": "amd-rocm-linux"},
                hardware={
                    "torch": {"version": "2.9.1+rocm7.2"},
                    "amd_architectures": ["gfx1151"],
                },
            )
        reserve.assert_not_called()
        install.assert_not_called()
        self.assertEqual(
            optimizations.read_state()["activeEnvironmentId"], self.ACTIVE_ENVIRONMENT_ID
        )

    def test_auto_requires_opt_in_baseline_review_and_exact_runtime(self):
        self.set_active_environment(self.ACTIVE_ENVIRONMENT_ID)
        optimizations.set_capability_enabled("regional_compile", True)
        runtime = "runtime-a"
        common = {
            "runtime_fingerprint": runtime,
            "model_type": "Qwen-Image-2512",
            "mode": "text_to_image",
            "artifact": "Qwen/Qwen-Image-2512",
            "workload_key": "workload-a",
        }
        optimizations.record_workload_baseline(
            **common,
            measurement={"elapsedSeconds": 100.0, "peakAllocatedBytes": 1000},
        )
        observed = optimizations.record_workload_observation(
            capability_id="regional_compile",
            **common,
            selection={"regionalCompile": True},
            measurement={"elapsedSeconds": 80.0, "peakAllocatedBytes": 1000},
        )
        self.assertEqual(
            optimizations.qualified_auto_overrides(**common),
            {},
        )
        optimizations.qualify_receipt(observed["id"], output_reviewed=True)
        self.assertEqual(
            optimizations.qualified_auto_overrides(**common),
            {"regionalCompile": True},
        )
        self.assertEqual(
            optimizations.qualified_auto_overrides(**{**common, "runtime_fingerprint": "runtime-b"}),
            {},
        )

    def test_import_probe_receipt_never_authorizes_auto(self):
        receipt = optimizations.record_probe_receipt(
            capability_id="regional_compile",
            runtime_fingerprint="runtime",
            result={"status": "passed"},
        )
        self.assertEqual(receipt["status"], "probe_passed")
        self.assertFalse(receipt["autoEligible"])

    def test_probe_receipt_never_persists_raw_stdout_stderr_or_paths(self):
        result = SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "supported": True,
                    "executed": True,
                    "device": "cpu",
                    "backend": "inductor",
                    "compileAvailable": True,
                    "cudaAvailable": False,
                    "deviceCount": 0,
                    "privatePath": "C:/private/stdout",
                }
            ),
            stderr="C:/private/stderr token=secret",
        )
        with mock.patch.object(optimizations.subprocess, "run", return_value=result):
            receipt = optimizations.probe_capability(
                "regional_compile", runtime_fingerprint={"private": "value"}
            )
        self.assertEqual(receipt["status"], "probe_passed")
        persisted = optimizations.RECEIPTS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("C:/private", persisted)
        self.assertNotIn("stderr", persisted)
        self.assertNotIn("stdout", persisted)
        stored_result = optimizations.read_receipts()["receipts"][0]["result"]
        self.assertEqual(stored_result["status"], "passed")
        self.assertTrue(stored_result["supported"])
        self.assertRegex(stored_result["diagnosticDigest"], r"^[0-9a-f]{64}$")

    def test_unqualified_package_probe_rejects_without_subprocess(self):
        with (
            mock.patch.object(optimizations.subprocess, "run") as run,
            self.assertRaisesRegex(RuntimeError, "immutable artifact locks"),
        ):
            optimizations.probe_capability("torchao", runtime_fingerprint={})
        run.assert_not_called()

    def test_builtin_probe_disables_bytecode_without_an_inherited_environment_flag(self):
        result = SimpleNamespace(returncode=0, stdout='{"supported":true}', stderr="")
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(optimizations.sys, "dont_write_bytecode", True),
            mock.patch.object(optimizations.subprocess, "run", return_value=result) as run,
        ):
            os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
            optimizations.probe_capability("channels_last", runtime_fingerprint={})
        command = run.call_args.args[0]
        self.assertEqual(command[:3], [optimizations.sys.executable, "-B", "-c"])
        self.assertIn("from diffusers.hooks import", command[-1])
        self.assertNotIn("PYTHONDONTWRITEBYTECODE", run.call_args.kwargs["env"])

    def test_auto_combines_independently_qualified_capabilities(self):
        self.set_active_environment(self.ACTIVE_ENVIRONMENT_ID)
        for capability in ("regional_compile", "channels_last"):
            optimizations.set_capability_enabled(capability, True)
        common = {
            "runtime_fingerprint": "runtime-a",
            "model_type": "Qwen-Image-2512",
            "mode": "text_to_image",
            "artifact": "Qwen/Qwen-Image-2512",
            "workload_key": "workload-a",
        }
        optimizations.record_workload_baseline(
            **common,
            measurement={"elapsedSeconds": 100.0, "peakAllocatedBytes": 1000},
        )
        compile_receipt = optimizations.record_workload_observation(
            capability_id="regional_compile",
            **common,
            selection={"regionalCompile": True},
            measurement={"elapsedSeconds": 80.0, "peakAllocatedBytes": 1000},
        )
        layout_receipt = optimizations.record_workload_observation(
            capability_id="channels_last",
            **common,
            selection={"channelsLast": True},
            measurement={"elapsedSeconds": 95.0, "peakAllocatedBytes": 900},
        )
        optimizations.qualify_receipt(compile_receipt["id"], output_reviewed=True)
        optimizations.qualify_receipt(layout_receipt["id"], output_reviewed=True)
        self.assertEqual(
            optimizations.qualified_auto_overrides(**common),
            {"channelsLast": True, "regionalCompile": True},
        )


if __name__ == "__main__":
    unittest.main()
