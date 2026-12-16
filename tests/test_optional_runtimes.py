import builtins
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

from modiff.auto_resource import build_auto_resource_plan
from modiff.diffusers_profiles import (
    DIFFUSERS_EXECUTION_PROFILES,
    OPTIONAL_RUNTIME_DELIVERY_BASE,
    optional_runtime_profile_ids_for_execution,
    public_execution_profiles,
)
from modiff.optional_runtimes import (
    DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID,
    DIFFUSERS_FLUX3_RUNTIME_PROFILE_ID,
    DIFFUSERS_VIDEO_RUNTIME_PROFILE_ID,
    DIFFUSERS_H3_IMAGE_RUNTIME_PROFILE_ID,
    DIFFUSERS_IDEOGRAM46_RUNTIME_PROFILE_ID,
    DIFFUSERS_COMFY_RUNTIME_PROFILE_ID,
    GALLERY_MEDIA_RUNTIME_PROFILE_ID,
    OPTIONAL_RUNTIME_PROFILES,
    TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_RUNTIME_PROFILE_ID,
    TRANSFORMERS_MAIN_PEFT_GGUF_RUNTIME_PROFILE_ID,
    TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,
    TORCHAO_RUNTIME_PROFILE_ID,
    WINDOWS_TRITON_RUNTIME_PROFILE_ID,
    METAL_KERNELS_RUNTIME_PROFILE_ID,
    AITER_KERNELS_RUNTIME_PROFILE_ID,
    TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
    TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
    TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID,
    optional_runtime_requirements,
    public_optional_runtime_profiles,
)
from modiff.server import WebServer


GIB = 1024**3
OPTIONAL_STAGE_IMPORTS = {
    "bitsandbytes",
    "cv2",
    "transformers",
    "peft",
    "tokenizers",
    "typer",
    "annotated_doc",
    "rich",
    "markdown_it",
    "mdurl",
    "pygments",
    "shellingham",
    "optimum",
    "ninja",
    "gguf",
}


def _version_resolver(versions):
    def resolve(distribution):
        if distribution not in versions:
            raise metadata.PackageNotFoundError(distribution)
        return versions[distribution]

    return resolve


def _walk_graph_files(items):
    for item in items:
        if item.get("isDir"):
            yield from _walk_graph_files(item.get("children") or [])
        else:
            yield item


def _cpu_hardware():
    return {
        "runtimeFingerprint": "optional-runtime-test",
        "platform": "linux",
        "architecture": "x86_64",
        "accelerator": {
            "kind": "cpu",
            "name": "Mock CPU",
            "totalBytes": 0,
            "freeBytes": 0,
            "capability": None,
            "band": "cpu",
        },
        "systemMemory": {
            "totalBytes": 32 * GIB,
            "availableBytes": 28 * GIB,
            "pageFileTotalBytes": None,
            "pageFileAvailableBytes": None,
        },
        "offloadDisk": {
            "path": "unit-test",
            "totalBytes": 256 * GIB,
            "freeBytes": 128 * GIB,
        },
    }


class OptionalRuntimeContractTests(unittest.TestCase):
    def test_comfy_component_provider_stays_separate_until_qualified(self):
        from modiff.optional_runtimes import OPTIONAL_RUNTIME_PROFILES
        profile = OPTIONAL_RUNTIME_PROFILES[DIFFUSERS_COMFY_RUNTIME_PROFILE_ID]
        self.assertEqual([p.requirement for p in profile.packages],
                         ["diffusers==0.44.0.dev0", "comfy-kitchen==0.2.43"])
        self.assertIn("ComfyQuantizationConfig", profile.required_diffusers_symbols)
        self.assertEqual(profile.satisfies_profiles, ())
        self.assertTrue(profile.artifact_locks)
        for target in profile.target_contracts:
            self.assertFalse(target.cutover_ready or target.activation_available or target.install_action_available)

    def test_qwen21_runtime_is_artifact_locked_and_platform_scoped(self):
        profile = OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID]
        versions = {package.distribution: package.version for package in profile.packages}
        self.assertEqual(versions["transformers"], "5.17.0")
        self.assertEqual(versions["tokenizers"], "0.23.1")
        self.assertEqual(versions["peft"], "0.20.0")
        self.assertFalse(profile.source_builds)
        self.assertIn("QwenImage21Pipeline", profile.required_diffusers_symbols)
        self.assertIn("AutoencoderKLQwenImage21", profile.required_diffusers_symbols)
        for target in profile.target_contracts:
            expected = (target.platform, target.machine) == ("linux", "x86_64")
            self.assertEqual(target.install_action_available, expected)
            self.assertEqual(target.activation_available, expected)
        locks = [item for item in profile.artifact_locks if item["distribution"] == "transformers"]
        self.assertEqual(len(locks), 6)
        self.assertEqual({item["sha256"] for item in locks}, {
            "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801",
        })
        self.assertEqual(profile.satisfies_profiles, tuple(
            (profile_id, OPTIONAL_RUNTIME_PROFILES[profile_id].spec_digest)
            for profile_id in (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID, TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID)
        ))
        from modiff.optimization_packages import _environment_spec_satisfies_optional_profile

        spec = {"kind": "optional_runtime", "id": profile.id, "specDigest": profile.spec_digest}
        for profile_id, digest in profile.satisfies_profiles:
            self.assertTrue(_environment_spec_satisfies_optional_profile(
                spec, {"id": profile_id, "specDigest": digest},
            ))
            self.assertFalse(_environment_spec_satisfies_optional_profile(
                spec, {"id": profile_id, "specDigest": "sha256:" + "0" * 64},
            ))
        self.assertFalse(_environment_spec_satisfies_optional_profile(
            spec, {"id": TRANSFORMERS_MAIN_PEFT_GGUF_RUNTIME_PROFILE_ID,
                   "specDigest": OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_MAIN_PEFT_GGUF_RUNTIME_PROFILE_ID].spec_digest},
        ))

    def test_transformers_runtime_declares_both_reviewed_speech_model_boundaries(self):
        profile = OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID]
        transformers = next(package for package in profile.packages if package.distribution == "transformers")

        self.assertIn("AutoModelForSpeechSeq2Seq", transformers.required_symbols)
        self.assertIn("AutoModelForSpeechSeq2Seq", transformers.required_class_symbols)
        self.assertIn("AutoModelForCTC", transformers.required_symbols)
        self.assertIn("AutoModelForCTC", transformers.required_class_symbols)

    def test_gguf_composite_is_exact_app_delivered_and_linux_x86_64_qualified(self):
        profile = OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_MAIN_PEFT_GGUF_RUNTIME_PROFILE_ID]
        linux = profile.contract_for_target(platform_name="linux", machine="x86_64")
        self.assertEqual(linux.contract_state, "qualified")
        self.assertTrue(linux.install_action_available)
        self.assertEqual(
            (profile.packages[-1].distribution, profile.packages[-1].version),
            ("gguf", "0.19.0"),
        )
        self.assertIn("GGUFQuantizationConfig", profile.required_diffusers_symbols)
        gguf_locks = [artifact for artifact in profile.artifact_locks if artifact["distribution"] == "gguf"]
        self.assertEqual(len(gguf_locks), 6)
        self.assertEqual(
            {artifact["sha256"] for artifact in gguf_locks},
            {"70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd"},
        )
        self.assertEqual(profile.satisfies_profiles, ())
        self.assertEqual(
            profile.contract_for_target(platform_name="windows", machine="x86_64").contract_state,
            "candidate_unqualified",
        )

    def test_bitsandbytes_auxiliary_lock_requires_new_base_cuda_qualification(self):
        profile = OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_RUNTIME_PROFILE_ID]
        linux = profile.contract_for_target(platform_name="linux", machine="x86_64")
        self.assertEqual(linux.contract_state, "candidate_unqualified")
        self.assertFalse(linux.install_action_available)
        self.assertFalse(linux.activation_available)
        self.assertEqual(
            (profile.packages[-1].distribution, profile.packages[-1].version),
            ("bitsandbytes", "0.50.0"),
        )
        bnb_locks = [artifact for artifact in profile.artifact_locks if artifact["distribution"] == "bitsandbytes"]
        self.assertEqual(
            [artifact for artifact in bnb_locks if artifact["platform"] == "linux"],
            [
                {
                    "distribution": "bitsandbytes",
                    "version": "0.50.0",
                    "filename": "bitsandbytes-0.50.0-py3-none-manylinux_2_24_x86_64.whl",
                    "url": "https://files.pythonhosted.org/packages/22/08/9501f4fc830448a6862bd5313df94a7dd1ae678f4f81087b96569d4a6f8b/bitsandbytes-0.50.0-py3-none-manylinux_2_24_x86_64.whl",
                    "sha256": "173d137610468bec9cddbaa2e049254e97792657ab984e3e737bec1772c1668c",
                    "byteSize": 40_860_117,
                    "platform": "linux",
                    "pythonTag": "cp312",
                    "machine": "x86_64",
                }
            ],
        )
        self.assertEqual(profile.satisfies_profiles, ())
        self.assertEqual(len(bnb_locks), 2)
        windows = profile.contract_for_target(platform_name="windows", machine="x86_64")
        self.assertEqual(windows.contract_state, "qualified")
        self.assertTrue(windows.cutover_ready)
        self.assertTrue(windows.install_action_available)
        self.assertTrue(windows.activation_available)
        self.assertFalse(profile.cutover_ready)
        self.assertFalse(profile.install_action_available)
        self.assertFalse(profile.activation_available)

    def test_quanto_composite_is_exact_and_linux_x86_64_qualified(self):
        profile = OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID]
        linux = profile.contract_for_target(platform_name="linux", machine="x86_64")
        self.assertEqual(linux.contract_state, "qualified")
        self.assertTrue(linux.install_action_available)
        self.assertEqual(
            [(package.distribution, package.version) for package in profile.packages[-2:]],
            [("optimum-quanto", "0.2.7"), ("ninja", "1.13.0")],
        )
        self.assertIn("QuantoConfig", profile.required_diffusers_symbols)
        self.assertEqual(
            {artifact["distribution"] for artifact in profile.artifact_locks[-2:]},
            {"optimum-quanto", "ninja"},
        )
        self.assertEqual(profile.satisfies_profiles, ())

        self.assertEqual(
            profile.contract_for_target(platform_name="windows", machine="x86_64").contract_state,
            "candidate_unqualified",
        )

    def test_composite_contract_is_exact_hashed_and_platform_qualified(self):
        versions = {"transformers": "5.14.1", "peft": "0.20.0"}
        profile = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=_version_resolver(versions),
            platform_name="linux",
            machine="x86_64",
        )[0]

        self.assertEqual(profile["schemaVersion"], 1)
        self.assertEqual(profile["contractState"], "qualified")
        self.assertTrue(profile["cutoverReady"])
        self.assertTrue(profile["installActionAvailable"])
        self.assertTrue(profile["activationAvailable"])
        self.assertEqual((profile["platform"], profile["machine"]), ("linux", "x86_64"))
        self.assertEqual(len(profile["targetContracts"]), 6)
        self.assertEqual(profile["installPolicy"], "explicit_first_use")
        self.assertEqual(profile["status"], "present_unqualified")
        self.assertEqual(
            profile["requirements"],
            ["transformers==5.14.1", "peft==0.20.0"],
        )
        self.assertEqual(len(profile["artifactLocks"]), 60)
        canonical_spec = json.dumps(
            OPTIONAL_RUNTIME_PROFILES[TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID].to_spec_dict(),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(
            profile["specDigest"],
            f"sha256:{hashlib.sha256(canonical_spec).hexdigest()}",
        )
        self.assertTrue(all(package["publisher"] == "Hugging Face" for package in profile["packages"]))
        self.assertEqual(
            [package["projectUrl"] for package in profile["packages"]],
            [
                "https://github.com/huggingface/transformers",
                "https://github.com/huggingface/peft",
            ],
        )
        self.assertTrue(all(package["license"] == "Apache-2.0" for package in profile["packages"]))
        self.assertTrue(
            all(package["distributionUrl"].startswith("https://pypi.org/project/") for package in profile["packages"])
        )
        self.assertTrue(all(package["status"] == "present_unqualified" for package in profile["packages"]))
        self.assertIn("StableAudioPipeline", profile["requiredDiffusersSymbols"])
        self.assertIn("ErnieImagePipeline", profile["requiredDiffusersSymbols"])
        self.assertIn("GlmImagePipeline", profile["requiredDiffusersSymbols"])
        self.assertTrue(
            {
                "StableDiffusionControlNetPAGPipeline",
                "StableDiffusionXLControlNetPAGPipeline",
                "StableDiffusionControlNetImg2ImgPipeline",
                "StableDiffusionXLControlNetImg2ImgPipeline",
                "StableDiffusionXLControlNetPAGImg2ImgPipeline",
                "FluxControlImg2ImgPipeline",
                "StableDiffusionControlNetInpaintPipeline",
                "StableDiffusionControlNetPAGInpaintPipeline",
                "StableDiffusionXLControlNetInpaintPipeline",
                "FluxControlInpaintPipeline",
                "QwenImageControlNetModel",
                "QwenImageControlNetPipeline",
                "QwenImageLayeredPipeline",
                "AnimateDiffPAGPipeline",
                "AnimateDiffVideoToVideoPipeline",
                "AnimateDiffControlNetPipeline",
                "AnimateDiffVideoToVideoControlNetPipeline",
                "CogVideoXVideoToVideoPipeline",
            }.issubset(profile["requiredDiffusersSymbols"])
        )
        self.assertTrue(
            {"QwenImageControlNetPipeline", "QwenImageLayeredPipeline"}.issubset(profile["pipelineAdapterSymbols"])
        )
        self.assertNotIn("StableAudioPipeline", profile["pipelineAdapterSymbols"])
        self.assertNotIn("GlmImagePipeline", profile["pipelineAdapterSymbols"])

        different_host = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=_version_resolver({"transformers": "0.0.0"}),
        )[0]
        self.assertEqual(different_host["specDigest"], profile["specDigest"])

        macos = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=_version_resolver(versions),
            platform_name="macos",
            machine="arm64",
        )[0]
        self.assertEqual(macos["contractState"], "candidate_unqualified")
        self.assertFalse(macos["cutoverReady"])
        self.assertFalse(macos["installActionAvailable"])
        self.assertFalse(macos["activationAvailable"])
        self.assertEqual(macos["specDigest"], profile["specDigest"])

    def test_status_distinguishes_missing_wrong_version_and_present_unqualified(self):
        missing_and_wrong = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=_version_resolver({"transformers": "4.49.0"}),
        )[0]
        self.assertEqual(missing_and_wrong["status"], "missing")
        package_status = {package["distribution"]: package["status"] for package in missing_and_wrong["packages"]}
        self.assertEqual(
            package_status,
            {"transformers": "wrong_version", "peft": "missing"},
        )

        wrong_version = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=_version_resolver({"transformers": "5.14.1", "peft": "0.19.0"}),
        )[0]
        self.assertEqual(wrong_version["status"], "wrong_version")

        present = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=_version_resolver({"transformers": "5.14.1", "peft": "0.20.0"}),
        )[0]
        self.assertEqual(present["status"], "present_unqualified")

    def test_observed_versions_are_bounded_before_publication(self):
        hostile_version = "9." + ("x" * 500) + "\nprivate-path"
        profile = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=_version_resolver({"transformers": hostile_version, "peft": "0.20.0"}),
        )[0]
        transformers = next(package for package in profile["packages"] if package["distribution"] == "transformers")
        self.assertEqual(transformers["status"], "wrong_version")
        self.assertLessEqual(len(transformers["installedVersion"]), 128)
        self.assertNotIn("\n", transformers["installedVersion"])
        self.assertNotIn("private-path", transformers["installedVersion"])

    def test_unreadable_distribution_metadata_fails_closed_without_echoing_error(self):
        def unreadable_metadata(distribution):
            if distribution == "transformers":
                raise ValueError("private-path/invalid.dist-info")
            return "0.20.0"

        profile = public_optional_runtime_profiles(
            [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
            version_resolver=unreadable_metadata,
        )[0]
        transformers = next(package for package in profile["packages"] if package["distribution"] == "transformers")
        self.assertEqual(profile["status"], "wrong_version")
        self.assertEqual(transformers["status"], "wrong_version")
        self.assertEqual(transformers["metadataState"], "unreadable")
        self.assertNotIn("private-path", json.dumps(profile))

    def test_unexpected_metadata_assertion_propagates_to_purity_trap(self):
        def forbidden_import_sentinel(_distribution):
            raise AssertionError("optional package import attempted")

        with self.assertRaisesRegex(AssertionError, "optional package import attempted"):
            public_optional_runtime_profiles(
                [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
                version_resolver=forbidden_import_sentinel,
            )

    def test_unknown_profile_id_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Unknown optional runtime profile"):
            public_optional_runtime_profiles(["unknown-runtime"])
        with self.assertRaisesRegex(ValueError, "Unknown optional runtime profile"):
            optional_runtime_requirements(["unknown-runtime"])

    def test_core_execution_profiles_use_base_and_extra_packages_keep_exact_contracts(self):
        core_ids = {TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID, TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
                    TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID}
        self.assertTrue(DIFFUSERS_EXECUTION_PROFILES)
        for profile in DIFFUSERS_EXECUTION_PROFILES.values():
            with self.subTest(profile=profile.id):
                if profile.optional_runtime_delivery == OPTIONAL_RUNTIME_DELIVERY_BASE:
                    self.assertEqual(profile.optional_runtime_profiles, ())
                    for platform_name, machine in (("linux", "x86_64"), ("windows", "AMD64"), ("macos", "arm64")):
                        self.assertEqual(profile.optional_runtime_profile_ids_for_target(
                            platform_name=platform_name, machine=machine), ())
                else:
                    self.assertTrue(profile.optional_runtime_profiles)
                    self.assertFalse(set(profile.optional_runtime_profiles).issubset(core_ids))
                    for profile_id in profile.optional_runtime_profiles:
                        self.assertIn(profile_id, OPTIONAL_RUNTIME_PROFILES)
        self.assertEqual(optional_runtime_profile_ids_for_execution("ZImageModularPipeline", "text_to_image"), ())
        z_image = next(profile for profile in public_execution_profiles() if profile["id"] == "z-image:auto")
        self.assertEqual(z_image["optional_runtime_profiles"], [])
        self.assertNotIn("optionalRuntimeProfiles", z_image)

    def test_optional_metadata_state_does_not_change_auto_readiness(self):
        host_profile_id = TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID
        transformers_version = OPTIONAL_RUNTIME_PROFILES[host_profile_id].packages[0].version
        observations = {
            "present_unqualified": _version_resolver({"transformers": transformers_version, "peft": "0.20.0"}),
            "wrong_version": _version_resolver({"transformers": transformers_version, "peft": "0.19.0"}),
            "missing": _version_resolver({}),
        }
        cpu = _cpu_hardware()
        cuda = _cpu_hardware()
        cuda["accelerator"].update(kind="cuda", name="Test CUDA GPU", totalBytes=80 * GIB,
                                   freeBytes=78 * GIB, capability=[9, 0], band="high")
        cuda["systemMemory"].update(totalBytes=64 * GIB, availableBytes=60 * GIB)
        with tempfile.TemporaryDirectory() as temp_dir:
            for hardware in (cpu, cuda):
                outcomes = set()
                for expected_status, resolver in observations.items():
                    with (self.subTest(device=hardware["accelerator"]["kind"], metadata=expected_status),
                          patch("modiff.optional_runtimes.metadata.version", side_effect=resolver)):
                        plan = build_auto_resource_plan(
                            {
                                "form": {"modelType": "ZImageModularPipeline", "mode": "text_to_image"},
                                "hardwareOverride": hardware,
                            },
                            runtime_fingerprint=None,
                            local_models=["Tongyi-MAI/Z-Image-Turbo"],
                            data_dir=temp_dir,
                        )
                        self.assertEqual(plan["optionalRuntimeProfiles"], [])
                        self.assertEqual(plan["optionalRuntimeProfileIds"], [])
                        self.assertEqual(plan["optionalRuntimeRequirement"]["delivery"], "base")
                        self.assertEqual(plan["optionalRuntimeRequirement"]["state"], "base_satisfied")
                        selected = plan["selectedCandidate"]
                        if hardware["accelerator"]["kind"] == "cuda":
                            self.assertEqual((plan["status"], plan["readiness"], plan["canAutoRun"]),
                                             ("ready", "ready", True))
                            self.assertEqual(selected["offloadMode"], "none")
                        else:
                            self.assertFalse(plan["canAutoRun"])
                            self.assertIsNone(selected)
                            self.assertIn("CUDA accelerator required", plan["candidates"][0]["requirementsMissing"])
                        outcomes.add((plan["status"], plan["readiness"], selected and selected["id"]))
                self.assertEqual(len(outcomes), 1)

    def test_cold_clean_base_registry_discovery_does_not_load_optional_packages(self):
        script = r"""
import builtins
import importlib.util
import sys
from modiff.custom_extensions import ExtensionStore

# This subprocess represents a clean base installation. Operator-enabled
# extensions in the developer's checkout may intentionally import dependencies;
# their separate approval/import contract is exercised by test_custom_extensions.
ExtensionStore.load_enabled = lambda self, registry: None

original_import = builtins.__import__
original_find_spec = importlib.util.find_spec
attempts = []

def clean_base_find_spec(name, *args, **kwargs):
    if name.split(".", 1)[0] in __OPTIONAL_IMPORTS__:
        return None
    return original_find_spec(name, *args, **kwargs)

def guarded_import(name, *args, **kwargs):
    if name.split(".", 1)[0] in __OPTIONAL_IMPORTS__:
        attempts.append(name)
        raise ImportError(f"forbidden optional import: {name}")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
importlib.util.find_spec = clean_base_find_spec
import modules
assert modules.MODULE_MAP
assert not any(
    name.split(".", 1)[0] in __OPTIONAL_IMPORTS__
    for name in sys.modules
), attempts
""".replace("__OPTIONAL_IMPORTS__", repr(OPTIONAL_STAGE_IMPORTS))
        environment = os.environ.copy()
        environment.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "DIFFUSERS_OFFLINE": "1",
            }
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class OptionalRuntimePublicationTests(unittest.IsolatedAsyncioTestCase):
    async def test_auto_capabilities_and_listgraphs_are_non_installing_and_import_free(self):
        host_profile_id = TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID
        host_target = OPTIONAL_RUNTIME_PROFILES[host_profile_id].contract_for_target()
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            graph_dir = data_dir / "graphs" / "studio"
            graph_dir.mkdir(parents=True)
            (graph_dir / "sample.json").write_text("{}", encoding="utf-8")
            (data_dir / "workflow-library-manifest.json").write_text(
                json.dumps(
                    {
                        "workflows": [
                            {
                                "graphPath": "studio/sample.json",
                                "modelType": "ZImageModularPipeline",
                                "mode": "text_to_image",
                                "mediaKind": "image",
                                "supportTier": "supported",
                                "qualificationStatus": "graph-qualified",
                                "requiredArtifacts": ["Tongyi-MAI/Z-Image-Turbo"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            from modules import MODULE_MAP
            # Capture only actual loader/adapter metadata before the import/install
            # fences; publication must not synthesize a conditional grant.
            registry = {module: {action: MODULE_MAP[module][action]} for module, action in (
                ("modules.ModularDiffusers", "ModelsLoader"), ("modules.DiffusersImage", "LoadPipeline"),
                ("modules.DiffusersAudio", "LoadAdapter"),
            )}
            server = WebServer(registry, work_dir=temp_dir, data_dir=temp_dir)

            original_import = builtins.__import__

            def guarded_import(name, *args, **kwargs):
                if name.split(".", 1)[0] in OPTIONAL_STAGE_IMPORTS:
                    raise AssertionError(f"read-only metadata path imported {name}")
                return original_import(name, *args, **kwargs)

            def forbidden_install(*_args, **_kwargs):
                raise AssertionError("read-only metadata path called an installer")

            with (
                patch("builtins.__import__", side_effect=guarded_import),
                patch(
                    "modiff.optimization_packages.install_capability",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.server.install_optimization_capability",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.server.install_optional_runtime",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.server.activate_optional_runtime_environment",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.server.rollback_optional_runtime_environment",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.server.reserve_runtime_install",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.runtime_overlays.reserve_install",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.runtime_overlays.cache_locked_artifacts",
                    side_effect=forbidden_install,
                ),
                patch(
                    "modiff.optimization_packages._atomic_json",
                    side_effect=forbidden_install,
                ),
                patch("pathlib.Path.mkdir", side_effect=forbidden_install),
                patch("pathlib.Path.write_text", side_effect=forbidden_install),
                patch("modiff.server.validate_studio_execution_specs", return_value=[]),
                patch("urllib.request.urlopen", side_effect=forbidden_install),
                patch("subprocess.Popen", side_effect=forbidden_install),
                patch("subprocess.run", side_effect=forbidden_install),
            ):
                plan = build_auto_resource_plan(
                    {
                        "form": {
                            "modelType": "ZImageModularPipeline",
                            "mode": "text_to_image",
                        },
                        "hardwareOverride": _cpu_hardware(),
                    },
                    runtime_fingerprint=None,
                    local_models=[],
                    data_dir=temp_dir,
                )
                capabilities_response = await server.model_capabilities(type("Request", (), {"query": {}})())
                listgraphs_response = await server.listgraphs(object())
                template_open_response = await server.fileGet(
                    type(
                        "Request",
                        (),
                        {"query": {"file": "graphs/studio/sample.json"}},
                    )()
                )
                optional_runtime_response = await server.runtime_optional_runtimes(object())

            self.assertEqual(
                plan["optionalRuntimeProfileIds"],
                [],
            )
            self.assertEqual(
                plan["candidates"][0]["optionalRuntimeProfileIds"],
                [],
            )
            # This metadata-only slice must not affect the existing Auto result.
            self.assertEqual(plan["canAutoRun"], bool(plan["selectedCandidate"]))
            self.assertEqual(plan["optionalRuntimeProfiles"], [])
            self.assertEqual(plan["optionalRuntimeRequirement"]["delivery"], "base")
            self.assertEqual(template_open_response.status, 200)
            optional_runtime_catalog = json.loads(optional_runtime_response.text)
            selected_catalog_profile = next(
                profile for profile in optional_runtime_catalog["profiles"] if profile["id"] == host_profile_id
            )
            self.assertEqual(
                selected_catalog_profile["contractState"],
                host_target.contract_state,
            )
            self.assertEqual(
                selected_catalog_profile["cutoverReady"],
                host_target.cutover_ready,
            )

            capabilities = json.loads(capabilities_response.text)
            self.assertEqual(
                {profile["id"] for profile in capabilities["optionalRuntimeProfiles"]},
                {
                    "cosmos-guardrail-0.3.1",
                    DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID,
                    DIFFUSERS_FLUX3_RUNTIME_PROFILE_ID,
                    DIFFUSERS_VIDEO_RUNTIME_PROFILE_ID,
                    DIFFUSERS_H3_IMAGE_RUNTIME_PROFILE_ID,
                    DIFFUSERS_IDEOGRAM46_RUNTIME_PROFILE_ID,
                    DIFFUSERS_COMFY_RUNTIME_PROFILE_ID,
                    GALLERY_MEDIA_RUNTIME_PROFILE_ID,
                    TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID,
                    TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
                    TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_RUNTIME_PROFILE_ID,
                    TRANSFORMERS_MAIN_PEFT_GGUF_RUNTIME_PROFILE_ID,
                    TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
                    TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,
                    TORCHAO_RUNTIME_PROFILE_ID,
                    WINDOWS_TRITON_RUNTIME_PROFILE_ID,
                    METAL_KERNELS_RUNTIME_PROFILE_ID,
                    AITER_KERNELS_RUNTIME_PROFILE_ID,
                },
            )
            z_image = next(
                capability
                for capability in capabilities["capabilities"]
                if capability["modelType"] == "ZImageModularPipeline"
            )
            self.assertEqual(
                z_image["optionalRuntimeProfileIds"],
                [],
            )

            graph_tree = json.loads(listgraphs_response.text)
            graph_file = next(_walk_graph_files(graph_tree))
            self.assertEqual(
                graph_file["optionalRuntimeProfileIds"],
                [],
            )
            self.assertEqual(graph_file["optionalRuntimeProfiles"], [])
            self.assertEqual(graph_file["optionalRuntimeRequirement"]["delivery"], "base")



if __name__ == "__main__":
    unittest.main()
