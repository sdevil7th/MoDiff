import asyncio
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from modiff import server as server_module
from modiff.diffusers_profiles import (
    DIFFUSERS_EXECUTION_PROFILES,
    FLUX_CANNY_VERIFIED_REPAIR_REPO,
    FLUX_DEV_FP8_REPO,
    FLUX_KONTEXT_NVFP4_REPO,
    OPTIONAL_RUNTIME_DELIVERY_BASE,
    OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
    OPTIONAL_RUNTIME_PLATFORM_DELIVERIES,
    execution_profiles_for_execution,
    optional_runtime_requirement_for_profiles as declarative_requirement,
    resolve_execution_profiles_for_loader,
)
from modiff.optional_runtime_execution import (
    OptionalRuntimeExecutionBlocked,
    field_action_optional_runtime_requirement,
    graph_optional_runtime_requirement,
    loader_optional_runtime_requirement,
    optional_runtime_requirement_for_profiles,
)
from modiff.optional_runtimes import (
    GALLERY_MEDIA_RUNTIME_PROFILE_ID,
    OPTIONAL_RUNTIME_PROFILES,
    TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
    TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,
    TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
    public_optional_runtime_profiles,
    optional_runtime_target,
)
from modiff.cosmos_safety_contract import COSMOS_SAFETY_RUNTIME_PROFILE_ID
from modiff.server import WebServer


EXECUTION_PROFILE_ID = "z-image:auto"
OPTIONAL_PROFILE_ID = TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID
BUILTIN_IMAGE_PROFILE_ID = "builtin-image-operations:direct"
BUILTIN_AUDIO_PROFILE_ID = "builtin-audio-operations:direct"
BUILTIN_DATA_PROFILE_ID = "builtin-data-operations:direct"
BUILTIN_VIDEO_PROFILE_ID = "builtin-video-operations:direct"
SPANDREL_VIDEO_UPSCALE_PROFILE_ID = "real-esrgan-x2-video-upscale:direct"
SPANDREL_IMAGE_UPSCALE_PROFILE_ID = "real-esrgan-x2-image-upscale:direct"


class JsonRequest:
    def __init__(self, body, *, path="/graph"):
        self.body = body
        self.method = "POST"
        self.path = path
        self.query = {}
        self.headers = {}
        self.host = "127.0.0.1:8088"
        self.remote = "127.0.0.1"
        self.content_length = None

    async def json(self):
        return self.body


def response_json(response):
    return json.loads(response.text)


def loader_graph(*, runtime_hints=None):
    graph = {
        "sid": "optional-runtime-test",
        "nodes": {
            "loader": {
                "module": "modules.DiffusersImage",
                "action": "LoadPipeline",
                "params": {
                    "pipeline_class": {"value": "ZImagePipeline"},
                    "model_id": {
                        "value": {
                            "source": "hub",
                            "value": "Tongyi-MAI/Z-Image-Turbo",
                        }
                    },
                },
            }
        },
        "paths": [["loader"]],
    }
    if runtime_hints is not None:
        graph["runtimeHints"] = runtime_hints
    return graph


def qwen_loader_graph():
    graph = loader_graph()
    loader = graph["nodes"]["loader"]
    loader["params"]["pipeline_class"]["value"] = "QwenImagePipeline"
    loader["params"]["model_id"]["value"]["value"] = "Qwen/Qwen-Image-2512"
    return graph


def runtime_catalog(
    package_status="missing",
    *,
    process_status="base",
    overlay_status="missing",
    qualified=False,
    profile_id=OPTIONAL_PROFILE_ID,
):
    contract = OPTIONAL_RUNTIME_PROFILES[profile_id]
    return {
        "schemaVersion": 1,
        "profiles": [
            {
                **contract.to_spec_dict(),
                "specDigest": contract.spec_digest,
                "status": package_status,
                "overlayStatus": overlay_status,
                "contractState": "qualified" if qualified else "candidate_unqualified",
                "cutoverReady": qualified,
                # This helper explicitly models historical optional delivery.
                "baseIncluded": False,
            }
        ],
        "overlay": {"processLoadStatus": process_status},
    }


@contextmanager
def overlay_delivery(profile_id=EXECUTION_PROFILE_ID, **changes):
    original = DIFFUSERS_EXECUTION_PROFILES[profile_id]
    changes.setdefault("optional_runtime_profiles", original.optional_runtime_profiles or (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,))
    changes.setdefault("optional_runtime_platform_deliveries", OPTIONAL_RUNTIME_PLATFORM_DELIVERIES)
    updated = replace(
        original,
        optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
        **changes,
    )
    with mock.patch.dict(
        DIFFUSERS_EXECUTION_PROFILES,
        {profile_id: updated},
        clear=False,
    ):
        yield updated


@contextmanager
def base_delivery(profile_id=EXECUTION_PROFILE_ID, **changes):
    original = DIFFUSERS_EXECUTION_PROFILES[profile_id]
    updated = replace(
        original,
        optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_BASE,
        optional_runtime_platform_deliveries=(),
        **changes,
    )
    with mock.patch.dict(
        DIFFUSERS_EXECUTION_PROFILES,
        {profile_id: updated},
        clear=False,
    ):
        yield updated


def isolate_linux_runtime_fixture(test_case):
    """These exact-main catalogs model Linux; explicit target matrix cases stay explicit."""
    def target(*, platform_name=None, machine=None):
        return optional_runtime_target(
            platform_name=platform_name or "linux", machine=machine or "x86_64"
        )

    for module in ("modiff.optional_runtimes", "modiff.diffusers_profiles"):
        patcher = mock.patch(f"{module}.optional_runtime_target", side_effect=target)
        patcher.start()
        test_case.addCleanup(patcher.stop)
    # Overlay protocol/security tests explicitly model the historical core
    # overlay as an opt-in fixture. Actual production model profiles remain
    # base-delivered; the production policy and atomic registry cases below
    # exercise those declarations without this fixture.
    if test_case._testMethodName not in {
        "test_every_current_profile_has_explicit_platform_scoped_delivery",
        "test_exact_pair_registry_has_atomic_optional_delivery",
    }:
        fixtures = {
            key: replace(profile, optional_runtime_profiles=(TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,),
                         optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
                         optional_runtime_platform_deliveries=OPTIONAL_RUNTIME_PLATFORM_DELIVERIES)
            for key, profile in DIFFUSERS_EXECUTION_PROFILES.items()
            if profile.optional_runtime_delivery == OPTIONAL_RUNTIME_DELIVERY_BASE
            and profile.execution_path not in {
                "builtin-audio-operation", "builtin-data-operation", "builtin-image-operation", "builtin-video-operation",
                "spandrel-video-upscale", "spandrel-image-upscale",
            }
        }
        patcher = mock.patch.dict(DIFFUSERS_EXECUTION_PROFILES, fixtures)
        patcher.start()
        test_case.addCleanup(patcher.stop)


class OptionalRuntimeRequirementTests(unittest.TestCase):
    def setUp(self):
        isolate_linux_runtime_fixture(self)
        # These catalog fixtures describe a base worker unless a case explicitly
        # selects active/recovery status. Keep that unit-test world independent
        # of the validated overlay used to launch the surrounding pytest suite.
        environment = mock.patch.dict(os.environ, {"MODIFF_RUNTIME_OVERLAY_STATUS": "base"})
        environment.start()
        self.addCleanup(environment.stop)

    def test_every_current_profile_has_explicit_platform_scoped_delivery(self):
        expected_keys = {
            "schemaVersion",
            "delivery",
            "requiredNow",
            "profileIds",
            "executionProfileIds",
            "state",
            "reason",
        }
        self.assertTrue(DIFFUSERS_EXECUTION_PROFILES)
        for profile in DIFFUSERS_EXECUTION_PROFILES.values():
            with self.subTest(profile=profile.id):
                if profile.optional_runtime_delivery == OPTIONAL_RUNTIME_DELIVERY_BASE:
                    self.assertEqual(profile.optional_runtime_profiles, ())
                    self.assertEqual(profile.optional_runtime_platform_deliveries, ())
                    requirement = profile.to_public_dict()["optionalRuntimeRequirement"]
                    self.assertEqual(set(requirement), expected_keys)
                    self.assertEqual(requirement["delivery"], "base")
                    self.assertFalse(requirement["requiredNow"])
                    self.assertEqual(requirement["profileIds"], [])
                    self.assertEqual(requirement["state"], "base_satisfied")
                    self.assertEqual(requirement["reason"], "no_optional_runtime_required")
                    self.assertEqual(requirement["executionProfileIds"], [profile.id])
                    for platform_name, machine in (
                        ("linux", "x86_64"),
                        ("windows", "x86_64"),
                        ("linux", "arm64"),
                        ("windows", "arm64"),
                        ("macos", "x86_64"),
                        ("macos", "arm64"),
                    ):
                        targeted = declarative_requirement(
                            (profile,),
                            platform_name=platform_name,
                            machine=machine,
                        )
                        self.assertEqual(targeted, requirement)
                    continue
                self.assertEqual(profile.optional_runtime_delivery, OPTIONAL_RUNTIME_DELIVERY_OVERLAY)
                if profile.required_diffusers_provider is not None:
                    self.assertEqual(len(profile.optional_runtime_platform_deliveries), 6)
                    for platform_name, machine, _delivery in OPTIONAL_RUNTIME_PLATFORM_DELIVERIES:
                        targeted = declarative_requirement(
                            (profile,), platform_name=platform_name, machine=machine)
                        self.assertEqual(set(targeted), expected_keys)
                        self.assertEqual(targeted["delivery"], "optional_overlay")
                        self.assertTrue(targeted["requiredNow"])
                        self.assertEqual(targeted["profileIds"], [profile.required_diffusers_provider])
                        self.assertEqual(targeted["executionProfileIds"], [profile.id])
                        self.assertEqual(targeted["state"], "unavailable")
                        self.assertEqual(targeted["reason"], "optional_runtime_status_required")
                    continue
                if profile.optional_runtime_profiles == (COSMOS_SAFETY_RUNTIME_PROFILE_ID,):
                    self.assertEqual(len(profile.optional_runtime_platform_deliveries), 6)
                    for platform_name, machine in (
                        ("linux", "x86_64"), ("windows", "x86_64"),
                        ("linux", "arm64"), ("windows", "arm64"),
                        ("macos", "x86_64"), ("macos", "arm64"),
                    ):
                        targeted = declarative_requirement(
                            (profile,), platform_name=platform_name, machine=machine,
                        )
                        self.assertEqual(set(targeted), expected_keys)
                        self.assertEqual(targeted["delivery"], "optional_overlay")
                        self.assertTrue(targeted["requiredNow"])
                        self.assertEqual(targeted["profileIds"], [COSMOS_SAFETY_RUNTIME_PROFILE_ID])
                        self.assertEqual(targeted["executionProfileIds"], [profile.id])
                        self.assertEqual(targeted["state"], "unavailable")
                        self.assertEqual(targeted["reason"], "optional_runtime_status_required")
                    continue
                if profile.id == "qwen-image-21:direct":
                    self.assertEqual(profile.optional_runtime_platform_deliveries, ())
                    for platform_name in ("linux", "windows", "macos"):
                        targeted = declarative_requirement((profile,), platform_name=platform_name, machine="x86_64")
                        self.assertEqual(targeted["delivery"], "optional_overlay")
                        self.assertEqual(targeted["profileIds"], ["huggingface-transformers-peft-5.17.0-0.20.0"])
                        self.assertEqual(targeted["state"], "unavailable")
                    continue
                self.assertEqual(len(profile.optional_runtime_platform_deliveries), 6)
                requirement = profile.to_public_dict()["optionalRuntimeRequirement"]
                self.assertEqual(set(requirement), expected_keys)
                self.assertEqual(requirement["delivery"], "optional_overlay")
                self.assertTrue(requirement["requiredNow"])
                self.assertEqual(requirement["state"], "unavailable")
                self.assertEqual(requirement["executionProfileIds"], [profile.id])
                for platform_name, machine, expected in (
                    ("linux", "x86_64", "optional_overlay"),
                    ("windows", "x86_64", "optional_overlay"),
                    ("linux", "arm64", "base"),
                    ("windows", "arm64", "base"),
                    ("macos", "x86_64", "base"),
                    ("macos", "arm64", "base"),
                ):
                    targeted = declarative_requirement(
                        (profile,),
                        platform_name=platform_name,
                        machine=machine,
                    )
                    self.assertEqual(targeted["delivery"], expected)
                    self.assertEqual(targeted["requiredNow"], expected == "optional_overlay")
                    expected_profile_id = (
                        TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID
                        if (platform_name, machine) == ("linux", "x86_64")
                        else TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID
                    )
                    self.assertEqual(targeted["profileIds"], [expected_profile_id])

    def test_platform_profile_binding_is_explicit_and_fail_closed(self):
        profile = DIFFUSERS_EXECUTION_PROFILES[EXECUTION_PROFILE_ID]
        self.assertEqual(
            profile.optional_runtime_profile_ids_for_target(
                platform_name="linux",
                machine="x86_64",
            ),
            (TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,),
        )
        self.assertEqual(
            profile.optional_runtime_profile_ids_for_target(
                platform_name="windows",
                machine="AMD64",
            ),
            (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,),
        )
        for platform_name, machine in (
            ("linux", "arm64"),
            ("macos", "x86_64"),
            ("macos", "arm64"),
            ("windows", "arm64"),
        ):
            with self.subTest(platform_name=platform_name, machine=machine):
                targeted = declarative_requirement(
                    (profile,),
                    platform_name=platform_name,
                    machine=machine,
                )
                self.assertEqual(targeted["delivery"], OPTIONAL_RUNTIME_DELIVERY_BASE)
                self.assertFalse(targeted["requiredNow"])
                self.assertEqual(
                    targeted["profileIds"],
                    [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
                )
                pending_profile = public_optional_runtime_profiles(
                    [TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID],
                    platform_name=platform_name,
                    machine=machine,
                    version_resolver=lambda _distribution: "0",
                )[0]
                self.assertEqual(
                    pending_profile["contractState"],
                    "candidate_unqualified",
                )
                self.assertFalse(pending_profile["cutoverReady"])

        unknown = declarative_requirement(
            (profile,),
            platform_name="freebsd",
            machine="x86_64",
        )
        self.assertEqual(unknown["state"], "unavailable")
        self.assertEqual(unknown["reason"], "execution_profile_contract_invalid")

    def test_base_delivery_never_observes_runtime_catalog(self):
        profile = replace(
            DIFFUSERS_EXECUTION_PROFILES[EXECUTION_PROFILE_ID],
            optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_BASE,
            optional_runtime_platform_deliveries=(),
        )
        resolver = mock.Mock(side_effect=AssertionError("catalog must stay dormant"))
        requirement = optional_runtime_requirement_for_profiles(
            (profile,),
            catalog_resolver=resolver,
        )
        self.assertEqual(requirement["state"], "base_satisfied")
        resolver.assert_not_called()

    def test_exact_pair_registry_has_atomic_optional_delivery(self):
        from modiff.studio_execution_specs import studio_public_authoring_replacements
        replaced = studio_public_authoring_replacements()
        pairs = {}
        for profile in DIFFUSERS_EXECUTION_PROFILES.values():
            if profile.id in replaced:
                # Explicit persisted identities keep their original contract;
                # implicit pair selection uses the declared public replacement.
                selected, reason = resolve_execution_profiles_for_loader(
                    profile.loader_module, profile.loader_action,
                    {"execution_profile_id": profile.id, "model_type": profile.model_type,
                     "repo_id": {"source": "hub", "value": profile.default_repo}})
                self.assertIsNone(reason)
                self.assertEqual(selected, (profile,))
                continue
            if profile.operation_recipe:
                # Recipes carry their own atomic dependency declaration, but
                # are not additional legacy Auto model/task owners.
                requirement = declarative_requirement((profile,))
                self.assertNotEqual(requirement["reason"], "execution_profile_contract_invalid")
                self.assertEqual(requirement["executionProfileIds"], [profile.id])
                continue
            for mode in profile.modes:
                pairs.setdefault((profile.model_type, mode), []).append(profile)
        for pair, profiles in pairs.items():
            with self.subTest(pair=pair):
                self.assertEqual(
                    len({profile.optional_runtime_delivery for profile in profiles}),
                    1,
                )
                self.assertEqual(
                    len({profile.optional_runtime_profiles for profile in profiles}),
                    1,
                )
                self.assertEqual(
                    tuple(execution_profiles_for_execution(*pair)),
                    tuple(profiles),
                )

    def test_mixed_cutover_contract_fails_closed_but_pure_diffusers_is_neutral(self):
        original = replace(
            DIFFUSERS_EXECUTION_PROFILES[EXECUTION_PROFILE_ID],
            optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_BASE,
            optional_runtime_platform_deliveries=(),
        )
        overlay = replace(
            original,
            id="fixture-overlay:direct",
            optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
            optional_runtime_platform_deliveries=(),
        )
        mixed = declarative_requirement((original, overlay))
        self.assertTrue(mixed["requiredNow"])
        self.assertEqual(mixed["state"], "unavailable")
        self.assertEqual(mixed["reason"], "execution_profile_contract_invalid")

        pure = replace(
            original,
            id="fixture-pure:direct",
            optional_runtime_profiles=(),
        )
        compatible = declarative_requirement((pure, overlay))
        self.assertTrue(compatible["requiredNow"])
        self.assertNotEqual(compatible["reason"], "execution_profile_contract_invalid")

    def test_public_id_bounds_and_malformed_ids_are_contract_invalid(self):
        original = DIFFUSERS_EXECUTION_PROFILES[EXECUTION_PROFILE_ID]
        malformed = replace(
            original,
            optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
            optional_runtime_profiles=("../escape",),
        )
        requirement = declarative_requirement((malformed,))
        self.assertEqual(requirement["state"], "unavailable")
        self.assertEqual(requirement["reason"], "execution_profile_contract_invalid")
        self.assertLessEqual(len(requirement["profileIds"]), 32)
        self.assertLessEqual(len(requirement["executionProfileIds"]), 32)

        many = tuple(
            replace(original, id=f"fixture-{index}:direct")
            for index in range(33)
        )
        overflow = declarative_requirement(many)
        self.assertEqual(overflow["reason"], "execution_profile_contract_invalid")
        self.assertEqual(len(overflow["executionProfileIds"]), 32)

        duplicate = declarative_requirement(
            (original, replace(original, model_type="FixturePipeline"))
        )
        self.assertEqual(duplicate["state"], "unavailable")
        self.assertEqual(duplicate["reason"], "execution_profile_contract_invalid")

    def test_loader_resolution_uses_authoritative_identity_and_structured_hub_repo(self):
        profiles, reason = resolve_execution_profiles_for_loader(
            "modules.DiffusersImage",
            "LoadPipeline",
            {
                "pipeline_class": "ZImagePipeline",
                "model_id": {
                    "source": "hub",
                    "value": "Tongyi-MAI/Z-Image-Turbo",
                },
            },
        )
        self.assertIsNone(reason)
        self.assertEqual([profile.id for profile in profiles], [EXECUTION_PROFILE_ID])

        cases = {
            "black-forest-labs/FLUX.1-dev": "flux-dev:direct",
            FLUX_DEV_FP8_REPO: "flux-dev:direct",
            "black-forest-labs/FLUX.1-schnell": "flux-schnell:direct",
            "black-forest-labs/FLUX.1-Krea-dev": "flux-krea:direct",
        }
        for repository, expected in cases.items():
            with self.subTest(repository=repository):
                profiles, reason = resolve_execution_profiles_for_loader(
                    "modules.DiffusersImage",
                    "LoadPipeline",
                    {
                        "pipeline_class": "FluxPipeline",
                        "model_id": {"source": "hub", "value": repository},
                    },
                )
                self.assertIsNone(reason)
                self.assertEqual([profile.id for profile in profiles], [expected])

        profiles, reason = resolve_execution_profiles_for_loader(
            "modules.DiffusersImage",
            "LoadPipeline",
            {
                "pipeline_class": "FluxControlPipeline",
                "model_id": {
                    "source": "hub",
                    "value": FLUX_CANNY_VERIFIED_REPAIR_REPO,
                },
            },
        )
        self.assertIsNone(reason)
        self.assertEqual([profile.id for profile in profiles], ["flux-canny:direct"])

        profiles, reason = resolve_execution_profiles_for_loader(
            "modules.DiffusersImage",
            "LoadPipeline",
            {
                "pipeline_class": "FluxKontextPipeline",
                "model_id": {
                    "source": "hub",
                    "value": FLUX_KONTEXT_NVFP4_REPO,
                },
            },
        )
        self.assertIsNone(reason)
        self.assertEqual([profile.id for profile in profiles], ["flux-kontext:direct"])
        self.assertIn(FLUX_KONTEXT_NVFP4_REPO, profiles[0].compatible_repos)

    def test_retired_profiles_are_explicit_lookup_only_not_implicit_loader_candidates(self):
        values = {
            "pipeline_class": "Flux2Pipeline",
            "mode": "multi_image_reference_edit",
            "model_id": {"source": "hub", "value": "black-forest-labs/FLUX.2-dev"},
        }
        for selected, expected in ((None, "flux2-dev:direct"), ("flux2-modular:equivalent-standard", "flux2-modular:equivalent-standard")):
            with self.subTest(selected=selected):
                params = {**values, **({"execution_profile_id": selected} if selected else {})}
                profiles, reason = resolve_execution_profiles_for_loader("modules.DiffusersImage", "LoadPipeline", params)
                self.assertIsNone(reason)
                self.assertEqual([profile.id for profile in profiles], [expected])
                graph = {
                    "nodes": {"loader": {"module": "modules.DiffusersImage", "action": "LoadPipeline",
                        "params": {key: {"value": value} for key, value in params.items()}}},
                    "paths": [["loader"]],
                }
                catalog = runtime_catalog("present_unqualified", process_status="active", overlay_status="active", qualified=True)
                with mock.patch.dict(os.environ, {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"}):
                    requirement = graph_optional_runtime_requirement(graph, catalog_resolver=lambda: catalog)
                self.assertEqual(requirement["state"], "active")
                self.assertEqual(requirement["executionProfileIds"], [expected])

    def test_loader_resolution_honors_a_sealed_exact_execution_profile(self):
        values = {
            "pipeline_class": "ErnieImagePipeline",
            "mode": "text_to_image",
            "model_id": {"source": "hub", "value": "baidu/ERNIE-Image-Turbo"},
        }
        profiles, reason = resolve_execution_profiles_for_loader(
            "modules.DiffusersImage",
            "LoadPipeline",
            values,
        )
        self.assertIsNone(reason)
        self.assertEqual([profile.id for profile in profiles], ["ernie-image-turbo:direct"])

        profiles, reason = resolve_execution_profiles_for_loader(
            "modules.DiffusersImage",
            "LoadPipeline",
            {**values, "execution_profile_id": "ernie-image:equivalent-standard"},
        )
        self.assertIsNone(reason)
        self.assertEqual([profile.id for profile in profiles], ["ernie-image:equivalent-standard"])

        invalid_cases = (
            ({**values, "execution_profile_id": "missing:profile"}, "loader_execution_profile_unregistered"),
            (
                {
                    **values,
                    "pipeline_class": "FluxPipeline",
                    "execution_profile_id": "ernie-image:equivalent-standard",
                },
                "loader_execution_profile_mismatch",
            ),
            (
                {
                    **values,
                    "model_id": {"source": "hub", "value": "owner/other"},
                    "execution_profile_id": "ernie-image:equivalent-standard",
                },
                "loader_execution_profile_mismatch",
            ),
        )
        for selected, expected_reason in invalid_cases:
            with self.subTest(expected_reason=expected_reason):
                _profiles, reason = resolve_execution_profiles_for_loader(
                    "modules.DiffusersImage",
                    "LoadPipeline",
                    selected,
                )
                self.assertEqual(reason, expected_reason)

    def test_quanto_loader_selection_requires_the_exact_qualified_composite(self):
        values = {
            "pipeline_class": "FluxPipeline",
            "model_id": {"source": "hub", "value": "black-forest-labs/FLUX.1-dev"},
            "quantization_mode": "quanto_float8",
        }
        profiles, reason = resolve_execution_profiles_for_loader(
            "modules.DiffusersImage",
            "LoadPipeline",
            values,
        )
        self.assertIsNone(reason)
        self.assertEqual([profile.id for profile in profiles], ["flux-dev:direct"])
        self.assertEqual(
            profiles[0].optional_runtime_profiles,
            (TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,),
        )
        requirement = loader_optional_runtime_requirement(
            "modules.DiffusersImage",
            "LoadPipeline",
            values,
            catalog_resolver=lambda: runtime_catalog(
                "missing",
                profile_id=TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,
            ),
        )
        self.assertEqual(
            requirement["profileIds"],
            [TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID],
        )
        self.assertEqual(requirement["state"], "missing")

    def test_loader_resolution_uses_declared_mode_before_repository(self):
        values = {
            "pipeline_class": "DreamLiteMobilePipeline",
            "model_id": {"source": "hub", "value": "carlofkl/DreamLite-mobile"},
        }
        cases = {
            "text_to_image": "dreamlite-mobile:direct",
            "edit_image": "dreamlite-mobile:edit-direct",
        }
        for mode, expected in cases.items():
            with self.subTest(mode=mode):
                profiles, reason = resolve_execution_profiles_for_loader(
                    "modules.DiffusersImage",
                    "LoadPipeline",
                    {**values, "mode": mode},
                )
                self.assertIsNone(reason)
                self.assertEqual([profile.id for profile in profiles], [expected])

        profiles, reason = resolve_execution_profiles_for_loader(
            "modules.DiffusersImage",
            "LoadPipeline",
            values,
        )
        self.assertEqual(reason, "loader_profile_ambiguous")
        self.assertEqual(len(profiles), 2)

        cases = (("unknown", "loader_mode_unregistered"), ([], "loader_mode_invalid"))
        for mode, expected_reason in cases:
            with self.subTest(mode=mode):
                profiles, reason = resolve_execution_profiles_for_loader(
                    "modules.DiffusersImage",
                    "LoadPipeline",
                    {**values, "mode": mode},
                )
                self.assertEqual(reason, expected_reason)
                self.assertEqual(len(profiles), 2)

    def test_reviewed_custom_loaders_share_the_first_use_optional_runtime_gate(self):
        cases = (
            (
                "ModelsLoader",
                {"model_type": "DummyCustomPipeline", "repo_id": {"source": "hub", "value": "owner/repo"}},
                "custom-modular:reviewed-loader",
            ),
            (
                "DynamicBlockNode",
                {"repo_id": {"source": "hub", "value": "owner/repo"}},
                "custom-modular:reviewed-block",
            ),
        )
        for action, values, expected_id in cases:
            with self.subTest(action=action):
                profiles, reason = resolve_execution_profiles_for_loader(
                    "modules.ModularDiffusers",
                    action,
                    values,
                )
                self.assertIsNone(reason)
                self.assertEqual([profile.id for profile in profiles], [expected_id])
                requirement = loader_optional_runtime_requirement(
                    "modules.ModularDiffusers",
                    action,
                    values,
                    catalog_resolver=lambda: runtime_catalog("missing"),
                )
                self.assertTrue(requirement["requiredNow"])
                self.assertEqual(requirement["state"], "missing")

    def test_reviewed_custom_preview_actions_do_not_probe_or_install_the_runtime(self):
        catalog = mock.Mock(side_effect=AssertionError("preview must not inspect the runtime catalog"))
        cases = (
            ("modules.ModularDiffusers", "ModelsLoader", "refresh_pipeline_identity"),
            ("modules.ModularDiffusers", "DynamicBlockNode", "update_node"),
            ("modules.DiffusersImage", "LoadPipeline", "update_pipeline_contract"),
            ("modules.DiffusersImage", "Generate", "update_image_contract"),
            ("modules.DiffusersImage", "Edit", "update_image_contract"),
            ("modules.DiffusersImage", "Inpaint", "update_image_contract"),
            ("modules.DiffusersImage", "ControlGenerate", "update_image_contract"),
            ("modules.DiffusersImage", "UnconditionalGenerate", "update_image_contract"),
            ("modules.DiffusersImage", "PredictMap", "update_image_contract"),
            ("modules.DiffusersAudio", "LoadPipeline", "update_audio_contract"),
            ("modules.DiffusersAudio", "Generate", "update_audio_contract"),
            ("modules.DiffusersThreeD", "LoadPipeline", "update_three_d_contract"),
            ("modules.DiffusersThreeD", "GenerateRenderedArtifact", "update_three_d_contract"),
            ("modules.DiffusersVideo", "LoadPipeline", "select_adapter"),
            ("modules.DiffusersVideo", "Generate", "update_adapter_modes"),
        )
        for module, action, method_name in cases:
            with self.subTest(module=module, action=action):
                requirement = field_action_optional_runtime_requirement(
                    module,
                    action,
                    method_name,
                    {
                        "model_type": "DummyCustomPipeline",
                        "repo_id": {"source": "hub", "value": "owner/repo"},
                    },
                    catalog_resolver=catalog,
                )
                self.assertFalse(requirement["requiredNow"])
                self.assertEqual(requirement["state"], "base_satisfied")
        catalog.assert_not_called()

    def test_local_custom_and_malformed_shared_selectors_fail_closed_after_cutover(self):
        catalog = mock.Mock(return_value=runtime_catalog("missing"))
        for selector in (
            {"source": "local", "value": "C:/models/flux"},
            {"source": "custom", "value": "repo"},
            {"source": "hub", "value": 7},
            {"source": "hub", "value": "unknown/repo", "extra": True},
        ):
            with self.subTest(selector=selector):
                requirement = loader_optional_runtime_requirement(
                    "modules.DiffusersImage",
                    "LoadPipeline",
                    {"pipeline_class": "FluxPipeline", "model_id": selector},
                    catalog_resolver=catalog,
                )
                self.assertEqual(requirement["state"], "unavailable")
                self.assertTrue(requirement["requiredNow"])
                self.assertTrue(requirement["reason"].startswith("execution_profile_"))
        self.assertEqual(catalog.call_count, 0)

    def test_graph_requirement_uses_only_deduplicated_executable_path_nodes(self):
        graph = loader_graph()
        graph["nodes"]["base"] = {
            "module": "modules.BasicImage",
            "action": "PreviewImage",
            "params": {},
        }
        catalog = mock.Mock(return_value=runtime_catalog("missing"))
        with overlay_delivery():
            graph["paths"] = [["base", "base"]]
            disconnected = graph_optional_runtime_requirement(
                graph,
                catalog_resolver=catalog,
            )
            self.assertFalse(disconnected["requiredNow"])
            self.assertEqual(disconnected["state"], "base_satisfied")
            catalog.assert_not_called()

            graph["paths"] = [["loader", "loader"], ["loader"]]
            executable = graph_optional_runtime_requirement(
                graph,
                catalog_resolver=catalog,
            )
            self.assertTrue(executable["requiredNow"])
            self.assertEqual(executable["state"], "missing")
            self.assertEqual(executable["executionProfileIds"], [EXECUTION_PROFILE_ID])
            catalog.assert_called_once_with()

    def test_whisper_graph_uses_its_sealed_loader_identity_at_submission(self):
        graph = {
            "nodes": {
                "loader": {
                    "module": "modules.HuggingFaceSpeech",
                    "action": "LoadSpeechRecognitionModel",
                    "params": {
                        "model_id": {
                            "value": {"source": "hub", "value": "openai/whisper-tiny"},
                        },
                        "pipeline_class": {"value": "AutoModelForSpeechSeq2Seq"},
                        "execution_profile_id": {"value": "whisper-tiny:direct"},
                    },
                }
            },
            "paths": [["loader"]],
        }
        catalog = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        with mock.patch.dict(os.environ, {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"}):
            requirement = graph_optional_runtime_requirement(
                graph,
                catalog_resolver=lambda: catalog,
            )
            mismatched = graph_optional_runtime_requirement(
                {
                    **graph,
                    "nodes": {
                        "loader": {
                            **graph["nodes"]["loader"],
                            "params": {
                                **graph["nodes"]["loader"]["params"],
                                "pipeline_class": {"value": "AutoModelForCTC"},
                            },
                        }
                    },
                },
                catalog_resolver=lambda: catalog,
            )

        self.assertEqual(requirement["state"], "active")
        self.assertEqual(requirement["executionProfileIds"], ["whisper-tiny:direct"])
        self.assertEqual(mismatched["state"], "unavailable")
        self.assertEqual(mismatched["reason"], "execution_profile_loader_execution_profile_mismatch")

    def test_wav2vec2_ctc_graph_uses_its_distinct_sealed_loader_identity(self):
        graph = {
            "nodes": {
                "loader": {
                    "module": "modules.HuggingFaceSpeech",
                    "action": "LoadCTCSpeechRecognitionModel",
                    "params": {
                        "model_id": {
                            "value": {"source": "hub", "value": "facebook/wav2vec2-base-960h"},
                        },
                        "pipeline_class": {"value": "AutoModelForCTC"},
                        "execution_profile_id": {"value": "wav2vec2-base-960h:ctc-direct"},
                    },
                }
            },
            "paths": [["loader"]],
        }
        catalog = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        with mock.patch.dict(os.environ, {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"}):
            requirement = graph_optional_runtime_requirement(
                graph,
                catalog_resolver=lambda: catalog,
            )

        self.assertEqual(requirement["state"], "active")
        self.assertEqual(requirement["executionProfileIds"], ["wav2vec2-base-960h:ctc-direct"])

    def test_gallery_media_nodes_require_the_exact_app_owned_codec_overlay(self):
        for action in ("EdgePreprocessor", "ClipEdgePreprocessor", "ObjectMaskPropagate"):
            graph = {
                "nodes": {
                    "media": {
                        "module": "modules.VideoConditioning",
                        "action": action,
                        "params": {},
                    }
                },
                "paths": [["media"]],
            }
            with self.subTest(action=action):
                requirement = graph_optional_runtime_requirement(
                    graph,
                    catalog_resolver=lambda: runtime_catalog(
                        profile_id=GALLERY_MEDIA_RUNTIME_PROFILE_ID,
                    ),
                )
                self.assertTrue(requirement["requiredNow"])
                self.assertEqual(requirement["state"], "missing")
                self.assertEqual(
                    requirement["profileIds"],
                    [GALLERY_MEDIA_RUNTIME_PROFILE_ID],
                )
                self.assertEqual(
                    requirement["executionProfileIds"],
                    ["video-conditioning:gallery-media"],
                )

    def test_ltx2_image_conditioning_requires_pyav_but_text_generation_does_not(self):
        def graph_for(mode):
            return {
                "nodes": {
                    "generate": {
                        "module": "modules.DiffusersVideo",
                        "action": "GenerateVideoAudio",
                        "params": {"mode": {"value": mode}},
                    }
                },
                "paths": [["generate"]],
            }

        image_requirement = graph_optional_runtime_requirement(
            graph_for("image_to_video"),
            catalog_resolver=lambda: runtime_catalog(
                profile_id=GALLERY_MEDIA_RUNTIME_PROFILE_ID,
            ),
        )
        reference_requirement = graph_optional_runtime_requirement(
            graph_for("reference_to_video"),
            catalog_resolver=lambda: runtime_catalog(
                profile_id=GALLERY_MEDIA_RUNTIME_PROFILE_ID,
            ),
        )
        text_requirement = graph_optional_runtime_requirement(
            graph_for("text_to_video"),
            catalog_resolver=mock.Mock(side_effect=AssertionError("text generation must not require PyAV")),
        )

        for requirement in (image_requirement, reference_requirement):
            self.assertTrue(requirement["requiredNow"])
            self.assertEqual(requirement["state"], "missing")
            self.assertEqual(requirement["profileIds"], [GALLERY_MEDIA_RUNTIME_PROFILE_ID])
            self.assertEqual(requirement["executionProfileIds"], ["ltx2:image-conditioning-media"])
        self.assertFalse(text_requirement["requiredNow"])
        self.assertEqual(text_requirement["state"], "base_satisfied")

    def test_gallery_media_worker_check_rejects_wrong_active_overlay(self):
        with mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ):
            requirement = loader_optional_runtime_requirement(
                "modules.VideoConditioning",
                "EdgePreprocessor",
                {},
                catalog_resolver=lambda: runtime_catalog(
                    "present_unqualified",
                    process_status="active",
                    overlay_status="active",
                    qualified=True,
                    profile_id=TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
                ),
            )
        self.assertEqual(requirement["state"], "unavailable")
        self.assertEqual(requirement["reason"], "optional_runtime_profile_unknown")

    def test_composite_gallery_overlay_satisfies_loader_and_media_checks(self):
        gallery_contract = OPTIONAL_RUNTIME_PROFILES[
            GALLERY_MEDIA_RUNTIME_PROFILE_ID
        ]
        main_contract = OPTIONAL_RUNTIME_PROFILES[
            TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID
        ]
        catalog = {
            "schemaVersion": 1,
            "profiles": [
                {
                    **contract.to_spec_dict(),
                    "specDigest": contract.spec_digest,
                    "status": "present_unqualified",
                    "overlayStatus": "active",
                    "contractState": "qualified",
                    "cutoverReady": True,
                    "installActionAvailable": True,
                    "activationAvailable": True,
                }
                for contract in (main_contract, gallery_contract)
            ],
            "overlay": {"processLoadStatus": "active"},
        }
        graph = qwen_loader_graph()
        graph["nodes"]["media"] = {
            "module": "modules.VideoConditioning",
            "action": "EdgePreprocessor",
            "params": {},
        }
        graph["paths"] = [["loader", "media"]]
        with mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ):
            requirement = graph_optional_runtime_requirement(
                graph,
                catalog_resolver=lambda: catalog,
            )
        self.assertEqual(requirement["state"], "active")
        self.assertEqual(
            requirement["profileIds"],
            [
                TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
                GALLERY_MEDIA_RUNTIME_PROFILE_ID,
            ],
        )

    def test_malformed_or_missing_path_references_do_not_authorize_loaders(self):
        graph = loader_graph()
        graph["paths"] = [["missing", None, {}], "not-a-path"]
        catalog = mock.Mock(side_effect=AssertionError("unresolved paths must not scan"))
        with overlay_delivery():
            requirement = graph_optional_runtime_requirement(
                graph,
                catalog_resolver=catalog,
            )
        self.assertFalse(requirement["requiredNow"])
        self.assertEqual(requirement["state"], "base_satisfied")
        catalog.assert_not_called()

    def test_required_overlay_status_matrix_and_active_qualification(self):
        cases = (
            ("missing", "base", "missing", False, "missing"),
            ("wrong_version", "base", "missing", False, "wrong_version"),
            (
                "present_unqualified",
                "base",
                "missing",
                False,
                "present_unqualified",
            ),
            ("missing", "base", "staged", False, "staged"),
            ("missing", "busy_recovery_only", "missing", False, "busy_recovery_only"),
            ("missing", "repair_required", "missing", False, "repair_required"),
            ("missing", "restart_required", "missing", False, "restart_required"),
            ("present_unqualified", "active", "active", True, "active"),
        )
        with overlay_delivery() as profile:
            for package, process, overlay, qualified, expected in cases:
                with self.subTest(expected=expected), mock.patch.dict(
                    os.environ,
                    {"MODIFF_RUNTIME_OVERLAY_STATUS": process},
                ):
                    requirement = optional_runtime_requirement_for_profiles(
                        (profile,),
                        catalog_resolver=lambda: runtime_catalog(
                            package,
                            process_status=process,
                            overlay_status=overlay,
                            qualified=qualified,
                        ),
                    )
                    self.assertEqual(requirement["state"], expected)
                    self.assertEqual(requirement["requiredNow"], True)

    def test_linux_graph_requires_exact_main_profile_and_digest(self):
        active_main = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        active_old = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
            profile_id=TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
        )
        with mock.patch(
            "modiff.diffusers_profiles.optional_runtime_target",
            return_value=("linux", "x86_64"),
        ), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ):
            ready = graph_optional_runtime_requirement(
                qwen_loader_graph(),
                catalog_resolver=lambda: active_main,
            )
            stale = graph_optional_runtime_requirement(
                qwen_loader_graph(),
                catalog_resolver=lambda: active_old,
            )
            forged = graph_optional_runtime_requirement(
                qwen_loader_graph(),
                catalog_resolver=lambda: {
                    **active_main,
                    "profiles": [
                        {
                            **active_main["profiles"][0],
                            "specDigest": OPTIONAL_RUNTIME_PROFILES[
                                TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID
                            ].spec_digest,
                        }
                    ],
                },
            )

        self.assertEqual(ready["state"], "active")
        self.assertEqual(
            ready["profileIds"],
            [TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID],
        )
        self.assertEqual(
            ready["executionProfileIds"],
            ["qwen-image:t2i-direct"],
        )
        self.assertEqual(stale["state"], "unavailable")
        self.assertEqual(stale["reason"], "optional_runtime_profile_unknown")
        self.assertEqual(forged["state"], "unavailable")
        self.assertEqual(
            forged["reason"],
            "optional_runtime_profile_digest_mismatch",
        )

    def test_fake_active_catalog_cannot_override_base_worker_status(self):
        with overlay_delivery() as profile, mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "base"},
        ):
            requirement = optional_runtime_requirement_for_profiles(
                (profile,),
                catalog_resolver=lambda: runtime_catalog(
                    "present_unqualified",
                    process_status="active",
                    overlay_status="active",
                    qualified=True,
                ),
            )
        self.assertEqual(requirement["state"], "unavailable")
        self.assertEqual(requirement["reason"], "optional_runtime_process_status_mismatch")

    def test_unknown_profile_and_malformed_catalogs_fail_closed(self):
        with overlay_delivery() as profile:
            unknown = replace(profile, optional_runtime_profiles=("unknown-runtime",))
            requirement = optional_runtime_requirement_for_profiles(
                (unknown,),
                catalog_resolver=lambda: runtime_catalog(),
            )
            self.assertEqual(requirement["state"], "unavailable")
            self.assertEqual(requirement["reason"], "optional_runtime_profile_unknown")

            valid = runtime_catalog()
            active_looking = {
                "id": OPTIONAL_PROFILE_ID,
                "schemaVersion": 1,
                "overlayStatus": "active",
                "contractState": "qualified",
                "cutoverReady": True,
            }
            malformed_catalogs = [
                {**valid, "schemaVersion": 2},
                {key: value for key, value in valid.items() if key != "schemaVersion"},
                {**valid, "profiles": [*valid["profiles"], valid["profiles"][0]]},
                {**valid, "profiles": [active_looking]},
                {
                    **valid,
                    "profiles": [
                        {
                            **valid["profiles"][0],
                            "schemaVersion": 2,
                        }
                    ],
                },
                {
                    **valid,
                    "profiles": [
                        {
                            **valid["profiles"][0],
                            "cutoverReady": 1,
                        }
                    ],
                },
            ]
            overflow_profiles = []
            for index in range(33):
                item = dict(valid["profiles"][0])
                item["id"] = f"fixture-runtime-{index}"
                overflow_profiles.append(item)
            malformed_catalogs.append({**valid, "profiles": overflow_profiles})

            for catalog in malformed_catalogs:
                with self.subTest(catalog=list(catalog)):
                    result = optional_runtime_requirement_for_profiles(
                        (profile,),
                        catalog_resolver=lambda catalog=catalog: catalog,
                    )
                    self.assertEqual(result["state"], "unavailable")

    def test_unexpected_catalog_assertion_propagates(self):
        with overlay_delivery() as profile:
            with self.assertRaisesRegex(AssertionError, "purity sentinel"):
                optional_runtime_requirement_for_profiles(
                    (profile,),
                    catalog_resolver=mock.Mock(
                        side_effect=AssertionError("purity sentinel")
                    ),
                )


class OptionalRuntimeExecutionServerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        isolate_linux_runtime_fixture(self)
        self.temporary = tempfile.TemporaryDirectory()
        self.environment = mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "base"},
        )
        self.environment.start()
        self.server = WebServer(
            modules={},
            work_dir=self.temporary.name,
            data_dir=self.temporary.name,
        )

    def tearDown(self):
        self.environment.stop()
        self.temporary.cleanup()

    async def _graph_response(self, graph=None):
        with (
            mock.patch.object(
                self.server,
                "_auto_resource_runtime_block",
                return_value=None,
            ),
            mock.patch.object(
                self.server,
                "queue_task",
                new=mock.AsyncMock(return_value="task-fixture"),
            ) as queue,
            mock.patch.object(
                self.server,
                "_studio_preview_slots_for_task",
                return_value={"previewSlots": [], "revision": 0},
            ),
        ):
            response = await self.server.graph(JsonRequest(graph or loader_graph()))
        return response, queue

    async def test_current_base_graph_survives_every_persistent_overlay_status(self):
        catalog = mock.Mock(side_effect=AssertionError("base graph must not scan catalog"))
        with base_delivery(), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            catalog,
        ):
            for status in (
                "busy_recovery_only",
                "repair_required",
                "restart_required",
            ):
                with self.subTest(layer="handler", status=status), mock.patch.dict(
                    os.environ,
                    {"MODIFF_RUNTIME_OVERLAY_STATUS": status},
                ):
                    response, queue = await self._graph_response()
                    self.assertEqual(response.status, 200)
                    queue.assert_awaited_once()

                with self.subTest(layer="queue", status=status), mock.patch.dict(
                    os.environ,
                    {"MODIFF_RUNTIME_OVERLAY_STATUS": status},
                ):
                    task_id = await self.server.queue_task(
                        self.server.execute_graph,
                        (loader_graph(),),
                        None,
                        "sid",
                        name="Graph execution",
                    )
                    self.assertIn(task_id, self.server.queued_tasks)
                    self.server.queued_tasks.clear()
                    self.server.task_graphs.clear()
                    while not self.server.main_queue.empty():
                        self.server.main_queue.get_nowait()

                with self.subTest(layer="middleware", status=status), mock.patch.dict(
                    os.environ,
                    {"MODIFF_RUNTIME_OVERLAY_STATUS": status},
                ):
                    with (
                        mock.patch.object(
                            self.server,
                            "_auto_resource_runtime_block",
                            return_value=None,
                        ),
                        mock.patch.object(
                            self.server,
                            "queue_task",
                            new=mock.AsyncMock(return_value="task-fixture"),
                        ),
                        mock.patch.object(
                            self.server,
                            "_studio_preview_slots_for_task",
                            return_value={"previewSlots": [], "revision": 0},
                        ),
                    ):
                        response = await self.server._mutation_origin_middleware(
                            JsonRequest(loader_graph()),
                            self.server.graph,
                        )
                    self.assertEqual(response.status, 200)
                    self.assertEqual(self.server._active_nonruntime_mutations, 0)
        catalog.assert_not_called()

    async def test_persistent_overlay_status_is_neutral_for_base_mutation_paths(self):
        catalog = mock.Mock(
            side_effect=AssertionError("unrelated mutations must not scan catalog")
        )
        with base_delivery(), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            catalog,
        ):
            for status in (
                "busy_recovery_only",
                "repair_required",
                "restart_required",
            ):
                for method, path in (
                    ("POST", "/file"),
                    ("PUT", "/workflows/workflow-fixture"),
                    ("POST", "/hf_download"),
                ):
                    with self.subTest(status=status, method=method, path=path), mock.patch.dict(
                        os.environ,
                        {"MODIFF_RUNTIME_OVERLAY_STATUS": status},
                    ):
                        request = JsonRequest({}, path=path)
                        request.method = method
                        handler = mock.AsyncMock(
                            return_value=server_module.web.json_response(
                                {"error": False}
                            )
                        )
                        response = await self.server._mutation_origin_middleware(
                            request,
                            handler,
                        )
                        self.assertEqual(response.status, 200)
                        handler.assert_awaited_once_with(request)
                        self.assertEqual(self.server._active_nonruntime_mutations, 0)

            self.server._runtime_mutation_gate = {
                "token": "runtime-gate-fixture",
                "kind": "test",
                "identifier": "test",
            }
            blocked_handler = mock.AsyncMock(
                side_effect=AssertionError("live gate must remain global")
            )
            response = await self.server._mutation_origin_middleware(
                JsonRequest({}, path="/file"),
                blocked_handler,
            )
            self.server._runtime_mutation_gate = None
            self.assertEqual(response.status, 409)
            self.assertEqual(
                response_json(response)["error_code"],
                "runtime_mutation_busy",
            )
            blocked_handler.assert_not_awaited()
        catalog.assert_not_called()

    async def test_persistent_overlay_status_is_neutral_for_unrelated_queued_work(self):
        catalog = mock.Mock(
            side_effect=AssertionError("unrelated queue work must not scan catalog")
        )
        with mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            catalog,
        ):
            for status in (
                "busy_recovery_only",
                "repair_required",
                "restart_required",
            ):
                with self.subTest(status=status), mock.patch.dict(
                    os.environ,
                    {"MODIFF_RUNTIME_OVERLAY_STATUS": status},
                ):
                    task_id = await self.server.queue_task(
                        mock.Mock(),
                        (),
                        None,
                        "sid-fixture",
                        name="Hugging Face search",
                    )
                    self.assertIn(task_id, self.server.queued_tasks)
                    self.server.queued_tasks.clear()
                    while not self.server.main_queue.empty():
                        self.server.main_queue.get_nowait()
        catalog.assert_not_called()

    async def test_live_mutation_gate_blocks_before_optional_catalog_scan(self):
        self.server._runtime_mutation_gate = {
            "token": "runtime-gate-fixture",
            "kind": "test",
            "identifier": "test",
        }
        catalog = mock.Mock(side_effect=AssertionError("catalog must not be scanned"))
        with overlay_delivery(), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            catalog,
        ):
            response = await self.server.graph(JsonRequest(loader_graph()))
        self.assertEqual(response.status, 409)
        self.assertEqual(response_json(response)["error_code"], "runtime_mutation_busy")
        catalog.assert_not_called()

    async def test_required_overlay_graph_returns_bounded_blocker_for_all_states(self):
        cases = (
            ("missing", "base", "missing", "missing"),
            ("wrong_version", "base", "missing", "wrong_version"),
            (
                "present_unqualified",
                "base",
                "missing",
                "present_unqualified",
            ),
            ("missing", "busy_recovery_only", "missing", "busy_recovery_only"),
            ("missing", "repair_required", "missing", "repair_required"),
            ("missing", "restart_required", "missing", "restart_required"),
        )
        installers = (
            mock.patch.object(
                server_module,
                "install_optional_runtime",
                side_effect=AssertionError("install must not run"),
            ),
            mock.patch.object(
                server_module,
                "activate_optional_runtime_environment",
                side_effect=AssertionError("activation must not run"),
            ),
        )
        with overlay_delivery(), installers[0], installers[1]:
            for package, process, overlay, expected in cases:
                with self.subTest(expected=expected), mock.patch.dict(
                    os.environ,
                    {"MODIFF_RUNTIME_OVERLAY_STATUS": process},
                ), mock.patch(
                    "modiff.optional_runtime_execution.public_optional_runtime_catalog",
                    return_value=runtime_catalog(
                        package,
                        process_status=process,
                        overlay_status=overlay,
                    ),
                ):
                    response, queue = await self._graph_response(
                        loader_graph(
                            runtime_hints={
                                "modelType": "UnrelatedSpoofPipeline",
                                "mode": "text_to_video",
                            }
                        )
                    )
                    body = response_json(response)
                    self.assertEqual(response.status, 409)
                    self.assertEqual(body["error_code"], f"optional_runtime_{expected}")
                    self.assertEqual(
                        set(body["optionalRuntimeRequirement"]),
                        {
                            "schemaVersion",
                            "delivery",
                            "requiredNow",
                            "profileIds",
                            "executionProfileIds",
                            "state",
                            "reason",
                        },
                    )
                    self.assertEqual(
                        body["optionalRuntimeRequirement"]["executionProfileIds"],
                        [EXECUTION_PROFILE_ID],
                    )
                    queue.assert_not_awaited()

    async def test_worker_rechecks_admission_to_execution_state_change_before_import(self):
        active = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        missing = runtime_catalog(
            "missing",
            process_status="active",
            overlay_status="missing",
        )
        resolver = mock.Mock(side_effect=[active, missing])
        with overlay_delivery(), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            resolver,
        ):
            response, queue = await self._graph_response()
            self.assertEqual(response.status, 200)
            queue.assert_awaited_once()
            capture = mock.Mock(side_effect=AssertionError("process capture must not run"))
            with mock.patch.object(
                self.server,
                "_capture_execution_process_state",
                capture,
            ):
                with self.assertRaises(OptionalRuntimeExecutionBlocked):
                    self.server.execute_graph(loader_graph())
            capture.assert_not_called()

    async def test_linux_qwen_graph_endpoint_accepts_main_and_rejects_old_profile(self):
        active_main = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        active_old = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
            profile_id=TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
        )
        with mock.patch(
            "modiff.diffusers_profiles.optional_runtime_target",
            return_value=("linux", "x86_64"),
        ), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            return_value=active_main,
        ):
            ready, ready_queue = await self._graph_response(qwen_loader_graph())
        self.assertEqual(ready.status, 200)
        ready_queue.assert_awaited_once()

        with mock.patch(
            "modiff.diffusers_profiles.optional_runtime_target",
            return_value=("linux", "x86_64"),
        ), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            return_value=active_old,
        ):
            stale, stale_queue = await self._graph_response(qwen_loader_graph())
        self.assertEqual(stale.status, 409)
        stale_queue.assert_not_awaited()
        stale_body = response_json(stale)
        self.assertEqual(
            stale_body["optionalRuntimeRequirement"]["executionProfileIds"],
            ["qwen-image:t2i-direct"],
        )

    def test_loader_boundary_blocks_before_module_import(self):
        self.server.modules = {
            "modules.DiffusersImage": {
                "LoadPipeline": {"params": {}},
            }
        }
        node = loader_graph()["nodes"]["loader"]
        importer = mock.Mock(side_effect=AssertionError("loader module must not import"))
        with overlay_delivery(), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            return_value=runtime_catalog("missing"),
        ), mock.patch.object(server_module, "import_module", importer):
            with self.assertRaises(OptionalRuntimeExecutionBlocked):
                self.server.execute_node("loader", node, "sid", quiet=True)
        importer.assert_not_called()

    def test_worker_optional_runtime_error_projection_is_strictly_redacted(self):
        requirement = {
            "schemaVersion": 1,
            "delivery": "optional_overlay",
            "requiredNow": True,
            "profileIds": [OPTIONAL_PROFILE_ID],
            "executionProfileIds": [EXECUTION_PROFILE_ID],
            "state": "missing",
            "reason": "optional_runtime_missing",
        }
        error = OptionalRuntimeExecutionBlocked(requirement)
        payload = self.server._exception_payload(
            error,
            task_id="task-fixture",
            sid=r"C:\private\sid-token",
            node_id="loader",
            node_name="modules.DiffusersImage.LoadPipeline",
            traceback_text=r"C:\private\source.py secret-token",
        )
        self.assertEqual(
            set(payload),
            {
                "error",
                "category",
                "error_code",
                "message",
                "recovery_hint",
                "optionalRuntimeRequirement",
                "task_id",
                "node",
                "node_name",
            },
        )
        serialized = json.dumps(payload)
        self.assertNotIn("private", serialized)
        self.assertNotIn("secret-token", serialized)
        for forbidden in (
            "traceback",
            "exception_type",
            "runtime_hints",
            "loader_diagnostics",
            "gpu_processes",
        ):
            self.assertNotIn(forbidden, payload)

        canary = "C:\\private\\secret-token\\" + ("x" * 4096)
        adversarial = self.server._exception_payload(
            error,
            task_id=canary,
            sid=canary,
            node_id=canary,
            node_name=canary,
            traceback_text=canary,
        )
        self.assertEqual(
            set(adversarial),
            {
                "error",
                "category",
                "error_code",
                "message",
                "recovery_hint",
                "optionalRuntimeRequirement",
            },
        )
        serialized = json.dumps(adversarial)
        self.assertNotIn("private", serialized)
        self.assertNotIn("secret-token", serialized)
        self.assertLess(len(serialized), 4096)

    async def test_worker_terminal_optional_blocker_omits_cleanup_error_text(self):
        requirement = {
            "schemaVersion": 1,
            "delivery": "optional_overlay",
            "requiredNow": True,
            "profileIds": [OPTIONAL_PROFILE_ID],
            "executionProfileIds": [EXECUTION_PROFILE_ID],
            "state": "missing",
            "reason": "optional_runtime_missing",
        }
        cleanup_canary = r"C:\private\cleanup-secret-token"
        cleanup = mock.Mock(
            return_value={
                "released": {"nodes": 0},
                "allocatorTrimmed": False,
                "errors": [cleanup_canary],
            }
        )
        messages = []

        def blocked_task():
            raise OptionalRuntimeExecutionBlocked(requirement)

        self.server.loop = asyncio.get_running_loop()
        with (
            mock.patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                cleanup,
            ),
            mock.patch.object(self.server, "queue_message", side_effect=messages.append),
            mock.patch.object(
                self.server,
                "_persist_supervisor_queue_state",
            ),
        ):
            await self.server.queue_task(
                blocked_task,
                (),
                None,
                "sid-fixture",
                name="Field action",
            )
            worker = asyncio.create_task(self.server._main_worker())
            await asyncio.wait_for(self.server.main_queue.join(), timeout=3)
            self.server._shutdown_event.set()
            await asyncio.wait_for(worker, timeout=3)

        cleanup.assert_called_once_with()
        failure = next(
            message for message in messages if message.get("type") == "task_failed"
        )
        self.assertEqual(failure["category"], "optional_runtime")
        self.assertNotIn("runtimeCleanup", failure)
        serialized = json.dumps(failure)
        self.assertNotIn("cleanup-secret-token", serialized)
        self.assertNotIn("C:\\private", serialized)

    async def test_model_capabilities_enrich_nested_active_state_with_one_catalog_snapshot(self):
        from modules import MODULE_MAP
        # Conditional authoring requires genuine registered loader/adapter schemas,
        # even when this fixture isolates optional-runtime observations.
        registry = {module: {action: MODULE_MAP[module][action]} for module, action in (
            ("modules.ModularDiffusers", "ModelsLoader"), ("modules.DiffusersImage", "LoadPipeline"),
            ("modules.DiffusersAudio", "LoadAdapter"),
        )}
        self.server.modules = registry
        active = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        catalog = mock.Mock(return_value=active)
        with overlay_delivery(), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch.object(
            server_module,
            "public_optional_runtime_catalog",
            catalog,
        ), mock.patch.object(
            server_module,
            "validate_studio_execution_specs",
            return_value=[],
        ):
            response = await self.server.model_capabilities(
                type("Request", (), {"query": {}})()
            )
        body = response_json(response)
        capability = next(
            item
            for item in body["capabilities"]
            if item["modelType"] == "ZImageModularPipeline"
        )
        nested = next(
            item
            for item in capability["executionProfiles"]
            if item["id"] == EXECUTION_PROFILE_ID
        )
        self.assertEqual(nested["optionalRuntimeRequirement"]["state"], "active")
        self.assertEqual(capability["optionalRuntimeRequirement"]["state"], "active")
        root_profile = next(
            item
            for item in body["diffusersExecutionProfiles"]
            if item["id"] == EXECUTION_PROFILE_ID
        )
        self.assertEqual(root_profile["optionalRuntimeRequirement"]["state"], "active")
        catalog.assert_called_once_with()

    async def test_listgraphs_missing_optional_directory_is_an_empty_library(self):
        graph_dir = Path(self.temporary.name) / "graphs"
        self.assertFalse(graph_dir.exists())
        with mock.patch.object(server_module, "public_optional_runtime_catalog") as catalog:
            missing = await self.server.listgraphs(object())
            graph_dir.mkdir()
            empty = await self.server.listgraphs(object())
        self.assertEqual(missing.status, 200)
        self.assertEqual(response_json(missing), [])
        self.assertEqual(response_json(empty), response_json(missing))
        catalog.assert_not_called()

    async def test_listgraphs_does_not_hide_unreadable_optional_directory(self):
        with mock.patch.object(Path, "stat", side_effect=PermissionError("unreadable graphs")):
            with self.assertRaises(PermissionError):
                await self.server.listgraphs(object())

    async def test_listgraphs_snapshots_catalog_once_and_keeps_no_contract_shape_valid(self):
        data_dir = Path(self.temporary.name)
        graph_dir = data_dir / "graphs" / "studio"
        graph_dir.mkdir(parents=True, exist_ok=True)
        workflows = []
        for index in range(3):
            filename = f"sample-{index}.json"
            (graph_dir / filename).write_text("{}", encoding="utf-8")
            workflows.append(
                {
                    "graphPath": f"studio/{filename}",
                    "modelType": "ZImageModularPipeline",
                    "mode": "text_to_image",
                }
            )
        (graph_dir / "unmanifested.json").write_text("{}", encoding="utf-8")
        (data_dir / "workflow-library-manifest.json").write_text(
            json.dumps({"workflows": workflows}),
            encoding="utf-8",
        )
        active = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        catalog = mock.Mock(return_value=active)
        with overlay_delivery(), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch.object(
            server_module,
            "public_optional_runtime_catalog",
            catalog,
        ):
            response = await self.server.listgraphs(object())
        files = []
        pending = list(response_json(response))
        while pending:
            item = pending.pop()
            if item["isDir"]:
                pending.extend(item["children"])
            else:
                files.append(item)
        manifested = [item for item in files if item["name"].startswith("sample-")]
        self.assertEqual(
            {item["optionalRuntimeRequirement"]["state"] for item in manifested},
            {"active"},
        )
        no_contract = next(item for item in files if item["name"] == "unmanifested")
        self.assertEqual(no_contract["optionalRuntimeRequirement"]["profileIds"], [])
        self.assertEqual(
            no_contract["optionalRuntimeRequirement"]["executionProfileIds"],
            [],
        )
        self.assertFalse(no_contract["optionalRuntimeRequirement"]["requiredNow"])
        catalog.assert_called_once_with()


class FieldActionOptionalRuntimeTests(unittest.IsolatedAsyncioTestCase):
    class FakeNode:
        module_name = "modules.DiffusersImage"
        class_name = "LoadPipeline"

        def __init__(self):
            self.calls = []
            self._sid = None

        def refresh(self, values, ref):
            self.calls.append((values, ref))

    def setUp(self):
        isolate_linux_runtime_fixture(self)
        self.temporary = tempfile.TemporaryDirectory()
        self.environment = mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "base"},
        )
        self.environment.start()
        modules = {
            "modules.DiffusersImage": {
                "LoadPipeline": {
                    "params": {
                        "trigger": {"onChange": "refresh"},
                    }
                }
            }
        }
        self.server = WebServer(
            modules=modules,
            work_dir=self.temporary.name,
            data_dir=self.temporary.name,
        )
        self.node = self.FakeNode()
        self.server.node_cache["loader"] = self.node

    def tearDown(self):
        self.environment.stop()
        self.temporary.cleanup()

    def request(self, *, queue=False):
        return JsonRequest(
            {
                "node": "loader",
                "sid": "sid",
                "fn": "refresh",
                "fieldKey": "trigger",
                "queue": queue,
                "module": "modules.DiffusersImage",
                "action": "LoadPipeline",
                "values": {
                    "pipeline_class": "ZImagePipeline",
                    "model_id": {
                        "source": "hub",
                        "value": "Tongyi-MAI/Z-Image-Turbo",
                    },
                },
            },
            path="/fields/action",
        )

    def qwen_request(self):
        request = self.request()
        request.body["values"]["pipeline_class"] = "QwenImagePipeline"
        request.body["values"]["model_id"]["value"] = "Qwen/Qwen-Image-2512"
        return request

    async def test_base_direct_and_queued_field_actions_survive_persistent_states(self):
        catalog = mock.Mock(side_effect=AssertionError("base action must not scan catalog"))
        with base_delivery(), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            catalog,
        ):
            for status in (
                "busy_recovery_only",
                "repair_required",
                "restart_required",
            ):
                for queued in (False, True):
                    with self.subTest(status=status, queued=queued), mock.patch.dict(
                        os.environ,
                        {"MODIFF_RUNTIME_OVERLAY_STATUS": status},
                    ):
                        response = await self.server._mutation_origin_middleware(
                            self.request(queue=queued),
                            self.server.field_action,
                        )
                        self.assertEqual(response.status, 200)
                        if queued:
                            task_id = response_json(response)["task_id"]
                            task = self.server.queued_tasks[task_id]
                            task["task"](*task["args"])
                            self.server.queued_tasks.clear()
                            while not self.server.main_queue.empty():
                                self.server.main_queue.get_nowait()
        self.assertEqual(len(self.node.calls), 6)
        catalog.assert_not_called()

    async def test_overlay_field_action_blocks_before_import_or_callback(self):
        self.server.node_cache.clear()
        importer = mock.Mock(side_effect=AssertionError("module import must not run"))
        with overlay_delivery(), mock.patch.object(
            server_module,
            "import_module",
            importer,
        ), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            return_value=runtime_catalog("missing"),
        ):
            response = await self.server.field_action(self.request())
        self.assertEqual(response.status, 409)
        self.assertEqual(response_json(response)["error_code"], "optional_runtime_missing")
        importer.assert_not_called()

    async def test_linux_field_action_accepts_exact_main_and_rejects_old_profile(self):
        active_main = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        active_old = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
            profile_id=TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
        )
        with mock.patch(
            "modiff.diffusers_profiles.optional_runtime_target",
            return_value=("linux", "x86_64"),
        ), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            return_value=active_main,
        ):
            ready = await self.server.field_action(self.qwen_request())
        self.assertEqual(ready.status, 200)
        self.assertEqual(len(self.node.calls), 1)
        self.assertEqual(
            self.node.calls[0][0]["pipeline_class"],
            "QwenImagePipeline",
        )

        self.node.calls.clear()
        with mock.patch(
            "modiff.diffusers_profiles.optional_runtime_target",
            return_value=("linux", "x86_64"),
        ), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            return_value=active_old,
        ):
            stale = await self.server.field_action(self.qwen_request())
        self.assertEqual(stale.status, 409)
        stale_body = response_json(stale)
        self.assertEqual(stale_body["error_code"], "optional_runtime_unavailable")
        self.assertEqual(
            stale_body["optionalRuntimeRequirement"]["profileIds"],
            [TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID],
        )
        self.assertEqual(
            stale_body["optionalRuntimeRequirement"]["executionProfileIds"],
            ["qwen-image:t2i-direct"],
        )
        self.assertEqual(self.node.calls, [])

    async def test_queued_field_action_rechecks_state_before_callback(self):
        active = runtime_catalog(
            "present_unqualified",
            process_status="active",
            overlay_status="active",
            qualified=True,
        )
        missing = runtime_catalog(
            "missing",
            process_status="active",
            overlay_status="missing",
        )
        resolver = mock.Mock(side_effect=[active, missing])
        with overlay_delivery(), mock.patch.dict(
            os.environ,
            {"MODIFF_RUNTIME_OVERLAY_STATUS": "active"},
        ), mock.patch(
            "modiff.optional_runtime_execution.public_optional_runtime_catalog",
            resolver,
        ):
            response = await self.server.field_action(self.request(queue=True))
            self.assertEqual(response.status, 200)
            task_id = response_json(response)["task_id"]
            task = self.server.queued_tasks[task_id]
            with self.assertRaises(OptionalRuntimeExecutionBlocked):
                task["task"](*task["args"])
        self.assertEqual(self.node.calls, [])

    async def test_unsupervised_restart_required_releases_gate_and_preserves_base(self):
        profile = OPTIONAL_RUNTIME_PROFILES[OPTIONAL_PROFILE_ID]
        cases = (
            (
                "runtime_optional_runtime_activate",
                "activate_optional_runtime_environment",
                {
                    "environmentId": "runtime-1-deadbeef",
                    "profileId": profile.id,
                    "specDigest": profile.spec_digest,
                    "consent": True,
                },
            ),
            (
                "runtime_optional_runtime_rollback",
                "rollback_optional_runtime_environment",
                {"consent": True},
            ),
            (
                "runtime_optimization_activate",
                "activate_optimization_environment",
                {"environmentId": "runtime-1-deadbeef"},
            ),
            (
                "runtime_optimization_rollback",
                "rollback_optimization_environment",
                {},
            ),
        )
        mutation_result = {"state": {}, "restartRequired": True}
        catalog = mock.Mock(
            side_effect=AssertionError("persistent restart state must short-circuit")
        )
        with (
            base_delivery(),
            mock.patch.object(
                server_module,
                "validate_optional_runtime_activation_request",
                return_value={},
            ),
            mock.patch.object(
                server_module,
                "public_optional_runtime_catalog",
                return_value=runtime_catalog(qualified=True),
            ),
            mock.patch.object(
                self.server,
                "_schedule_optional_runtime_restart",
                return_value=False,
            ) as restart,
            mock.patch(
                "modiff.optional_runtime_execution.public_optional_runtime_catalog",
                catalog,
            ),
        ):
            for method_name, backend_name, body in cases:
                with self.subTest(handler=method_name), mock.patch.object(
                    server_module,
                    backend_name,
                    return_value=mutation_result,
                ) as backend:
                    os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "base"
                    response = await getattr(self.server, method_name)(JsonRequest(body))
                    if method_name == "runtime_optional_runtime_activate":
                        self.assertEqual(response.status, 202)
                        job_id = response_json(response)["job"]["id"]
                        for _ in range(100):
                            if self.server.optimization_jobs[job_id]["status"] not in {"queued", "running"}:
                                break
                            await asyncio.sleep(0.01)
                        self.assertEqual(self.server.optimization_jobs[job_id]["status"], "restarting")
                        self.assertEqual(self.server.optimization_jobs[job_id]["progress"]["phase"], "restart_required")
                    else:
                        self.assertEqual(response.status, 200)
                        self.assertFalse(response_json(response)["restarting"])
                    self.assertEqual(
                        os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"],
                        "restart_required",
                    )
                    self.assertIsNone(self.server._runtime_mutation_gate)
                    backend.assert_called_once()

                    field_response = await self.server.field_action(self.request())
                    self.assertEqual(field_response.status, 200)

                    with (
                        mock.patch.object(
                            self.server,
                            "_auto_resource_runtime_block",
                            return_value=None,
                        ),
                        mock.patch.object(
                            self.server,
                            "queue_task",
                            new=mock.AsyncMock(return_value="task-fixture"),
                        ),
                        mock.patch.object(
                            self.server,
                            "_studio_preview_slots_for_task",
                            return_value={"previewSlots": [], "revision": 0},
                        ),
                    ):
                        graph_response = await self.server.graph(
                            JsonRequest(loader_graph())
                        )
                    self.assertEqual(graph_response.status, 200)

                    with overlay_delivery():
                        field_block = await self.server.field_action(self.request())
                        self.assertEqual(field_block.status, 409)
                        self.assertEqual(
                            response_json(field_block)["error_code"],
                            "optional_runtime_restart_required",
                        )

                        graph_block = await self.server.graph(
                            JsonRequest(loader_graph())
                        )
                        self.assertEqual(graph_block.status, 409)
                        self.assertEqual(
                            response_json(graph_block)["error_code"],
                            "optional_runtime_restart_required",
                        )
        self.assertEqual(restart.call_count, len(cases))
        catalog.assert_not_called()


if __name__ == "__main__":
    unittest.main()
