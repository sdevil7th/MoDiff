"""Stable delivery and failure boundaries. No pretrained weights required."""
from dataclasses import replace
from importlib import metadata
from pathlib import Path
import tomllib

import pytest

from modiff import diffusers_base_routes as routes
from modiff import optional_runtime_execution as execution
from modiff import runtime_overlays
from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES
from modiff.optional_runtimes import DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID


def forbidden():
    pytest.fail("A base-satisfied graph tried to resolve optional installations")


@pytest.mark.parametrize("profile_id", ["flux3-klein:official-provider:v1", "flux3-klein-base:official-provider:v1"])
@pytest.mark.parametrize("weight", ["native", "fp8r", "nvfp4"])
def test_public_setup_auto_and_execution_agree_with_the_installed_base(profile_id, weight):
    if metadata.version("diffusers") != routes.REVIEWED_BASE_DIFFUSERS_VERSION:
        pytest.skip("This is the ordinary stable distribution test.")
    profile = DIFFUSERS_EXECUTION_PROFILES[profile_id]
    values = {"model_type": profile.pipeline_class, "weight_format": weight,
              "repo_id": {"source": "hub", "value": profile.default_repo}}
    observed = profile.to_public_dict(observe_optional_runtime=True,
                                      optional_runtime_catalog_resolver=forbidden)
    assert observed["optional_runtime_delivery"] == "base"
    expected = observed["optionalRuntimeRequirement"]
    assert expected["profileIds"] == [profile.required_diffusers_provider]
    assert expected["reason"] == "reviewed_base_diffusers"
    assert expected["state"] == "base_satisfied" and expected["requiredNow"] is False
    for task in ("text_to_image", "edit_image"):
        assert execution.optional_runtime_requirement_for_execution(
            profile.model_type, task, catalog_resolver=forbidden) == expected
    for selection in (values, {**values, "execution_profile_id": profile.id}):
        requirement = execution.loader_optional_runtime_requirement(
            profile.loader_module, profile.loader_action, selection, catalog_resolver=forbidden)
        assert requirement == expected
        graph = {"nodes": {"model": {"module": profile.loader_module, "action": profile.loader_action,
                 "params": {key: {"value": value} for key, value in selection.items()}}}, "paths": [["model"]]}
        assert execution.graph_optional_runtime_requirement(graph, catalog_resolver=forbidden) == expected
        execution.assert_optional_runtime_ready(requirement)


@pytest.mark.parametrize("change", [
    {"version": "0.43.1"}, {"declaration": "diffusers>=0.43.0"},
    {"evaluationRuntime": {"version": "0.43.0"}}, {"distribution": "unreviewed"},
    {"directUrl": {"vcs_info": {}}}, {"directUrl": {"archive_info": {"hashes": {"sha256": "0" * 64}}}},
])
def test_same_symbols_or_a_newer_release_cannot_grant_execution(monkeypatch, change):
    monkeypatch.setattr(runtime_overlays, "active_diffusers_provider", lambda: None)
    monkeypatch.setattr(runtime_overlays, "_diffusers_identity", lambda: {
        "version": "0.43.0", "distribution": "diffusers", "declaration": "diffusers==0.43.0", **change})
    assert not routes.reviewed_base_diffusers_available()


def test_guided_and_indexed_installs_match_the_locked_wheel():
    lock = tomllib.loads((Path(__file__).resolve().parents[1] / "uv.lock").read_text(encoding="utf-8"))
    package, = [item for item in lock["package"] if item["name"] == "diffusers"]
    assert package["version"] == routes.REVIEWED_BASE_DIFFUSERS_VERSION
    wheel, = package["wheels"]
    assert wheel["hash"] == "sha256:" + routes._LOCKED_WHEEL_SHA256
    assert routes._base_wheel_origin(None)
    assert routes._base_wheel_origin({"archive_info": {}})
    assert routes._base_wheel_origin({"archive_info": {"hash": wheel["hash"].replace(":", "=")}})


def test_never_claim_the_underlying_base_beneath_an_active_provider(monkeypatch):
    monkeypatch.setattr(runtime_overlays, "active_diffusers_provider", lambda: {"profileId": "other-provider"})
    monkeypatch.setattr(runtime_overlays, "_diffusers_identity", forbidden)
    assert not routes.reviewed_base_diffusers_available()


def test_only_current_exact_profiles_can_resolve_to_base_and_nf4_remains_separate(monkeypatch):
    monkeypatch.delenv("MODIFF_RUNTIME_OVERLAY_STATUS", raising=False)
    monkeypatch.setattr(routes, "reviewed_base_diffusers_available", lambda: True)
    profile = DIFFUSERS_EXECUTION_PROFILES["flux3-klein:official-provider:v1"]
    assert routes.has_reviewed_base_route(profile)
    assert not routes.has_reviewed_base_route(replace(profile))
    assert not routes.has_reviewed_base_route(DIFFUSERS_EXECUTION_PROFILES["flux3-klein:modular"])
    combined = execution._NodeOptionalRuntimeProfile(
        "flux3:parent-text-encoder-nf4", (DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID,))
    mixed = execution.optional_runtime_requirement_for_profiles((profile, combined), catalog_resolver=lambda: {})
    assert mixed["profileIds"] == [DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID]
    assert mixed["executionProfileIds"] == [profile.id, combined.id]
    assert execution.optional_runtime_requirement_blocks_execution(mixed)
    monkeypatch.setenv("MODIFF_RUNTIME_OVERLAY_STATUS", "restart_required")
    assert execution.optional_runtime_requirement_for_profiles((profile,), catalog_resolver=forbidden)[
        "state"] == "restart_required"


@pytest.mark.parametrize("sizes", [[(513, 501)], [(48, 32)], [(513, 501), (271, 233)]])
def test_auto_reference_estimate_matches_the_real_processor(sizes):
    from PIL import Image
    from modiff.workflow_auto_values import reference_image_resource_witness
    if metadata.version("diffusers") != routes.REVIEWED_BASE_DIFFUSERS_VERSION:
        pytest.skip("This is the stable single-reference canvas policy.")
    from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor

    images = [Image.new("RGB", size) for size in sizes]
    processor = Flux3ImageProcessor()
    rows = reference_image_resource_witness(images)["references"]
    for row, image in zip(rows, images, strict=True):
        processed, _ = processor.preprocess(image, resize_mode="fill" if len(images) == 1 else "crop")
        assert row["processedSize"] == list(reversed(processed.shape[-2:]))


@pytest.mark.parametrize("private_id", ["minimax-h3:official-modular-workflow", "flux3-klein:modular"])
def test_retained_private_profile_cannot_bypass_rebind_at_graph_submission(monkeypatch, private_id):
    profile = DIFFUSERS_EXECUTION_PROFILES[private_id]
    values = {"model_type": profile.pipeline_class, "execution_profile_id": private_id,
              "repo_id": {"source": "hub", "value": profile.default_repo}}
    node = {"module": profile.loader_module, "action": profile.loader_action,
            "params": {key: {"value": value} for key, value in values.items()}}
    graph = {"nodes": {"model": node}, "paths": [["model"]]}
    monkeypatch.setattr(runtime_overlays, "active_diffusers_provider", lambda: {"profileId": "other-provider"})
    observed = execution.loader_optional_runtime_requirement(
        profile.loader_module, profile.loader_action, values, catalog_resolver=forbidden)
    assert observed["reason"] == "execution_profile_rebind_required"
    assert execution.optional_runtime_requirement_blocks_execution(observed)
    assert execution.graph_optional_runtime_requirement(graph, catalog_resolver=forbidden) == observed
    graph["paths"] = []
    assert not execution.graph_optional_runtime_requirement(graph, catalog_resolver=forbidden)["requiredNow"]
