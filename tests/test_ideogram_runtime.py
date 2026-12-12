"""Opt-in, source-locked Ideogram runtime. Never load weights in contract tests."""
from modiff import optional_runtimes
from modiff.runtime_source_builds import validate_source_build_contract


PROVIDER = "huggingface-diffusers-ideogram46-7db8167"


def test_ideogram_provider_build_and_direct_pipeline_are_exact():
    profile = optional_runtimes.OPTIONAL_RUNTIME_PROFILES[PROVIDER]
    assert profile.provides_diffusers
    package, = profile.packages
    assert (package.distribution, package.version) == ("diffusers", "0.44.0.dev0")
    assert package.publisher == "Hugging Face"
    assert package.project_url == "https://github.com/huggingface/diffusers"
    assert profile.satisfies_profiles == ()
    source, = profile.source_builds
    build = validate_source_build_contract(source)
    assert build["sourceArtifact"]["commit"] == "7db8167bea15e9ee2db2dc23d0436ddfa6f719a8"
    assert build["sourceArtifact"]["sha256"] == "85e275e9c491b5241d638b9035e64f4c64dc055766274bb2ed988f63ecbc67c2"
    assert build["outputWheel"]["sha256"] == "e0088cd7febaceed36f4aec2ebcf061a476119f3d4c874193b9543c188709af0"
    assert build["buildDependencies"] == []
    assert profile.pipeline_adapter_symbols == ("Ideogram46Pipeline",)
    assert {"prompt", "reference_images", "height", "width", "num_inference_steps", "snapback"} <= set(
        dict(profile.pipeline_adapter_methods)["__call__"]
    )


def test_only_observed_installer_targets_are_available():
    profile = optional_runtimes.OPTIONAL_RUNTIME_PROFILES[PROVIDER]
    observed = {("linux", "x86_64"), ("windows", "x86_64"), ("macos", "arm64")}
    assert {(target.platform, target.machine) for target in profile.target_contracts
            if target.activation_available} == observed
    for target in profile.target_contracts:
        assert target.install_action_available == target.cutover_ready == target.activation_available
        assert (target.contract_state == "qualified") == target.activation_available


def test_ideogram_expert_routes_require_the_exact_active_provider(monkeypatch, tmp_path):
    from modiff import diffusers_evaluation_runtime as evaluation, runtime_overlays as overlays
    from modiff.expert_templates import expert_templates

    monkeypatch.delenv(evaluation.PROFILE_ENV, raising=False)
    monkeypatch.delenv(evaluation.WHEEL_ENV, raising=False)
    monkeypatch.setattr(optional_runtimes, "optional_runtime_target", lambda **_: ("macos", "arm64"))
    monkeypatch.setenv("MODIFF_RUNTIME_OVERLAY_STATUS", "active")
    monkeypatch.setattr(overlays, "_VERIFIED_DIFFUSERS_PROVIDER", None)
    assert not evaluation.selected_diffusers_evaluation_authoring_profile_ids()
    assert not expert_templates(tmp_path)
    profile = optional_runtimes.OPTIONAL_RUNTIME_PROFILES[PROVIDER]
    identity = dict(profileId=PROVIDER, specDigest=profile.spec_digest,
                    distribution="diffusers", version=profile.packages[0].version)
    monkeypatch.setattr(overlays, "_VERIFIED_DIFFUSERS_PROVIDER", {"declaration": identity})
    monkeypatch.setattr(overlays, "active_diffusers_provider", lambda: identity)
    monkeypatch.setattr(overlays, "base_diffusers_identity", lambda: {"version": "0.43.0"})
    assert evaluation.selected_diffusers_evaluation_authoring_profile_ids() == ("ideogram-46-dev:direct",)
    assert len(expert_templates(tmp_path)) == 2
    monkeypatch.setattr(optional_runtimes, "optional_runtime_target", lambda **_: ("linux", "arm64"))
    assert not expert_templates(tmp_path)
    monkeypatch.setattr(optional_runtimes, "optional_runtime_target", lambda **_: ("windows", "x86_64"))
    assert len(expert_templates(tmp_path)) == 2
    identity["profileId"] = optional_runtimes.DIFFUSERS_H3_IMAGE_RUNTIME_PROFILE_ID
    assert not expert_templates(tmp_path)
    identity["profileId"] = PROVIDER
    identity["specDigest"] = "unreviewed"
    assert not expert_templates(tmp_path)
    identity["specDigest"] = profile.spec_digest
    monkeypatch.setattr(overlays, "base_diffusers_identity", lambda: None)
    assert not evaluation.selected_diffusers_evaluation_authoring_profile_ids()
