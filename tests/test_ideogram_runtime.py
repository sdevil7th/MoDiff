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
