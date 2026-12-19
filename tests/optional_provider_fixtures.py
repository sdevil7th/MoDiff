"""Run adapter audits on the exact base release and on the reviewed source build."""

from importlib import metadata

import pytest


def require_diffusers_provider_version(profile_id):
    from modiff.optional_runtimes import OPTIONAL_RUNTIME_PROFILES, DIFFUSERS_FLUX3_RUNTIME_PROFILE_ID

    profile = OPTIONAL_RUNTIME_PROFILES[profile_id]
    (package,) = [item for item in profile.packages if item.distribution == "diffusers"]
    actual = metadata.version("diffusers")
    from modiff.diffusers_base_routes import REVIEWED_BASE_DIFFUSERS_VERSION
    if profile_id == DIFFUSERS_FLUX3_RUNTIME_PROFILE_ID and actual == REVIEWED_BASE_DIFFUSERS_VERSION:
        return
    if actual != package.version:
        pytest.skip(
            f"Provider-bound source audit requires {profile_id} / Diffusers {package.version}; "
            f"installed stable {actual} is a separate runtime binding."
        )


def h3_api_runtime(*, image=False):
    """Exercise SDK methods on the base release or the exact active source build.

    This is for offline API probes only. It does not change loader admission.
    """
    from modiff.diffusers_base_routes import REVIEWED_BASE_DIFFUSERS_VERSION
    from modiff.optional_runtimes import DIFFUSERS_H3_IMAGE_RUNTIME_PROFILE_ID, DIFFUSERS_VIDEO_RUNTIME_PROFILE_ID
    from modiff.runtime_overlays import active_diffusers_provider

    expected = DIFFUSERS_H3_IMAGE_RUNTIME_PROFILE_ID if image else DIFFUSERS_VIDEO_RUNTIME_PROFILE_ID
    provider = active_diffusers_provider()
    if provider is None and metadata.version("diffusers") == REVIEWED_BASE_DIFFUSERS_VERSION:
        return "base"
    if provider and provider.get("profileId") == expected:
        return "provider"
    pytest.skip(f"Requires the reviewed stable SDK or {expected}")
