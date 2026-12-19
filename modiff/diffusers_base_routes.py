"""Explicit stable alternatives to hash-covered source-provider recipes.

The immutable provider ID remains part of the authoring contract. Only these
exact executable profiles have an additional reviewed base-runtime route.
"""
from __future__ import annotations

from importlib import metadata

REVIEWED_BASE_DIFFUSERS_VERSION = "0.43.0"
_LOCKED_WHEEL_SHA256 = "8afb8ff1b09d693854de0412d8bdc94fc9e6e6e4efefb2386c616f64a4dc9ac6"
BASE_DIFFUSERS_ROUTES = {
    "minimax-h3:official-provider:v1": ("MiniMaxH3ModularPipeline", "huggingface-diffusers-video-d0b9b1b"),
    "minimax-h3-image:official-provider:v1": ("MiniMaxH3ImageModularPipeline", "huggingface-diffusers-h3-image-875373a"),
    "pika-h3-flex:official-provider:v1": ("PikaH3FlexModularPipeline", "huggingface-diffusers-video-d0b9b1b"),
    "flux3-klein:official-provider:v1": ("Flux3DistilledModularPipeline", "huggingface-diffusers-flux3-7ecb1e1"),
    "flux3-klein-base:official-provider:v1": ("Flux3ModularPipeline", "huggingface-diffusers-flux3-7ecb1e1"),
}


def _base_wheel_origin(direct) -> bool:
    # Index installs have no direct_url.json. Guided uv installs may report
    # the verified downloaded wheel with an empty archive receipt. Refuse
    # alternate VCS/editable installs and any contradictory digest.
    if direct is None:
        return True
    if not isinstance(direct, dict) or "vcs_info" in direct or "dir_info" in direct:
        return False
    archive = direct.get("archive_info")
    if not isinstance(archive, dict):
        return False
    hashes = archive.get("hashes", {})
    return (isinstance(hashes, dict)
            and hashes.get("sha256", _LOCKED_WHEEL_SHA256) == _LOCKED_WHEEL_SHA256
            and archive.get("hash", "sha256=" + _LOCKED_WHEEL_SHA256) == "sha256=" + _LOCKED_WHEEL_SHA256)


def reviewed_base_diffusers_available() -> bool:
    """Check the active distribution, never the base hidden under a provider."""
    from modiff.runtime_overlays import _diffusers_identity, active_diffusers_provider

    try:
        if active_diffusers_provider() is not None:
            return False
        identity = _diffusers_identity()
        return (
            identity["distribution"] == "diffusers"
            and identity["version"] == REVIEWED_BASE_DIFFUSERS_VERSION
            and identity["declaration"] == f"diffusers=={REVIEWED_BASE_DIFFUSERS_VERSION}"
            and not identity.get("evaluationRuntime")
            and _base_wheel_origin(identity.get("directUrl"))
        )
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, metadata.PackageNotFoundError):
        return False


def has_reviewed_base_route(profile) -> bool:
    """An overlay or composite profile does not acquire this permission by ID."""
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    route = BASE_DIFFUSERS_ROUTES.get(profile.id)
    return bool(
        route is not None
        and DIFFUSERS_EXECUTION_PROFILES.get(profile.id) is profile
        and profile.public
        and profile.model_type == profile.pipeline_class == route[0]
        and profile.required_diffusers_provider == route[1]
        and profile.optional_runtime_profiles == (route[1],)
    )
