"""Explicitly acquired Hub kernels, outside site-packages and never resolved at Run.

Each optional overlay binds a single kernel variant to its client wheel set.
The isolated overlay validator authenticates the Sigstore bundle. Recheck the
source-controlled inventory even when the Hub client caches a loaded module.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener

from modiff.optional_runtimes import (
    HUB_KERNEL_PROFILES,
    OPTIONAL_RUNTIME_PROFILES,
    assert_optional_runtime_distribution_compatibility,
)
from modiff.runtime_overlays import (
    InstallLease,
    OverlayCancelled,
    ensure_managed_directory,
    managed_directory_identity,
    scan_overlay_tree,
)

_PROFILE_BY_PROVIDER = {provider: profile for profile, provider in HUB_KERNEL_PROFILES.items()}


class _HubRedirects(HTTPRedirectHandler):
    """The Hub serves small files through resolve-cache and LFS via signed CDN links."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (
            target.scheme != "https"
            or target.netloc not in {
                "huggingface.co", "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co",
                "us.aws.cdn.hf.co", "eu.aws.cdn.hf.co",
            }
            or target.fragment
        ):
            raise RuntimeError("Unexpected redirect while acquiring a reviewed Hub kernel.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_inventory(root: Path, lock: dict) -> None:
    expected = {f"{lock['variant']}/{f['name']}": f for f in lock["files"]}
    for path in scan_overlay_tree(root):
        file = expected.pop(path.relative_to(root).as_posix(), None)
        if file is None or path.stat().st_size != file["bytes"]:
            raise RuntimeError("Unexpected file in the reviewed Hub kernel.")
        with path.open("rb") as stream:
            digest = hashlib.sha256(stream.read(file["bytes"] + 1)).hexdigest()
        if digest != file["sha256"]:
            raise RuntimeError("The Hub kernel no longer matches its reviewed digest.")
    if expected:
        raise RuntimeError("The reviewed Hub kernel is incomplete.")


def verify_kernel_files(environment: Path, profile_id: str) -> Path:
    """Recheck the installed variant without importing the client or any kernel."""
    profile = OPTIONAL_RUNTIME_PROFILES[profile_id]
    assert_optional_runtime_distribution_compatibility(profile)
    lock = profile.hub_kernel
    if lock is None or profile_id not in HUB_KERNEL_PROFILES:
        raise RuntimeError("A reviewed Hub kernel profile is required.")
    root = environment / "hub-kernel"
    _check_inventory(root, lock)
    return root / lock["variant"]


def stage_kernel(environment: Path, profile_id: str, lease: InstallLease) -> None:
    """Fetch only the files of the consented profile, into the private staging tree."""
    from huggingface_hub import hf_hub_url

    if profile_id not in HUB_KERNEL_PROFILES or managed_directory_identity(environment) != lease.staged_identity:
        raise RuntimeError("Invalid Hub kernel installation target.")
    lock = OPTIONAL_RUNTIME_PROFILES[profile_id].hub_kernel
    root = environment / "hub-kernel"
    root.mkdir(mode=0o700)
    opener = build_opener(ProxyHandler({}), HTTPSHandler(), _HubRedirects())
    for file in lock["files"]:
        if lease.cancel_event.is_set():
            raise OverlayCancelled("Hub kernel installation was cancelled.")
        relative = f"{lock['variant']}/{file['name']}"
        path = root / relative
        ensure_managed_directory(path.parent, managed_root=environment)
        url = hf_hub_url(
            lock["repo"], "build/" + relative, repo_type="kernel",
            revision=lock["revision"], endpoint="https://huggingface.co",
        )
        with opener.open(url, timeout=15) as response:
            body = response.read(file["bytes"] + 1)
        if len(body) != file["bytes"] or hashlib.sha256(body).hexdigest() != file["sha256"]:
            raise RuntimeError("A Hub kernel file failed its size or SHA-256 check.")
        if managed_directory_identity(environment) != lease.staged_identity:
            raise RuntimeError("Hub kernel staging directory changed.")
        ensure_managed_directory(path.parent, managed_root=environment)
        with path.open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
    verify_kernel_files(environment, profile_id)


def _active_variant(provider: str, *, check_wheels: bool) -> Path:
    from modiff import optimization_packages as packages

    environment_id = packages._HUB_KERNEL_ENVIRONMENT
    if (
        provider not in _PROFILE_BY_PROVIDER
        or not environment_id
        or os.environ.get("MODIFF_RUNTIME_OVERLAY_STATUS") != "active"
        or packages.read_state().get("activeEnvironmentId") != environment_id
    ):
        raise RuntimeError("The reviewed Hub kernel is not active on this worker.")
    inspection = packages._environment_inspection(environment_id, verify_integrity=check_wheels)
    profile_id = _PROFILE_BY_PROVIDER[provider]
    if (
        inspection.get("status") != ("ready" if check_wheels else "recorded")
        or [s["id"] for s in inspection["manifest"]["specs"]] != [profile_id]
    ):
        raise RuntimeError("The reviewed Hub kernel environment must be repaired.")
    site = inspection["sitePackages"]
    for module in ("kernels", "kernels_data"):
        spec = importlib.util.find_spec(module)
        if not spec or not spec.origin or Path(spec.origin).resolve(strict=True) != site / module / "__init__.py":
            raise RuntimeError("The Hub kernel client must come from the active reviewed overlay.")
    return verify_kernel_files(site.parent, profile_id)


def kernel_ready(provider: str) -> bool:
    """Check local activation and payload integrity without importing optional code."""
    try:
        _active_variant(provider, check_wheels=False)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return False
    return True


def load_kernel(provider: str):
    """Load a verified local module. No revision resolution, environment overrides or downloads."""
    path = _active_variant(provider, check_wheels=True)
    if not sys.dont_write_bytecode:
        raise RuntimeError("Hub kernels require the read-only optional runtime.")
    from kernels import get_local_kernel

    module = get_local_kernel(path, backend="metal" if provider == "metal_flash_hub" else "rocm")
    if Path(module.__file__).resolve(strict=True) != path / "__init__.py" or not callable(
        getattr(module, "flash_attn_func", None)
    ):
        raise RuntimeError("The reviewed Hub attention operation is unavailable.")
    return module
