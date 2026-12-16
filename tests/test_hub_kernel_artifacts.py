"""Offline regression tests for the two explicitly installed Hub kernel variants."""

import hashlib
import io
import os
import sys
import threading
import tomllib
from dataclasses import replace
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request

import pytest
from packaging.utils import parse_wheel_filename

from modiff import hub_kernel_artifacts as hub
from modiff import optimization_packages as packages
from modiff import optional_runtimes as runtimes
from modiff.runtime_overlays import InstallLease, OverlayCancelled, managed_directory_identity


METAL = runtimes.METAL_KERNELS_RUNTIME_PROFILE_ID
AITER = runtimes.AITER_KERNELS_RUNTIME_PROFILE_ID


@pytest.mark.parametrize("profile_id,target,arch,torch,triton,revision", [
    (METAL, "macos", "arm64", "2.11.0", None, "9b8cb52eb64920769795a1e40618faa018840910"),
    (AITER, "linux", "x86_64", "2.9.1+rocm7.2.0.lw.git7e1940d4", "3.5.1+rocm7.2.0.gita272dfa8",
     "8a198c597373ea2beef2b17b283ba44568f0d456"),
])
def test_kernel_profile_binds_payload_wheel_closure_and_machine(
    monkeypatch, profile_id, target, arch, torch, triton, revision,
):
    profile = runtimes.OPTIONAL_RUNTIME_PROFILES[profile_id]
    payload = profile.hub_kernel
    assert "add_weighted_adapter" in profile.to_spec_dict()["excludedQualificationSymbols"]
    assert payload["revision"] == revision
    assert {x["name"] for x in payload["files"]} >= {"__init__.py", "metadata.json", "metadata.json.sigstore"}
    assert len({x["name"] for x in payload["files"]}) == len(payload["files"])
    assert all(len(x["sha256"]) == 64 and 0 <= x["bytes"] <= 2**21 for x in payload["files"])
    assert replace(profile, hub_kernel={**payload, "revision": "f" * 40}).spec_digest != profile.spec_digest
    assert {(c.platform, c.machine) for c in profile.target_contracts if c.install_action_available} == {(target, arch)}
    assert {p.distribution for p in profile.packages if p.role == "runtime_root"} == {"kernels"}
    assert not {p.distribution for p in profile.packages} & {"torch", "huggingface-hub", "triton"}
    assert len(profile.packages) == len(profile.artifact_locks) == 22
    lock = tomllib.loads((Path(__file__).parents[1] / "uv.lock").read_text(encoding="utf-8"))
    wheels = {
        (p["name"], p["version"], w["url"], w["size"], w["hash"])
        for p in lock["package"] for w in p.get("wheels", []) if "size" in w
    }
    tags = set()
    for a in profile.artifact_locks:
        assert (a["distribution"], a["version"], a["url"], a["byteSize"], "sha256:" + a["sha256"]) in wheels
        tags.update(parse_wheel_filename(a["filename"])[3])
    monkeypatch.setattr(packages, "_platform_name", lambda: target)
    monkeypatch.setattr(packages, "_machine_name", lambda: arch)
    monkeypatch.setattr("packaging.tags.sys_tags", lambda: iter(tags))
    assert packages._artifact_install_plan(profile) == list(profile.artifact_locks)
    versions = {"torch": torch, "triton": triton}
    monkeypatch.setattr(runtimes.platform, "mac_ver", lambda: ("26.3", (), "arm64"))
    runtimes.assert_optional_runtime_distribution_compatibility(profile, version_resolver=versions.get)
    with pytest.raises(RuntimeError):
        runtimes.assert_optional_runtime_distribution_compatibility(profile, version_resolver=lambda _: "2.10.0")
    monkeypatch.setattr(runtimes.platform, "mac_ver", lambda: ("15.0", (), "arm64"))
    with pytest.raises(RuntimeError):
        runtimes.assert_optional_runtime_distribution_compatibility(
            profile, version_resolver=lambda name: torch if name == "torch" else "3.5.1",
        )
    with pytest.raises(ValueError, match="consent"):
        packages.validate_optional_runtime_install_request(profile_id, profile.spec_digest, consent=False)
    with pytest.raises(ValueError, match="specDigest"):
        packages.validate_optional_runtime_install_request(profile_id, "sha256:" + "a" * 64, consent=True)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    env = tmp_path.resolve() / "runtime-123"
    monkeypatch.setattr("modiff.runtime_overlays.MANAGED_ROOT", env.parent)
    env.mkdir()
    lease = InstallLease("test", "optional_runtime", METAL, threading.Event(),
                         staged_identity=managed_directory_identity(env))
    source = b"diagnostic fixture"
    profile = runtimes.OPTIONAL_RUNTIME_PROFILES[METAL]
    lock = {**profile.hub_kernel, "files": [
        {"name": "__init__.py", "sha256": hashlib.sha256(source).hexdigest(), "bytes": len(source)},
    ]}
    monkeypatch.setattr(hub, "OPTIONAL_RUNTIME_PROFILES", {METAL: replace(profile, hub_kernel=lock)})
    monkeypatch.setattr(hub, "assert_optional_runtime_distribution_compatibility", lambda p: None)
    def open_fixture(url, *, timeout):
        assert url == f"https://huggingface.co/kernels/{lock['repo']}/resolve/{lock['revision']}/build/{lock['variant']}/__init__.py"
        return io.BytesIO(source)
    monkeypatch.setattr(hub, "build_opener", lambda *_: SimpleNamespace(open=open_fixture))
    return env, lease, env / "hub-kernel" / lock["variant"]


def test_staging_rejects_wrong_hash(staged, monkeypatch):
    env, lease, variant = staged
    monkeypatch.setattr(hub, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: io.BytesIO(b"x" * 18)))
    with pytest.raises(RuntimeError, match="SHA-256"):
        hub.stage_kernel(env, METAL, lease)
    assert not (variant / "__init__.py").exists()


def test_staging_obeys_cancellation(staged):
    env, lease, _ = staged
    lease.cancel_event.set()
    with pytest.raises(OverlayCancelled):
        hub.stage_kernel(env, METAL, lease)


@pytest.mark.parametrize("damage", ["missing", "extra", "tampered", "hardlink"])
def test_offline_kernel_inventory_rejects_drift(staged, damage):
    env, lease, variant = staged
    hub.stage_kernel(env, METAL, lease)
    assert hub.verify_kernel_files(env, METAL) == variant
    file = variant / "__init__.py"
    if damage == "missing":
        file.unlink()
    elif damage == "extra":
        (variant / "additional.py").write_bytes(b"")
    elif damage == "hardlink":
        os.link(file, env / "other")
    else:
        file.write_bytes(b"x" * file.stat().st_size)
    with pytest.raises(RuntimeError):
        hub.verify_kernel_files(env, METAL)


def test_readiness_checks_activation_without_import_and_loads_only_local_variant(staged, monkeypatch):
    env, lease, variant = staged
    hub.stage_kernel(env, METAL, lease)
    monkeypatch.setenv("MODIFF_RUNTIME_OVERLAY_STATUS", "active")
    monkeypatch.setenv("MODIFF_OPTIMIZATION_ENVIRONMENT", env.name)
    monkeypatch.setattr(packages, "_HUB_KERNEL_ENVIRONMENT", None)
    monkeypatch.setattr(packages, "read_state", lambda: {"activeEnvironmentId": env.name})
    assert not hub.kernel_ready("metal_flash_hub")
    monkeypatch.setattr(packages, "_HUB_KERNEL_ENVIRONMENT", env.name)
    site = env / "site-packages"
    for module in ("kernels", "kernels_data"):
        (site / module).mkdir(parents=True)
        (site / module / "__init__.py").write_text("raise AssertionError('unexpected import')")
        monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.syspath_prepend(str(site))
    calls = []
    def inspect(identifier, *, verify_integrity):
        assert identifier == env.name
        calls.append(verify_integrity)
        return {
            "status": "ready" if verify_integrity else "recorded",
            "sitePackages": site,
            "manifest": {"specs": [{"id": METAL}]},
        }
    monkeypatch.setattr(packages, "_environment_inspection", inspect)
    assert hub.kernel_ready("metal_flash_hub")
    assert not hub.kernel_ready("aiter_flash_hub")
    assert "kernels" not in sys.modules
    def local(path, *, backend):
        assert path == variant and backend == "metal"
        return SimpleNamespace(__file__=str(path / "__init__.py"), flash_attn_func=lambda: True)
    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(
        __spec__=ModuleSpec("kernels", None, origin=str(site / "kernels/__init__.py")), get_local_kernel=local,
    ))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    assert hub.load_kernel("metal_flash_hub").flash_attn_func()
    assert calls == [False, False, True]
    (variant / "extra.py").write_text("pass")
    assert not hub.kernel_ready("metal_flash_hub")
    with pytest.raises(RuntimeError):
        hub.load_kernel("metal_flash_hub")


@pytest.mark.parametrize("url", [
    "http://huggingface.co/unsafe", "https://localhost/unsafe", "https://huggingface.co.attacker.invalid/",
    "https://user@huggingface.co/", "https://cas-bridge.xethub.hf.co:5555/",
])
def test_kernel_redirects_are_restricted_to_the_hub(url):
    with pytest.raises(RuntimeError, match="redirect"):
        hub._HubRedirects().redirect_request(Request("https://huggingface.co"), None, 302, "", {}, url)
