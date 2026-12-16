"""The optional CUDA compiler must be explicit, sealed and executable."""

import importlib.metadata
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from modiff import optimization_packages as packages
from modiff import optional_runtimes as runtimes
from modiff import runtime_compilation as compilation


PROFILE = runtimes.OPTIONAL_RUNTIME_PROFILES[runtimes.WINDOWS_TRITON_RUNTIME_PROFILE_ID]


def _resolver(versions):
    def resolve(name):
        if name not in versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return versions[name]

    return resolve


def test_windows_compiler_keeps_torch_in_base_and_pins_the_exact_wheel():
    assert [package.requirement for package in PROFILE.packages] == ["triton-windows==3.6.0.post26"]
    assert PROFILE.packages[0].import_name == "triton"
    assert {package.distribution: package.specifier for package in PROFILE.base_packages} == {
        "packaging": ">=20.0", "torch": "==2.11.0+cu128",
    }
    wheel, = PROFILE.artifact_locks
    assert wheel["filename"] == "triton_windows-3.6.0.post26-cp312-cp312-win_amd64.whl"
    assert wheel["url"].startswith("https://files.pythonhosted.org/packages/")
    assert wheel["url"].endswith("/" + wheel["filename"])
    assert wheel["byteSize"] == 47_402_104
    assert wheel["sha256"] == "189d8c57911aa9d2ff983a715e5c967b325f576307db60924cab22b501a36515"
    assert PROFILE.contract_for_target(platform_name="windows", machine="AMD64").activation_available
    for system, machine in (("windows", "arm64"), ("linux", "x86_64"), ("macos", "arm64")):
        target = PROFILE.contract_for_target(platform_name=system, machine=machine)
        assert not target.install_action_available and not target.activation_available


@pytest.mark.parametrize("versions, tag, expected", [
    ({"torch": "2.11.0+cu128"}, "cpython-312", True),
    ({"torch": "2.11.0+cu128"}, "cpython-313", False),
    ({"torch": "2.11.0+cpu"}, "cpython-312", False),
    ({"torch": "2.8.0+cu128"}, "cpython-312", False),
    ({"torch": "2.11.0+cu128", "triton": "3.6.0"}, "cpython-312", False),
    ({}, "cpython-312", False),
])
def test_windows_compiler_abi_and_import_conflicts_gate_catalog_and_requests(monkeypatch, versions, tag, expected):
    monkeypatch.setattr(runtimes, "sys", SimpleNamespace(implementation=SimpleNamespace(cache_tag=tag)))
    resolve = _resolver(versions)
    profile, = runtimes.public_optional_runtime_profiles(
        [PROFILE.id], version_resolver=resolve, platform_name="windows", machine="AMD64",
    )
    assert profile["specDigest"] == PROFILE.spec_digest
    assert profile["installActionAvailable"] is expected
    assert profile["activationAvailable"] is expected
    if not expected:
        with pytest.raises(RuntimeError):
            runtimes.assert_optional_runtime_distribution_compatibility(PROFILE, version_resolver=resolve)


def test_install_and_activation_need_consent_and_reviewed_contract():
    for action in (packages.validate_optional_runtime_install_request, packages.validate_optional_runtime_activation_request):
        with pytest.raises(ValueError, match="consent"):
            action(PROFILE.id, PROFILE.spec_digest, consent=False)
        with pytest.raises(ValueError, match="specDigest"):
            action(PROFILE.id, "sha256:" + "0" * 64, consent=True)


def test_overlay_finds_bundled_tools_without_overwriting_operator_choices(tmp_path, monkeypatch):
    monkeypatch.setattr(packages, "os", SimpleNamespace(environ={}))
    packages._configure_windows_triton(tmp_path)
    assert Path(packages.os.environ["CC"]) == tmp_path / "triton/runtime/tcc/tcc.exe"
    assert Path(packages.os.environ["CUDA_PATH"]) == tmp_path / "triton/backends/nvidia"
    packages.os.environ.clear()
    packages.os.environ.update(CC="cl", CUDA_HOME="operator")
    packages._configure_windows_triton(tmp_path)
    assert packages.os.environ == {"CC": "cl", "CUDA_HOME": "operator"}


def test_probe_rechecks_seal_and_fails_closed_after_selection_changes(tmp_path, monkeypatch):
    environment = "runtime-1-abcdef01"
    inspection = {
        "status": "ready", "sitePackages": tmp_path,
        "manifest": {"trustClass": "artifact_locked_optional",
                     "specs": [{"id": PROFILE.id, "specDigest": PROFILE.spec_digest}]},
    }
    state = {"activeEnvironmentId": environment}
    monkeypatch.setattr(packages, "_environment_inspection", lambda env: inspection)
    monkeypatch.setattr(packages, "read_state", lambda: state)
    monkeypatch.setattr(packages, "_WINDOWS_TRITON_ENVIRONMENT", None)
    monkeypatch.setenv("MODIFF_OPTIMIZATION_ENVIRONMENT", environment)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert packages.windows_triton_probe_site() is None
    monkeypatch.setattr(packages, "_WINDOWS_TRITON_ENVIRONMENT", environment)
    assert packages.windows_triton_probe_site() == (str(tmp_path), "3.6.0.post26")
    state["activeEnvironmentId"] = None
    with pytest.raises(RuntimeError, match="environment changed"):
        packages.windows_triton_probe_site()
    state["activeEnvironmentId"] = environment
    inspection["status"] = "repair_required"
    with pytest.raises(RuntimeError, match="environment changed"):
        packages.windows_triton_probe_site()


def test_probe_passes_only_the_activated_site_and_requires_generated_triton(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(packages, "windows_triton_probe_site", lambda: (str(tmp_path), "3.6.0.post26"))
    script = compilation.compilation_probe_script(require_flex=True)
    compile(script, "compiler-probe", "exec")
    assert repr(str(tmp_path)) in script
    assert "sys.path.insert(0, site)" in script and "addsitedir" not in script
    assert "run_and_get_code(compiled, value)" in script
    assert '"@triton.jit" in source' in script
    assert 'not device.startswith("cuda")' in script
    assert repr(str(tmp_path)) not in compilation.compilation_probe_script(device="cpu")
    assert repr(str(tmp_path)) not in compilation.compilation_probe_script(backend="eager")


def test_compiler_status_distinguishes_activation_from_real_probe(monkeypatch, tmp_path):
    environment = "runtime-1-abcdef01"
    monkeypatch.setattr(packages, "_normalized_platform", lambda: "windows")
    monkeypatch.setattr(packages, "ENVIRONMENTS_DIR", tmp_path / "no-environments")
    monkeypatch.setattr(packages, "read_state", lambda: {"activeEnvironmentId": environment})
    monkeypatch.setattr(packages, "_WINDOWS_TRITON_ENVIRONMENT", None)
    monkeypatch.setattr(packages, "_verified_package_overlay_current", lambda *args: True)
    monkeypatch.setattr(packages, "_package_version", lambda name: None)
    monkeypatch.setattr(compilation, "cached_compilation_status", lambda **kwargs: {"available": False})
    profile = {"id": PROFILE.id, "specDigest": PROFILE.spec_digest, "installActionAvailable": True}

    def status():
        catalog = packages.public_catalog(
            runtime_profile={"installed": "nvidia-cuda"}, optional_runtime_catalog={"profiles": [profile]},
        )
        return next(item for item in catalog["capabilities"] if item["id"] == "regional_compile")

    initial = status()
    assert initial["optionalRuntimeProfileId"] == PROFILE.id and initial["canEnable"]
    assert not initial["installed"] and not initial["canInstall"] and not initial["availableForExecution"]
    monkeypatch.setattr(packages, "_WINDOWS_TRITON_ENVIRONMENT", environment)
    monkeypatch.setattr(packages, "_package_version", lambda name: "3.6.0.post26" if name == "triton-windows" else None)
    active = status()
    assert active["deliveryQualified"] and active["delivery"] == "optional_overlay"
    assert active["installed"] and not active["availableForExecution"]
    monkeypatch.setattr(compilation, "cached_compilation_status", lambda **kwargs: {"available": True})
    assert status()["availableForExecution"]
    monkeypatch.setattr(packages, "_verified_package_overlay_current", lambda *args: False)
    assert not status()["availableForExecution"]
    profile["installActionAvailable"] = False
    assert status()["optionalRuntimeProfileId"] is None
