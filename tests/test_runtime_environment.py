import builtins
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from modiff import runtime_environment
from modiff.runtime_environment import configure_allocator, configure_model_loading


@pytest.mark.parametrize("platform,previous,expected", [
    ("linux", None, "1"), ("linux", "0", "0"), ("darwin", None, None), ("win32", None, None),
])
def test_worker_avoids_imageio_ffmpeg_preexec_in_threaded_linux_process(
    monkeypatch, tmp_path, platform, previous, expected,
):
    key = "IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"
    monkeypatch.delenv(key, raising=False)
    if previous is not None:
        monkeypatch.setenv(key, previous)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(runtime_environment, "configure_launch_profile", lambda *args, **kwargs: None)
    runtime_environment.prepare_worker_environment(project=tmp_path)
    assert os.environ.get(key) == expected
    if platform == "linux" and previous is None:
        from imageio_ffmpeg._utils import _popen_kwargs

        if not hasattr(os, "setpgrp"):  # Simulate the POSIX branch on Windows.
            monkeypatch.setattr(os, "setpgrp", lambda: None, raising=False)
        assert _popen_kwargs(prevent_sigint=True)["preexec_fn"] is None


def test_rocm_runtime_injects_only_the_selected_sdk(tmp_path):
    system_root = tmp_path / "rocm"
    (system_root / "lib").mkdir(parents=True)
    (system_root / "core-7.13" / "lib").mkdir(parents=True)
    selected = tmp_path / "explicit 7.2"
    (selected / "lib").mkdir(parents=True)
    environment = {"ROCM_PATH": str(selected), "LD_LIBRARY_PATH": "/operator/lib"}

    runtime_environment.configure_rocm_library_path(environment, system_root=system_root)

    assert environment["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str((selected / "lib").resolve()),
        "/operator/lib",
    ]
    assert environment["HIP_PATH"] == str(selected)
    automatic = {}
    runtime_environment.configure_rocm_library_path(automatic, system_root=system_root)
    assert automatic["LD_LIBRARY_PATH"] == str((system_root / "lib").resolve())
    hip_only = {"HIP_PATH": str(selected)}
    runtime_environment.configure_rocm_library_path(hip_only, system_root=system_root)
    assert hip_only["ROCM_PATH"] == str(selected)
    assert hip_only["LD_LIBRARY_PATH"] == str((selected / "lib").resolve())
    missing = {"ROCM_PATH": str(tmp_path / "missing"), "LD_LIBRARY_PATH": "/operator/lib"}
    runtime_environment.configure_rocm_library_path(missing, system_root=system_root)
    assert missing["LD_LIBRARY_PATH"] == "/operator/lib"


def test_reused_ryzen_venv_supplies_launch_profile_without_install_journal(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    project = tmp_path / "checkout"
    venv = tmp_path / "managed-venv"
    venv.mkdir()
    (venv / "modiff-profile.json").write_text(json.dumps({"profile": "amd-rocm-linux"}))
    sdk = tmp_path / "sdk"
    (sdk / "lib").mkdir(parents=True)
    original = {"ROCM_PATH": str(sdk), "LD_LIBRARY_PATH": "/operator/lib"}
    environment = {**original, "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0"}
    # The launcher and supervisor both run the resolver before their child execs.
    for _ in range(2):
        runtime_environment.configure_launch_profile(environment, venv=venv, project=project)
    assert environment["LD_LIBRARY_PATH"].split(os.pathsep) == [str((sdk / "lib").resolve()), "/operator/lib"]
    assert environment["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "0"
    for override in ("amd-instinct-rocm-linux", "cpu"):
        other = {**original, "MODIFF_RUNTIME_PROFILE": override}
        runtime_environment.configure_launch_profile(other, venv=venv, project=project)
        assert other == {**original, "MODIFF_RUNTIME_PROFILE": override}


def test_install_journal_fallback_only_for_its_managed_unmarked_venv(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    venv = tmp_path / ".venv"
    venv.mkdir()
    journal = tmp_path / ".modiff" / "install-state.json"
    journal.parent.mkdir()
    journal.write_text(json.dumps({"profile": "amd-rocm-linux"}))
    sdk = tmp_path / "sdk"
    (sdk / "lib").mkdir(parents=True)
    environment = {"ROCM_PATH": str(sdk)}
    runtime_environment.configure_launch_profile(environment, venv=tmp_path / "other-venv", project=tmp_path)
    assert environment == {"ROCM_PATH": str(sdk)}
    runtime_environment.configure_launch_profile(environment, venv=venv, project=tmp_path)
    assert environment["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1"
    (venv / "modiff-profile.json").write_text(json.dumps({"profile": "amd-instinct-rocm-linux"}))
    instinct = {"ROCM_PATH": str(sdk)}
    runtime_environment.configure_launch_profile(instinct, venv=venv, project=tmp_path)
    assert instinct == {"ROCM_PATH": str(sdk)}


def test_direct_worker_applies_profile_before_import_and_restarts_only_for_loader_path(tmp_path, monkeypatch):
    main = Path(__file__).resolve().parents[1] / "main.py"
    sdk = tmp_path / "rocm"
    (sdk / "lib").mkdir(parents=True)
    argv = [str(main), "--worker", "--port", "18100"]
    command = [sys.executable, "-B", "-u", *argv]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "orig_argv", command)

    class AtWorkerImport(Exception):
        pass

    def stop_at_import():
        raise AtWorkerImport

    monkeypatch.setattr("modiff.backend_source_identity.capture_process_backend_source_identity", stop_at_import)
    env = {"ROCM_PATH": str(sdk), "LD_LIBRARY_PATH": "/operator/lib"}
    with patch.dict(os.environ, env, clear=True), patch("os.execve", side_effect=SystemExit) as restart:
        # An isolated worker must not infer Ryzen from an SDK directory alone.
        with pytest.raises(AtWorkerImport):
            runpy.run_path(str(main), run_name="__main__")
        restart.assert_not_called()
        assert "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL" not in os.environ
        os.environ["MODIFF_RUNTIME_PROFILE"] = "amd-rocm-linux"
        with pytest.raises(SystemExit):
            runpy.run_path(str(main), run_name="__main__")
        executable, args, prepared = restart.call_args.args
        assert executable == sys.executable
        assert args == command
        assert prepared["LD_LIBRARY_PATH"].split(os.pathsep) == [str((sdk / "lib").resolve()), "/operator/lib"]
        assert prepared["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1"
        assert prepared["HIP_PATH"] == str(sdk)
        # A supervisor or shell can already have set the loader path. Restore
        # the missing HIP default in process and respect an operator opt-out.
        os.environ.update(prepared)
        del os.environ["HIP_PATH"]
        os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "0"
        with pytest.raises(AtWorkerImport):
            runpy.run_path(str(main), run_name="__main__")
        restart.assert_called_once()
        assert os.environ["HIP_PATH"] == str(sdk)
        assert os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "0"


@pytest.mark.skipif(sys.platform != "linux", reason="The Ryzen ROCm launcher runs on Linux.")
def test_rocm_shell_launcher_honors_explicit_sdk(tmp_path):
    sdk_lib = tmp_path / "rocm explicit" / "lib"
    sdk_lib.mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    environment = {
        **os.environ,
        "MODIFF_RUNTIME_PROFILE": "amd-rocm-linux",
        "ROCM_PATH": str(sdk_lib.parent),
        "LD_LIBRARY_PATH": "/operator/runtime/lib",
    }
    result = subprocess.run(
        ["bash", str(root / "scripts" / "with-runtime-env.sh"), "printenv", "LD_LIBRARY_PATH"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=15, check=True,
    )
    assert result.stdout.strip().split(os.pathsep) == [str(sdk_lib.resolve()), "/operator/runtime/lib"]


@pytest.mark.skipif(sys.platform != "linux", reason="The Ryzen ROCm launcher runs on Linux.")
def test_rocm_shell_without_managed_python_does_not_inherit_bootstrap_allocator(tmp_path):
    project = Path(__file__).resolve().parents[1]
    script = tmp_path / "scripts" / "with-runtime-env.sh"
    script.parent.mkdir()
    script.write_bytes((project / "scripts" / script.name).read_bytes())
    sdk = tmp_path / "sdk"
    (sdk / "lib").mkdir(parents=True)
    # The system interpreter in a source-only checkout can have a CPU wheel
    # while the target command uses an entirely different Python environment.
    metadata = tmp_path / "torch-2.11.0.dist-info" / "METADATA"
    metadata.parent.mkdir()
    metadata.write_text("Name: torch\nVersion: 2.11.0+cpu\n")
    result = subprocess.run(
        ["bash", str(script), "printenv"],
        env={
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(project),
            "ROCM_PATH": str(sdk),
            "MODIFF_RUNTIME_PROFILE": "amd-rocm-linux",
        },
        cwd=tmp_path, capture_output=True, text=True, timeout=15, check=True,
    )
    assert f"LD_LIBRARY_PATH={(sdk / 'lib').resolve()}" in result.stdout
    assert "_ALLOC_CONF=" not in result.stdout


def test_windows_and_macos_use_default_allocator():
    for platform_name in ("win32", "darwin"):
        environment = {}
        result = configure_allocator(environment, platform_name=platform_name)
        assert environment == ({"MIMALLOC_PURGE_DELAY": "0"} if platform_name == "win32" else {})
        assert result["source"] == "torch_default"


def test_linux_default_and_operator_overrides():
    environment = {}
    configure_allocator(environment, platform_name="linux", torch_version="2.8.0+cu128")
    assert environment == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        for value in ("", "backend:cudaMallocAsync", "expandable_segments:True"):
            environment = {key: value}
            result = configure_allocator(environment, platform_name="win32")
            assert environment == {key: value, "MIMALLOC_PURGE_DELAY": "0"}
            assert result["source"] == "operator"
            assert bool(result["warning"]) == (value == "expandable_segments:True")


def test_linux_preserves_rocm_operator_settings():
    environment = {"PYTORCH_HIP_ALLOC_CONF": "garbage_collection_threshold:0.8"}
    result = configure_allocator(environment, platform_name="linux", torch_version="2.9.1+rocm7.2")
    assert environment == {"PYTORCH_HIP_ALLOC_CONF": "garbage_collection_threshold:0.8"}
    assert result["source"] == "operator"


def test_new_torch_uses_modern_allocator_variable_without_importing_torch():
    environment = {}
    result = configure_allocator(environment, platform_name="linux", torch_version="2.10.0+cu130")
    assert environment == {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    assert result["variable"] == "PYTORCH_ALLOC_CONF"


def test_windows_preserves_host_allocator_operator_settings():
    for value in ("", "0", "10", "100", "-1"):
        for gpu_setting in ({}, {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"}):
            environment = {"MIMALLOC_PURGE_DELAY": value, **gpu_setting}
            expected = environment.copy()
            configure_allocator(environment, platform_name="win32")
            assert environment == expected


def test_other_platforms_do_not_inject_windows_host_allocator_default():
    for platform_name in ("linux", "darwin", "freebsd"):
        for existing in ({}, {"MIMALLOC_PURGE_DELAY": "100"}):
            environment = existing.copy()
            configure_allocator(environment, platform_name=platform_name, torch_version="2.11.0")
            assert environment.get("MIMALLOC_PURGE_DELAY") == existing.get("MIMALLOC_PURGE_DELAY")


@pytest.mark.parametrize("torch_version", ["2.9.1+rocm7.2.0", "2.10.0+rocm7.14.0"])
def test_linux_rocm_uses_torch_default_allocator(torch_version):
    environment = {}
    result = configure_allocator(environment, platform_name="linux", torch_version=torch_version)
    assert environment == {}
    assert result == {"source": "torch_default", "variable": None, "setting": None, "warning": None}


def test_allocator_discovers_rocm_metadata_before_torch_import(monkeypatch):
    real_import = builtins.__import__

    def reject_torch_import(name, *args, **kwargs):
        assert name.split(".", 1)[0] != "torch", "Allocator configuration must precede Torch import"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_torch_import)
    monkeypatch.setattr(runtime_environment.importlib.metadata, "version", lambda name: "2.10.0+rocm7.14.0")
    environment = {}
    result = configure_allocator(environment, platform_name="linux")
    assert environment == {}
    assert result["source"] == "torch_default"


@pytest.mark.parametrize("key", ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"])
@pytest.mark.parametrize("value", ["", "expandable_segments:True", "expandable_segments:False"])
def test_linux_rocm_preserves_explicit_allocator_settings(key, value):
    environment = {key: value}
    result = configure_allocator(environment, platform_name="linux", torch_version="2.10.0+rocm7.14.0")
    assert environment == {key: value}
    assert result == {"source": "operator", "variable": key, "setting": value, "warning": None}


def test_profile_environment_does_not_override_actual_torch_backend():
    environment = {"MODIFF_RUNTIME_PROFILE": "amd-instinct-rocm-linux"}
    result = configure_allocator(environment, platform_name="linux", torch_version="2.10.0+cu130")
    assert environment["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    assert result["source"] == "platform_default"


@pytest.mark.parametrize("platform_name", ["win32", "linux", "darwin", "freebsd"])
def test_model_loading_platform_defaults_without_model_imports(monkeypatch, platform_name):
    real_import = builtins.__import__

    def reject_model_import(name, *args, **kwargs):
        assert name.split(".", 1)[0] not in {"torch", "diffusers", "transformers", "peft"}
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_model_import)
    environment = {"HF_PARALLEL_LOADING_WORKERS": "3", "unrelated": "preserved"}
    configure_model_loading(environment, platform_name=platform_name)
    assert environment == {
        "HF_PARALLEL_LOADING_WORKERS": "3", "unrelated": "preserved",
        "HF_ENABLE_PARALLEL_LOADING": "0" if platform_name == "win32" else "YES",
        **({"HF_DEACTIVATE_ASYNC_LOAD": "1"} if platform_name == "win32" else {}),
    }
    expected = environment.copy()
    configure_model_loading(environment, platform_name=platform_name)
    assert environment == expected


@pytest.mark.parametrize("platform_name", ["win32", "linux", "darwin"])
@pytest.mark.parametrize("key", ["HF_ENABLE_PARALLEL_LOADING", "HF_DEACTIVATE_ASYNC_LOAD"])
@pytest.mark.parametrize("value", ["", "0", "1", "false", "YES"])
def test_model_loading_preserves_each_explicit_operator_flag(platform_name, key, value):
    environment = {key: value}
    configure_model_loading(environment, platform_name=platform_name)
    expected = {"HF_ENABLE_PARALLEL_LOADING": "0" if platform_name == "win32" else "YES"}
    if platform_name == "win32":
        expected["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    expected[key] = value
    assert environment == expected


def test_model_loading_preserves_both_explicit_choices_and_worker_count():
    environment = {"HF_ENABLE_PARALLEL_LOADING": "YES", "HF_DEACTIVATE_ASYNC_LOAD": "",
                   "HF_PARALLEL_LOADING_WORKERS": "2"}
    expected = environment.copy()
    configure_model_loading(environment, platform_name="win32")
    assert environment == expected


@pytest.mark.parametrize("telemetry_override", [None, "0"])
def test_main_configures_hub_telemetry_before_local_only_lookup(tmp_path, telemetry_override):
    script = """
import sys

import httpx

calls = []

def intercept(_client, request, **kwargs):
    calls.append(request.url.path)
    return httpx.Response(503, request=request)

httpx.Client.send = intercept
import main
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

try:
    hf_hub_download("fixture/cache-only", "optional.json", revision="a" * 40,
                    local_files_only=True, token=False)
except LocalEntryNotFoundError:
    pass
else:
    raise AssertionError("The fresh temporary cache unexpectedly resolved a file")
if sys.argv[1] == "disabled":
    assert not calls, calls
from huggingface_hub import constants
assert constants.HF_HUB_DISABLE_TELEMETRY == (sys.argv[1] == "disabled")
"""
    environment = os.environ.copy()
    for name in (
        "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DISABLE_TELEMETRY", "DO_NOT_TRACK",
        "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
    ):
        environment.pop(name, None)
    environment.update({
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(tmp_path / "hf" / "hub"),
        "HF_TOKEN_PATH": str(tmp_path / "absent-token"),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    if telemetry_override is not None:
        environment["HF_HUB_DISABLE_TELEMETRY"] = telemetry_override
    result = subprocess.run(
        [
            sys.executable, "-B", "-c", script,
            "disabled" if telemetry_override is None else "enabled",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
