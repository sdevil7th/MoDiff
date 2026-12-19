"""Fault injection at the installed SafeTensors read boundary, no model or GPU."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import safetensors.torch
import torch
from diffusers.hooks.group_offloading import ModuleGroup

import modiff.server as server_module
from modiff.server import WebServer


_STORAGE_ERROR = "Attempted to access the data pointer on an invalid python storage."


def _reload_error(tmp_path, *, message=_STORAGE_ERROR, use_group=True):
    # Run the real pinned group/SafeTensors call chain. Inject only the failing
    # native read and wrap it as NodeBase does before it reaches the server.
    model = torch.nn.Linear(2, 2)
    group = ModuleGroup(
        modules=[model],
        offload_device=torch.device("cpu"),
        onload_device=torch.device("cpu"),
        offload_leader=model,
        offload_to_disk_path=str(tmp_path),
    )
    reader = Mock()
    reader.get_tensors.side_effect = RuntimeError(message)
    with patch.object(safetensors.torch, "safe_open", return_value=nullcontext(reader)):
        try:
            if use_group:
                group._onload_from_disk()
            else:
                safetensors.torch.load_file(group.safetensors_file_path)
        except RuntimeError as error:
            reader.get_tensors.assert_called_once_with()
            wrapped = RuntimeError(f"Error executing modules.ModularDiffusers.Denoise: {error}")
            wrapped.__cause__ = error
            return wrapped
    pytest.fail("Expected the injected storage fault")


def _classify(error, platform="win32"):
    server = object.__new__(WebServer)
    with patch.object(server_module, "sys", SimpleNamespace(platform=platform)):
        return server._classify_exception(error)


def test_windows_group_reload_gives_recovery_in_task_error(tmp_path):
    error = _reload_error(tmp_path)
    server = object.__new__(WebServer)
    server.current_task = None
    with (
        patch.object(server_module, "sys", SimpleNamespace(platform="win32")),
        patch.object(server, "_cuda_memory_snapshot", return_value=None),
        patch.object(server, "_gpu_process_snapshot", return_value=[]),
        patch.object(server, "_loader_diagnostics_snapshot", return_value={}),
    ):
        payload = server._exception_payload(error, task_id="failed-job", traceback_text="preserved trace")
    assert payload["task_id"] == "failed-job"
    assert payload["error_code"] == "windows_disk_group_reload"
    assert payload["category"] == "runtime_compatibility"
    assert "SSD group offload" in payload["message"]
    assert "RAM/CPU model offload" in payload["recovery_hint"]
    assert "Workflow resources" in payload["recovery_hint"]
    assert not payload["oom"]
    assert payload["traceback"] == "preserved trace"
    assert str(error.__cause__) == _STORAGE_ERROR


def test_identical_message_requires_windows_and_actual_disk_group_reload(tmp_path):
    error = _reload_error(tmp_path)
    for platform in ("linux", "darwin"):
        assert _classify(error, platform)["error_code"] == "runtime_error"
    assert _classify(_reload_error(tmp_path, use_group=False))["error_code"] == "runtime_error"
    assert _classify(RuntimeError(_STORAGE_ERROR))["error_code"] == "runtime_error"


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("CUDA out of memory", "cuda_oom"),
        ("Access is denied", "permission_denied"),
        ("Too many open files", "file_descriptor_limit"),
        ("Unexpected tensor shape", "runtime_error"),
    ],
)
def test_other_disk_failures_keep_original_classification(tmp_path, message, code):
    assert _classify(_reload_error(tmp_path, message=message))["error_code"] == code
