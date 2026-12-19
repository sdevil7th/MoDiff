import copy
import asyncio
import io
import hashlib
import importlib.util
import itertools
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "aiohttp_cors" not in sys.modules and importlib.util.find_spec("aiohttp_cors") is None:
    sys.modules["aiohttp_cors"] = types.SimpleNamespace(
        setup=lambda *args, **kwargs: None,
        ResourceOptions=lambda *args, **kwargs: None,
    )
if "nanoid" not in sys.modules and importlib.util.find_spec("nanoid") is None:
    _test_nanoid_ids = itertools.count()
    sys.modules["nanoid"] = types.SimpleNamespace(
        generate=lambda size=12: f"{next(_test_nanoid_ids):0{size}x}",
    )

from modiff import preflight  # noqa: E402
from modiff.auto_resource import build_auto_resource_plan  # noqa: E402
from modiff.backend_source_identity import backend_source_identity  # noqa: E402
from modiff.diffusers_profiles import (  # noqa: E402
    execution_profiles_for_execution,
    optional_runtime_profile_ids_for_execution,
)
from modiff.optional_runtime_execution import optional_runtime_requirement_for_execution  # noqa: E402
from modiff.server import WebServer  # noqa: E402
from modiff.studio_execution_specs import (  # noqa: E402
    studio_execution_spec_for_pair,
    studio_model_dependencies_for_pair,
)
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from aiohttp.web_fileresponse import CONTENT_TYPES as AIOHTTP_CONTENT_TYPES  # noqa: E402


GIB = 1024**3


class BackendSourceIdentityTests(unittest.TestCase):
    def test_git_identity_requires_exact_repository_or_linked_worktree(self):
        with tempfile.TemporaryDirectory(prefix="modiff-exact-git-root-") as directory:
            repository = Path(directory) / "repository"
            repository.mkdir()
            worktree = Path(directory) / "linked"

            def git(*arguments):
                return subprocess.run(
                    ["git", "-c", "core.hooksPath=", *arguments], cwd=repository,
                    check=True, capture_output=True, text=True, timeout=15,
                ).stdout.strip()

            (repository / "main.py").write_text("print('identity')\n", encoding="utf-8", newline="\n")
            git("init", "--template=")
            git("add", "main.py")
            git("-c", "user.name=MoDiff fixture", "-c", "user.email=fixture@example.invalid",
                "commit", "--no-gpg-sign", "-m", "source fixture")
            commit = git("rev-parse", "HEAD")
            self.assertEqual(backend_source_identity(repository)["gitCommit"], commit)
            git("worktree", "add", "--detach", str(worktree), "HEAD")
            try:
                self.assertEqual(backend_source_identity(worktree)["gitCommit"], commit)
                copied = repository / "copied-backend"
                copied.mkdir()
                (copied / "main.py").write_bytes((repository / "main.py").read_bytes())
                self.assertIsNone(backend_source_identity(copied)["gitCommit"])
            finally:
                git("worktree", "remove", "--force", str(worktree))

    def test_source_identity_is_canonical_and_ignores_hidden_or_generated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "modiff").mkdir()
            (root / "modules").mkdir()
            (root / "utils").mkdir()
            (root / "modiff" / "__pycache__").mkdir()
            (root / "modiff" / ".private").mkdir()
            (root / "main.py").write_text("print('one')\n", encoding="utf-8", newline="\n")
            (root / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8", newline="\n")
            (root / "modiff" / "worker.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
            (root / "modiff" / "__pycache__" / "worker.py").write_text("ignored\n", encoding="utf-8", newline="\n")
            (root / "modiff" / ".private" / "secret.py").write_text("ignored\n", encoding="utf-8", newline="\n")

            with patch("modiff.backend_source_identity._git_commit", return_value="a" * 40):
                first = backend_source_identity(root)
                (root / "modiff" / "__pycache__" / "worker.py").write_text("still ignored\n", encoding="utf-8", newline="\n")
                hidden_changed = backend_source_identity(root)
                (root / "modiff" / "worker.py").write_text("VALUE = 2\n", encoding="utf-8", newline="\n")
                source_changed = backend_source_identity(root)

        self.assertEqual(first["schemaVersion"], 1)
        self.assertEqual(first["claim"], "process_start_backend_source_identity")
        self.assertEqual(first["gitCommit"], "a" * 40)
        self.assertEqual(first["fileCount"], 3)
        self.assertEqual(
            first["fingerprint"],
            "sha256:backend-source-v1:e5e01008f9e7c08c868c96522b87162128dcfc7ee2cd8e8fa68cf37899cdd907",
        )
        self.assertEqual(first["fingerprint"], hidden_changed["fingerprint"])
        self.assertNotEqual(first["fingerprint"], source_changed["fingerprint"])


def resource_plan_target(model_type, mode):
    profiles = execution_profiles_for_execution(model_type, mode)
    if len(profiles) != 1:
        raise AssertionError(f"Expected one execution profile for {model_type}:{mode}, got {len(profiles)}")
    profile = profiles[0]
    target = {
        "autoResourceSchemaVersion": 2,
        "executionProfileId": profile.id,
        "loaderModule": profile.loader_module,
        "loaderAction": profile.loader_action,
        "executionPath": profile.execution_path,
        "pipelineClass": profile.pipeline_class,
        "modelDependencies": studio_model_dependencies_for_pair(model_type, mode),
        "optionalRuntimeProfileIds": list(
            optional_runtime_profile_ids_for_execution(model_type, mode)
        ),
        "optionalRuntimeRequirement": optional_runtime_requirement_for_execution(
            model_type,
            mode,
        ),
    }
    specification = studio_execution_spec_for_pair(model_type, mode)
    if specification is not None:
        target["studioExecutionSpecContract"] = {
            "schemaVersion": specification["schemaVersion"],
            "id": specification["id"],
            "contentHash": specification["contentHash"],
            "executionProfileId": specification["executionProfileId"],
        }
    return target


def hardware_snapshot(*, ram_total=32 * GIB, cuda=True):
    devices = []
    if cuda:
        devices.append({
            "type": "cuda",
            "index": 0,
            "device": "cuda:0",
            "name": "Mock CUDA",
            "vram_total": 16 * GIB,
            "vram_free": 12 * GIB,
            "torch_vram_total": 16 * GIB,
            "torch_vram_free": 12 * GIB,
            "torch_allocated": 2 * GIB,
            "torch_reserved": 4 * GIB,
        })
    devices.append({
        "type": "cpu",
        "index": 0,
        "device": "cpu:0",
        "name": "Mock CPU",
        "vram_total": None,
        "vram_free": None,
        "torch_vram_total": None,
        "torch_vram_free": None,
        "torch_allocated": None,
        "torch_reserved": None,
    })
    return {
        "schema_version": 1,
        "system": {
            "os": "unit-test",
            "os_name": "nt",
            "python_version": "3.12-test",
            "python_executable": "python",
            "pytorch_version": "2.test",
            "argv": ["test"],
            "ram_total": ram_total,
            "ram_free": ram_total // 2,
            "ram_available": ram_total // 2,
            "pytorch_cuda_alloc_conf": "expandable_segments:True",
            "environment": {},
        },
        "torch": {
            "available": True,
            "version": "2.test",
            "cuda_available": cuda,
            "cuda_device_count": 1 if cuda else 0,
            "mps_built": False,
            "mps_available": False,
            "cudnn_version": 9000 if cuda else None,
            "cudnn_deterministic": False if cuda else None,
            "cudnn_benchmark": False if cuda else None,
            "deterministic_algorithms": False,
        },
        "devices": devices,
        "default_device": "cuda:0" if cuda else "cpu:0",
        "disk": {
            "path": "unit-test",
            "total_bytes": 256 * GIB,
            "free_bytes": 128 * GIB,
            "used_bytes": 128 * GIB,
            "source": "unit-test",
            "error": None,
        },
    }


def available_package(module_name, distribution_name=None):
    return {
        "available": True,
        "module": module_name,
        "distribution": distribution_name or module_name,
        "version": "unit-test",
    }


class JsonRequest:
    def __init__(self, payload):
        self.payload = payload

    async def json(self):
        return self.payload


class RuntimeStatusTests(unittest.IsolatedAsyncioTestCase):
    def test_webp_assets_use_browser_image_content_type(self):
        self.assertEqual(mimetypes.guess_type("gallery-image.webp")[0], "image/webp")
        self.assertEqual(AIOHTTP_CONTENT_TYPES.guess_type("gallery-image.webp")[0], "image/webp")

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.server = WebServer(modules={"unit": {}}, work_dir=self.temp_dir.name, data_dir=self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    async def test_pre_node_failure_serializes_terminal_event_without_null_node_name(self):
        from modiff.ancillary_owner_lifecycle import AncillaryOwnerError

        messages = []

        def blocked_before_node_dispatch():
            raise AncillaryOwnerError("Ancillary owner boundary: foreign cached owner.")

        self.server.loop = asyncio.get_running_loop()
        with (
            patch.object(self.server, "queue_message", side_effect=messages.append),
            patch.object(self.server, "_persist_supervisor_queue_state"),
            patch.object(self.server, "_release_runtime_caches_for_retry", return_value={"errors": []}),
            patch.object(self.server, "_cuda_memory_snapshot", return_value=None),
            patch.object(self.server, "_gpu_process_snapshot", return_value=None),
            patch.object(self.server, "_loader_diagnostics_snapshot", return_value=None),
        ):
            task_id = await self.server.queue_task(
                blocked_before_node_dispatch, (), None, "session", name="Field action",
            )
            worker = asyncio.create_task(self.server._main_worker())
            try:
                await asyncio.wait_for(self.server.main_queue.join(), timeout=3)
            finally:
                self.server._shutdown_event.set()
                await asyncio.wait_for(worker, timeout=3)

        terminal = json.loads(json.dumps(next(
            message for message in messages if message.get("type") == "task_failed"
        )))
        self.assertEqual(terminal["task_id"], task_id)
        self.assertEqual(terminal["status"], "failed")
        self.assertEqual(terminal["exception_type"], "AncillaryOwnerError")
        self.assertEqual(terminal["error_code"], "ancillary_owner_boundary")
        self.assertIsNone(terminal["current"])
        self.assertIsNone(terminal["node"])
        # The client accepts an absent optional node_name or a string, not null.
        self.assertNotIn("node_name", terminal)

    def test_exception_payload_preserves_known_node_name(self):
        with (
            patch.object(self.server, "_cuda_memory_snapshot", return_value=None),
            patch.object(self.server, "_gpu_process_snapshot", return_value=None),
            patch.object(self.server, "_loader_diagnostics_snapshot", return_value=None),
        ):
            payload = self.server._exception_payload(
                ValueError("invalid node input"), task_id="task", node_id="node",
                node_name="modules.Primitive.String",
            )

        wire = json.loads(json.dumps({"type": "task_failed", **payload}))
        self.assertEqual(wire["node"], "node")
        self.assertEqual(wire["node_name"], "modules.Primitive.String")
        self.assertEqual(wire["message"], "invalid node input")

    def test_worker_control_metadata_rejects_unsupervised_or_untrusted_addresses(self):
        cases = [
            ({}, {"available": False, "address": None}),
            ({"MODIFF_SUPERVISOR_CONTROL_ADDRESS": "http://127.0.0.1:9001"}, {"available": False, "address": None}),
            ({"MODIFF_WORKER_SUPERVISED": "1", "MODIFF_SUPERVISOR_CONTROL_ADDRESS": "http://127.0.0.1:9001"}, {"available": True, "address": "http://127.0.0.1:9001"}),
        ]
        for address in ["http://example.com:9001", "http://127.0.0.2:9001", "https://127.0.0.1:9001", "http://user@127.0.0.1:9001", "http://127.0.0.1:9001/queue", "http://127.0.0.1:0", "http://127.0.0.1:9001?x=1"]:
            cases.append(({"MODIFF_WORKER_SUPERVISED": "1", "MODIFF_SUPERVISOR_CONTROL_ADDRESS": address}, {"available": False, "address": None}))
        for environment, expected in cases:
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                self.assertEqual(self.server._worker_control_status(), expected)

    def test_workflow_auto_revalidates_exact_graph_and_resources_before_node_execution(self):
        from modiff.workflow_auto_resource import workflow_graph_hash
        graph = {"sid": "sid", "nodes": {"data": {"module": "modules.Primitive", "action": "String", "params": {"value": {"value": "hello"}}}}, "paths": [["data"]]}
        graph["runtimeHints"] = {"resourceMode": "auto", "workflowAutoPlan": {"schemaVersion": 1, "graphHash": workflow_graph_hash(graph)}}
        self.server.execute_node = Mock()
        self.server._build_workflow_auto_plan = Mock(return_value={"canAutoRun": False, "patches": [], "issues": ["Combined memory changed"]})
        with self.assertRaisesRegex(Exception, "Combined memory changed"):
            self.server._execute_graph(copy.deepcopy(graph))
        self.server.execute_node.assert_not_called()
        self.server._build_workflow_auto_plan.assert_called_once()
        graph["nodes"]["data"]["params"]["value"]["value"] = "edited"
        self.server._build_workflow_auto_plan.reset_mock()
        with self.assertRaisesRegex(Exception, "workflow changed after Auto planning"):
            self.server._execute_graph(graph)
        self.server._build_workflow_auto_plan.assert_not_called()
        self.server.execute_node.assert_not_called()

    async def test_workflow_auto_http_has_strict_payload_and_no_execution(self):
        graph = {"nodes": {"data": {"module": "modules.Primitive", "action": "String", "params": {}}}, "paths": [["data"]]}
        self.server._build_workflow_auto_plan = Mock(return_value={"canAutoRun": True})
        self.server.execute_node = Mock()
        request = SimpleNamespace(json=AsyncMock(return_value={"schemaVersion": 1, "graph": graph}))
        response = await self.server.workflow_auto_resource_plan(request)
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.text), {"canAutoRun": True})
        self.server.execute_node.assert_not_called()
        request.json = AsyncMock(return_value={"schemaVersion": 1, "graph": graph, "install": True})
        response = await self.server.workflow_auto_resource_plan(request)
        self.assertEqual(response.status, 400)

    async def test_runtime_resources_uses_a_separate_versioned_snapshot_without_mutating_auto_state(self):
        snapshot = {
            "schemaVersion": 1,
            "sampledAt": 123.0,
            "system": {
                "cpuPercent": 12.5,
                "ramTotalBytes": 32 * GIB,
                "ramAvailableBytes": 20 * GIB,
                "ramUsedBytes": 12 * GIB,
                "ramPercent": 37.5,
            },
            "process": {"cpuPercent": 4.0, "rssBytes": 2 * GIB},
            "storage": {
                "path": self.temp_dir.name,
                "totalBytes": 128 * GIB,
                "freeBytes": 80 * GIB,
                "usedBytes": 48 * GIB,
                "percent": 37.5,
                "activePercent": 8.0,
                "activitySource": "windows-physical-disk",
                "kind": "ssd",
                "detectionSource": "linux-sysfs",
            },
            "activeDevice": "cuda:0",
            "accelerators": [],
            "currentRun": None,
            "errors": [],
        }
        self.server._last_auto_resource_signature = ("auto-state",)

        with patch.object(self.server, "_runtime_resource_snapshot", return_value=snapshot) as collect:
            response = await self.server.runtime_resources(None)

        self.assertEqual(json.loads(response.text), snapshot)
        self.assertEqual(self.server._last_auto_resource_signature, ("auto-state",))
        collect.assert_called_once_with()

    def test_runtime_storage_snapshot_reports_backing_volume_usage_and_verified_kind(self):
        usage = SimpleNamespace(total=128 * GIB, used=48 * GIB, free=80 * GIB)
        # The configured cache may be on a disconnected drive with no existing parent.
        work = Path(self.temp_dir.name)
        with (
            patch("modiff.server.model_download_cache_root", return_value=work / "hub"),
            patch("modiff.server.default_offload_root", return_value=work / "offload"),
            patch("modiff.server.shutil.disk_usage", return_value=usage),
            patch.object(self.server, "_storage_kind_for_path", return_value=("ssd", "linux-sysfs")),
            patch.object(
                self.server._runtime_disk_activity_sampler,
                "sample",
                return_value=(8.0, "windows-physical-disk"),
            ),
        ):
            snapshot = self.server._runtime_storage_snapshot()

        self.assertEqual(snapshot["totalBytes"], 128 * GIB)
        self.assertEqual(snapshot["usedBytes"], 48 * GIB)
        self.assertEqual(snapshot["freeBytes"], 80 * GIB)
        self.assertEqual(snapshot["percent"], 37.5)
        self.assertEqual(snapshot["activePercent"], 8.0)
        self.assertEqual(snapshot["activitySource"], "windows-physical-disk")
        self.assertEqual(snapshot["kind"], "ssd")
        self.assertEqual(snapshot["detectionSource"], "linux-sysfs")
        self.assertEqual(set(snapshot["destinations"]), {"modelCache", "outputs", "offload"})
        for destination in snapshot["destinations"].values():
            self.assertTrue(Path(destination["path"]).is_absolute())
            self.assertEqual(destination["freeBytes"], 80 * GIB)

    def test_destination_capacity_uses_download_root_and_isolates_unavailable_volumes(self):
        work = Path(self.temp_dir.name)
        cache = work / "cache-volume"
        cache.mkdir()
        offload = work / "offload-volume"
        offload.mkdir()
        def usage(path):
            if Path(path) == offload:
                raise OSError("volume unavailable")
            return SimpleNamespace(total=100, used=90, free=41 if Path(path) == cache else 10)
        with (
            patch("modiff.server.model_download_cache_root", return_value=cache / "hub"),
            patch("modiff.server.default_offload_root", return_value=offload / "diffusers"),
            patch("modiff.server.shutil.disk_usage", side_effect=usage),
            patch.object(self.server, "_storage_kind_for_path", return_value=("unknown", None)),
            patch.object(self.server._runtime_disk_activity_sampler, "sample", return_value=(None, None)) as sample,
        ):
            storage = self.server._runtime_storage_snapshot()
        self.assertFalse((cache / "hub").exists())
        self.assertEqual(storage["destinations"]["modelCache"], {"path": str(cache / "hub"), "freeBytes": 41})
        self.assertIsNone(storage["destinations"]["offload"]["freeBytes"])
        self.assertEqual(storage["destinations"]["outputs"]["freeBytes"], 10)
        sample.assert_called_once()

    def test_runtime_resources_preserve_authoritative_memory_topology(self):
        torch = SimpleNamespace(version=SimpleNamespace(hip="test-rocm"))
        memory = SimpleNamespace(total=240 * GIB, available=120 * GIB, percent=50.0)
        cuda = {"devices": [{"index": 0, "name": "AMD GPU", "total_bytes": 192 * GIB, "free_bytes": 180 * GIB}]}
        for topology_kind, expected_kind in [("dedicated", "dedicated"), ("shared", "shared"), (None, "shared")]:
            with (
                self.subTest(topology_kind=topology_kind),
                patch("modiff.server.import_module", return_value=torch),
                patch("psutil.virtual_memory", return_value=memory),
                patch.object(self.server, "_cuda_memory_snapshot", return_value=cuda),
                patch.object(self.server, "_runtime_storage_snapshot", return_value={}),
                patch("modiff.server.get_hardware_snapshot", return_value={
                    "devices": [{"device": "cuda:0", "memory_kind": topology_kind}]
                }),
            ):
                snapshot = self.server._collect_runtime_resource_snapshot()
                self.assertEqual(snapshot["accelerators"][0]["memoryKind"], expected_kind)
                self.assertEqual(snapshot["accelerators"][0]["memoryTotalBytes"], 192 * GIB)
                self.assertFalse(any(error.startswith("accelerator telemetry") for error in snapshot["errors"]))

    async def test_runtime_options_describe_compatibility_availability_and_dependencies(self):
        self.server.modules = {
            "unit": {
                "Choice": {
                    "params": {
                        "device": {
                            "options": ["cpu", "cuda:0", "cuda:1"],
                            "optionDependencies": {"model_type": "image"},
                        },
                        "mode": {
                            "options": {"fast": "Fast", "quality": "Quality"},
                        },
                    }
                }
            }
        }

        with patch.object(self.server, "_available_runtime_devices", return_value=["cpu", "cuda:0"]):
            response = await self.server.runtime_options(None)

        payload = json.loads(response.text)
        self.assertEqual(payload["schemaVersion"], 1)
        device_options = payload["nodes"]["unit.Choice"]["device"]
        self.assertEqual(device_options[1]["value"], "cuda:0")
        self.assertEqual(device_options[1]["compatibility"], "compatible")
        self.assertEqual(device_options[1]["installationState"], "installed")
        self.assertEqual(device_options[1]["dependencies"], {"model_type": "image"})
        self.assertEqual(device_options[2]["compatibility"], "incompatible")
        self.assertEqual(device_options[2]["availability"], "unavailable")
        self.assertIn("not available", device_options[2]["disabledReason"])
        self.assertEqual(payload["nodes"]["unit.Choice"]["mode"]["fast"]["label"], "Fast")

        with patch.object(self.server, "_available_runtime_devices", return_value=["cpu", "cuda:0"]):
            described = self.server.describe_node_params(
                {
                    "device": {"options": ["cpu", "cuda:1"], "postProcess": str},
                    "mode": {"options": {"fast": "Fast"}},
                    "layout": {"display": "ui_group", "options": ["prompt", "negative_prompt"]},
                }
            )
        self.assertNotIn("postProcess", described["device"])
        self.assertEqual(described["device"]["options"][1]["compatibility"], "incompatible")
        self.assertEqual(described["device"]["options"][2]["value"], "cuda:0")
        self.assertEqual(described["device"]["options"][2]["availability"], "installed")
        self.assertEqual(described["mode"]["options"]["fast"]["value"], "fast")
        self.assertEqual(described["layout"]["options"], ["prompt", "negative_prompt"])

    def test_runtime_device_options_keep_cpu_aliases_and_plain_labels(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=False),
        ):
            self.assertEqual(self.server._available_runtime_devices(), ["cpu", "cpu:0"])

        described = self.server._option_descriptors(
            "device",
            {
                "options": {
                    "cuda:0": {"label": ["cuda:0"], "name": "GPU 0"},
                    "cpu:0": {"label": ["cpu:0"], "name": "CPU 0"},
                }
            },
        )
        self.assertEqual(described["cuda:0"]["label"], "cuda:0")
        self.assertEqual(described["cpu:0"]["label"], "cpu:0")
        self.assertEqual(described["cpu:0"]["availability"], "installed")

    def test_runtime_options_disable_unavailable_attention_and_quantization_backends(self):
        self.server._runtime_choice_capabilities_cache = {
            "attention_backends": {
                "native": {"available": True, "reason": "PyTorch SDPA fallback"},
                "flash": {"available": False, "reason": "Requires NVIDIA CUDA"},
            },
            "quantization_backends": {
                "none": {"available": True},
                "bnb_4bit": {"available": False, "reason": "Not qualified on AMD ROCm"},
            },
            "dtypes": {"float32": True, "bfloat16": True},
        }

        attention = self.server._option_descriptors(
            "attention_backend",
            {"options": ["native", "flash"]},
        )
        quantization = self.server._option_descriptors(
            "quantization_mode",
            {"options": ["none", "bnb_4bit"]},
        )

        self.assertEqual(attention[0]["availability"], "installed")
        self.assertEqual(attention[1]["availability"], "unavailable")
        self.assertEqual(attention[1]["disabledReason"], "Requires NVIDIA CUDA")
        self.assertEqual(quantization[0]["availability"], "installed")
        self.assertEqual(quantization[1]["availability"], "unavailable")
        self.assertEqual(quantization[1]["disabledReason"], "Not qualified on AMD ROCm")

    async def test_broadcast_prunes_a_transport_closed_during_send(self):
        class ClosingWebsocket:
            closed = False

            async def send_json(self, _message):
                self.closed = True
                raise RuntimeError("Cannot write to closing transport")

        websocket = ClosingWebsocket()
        self.server.ws_sessions = {"refreshing-client": websocket}

        with (
            patch("modiff.server.logger.debug") as debug,
            patch("modiff.server.logger.warning") as warning,
        ):
            await self.server.broadcast({"type": "task_progress"})

        self.assertNotIn("refreshing-client", self.server.ws_sessions)
        warning.assert_not_called()
        self.assertIn("Dropped closing session", debug.call_args.args[0])

    def test_queue_message_before_server_run_is_a_safe_noop(self):
        server = WebServer(modules={}, work_dir=".", data_dir="data")

        server.queue_message({"type": "unit-test"})

        self.assertTrue(server.background_queue.empty())

    async def test_stop_cancels_queued_runs_and_interrupts_the_active_pipeline(self):
        pipeline = SimpleNamespace(_interrupt=False)
        node = SimpleNamespace(_interrupt=False, _active_pipeline=pipeline)
        self.server.node_cache = {"active-node": node}
        self.server.current_task = {
            "task_id": "active-task",
            "sid": "session",
            "runtimeHints": {"workflowTabId": "workflow-active"},
        }
        self.server.queued_tasks = {
            "queued-one": {
                "name": "Graph execution",
                "sid": "session",
                "runtimeHints": {"workflowTabId": "workflow-one"},
            },
            "queued-two": {
                "name": "Graph execution",
                "sid": "session",
                "runtimeHints": {"workflowTabId": "workflow-two"},
            },
        }
        self.server.task_graphs = {
            "queued-one": {"nodes": {}},
            "queued-two": {"nodes": {}},
        }

        with (
            patch.object(self.server, "queue_message") as queue_message,
            patch.object(
                self.server,
                "_schedule_forced_restart_if_still_running",
                return_value=2000,
            ) as schedule_restart,
        ):
            response = await self.server.stop_execution(None)

        payload = json.loads(response.text)
        self.assertFalse(payload["error"])
        self.assertTrue(payload["cleanup_pending"])
        self.assertTrue(payload["hard_restart_scheduled"])
        self.assertEqual(payload["hard_restart_after_ms"], 2000)
        self.assertEqual(payload["task_id"], "active-task")
        self.assertCountEqual(payload["cancelled_queued_task_ids"], ["queued-one", "queued-two"])
        self.assertEqual(self.server.queued_tasks, {})
        self.assertEqual(set(self.server.task_graphs), {"queued-one", "queued-two"})
        self.assertCountEqual(
            [task["task_id"] for task in self.server.recent_tasks if task["status"] == "cancelled"],
            ["queued-one", "queued-two"],
        )
        self.assertTrue(self.server.interrupt_flag)
        self.assertTrue(self.server.current_task["interrupt_requested"])
        self.assertEqual(self.server.current_task["phase"], "stopping")
        self.assertTrue(node._interrupt)
        self.assertTrue(pipeline._interrupt)
        cancelled_messages = [
            call.args[0]
            for call in queue_message.call_args_list
            if call.args and call.args[0].get("type") == "task_cancelled"
        ]
        self.assertCountEqual(
            [message["task_id"] for message in cancelled_messages],
            ["queued-one", "queued-two"],
        )
        progress_messages = [
            call.args[0]
            for call in queue_message.call_args_list
            if call.args and call.args[0].get("type") == "task_progress"
        ]
        self.assertEqual(progress_messages[-1]["task_id"], "active-task")
        self.assertEqual(progress_messages[-1]["phase"], "stopping")
        schedule_restart.assert_called_once_with("active-task")

    def test_forced_restart_is_scheduled_only_for_a_supervised_worker(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MODIFF_WORKER_SUPERVISED", None)
            self.assertIsNone(self.server._schedule_forced_restart_if_still_running("task"))

        timer = SimpleNamespace(daemon=False, start=Mock(), cancel=Mock())
        with (
            patch.dict(
                os.environ,
                {
                    "MODIFF_WORKER_SUPERVISED": "1",
                    "MODIFF_HARD_CANCEL_GRACE_SECONDS": "1.25",
                },
            ),
            patch("modiff.server.threading.Timer", return_value=timer) as timer_factory,
        ):
            self.assertEqual(self.server._schedule_forced_restart_if_still_running("task"), 1250)

        timer_factory.assert_called_once_with(
            1.25,
            self.server._force_restart_if_task_is_active,
            args=("task",),
        )
        self.assertTrue(timer.daemon)
        timer.start.assert_called_once_with()

    def test_graph_runtime_deadline_uses_remaining_task_budget(self):
        handle = SimpleNamespace(cancel=Mock())
        loop = SimpleNamespace(call_later=Mock(return_value=handle))
        self.server.loop = loop
        self.server.current_task = {
            "task_id": "deadline-task",
            "name": "Graph execution",
            "started_at": 95.0,
        }

        with patch("modiff.server.time.time", return_value=100.0):
            scheduled = self.server._schedule_task_runtime_deadline(
                "deadline-task",
                {"maxRuntimeSeconds": 60},
            )

        self.assertIs(scheduled, handle)
        loop.call_later.assert_called_once_with(
            55.0,
            self.server._task_runtime_deadline_reached,
            "deadline-task",
            60,
        )

    def test_graph_runtime_deadline_interrupts_active_model_and_schedules_restart(self):
        pipeline = SimpleNamespace(_interrupt=False)
        node = SimpleNamespace(_interrupt=False, _active_pipeline=pipeline)
        self.server.node_cache = {"active-node": node}
        self.server.current_task = {
            "task_id": "deadline-task",
            "name": "Graph execution",
            "sid": "session",
            "started_at": 1.0,
            "progress": 42,
            "current_node": "active-node",
            "current_node_name": "modules.DiffusersVideo.Generate",
            "runtimeHints": {"maxRuntimeSeconds": 60},
        }
        failure = {
            "message": "deadline",
            "category": "execution",
            "error_code": "runtime_deadline_exceeded",
            "recovery_hint": "use accelerator",
        }

        with (
            patch.object(self.server, "_exception_payload", return_value=failure),
            patch.object(self.server, "_persist_supervisor_queue_state") as persist,
            patch.object(self.server, "queue_message") as queue_message,
            patch.object(
                self.server,
                "_schedule_forced_restart_if_still_running",
                return_value=2000,
            ) as schedule_restart,
        ):
            self.server._task_runtime_deadline_reached("deadline-task", 60)

        self.assertTrue(self.server.interrupt_flag)
        self.assertTrue(self.server.current_task["interrupt_requested"])
        self.assertEqual(self.server.current_task["interrupt_reason"], "runtime_deadline")
        self.assertEqual(self.server.current_task["runtime_deadline_seconds"], 60)
        self.assertEqual(self.server.current_task["runtime_deadline_failure"], failure)
        self.assertEqual(self.server.current_task["phase"], "stopping")
        self.assertTrue(node._interrupt)
        self.assertTrue(pipeline._interrupt)
        persist.assert_called_once_with(force=True)
        schedule_restart.assert_called_once_with("deadline-task")
        progress = queue_message.call_args.args[0]
        self.assertEqual(progress["type"], "task_progress")
        self.assertEqual(progress["error_code"], "runtime_deadline_exceeded")

    def test_forced_user_cancel_is_durable_before_worker_exit(self):
        self.server.current_task = {
            "task_id": "cancelled-task", "name": "Graph execution", "sid": "session",
            "started_at": 1.0, "progress": 42, "interrupt_requested": True,
            "runtimeHints": {"workflowTabId": "edited-workflow", "workflowTitle": "My edit"},
        }
        events = []
        snapshots = []

        def persist(*, force=False):
            self.assertTrue(force)
            snapshots.append(copy.deepcopy(self.server.recent_tasks))
            events.append("persist")

        def send(payload):
            events.append(payload["type"])

        def exit_worker(_code):
            events.append("exit")
            raise SystemExit

        with (
            patch.object(self.server, "queue_message", side_effect=send),
            patch.object(self.server, "_persist_supervisor_queue_state", side_effect=persist),
            patch.object(self.server, "_mark_studio_preview_run_terminal") as preview_terminal,
            patch("modiff.server.time.sleep"),
            patch("modiff.server.os._exit", side_effect=exit_worker),
            self.assertRaises(SystemExit),
        ):
            self.server._force_restart_if_task_is_active("cancelled-task")

        self.assertEqual(events, ["persist", "task_cancelled", "exit"])
        entry = snapshots[0][0]
        self.assertEqual(entry["task_id"], "cancelled-task")
        self.assertEqual(entry["status"], "cancelled")
        self.assertEqual(entry["workflow_tab_id"], "edited-workflow")
        self.assertIn("restarting", entry["message"])
        preview_terminal.assert_called_once_with("cancelled-task", "cancelled")

    async def test_forced_user_cancel_run_detail_survives_worker_reconstruction(self):
        snapshot = {"nodes": [{"id": "edited-node"}], "edges": []}
        self.server.current_task = {
            "task_id": "cancelled-task", "name": "Graph execution", "sid": "session",
            "started_at": 1.0, "progress": 42, "interrupt_requested": True,
            "runtimeHints": {"workflowTabId": "edited-workflow", "workflowSnapshot": snapshot},
        }
        state_path = Path(self.temp_dir.name) / "supervisor-queue.json"
        self.server._supervisor_queue_state_path = state_path
        self.server._supervisor_queue_state_lock = threading.RLock()
        with (
            patch.object(self.server, "queue_message"),
            patch.object(self.server, "_mark_studio_preview_run_terminal"),
            patch("modiff.server.time.sleep"),
            patch("modiff.server.os._exit", side_effect=SystemExit),
            self.assertRaises(SystemExit),
        ):
            self.server._force_restart_if_task_is_active("cancelled-task")
        with patch.dict(os.environ, {"MODIFF_SUPERVISOR_QUEUE_STATE": str(state_path)}):
            replacement = WebServer(modules={"unit": {}}, work_dir=self.temp_dir.name, data_dir=self.temp_dir.name)
        response = await replacement.get_run(SimpleNamespace(match_info={"task_id": "cancelled-task"}))
        self.assertEqual(response.status, 200)
        payload = json.loads(response.body)
        self.assertEqual(payload["task"]["status"], "cancelled")
        self.assertEqual(payload["workflow_snapshot"], snapshot)
        self.assertFalse(replacement.current_task)

    def test_forced_restart_persists_runtime_deadline_as_failed(self):
        failure = {
            "message": "Graph execution reached its configured 60 second runtime limit.",
            "exception_type": "TimeoutError",
            "category": "execution",
            "error_code": "runtime_deadline_exceeded",
            "recovery_hint": "Use a qualified accelerator.",
            "oom": False,
        }
        self.server.current_task = {
            "task_id": "deadline-task",
            "name": "Graph execution",
            "sid": "session",
            "started_at": 1.0,
            "progress": 42,
            "interrupt_requested": True,
            "interrupt_reason": "runtime_deadline",
            "runtime_deadline_failure": failure,
            "runtimeHints": {"maxRuntimeSeconds": 60},
        }

        with (
            patch.object(self.server, "queue_message") as queue_message,
            patch.object(self.server, "_persist_supervisor_queue_state") as persist,
            patch.object(self.server, "_mark_studio_preview_run_terminal") as preview_terminal,
            patch("modiff.server.time.sleep"),
            patch("modiff.server.os._exit", side_effect=SystemExit) as process_exit,
            self.assertRaises(SystemExit),
        ):
            self.server._force_restart_if_task_is_active("deadline-task")

        entry = self.server.recent_tasks[0]
        self.assertEqual(entry["task_id"], "deadline-task")
        self.assertEqual(entry["status"], "failed")
        self.assertEqual(entry["error_code"], "runtime_deadline_exceeded")
        preview_terminal.assert_called_once_with("deadline-task", "failed")
        persist.assert_called_once_with(force=True)
        message = queue_message.call_args.args[0]
        self.assertEqual(message["type"], "task_failed")
        self.assertTrue(message["backend_restart"])
        process_exit.assert_called_once()

    def test_queue_snapshots_include_workflow_navigation_without_repeating_it_in_progress_identity(self):
        workflow_snapshot = {"nodes": [{"id": "loader"}], "edges": []}
        runtime_hints = self.server._coerce_runtime_hints(
            {
                "clientRunId": "client-run",
                "workflowTabId": "workflow-one",
                "workflowTitle": "Workflow One",
                "workflowSnapshot": workflow_snapshot,
            }
        )
        self.assertEqual(runtime_hints["workflowTitle"], "Workflow One")
        self.assertEqual(runtime_hints["workflowSnapshot"], workflow_snapshot)
        self.server.current_task = {
            "task_id": "active-task",
            "name": "Graph execution",
            "sid": "session",
            "started_at": 1,
            "runtimeHints": runtime_hints,
        }
        self.server.queued_tasks = {
            "queued-task": {
                "name": "Graph execution",
                "sid": "session",
                "queued_at": 2,
                "runtimeHints": runtime_hints,
            },
        }

        queued, current = self.server._get_queue()

        self.assertEqual(current["workflow_title"], "Workflow One")
        self.assertEqual(current["workflow_snapshot"], workflow_snapshot)
        self.assertEqual(queued["queued-task"]["workflow_snapshot"], workflow_snapshot)
        progress_identity = self.server._current_run_identity_payload()
        self.assertNotIn("workflow_snapshot", progress_identity)
        self.assertNotIn("workflow_title", progress_identity)

    def test_graph_start_snapshot_identifies_the_first_node_before_model_loading(self):
        graph = {
            "nodes": {
                "loader": {
                    "module": "modules.DiffusersImage",
                    "action": "LoadPipeline",
                    "params": {},
                },
                "generate": {
                    "module": "modules.DiffusersImage",
                    "action": "Generate",
                    "params": {},
                },
            },
            "paths": [["loader", "generate"]],
        }

        state = self.server._initial_graph_execution_state((graph,))

        self.assertEqual(state["current_node"], "loader")
        self.assertEqual(state["current_node_name"], "modules.DiffusersImage.LoadPipeline")
        self.assertEqual(state["node_progress"], -1)
        self.assertEqual(state["phase"], "loading")
        self.assertIn("Loading", state["message"])

    def test_first_measurable_node_progress_bypasses_supervisor_snapshot_throttle(self):
        self.server.current_task = {
            "task_id": "active-task",
            "node_progress": -1,
            "current_step": None,
            "completed_progress": 25,
            "current_node_weight": 50,
        }

        with patch.object(self.server, "_persist_supervisor_queue_state") as persist:
            payload = self.server.record_node_progress({
                "task_id": "active-task",
                "node": "generate",
                "progress": 0,
                "phase": "denoising",
                "message": "Denoising 0/50",
                "current_step": 0,
                "total_steps": 50,
            })

        self.assertEqual(self.server.current_task["node_progress"], 0)
        self.assertEqual(self.server.current_task["total_steps"], 50)
        self.assertEqual(payload["overall_progress"], 25)
        persist.assert_called_once_with(force=True)

    def test_later_node_progress_uses_the_normal_supervisor_snapshot_throttle(self):
        self.server.current_task = {
            "task_id": "active-task",
            "node_progress": 10,
            "current_step": 5,
            "total_steps": 50,
            "completed_progress": 25,
            "current_node_weight": 50,
        }

        with patch.object(self.server, "_persist_supervisor_queue_state") as persist:
            self.server.record_node_progress({
                "task_id": "active-task",
                "node": "generate",
                "progress": 12,
                "phase": "denoising",
                "current_step": 6,
                "total_steps": 50,
            })

        persist.assert_called_once_with(force=False)

    def test_one_node_progress_clears_fields_across_loading_denoising_decoding_and_completion(self):
        self.server.current_task = {
            "task_id": "av-task",
            "name": "Video with audio",
            "started_at": 1.0,
            "current_node": "generate",
            "node_progress": -1,
            "phase": "loading",
            "_phase_started_at": 1.0,
            "completed_progress": 0,
            "current_node_weight": 100,
        }

        def progress(phase, percent, **fields):
            return self.server.record_node_progress({
                "task_id": "av-task", "node": "generate", "progress": percent,
                "phase": phase, **fields,
            })

        with patch.object(self.server, "_persist_supervisor_queue_state") as persist, patch(
            "modiff.server.time.time", side_effect=[2.0, 3.0, 4.0, 5.0, 6.0, 9.0, 10.0],
        ):
            progress("loading", -1, component="transformer", shard_current=2, shard_total=7)
            component = progress("loading", -1, component="vae")
            self.assertIsNone(component["shard_current"])
            self.assertIsNone(component["shard_total"])
            sampling = progress("denoising", 0, current_step=0, total_steps=30)
            self.assertIsNone(sampling["component"])
            self.assertIsNone(sampling["shard_current"])
            progress("denoising", 70, current_step=21, total_steps=30, eta_seconds=2.0)
            progress("denoising", 100, current_step=30, eta_seconds=None)
            self.assertEqual(self.server.current_task["total_steps"], 30)
            self.assertIsNone(self.server.current_task["eta_seconds"])
            decoding = progress("decoding", -1)
            terminal = self.server._record_terminal_task("completed")

        for field in ("current_step", "total_steps", "component", "shard_current", "shard_total", "eta_seconds"):
            self.assertIn(field, decoding)
            self.assertIsNone(decoding[field])
            self.assertIsNone(terminal[field])
        self.assertEqual(terminal["phase_timings"], {"loading": 3.0, "denoising": 5.0, "decoding": 1.0})
        self.assertEqual(terminal["progress"], 100)
        self.assertEqual([call.kwargs["force"] for call in persist.call_args_list],
                         [False, False, True, False, False, True])

    def test_loader_cache_moves_across_workflow_node_ids_but_not_within_the_active_graph(self):
        reuse_preparations = []
        reusable = SimpleNamespace(
            module_name="modules.DiffusersImage",
            class_name="LoadPipeline",
            node_id="old-loader",
            prepare_for_workflow_reuse=lambda: reuse_preparations.append("old-loader"),
        )
        active = SimpleNamespace(
            module_name="modules.DiffusersImage",
            class_name="LoadPipeline",
            node_id="active-loader",
        )
        self.server.node_cache = {
            "old-loader": reusable,
            "active-loader": active,
        }
        self.server._active_graph_node_ids = {"active-loader", "new-loader"}

        previous_id = self.server._adopt_reusable_loader_node(
            "new-loader",
            "modules.DiffusersImage",
            "LoadPipeline",
        )

        self.assertEqual(previous_id, "old-loader")
        self.assertNotIn("old-loader", self.server.node_cache)
        self.assertIs(self.server.node_cache["new-loader"], reusable)
        self.assertEqual(reusable.node_id, "new-loader")
        self.assertEqual(reuse_preparations, ["old-loader"])
        self.assertIs(self.server.node_cache["active-loader"], active)
        self.assertIsNone(
            self.server._adopt_reusable_loader_node(
                "other-loader",
                "modules.DiffusersImage",
                "Generate",
            )
        )

    async def test_cancelled_run_releases_runtime_before_the_queue_advances(self):
        events = []

        async def run_callback(_callback, *, serialize_model_io=False, on_start=None):
            if on_start is None:
                return _callback()
            if on_start is not None:
                on_start()
            if "first" not in events:
                events.append("first")
                self.server.current_task["interrupt_requested"] = True
                return None
            events.append("second")
            self.server._shutdown_event.set()
            return None

        def release_runtime():
            events.append("cleanup")
            return {"released": {}, "errors": []}

        task = lambda: None
        self.server.loop = __import__("asyncio").get_running_loop()
        self.server.queued_tasks = {
            "first-task": {
                "name": "Graph execution",
                "sid": "session",
                "queued_at": 1,
                "runtimeHints": {"resourceMode": "auto", "modelType": "FirstFamily"},
            },
            "second-task": {
                "name": "Graph execution",
                "sid": "session",
                "queued_at": 2,
                "runtimeHints": {"resourceMode": "auto", "modelType": "SecondFamily"},
            },
        }
        await self.server.main_queue.put((task, (), None, "first-task"))
        await self.server.main_queue.put((task, (), None, "second-task"))

        with (
            patch.object(self.server, "_run_executor_callback", side_effect=run_callback),
            patch.object(self.server, "_release_runtime_caches_for_retry", side_effect=release_runtime),
            patch.object(self.server, "_record_terminal_task", return_value={"completed_at": 1}),
            patch.object(self.server, "queue_message"),
        ):
            await self.server._main_worker()

        self.assertEqual(events, ["first", "cleanup", "second"])
        self.assertIsNone(self.server.current_task)
        self.assertFalse(self.server.interrupt_flag)

    def test_auto_pre_run_cleanup_releases_unknown_and_cross_family_caches(self):
        self.server.node_cache = {"cached-node": object()}
        snapshot = hardware_snapshot()
        cleanup = {"released": {"nodes": 1}, "errors": []}

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=snapshot),
            patch.object(self.server, "_release_runtime_caches_for_retry", return_value=cleanup) as release,
            patch.object(self.server, "queue_message"),
        ):
            first = self.server._prepare_auto_runtime_for_graph({
                "resourceMode": "auto",
                "modelType": "QwenImage",
            })
            second = self.server._prepare_auto_runtime_for_graph({
                "resourceMode": "auto",
                "modelType": "AceStep",
            })

        self.assertTrue(first["performed"])
        self.assertIn("cached model family is unknown", first["reasons"])
        self.assertTrue(second["performed"])
        self.assertIn("model family changed from QwenImage to AceStep", second["reasons"])
        self.assertEqual(release.call_count, 2)
        self.assertEqual(self.server._last_auto_model_family, "AceStep")

    def test_expert_pre_run_cleanup_releases_cross_family_cache_and_emits_generic_event(self):
        self.server.node_cache = {"flux-loader": object()}
        self.server._last_auto_model_family = "Flux2KleinModularPipeline"
        messages = []

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {"nodes": 1}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message", side_effect=messages.append),
        ):
            result = self.server._prepare_auto_runtime_for_graph(
                {
                    "resourceMode": "expert",
                    "modelType": "LTX2ModularPipeline",
                    "resolvedArtifact": "Lightricks/LTX-2",
                    "pipelineClass": "LTX2ConditionPipeline",
                    "loaderContract": ["modules.DiffusersVideo.LoadPipeline"],
                    "dtype": "bfloat16",
                    "offloadMode": "model_cpu",
                }
            )

        self.assertTrue(result["performed"])
        self.assertEqual(result["resourceMode"], "expert")
        self.assertIn(
            "model family changed from Flux2KleinModularPipeline to LTX2ModularPipeline",
            result["reasons"],
        )
        release.assert_called_once_with()
        self.assertEqual(messages[0]["type"], "runtime_resource_cleanup")
        self.assertEqual(messages[0]["resourceMode"], "expert")

    def test_identical_multiple_loaders_keep_the_survivors_cleanup_recipe(self):
        loader = {'module': 'modules.ModularDiffusers', 'action': 'ModelsLoader', 'params': {
            'model_type': {'value': 'StableDiffusionXLModularPipeline'},
            'repo_id': {'value': {'source': 'hub', 'value': 'test/model'}},
            'revision': {'value': 'a' * 40}, 'dtype': {'value': 'float16'},
            'offload_mode': {'value': 'model_cpu'},
        }}
        single = self.server._runtime_cleanup_hints_for_graph({'a': loader}, {'resourceMode': 'expert'})
        multiple = self.server._runtime_cleanup_hints_for_graph({'a': loader, 'b': loader}, {'resourceMode': 'expert'})
        self.assertEqual(self.server._auto_candidate_cache_signature(single), self.server._auto_candidate_cache_signature(multiple))
        loader['params']['revision']['value'] = 'b' * 40
        changed = self.server._runtime_cleanup_hints_for_graph({'a': loader}, {'resourceMode': 'expert'})
        self.assertNotEqual(self.server._auto_candidate_cache_signature(single), self.server._auto_candidate_cache_signature(changed))
        self.assertNotIn('autoResourcePlan', multiple)

    def test_independent_direct_pipeline_owner_requires_cleanup_but_same_node_is_reused(self):
        for module in ('modules.DiffusersAudio', 'modules.DiffusersImage', 'modules.DiffusersVideo'):
            for resource_mode in ('auto', 'expert'):
                for incoming_id in ('resident-loader', 'new-loader'):
                    with self.subTest(module=module, resource_mode=resource_mode, incoming_id=incoming_id):
                        loader = {'module': module, 'action': 'LoadPipeline', 'params': {
                            'pipeline_class': {'value': 'TestPipeline'},
                            'model_id': {'value': {'source': 'hub', 'value': 'test/model'}},
                            'revision': {'value': 'a' * 40}, 'dtype': {'value': 'bfloat16'},
                            'offload_mode': {'value': 'none'},
                        }}
                        resident = self.server._runtime_cleanup_hints_for_graph(
                            {'resident-loader': loader}, {'resourceMode': resource_mode})
                        incoming = self.server._runtime_cleanup_hints_for_graph(
                            {incoming_id: loader}, {'resourceMode': resource_mode})
                        self.server.node_cache = {'resident-loader': object()}
                        self.server._last_auto_model_family = resident['modelType']
                        self.server._last_auto_resource_signature = self.server._auto_candidate_cache_signature(resident)
                        snapshot = hardware_snapshot()
                        snapshot['system']['ram_available'] = 8 * GIB
                        snapshot['devices'][0]['torch_vram_free'] = 3 * GIB
                        snapshot['devices'][0]['vram_free'] = 3 * GIB
                        with (
                            patch('modiff.server.get_hardware_snapshot', return_value=snapshot),
                            patch.object(self.server, '_release_runtime_caches_for_retry',
                                         return_value={'released': {'nodes': 1, 'models': 1}, 'errors': []}) as release,
                            patch.object(self.server, 'queue_message'),
                        ):
                            result = self.server._prepare_auto_runtime_for_graph(incoming)
                        replaced = incoming_id != 'resident-loader'
                        self.assertEqual(result['performed'], replaced)
                        self.assertEqual(result['residentRecipeReusable'], not replaced)
                        self.assertEqual(release.call_count, int(replaced))

    def test_structurally_customized_graph_derives_cleanup_identity_without_route_authority(self):
        graph_nodes = {
            "models": {
                "module": "modules.ModularDiffusers",
                "action": "ModelsLoader",
                "params": {
                    "repo_id": {"source": "hub", "value": "Qwen/Qwen-Image-2512"},
                    "model_type": "QwenImageModularPipeline",
                    "dtype": "bfloat16",
                    "auto_offload": True,
                    "offload_mode": "model_cpu",
                },
            },
            "prompt": {"module": "modules.ModularDiffusers", "action": "EncodePrompt", "params": {}},
        }

        hints = self.server._runtime_cleanup_hints_for_graph(
            graph_nodes,
            {
                "clientRunId": "customized-block-run",
                "workflowTitle": "Qwen structural proof",
            },
        )

        self.assertEqual(hints["resourceMode"], "expert")
        self.assertEqual(hints["modelType"], "QwenImageModularPipeline")
        self.assertEqual(hints["pipelineClass"], "QwenImageModularPipeline")
        self.assertEqual(hints["resolvedArtifact"], "Qwen/Qwen-Image-2512")
        self.assertEqual(hints["dtype"], "bfloat16")
        self.assertEqual(hints["offloadMode"], "model_cpu")
        self.assertEqual(hints["loaderContract"], ["modules.ModularDiffusers.ModelsLoader"])
        self.assertEqual(hints["cleanupIdentitySource"], "submitted_graph_loader")
        self.assertNotIn("autoResourcePlan", hints)
        self.assertNotIn("studioExecutionSpec", hints)

    def test_graph_derived_cleanup_identity_releases_a_different_resident_artifact(self):
        self.server.node_cache = {"layered-loader": object()}
        resident = {
            "resourceMode": "expert",
            "modelType": "QwenImageLayeredModularPipeline",
            "resolvedArtifact": "Qwen/Qwen-Image-Layered",
            "loaderContract": ["modules.ModularDiffusers.ModelsLoader"],
            "dtype": "bfloat16",
            "offloadMode": "model_cpu",
        }
        self.server._last_auto_model_family = resident["modelType"]
        self.server._last_auto_resource_signature = self.server._auto_candidate_cache_signature(resident)
        incoming = self.server._runtime_cleanup_hints_for_graph(
            {
                "models": {
                    "module": "modules.ModularDiffusers",
                    "action": "ModelsLoader",
                    "params": {
                        "repo_id": {"source": "hub", "value": "Qwen/Qwen-Image-2512"},
                        "model_type": "QwenImageModularPipeline",
                        "dtype": "bfloat16",
                        "offload_mode": "model_cpu",
                    },
                }
            },
            {"clientRunId": "customized-block-run"},
        )

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {"nodes": 1}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph(incoming)

        self.assertTrue(result["performed"])
        self.assertIn(
            "model family changed from QwenImageLayeredModularPipeline to QwenImageModularPipeline",
            result["reasons"],
        )
        release.assert_called_once_with()

    def test_expert_pre_run_cleanup_preserves_an_identical_resident_recipe(self):
        self.server.node_cache = {"ltx-loader": object()}
        hints = {
            "resourceMode": "expert",
            "modelType": "LTX2ModularPipeline",
            "resolvedArtifact": "Lightricks/LTX-2",
            "pipelineClass": "LTX2ConditionPipeline",
            "loaderContract": ["modules.DiffusersVideo.LoadPipeline"],
            "dtype": "bfloat16",
            "offloadMode": "model_cpu",
        }
        self.server._last_auto_model_family = hints["modelType"]
        self.server._last_auto_resource_signature = self.server._auto_candidate_cache_signature(hints)

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(self.server, "_release_runtime_caches_for_retry") as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph(hints)

        self.assertFalse(result["performed"])
        self.assertTrue(result["residentRecipeReusable"])
        self.assertEqual(result["reasons"], [])
        release.assert_not_called()

    def test_expert_pre_run_cleanup_releases_a_different_artifact_in_the_same_family(self):
        self.server.node_cache = {"image-loader": object()}
        first = {
            "resourceMode": "expert",
            "modelType": "FluxModularPipeline",
            "resolvedArtifact": "black-forest-labs/FLUX.1-dev",
            "pipelineClass": "FluxPipeline",
            "loaderContract": ["modules.DiffusersImage.LoadPipeline"],
            "dtype": "bfloat16",
            "offloadMode": "model_cpu",
        }
        second = {**first, "resolvedArtifact": "black-forest-labs/FLUX.1-schnell"}
        self.server._last_auto_model_family = first["modelType"]
        self.server._last_auto_resource_signature = self.server._auto_candidate_cache_signature(first)

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph(second)

        self.assertTrue(result["performed"])
        self.assertTrue(result["resourceRecipeChanged"])
        self.assertIn("resource recipe changed within FluxModularPipeline", result["reasons"])
        release.assert_called_once_with()

    def test_expert_resource_plan_minimums_participate_in_live_pressure_cleanup(self):
        self.server.node_cache = {"cached-node": object()}
        self.server._last_auto_model_family = "LTX2ModularPipeline"
        snapshot = hardware_snapshot()
        snapshot["system"]["ram_available"] = 12 * GIB

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=snapshot),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph(
                {
                    "resourceMode": "expert",
                    "modelType": "LTX2ModularPipeline",
                    "resolvedArtifact": "Lightricks/LTX-2",
                    "resourcePlan": {"requirements": {"minimum": {"systemRamBytes": 64 * GIB}}},
                }
            )

        self.assertTrue(result["performed"])
        self.assertIn("available system memory is below the selected candidate minimum", result["reasons"])
        release.assert_called_once_with()

    def test_auto_pre_run_cleanup_detects_modular_components_without_generic_cache_entries(self):
        self.server.node_cache = {}
        self.server._last_auto_model_family = "QwenImageEditModularPipeline"
        modular_module = SimpleNamespace(
            components=SimpleNamespace(components={"transformer_qwen-edit": object()})
        )

        with (
            patch.dict(sys.modules, {"modules.ModularDiffusers": modular_module}),
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {"diffusersComponents": 1}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph(
                {
                    "resourceMode": "auto",
                    "modelType": "QwenImageEditPlusModularPipeline",
                }
            )

        self.assertTrue(result["performed"])
        self.assertIn(
            "model family changed from QwenImageEditModularPipeline to QwenImageEditPlusModularPipeline",
            result["reasons"],
        )
        release.assert_called_once()

    def test_modular_component_release_drops_references_without_cpu_materialization(self):
        class AcceleratorResidentComponent:
            def to(self, _device):
                raise AssertionError("full cache release must not copy a component to CPU")

        class OffloadHook:
            def offload(self):
                raise AssertionError("full cache release must not offload before destruction")

            def remove(self):
                raise AssertionError("manager-owned hooks should be detached, not replayed")

        manager = SimpleNamespace(
            components={"transformer-qwen": AcceleratorResidentComponent()},
            model_hooks=[OffloadHook()],
            _auto_offload_enabled=True,
            _auto_offload_device="cuda:0",
            added_time={"transformer-qwen": 1},
            collections={"qwen": {"transformer-qwen"}},
        )
        modular_module = SimpleNamespace(components=manager)

        with patch("modiff.server.import_module", return_value=modular_module):
            released, errors = self.server._release_modular_diffusers_components()

        self.assertEqual(released, 1)
        self.assertEqual(errors, [])
        self.assertEqual(manager.components, {})
        self.assertIsNone(manager.model_hooks)
        self.assertFalse(manager._auto_offload_enabled)
        self.assertIsNone(manager._auto_offload_device)
        self.assertEqual(manager.added_time, {})
        self.assertEqual(manager.collections, {})

    def test_auto_execution_rejects_an_undeclared_pair_even_if_the_client_marks_it_ready(self):
        cases = (
            ("BrandNewPipeline", "text_to_image"),
            ("QwenImageEditPlusModularPipeline", "inpaint"),
            ("FluxReduxPipeline", "multi_image_reference_edit"),
        )

        for model_type, mode in cases:
            with self.subTest(model_type=model_type, mode=mode):
                hints = self.server._coerce_runtime_hints(
                    {
                        "resourceMode": "auto",
                        "modelType": model_type,
                        "mode": mode,
                        "autoResourcePlan": {
                            "id": "stale-client-candidate",
                            "modelType": model_type,
                            "mode": mode,
                            "proof": {"status": "declared_safe"},
                        },
                    }
                )

                with self.assertRaisesRegex(RuntimeError, "no declared execution recipe") as raised:
                    self.server._assert_auto_resource_candidate_ready(hints)

                self.assertEqual(raised.exception.modiff_error_code, "auto_resource_pair_undeclared")
                self.assertEqual(raised.exception.modiff_auto_resource_status, "expert_only")

    def test_auto_execution_rejects_a_stale_declared_plan_for_a_different_requested_pair(self):
        hints = self.server._coerce_runtime_hints(
            {
                "resourceMode": "auto",
                "modelType": "QwenImageEditPlusModularPipeline",
                "mode": "inpaint",
                "autoResourcePlan": {
                    "id": "stale-flux-candidate",
                    "modelType": "FluxSchnellPipeline",
                    "mode": "text_to_image",
                    "proof": {"status": "declared_safe"},
                },
            }
        )

        with self.assertRaisesRegex(RuntimeError, "does not match the requested workflow pair") as raised:
            self.server._assert_auto_resource_candidate_ready(hints)

        self.assertEqual(raised.exception.modiff_error_code, "auto_resource_pair_mismatch")
        self.assertEqual(raised.exception.modiff_auto_resource_status, "expert_only")
        self.assertNotIn("FluxSchnellPipeline:text_to_image", str(raised.exception))
        self.assertNotIn("QwenImageEditPlusModularPipeline:inpaint", str(raised.exception))
        self.assertLess(len(str(raised.exception)), 256)

    def test_auto_execution_keeps_declared_but_unqualified_recipe_behavior(self):
        candidate = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "flux-schnell-contract-only",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "proof": {"status": "skipped"},
        }
        hints = self.server._coerce_runtime_hints(
            {
                "resourceMode": "auto",
                "modelType": "FluxSchnellPipeline",
                "mode": "text_to_image",
                "autoResourceCandidateId": candidate["id"],
                "autoResourcePlan": candidate,
                "autoResourceCandidates": [candidate],
            }
        )

        self.assertIsNone(self.server._assert_auto_resource_candidate_ready(hints))

    def test_generated_schema_v2_plan_is_accepted_by_runtime_admission(self):
        plan = build_auto_resource_plan(
            {"form": {"modelType": "FluxSchnellPipeline", "mode": "text_to_image"}},
            runtime_fingerprint={"resourceFingerprint": "runtime-admission"},
            local_models=[],
            data_dir=self.temp_dir.name,
        )
        candidate = plan["candidates"][0]
        hints = self.server._coerce_runtime_hints(
            {
                "resourceMode": "auto",
                "modelType": "FluxSchnellPipeline",
                "mode": "text_to_image",
                "autoResourceCandidateId": candidate["id"],
                "autoResourcePlan": candidate,
                "autoResourceCandidates": plan["candidates"],
            }
        )

        self.assertEqual(candidate["autoResourceSchemaVersion"], plan["schemaVersion"])
        self.assertEqual(candidate["executionProfileId"], "flux-schnell:direct")
        self.assertEqual(
            candidate["optionalRuntimeProfileIds"],
            list(
                optional_runtime_profile_ids_for_execution(
                    "FluxSchnellPipeline",
                    "text_to_image",
                )
            ),
        )
        self.assertEqual(
            candidate["optionalRuntimeRequirement"]["executionProfileIds"],
            ["flux-schnell:direct"],
        )
        self.assertEqual(
            candidate["studioExecutionSpecContract"],
            {
                "schemaVersion": 1,
                "id": "flux-schnell:text-to-image:v1",
                "contentHash": "studio-spec-v1-9cd1abb5",
                "executionProfileId": "flux-schnell:direct",
            },
        )
        self.assertIsNone(self.server._assert_auto_resource_candidate_ready(hints))

    def test_auto_execution_requires_exact_candidate_id_and_list_binding(self):
        candidate = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "flux-bound",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "proof": {"status": "declared_safe"},
        }
        cases = (
            {
                "autoResourcePlan": candidate,
                "autoResourceCandidates": [candidate],
            },
            {
                "autoResourcePlan": candidate,
                "autoResourceCandidateId": candidate["id"],
            },
            {
                "autoResourcePlan": candidate,
                "autoResourceCandidateId": "stale-id",
                "autoResourceCandidates": [candidate],
            },
        )
        for case in cases:
            with self.subTest(keys=sorted(case)):
                hints = self.server._coerce_runtime_hints(
                    {
                        "resourceMode": "auto",
                        "modelType": "FluxSchnellPipeline",
                        "mode": "text_to_image",
                        **case,
                    }
                )
                with self.assertRaises(RuntimeError) as raised:
                    self.server._assert_auto_resource_candidate_ready(hints)
                self.assertEqual(raised.exception.modiff_error_code, "auto_resource_candidate_mismatch")
                self.assertLess(len(str(raised.exception)), 256)

    def test_auto_execution_rejects_same_id_with_divergent_proof_recipe(self):
        listed = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "same-id",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "proof": {"status": "skipped"},
        }
        selected = copy.deepcopy(listed)
        selected["proof"] = {"status": "declared_safe"}
        hints = self.server._coerce_runtime_hints(
            {
                "resourceMode": "auto",
                "modelType": "FluxSchnellPipeline",
                "mode": "text_to_image",
                "autoResourceCandidateId": "same-id",
                "autoResourcePlan": selected,
                "autoResourceCandidates": [listed],
            }
        )

        with self.assertRaises(RuntimeError) as raised:
            self.server._assert_auto_resource_candidate_ready(hints)

        self.assertEqual(raised.exception.modiff_error_code, "auto_resource_candidate_mismatch")

    def test_auto_execution_rejects_stale_profile_and_schema_receipts(self):
        base = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "stale-receipt",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "proof": {"status": "declared_safe"},
        }
        for candidate in (
            {**base, "executionProfileId": "flux-schnell:replacement"},
            {**base, "autoResourceSchemaVersion": 3},
            {**base, "optionalRuntimeProfileIds": ["stale-optional-runtime"]},
            {
                **base,
                "optionalRuntimeRequirement": {
                    **base["optionalRuntimeRequirement"],
                    "executionProfileIds": ["flux-schnell:replacement"],
                },
            },
            {
                **base,
                "studioExecutionSpecContract": {
                    **base["studioExecutionSpecContract"],
                    "contentHash": "studio-spec-v1-00000000",
                },
            },
            {
                key: value
                for key, value in base.items()
                if key != "studioExecutionSpecContract"
            },
            {
                **base,
                "studioExecutionSpecContract": {
                    **base["studioExecutionSpecContract"],
                    "extra": True,
                },
            },
        ):
            with self.subTest(candidate=candidate):
                hints = self.server._coerce_runtime_hints(
                    {
                        "resourceMode": "auto",
                        "modelType": "FluxSchnellPipeline",
                        "mode": "text_to_image",
                        "autoResourceCandidateId": candidate["id"],
                        "autoResourcePlan": candidate,
                        "autoResourceCandidates": [candidate],
                    }
                )
                with self.assertRaises(RuntimeError) as raised:
                    self.server._assert_auto_resource_candidate_ready(hints)
                self.assertEqual(raised.exception.modiff_error_code, "auto_resource_target_mismatch")
                self.assertLess(len(str(raised.exception)), 256)

    def test_auto_execution_binds_exact_model_dependency_receipts(self):
        base = {
            **resource_plan_target("QwenImageModularPipeline", "control_image"),
            "id": "qwen-control",
            "modelType": "QwenImageModularPipeline",
            "mode": "control_image",
            "proof": {"status": "declared_safe"},
        }
        valid = self.server._coerce_runtime_hints(
            {
                "resourceMode": "auto",
                "modelType": base["modelType"],
                "mode": base["mode"],
                "modelDependencies": base["modelDependencies"],
                "autoResourceCandidateId": base["id"],
                "autoResourcePlan": base,
                "autoResourceCandidates": [base],
            }
        )
        self.assertIsNone(self.server._assert_auto_resource_candidate_ready(valid))

        stale_dependency = {
            **base["modelDependencies"][0],
            "revision": "0000000000000000000000000000000000000000",
        }
        cases = (
            ({key: value for key, value in base.items() if key != "modelDependencies"}, None),
            ({**base, "modelDependencies": [stale_dependency]}, None),
            (
                {
                    **base,
                    "modelDependencies": [{**base["modelDependencies"][0], "extra": True}],
                },
                None,
            ),
            (base, [stale_dependency]),
        )
        for candidate, hint_dependencies in cases:
            with self.subTest(candidate=candidate, hints=hint_dependencies):
                payload = {
                    "resourceMode": "auto",
                    "modelType": base["modelType"],
                    "mode": base["mode"],
                    "autoResourceCandidateId": candidate["id"],
                    "autoResourcePlan": candidate,
                    "autoResourceCandidates": [candidate],
                }
                if hint_dependencies is not None:
                    payload["modelDependencies"] = hint_dependencies
                hints = self.server._coerce_runtime_hints(payload)
                with self.assertRaises(RuntimeError) as raised:
                    self.server._assert_auto_resource_candidate_ready(hints)
                self.assertEqual(raised.exception.modiff_error_code, "auto_resource_target_mismatch")
                self.assertLess(len(str(raised.exception)), 256)

        malformed = {
            **base["modelDependencies"][0],
            "extra": True,
        }
        with self.assertRaises(RuntimeError) as raised:
            self.server._coerce_runtime_hints({"modelDependencies": [malformed]})
        self.assertEqual(raised.exception.modiff_error_code, "auto_resource_candidate_mismatch")

    def test_controlled_artifact_receipts_are_server_derived_and_candidate_bound(self):
        receipt = {
            "schemaVersion": 1,
            "kind": "diffusers_lora",
            "module": "modules.DiffusersImage",
            "action": "LoadAdapter",
            "artifact": {
                "source": "hub",
                "repository": "example/style",
                "revision": "a" * 40,
                "weightName": "style.safetensors",
                "sha256": "b" * 64,
            },
            "adapterName": "style",
            "scale": 0.75,
            "scheduler": None,
            "replaceExisting": True,
            "descriptorSha256": "c" * 64,
        }
        candidate = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "flux-with-style",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "proof": {"status": "declared_safe"},
            "controlledArtifacts": [{"untrusted": True}],
        }
        hints = self.server._coerce_runtime_hints(
            {
                "resourceMode": "auto",
                "modelType": candidate["modelType"],
                "mode": candidate["mode"],
                "autoResourceCandidateId": candidate["id"],
                "autoResourcePlan": candidate,
                "autoResourceCandidates": [candidate],
                "controlledArtifacts": [{"untrusted": True}],
            }
        )
        self.assertNotIn("controlledArtifacts", hints)
        self.assertNotIn("controlledArtifacts", hints["autoResourcePlan"])
        self.assertNotIn("controlledArtifacts", hints["autoResourceCandidates"][0])
        baseline_cache_signature = self.server._auto_candidate_cache_signature(hints)

        with patch("modiff.server.controlled_artifact_receipts_from_graph", return_value=[receipt]):
            self.assertEqual(
                self.server._bind_controlled_artifact_receipts({"nodes": {}, "paths": []}, hints),
                [receipt],
            )
        self.assertEqual(hints["controlledArtifacts"], [receipt])
        self.assertEqual(hints["autoResourcePlan"]["controlledArtifacts"], [receipt])
        self.assertEqual(hints["autoResourceCandidates"][0]["controlledArtifacts"], [receipt])
        self.assertNotEqual(self.server._auto_candidate_cache_signature(hints), baseline_cache_signature)
        self.assertIsNone(self.server._assert_auto_resource_candidate_ready(hints))

        base_history_hints = copy.deepcopy(hints)
        for history_candidate in (
            base_history_hints["autoResourcePlan"],
            base_history_hints["autoResourceCandidates"][0],
        ):
            history_candidate["proof"] = {
                "status": "live_proven",
                "source": "auto_resource_history",
            }
        with (
            patch("modiff.server.controlled_artifact_receipts_from_graph", return_value=[receipt]),
            patch("modiff.server.matching_auto_resource_success_history", return_value=None),
            patch.object(self.server, "_runtime_fingerprint", return_value={"fingerprint": "unit"}),
        ):
            self.server._bind_controlled_artifact_receipts(
                {"nodes": {}, "paths": []},
                base_history_hints,
            )
        self.assertEqual(base_history_hints["autoResourcePlan"]["proof"]["status"], "skipped")
        self.assertEqual(
            base_history_hints["autoResourceCandidates"][0]["proof"]["source"],
            "controlled_artifact_history_required",
        )
        # Qualification proof is advisory at execution, but base-only history
        # can no longer be represented as live proof for this adapter set.
        self.assertIsNone(self.server._assert_auto_resource_candidate_ready(base_history_hints))

        exact_history_hints = copy.deepcopy(hints)
        for history_candidate in (
            exact_history_hints["autoResourcePlan"],
            exact_history_hints["autoResourceCandidates"][0],
        ):
            history_candidate["proof"] = {
                "status": "live_proven",
                "source": "auto_resource_history",
            }
        with (
            patch("modiff.server.controlled_artifact_receipts_from_graph", return_value=[receipt]),
            patch(
                "modiff.server.matching_auto_resource_success_history",
                return_value={"successCount": 1, "lastSuccessAt": 1},
            ),
            patch.object(self.server, "_runtime_fingerprint", return_value={"fingerprint": "unit"}),
        ):
            self.server._bind_controlled_artifact_receipts(
                {"nodes": {}, "paths": []},
                exact_history_hints,
            )
        self.assertEqual(exact_history_hints["autoResourcePlan"]["proof"]["status"], "live_proven")
        self.assertIsNone(self.server._assert_auto_resource_candidate_ready(exact_history_hints))

        hints["autoResourceCandidates"][0]["controlledArtifacts"][0]["scale"] = 1.0
        with self.assertRaises(RuntimeError) as raised:
            self.server._assert_auto_resource_candidate_ready(hints)
        self.assertEqual(raised.exception.modiff_error_code, "auto_resource_candidate_mismatch")

    def test_controlled_artifact_validation_errors_are_bounded_and_redacted(self):
        marker = "CONTROLLED_ARTIFACT_SECRET_" + "x" * 2048
        with patch(
            "modiff.server.controlled_artifact_receipts_from_graph",
            side_effect=ValueError(marker),
        ):
            with self.assertRaises(RuntimeError) as raised:
                self.server._bind_controlled_artifact_receipts(
                    {"nodes": {}, "paths": []},
                    {"resourceMode": "auto"},
                )
        self.assertEqual(raised.exception.modiff_error_code, "controlled_artifact_mismatch")
        self.assertNotIn(marker, str(raised.exception))
        self.assertLess(len(str(raised.exception)), 256)

    def test_auto_target_errors_do_not_echo_oversized_untrusted_values(self):
        marker = "PUBLIC_SECRET_MARKER_" + "x" * 2048
        candidate = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "flux-bound",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "loaderModule": marker,
            "proof": {"status": "declared_safe"},
        }

        with self.assertRaises(RuntimeError) as raised:
            self.server._coerce_runtime_hints(
                {
                    "resourceMode": "auto",
                    "modelType": "FluxSchnellPipeline",
                    "mode": "text_to_image",
                    "autoResourceCandidateId": candidate["id"],
                    "autoResourcePlan": candidate,
                    "autoResourceCandidates": [candidate],
                }
            )

        self.assertNotIn("PUBLIC_SECRET_MARKER_", str(raised.exception))
        self.assertLess(len(str(raised.exception)), 256)
        self.assertEqual(raised.exception.modiff_error_code, "auto_resource_candidate_mismatch")

    def test_auto_candidate_projection_drops_unknown_deep_and_wide_values_but_bounds_contract_fields(self):
        deep = {}
        cursor = deep
        for _ in range(1200):
            cursor["next"] = {}
            cursor = cursor["next"]
        candidate = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "bounded",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "proof": {"status": "declared_safe"},
            "junk": deep,
            "wideJunk": list(range(100000)),
        }
        hints = self.server._coerce_runtime_hints(
            {
                "resourceMode": "auto",
                "modelType": "FluxSchnellPipeline",
                "mode": "text_to_image",
                "autoResourceCandidateId": candidate["id"],
                "autoResourcePlan": candidate,
                "autoResourceCandidates": [candidate],
            }
        )
        self.assertNotIn("junk", hints["autoResourcePlan"])
        self.assertNotIn("wideJunk", hints["autoResourceCandidates"][0])

        nested_proof = {"status": "declared_safe"}
        cursor = nested_proof
        for _ in range(10):
            cursor["nested"] = {}
            cursor = cursor["nested"]
        invalid = {**candidate, "proof": nested_proof}
        with self.assertRaises(RuntimeError) as raised:
            self.server._coerce_runtime_hints({"autoResourcePlan": invalid})
        self.assertEqual(raised.exception.modiff_error_code, "auto_resource_candidate_mismatch")

        with self.assertRaises(RuntimeError):
            self.server._coerce_runtime_hints({"autoResourceCandidates": [candidate] * 65})
        with self.assertRaises(RuntimeError):
            self.server._coerce_runtime_hints({"resourceRetryPlans": [{}] * 33})

    def test_runtime_hints_reject_obsolete_and_unreviewed_aiter_backends(self):
        for backend in ("aiter", "aiter_fa2_hub"):
            with self.subTest(backend=backend), self.assertRaises(RuntimeError) as raised:
                self.server._coerce_runtime_hints({"attentionBackend": backend})
            self.assertEqual(raised.exception.modiff_error_code, "auto_resource_candidate_mismatch")

    def test_runtime_hints_preserve_only_bounded_controlled_graph_contract_receipts(self):
        hints = self.server._coerce_runtime_hints(
            {"controlledGraphContracts": ["upscale.video.v1"]}
        )
        self.assertEqual(hints["controlledGraphContracts"], ["upscale.video.v1"])

        for contracts in (
            ["upscale.video.v1", "upscale.video.v1"],
            ["UPPERCASE"],
            ["upscale.video.v1"] * 17,
            "upscale.video.v1",
        ):
            with self.subTest(contracts=contracts), self.assertRaises(RuntimeError) as raised:
                self.server._coerce_runtime_hints({"controlledGraphContracts": contracts})
            self.assertEqual(raised.exception.modiff_error_code, "studio_execution_spec_mismatch")

    def test_retry_adjacent_runtime_containers_are_bounded_or_worker_owned(self):
        marker = "RUNTIME_CONTAINER_SECRET_MARKER"
        deep = {"marker": marker}
        cursor = deep
        for _ in range(1200):
            cursor["next"] = {}
            cursor = cursor["next"]

        for payload in (
            {"resourcePlan": deep},
            {"compatibilityProbe": deep},
            {"optimizationQualificationForm": deep},
            {"workflowSnapshot": deep},
            {"modelType": deep},
            {"workflowTitle": deep},
            {"deviceMap": deep},
            {"attentionBackend": deep},
            {"denoiserCache": deep},
            {"regionalCompile": deep},
            {"channelsLast": deep},
            {"layerwiseCasting": deep},
            {
                "autoFieldOverrides": [
                    {"nodeId": "loader", "fieldKey": "dtype", "value": deep},
                ],
            },
        ):
            with self.subTest(field=next(iter(payload))):
                with self.assertRaises(RuntimeError) as raised:
                    self.server._coerce_runtime_hints(payload)
                self.assertNotIn(marker, str(raised.exception))
                self.assertLess(len(str(raised.exception)), 256)

        hints = self.server._coerce_runtime_hints(
            {
                "resourceRetryHistory": [deep],
                "resourceRetryAttempt": 9,
                "resourceRetryLastError": marker,
                "resourceRetryLastCode": marker,
                "resourcePlan": {
                    "summary": "bounded",
                    "activeRetryPlan": {"reason": marker},
                },
            }
        )
        self.assertNotIn("resourceRetryHistory", hints)
        self.assertNotIn("resourceRetryAttempt", hints)
        self.assertNotIn("resourceRetryLastError", hints)
        self.assertNotIn("resourceRetryLastCode", hints)
        self.assertNotIn("activeRetryPlan", hints["resourcePlan"])
        self.assertNotIn(marker, json.dumps(hints))

        with self.assertRaises(RuntimeError):
            self.server._coerce_runtime_hints({"resourceRetryModes": ["model_cpu"] * 100000})

    def test_client_model_family_and_low_vram_classifiers_are_not_runtime_authority(self):
        hints = self.server._coerce_runtime_hints(
            {
                "modelFamily": "Qwen Image",
                "lowVramMode": True,
                "modelType": "QwenImageModularPipeline",
                "mode": "text_to_image",
            }
        )

        self.assertEqual(hints["modelType"], "QwenImageModularPipeline")
        self.assertEqual(hints["mode"], "text_to_image")
        self.assertNotIn("modelFamily", hints)
        self.assertNotIn("lowVramMode", hints)

    async def test_graph_queue_replaces_raw_deep_candidate_data_before_copying(self):
        deep = {}
        cursor = deep
        for _ in range(1200):
            cursor["next"] = {}
            cursor = cursor["next"]
        graph = {
            "nodes": {},
            "paths": [],
            "runtimeHints": {
                "autoResourcePlan": {
                    "id": "queue-candidate",
                    "junk": deep,
                },
                "resourceRetryHistory": [deep],
            },
        }

        await self.server.queue_task(
            lambda: None,
            (graph,),
            None,
            "sid",
            name="Graph execution",
        )

        self.assertNotIn("junk", graph["runtimeHints"]["autoResourcePlan"])
        self.assertNotIn("resourceRetryHistory", graph["runtimeHints"])
        queued_graph = next(iter(self.server.task_graphs.values()))
        self.assertNotIn("junk", queued_graph["runtimeHints"]["autoResourcePlan"])
        self.assertNotIn("resourceRetryHistory", queued_graph["runtimeHints"])

    async def test_graph_rejects_malformed_runtime_receipts_without_queueing(self):
        malformed_dependency = {
            "repository": "example/model",
            "revision": "a" * 40,
            "extra": True,
        }
        request = JsonRequest(
            {
                "sid": "malformed-runtime-receipt",
                "nodes": {},
                "paths": [],
                "runtimeHints": {"modelDependencies": [malformed_dependency]},
            }
        )

        with patch.object(self.server, "_auto_resource_runtime_block", return_value=None):
            response = await self.server.graph(request)
        payload = json.loads(response.text)

        self.assertEqual(response.status, 400)
        self.assertTrue(payload["error"])
        self.assertEqual(payload["category"], "auto_resource")
        self.assertEqual(payload["error_code"], "auto_resource_candidate_mismatch")
        self.assertEqual(payload["sid"], "malformed-runtime-receipt")
        self.assertEqual(self.server.main_queue.qsize(), 0)
        self.assertEqual(self.server.task_graphs, {})

    def test_auto_retry_candidate_is_bound_to_selected_profile_and_supported_values(self):
        flux = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "id": "flux",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "proof": {"status": "declared_safe"},
        }
        qwen = {
            **resource_plan_target("QwenImageModularPipeline", "text_to_image"),
            "id": "qwen",
            "modelType": "QwenImageModularPipeline",
            "mode": "text_to_image",
            "proof": {"status": "declared_safe"},
        }
        cross_branch = {
            **resource_plan_target("QwenImageModularPipeline", "text_to_image"),
            "candidateId": "qwen",
            "modelType": "QwenImageModularPipeline",
            "mode": "text_to_image",
            "onCategories": ["oom"],
        }
        with self.assertRaises(RuntimeError):
            self.server._coerce_runtime_hints(
                {
                    "resourceMode": "auto",
                    "modelType": "FluxSchnellPipeline",
                    "mode": "text_to_image",
                    "autoResourceCandidateId": "flux",
                    "autoResourcePlan": flux,
                    "autoResourceCandidates": [flux, qwen],
                    "resourceRetryPlans": [cross_branch],
                }
            )

        marker = "EVENT_SECRET_MARKER_" + "x" * 1024
        invalid = {**flux, "offloadMode": marker}
        invalid_retry = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "candidateId": "flux",
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
        }
        with self.assertRaises(RuntimeError) as raised:
            self.server._coerce_runtime_hints(
                {
                    "resourceMode": "auto",
                    "modelType": "FluxSchnellPipeline",
                    "mode": "text_to_image",
                    "autoResourceCandidateId": "flux",
                    "autoResourcePlan": invalid,
                    "autoResourceCandidates": [invalid],
                    "resourceRetryPlans": [invalid_retry],
                }
            )
        self.assertNotIn("EVENT_SECRET_MARKER_", str(raised.exception))
        self.assertLess(len(str(raised.exception)), 256)

    def test_expert_retry_events_drop_untrusted_ids_and_trigger_labels(self):
        marker = "RETRY_EVENT_SECRET_MARKER"
        raw_plan = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "candidateId": marker,
            "id": marker,
            "offloadMode": "model_cpu",
            "reason": marker,
            "onCategories": ["oom", marker],
            "onErrorCodes": ["cuda_oom", marker],
        }
        hints = self.server._coerce_runtime_hints(
            {
                "resourceMode": "expert",
                "modelType": "FluxSchnellPipeline",
                "mode": "text_to_image",
                "resourceRetryPlans": [raw_plan],
            }
        )

        plan = self.server._coerce_retry_plan_list(hints)[0]
        public = self.server._sanitize_retry_plan_for_hints(plan)

        self.assertNotIn("candidateId", public)
        self.assertNotIn("id", public)
        self.assertEqual(public["reason"], "retry_plan_1")
        self.assertEqual(public["onCategories"], ["oom"])
        self.assertEqual(public["onErrorCodes"], ["cuda_oom"])
        self.assertNotIn(marker, json.dumps(public))
        self.assertNotIn(marker, json.dumps(hints))

    def test_graph_completed_runtime_hints_never_echo_raw_retry_state(self):
        marker = "GRAPH_COMPLETED_RETRY_SECRET_MARKER"
        messages = []
        self.server.current_task = {"task_id": "task-redaction", "progress": 0}
        self.server.interrupt_flag = False
        self.server.queue_message = messages.append
        self.server.execute_node = lambda *_args, **_kwargs: None
        self.server._runtime_fingerprint = lambda: {
            "fingerprint": "test",
            "backendSource": copy.deepcopy(self.server.backend_source_identity),
        }
        self.server._runtime_measurement = lambda **_kwargs: {"elapsedSeconds": 0}
        self.server._record_auto_resource_success = lambda *_args, **_kwargs: None
        self.server._record_optimization_observations = lambda *_args, **_kwargs: []
        raw_plan = {
            **resource_plan_target("FluxSchnellPipeline", "text_to_image"),
            "modelType": "FluxSchnellPipeline",
            "mode": "text_to_image",
            "candidateId": marker,
            "id": marker,
            "offloadMode": "model_cpu",
            "reason": marker,
            "onCategories": ["oom", marker],
            "onErrorCodes": ["cuda_oom", marker],
        }
        graph = {
            "sid": "sid",
            "paths": [["noop"]],
            "nodes": {
                "noop": {
                    "module": "modules.Primitive",
                    "action": "Value",
                    "params": {},
                },
            },
            "runtimeHints": {
                "resourceMode": "expert",
                "modelType": "FluxSchnellPipeline",
                "mode": "text_to_image",
                "resourceRetryPlans": [raw_plan],
                "resourceRetryAttempt": 7,
                "resourceRetryLastError": marker,
                "resourceRetryLastCode": marker,
                "resourceRetryHistory": [{"error": marker}],
                "resourcePlan": {"activeRetryPlan": {"reason": marker}},
            },
        }

        self.server._execute_graph(graph)

        completed = next(message for message in messages if message.get("type") == "graph_completed")
        self.assertEqual(
            completed["runtimeFingerprint"]["backendSource"],
            self.server.backend_source_identity,
        )
        self.assertNotIn(marker, json.dumps(completed))
        self.assertNotIn(marker, json.dumps(graph["runtimeHints"]))

    def test_qwen_legacy_cuda_kernel_triggers_survive_but_cross_branch_retry_is_rejected(self):
        marker = "UNTRUSTED_RETRY_TRIGGER"
        raw_plan = {
            **resource_plan_target("QwenImageModularPipeline", "text_to_image"),
            "modelType": "QwenImageModularPipeline",
            "mode": "text_to_image",
            "modelRepo": "Qwen/Qwen-Image-2512",
            "resolvedArtifact": "Qwen/Qwen-Image-2512",
            "quantizationMode": "bnb_4bit",
            "quantizedComponents": ["transformer"],
            "bnb4ComputeDtype": "bfloat16",
            "offloadMode": "model_cpu",
            "generation": {"steps": 50, "guidanceScale": 4.0},
            "onErrorCodes": ["cuda_kernel_unsupported", marker],
        }
        self.server._normalize_retry_plan_triggers(raw_plan)
        self.assertNotIn("onCategories", raw_plan)
        self.assertEqual(raw_plan["onErrorCodes"], ["cuda_kernel_unsupported"])
        self.assertTrue(
            self.server._retry_plan_matches(
                raw_plan,
                {"category": "cuda_kernel", "error_code": "cuda_kernel_unsupported"},
            )
        )
        self.assertNotIn(marker, json.dumps(raw_plan))

        modular_graph = {
            "paths": [["loader"]],
            "nodes": {
                "loader": {
                    "module": "modules.ModularDiffusers",
                    "action": "ModelsLoader",
                    "params": {
                        "model_type": {"value": "QwenImageModularPipeline"},
                        "repo_id": {"value": "Qwen/Qwen-Image-2512"},
                    },
                },
            },
        }
        with self.assertRaisesRegex(RuntimeError, "matched zero exact loader identities"):
            self.server._apply_resource_retry_plan_to_graph(modular_graph, raw_plan)

        missing_identity = {
            key: value
            for key, value in raw_plan.items()
            if key not in {"modelType", "mode", "loaderModule", "loaderAction", "pipelineClass"}
        }
        with self.assertRaisesRegex(RuntimeError, "exact modelType and mode"):
            self.server._coerce_runtime_hints(
                {
                    "resourceMode": "expert",
                    "modelType": "QwenImageModularPipeline",
                    "mode": "text_to_image",
                    "resourceRetryPlans": [missing_identity],
                }
            )

        category_plan = copy.deepcopy(raw_plan)
        category_plan.pop("onErrorCodes")
        category_plan["onCategories"] = ["cuda_kernel", marker]
        self.server._normalize_retry_plan_triggers(category_plan)
        self.assertEqual(category_plan["onCategories"], ["cuda_kernel"])
        self.assertTrue(
            self.server._retry_plan_matches(
                category_plan,
                {"category": "cuda_kernel", "error_code": "cuda_kernel_unsupported"},
            )
        )

    def test_auto_plan_requires_the_exact_studio_receipt_before_loader_application(self):
        candidate = {
            **resource_plan_target("QwenImageModularPipeline", "control_image"),
            "id": "qwen-control-unqualified",
            "modelType": "QwenImageModularPipeline",
            "mode": "control_image",
            "offloadMode": "model_cpu",
            "proof": {"status": "skipped"},
        }
        graph = {
            "sid": "sid",
            "paths": [["qwen"]],
            "runtimeHints": {
                "resourceMode": "auto",
                "modelType": "QwenImageModularPipeline",
                "mode": "control_image",
                "autoResourceCandidateId": candidate["id"],
                "autoResourcePlan": candidate,
                "autoResourceCandidates": [candidate],
            },
            "nodes": {
                "qwen": {
                    "module": "modules.DiffusersImage",
                    "action": "LoadPipeline",
                    "params": {
                        "pipeline_class": {"value": "QwenImagePipeline"},
                        "offload_mode": {"value": "model_cpu"},
                    },
                },
            },
        }

        with (
            patch.object(self.server, "_prepare_auto_runtime_for_graph", return_value=None),
            self.assertRaisesRegex(RuntimeError, "Studio execution specification receipt is required"),
        ):
            self.server._execute_graph(graph)

    def test_auto_pre_run_cleanup_preserves_same_family_cache_with_headroom(self):
        self.server.node_cache = {"cached-node": object()}
        self.server._last_auto_model_family = "QwenImage"

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(self.server, "_release_runtime_caches_for_retry") as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph({
                "resourceMode": "auto",
                "modelType": "QwenImage",
                "autoResourcePlan": {
                    "requirements": {
                        "minimum": {
                            "systemRamBytes": 8 * GIB,
                            "vramBytes": 8 * GIB,
                        },
                    },
                },
            })

        self.assertFalse(result["performed"])
        self.assertEqual(result["reasons"], [])
        release.assert_not_called()

    def test_auto_pre_run_cleanup_does_not_count_resident_recipe_minimum_twice(self):
        self.server.node_cache = {"cached-node": object()}
        self.server._last_auto_model_family = "QwenImageEdit"
        runtime_hints = {
            "resourceMode": "auto",
            "modelType": "QwenImageEdit",
            "loaderContract": ["modules.ModularDiffusers.ModelsLoader"],
            "autoResourcePlan": {
                "modelType": "QwenImageEdit",
                "artifact": "Qwen/Qwen-Image-Edit-2511",
                "pipelineClass": "QwenImageEditPlusModularPipeline",
                "dtype": "bfloat16",
                "quantizationMode": "none",
                "offloadMode": "none",
                "deviceMap": "cuda",
                "requirements": {
                    "minimum": {
                        "systemRamBytes": 64 * GIB,
                        "vramBytes": 64 * GIB,
                    },
                },
            },
        }
        self.server._last_auto_resource_signature = self.server._auto_candidate_cache_signature(
            runtime_hints
        )
        snapshot = hardware_snapshot()
        snapshot["system"]["ram_available"] = 16 * GIB
        snapshot["devices"][0]["torch_vram_free"] = 16 * GIB
        snapshot["devices"][0]["vram_free"] = 16 * GIB

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=snapshot),
            patch.object(self.server, "_release_runtime_caches_for_retry") as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph(runtime_hints)

        self.assertTrue(result["residentRecipeReusable"])
        self.assertFalse(result["performed"])
        self.assertEqual(result["reasons"], [])
        release.assert_not_called()

    def test_auto_pre_run_cleanup_releases_incompatible_same_family_recipe(self):
        self.server.node_cache = {"cached-node": object()}
        self.server._last_auto_model_family = "QwenImage"
        resident = {
            "resourceMode": "auto",
            "modelType": "QwenImage",
            "autoResourcePlan": {
                "id": "qwen-text-native",
                "modelType": "QwenImage",
                "artifact": "Qwen/Qwen-Image-2512",
                "dtype": "bfloat16",
                "quantizationMode": "none",
                "offloadMode": "none",
                "deviceMap": "cuda",
                "requirements": {"minimum": {"systemRamBytes": 8 * GIB, "vramBytes": 8 * GIB}},
            },
        }
        offloaded = copy.deepcopy(resident)
        offloaded["autoResourcePlan"].update({
            "id": "qwen-control-model-cpu",
            "offloadMode": "model_cpu",
            "deviceMap": None,
        })

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message"),
        ):
            first = self.server._prepare_auto_runtime_for_graph(resident)
            second = self.server._prepare_auto_runtime_for_graph(offloaded)

        self.assertFalse(first["performed"])
        self.assertTrue(second["performed"])
        self.assertTrue(second["resourceRecipeChanged"])
        self.assertIn("Auto resource recipe changed within QwenImage", second["reasons"])
        release.assert_called_once()

    def test_auto_pre_run_cleanup_ignores_candidate_id_when_recipe_is_identical(self):
        self.server.node_cache = {"cached-node": object()}
        self.server._last_auto_model_family = "QwenImageEdit"
        first_plan = {
            "resourceMode": "auto",
            "modelType": "QwenImageEdit",
            "autoResourcePlan": {
                "id": "qwen-edit",
                "modelType": "QwenImageEdit",
                "artifact": "Qwen/Qwen-Image-Edit",
                "dtype": "bfloat16",
                "quantizationMode": "none",
                "offloadMode": "none",
                "deviceMap": "cuda",
            },
        }
        second_plan = copy.deepcopy(first_plan)
        second_plan["autoResourcePlan"]["id"] = "qwen-inpaint"

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(self.server, "_release_runtime_caches_for_retry") as release,
            patch.object(self.server, "queue_message"),
        ):
            self.server._prepare_auto_runtime_for_graph(first_plan)
            result = self.server._prepare_auto_runtime_for_graph(second_plan)

        self.assertFalse(result["performed"])
        self.assertFalse(result["resourceRecipeChanged"])
        release.assert_not_called()

    def test_auto_pre_run_cleanup_distinguishes_diffusers_loader_topology(self):
        self.server.node_cache = {"cached-node": object()}
        self.server._last_auto_model_family = "QwenImageEdit"
        common = {
            "resourceMode": "auto",
            "modelType": "QwenImageEdit",
            "autoResourcePlan": {
                "modelType": "QwenImageEdit",
                "artifact": "Qwen/Qwen-Image-Edit",
                "pipelineClass": "QwenImageEditModularPipeline",
                "dtype": "bfloat16",
                "quantizationMode": "none",
                "offloadMode": "none",
                "deviceMap": "cuda",
            },
        }
        component_graph = {
            **copy.deepcopy(common),
            "loaderContract": ["modules.ModularDiffusers.ModelsLoader"],
        }
        assembled_graph = {
            **copy.deepcopy(common),
            "loaderContract": ["modules.DiffusersImage.LoadPipeline"],
        }

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot()),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message"),
        ):
            first = self.server._prepare_auto_runtime_for_graph(component_graph)
            second = self.server._prepare_auto_runtime_for_graph(assembled_graph)

        self.assertFalse(first["performed"])
        self.assertTrue(second["performed"])
        self.assertIn("Auto resource recipe changed within QwenImageEdit", second["reasons"])
        release.assert_called_once()

    def test_auto_pre_run_cleanup_releases_same_family_cache_under_live_pressure(self):
        self.server.node_cache = {"cached-node": object()}
        self.server._last_auto_model_family = "QwenImage"
        snapshot = hardware_snapshot()
        snapshot["system"]["ram_available"] = 3 * GIB
        snapshot["devices"][0]["torch_vram_free"] = 1 * GIB
        snapshot["devices"][0]["vram_free"] = 1 * GIB

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=snapshot),
            patch.object(
                self.server,
                "_release_runtime_caches_for_retry",
                return_value={"released": {}, "errors": []},
            ) as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph({
                "resourceMode": "auto",
                "modelType": "QwenImage",
            })

        self.assertTrue(result["performed"])
        self.assertIn("available system memory is below the safety floor", result["reasons"])
        self.assertIn("available accelerator memory is below the safety floor", result["reasons"])
        release.assert_called_once()

    def test_auto_pre_run_cleanup_preserves_known_zero_device_free_memory(self):
        self.server.node_cache = {"cached-node": object()}
        hints = {"resourceMode": "auto", "modelType": "QwenImage", "offloadMode": "none"}
        self.server._last_auto_model_family = "QwenImage"
        self.server._last_auto_resource_signature = self.server._auto_candidate_cache_signature(hints)
        snapshot = hardware_snapshot()
        snapshot["devices"][0].update(torch_vram_free=0, vram_free=8 * GIB)
        with (
            patch("modiff.server.get_hardware_snapshot", return_value=snapshot),
            patch.object(self.server, "_release_runtime_caches_for_retry", return_value={"released": {}, "errors": []}) as release,
            patch.object(self.server, "queue_message"),
        ):
            result = self.server._prepare_auto_runtime_for_graph(hints)
        self.assertEqual(result["availableVramBytes"], 0)
        self.assertIn("available accelerator memory is below the safety floor", result["reasons"])
        release.assert_called_once()

    def test_failed_or_cancelled_run_cleanup_trims_device_and_process_allocators(self):
        cleanup_order = []

        class OrderedNodeCache(dict):
            def clear(self):
                cleanup_order.append("nodes")
                super().clear()

        self.server.node_cache = OrderedNodeCache({"cached-node": object()})
        with (
            patch("modiff.server.memory_manager.clear", side_effect=lambda: cleanup_order.append("models") or 1),
            patch.object(
                self.server,
                "_release_modular_diffusers_components",
                side_effect=lambda: cleanup_order.append("components") or (1, []),
            ),
            patch.object(self.server, "_release_diffusers_offload_cache", return_value=(0, [])),
            patch.object(self.server, "_best_effort_device_cache_clear", return_value=[]) as device_clear,
            patch.object(self.server, "_best_effort_allocator_trim", return_value=(True, [])) as allocator_trim,
            patch("modiff.server.gc.collect", return_value=0),
        ):
            result = self.server._release_runtime_caches_for_retry()

        self.assertEqual(result["released"]["nodes"], 1)
        self.assertEqual(result["released"]["models"], 1)
        self.assertEqual(result["released"]["diffusers_components"], 1)
        self.assertEqual(cleanup_order, ["models", "components", "nodes"])
        self.assertTrue(result["allocatorTrimmed"])
        self.assertEqual(result["errors"], [])
        device_clear.assert_called_once_with()
        allocator_trim.assert_called_once_with()

    def test_node_input_validation_does_not_poison_auto_resource_history(self):
        try:
            raise ValueError("LTX prompt exceeds the artifact token limit")
        except ValueError as cause:
            wrapped = RuntimeError("Error executing modules.DiffusersVideo.Generate")
            wrapped.__cause__ = cause

        classification = self.server._classify_exception(wrapped)
        self.assertEqual(classification["category"], "input_validation")
        self.server.current_task = {"runtimeHints": {"resourceMode": "auto"}}
        with patch("modiff.server.record_auto_resource_failure") as record_failure:
            self.server._record_auto_resource_failure(wrapped, classification)
        record_failure.assert_not_called()

    def test_attention_mask_backend_incompatibility_is_actionable_not_invalid_input(self):
        try:
            raise ValueError("`attn_mask` is not supported for native flash attention")
        except ValueError as cause:
            wrapped = RuntimeError("Error executing modules.ModularDiffusers.Denoise")
            wrapped.__cause__ = cause

        classification = self.server._classify_exception(wrapped)

        self.assertEqual(classification["category"], "runtime_compatibility")
        self.assertEqual(classification["error_code"], "attention_backend_mask_unsupported")
        self.assertEqual(classification["message"], "`attn_mask` is not supported for native flash attention")
        self.assertIn("Attention Backend to Auto or native", classification["recovery_hint"])
        self.assertIn("restart the backend", classification["recovery_hint"])

        self.server.current_task = {"runtimeHints": {"resourceMode": "auto"}}
        with patch("modiff.server.record_auto_resource_failure") as record_failure:
            self.server._record_auto_resource_failure(wrapped, classification)
        record_failure.assert_not_called()

    def test_video_runtime_limit_is_numeric_and_capped_at_six_hours(self):
        hints = self.server._coerce_runtime_hints({"maxRuntimeSeconds": 999999})
        minimum = self.server._coerce_runtime_hints({"maxRuntimeSeconds": 1})

        self.assertEqual(hints["maxRuntimeSeconds"], 43200)
        self.assertEqual(minimum["maxRuntimeSeconds"], 60)

    def test_oom_still_records_auto_resource_failure(self):
        self.server.current_task = {"runtimeHints": {"resourceMode": "auto"}}
        classification = {"category": "oom", "error_code": "cuda_oom"}
        with patch("modiff.server.record_auto_resource_failure") as record_failure:
            self.server._record_auto_resource_failure(RuntimeError("CUDA out of memory"), classification)
        record_failure.assert_called_once()

    async def test_runtime_status_preserves_existing_fields_and_adds_hardware(self):
        snapshot = hardware_snapshot()
        self.server._package_status = available_package
        profile = {
            "requested": "nvidia-cuda",
            "installed": "nvidia-cuda",
            "detected": "nvidia-cuda",
            "status": "ready",
            "execution_ready": True,
            "issues": [],
        }

        with (
            patch.dict(os.environ, {"MODIFF_WORKER_SUPERVISED": "1", "MODIFF_SUPERVISOR_CONTROL_ADDRESS": "http://127.0.0.1:43001"}),
            patch.object(
                self.server,
                "_runtime_fingerprint",
                return_value={"fingerprint": "sha256:runtime-ready", "hardware": copy.deepcopy(snapshot)},
            ),
            patch("modiff.server.get_hardware_snapshot", return_value=copy.deepcopy(snapshot)),
            patch("modiff.server.runtime_profile", return_value=profile),
        ):
            response = await self.server.runtime_status(None)

        payload = json.loads(response.text)
        self.assertTrue({
            "error",
            "ready",
            "runtime_fingerprint",
            "instance",
            "server",
            "python",
            "config",
            "packages",
            "missing_required_packages",
            "modules",
            "queue",
        }.issubset(payload))
        self.assertEqual(payload["hardware"], snapshot)
        self.assertEqual(payload["runtime_fingerprint"], "sha256:runtime-ready")
        self.assertEqual(payload["workerControl"], {"available": True, "address": "http://127.0.0.1:43001"})
        self.assertEqual(payload["backend_source"], self.server.backend_source_identity)
        self.assertEqual(payload["runtime_profile"], profile)
        self.assertTrue(payload["ready"])
        self.assertEqual(set(payload["packages"]), {name for name, _ in preflight.PACKAGE_CHECKS["required"]})
        self.assertEqual(payload["packages"]["torch"]["cuda_device_name"], "Mock CUDA")
        self.assertEqual(payload["packages"]["torch"]["cuda_memory_free_bytes"], 12 * GIB)

    async def test_idle_status_refreshes_released_memory_without_changing_the_execution_identity(self):
        before = hardware_snapshot()
        self.server._last_runtime_fingerprint = {
            "fingerprint": "sha256:previous-execution",
            "resourceFingerprint": "sha256:resource-identity",
            "hardware": copy.deepcopy(before),
        }
        self.server._package_status = available_package
        after = copy.deepcopy(before)
        after["devices"][0].update(torch_allocated=0, torch_reserved=0, vram_free=16 * GIB)
        after["torch"]["cuda_memory_free_bytes"] = 16 * GIB
        with (
            patch("modiff.server.get_hardware_snapshot", return_value=after) as snapshot,
            patch("modiff.server.runtime_profile", return_value={"execution_ready": True}),
        ):
            payload = json.loads((await self.server.runtime_status(None)).text)
        snapshot.assert_called_once_with(self.server.data_dir, refresh=True)
        self.assertEqual(payload["hardware"], after)
        self.assertEqual(payload["hardware_snapshot_state"], "current_idle")
        self.assertEqual(payload["packages"]["torch"]["cuda_memory_free_bytes"], 16 * GIB)
        self.assertEqual(payload["runtime_fingerprint"], "sha256:resource-identity")
        self.assertEqual(self.server._last_runtime_fingerprint["hardware"], before)

    async def test_runtime_status_uses_cached_hardware_while_a_graph_is_running(self):
        snapshot = hardware_snapshot()
        self.server._package_status = available_package
        self.server.current_task = {"task_id": "active-run", "name": "Graph execution"}
        self.server._last_runtime_fingerprint = {
            "fingerprint": "sha256:cached-execution",
            "resourceFingerprint": "sha256:cached-resource",
            "hardware": copy.deepcopy(snapshot),
        }
        profile = {
            "requested": "nvidia-cuda",
            "installed": "nvidia-cuda",
            "detected": "nvidia-cuda",
            "status": "ready",
            "execution_ready": True,
            "issues": [],
        }

        with (
            patch.object(
                self.server,
                "_runtime_fingerprint",
                side_effect=AssertionError("active status must not enter accelerator APIs"),
            ),
            patch("modiff.server.get_hardware_snapshot", side_effect=AssertionError("no active memory probe")),
            patch("modiff.server.runtime_profile", return_value=profile),
        ):
            response = await self.server.runtime_status(None)

        payload = json.loads(response.text)
        self.assertTrue(payload["ready"])
        self.assertEqual(payload["runtime_fingerprint"], "sha256:cached-resource")
        self.assertEqual(payload["hardware"], snapshot)
        self.assertEqual(payload["hardware_snapshot_state"], "cached_while_running")
        self.assertEqual(payload["queue"]["current"]["task_id"], "active-run")

    async def test_runtime_status_requires_base_model_and_tracking_packages(self):
        snapshot = hardware_snapshot()
        with (
            patch.object(self.server, "_runtime_fingerprint", return_value={"hardware": snapshot}),
            patch("modiff.server.get_hardware_snapshot", return_value=snapshot),
            patch("modiff.server.runtime_profile", return_value={"execution_ready": True}),
        ):
            for missing in ("transformers", "peft", "accelerate", "safetensors", "cv2"):
                with self.subTest(missing=missing):
                    self.server._package_status = lambda name, distribution_name=None: {
                        "available": name != missing
                    }
                    payload = json.loads((await self.server.runtime_status(None)).text)
                    self.assertFalse(payload["ready"])
                    self.assertIn(missing, payload["missing_required_packages"])
                    self.assertIn("peft", payload["packages"])

    async def test_health_and_runtime_status_require_working_pyav_codecs(self):
        snapshot = hardware_snapshot()
        cases = (
            ("ready", None, None, [("libx264", "w"), ("h264", "r")]),
            ("missing", ModuleNotFoundError("No module named 'av'"), None, []),
            ("broken import", ImportError("PyAV DLL load failed"), None, []),
            ("missing encoder", None, "libx264", [("libx264", "w")]),
            ("missing decoder", None, "h264", [("libx264", "w"), ("h264", "r")]),
        )
        async with TestClient(TestServer(self.server.app)) as client:
            for name, import_error, missing_codec, expected_lookups in cases:
                for path in ("/health", "/runtime/status"):
                    with self.subTest(name=name, path=path):
                        codec_lookups = []

                        def lookup_codec(codec_name, mode):
                            codec_lookups.append((codec_name, mode))
                            if codec_name == missing_codec:
                                raise LookupError(f"Unknown codec: {codec_name}")

                        def import_package(module_name):
                            if module_name == "cv2":
                                return SimpleNamespace(calcOpticalFlowFarneback=Mock(), remap=Mock(), GaussianBlur=Mock())
                            if module_name != "av":
                                return SimpleNamespace()
                            if import_error is not None:
                                raise import_error
                            return SimpleNamespace(
                                __version__="18.1.0", codec=SimpleNamespace(Codec=lookup_codec)
                            )

                        with (
                            patch.object(self.server, "_runtime_fingerprint", return_value={"hardware": snapshot}),
                            patch("modiff.server.get_hardware_snapshot", return_value=snapshot),
                            patch("modiff.server.runtime_profile", return_value={"execution_ready": True}),
                            patch("modiff.server.import_module", side_effect=import_package),
                        ):
                            async with client.get(path) as response:
                                self.assertEqual(response.status, 200)
                                payload = await response.json()
                        expected_ready = name == "ready"
                        self.assertEqual(payload["ready"], expected_ready)
                        self.assertEqual(payload["missing_required_packages"], [] if expected_ready else ["av"])
                        av = payload["packages"]["av"]
                        self.assertEqual(av["available"], expected_ready)
                        self.assertEqual(av["distribution"], "av")
                        self.assertEqual(codec_lookups, expected_lookups)
                        if expected_ready:
                            self.assertEqual(av["version"], "18.1.0")
                        else:
                            expected_error = str(import_error) if import_error else f"Unknown codec: {missing_codec}"
                            self.assertEqual(av["error"], expected_error)

    async def test_system_stats_uses_cached_hardware_while_a_graph_is_running(self):
        snapshot = hardware_snapshot()
        self.server.current_task = {"task_id": "active-run"}
        self.server._last_runtime_fingerprint = {
            "fingerprint": "sha256:cached",
            "hardware": copy.deepcopy(snapshot),
        }

        with patch(
            "modiff.server.get_hardware_snapshot",
            side_effect=AssertionError("active stats must not enter accelerator APIs"),
        ):
            response = await self.server.system_stats(None)

        self.assertEqual(json.loads(response.text), snapshot)

    async def test_runtime_status_is_not_ready_when_managed_profile_is_broken(self):
        snapshot = hardware_snapshot(cuda=False)
        self.server._package_status = available_package
        profile = {
            "requested": "amd-rocm-linux",
            "installed": "nvidia-cuda",
            "detected": "nvidia-cuda",
            "status": "mismatch",
            "execution_ready": False,
            "issues": [
                {
                    "code": "profile-mismatch",
                    "severity": "error",
                    "message": "Requested amd-rocm-linux, but installed Torch resolves to nvidia-cuda.",
                }
            ],
            "repair_command": "python -m modiff.install --accelerator amd --repair",
        }

        with (
            patch.object(
                self.server,
                "_runtime_fingerprint",
                return_value={"fingerprint": "sha256:runtime-broken", "hardware": copy.deepcopy(snapshot)},
            ),
            patch("modiff.server.get_hardware_snapshot", return_value=copy.deepcopy(snapshot)),
            patch("modiff.server.runtime_profile", return_value=profile),
        ):
            response = await self.server.runtime_status(None)

        payload = json.loads(response.text)
        self.assertFalse(payload["ready"])
        self.assertEqual(payload["runtime_profile"]["status"], "mismatch")

    async def test_auto_plan_reports_environment_repair_before_model_planning(self):
        profile = {
            "requested": "amd-rocm-linux",
            "installed": "nvidia-cuda",
            "status": "mismatch",
            "execution_ready": False,
            "issues": [
                {
                    "code": "profile-mismatch",
                    "severity": "error",
                    "message": "Requested amd-rocm-linux, but installed Torch resolves to nvidia-cuda.",
                }
            ],
            "repair_command": "python -m modiff.install --accelerator amd --repair",
        }
        request = JsonRequest(
            {"form": {"modelType": "QwenImageModularPipeline", "mode": "text_to_image"}}
        )

        with (
            patch("modiff.server.get_hardware_snapshot", return_value=hardware_snapshot(cuda=False)),
            patch("modiff.server.runtime_profile", return_value=profile),
            patch("modiff.server.build_auto_resource_plan") as build_plan,
        ):
            response = await self.server.auto_resource_plan(request)

        payload = json.loads(response.text)
        self.assertEqual(payload["issue"]["category"], "environment")
        self.assertEqual(payload["issue"]["code"], "runtime_profile_mismatch")
        self.assertEqual(payload["schemaVersion"], 2)
        self.assertEqual(payload["compatibility"]["code"], "runtime_profile_mismatch")
        self.assertEqual(payload["compatibility"]["source"], "backend_auto_planner")
        self.assertEqual(payload["repairAction"]["type"], "open_setup")
        self.assertEqual(payload["candidates"], [])
        build_plan.assert_not_called()

    async def test_single_and_batch_auto_planning_leave_the_http_event_loop_responsive(self):
        loop_thread = threading.get_ident()
        for batch in (False, True):
            with self.subTest(batch=batch):
                phases = []
                heartbeat = threading.Event()
                observed_heartbeat = []

                def phase(name, result):
                    def run(*_args, **_kwargs):
                        phases.append((name, threading.get_ident()))
                        return result
                    return run

                def build(*_args, **_kwargs):
                    phases.append(("planner", threading.get_ident()))
                    observed_heartbeat.append(heartbeat.wait(timeout=0.5))
                    return {"error": False, "status": "ready"}

                request = JsonRequest({"forms": [{}]} if batch else {"form": {}})
                with (
                    patch.object(self.server, "_auto_resource_runtime_block", side_effect=phase("runtime", None)),
                    patch.object(self.server, "_auto_planning_runtime_fingerprint", side_effect=phase("fingerprint", {})),
                    patch("modiff.server.get_local_models", side_effect=phase("inventory", [])),
                    patch("modiff.server.read_auto_resource_history", side_effect=phase("history", {})),
                    patch("modiff.server.build_auto_resource_plan", side_effect=build),
                    patch("modiff.server.build_auto_resource_plans", side_effect=build),
                ):
                    timer = asyncio.get_running_loop().call_later(0.01, heartbeat.set)
                    try:
                        handler = self.server.auto_resource_plans if batch else self.server.auto_resource_plan
                        response = await handler(request)
                    finally:
                        timer.cancel()
                        heartbeat.set()
                self.assertEqual(json.loads(response.text), {"error": False, "status": "ready"})
                self.assertEqual(observed_heartbeat, [True], "HTTP heartbeat was blocked by resource planning")
                self.assertTrue(phases)
                for name, thread_id in phases:
                    self.assertNotEqual(thread_id, loop_thread, f"{name} ran on the HTTP event loop")

    async def test_overlapping_auto_plans_share_inventory_and_leave_a_worker_for_http(self):
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        scanning = asyncio.Event()
        release = threading.Event()
        revision = "first"

        def scan(*, models_only):
            self.assertTrue(models_only)
            loop.call_soon_threadsafe(scanning.set)
            if not release.wait(timeout=10):
                raise TimeoutError("test inventory scan was never released")
            return [{"revision": revision}]

        def build(payload, *, local_models, **kwargs):
            return {"request": payload["key"], "inventory": local_models[0]["revision"]}

        with (
            patch.object(self.server, "_auto_resource_runtime_block", return_value=None),
            patch.object(self.server, "_auto_planning_runtime_fingerprint", return_value={}),
            patch("modiff.server.get_local_models", side_effect=scan) as inventory,
            patch("modiff.server.read_auto_resource_history", return_value={}),
            patch("modiff.server.build_auto_resource_plan", side_effect=build),
            patch("modiff.server.build_auto_resource_plans", side_effect=build),
        ):
            handlers = [self.server.auto_resource_plan, self.server.auto_resource_plans] * 2
            requests = [
                asyncio.create_task(handler(JsonRequest({"key": key})))
                for key, handler in enumerate(handlers)
            ]
            try:
                await asyncio.wait_for(scanning.wait(), timeout=3)
                # File serving also uses the loop's default executor. It must work
                # before the inventory scan finishes, even if a caller goes away.
                requests[0].cancel()
                self.assertEqual(await asyncio.wait_for(asyncio.to_thread(lambda: "served"), timeout=2), "served")
            finally:
                release.set()
                responses = await asyncio.gather(*requests, return_exceptions=True)
            self.assertIsInstance(responses[0], asyncio.CancelledError)
            self.assertEqual([json.loads(r.text) for r in responses[1:]], [
                {"request": key, "inventory": "first"} for key in (1, 2, 3)
            ])
            inventory.assert_called_once()
            revision = "second"
            response = await self.server.auto_resource_plan(JsonRequest({"key": 4}))
            self.assertEqual(json.loads(response.text), {"request": 4, "inventory": "second"})
            self.assertEqual(inventory.call_count, 2)

    def test_auto_planning_counts_only_idle_modiff_reserved_vram_as_reclaimable(self):
        snapshot = hardware_snapshot()
        snapshot["devices"][0]["vram_free"] = 4 * GIB
        snapshot["devices"][0]["torch_vram_free"] = 5 * GIB
        snapshot["torch"]["cuda_memory_free_bytes"] = 5 * GIB
        fingerprint = {
            "fingerprint": "sha256:runtime",
            "resourceFingerprint": "sha256:resource",
            "hardware": snapshot,
        }
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            memory_reserved=lambda _index: 6 * GIB,
            memory_allocated=lambda _index: 4 * GIB,
        )
        self.server.node_cache = {"resident-loader": object()}

        with (
            patch.object(self.server, "_runtime_fingerprint", return_value=fingerprint),
            patch("modiff.server.import_module", return_value=SimpleNamespace(cuda=fake_cuda)),
        ):
            adjusted = self.server._auto_planning_runtime_fingerprint()

        adjusted_device = adjusted["hardware"]["devices"][0]
        self.assertEqual(adjusted_device["vram_free"], 6 * GIB)
        self.assertEqual(adjusted_device["torch_vram_free"], 7 * GIB)
        self.assertEqual(adjusted_device["modiff_reclaimable_vram"], 2 * GIB)
        self.assertEqual(
            adjusted["hardware"]["torch"]["cuda_memory_free_bytes"],
            7 * GIB,
        )
        # The live snapshot remains authoritative and unmodified; the uplift is
        # scoped only to this Auto planning request.
        self.assertEqual(fingerprint["hardware"]["devices"][0]["vram_free"], 4 * GIB)

    def test_auto_planning_invalid_or_fully_allocated_reservation_adds_no_capacity(self):
        fingerprint = {"fingerprint": "raw", "hardware": hardware_snapshot()}
        self.server.node_cache = {"resident-loader": object()}
        for reserved, allocated in ((4 * GIB, 4 * GIB), (4 * GIB, 5 * GIB), (-1, 0), (4 * GIB, -1), (4 * GIB, None)):
            fake_cuda = SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                memory_reserved=lambda _index: reserved,
                memory_allocated=lambda _index: allocated,
            )
            with self.subTest(reserved=reserved, allocated=allocated), patch.object(
                self.server, "_runtime_fingerprint", return_value=fingerprint
            ), patch("modiff.server.import_module", return_value=SimpleNamespace(cuda=fake_cuda)):
                adjusted = self.server._auto_planning_runtime_fingerprint()
            self.assertEqual(adjusted, fingerprint)

    def test_auto_planning_reclaimable_vram_is_capped_at_physical_capacity(self):
        snapshot = hardware_snapshot()
        fingerprint = {"fingerprint": "sha256:runtime", "hardware": snapshot}
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            memory_reserved=lambda _index: 8 * GIB,
            memory_allocated=lambda _index: 0,
        )
        self.server.node_cache = {"resident-loader": object()}

        with (
            patch.object(self.server, "_runtime_fingerprint", return_value=fingerprint),
            patch("modiff.server.import_module", return_value=SimpleNamespace(cuda=fake_cuda)),
        ):
            adjusted = self.server._auto_planning_runtime_fingerprint()

        adjusted_device = adjusted["hardware"]["devices"][0]
        self.assertEqual(adjusted_device["vram_free"], 16 * GIB)
        self.assertEqual(adjusted_device["torch_vram_free"], 16 * GIB)

    def test_shared_gpu_reclaimable_capacity_does_not_shrink_to_dedicated_vram(self):
        snapshot = hardware_snapshot()
        snapshot["devices"][0].update(memory_kind="shared", vram_total=2 * GIB, vram_free=GIB, torch_vram_total=100 * GIB, torch_vram_free=90 * GIB)
        fingerprint = {"fingerprint": "shared", "hardware": snapshot}
        fake_cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, memory_reserved=lambda _: 5 * GIB, memory_allocated=lambda _: 0)
        self.server.node_cache = {"model": object()}
        with patch.object(self.server, "_runtime_fingerprint", return_value=fingerprint), patch("modiff.server.import_module", return_value=SimpleNamespace(cuda=fake_cuda)):
            device = self.server._auto_planning_runtime_fingerprint()["hardware"]["devices"][0]
        self.assertEqual(device["vram_free"], 2 * GIB)
        self.assertEqual(device["torch_vram_free"], 95 * GIB)
        self.assertEqual(snapshot["devices"][0]["torch_vram_free"], 90 * GIB)

    def test_auto_planning_does_not_enter_accelerator_apis_during_active_run(self):
        snapshot = hardware_snapshot()
        fingerprint = {
            "fingerprint": "sha256:cached-execution",
            "resourceFingerprint": "sha256:cached-resource",
            "hardware": copy.deepcopy(snapshot),
        }
        self.server.current_task = {"task_id": "active-run"}
        self.server._last_runtime_fingerprint = copy.deepcopy(fingerprint)
        self.server.node_cache = {"loading-pipeline": object()}

        with (
            patch.object(
                self.server,
                "_runtime_fingerprint",
                side_effect=AssertionError("active planning must use the cached fingerprint"),
            ),
            patch(
                "modiff.server.import_module",
                side_effect=AssertionError("active planning must not enter torch.cuda"),
            ),
        ):
            adjusted = self.server._auto_planning_runtime_fingerprint()

        self.assertEqual(adjusted, fingerprint)

    def test_idle_auto_planning_refreshes_cached_host_memory_without_mutating_identity(self):
        fingerprint = {"fingerprint": "cached", "resourceFingerprint": "resource", "hardware": hardware_snapshot()}
        fingerprint["hardware"]["system"].update(ram_total=128 * GIB, ram_free=16 * GIB, ram_available=72 * GIB)
        self.server._last_runtime_fingerprint = copy.deepcopy(fingerprint)
        for available in (84 * GIB, 4 * GIB):
            with self.subTest(available=available), patch("modiff.hardware.system_memory_snapshot", return_value={
                "total_bytes": 128 * GIB, "free_bytes": 2 * GIB, "available_bytes": available,
            }), patch.object(self.server, "_runtime_fingerprint", side_effect=AssertionError("no full probe")):
                adjusted = self.server._auto_planning_runtime_fingerprint()
            self.assertEqual(adjusted["hardware"]["system"]["ram_available"], available)
            self.assertEqual(adjusted["hardware"]["system"]["ram_free"], 2 * GIB)
            self.assertEqual(adjusted["fingerprint"], "cached")
            self.assertEqual(adjusted["resourceFingerprint"], "resource")
            self.assertEqual(self.server._last_runtime_fingerprint, fingerprint)

    def test_idle_auto_planning_does_not_reuse_stale_ram_when_sampling_fails(self):
        self.server._last_runtime_fingerprint = {"hardware": hardware_snapshot()}
        with patch("modiff.hardware.system_memory_snapshot", side_effect=OSError("probe failed")):
            adjusted = self.server._auto_planning_runtime_fingerprint()
        self.assertIsNone(adjusted["hardware"]["system"].get("ram_available"))

    async def test_auto_plan_forecasts_only_idle_allocator_capacity(self):
        snapshot = hardware_snapshot()
        snapshot["devices"][0]["vram_free"] = 4 * GIB
        snapshot["devices"][0]["torch_vram_free"] = 5 * GIB
        fingerprint = {"fingerprint": "sha256:runtime", "hardware": snapshot}
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            memory_reserved=lambda _index: 6 * GIB,
            memory_allocated=lambda _index: 4 * GIB,
        )
        self.server.node_cache = {"resident-loader": object()}
        request = JsonRequest(
            {"form": {"modelType": "QwenImageModularPipeline", "mode": "text_to_image"}}
        )

        with (
            patch.object(self.server, "_auto_resource_runtime_block", return_value=None),
            patch.object(self.server, "_runtime_fingerprint", return_value=fingerprint),
            patch("modiff.server.import_module", return_value=SimpleNamespace(cuda=fake_cuda)),
            patch("modiff.server.get_local_models", return_value=[]),
            patch("modiff.server.read_auto_resource_history", return_value={}),
            patch(
                "modiff.server.build_auto_resource_plan",
                return_value={"error": False, "status": "ready"},
            ) as build_plan,
        ):
            response = await self.server.auto_resource_plan(request)

        self.assertEqual(json.loads(response.text)["status"], "ready")
        planning_fingerprint = build_plan.call_args.kwargs["runtime_fingerprint"]
        planning_device = planning_fingerprint["hardware"]["devices"][0]
        self.assertEqual(planning_device["vram_free"], 6 * GIB)
        self.assertEqual(planning_device["torch_vram_free"], 7 * GIB)

    async def test_graph_queue_rejects_a_broken_managed_runtime(self):
        runtime_block = {
            "issue": {
                "code": "runtime_profile_mismatch",
                "category": "environment",
                "message": "Managed runtime mismatch.",
            },
            "repairAction": {
                "type": "open_setup",
                "label": "Open Setup",
                "command": "python -m modiff.install --accelerator amd --repair",
            },
            "runtimeProfile": {"execution_ready": False, "status": "mismatch"},
        }
        self.server.queue_task = AsyncMock()

        with patch.object(self.server, "_auto_resource_runtime_block", return_value=runtime_block):
            response = await self.server.graph(JsonRequest({"sid": "unit"}))

        payload = json.loads(response.text)
        self.assertEqual(response.status, 409)
        self.assertEqual(payload["error_code"], "runtime_profile_mismatch")
        self.assertEqual(payload["repair_action"]["type"], "open_setup")
        self.server.queue_task.assert_not_awaited()

    async def test_system_stats_route_returns_normalized_snapshot(self):
        snapshot = hardware_snapshot()
        route_paths = {route.resource.canonical for route in self.server.app.router.routes()}
        self.assertIn("/system_stats", route_paths)

        with patch("modiff.server.get_hardware_snapshot", return_value=copy.deepcopy(snapshot)):
            response = await self.server.system_stats(None)

        payload = json.loads(response.text)
        self.assertEqual(payload["system"], snapshot["system"])
        self.assertEqual(payload["devices"], snapshot["devices"])
        self.assertEqual(payload["default_device"], "cuda:0")

    async def test_gpu_cleanup_refuses_to_clear_nodes_while_task_is_active(self):
        cached_node = object()
        self.server.node_cache = {"active-node": cached_node}
        self.server.current_task = {"task_id": "active-task", "name": "Graph execution"}

        response = await self.server.runtime_gpu_cleanup(None)

        payload = json.loads(response.text)
        self.assertEqual(response.status, 409)
        self.assertTrue(payload["error"])
        self.assertEqual(payload["error_code"], "runtime_cleanup_busy")
        self.assertEqual(payload["task_id"], "active-task")
        self.assertIs(self.server.node_cache["active-node"], cached_node)

    async def test_gpu_cleanup_detaches_both_model_registries_before_destroying_cached_nodes(self):
        cleanup_order = []

        class OrderedNodeCache(dict):
            def clear(self):
                cleanup_order.append("nodes")
                super().clear()

        self.server.node_cache = OrderedNodeCache({"loader": object()})
        with (
            patch("modiff.server.memory_manager.clear", side_effect=lambda: cleanup_order.append("models") or 1),
            patch.object(self.server, "_cuda_memory_snapshot", return_value={"available": False}),
            patch.object(
                self.server,
                "_release_modular_diffusers_components",
                side_effect=lambda: cleanup_order.append("components") or (1, []),
            ),
            patch.object(self.server, "_release_diffusers_offload_cache", return_value=(0, [])),
            patch.object(self.server, "_best_effort_device_cache_clear", return_value=[]),
            patch.object(self.server, "_best_effort_allocator_trim", return_value=(True, [])) as allocator_trim,
            patch("modiff.server.gc.collect", return_value=0),
        ):
            response = await self.server.runtime_gpu_cleanup(None)

        payload = json.loads(response.text)
        self.assertFalse(payload["error"])
        self.assertEqual(cleanup_order, ["models", "components", "nodes"])
        self.assertEqual(payload["released_model_count"], 1)
        self.assertEqual(payload["released_diffusers_component_count"], 1)
        self.assertEqual(payload["released_node_count"], 1)
        self.assertTrue(payload["allocator_trimmed"])
        allocator_trim.assert_called_once_with()

    def test_runtime_fingerprint_exposes_hardware_without_hashing_ram_or_disk(self):
        first_snapshot = hardware_snapshot(ram_total=32 * GIB, cuda=False)
        second_snapshot = hardware_snapshot(ram_total=64 * GIB, cuda=False)
        second_snapshot["disk"]["free_bytes"] = 64 * GIB

        with patch(
            "modiff.server.get_hardware_snapshot",
            side_effect=[copy.deepcopy(first_snapshot), copy.deepcopy(second_snapshot)],
        ) as get_snapshot:
            first = self.server._runtime_fingerprint()
            second = self.server._runtime_fingerprint()

        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertEqual(first["hardware"]["system"]["ram_total"], 32 * GIB)
        self.assertEqual(second["hardware"]["system"]["ram_total"], 64 * GIB)
        self.assertTrue({"packages", "torch", "work_dir", "data_dir", "backendSource", "hardware"}.issubset(first))
        self.assertEqual(first["backendSource"], self.server.backend_source_identity)
        self.assertFalse(first["torch"]["cuda_available"])
        self.assertEqual(
            get_snapshot.call_args_list,
            [
                unittest.mock.call(self.server.data_dir, refresh=True),
                unittest.mock.call(self.server.data_dir, refresh=True),
            ],
        )

    def test_resource_fingerprint_ignores_free_memory_and_deterministic_run_state(self):
        first_snapshot = hardware_snapshot()
        second_snapshot = copy.deepcopy(first_snapshot)
        second_snapshot["devices"][0]["vram_free"] = 4 * GIB
        second_snapshot["devices"][0]["torch_vram_free"] = 5 * GIB
        third_snapshot = copy.deepcopy(second_snapshot)
        third_snapshot["torch"]["deterministic_algorithms"] = True
        third_snapshot["torch"]["cudnn_deterministic"] = True

        with patch(
            "modiff.server.get_hardware_snapshot",
            side_effect=[first_snapshot, second_snapshot, third_snapshot],
        ):
            first = self.server._runtime_fingerprint()
            second = self.server._runtime_fingerprint()
            third = self.server._runtime_fingerprint()

        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertNotEqual(second["fingerprint"], third["fingerprint"])
        self.assertEqual(first["resourceFingerprint"], second["resourceFingerprint"])
        self.assertEqual(second["resourceFingerprint"], third["resourceFingerprint"])
        legacy_identity = {key: first[key] for key in ("packages", "work_dir", "data_dir")}
        legacy_identity["torch"] = {
            key: value for key, value in first["torch"].items()
            if key not in {"cuda_memory_free_bytes", "cudnn_deterministic", "cudnn_benchmark", "deterministic_algorithms"}
        }
        legacy_hash = hashlib.sha256(json.dumps(legacy_identity, sort_keys=True, default=str).encode()).hexdigest()
        self.assertNotEqual(first["resourceFingerprint"], f"sha256:{legacy_hash}")
        legacy_identity["peakMeasurementVersion"] = 2
        current_hash = hashlib.sha256(json.dumps(legacy_identity, sort_keys=True, default=str).encode()).hexdigest()
        self.assertEqual(first["resourceFingerprint"], f"sha256:{current_hash}")


class PreflightHardwareTests(unittest.TestCase):
    def test_diffusers_package_status_does_not_probe_optional_runtime_symbols(self):
        class CleanBaseDiffusers:
            __version__ = "0.40.0.dev0"

            def __getattr__(self, name):
                if name == "AceStepPipeline":
                    raise AssertionError("optional-dependent pipeline symbol must not be probed")
                raise AttributeError(name)

        with (
            patch("modiff.preflight.metadata.version", return_value="0.40.0.dev0"),
            patch("modiff.preflight.importlib.import_module", return_value=CleanBaseDiffusers()),
        ):
            status = preflight.package_status("diffusers", "diffusers")

        self.assertTrue(status["available"])
        self.assertNotIn("error", status)

    def test_package_import_failure_cannot_remain_available(self):
        with (
            patch("modiff.preflight.metadata.version", return_value="1.0.0"),
            patch("modiff.preflight.importlib.import_module", side_effect=RuntimeError("broken import")),
        ):
            status = preflight.package_status("example", "example")

        self.assertFalse(status["available"])
        self.assertEqual(status["error"], "broken import")

    def test_report_adds_hardware_and_preserves_torch_human_summary(self):
        snapshot = hardware_snapshot()
        checks = []

        def package_status(module_name, distribution_name, import_check=True):
            checks.append((module_name, import_check))
            return {
                "module": module_name,
                "distribution": distribution_name,
                "available": True,
                "importChecked": import_check,
                "import_ms": 1,
                "version": "unit-test",
            }

        args = SimpleNamespace(check_port=65534, full=True)
        with (
            patch("modiff.preflight.package_status", side_effect=package_status),
            patch("modiff.preflight.get_hardware_snapshot", return_value=copy.deepcopy(snapshot)),
            patch(
                "modiff.preflight.runtime_profile",
                return_value={"execution_ready": True, "issues": [], "status": "ready"},
            ),
            patch("modiff.preflight.port_in_use", return_value=False),
        ):
            report = preflight.build_report(args)

        torch_status = next(item for item in report["packages"]["required"] if item["module"] == "torch")
        self.assertEqual(report["hardware"], snapshot)
        self.assertEqual(torch_status["cuda_device_name"], "Mock CUDA")
        self.assertTrue(torch_status["cuda_available"])
        self.assertEqual(
            [item["module"] for item in report["packages"]["required"] if item["module"] in {"transformers", "peft"}],
            ["transformers", "peft"],
        )
        self.assertIn(("transformers", True), checks)
        self.assertIn(("peft", True), checks)
        self.assertEqual(
            report["namespace"],
            {
                "productName": "MoDiff",
                "canonicalPackage": "modiff",
                "canonicalPreflightCommand": "python -m modiff.preflight",
            },
        )

        output = io.StringIO()
        with redirect_stdout(output):
            preflight.print_human(report)
        self.assertIn(
            "Torch: unit-test CUDA available (Mock CUDA); XPU not available; MPS not available",
            output.getvalue(),
        )
        self.assertIn("Namespace: use python -m modiff.preflight", output.getvalue())

    def test_report_fails_when_managed_runtime_profile_is_broken(self):
        snapshot = hardware_snapshot(cuda=False)

        def package_status(module_name, distribution_name, import_check=True):
            return {
                "module": module_name,
                "distribution": distribution_name,
                "available": True,
                "importChecked": import_check,
                "version": "unit-test",
            }

        profile = {
            "execution_ready": False,
            "status": "repair-required",
            "repair_required": True,
            "repair_command": "python -m modiff.install --accelerator cpu --repair",
            "issues": [
                {
                    "code": "runtime-contract-drift",
                    "severity": "error",
                    "message": "The reviewed CPU runtime inputs changed after installation.",
                }
            ],
        }
        args = SimpleNamespace(check_port=65534, full=False)
        with (
            patch("modiff.preflight.package_status", side_effect=package_status),
            patch("modiff.preflight.get_hardware_snapshot", return_value=copy.deepcopy(snapshot)),
            patch("modiff.preflight.runtime_profile", return_value=profile),
            patch("modiff.preflight.port_in_use", return_value=False),
        ):
            report = preflight.build_report(args)

        self.assertFalse(report["ready"])
        self.assertTrue(report["error"])
        self.assertEqual(report["runtimeProfile"], profile)
        self.assertIn("changed after installation", report["issues"][0])

        output = io.StringIO()
        with redirect_stdout(output):
            preflight.print_human(report)
        self.assertIn("Runtime profile: repair-required", output.getvalue())
        self.assertIn(profile["repair_command"], output.getvalue())


if __name__ == "__main__":
    unittest.main()
