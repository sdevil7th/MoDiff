# Derived from cubiq/Mellon@5fd242921d13bff9fb03f4de405fdd39c2335e1f; modified by MoDiff.
import logging
import asyncio
import math
import errno
from aiohttp import web, WSMsgType
from aiohttp.web_fileresponse import CONTENT_TYPES as AIOHTTP_CONTENT_TYPES
from aiohttp_cors import setup as cors_setup, ResourceOptions
import mimetypes

mimetypes.add_type("image/webp", ".webp")
AIOHTTP_CONTENT_TYPES.add_type("image/webp", ".webp")

logging.getLogger("asyncio").setLevel(logging.WARNING)
from functools import partial
from importlib import import_module, metadata
import os
import platform
import base64
import csv
import hashlib
import html
import ipaddress
import io
import inspect
import json
import nanoid
import random
import re
import shutil
import stat
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from utils.paths import list_files
from modiff.web_bridge import register_web_bridge
from pathlib import Path
import sys
import traceback
import time
import gc
from urllib.parse import quote, unquote, unquote_to_bytes, urlparse, parse_qs
from copy import deepcopy
from modiff.block_definition_v2 import validate_user_store_block_definition_v2
from modiff.backend_source_identity import process_backend_source_identity
from modiff.execution_input_provenance import (
    apply_resolved_execution_inputs,
    build_resolved_execution_inputs,
    bind_generation_input_origins,
)
from modiff.studio_persistence_lock import STUDIO_PERSISTENCE_LOCK
from modiff.field_metadata import is_metadata_field_action, metadata_field_callback
from modiff.hf_cache_layout import HuggingFaceCacheLayoutError
from modiff.path_identifiers import (
    data_path_identifier,
    is_data_path_identifier,
    resolve_data_path_identifier,
    resolve_managed_path_identifier,
)
from modiff.disk_activity import DiskActivitySampler
from modiff.execution_power import prevent_idle_sleep
from modiff.preflight import PACKAGE_CHECKS, validate_package_capabilities
from modiff.supervisor_control import compact_task_history, _write_json_atomic
from modiff.template_gallery import (
    TEMPLATE_GALLERY_SOURCE_PATH,
    TemplateGalleryError,
    fetch_template_gallery_contract,
    install_template_gallery,
    load_template_gallery_source,
    plan_template_gallery_install,
    template_gallery_destination_present,
    verify_template_gallery_tree,
)

logger = logging.getLogger("modiff")
WEBSOCKET_SEND_TIMEOUT_SECONDS = 5.0

SUPERVISED_RESTART_EXIT_CODE = 75
SUPPORTED_AUDIO_DOWNLOAD_SAMPLE_RATES = {44100, 48000, 88200, 96000}
DEFAULT_CLIENT_MAX_SIZE = 1024**3
MAX_WORKFLOW_SHARE_MEDIA_BYTES = 256 * 1024 * 1024
TEMPLATE_GALLERY_ROOT = Path("web/template-gallery")
MAX_PREVIEW_IMAGE_PIXELS = 40_000_000
_PREVIEW_IMAGE_FORMATS = {
    "jpeg": ("JPEG", "image/jpeg"),
    "jpg": ("JPEG", "image/jpeg"),
    "png": ("PNG", "image/png"),
    "webp": ("WEBP", "image/webp"),
    "bmp": ("BMP", "image/bmp"),
    "ico": ("ICO", "image/x-icon"),
    "gif": ("GIF", "image/gif"),
    "tiff": ("TIFF", "image/tiff"),
}


def render_image_preview(file_path, width=0, height=0, format_id="jpeg", quality=95):
    """Decode and resize a bounded image for the async preview route."""

    from PIL import Image, ImageOps
    from utils.image import cover

    descriptor = _PREVIEW_IMAGE_FORMATS.get(str(format_id).lower())
    if descriptor is None:
        raise ValueError(f"Unsupported preview image format: {format_id}.")
    pillow_format, content_type = descriptor
    try:
        with Image.open(file_path) as opened:
            pixel_count = int(opened.width) * int(opened.height)
            if pixel_count > MAX_PREVIEW_IMAGE_PIXELS:
                raise ValueError(
                    f"The image is too large to preview safely ({pixel_count:,} pixels; "
                    f"limit {MAX_PREVIEW_IMAGE_PIXELS:,})."
                )
            opened.load()
            image = ImageOps.exif_transpose(opened).copy()
    except Image.DecompressionBombError as error:
        raise ValueError("The image exceeds Pillow's safe decompression limit.") from error

    requested_width = int(width)
    requested_height = int(height)
    if requested_width > 0 or requested_height > 0:
        requested_width = min(2048, requested_width) if requested_width > 0 else min(2048, requested_height)
        requested_height = min(2048, requested_height) if requested_height > 0 else min(2048, requested_width)
    else:
        requested_width = min(2048, image.width)
        requested_height = min(2048, image.height)

    if requested_width != image.width or requested_height != image.height:
        image = cover(image, requested_width, requested_height, resample="BICUBIC")
    if image.mode != "RGB" and pillow_format in {"JPEG", "BMP", "ICO"}:
        image = image.convert("RGB")

    output = io.BytesIO()
    save_options = {"format": pillow_format}
    if pillow_format in {"JPEG", "WEBP"}:
        save_options["quality"] = max(1, min(100, int(quality)))
    image.save(output, **save_options)
    return output.getvalue(), content_type


def is_hidden_path(path):
    """Return dotfile or native Windows hidden-attribute state."""

    if path.name.startswith("."):
        return True
    file_attributes = getattr(path.stat(), "st_file_attributes", 0)
    hidden_attribute = getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0)
    return bool(hidden_attribute and file_attributes & hidden_attribute)


def parse_audio_download_sample_rate(value):
    if value in (None, ""):
        return None
    try:
        sample_rate = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Audio download sample rate must be an integer.") from exc
    if sample_rate not in SUPPORTED_AUDIO_DOWNLOAD_SAMPLE_RATES:
        supported = ", ".join(str(rate) for rate in sorted(SUPPORTED_AUDIO_DOWNLOAD_SAMPLE_RATES))
        raise ValueError(f"Audio download sample rate must be one of: {supported}.")
    return sample_rate


def resample_wav_bytes(body, target_sample_rate):
    """Return WAV bytes whose encoded sample rate matches the requested export rate."""
    from math import gcd

    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    source = io.BytesIO(bytes(body))
    source_sample_rate, samples = wavfile.read(source)
    source_sample_rate = int(source_sample_rate)
    target_sample_rate = int(target_sample_rate)
    if source_sample_rate == target_sample_rate:
        return bytes(body)

    divisor = gcd(source_sample_rate, target_sample_rate)
    resampled = resample_poly(
        samples.astype(np.float64),
        target_sample_rate // divisor,
        source_sample_rate // divisor,
        axis=0,
    )
    if np.issubdtype(samples.dtype, np.integer):
        limits = np.iinfo(samples.dtype)
        resampled = np.clip(np.rint(resampled), limits.min, limits.max).astype(samples.dtype)
    else:
        resampled = resampled.astype(samples.dtype)

    output = io.BytesIO()
    wavfile.write(output, target_sample_rate, resampled)
    return output.getvalue()


def audio_download_filename(filename, sample_rate):
    path = Path(str(filename or "MoDiff-audio.wav"))
    label = {
        44100: "44.1kHz",
        48000: "48kHz",
        88200: "88.2kHz",
        96000: "96kHz",
    }[int(sample_rate)]
    suffix = path.suffix if path.suffix.lower() == ".wav" else ".wav"
    return f"{path.stem}-{label}{suffix}"


def _file_descriptor_exhaustion(error):
    """Find OS/native descriptor exhaustion even when a loader masks its cause."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if (
            isinstance(error, OSError) and error.errno in {errno.EMFILE, errno.ENFILE}
        ) or "too many open files" in str(error).lower():
            return True
        error = getattr(error, "__cause__", None) or getattr(error, "__context__", None)
    return False


def _windows_disk_group_reload_failed(chain):
    """Recognize the pinned disk read, even when NodeBase wraps its exception."""
    if sys.platform != "win32":
        return False
    for error in chain:
        if (type(error) is not RuntimeError or
                str(error).partition("\n")[0] != "Attempted to access the data pointer on an invalid python storage."):
            continue
        # The same storage error outside a disk group is not evidence of this
        # failure. Inspect the actual call chain without importing model code.
        for frame, _ in traceback.walk_tb(error.__traceback__):
            if (frame.f_globals.get("__name__") == "safetensors.torch"
                    and frame.f_code.co_name == "load_file"
                    and frame.f_back is not None
                    and frame.f_back.f_globals.get("__name__") == "diffusers.hooks.group_offloading"
                    and frame.f_back.f_code.co_qualname == "ModuleGroup._onload_from_disk"):
                return True
    return False


def classify_hf_download_error(error: Exception) -> tuple[int, str, str, bool]:
    """Map Hub failures to stable, actionable API errors without discarding cache data."""
    if _file_descriptor_exhaustion(error):
        return (
            503,
            "huggingface_file_descriptor_limit",
            "The backend exhausted its open-file limit. Raise the process/service limit and "
            "investigate descriptor use before retrying the preserved download.",
            False,
        )
    name = error.__class__.__name__.lower()
    message = str(error)
    status_code = getattr(getattr(error, "response", None), "status_code", None)
    # Hugging Face's RepositoryNotFoundError text includes a generic suggestion
    # about private or gated repositories. Classify the concrete 404/name first
    # so a misspelled or retired repo is not incorrectly shown as "Add HF token".
    if "repositorynotfound" in name or status_code == 404:
        return (404, "huggingface_repo_not_found", "The Hugging Face repository was not found or is private.", False)
    if status_code in {401, 403} or "gatedrepo" in name:
        return (
            403,
            "huggingface_access_required",
            "Hugging Face access is required. Accept the repository license, then add a read token in Model Manager and retry.",
            False,
        )
    if isinstance(error, (TimeoutError, ConnectionError)) or status_code in {408, 429, 500, 502, 503, 504}:
        return (503, "huggingface_network_error", f"Download interrupted by a retryable Hub error: {message}", True)
    return (500, "huggingface_download_failed", message, True)


_PHASE_PROGRESS_FIELDS = (
    "current_step", "total_steps", "elapsed_seconds", "average_step_seconds",
    "eta_seconds", "component", "shard_current", "shard_total",
)


def node_execution_phase(module: str, action: str) -> str:
    name = f"{module}.{action}".lower()
    if "load" in name:
        return "loading"
    if "encode" in name or "embedding" in name:
        return "encoding"
    if "denoise" in name or "generate" in name or "inpaint" in name or "outpaint" in name:
        # OutpaintCanvas and similar data suppliers can be reused while a
        # downstream sampler produces a fresh image for a different seed.
        from modiff.workflow_auto_values import DATA_ACTIONS, DATA_MODULES
        if module in DATA_MODULES or (module, action) in DATA_ACTIONS:
            return "unknown"
        return "denoising"
    if "decode" in name:
        return "decoding"
    if "save" in name or "export" in name:
        return "export"
    if "preview" in name:
        return "previewing"
    return "unknown"


def node_execution_message(module: str, action: str, phase: str) -> str:
    name = f"{module}.{action}"
    if phase == "loading":
        return f"Loading {name}"
    if phase == "encoding":
        return f"Encoding {name}"
    if phase == "denoising":
        return f"Running {name}"
    if phase == "decoding":
        return f"Decoding {name}"
    if phase == "export":
        return f"Exporting {name}"
    if phase == "previewing":
        return f"Previewing {name}"
    return f"Running {name}"


def node_execution_weight(module: str, action: str) -> float:
    phase = node_execution_phase(module, action)
    if phase == "denoising":
        return 8.0
    if phase in {"encoding", "decoding"}:
        return 2.0
    if phase == "loading":
        return 1.5
    if phase in {"saving", "previewing"}:
        return 0.5
    return 1.0


def is_image_data_type(data_type):
    if data_type == "image":
        return True
    if isinstance(data_type, (list, tuple, set)):
        return any(item == "image" for item in data_type)
    return False


def is_cache_servable_data_type(data_type):
    if is_image_data_type(data_type):
        return True
    if isinstance(data_type, str):
        return data_type in {"audio", "video", "text"} or data_type.startswith("str")
    if isinstance(data_type, (list, tuple, set)):
        return any(
            item in {"audio", "video", "text"}
            or (isinstance(item, str) and item.startswith("str"))
            for item in data_type
        )
    return False


def image_dimensions(value):
    width = getattr(value, "width", None)
    height = getattr(value, "height", None)
    if isinstance(width, int) and isinstance(height, int):
        return width, height
    return None, None


def cache_media_url(node_id, field_key, index):
    """Keep document-local node and field identities in single URL segments."""
    return f"/cache/{quote(str(node_id), safe='')}/{quote(str(field_key), safe='')}/{index}"


def cache_image_artifact(node_id, field_key, index, url, value, image_format):
    mime_type = f"image/{str(image_format or 'WEBP').lower()}"
    width, height = image_dimensions(value)
    filename = f"modiff-{node_id}-{field_key}-{index}.{str(image_format or 'WEBP').lower()}"
    return {
        "url": url,
        "nodeId": node_id,
        "fieldKey": field_key,
        "index": index,
        "mimeType": mime_type,
        "filename": filename,
        "width": width,
        "height": height,
        "source": "cache",
    }


def attach_run_identity_to_artifact(artifact, *, task_id=None, attempt_index=None, runtime_hints=None):
    if not isinstance(artifact, dict):
        return artifact
    if task_id is not None:
        artifact["task_id"] = task_id
    if attempt_index is not None:
        artifact["attempt_index"] = attempt_index
    if isinstance(runtime_hints, dict):
        client_run_id = runtime_hints.get("clientRunId")
        run_input_hash = runtime_hints.get("runInputHash")
        if client_run_id:
            artifact["client_run_id"] = client_run_id
        if run_input_hash:
            artifact["run_input_hash"] = run_input_hash
    return artifact


def file_backed_media_preview(value):
    """Return a browser URL for a file-backed media output.

    UI audio/video fields whose source is a string path must point at the file
    route. Sending them through /cache serves the path itself as text because
    the source field's declared type is ``str``.
    """
    if not isinstance(value, (str, os.PathLike)):
        return None
    value = os.fspath(value)
    if value.startswith(("http://", "https://", "data:", "blob:", "/file?")):
        return value
    return f"/file?file={quote(value, safe='')}&t={time.time()}"


def byte_range_response(request, body, *, content_type, charset=None, filename=None):
    """Serve generated in-memory media with single-range HTTP semantics.

    Browser media controls seek by requesting a byte range. Returning the
    entire cached WAV with ``200`` makes Chromium briefly move the playhead and
    then snap back because the resource has no seekable range.
    """
    body = bytes(body)
    total_length = len(body)
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
        "Expires": "0",
    }
    if filename:
        headers["Content-Disposition"] = f'inline; filename="{filename}"'

    range_header = request.headers.get("Range")
    if not range_header:
        headers["Content-Length"] = str(total_length)
        return web.Response(
            body=body,
            content_type=content_type,
            charset=charset,
            headers=headers,
        )

    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match or total_length == 0:
        headers["Content-Range"] = f"bytes */{total_length}"
        return web.Response(status=416, headers=headers)

    start_text, end_text = match.groups()
    if not start_text and not end_text:
        headers["Content-Range"] = f"bytes */{total_length}"
        return web.Response(status=416, headers=headers)

    if start_text:
        start = int(start_text)
        if start >= total_length:
            headers["Content-Range"] = f"bytes */{total_length}"
            return web.Response(status=416, headers=headers)
        end = total_length - 1 if not end_text else min(int(end_text), total_length - 1)
        if end < start:
            headers["Content-Range"] = f"bytes */{total_length}"
            return web.Response(status=416, headers=headers)
    else:
        suffix_length = int(end_text)
        if suffix_length <= 0:
            headers["Content-Range"] = f"bytes */{total_length}"
            return web.Response(status=416, headers=headers)
        start = max(total_length - suffix_length, 0)
        end = total_length - 1

    partial = body[start : end + 1]
    headers["Content-Range"] = f"bytes {start}-{end}/{total_length}"
    headers["Content-Length"] = str(len(partial))
    return web.Response(
        status=206,
        body=partial,
        content_type=content_type,
        charset=charset,
        headers=headers,
    )


from modiff.config import CONFIG
from modiff.controlled_artifacts import controlled_artifact_receipts_from_graph
from modiff.diffusers_offload import (
    default_offload_root,
    OFFLOAD_MODE_GROUP_CPU,
    OFFLOAD_MODE_GROUP_DISK,
    OFFLOAD_MODE_MODEL_CPU,
    OFFLOAD_MODE_NONE,
    OFFLOAD_MODE_SEQUENTIAL_CPU,
)
from modiff.diffusers_profiles import (
    QWEN_IMAGE_2512_PREQUANTIZED_REPO,
    VERIFIED_REPAIR_SOURCES,
    execution_profiles_for_execution,
    optional_runtime_profile_ids_for_execution,
    public_execution_profiles,
    public_experimental_pipelines,
)
from modiff.hardware import (
    format_hardware_summary, get_hardware_snapshot, is_device_option_field, legacy_torch_status, resolve_device_option,
)
from modiff.runtime_telemetry import active_accelerator_snapshot, accelerator_cuda_diagnostic
from modiff.huggingface_node_library import reviewed_huggingface_node_library
from modiff.registered_block_v2_catalog import registered_block_v2_catalog_entry, registered_block_v2_interfaces
from modiff.huggingface_cluster_runtime import (
    qualify_huggingface_cluster_auto_authority,
    qualify_huggingface_cluster_expert_runtime,
)
from modiff.modular_conditional_contracts import reviewed_modular_conditional_collection
from modiff.modular_composition import rebuild_reviewed_modular_composition
from modiff.runtime_profile import runtime_profile
from modiff.attention_observation import SCOPED_ATTENTION_BACKENDS
from modiff.auto_resource import (
    AUTO_RESOURCE_SCHEMA_VERSION,
    PROVEN_PROOF_STATUSES,
    artifact_cache_status,
    auto_resource_pair_is_declared,
    build_auto_resource_plan,
    build_auto_resource_plans,
    clear_auto_resource_history,
    matching_auto_resource_success_history,
    read_auto_resource_history,
    record_auto_resource_failure,
    record_auto_resource_success,
)
from modiff.workflow_auto_resource import build_workflow_auto_plan, workflow_graph_hash
from modiff.model_artifact_catalog import (
    IMMUTABLE_HUB_REVISION,
    catalog_revision,
    public_model_artifact_catalog,
    refreshed_hub_metadata,
)
from modiff.optimization_packages import (
    activate_optional_runtime_environment,
    activate_environment as activate_optimization_environment,
    install_optional_runtime,
    install_capability as install_optimization_capability,
    optimization_selections_from_graph,
    probe_capability as probe_optimization_capability,
    public_catalog as public_optimization_catalog,
    public_optional_runtime_catalog,
    qualify_receipt as qualify_optimization_receipt,
    read_receipts as read_optimization_receipts,
    record_workload_observation as record_optimization_workload_observation,
    record_workload_baseline as record_optimization_workload_baseline,
    rollback_environment as rollback_optimization_environment,
    rollback_optional_runtime_environment,
    reset_optional_runtime_to_base,
    set_capability_enabled as set_optimization_capability_enabled,
    workload_key_for_form as optimization_workload_key_for_form,
    validate_optional_runtime_activation_request,
    validate_optional_runtime_install_request,
)
from modiff.runtime_overlays import (
    OverlayCancelled,
    OverlayInstallBusy,
    cancel_install as cancel_runtime_install,
    release_install as release_runtime_install,
    reserve_install as reserve_runtime_install,
)
from modiff.optional_runtimes import public_optional_runtime_profiles
from modiff.optional_runtime_execution import (
    assert_optional_runtime_ready,
    field_action_optional_runtime_requirement,
    graph_optional_runtime_requirement,
    loader_optional_runtime_requirement,
    optional_runtime_blocker_payload,
    optional_runtime_requirement_blocks_execution,
    optional_runtime_requirement_for_execution,
)
from modiff.studio_execution_specs import (
    SOURCE_CONTROL_KINDS,
    ACE_STEP_DIFFUSERS_FILES,
    FLUX_FILL_DIFFUSERS_FILES,
    FLUX_KONTEXT_DIFFUSERS_FILES,
    LTX_VIDEO_DIFFUSERS_FILES,
    QWEN_IMAGE_2512_DIFFUSERS_FILES,
    QWEN_IMAGE_EDIT_2511_DIFFUSERS_FILES,
    QWEN_IMAGE_EDIT_DIFFUSERS_FILES,
    QWEN_IMAGE_LAYERED_DIFFUSERS_FILES,
    WAN_T2V_1_3B_DIFFUSERS_FILES,
    WAN_VACE_1_3B_DIFFUSERS_FILES,
    Z_IMAGE_DIFFUSERS_FILES,
    reviewed_repository_download_files,
    assert_studio_execution_graph,
    studio_capability_definitions,
    studio_execution_spec_for_pair,
    studio_model_dependencies_for_pair,
    studio_model_requirements_for_pair,
    validate_studio_execution_specs,
)
from modiff.model_artifact_catalog import require_catalog_revision
from modiff.model_storage import inspect_model_storage, storage_capacity
from modiff.hf_cache_deletion import (
    HfCacheDeletionPlanError,
    build_hf_cache_deletion_plan,
    parse_revision_hashes,
)
from modiff.hf_incomplete_cleanup import (
    HfIncompleteCleanupError,
    build_hf_incomplete_cleanup_plan,
    cleanup_hf_incomplete_files,
)
from modiff.task_template_contracts import (
    TASK_TEMPLATE_CONTRACT_SCHEMA_VERSION,
    build_task_template_contracts,
)
from modiff.modelstore import modelstore
from modules import MODULE_MAP
from modiff.custom_extension_api import CustomExtensionAPI
from modiff.service_api import ServiceAPI
from utils.huggingface import (
    cleanup_interrupted_hub_download_files,
    delete_model,
    download_hub_model,
    get_cache_diagnostics,
    get_local_models,
    plan_hub_model_download,
    model_download_cache_root,
    search_hub,
    validate_hf_repo_id,
)
from utils.memory_menager import memory_manager
from utils.torch_utils import reset_memory_stats, get_memory_stats

MODULAR_OFFLOAD_SUPPORT = {
    "default": OFFLOAD_MODE_MODEL_CPU,
    "lowVram": OFFLOAD_MODE_MODEL_CPU,
    "emergency": OFFLOAD_MODE_GROUP_DISK,
    "modes": [OFFLOAD_MODE_NONE, OFFLOAD_MODE_MODEL_CPU, OFFLOAD_MODE_GROUP_CPU, OFFLOAD_MODE_GROUP_DISK],
}

QWEN_MODULAR_OFFLOAD_SUPPORT = {
    "default": OFFLOAD_MODE_MODEL_CPU,
    "lowVram": OFFLOAD_MODE_MODEL_CPU,
    "emergency": OFFLOAD_MODE_GROUP_DISK,
    "modes": [
        OFFLOAD_MODE_NONE,
        OFFLOAD_MODE_MODEL_CPU,
        OFFLOAD_MODE_SEQUENTIAL_CPU,
        OFFLOAD_MODE_GROUP_CPU,
        OFFLOAD_MODE_GROUP_DISK,
    ],
}

# Runtime-hint copies are persisted and included in task events, so these
# execution selectors must be primitive, bounded, and drawn from the same
# closed vocabularies as the generic Diffusers runtime nodes. Keep these
# values local instead of importing modules.DiffusersRuntime during server
# startup; that module owns model-runtime imports which remain lazy.
RUNTIME_ATTENTION_BACKENDS = {
    "auto",
    *SCOPED_ATTENTION_BACKENDS,
    "native",
    "_native_flash",
    "_native_efficient",
    "_native_math",
    "_native_cudnn",
    "flex",
    "flash",
    "flash_hub",
    "flash_varlen",
    "flash_varlen_hub",
    "flash_4_hub",
    "_flash_3",
    "_flash_varlen_3",
    "_flash_3_hub",
    "_flash_3_varlen_hub",
    "sage",
    "sage_hub",
    "sage_varlen",
    "xformers",
}
RUNTIME_DENOISER_CACHE_MODES = {
    "none",
    "first_block",
    "magcache",
    "taylorseer",
    "pab",
    "fastercache",
    "text_kv",
}
RUNTIME_DEVICE_MAPS = {
    "none",
    "cuda",
    "auto",
    "balanced",
    "balanced_low_0",
    "cpu",
    "manual",
}

DIRECT_OFFLOAD_SUPPORT = {
    "default": OFFLOAD_MODE_MODEL_CPU,
    "lowVram": OFFLOAD_MODE_MODEL_CPU,
    "emergency": OFFLOAD_MODE_GROUP_DISK,
    "modes": [
        OFFLOAD_MODE_NONE,
        OFFLOAD_MODE_MODEL_CPU,
        OFFLOAD_MODE_SEQUENTIAL_CPU,
        OFFLOAD_MODE_GROUP_CPU,
        OFFLOAD_MODE_GROUP_DISK,
    ],
}

QWEN_IMAGE_EDIT_INPAINT_CONTRACT = {
    "available": True,
    "status": "supported",
    "reason": "Qwen Image Edit inpaint is available through the generic modules.DiffusersImage LoadPipeline -> Inpaint contract. Outpaint additionally uses the model-neutral Outpaint Canvas node to build the expanded image and boundary mask.",
    "source": "modules.DiffusersImage.Inpaint",
    "checkedInputs": {
        "loader": ["model_id", "dtype", "device", "auto_offload", "offload_mode", "quant_config"],
        "outpaint": [
            "image",
            "width",
            "height",
            "left",
            "right",
            "top",
            "bottom",
            "overlap",
            "feather",
            "fill_color",
            "canvas",
            "mask_image",
        ],
        "inpaint": [
            "pipeline",
            "image",
            "mask_image",
            "prompt",
            "negative_prompt",
            "true_cfg_scale",
            "strength",
            "num_inference_steps",
        ],
    },
    "missingInputs": [],
}

QWEN_IMAGE_EDIT_PLUS_INPAINT_CONTRACT = {
    "available": False,
    "status": "blocked",
    "reason": "Qwen Image Edit Plus does not yet have a confirmed native mask, mask_image, or masked_image_latents execution contract in MoDiff.",
    "source": "modules.ModularDiffusers.modular_utils.QWEN_IMAGE_EDIT_PLUS_NODE_SPECS",
    "checkedInputs": {
        "denoise": ["embeddings", "seed", "num_inference_steps", "guidance_scale", "image_latents"],
        "vae_encoder": ["image"],
        "text_encoder": ["prompt", "negative_prompt", "image"],
    },
    "missingInputs": ["mask", "mask_image", "masked_image_latents"],
}


class MissingConnectedOutputError(RuntimeError):
    pass


class _RuntimeCleanupSnapshotUnavailable(ValueError):
    pass


STUDIO_MODEL_CAPABILITIES = {
    "ZImageModularPipeline": {
        "modelType": "ZImageModularPipeline",
        "label": "Z-Image Turbo",
        "displayName": "Z-Image-Turbo",
        "family": "Z-Image",
        "defaultRepo": "Tongyi-MAI/Z-Image-Turbo",
        "downloadFiles": Z_IMAGE_DIFFUSERS_FILES,
        "artifactLabel": "Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 1024, "height": 1024, "aspectRatio": "1:1"},
        "recommendedSteps": 8,
        "recommendedGuidance": 1,
        "guidanceLabel": "Guidance",
        "supportsNegativePrompt": True,
        "supportsImageInput": True,
        "supportsMask": False,
        "supportsMultiImage": False,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": True,
        "offloadSupport": QWEN_MODULAR_OFFLOAD_SUPPORT,
        "lowVram": {"dtype": "bfloat16", "autoOffload": True, "offloadMode": OFFLOAD_MODE_MODEL_CPU, "steps": 8},
        "modes": ["text_to_image", "edit_image"],
        "modeRequirements": {
            "edit_image": {
                "requiredImages": ["referenceImages"],
                "note": "Requires one source image for image-to-image transformation.",
            }
        },
        "revisionCandidates": [
            require_catalog_revision(
                "Tongyi-MAI/Z-Image-Turbo",
                model_type="ZImageModularPipeline",
            )
        ],
        "executionStatus": "supported",
    },
    "QwenImageModularPipeline": {
        "modelType": "QwenImageModularPipeline",
        "label": "Qwen-Image-2512",
        "displayName": "Qwen-Image-2512",
        "family": "Qwen Image",
        "defaultRepo": "Qwen/Qwen-Image-2512",
        "downloadFiles": QWEN_IMAGE_2512_DIFFUSERS_FILES,
        "artifactLabel": "bfloat16 Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 1024, "height": 1024, "aspectRatio": "1:1"},
        "recommendedSteps": 50,
        "recommendedGuidance": 4.5,
        "guidanceLabel": "Guidance",
        "supportsImageInput": True,
        "supportsMask": True,
        "supportsMultiImage": False,
        "supportsControlImage": True,
        "supportsLayers": False,
        "supportsLora": True,
        "offloadSupport": QWEN_MODULAR_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "quantizationMode": "bnb_4bit",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_MODEL_CPU,
            "steps": 28,
        },
        "modes": [
            "text_to_image",
            "edit_image",
            "inpaint",
            "control_image",
            "image_to_image",
            "inpainting",
            "control_edit_image",
            "control_inpaint",
        ],
        "executionStatus": "supported_with_model",
        "additionalRequirements": studio_model_requirements_for_pair(
            "QwenImageModularPipeline", "control_image"
        ),
        "modeRequirements": {
            "edit_image": {
                "requiredImages": ["referenceImages"],
                "note": "Requires one source image for image-to-image transformation.",
            },
            "inpaint": {
                "requiredImages": ["referenceImages", "maskImage"],
                "note": "Requires one source image and one mask image for inpainting.",
            },
            "control_image": {
                "modelRequirements": studio_model_requirements_for_pair(
                    "QwenImageModularPipeline", "control_image"
                ),
                "requiredImages": ["controlImage"],
                "note": "Requires the Qwen ControlNet Union model plus one control image.",
            },
            "image_to_image": {
                "requiredImages": ["referenceImages"],
                "note": "Requires one source image for the exact Modular Diffusers image2image workflow.",
            },
            "inpainting": {
                "requiredImages": ["referenceImages", "maskImage"],
                "note": "Requires one source image and one mask for the exact Modular Diffusers inpainting workflow.",
            },
            "control_edit_image": {
                "modelRequirements": studio_model_requirements_for_pair(
                    "QwenImageModularPipeline", "control_edit_image"
                ),
                "requiredImages": ["referenceImages", "controlImage"],
            },
            "control_inpaint": {
                "modelRequirements": studio_model_requirements_for_pair(
                    "QwenImageModularPipeline", "control_inpaint"
                ),
                "requiredImages": ["referenceImages", "maskImage", "controlImage"],
            },
        },
        "revisionCandidates": [
            require_catalog_revision(
                "Qwen/Qwen-Image-2512",
                model_type="QwenImageModularPipeline",
            )
        ],
    },
    "QwenImageEditModularPipeline": {
        "modelType": "QwenImageEditModularPipeline",
        "label": "Qwen-Image-Edit",
        "displayName": "Qwen-Image-Edit",
        "family": "Qwen Image",
        "defaultRepo": "Qwen/Qwen-Image-Edit",
        "downloadFiles": QWEN_IMAGE_EDIT_DIFFUSERS_FILES,
        "artifactLabel": "bfloat16 Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 1024, "height": 1024, "aspectRatio": "1:1"},
        "recommendedSteps": 40,
        "recommendedGuidance": 4,
        "guidanceLabel": "Guidance",
        "supportsImageInput": True,
        "supportsMask": True,
        "supportsMultiImage": False,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": True,
        "offloadSupport": DIRECT_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "quantizationMode": "bnb_4bit",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_MODEL_CPU,
            "steps": 24,
        },
        "modes": ["edit_image", "inpaint", "outpaint"],
        "executionStatus": "supported_with_model",
        "notes": [
            "Inpaint and outpaint use generic Diffusers image nodes with the QwenImageEditInpaintPipeline adapter."
        ],
        "inpaintContract": QWEN_IMAGE_EDIT_INPAINT_CONTRACT,
        "modeRequirements": {
            "inpaint": {
                "requiredImages": ["referenceImages", "maskImage"],
                "note": "Requires one source image and one mask image.",
            },
            "outpaint": {
                "requiredImages": ["referenceImages"],
                "note": "Requires one source image; MoDiff builds the expanded canvas and boundary mask.",
            },
        },
    },
    "QwenImageEditPlusModularPipeline": {
        "modelType": "QwenImageEditPlusModularPipeline",
        "label": "Qwen-Image-Edit-2511",
        "displayName": "Qwen-Image-Edit-2511",
        "family": "Qwen Image",
        "defaultRepo": "Qwen/Qwen-Image-Edit-2511",
        "revisionCandidates": [
            require_catalog_revision(
                "Qwen/Qwen-Image-Edit-2511",
                model_type="QwenImageEditPlusModularPipeline",
            )
        ],
        "downloadFiles": QWEN_IMAGE_EDIT_2511_DIFFUSERS_FILES,
        "artifactLabel": "bfloat16 Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 1024, "height": 1024, "aspectRatio": "1:1"},
        "recommendedSteps": 40,
        "recommendedGuidance": 4,
        "guidanceLabel": "Guidance",
        "supportsImageInput": True,
        "supportsMask": False,
        "supportsMultiImage": True,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": True,
        "offloadSupport": QWEN_MODULAR_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "quantizationMode": "bnb_4bit",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_MODEL_CPU,
            "steps": 24,
        },
        # Legacy clients fall back to this list when schema-v2 runnableModes is
        # unavailable. Keep it aligned with the executable profile so an
        # imported Edit Plus form cannot revive the unimplemented mask path.
        "modes": ["edit_image", "multi_image_reference_edit"],
        "executionStatus": "supported_with_model",
        "notes": ["Inpaint mask execution still requires a confirmed backend mask graph contract."],
        "inpaintContract": QWEN_IMAGE_EDIT_PLUS_INPAINT_CONTRACT,
        "modeRequirements": {
            "inpaint": {
                "requiredImages": ["referenceImages", "maskImage"],
                "note": QWEN_IMAGE_EDIT_PLUS_INPAINT_CONTRACT["reason"],
            }
        },
    },
    "QwenImageLayeredModularPipeline": {
        "modelType": "QwenImageLayeredModularPipeline",
        "label": "Qwen-Image-Layered",
        "displayName": "Qwen-Image-Layered",
        "family": "Qwen Image",
        "defaultRepo": "Qwen/Qwen-Image-Layered",
        "downloadFiles": QWEN_IMAGE_LAYERED_DIFFUSERS_FILES,
        "artifactLabel": "bfloat16 Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 1024, "height": 1024, "aspectRatio": "1:1"},
        "recommendedSteps": 50,
        "recommendedGuidance": 4,
        "guidanceLabel": "Guidance",
        "supportsImageInput": True,
        "supportsMask": False,
        "supportsMultiImage": False,
        "supportsControlImage": False,
        "supportsLayers": True,
        "supportsLora": True,
        "offloadSupport": MODULAR_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "quantizationMode": "bnb_4bit",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_MODEL_CPU,
            "steps": 30,
        },
        "modes": ["layer_decomposition"],
        "executionStatus": "supported_with_model",
    },
    "WanVACEPipeline": {
        "modelType": "WanVACEPipeline",
        "label": "Wan VACE 1.3B",
        "displayName": "Wan2.1-VACE-1.3B-diffusers",
        "family": "Wan Video",
        "qualificationStatus": "qualified",
        "qualifiedModes": ["text_to_video", "video_inpaint", "video_outpaint", "control_to_video"],
        "defaultRepo": "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        "downloadFiles": WAN_VACE_1_3B_DIFFUSERS_FILES,
        "artifactLabel": "Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 832, "height": 480, "aspectRatio": "16:9"},
        "recommendedSteps": 30,
        "recommendedGuidance": 5.0,
        "guidanceLabel": "Guidance",
        "supportsImageInput": True,
        "supportsMask": True,
        "supportsMultiImage": True,
        "supportsControlImage": True,
        "supportsLayers": False,
        "supportsLora": True,
        "supportsVideoInput": True,
        "supportsVideoMask": True,
        "outputKind": "video",
        "recommendedFrames": 81,
        "recommendedFps": 16,
        "conditioningScale": 1.0,
        "offloadSupport": DIRECT_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_MODEL_CPU,
            "steps": 24,
            "width": 832,
            "height": 480,
            "numFrames": 49,
        },
        "modes": [
            "text_to_video",
            "video_inpaint",
            "video_outpaint",
            "control_to_video",
        ],
        "executionStatus": "supported_with_model",
        "notes": [
            "Wan VACE is exposed as a direct Diffusers pipeline because this runtime does not expose a WanVACEModularPipeline.",
            "Exact color correction is provided by deterministic Video Color nodes; Wan VACE color edits are generative.",
            "Image-only and free-reference conditioning remain planning contracts after failing source-fidelity qualification and are not advertised as runnable modes.",
        ],
        "modeRequirements": {
            "video_inpaint": {
                "requiredVideos": ["sourceVideo", "maskVideo"],
                "note": "Requires source video and matching mask video.",
            },
            "video_outpaint": {
                "requiredVideos": ["sourceVideo", "maskVideo"],
                "note": "Requires source video and boundary/generation mask video.",
            },
            "control_to_video": {"requiredVideos": ["controlVideo"], "note": "Requires a prepared control video."},
        },
    },
    "WanVideoPipeline": {
        "modelType": "WanVideoPipeline",
        "label": "Wan 2.1 T2V 1.3B",
        "displayName": "Wan2.1-T2V-1.3B-Diffusers",
        "family": "Wan Video",
        "defaultRepo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "downloadFiles": WAN_T2V_1_3B_DIFFUSERS_FILES,
        "artifactLabel": "Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 832, "height": 480, "aspectRatio": "16:9"},
        "supportTier": "supported",
        "qualificationStatus": "qualified",
        "qualifiedModes": ["text_to_video"],
        "recommendedSteps": 50,
        "recommendedGuidance": 5.0,
        "guidanceLabel": "Guidance",
        "supportsImageInput": False,
        "supportsMask": False,
        "supportsMultiImage": False,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": True,
        "supportsVideoInput": True,
        "supportsVideoMask": False,
        "outputKind": "video",
        "recommendedFrames": 81,
        "recommendedFps": 15,
        "offloadSupport": DIRECT_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_MODEL_CPU,
            "steps": 24,
            "width": 832,
            "height": 480,
            "numFrames": 49,
        },
        "modes": ["text_to_video", "video_to_video", "video_color_edit"],
        "executionStatus": "supported_with_model",
        "notes": [
            "Uses the generic Diffusers video node with WanPipeline for text generation and WanVideoToVideoPipeline when strength is a real denoise control.",
            "VACE-only mask, control, and reference inputs are rejected before model load.",
            "The 832x480, 81-frame, 15 fps, 50-step text-to-video contract is mechanically qualified on Radeon 8060S; human creative review remains pending.",
        ],
        "modeRequirements": {
            "video_to_video": {"requiredVideos": ["sourceVideo"], "note": "Requires one source video."},
            "video_color_edit": {"requiredVideos": ["sourceVideo"], "note": "Requires one source video."},
        },
    },
    "LTXVideoPipeline": {
        "modelType": "LTXVideoPipeline",
        "label": "LTX-Video",
        "displayName": "LTX-Video Diffusers",
        "family": "LTX Video",
        "supportTier": "supported",
        "qualificationStatus": "qualified",
        "qualifiedModes": ["text_to_video", "image_to_video", "video_to_video", "reference_to_video"],
        "defaultRepo": "Lightricks/LTX-Video-0.9.8-13B-distilled",
        "artifactLabel": "Diffusers repo",
        "downloadFiles": LTX_VIDEO_DIFFUSERS_FILES,
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 704, "height": 480, "aspectRatio": "22:15"},
        "recommendedSteps": 8,
        "recommendedGuidance": 1.0,
        "guidanceLabel": "Guidance",
        "maxPromptTokens": 128,
        "supportsImageInput": True,
        "supportsMask": False,
        "supportsMultiImage": True,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": True,
        "supportsVideoInput": True,
        "supportsVideoMask": False,
        "outputKind": "video",
        "recommendedFrames": 81,
        "recommendedFps": 16,
        "conditioningScale": 1.0,
        "offloadSupport": DIRECT_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_MODEL_CPU,
            "steps": 8,
            "width": 704,
            "height": 480,
            "numFrames": 65,
        },
        "modes": ["text_to_video", "image_to_video", "video_to_video", "reference_to_video"],
        "executionStatus": "supported_with_model",
        "notes": [
            "LTX uses the generic Diffusers video nodes and the official LTXConditionPipeline contract.",
            "Text, image, source-video, and multi-reference conditioning use the same model-neutral graph contract.",
            "Prompts are validated against the artifact tokenizer and rejected above 128 tokens before diffusion begins.",
            "Mask and control-video modes are not advertised until a matching official Diffusers adapter is qualified.",
        ],
        "modeRequirements": {
            "image_to_video": {"requiredImages": ["referenceImages"], "note": "Requires one starting image."},
            "video_to_video": {"requiredVideos": ["sourceVideo"], "note": "Requires one source video."},
            "reference_to_video": {
                "requiredImages": ["referenceImages"],
                "note": "Requires one or more frame references.",
            },
        },
    },
    "AceStepAudioPipeline": {
        "modelType": "AceStepAudioPipeline",
        "label": "ACE-Step Audio",
        "displayName": "acestep-v15-xl-turbo-diffusers",
        "family": "ACE Audio",
        "defaultRepo": "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "downloadFiles": ACE_STEP_DIFFUSERS_FILES,
        "artifactLabel": "Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 0, "height": 0, "aspectRatio": "custom"},
        "recommendedSteps": 8,
        "recommendedGuidance": 1.0,
        "guidanceLabel": "Guidance",
        "supportsImageInput": False,
        "supportsMask": False,
        "supportsMultiImage": False,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": False,
        "supportsAudioInput": True,
        "outputKind": "audio",
        "recommendedSampleRate": 48000,
        "recommendedDuration": 30,
        "offloadSupport": DIRECT_OFFLOAD_SUPPORT,
        "lowVram": {"dtype": "bfloat16", "autoOffload": True, "offloadMode": OFFLOAD_MODE_MODEL_CPU, "steps": 8},
        "modes": ["text_to_audio", "audio_variation", "audio_continuation", "audio_repaint"],
        "executionStatus": "supported_with_model",
        "modeRequirements": {
            "audio_variation": {"requiredAudio": ["sourceAudio"], "note": "Requires a source audio clip."},
            "audio_continuation": {
                "requiredAudio": ["sourceAudio"],
                "note": "Requires a source audio clip to continue.",
            },
            "audio_repaint": {"requiredAudio": ["sourceAudio"], "note": "Requires source audio plus repaint timing."},
        },
    },
    "FluxKontextPipeline": {
        "modelType": "FluxKontextPipeline",
        "label": "FLUX.1 Kontext dev",
        "displayName": "FLUX.1-Kontext-dev",
        "family": "FLUX Image",
        "defaultRepo": "black-forest-labs/FLUX.1-Kontext-dev",
        "downloadFiles": FLUX_KONTEXT_DIFFUSERS_FILES,
        "alternateArtifact": "black-forest-labs/FLUX.1-Kontext-dev-NVFP4",
        "artifactLabel": "Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 1024, "height": 1024, "aspectRatio": "1:1"},
        "recommendedSteps": 28,
        "recommendedGuidance": 3.5,
        "guidanceLabel": "Guidance",
        "supportsImageInput": True,
        "supportsMask": False,
        "supportsMultiImage": True,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": True,
        "offloadSupport": DIRECT_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_GROUP_DISK,
            "steps": 20,
            "width": 768,
            "height": 768,
        },
        "modes": ["edit_image", "multi_image_reference_edit"],
        "executionStatus": "expert_only",
        "modeRequirements": {
            "edit_image": {"requiredImages": ["referenceImages"], "note": "Requires a source image."}
        },
    },
    "FluxFillPipeline": {
        "modelType": "FluxFillPipeline",
        "label": "FLUX.1 Fill dev",
        "displayName": "FLUX.1-Fill-dev",
        "family": "FLUX Image",
        "defaultRepo": "black-forest-labs/FLUX.1-Fill-dev",
        "downloadFiles": FLUX_FILL_DIFFUSERS_FILES,
        "artifactLabel": "Diffusers repo",
        "defaultDtype": "bfloat16",
        "defaultSize": {"width": 1024, "height": 1024, "aspectRatio": "1:1"},
        "recommendedSteps": 28,
        "recommendedGuidance": 3.5,
        "guidanceLabel": "Guidance",
        "supportsImageInput": True,
        "supportsMask": True,
        "supportsMultiImage": False,
        "supportsControlImage": False,
        "supportsLayers": False,
        "supportsLora": True,
        "offloadSupport": DIRECT_OFFLOAD_SUPPORT,
        "lowVram": {
            "dtype": "bfloat16",
            "autoOffload": True,
            "offloadMode": OFFLOAD_MODE_GROUP_DISK,
            "steps": 20,
            "width": 768,
            "height": 768,
        },
        "modes": ["inpaint", "outpaint"],
        "executionStatus": "expert_only",
        "modeRequirements": {
            "inpaint": {"requiredImages": ["referenceImages", "maskImage"], "note": "Requires source and mask images."}
        },
    },
}

# The migrated exact pairs are generated from the execution-spec registry.
# The remaining records stay on the schema-v2 migration path until P0.3e.
STUDIO_MODEL_CAPABILITIES.update(studio_capability_definitions())


def studio_download_files_for_repo(repo_id):
    """Return the one reviewed app-download selection for a Studio repository."""

    matches = []
    for capability in STUDIO_MODEL_CAPABILITIES.values():
        if capability.get("defaultRepo") == repo_id and capability.get("downloadFiles"):
            matches.append(capability["downloadFiles"])
        matches.extend(
            selection["downloadFiles"]
            for selection in capability.get("artifactSelections") or []
            if selection.get("repo") == repo_id and selection.get("downloadFiles")
        )
        requirements = list(capability.get("additionalRequirements") or [])
        for mode_requirement in (capability.get("modeRequirements") or {}).values():
            requirements.extend(mode_requirement.get("modelRequirements") or [])
        matches.extend(
            requirement["downloadFiles"]
            for requirement in requirements
            if requirement.get("repo") == repo_id and requirement.get("downloadFiles")
        )

    normalized = {tuple(sorted(set(selection))) for selection in matches}
    if len(normalized) > 1:
        raise RuntimeError(f"Conflicting reviewed Studio download selections for {repo_id}.")
    return list(next(iter(normalized), ())) or reviewed_repository_download_files(repo_id)


def _reviewed_download_request(repo_id, revision, files, prequantized_component):
    """Keep Model Manager's size preview and write request on the same reviewed selection."""
    from modiff.comfy_quantization import reviewed_download_selection
    from modiff.joint_av_artifacts import reviewed_joint_av_download_selection

    selection = reviewed_download_selection(repo_id, revision, files, prequantized_component=prequantized_component)
    if selection is None:
        selection = reviewed_joint_av_download_selection(repo_id, revision, files)
    if selection is not None:
        return selection["revision"], sorted(selection["downloadFiles"])
    return revision, files or studio_download_files_for_repo(repo_id)


class WebServer(CustomExtensionAPI, ServiceAPI):
    def __init__(
        self,
        modules: dict = {},
        host: str = "127.0.0.1",
        port: int = 8088,
        secure: bool = False,
        certfile: str = None,
        keyfile: str = None,
        cors: bool = False,
        cors_routes: list = [],
        client_max_size: int = DEFAULT_CLIENT_MAX_SIZE,
        work_dir: str = "data",
        data_dir: str = "data",
    ):
        self.instance = nanoid.generate(size=10)
        self.backend_source_identity = process_backend_source_identity()

        self.modules = modules
        self.ws_sessions = {}
        self.pending_ws_requests = {}
        self.pending_ws_request_sessions = {}

        self.interrupt_flag = False
        self._forced_restart_timer = None
        supervisor_queue_state = os.environ.get("MODIFF_SUPERVISOR_QUEUE_STATE")
        # The queue snapshot is a single-writer contract owned by a worker
        # explicitly launched by `main.py`'s process supervisor. Standalone
        # WebServer instances (tests, embeddings, tools) must never guess the
        # production snapshot path and overwrite an active run.
        self._supervisor_queue_state_path = Path(supervisor_queue_state) if supervisor_queue_state else None
        self._supervisor_queue_state_lock = threading.RLock() if supervisor_queue_state else None
        self._supervisor_queue_last_write = 0.0
        self.node_cache = {}
        self._model_executor = None
        self._active_graph_node_ids = set()
        self._last_auto_model_family = None
        self._last_auto_resource_signature = None
        self._last_runtime_fingerprint = None
        self._runtime_resource_lock = threading.RLock()
        self._runtime_resource_process = None
        self._runtime_resource_cached_at = 0.0
        self._runtime_resource_cached_snapshot = None
        self._runtime_resource_cached_run_key = None
        self._runtime_disk_activity_sampler = DiskActivitySampler()
        try:
            import psutil

            # cpu_percent is interval based. Keep one Process instance and
            # prime both counters once so later samples describe the interval
            # between requests instead of repeatedly returning a first-call 0.
            psutil.cpu_percent(interval=None)
            self._runtime_resource_process = psutil.Process()
            self._runtime_resource_process.cpu_percent(interval=None)
        except Exception:
            self._runtime_resource_process = None

        self.queued_tasks = {}
        self.current_task = {}
        self.recent_tasks = []
        if supervisor_queue_state:
            try:
                persisted_queue = json.loads(self._supervisor_queue_state_path.read_text(encoding="utf-8"))
                persisted_recent = persisted_queue.get("recent") if isinstance(persisted_queue, dict) else None
                if isinstance(persisted_recent, list):
                    self.recent_tasks = [item for item in persisted_recent if isinstance(item, dict)][:30]
            except (OSError, TypeError, ValueError):
                pass
        self.task_graphs = {}
        self._decode_recovery_submissions = set()
        self._resolved_input_context = None
        self._resolved_input_records = {}
        self.optimization_jobs = {}
        self._runtime_install_leases = {}
        self._runtime_install_gate_tokens = {}
        self._runtime_mutation_gate = None
        self._active_nonruntime_mutations = 0

        self.main_queue = asyncio.Queue()
        self.background_queue = asyncio.Queue()
        self._shutdown_event = asyncio.Event()
        self.studio_history_lock = asyncio.Lock()
        # Graph execution runs in an executor thread while the Studio output
        # routes run on the aiohttp loop.  The asyncio lock cannot serialize
        # those two callers, so protect the shared history file with a small
        # process-local lock as well.
        self.studio_history_file_lock = threading.RLock()
        self._studio_history_read_cache = None
        self.hf_download_semaphore = asyncio.Semaphore(2)
        self.source_edit_semaphore = asyncio.Semaphore(2)
        self.download_reservation_lock = asyncio.Lock()
        self.hf_cache_mutation_lock = asyncio.Lock()
        # Model Manager opens three discovery endpoints together. A refresh of
        # this machine's large cache is filesystem-heavy, so keep one shared
        # background actualization instead of blocking aiohttp or scanning the
        # same cache independently for every endpoint.
        self.model_discovery_lock = asyncio.Lock()
        self.model_discovery_task = None
        # Generation-scoped discovery products prevent the three Model Manager
        # refresh requests from repeating post-refresh filesystem scans. The
        # builders always run in worker threads; a requested refresh can never
        # reuse a payload from an older generation.
        self.model_discovery_generation = 0
        self.model_discovery_snapshot_lock = asyncio.Lock()
        self.model_discovery_snapshot_tasks = {}
        self.model_discovery_snapshot_cache = {}
        # Runtime status and capability catalogs contain hardware/package
        # probes, filesystem inspection, and multi-megabyte JSON encoding.
        # They are requested together during Studio discovery, so build one
        # identical response off-loop and let concurrent callers share it.
        self.control_snapshot_lock = asyncio.Lock()
        self.control_snapshot_tasks = {}
        self.model_capabilities_cache_generation = 0
        self.model_capabilities_response_cache = {}
        self.runtime_fingerprint_lock = threading.RLock()
        self.hf_download_tasks = {}
        self.template_gallery_install_task = None
        self.template_gallery_reserved_bytes = 0
        # ROCm and MPS commonly use system RAM as accelerator memory. Loading a
        # large pipeline while hf-xet is assembling another model can exhaust
        # the same physical pool and let the kernel kill the app. Keep graph
        # execution and app-managed model I/O mutually exclusive on those
        # shared-memory runtimes; discrete CUDA retains concurrent downloads.
        try:
            import torch

            self.serialize_model_io = bool(getattr(torch.version, "hip", None)) or bool(
                getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)()
            )
        except Exception:
            self.serialize_model_io = False
        self.model_io_lock = asyncio.Lock()
        # Model destructors can take minutes. Serialize cache ownership without
        # holding the HTTP event loop or racing a same-id loader replacement.
        self._node_cache_lock = asyncio.Lock()
        # Reviewed presentation callbacks never borrow cached model owners.
        # Retain ordering and drain cancelled threads separately from inference.
        self._field_metadata_lock = asyncio.Lock()
        self._node_cache_teardown_active = False

        self.main_worker_task = None
        self.background_worker_task = None
        # ``run`` binds the server to the active application loop.  Keeping an
        # explicit pre-run state lets node callbacks safely emit best-effort
        # progress while a WebServer is used by tests or embedding tools.
        self.loop = None
        self.runner = None
        self.site = None

        self.host = host
        self.port = port
        self.ssl_context = None
        if secure and certfile and keyfile:
            import ssl

            self.ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            self.ssl_context.load_cert_chain(certfile, keyfile)

        self.client_max_size = client_max_size
        self.work_dir = work_dir
        self.data_dir = data_dir
        try:
            from modiff.material_checkpoints import prune_material_checkpoints
            prune_material_checkpoints(self.data_dir)
        except (OSError, ValueError):
            logger.warning("Could not prune retained material at startup.", exc_info=True)
        if supervisor_queue_state and self.recent_tasks:
            # A vanished worker cannot finish its pending Preview transaction.
            # Reconcile only persisted terminal task IDs; delivered outputs and
            # unrelated pending work remain governed by their existing slots.
            self._reconcile_terminal_preview_slots(self.recent_tasks)
        self._load_runtime_jobs()
        # Prime interval counters at startup so the first browser request can
        # usually report active time instead of waiting for a second poll.
        self._runtime_disk_activity_sampler.sample(self.data_dir)
        self.app = web.Application(
            client_max_size=self.client_max_size,
            middlewares=[self._mutation_origin_middleware],
        )

        # A remote Gallery build resolves media directly from its immutable
        # public Hugging Face Dataset and intentionally has no local Gallery
        # directory. Offline/local builds materialize that directory and keep
        # the same-origin route.
        routes = [
            web.static("/assets", "web/assets", append_version=True),
        ]
        if TEMPLATE_GALLERY_ROOT.is_dir():
            routes.append(web.static("/template-gallery", str(TEMPLATE_GALLERY_ROOT), append_version=True))
        routes.extend(
            [
                web.get("/", self.index),
                web.get("/favicon.ico", self.favicon),
                web.get("/ws", self.websocket),
                web.get(r"/nodes{id:/?([\w\d_-]+/[\w\d_-]+)?}", self.nodes),
                web.post("/fields/action", self.field_action),
                web.post("/operations/resolve", self.resolve_operation),
                web.post("/operations/starter", self.resolve_operation_starter),
                web.post("/operations/task-starter", self.resolve_task_starter),
                web.get("/cache/{node}/{field}", self.cache),
                web.get("/cache/{node}/{field}/{index}", self.cache),
                web.get("/cache", self.cache_status),
                web.delete("/cache", self.delete_cache),
                web.get("/listdir", self.listdir),
                web.get("/listgraphs", self.listgraphs),
                web.get("/workflows", self.workflows_list),
                web.get("/workflows/{workflow_id}", self.workflow_get),
                web.put("/workflows/{workflow_id}", self.workflow_put),
                web.delete("/workflows/{workflow_id}", self.workflow_delete),
                web.get("/file", self.fileGet),
                web.post("/file", self.filePost),
                web.get("/media/capabilities", self.media_capabilities),
                web.get("/media/probe", self.media_probe),
                web.get("/media/timeline", self.media_timeline),
                web.get("/media/source-edit", self.media_source_record),
                web.post("/media/source-edit", self.media_source_edit),
                web.post("/media/source-preview", self.media_source_edit),
                web.get("/media/source-selection", self.source_selection_setup),
                web.post("/media/source-selection", self.media_source_edit),
                web.get("/media/source-backup", self.media_source_backup),
                web.post("/media/source-restore", self.media_source_restore),
                web.get("/media/export", self.media_export),
                web.get("/media/preview", self.media_preview),
                web.get("/preview", self.preview),
                web.post("/graph", self.graph),
                web.post("/service_package", self.service_package),
                web.get("/queue", self.get_queue),
                web.get("/runs/{task_id}", self.get_run),
                web.post("/runs/{task_id}/retry_decode", self.retry_decode),
                web.delete("/queue/{task_id}", self.delete_task),
                web.post("/stop", self.stop_execution),
                web.post("/stop/{task_id}", self.stop_execution),
                web.get("/health", self.runtime_status),
                web.get("/runtime/status", self.runtime_status),
                web.get("/runtime/resources", self.runtime_resources),
                web.get("/runtime/options", self.runtime_options),
                web.get("/runtime/optimizations", self.runtime_optimizations),
                web.post("/runtime/attention-check", self.runtime_attention_check),
                web.post("/runtime/optimizations/install", self.runtime_optimization_install),
                web.get("/runtime/optimizations/jobs/{job_id}", self.runtime_optimization_job),
                web.post(
                    "/runtime/optimizations/jobs/{job_id}/cancel",
                    self.runtime_optimization_job_cancel,
                ),
                web.post("/runtime/optimizations/activate", self.runtime_optimization_activate),
                web.post("/runtime/optimizations/rollback", self.runtime_optimization_rollback),
                web.post("/runtime/optimizations/enable", self.runtime_optimization_enable),
                web.post("/runtime/optimizations/probe", self.runtime_optimization_probe),
                web.get("/runtime/optimizations/receipts", self.runtime_optimization_receipts),
                web.post("/runtime/optimizations/qualify", self.runtime_optimization_qualify),
                web.get("/runtime/optional-runtimes", self.runtime_optional_runtimes),
                web.post("/runtime/workflow-setup", self.runtime_workflow_setup),
                web.post("/runtime/optional-runtimes/install", self.runtime_optional_runtime_install),
                web.get(
                    "/runtime/optional-runtimes/jobs/{job_id}",
                    self.runtime_optimization_job,
                ),
                web.post(
                    "/runtime/optional-runtimes/jobs/{job_id}/cancel",
                    self.runtime_optimization_job_cancel,
                ),
                web.post(
                    "/runtime/optional-runtimes/activate",
                    self.runtime_optional_runtime_activate,
                ),
                web.post(
                    "/runtime/optional-runtimes/rollback",
                    self.runtime_optional_runtime_rollback,
                ),
                web.get("/system_stats", self.system_stats),
                web.get("/runtime/gpu_processes", self.runtime_gpu_processes),
                web.post("/runtime/gpu_cleanup", self.runtime_gpu_cleanup),
                web.get("/media_assets", self.media_assets_list),
                web.delete("/media_assets", self.media_assets_cleanup),
                web.get("/huggingface/node-library", self.huggingface_node_library),
                web.get("/huggingface/registered-block-interfaces", self.huggingface_registered_block_interfaces),
                web.get(
                    "/huggingface/registered-block-v2",
                    self.huggingface_registered_block_v2,
                ),
                web.get(
                    "/huggingface/modular-conditionals",
                    self.huggingface_modular_conditionals,
                ),
                web.post(
                    "/huggingface/cluster/runtime-qualification",
                    self.huggingface_cluster_runtime_qualification,
                ),
                web.post(
                    "/huggingface/cluster/auto-authority",
                    self.huggingface_cluster_auto_authority,
                ),
                web.post(
                    "/huggingface/modular-composition/rebuild",
                    self.huggingface_modular_composition_rebuild,
                ),
                web.get("/model_capabilities", self.model_capabilities),
                web.get("/model_artifact_catalog", self.model_artifact_catalog),
                web.post("/auto_resource/plan", self.auto_resource_plan),
                web.post("/auto_resource/plans", self.auto_resource_plans),
                web.post("/auto_resource/workflow", self.workflow_auto_resource_plan),
                web.get("/auto_resource/history", self.auto_resource_history),
                web.delete("/auto_resource/history", self.auto_resource_history_clear),
                web.get("/model_fingerprints", self.model_fingerprints),
                web.get("/local_models", self.local_models),
                web.get("/hf_cache", self.hf_cache),
                web.post("/hf_token", self.hf_token),
                web.get("/model_cache/storage", self.model_cache_storage),
                web.get("/model_cache/diagnostics", self.model_cache_diagnostics),
                web.get("/custom_modules", self.custom_modules_list),
                web.post("/custom_modules/refresh", self.custom_modules_refresh),
                web.post("/custom_modules/install", self.custom_modules_install),
                web.post("/custom_modules/test", self.custom_test),
                web.post("/custom_modules/review", self.custom_review),
                web.post("/custom_modules/retire", self.custom_retire),
                web.post("/custom_modules/activate", self.custom_activate),
                web.post("/custom_modules/{name}/history", self.custom_history),
                web.post("/custom_modules/{name}/restore", self.custom_restore),
                web.post("/custom_modules/add", self.custom_modules_add),
                web.post("/custom_modules/resolve", self.custom_modules_resolve),
                web.post("/custom_modules/{name}/update", self.custom_modules_update),
                web.post("/custom_modules/{name}/inspect", self.custom_modules_inspect),
                web.post("/custom_modules/{name}/reload", self.custom_modules_reload),
                web.post("/custom_modules/{name}/disable", self.custom_modules_disable),
                web.post("/custom_modules/{name}/enable", self.custom_modules_enable),
                web.get("/studio_outputs", self.studio_outputs_get),
                web.post("/studio_outputs", self.studio_outputs_post),
                web.patch("/studio_outputs/{output_id}", self.studio_outputs_patch),
                web.delete("/studio_outputs/{output_id}", self.studio_outputs_delete),
                web.get("/studio/blocks", self.studio_blocks_get),
                web.post("/studio/blocks", self.studio_blocks_post),
                web.get("/studio/blocks/{block_id}", self.studio_block_get),
                web.delete("/studio/blocks/{block_id}", self.studio_block_delete),
                web.get("/studio/composite-migrations/preview", self.composite_migration_preview),
                web.post(
                    "/studio/composite-migrations/preview",
                    self.composite_migration_compiled_preview,
                ),
                web.get(
                    "/studio/composite-migrations/recovery-audit",
                    self.composite_migration_recovery_audit,
                ),
                web.get("/studio/composite-migrations", self.composite_migrations_get),
                web.post("/studio/composite-migrations/apply", self.composite_migration_apply),
                web.get(
                    "/studio/composite-migrations/{migration_id}",
                    self.composite_migration_get,
                ),
                web.post(
                    "/studio/composite-migrations/{migration_id}/rollback",
                    self.composite_migration_rollback,
                ),
                web.get("/workflow_shares", self.workflow_shares_list),
                web.post("/workflows/share", self.workflow_share_post),
                web.get("/workflows/share/{share_id}/media/{filename}", self.workflow_share_media_get),
                web.get("/workflows/share/{share_id}", self.workflow_share_get),
                web.get("/hf_cache/incomplete-cleanup-plan", self.hf_incomplete_cleanup_plan),
                web.delete("/hf_cache/incomplete-cleanup", self.hf_incomplete_cleanup),
                web.delete("/hf_cache/{hash}", self.hf_cache_delete),
                web.get("/hf_cache/{hash}/deletion-plan", self.hf_cache_delete_plan),
                web.get("/hf_hub", self.hf_hub),
                web.post("/custom_modular/inspect", self.custom_modular_inspect),
                web.get("/hf_download/plan", self.hf_download_plan),
                web.get("/hf_download/status", self.hf_download_status),
                web.post("/hf_download", self.hf_download),
                web.get("/expert_templates", self.expert_templates),
                web.get("/template_gallery/status", self.template_gallery_status),
                web.get("/template_gallery/plan", self.template_gallery_plan),
                web.post("/template_gallery/install", self.template_gallery_install),
                web.get("/static/{module}/{file}", self.user_assets),
                web.get("/stream", self.stream),
            ]
        )
        self.app.add_routes(routes)

        # serve the user assets
        try:
            self.app.add_routes(web.static("/user", "web/user", append_version=True))
        except Exception:
            pass

        # set up the cors routes
        if cors:
            cors = cors_setup(
                self.app,
                defaults={
                    cors_route: ResourceOptions(allow_credentials=True, expose_headers="*", allow_headers="*")
                    for cors_route in cors_routes
                },
            )
            for route in list(self.app.router.routes()):
                cors.add(route)

        # The local approval document never participates in development CORS.
        register_web_bridge(self.app)

    async def run(self):
        try:
            hardware = get_hardware_snapshot(self.data_dir, refresh=True)
            logger.info(format_hardware_summary(hardware))
            # The liveness and capability endpoints are opened together by
            # Studio. Seed their stable runtime identity from the startup
            # probe instead of repeating accelerator calls on the request
            # loop immediately after the listening socket opens.
            self._runtime_fingerprint(hardware_snapshot=hardware)
        except Exception:
            logger.warning("Unable to log the startup hardware summary", exc_info=True)

        try:
            # This catalog is several megabytes because it retains backwards-
            # compatible embedded execution contracts. Serialize the default
            # response before opening the HTTP socket so JSON's C encoder
            # cannot hold the GIL while liveness requests are in flight.
            await self._model_capabilities_response("")
        except Exception:
            logger.warning("Unable to prime the Studio model-capability catalog", exc_info=True)

        # Get the current event loop
        self.loop = asyncio.get_event_loop()

        # Start both workers
        self.main_worker_task = self.loop.create_task(self._main_worker())
        self.background_worker_task = self.loop.create_task(self._background_worker())

        self.runner = web.AppRunner(self.app, access_log=None)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, host=self.host, port=self.port, ssl_context=self.ssl_context)
        await self.site.start()
        self._persist_supervisor_queue_state(force=True)

    async def cleanup(self):
        # Signal shutdown to workers
        self._shutdown_event.set()

        # Stop the web server from accepting new connections.
        if self.site:
            await self.site.stop()

        # Close all active websocket connections with timeout
        if self.ws_sessions:
            close_coroutines = []
            for sid, ws in list(self.ws_sessions.items()):
                try:
                    if not ws.closed:
                        close_coroutines.append(ws.close())
                except Exception as e:
                    logger.debug(f"Error preparing to close websocket {sid}: {e}")

            if close_coroutines:
                try:
                    await asyncio.wait_for(asyncio.gather(*close_coroutines, return_exceptions=True), timeout=0.5)
                except asyncio.TimeoutError:
                    logger.warning("Websocket connections did not close within timeout, forcing shutdown")

            # Clear the sessions dict
            self.ws_sessions.clear()

        # Cancel and clean up the background workers.
        if self.main_worker_task:
            self.main_worker_task.cancel()
        if self.background_worker_task:
            self.background_worker_task.cancel()

        # Add sentinel values to queues to wake up workers
        try:
            self.main_queue.put_nowait(None)
        except asyncio.QueueFull:
            pass
        try:
            self.background_queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

        # Wait for the workers to finish with a timeout
        tasks_to_wait = [task for task in [self.main_worker_task, self.background_worker_task] if task]
        if tasks_to_wait:
            try:
                await asyncio.wait_for(asyncio.gather(*tasks_to_wait, return_exceptions=True), timeout=2.0)
            except asyncio.TimeoutError:
                logger.warning("Worker tasks did not finish within timeout, forcing shutdown")

        # Cleanup the runner.
        if self.runner:
            await self.runner.cleanup()

        def shutdown_cache_busy(*, owned_cache=False, owned_model_io=False, owned_teardown=False):
            return bool(
                self.current_task or self._runtime_mutation_gate is not None
                or not owned_teardown and self._node_cache_teardown_active
                or any(not task.done() for task in tasks_to_wait)
                or not owned_cache and self._node_cache_lock.locked()
                or not owned_model_io and self.model_io_lock.locked()
            )

        async def release_shutdown_caches():
            # Acquisition can yield to an already accepted operation. Preserve
            # its model/hook ownership instead of waiting behind undrained work.
            if shutdown_cache_busy(owned_cache=True):
                logger.warning("Preserving runtime caches during shutdown: model work has not drained.")
                return

            def release_if_idle():
                if shutdown_cache_busy(owned_cache=True, owned_model_io=self.serialize_model_io, owned_teardown=True):
                    logger.warning("Preserving runtime caches during shutdown: model work has not drained.")
                    return None
                return self._release_runtime_caches_for_retry()

            previous_teardown = self._node_cache_teardown_active
            self._node_cache_teardown_active = True
            try:
                result = await self._run_executor_callback(release_if_idle, serialize_model_io=True)
            finally:
                self._node_cache_teardown_active = previous_teardown
            if result and result.get("errors"):
                logger.warning("Runtime cache cleanup during shutdown reported errors: %s",
                               "; ".join(result["errors"]))

        try:
            # Supported graph work already owns this executor. Empty fixtures
            # and discovery-only startup must not construct one or probe Torch.
            if self.node_cache and self._model_executor is not None:
                if shutdown_cache_busy():
                    logger.warning("Preserving runtime caches during shutdown: model work has not drained.")
                else:
                    await self._with_node_cache_lease(release_shutdown_caches)
        except Exception:
            logger.warning("Runtime cache cleanup during shutdown failed; storage was preserved where possible.",
                           exc_info=True)
        finally:
            if self._model_executor is not None:
                self._model_executor.shutdown(wait=False, cancel_futures=True)
                self._model_executor = None

    """
    ╭───────────────╮
          Queue
    ╰───────────────╯
    """

    def _current_task_snapshot(self):
        if not self.current_task:
            return None
        runtime_hints = self.current_task.get("runtimeHints")
        return {
            "task_id": self.current_task.get("task_id"),
            "name": self.current_task.get("name") or "Graph execution",
            "sid": self.current_task.get("sid"),
            "started_at": self.current_task.get("started_at"),
            "updated_at": self.current_task.get("updated_at"),
            "progress": self.current_task.get("progress", 0),
            "status": "running",
            "attempt_index": self.current_task.get("attempt_index", 0),
            "current_node": self.current_task.get("current_node"),
            "current_node_name": self.current_task.get("current_node_name"),
            "node_progress": self.current_task.get("node_progress"),
            "phase": self.current_task.get("phase"),
            "message": self.current_task.get("message"),
            "current_step": self.current_task.get("current_step"),
            "total_steps": self.current_task.get("total_steps"),
            "component": self.current_task.get("component"),
            "shard_current": self.current_task.get("shard_current"),
            "shard_total": self.current_task.get("shard_total"),
            "elapsed_seconds": self.current_task.get("elapsed_seconds"),
            "average_step_seconds": self.current_task.get("average_step_seconds"),
            "eta_seconds": self.current_task.get("eta_seconds"),
            "last_heartbeat_at": self.current_task.get("last_heartbeat_at"),
            "resource_snapshot": self.current_task.get("resource_snapshot"),
            "phase_timings": self.current_task.get("phase_timings"),
            "runtimeFingerprint": self.current_task.get("runtimeFingerprint"),
            "resourceCandidateId": self.current_task.get("resourceCandidateId"),
            "runtimeMeasurement": self.current_task.get("runtimeMeasurement"),
            **({"attentionObservations": self.current_task["attentionObservations"]}
               if "attentionObservations" in self.current_task else {}),
            "deterministicMode": self.current_task.get("deterministicMode"),
            **self._current_run_identity_payload(),
            **self._run_navigation_payload(runtime_hints),
        }

    def _initial_graph_execution_state(self, args):
        """Describe the first executable node before the worker enters model code."""
        graph = args[0] if isinstance(args, tuple) and args else None
        if not isinstance(graph, dict):
            return {}
        nodes = graph.get("nodes")
        paths = graph.get("paths")
        if not isinstance(nodes, dict) or not isinstance(paths, list):
            return {}
        first_node_id = next(
            (
                node_id
                for path in paths
                if isinstance(path, list)
                for node_id in path
                if node_id in nodes and isinstance(nodes[node_id], dict)
            ),
            None,
        )
        if first_node_id is None:
            return {}
        node = nodes[first_node_id]
        module = str(node.get("module") or "")
        action = str(node.get("action") or "")
        phase = node_execution_phase(module, action)
        return {
            "current_node": first_node_id,
            "current_node_name": f"{module}.{action}".strip("."),
            "node_progress": -1,
            "phase": phase,
            "message": node_execution_message(module, action, phase),
            "updated_at": time.time(),
        }

    def _record_terminal_task(self, status, *, error_payload=None):
        if not self.current_task:
            return None
        completed_at = time.time()
        measurement = self.current_task.get("runtimeMeasurement")
        started_at = self.current_task.get("started_at")
        if isinstance(measurement, dict) and isinstance(started_at, (int, float)):
            # The websocket may already be carrying the graph completion
            # sample. Do not mutate it while finalizing the task receipt.
            measurement = {**measurement, "wallSeconds": max(0.0, completed_at - started_at)}
        active_phase = self.current_task.get("phase")
        active_phase_started_at = self.current_task.get("_phase_started_at")
        phase_timings = self.current_task.setdefault("phase_timings", {})
        if active_phase and isinstance(phase_timings, dict) and isinstance(active_phase_started_at, (int, float)):
            phase_timings[active_phase] = float(phase_timings.get(active_phase, 0.0)) + max(
                0.0, completed_at - float(active_phase_started_at)
            )
            self.current_task["_phase_started_at"] = completed_at
        entry = {
            "task_id": self.current_task.get("task_id"),
            "name": self.current_task.get("name"),
            "sid": self.current_task.get("sid"),
            "started_at": self.current_task.get("started_at"),
            "completed_at": completed_at,
            "updated_at": completed_at,
            "progress": 100 if status == "completed" else self.current_task.get("progress", 0),
            "status": status,
            "attempt_index": self.current_task.get("attempt_index", 0),
            "current_node": self.current_task.get("current_node"),
            "current_node_name": self.current_task.get("current_node_name"),
            "node_progress": self.current_task.get("node_progress"),
            "phase": self.current_task.get("phase"),
            "message": status.capitalize(),
            "current_step": self.current_task.get("current_step"),
            "total_steps": self.current_task.get("total_steps"),
            "component": self.current_task.get("component"),
            "shard_current": self.current_task.get("shard_current"),
            "shard_total": self.current_task.get("shard_total"),
            "elapsed_seconds": self.current_task.get("elapsed_seconds"),
            "average_step_seconds": self.current_task.get("average_step_seconds"),
            "eta_seconds": self.current_task.get("eta_seconds"),
            "last_heartbeat_at": self.current_task.get("last_heartbeat_at"),
            "resource_snapshot": self.current_task.get("resource_snapshot"),
            "phase_timings": self.current_task.get("phase_timings"),
            "runtimeFingerprint": self.current_task.get("runtimeFingerprint"),
            "resourceCandidateId": self.current_task.get("resourceCandidateId"),
            "runtimeMeasurement": measurement,
            **({"attentionObservations": self.current_task["attentionObservations"]}
               if "attentionObservations" in self.current_task else {}),
            "runtimePreparation": self.current_task.get("runtimePreparation"),
            **self._current_run_identity_payload(),
            # Retain navigation metadata with recent runs as well as the live
            # queue snapshot. A refreshed client can then open the originating
            # workflow (or its failure details) even after execution completed
            # while it was disconnected.
            **self._run_navigation_payload(self.current_task.get("runtimeHints")),
        }
        if isinstance(error_payload, dict):
            for key in (
                "message",
                "error",
                "exception_type",
                "category",
                "error_code",
                "recovery_hint",
                "node",
                "node_name",
                "oom",
            ):
                if error_payload.get(key) is not None:
                    entry[key] = error_payload.get(key)
        blocker = self.current_task.get("_decode_recovery_blocker")
        if blocker or self.current_task.get("decode_recovery") or self.current_task.get("_material_checkpoint"):
            from modiff.material_decode_recovery import is_failed_native_decode, recordable_decode_failure
            checkpoint = recordable_decode_failure(self.current_task, entry)
            if checkpoint is not None:
                entry["decodeRecoveryCheckpoint"] = checkpoint
            elif blocker and is_failed_native_decode(entry):
                entry["decodeRecoveryBlocker"] = blocker
            retry = self.current_task.get("decode_recovery")
            if retry:
                entry["recoveredFromTaskId"] = retry["sourceTaskId"]
                if self.current_task.get("decodeRecoverySettings"):
                    entry["decodeRecoverySettings"] = self.current_task["decodeRecoverySettings"]
        return self._retain_terminal_task(entry)

    def _retain_terminal_task(self, entry):
        """Keep terminal receipts and their graphs under the shared history bound."""
        self.recent_tasks = [entry, *[item for item in self.recent_tasks if item.get("task_id") != entry["task_id"]]][
            :30
        ]
        retained_ids = {str(item.get("task_id")) for item in self.recent_tasks if item.get("task_id")}
        retained_ids.update(str(value) for value in self.queued_tasks)
        if self.current_task and self.current_task.get("task_id"):
            retained_ids.add(str(self.current_task["task_id"]))
        self.task_graphs = {key: value for key, value in self.task_graphs.items() if key in retained_ids}
        return entry

    def _record_queued_cancellation(self, task_id, task):
        """Retain accepted work without pretending it started or changing the active owner."""
        completed_at = time.time()
        return self._retain_terminal_task({
            "task_id": task_id,
            "name": task.get("name"),
            "sid": task.get("sid"),
            "queued_at": task.get("queued_at"),
            "started_at": None,
            "completed_at": completed_at,
            "updated_at": completed_at,
            "progress": 0,
            "status": "cancelled",
            "message": "Cancelled before execution.",
            **self._run_identity_payload(task.get("runtimeHints")),
            **self._run_navigation_payload(task.get("runtimeHints")),
        })

    def record_node_progress(self, payload):
        if not self.current_task or not isinstance(payload, dict):
            return payload
        task_id = payload.get("task_id")
        if task_id and task_id != self.current_task.get("task_id"):
            return payload
        now = time.time()
        node_progress = payload.get("progress")
        prior_node_progress = self.current_task.get("node_progress")
        prior_current_step = self.current_task.get("current_step")
        prior_phase = self.current_task.get("phase")
        next_phase = payload.get("phase") or prior_phase
        phase_changed = next_phase != prior_phase
        if phase_changed:
            for field in _PHASE_PROGRESS_FIELDS:
                payload.setdefault(field, None)
        elif "component" in payload and payload["component"] != self.current_task.get("component"):
            payload.setdefault("shard_current", None)
            payload.setdefault("shard_total", None)
        phase_started_at = self.current_task.get("_phase_started_at")
        phase_timings = self.current_task.setdefault("phase_timings", {})
        if not isinstance(phase_timings, dict):
            phase_timings = {}
            self.current_task["phase_timings"] = phase_timings
        if phase_changed:
            if prior_phase and isinstance(phase_started_at, (int, float)):
                phase_timings[prior_phase] = float(phase_timings.get(prior_phase, 0.0)) + max(
                    0.0, now - float(phase_started_at)
                )
            self.current_task["_phase_started_at"] = now
        elif not isinstance(phase_started_at, (int, float)):
            self.current_task["_phase_started_at"] = now
        self.current_task.update(
            {
                "updated_at": now,
                "last_heartbeat_at": payload.get("last_heartbeat_at") or now,
                "current_node": payload.get("node") or self.current_task.get("current_node"),
                "node_progress": node_progress,
                "phase": next_phase,
                "message": payload.get("message") or self.current_task.get("message"),
            }
        )
        # A same-phase message can omit metrics. Explicit nulls clear them in
        # both the live event and the queue/terminal receipt. Phase durations
        # remain recorded independently when the phase-local counters reset.
        for field in (*_PHASE_PROGRESS_FIELDS, "resource_snapshot"):
            if field in payload:
                self.current_task[field] = payload[field]
        if isinstance(node_progress, (int, float)) and node_progress >= 0:
            completed = float(self.current_task.get("completed_progress", 0.0))
            node_weight = float(self.current_task.get("current_node_weight", 0.0))
            overall = min(100.0, max(completed, completed + node_weight * min(100.0, float(node_progress)) / 100.0))
            self.current_task["progress"] = int(overall)
            payload["overall_progress"] = int(overall)
        payload["updated_at"] = now
        payload["last_heartbeat_at"] = self.current_task.get("last_heartbeat_at")
        payload["phase_timings"] = deepcopy(phase_timings)
        # The node-start snapshot is force-written with indeterminate progress.
        # A generator often publishes 0/N immediately afterward, inside the
        # normal 200 ms write throttle, and may then spend minutes in its first
        # offloaded model step. Force only that indeterminate-to-measurable
        # transition so a refreshed client and the process-external
        # notification shelf retain honest denoising state throughout it.
        first_measurable_sample = (
            isinstance(node_progress, (int, float))
            and node_progress >= 0
            and (not isinstance(prior_node_progress, (int, float)) or prior_node_progress < 0)
        ) or (
            payload.get("current_step") == 0 and prior_current_step is None and payload.get("total_steps") is not None
        )
        self._persist_supervisor_queue_state(force=first_measurable_sample or bool(prior_phase and phase_changed))
        return payload

    def _get_queue(self):
        # task_list_sorted = {k: v for k, v in sorted(self.queued_tasks.items(), key=lambda x: x[1]['queued_at'], reverse=True)}
        # filter out keys that are not needed for the client
        queued_tasks = {
            k: {
                "name": v["name"],
                "sid": v["sid"],
                "queued_at": v["queued_at"],
                "task_id": k,
                "queue_position": index + 1,
                **self._run_identity_payload(v.get("runtimeHints")),
                **self._run_navigation_payload(v.get("runtimeHints")),
            }
            for index, (k, v) in enumerate(self.queued_tasks.items())
        }

        current_task = self._current_task_snapshot()

        return queued_tasks, current_task

    def _persist_supervisor_queue_state(self, *, force=False):
        """Expose queue truth to the process-external emergency control plane."""
        path = getattr(self, "_supervisor_queue_state_path", None)
        lock = getattr(self, "_supervisor_queue_state_lock", None)
        if path is None or lock is None:
            # Lightweight WebServer fixtures and unsupervised embeddings do
            # not configure the process-external control plane.
            return
        now = time.monotonic()
        last_write = getattr(self, "_supervisor_queue_last_write", 0.0)
        if not force and now - last_write < 0.2:
            return
        with lock:
            now = time.monotonic()
            last_write = getattr(self, "_supervisor_queue_last_write", 0.0)
            if not force and now - last_write < 0.2:
                return
            queued, current = self._get_queue()
            payload = {
                "workerPid": os.getpid(),
                "updatedAt": time.time(),
                "queued": queued,
                "current": current,
                "recent": self.recent_tasks,
            }
            temporary = path.with_suffix(path.suffix + ".tmp")
            try:
                _write_json_atomic(path, payload)
                self._supervisor_queue_last_write = now
            except Exception:
                logger.warning("Could not persist supervisor queue state", exc_info=True)
                try:
                    temporary.unlink(missing_ok=True)
                except (OSError, TypeError, ValueError):
                    pass

    async def queue_task(
        self,
        task,
        args,
        future,
        sid,
        name=None,
        runtime_hints=None,
        optional_runtime_requirement=None,
        decode_recovery=None,
    ):
        if self._runtime_mutation_gate is not None:
            raise OverlayInstallBusy(
                "Runtime work is unavailable during runtime mutation or recovery."
            )
        task_name = name or f"Unnamed task ({task.__name__})"
        graph = (
            args[0]
            if task_name == "Graph execution" and isinstance(args, tuple) and args and isinstance(args[0], dict)
            else None
        )
        overlay_status = os.environ.get("MODIFF_RUNTIME_OVERLAY_STATUS", "base")
        if overlay_status in {
            "busy_recovery_only",
            "repair_required",
            "restart_required",
        }:
            requirement = (
                graph_optional_runtime_requirement(graph)
                if graph is not None
                else optional_runtime_requirement
            )
            base_requirement = bool(
                isinstance(requirement, dict)
                and requirement.get("delivery") == "base"
                and requirement.get("requiredNow") is False
                and requirement.get("state") == "base_satisfied"
            )
            if requirement is not None and not base_requirement:
                raise OverlayInstallBusy(
                    "Runtime work is unavailable during runtime mutation or recovery."
                )
        task_id = nanoid.generate(size=12)
        runtime_hints = (
            self._coerce_runtime_hints(graph.get("runtimeHints"))
            if graph
            else self._coerce_runtime_hints(runtime_hints)
        )
        if graph is not None:
            if runtime_hints is None:
                graph.pop("runtimeHints", None)
            else:
                # Replace the untrusted object before the graph is copied,
                # queued, persisted, or later inspected by plan application.
                graph["runtimeHints"] = runtime_hints

        if graph is not None:
            from modiff.ancillary_execution import validate_execution_purpose
            validate_execution_purpose(graph, getattr(self, 'modules', None))

        self.queued_tasks[task_id] = {
            "task": task,
            "args": args,
            "future": future,
            "sid": sid,
            "queued_at": time.time(),
            "name": task_name,
            "runtimeHints": runtime_hints,
        }
        if decode_recovery is not None:
            self.queued_tasks[task_id]["decode_recovery"] = decode_recovery
        preview_state = None
        if graph is not None:
            self.task_graphs[task_id] = deepcopy(graph)
            try:
                preview_state = await self._run_studio_history_mutation(
                    self._mark_studio_preview_slots_pending, graph, task_id
                )
            except asyncio.CancelledError:
                # The pending transaction has drained before cancellation is
                # raised. Do not strand a queued entry that was never enqueued.
                self.queued_tasks.pop(task_id, None)
                self.task_graphs.pop(task_id, None)
                await self._run_studio_history_mutation(
                    self._mark_studio_preview_run_terminal, task_id, "cancelled"
                )
                raise
        await self.main_queue.put((task, args, future, task_id))
        self._persist_supervisor_queue_state(force=True)

        task_list, current_task = self._get_queue()

        queued_message = {
            "type": "task_queued",
            "task_id": task_id,
            "sid": sid,
            **self._run_identity_payload(runtime_hints),
            "queued": task_list,
            "current": current_task,
        }
        if preview_state and preview_state["previewSlots"]:
            queued_message["preview_slots"] = preview_state["previewSlots"]
            queued_message["preview_state_revision"] = preview_state["revision"]
        self.queue_message(queued_message)

        return task_id

    async def get_queue(self, _):
        """
        HTTP endpoint to return the tasks queue and the current task.
        """
        task_list, current_task = self._get_queue()
        return web.json_response(
            {
                "queued": task_list,
                "current": current_task,
                # Completed workflow snapshots are available lazily from
                # /runs/{task_id}; do not resend dozens of full graphs on every
                # queue poll.
                "recent": compact_task_history(self.recent_tasks),
            }
        )

    @staticmethod
    def _studio_output_identity_values(output, key, provenance_key):
        values = set()

        def add(value):
            if value is None:
                return
            normalized = str(value).strip()
            if normalized:
                values.add(normalized)

        add(output.get(key))
        for container_key in ("provenance", "backendProvenance"):
            container = output.get(container_key)
            if isinstance(container, dict):
                add(container.get(provenance_key))
        media_items = output.get("mediaItems")
        if isinstance(media_items, list):
            for item in media_items:
                if isinstance(item, dict):
                    add(item.get(key))
        return values

    def _studio_outputs_for_run(self, task_id, client_run_id=None):
        """Return persisted outputs whose recorded run identity matches exactly."""
        normalized_task_id = str(task_id or "").strip()
        normalized_client_run_id = str(client_run_id or "").strip()
        if not normalized_task_id:
            return []

        matches = []
        with self.studio_history_file_lock:
            outputs = self._read_studio_outputs(task_id=normalized_task_id)
        for output in outputs:
            if not isinstance(output, dict):
                continue
            task_ids = self._studio_output_identity_values(output, "taskId", "backendExecutionId")
            if task_ids != {normalized_task_id}:
                continue
            if normalized_client_run_id:
                client_run_ids = self._studio_output_identity_values(output, "clientRunId", "clientRunId")
                # Exact task identity is sufficient for legacy records that
                # predate client-run IDs. When present, however, every recorded
                # client identity must agree with the originating run.
                if client_run_ids and client_run_ids != {normalized_client_run_id}:
                    continue
            matches.append(output)
        return matches

    async def get_run(self, request):
        task_id = request.match_info.get("task_id")
        task = None
        if self.current_task and self.current_task.get("task_id") == task_id:
            task = self._current_task_snapshot()
        elif task_id in self.queued_tasks:
            task = self._get_queue()[0].get(task_id)
        else:
            task = next((item for item in self.recent_tasks if item.get("task_id") == task_id), None)
        if task is None:
            return web.json_response({"error": True, "message": "Run not found."}, status=404)
        graph = self.task_graphs.get(task_id)
        # Capture event-loop-owned queue identity before yielding. History
        # lookup, graph receipt assembly, and JSON encoding belong off-loop.
        return await asyncio.to_thread(self._run_detail_response, task_id, dict(task), graph)

    def _run_detail_response(self, task_id, task, graph):
        runtime_hints = graph.get("runtimeHints") if isinstance(graph, dict) else None
        client_run_id = runtime_hints.get("clientRunId") if isinstance(runtime_hints, dict) else None
        if not client_run_id and isinstance(task, dict):
            client_run_id = task.get("client_run_id")
        outputs = self._studio_outputs_for_run(task_id, client_run_id)
        if not isinstance(runtime_hints, dict):
            for output in reversed(outputs):
                api_graph = output.get("apiGraphSnapshot") if isinstance(output, dict) else None
                persisted_hints = api_graph.get("runtimeHints") if isinstance(api_graph, dict) else None
                if isinstance(persisted_hints, dict):
                    runtime_hints = self._coerce_runtime_hints(persisted_hints)
                    break
        workflow_id = runtime_hints.get("workflowTabId") if isinstance(runtime_hints, dict) else None
        workflow_title = runtime_hints.get("workflowTitle") if isinstance(runtime_hints, dict) else None
        workflow_snapshot = runtime_hints.get("workflowSnapshot") if isinstance(runtime_hints, dict) else None
        if isinstance(task, dict):
            workflow_id = workflow_id or task.get("workflow_tab_id")
            workflow_title = workflow_title or task.get("workflow_title")
            workflow_snapshot = workflow_snapshot or task.get("workflow_snapshot")
        response = {
            "task": task,
            "workflow_id": workflow_id,
            "workflow_title": workflow_title,
            "workflow_snapshot": workflow_snapshot,
            "outputs": outputs,
        }
        if hasattr(graph, "sample_result"):
            response["sample"] = graph.sample_result
        from modiff.material_decode_recovery import decode_recovery_status
        recovery = decode_recovery_status(self, task)
        if recovery is not None:
            response["recovery"] = recovery
        return web.json_response(response)

    async def retry_decode(self, request):
        from modiff.material_decode_recovery import DecodeRecoveryUnavailable, queueable_retry

        source_id = request.match_info.get("task_id")

        def unavailable(message):
            return web.json_response({"error": True, "message": message,
                                      "error_code": "decode_recovery_unavailable"}, status=409)

        try:
            body = await self._strict_runtime_control_json(
                request, allowed={"sid", "enableVaeTiling"}, required={"sid"}
            )
            sid = body["sid"]
            enable_tiling = body.get("enableVaeTiling", False)
            if (not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", sid)
                    or type(enable_tiling) is not bool):
                raise ValueError("A session ID and an optional boolean VAE tiling choice are required.")
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        task = next((item for item in self.recent_tasks if item.get("task_id") == source_id), None)
        if task is None:
            return web.json_response({"error": True, "message": "Run not found."}, status=404)
        if (source_id in self._decode_recovery_submissions or any(
                ((item or {}).get("decode_recovery") or {}).get("sourceTaskId") == source_id
                for item in [self.current_task, *self.queued_tasks.values()])):
            return unavailable("A decode retry for this run is already queued or running.")

        self._decode_recovery_submissions.add(source_id)
        try:
            graph = await asyncio.to_thread(queueable_retry, self, task, sid, enable_tiling)
            if not any(item is task for item in self.recent_tasks):
                return unavailable("The originating failed decode is no longer retained.")
            return await self._queue_graph_response(graph, decode_recovery={
                "sourceTaskId": source_id, "enableVaeTiling": enable_tiling,
            })
        except (DecodeRecoveryUnavailable, OverlayInstallBusy, _RuntimeCleanupSnapshotUnavailable) as exc:
            return unavailable(str(exc))
        finally:
            self._decode_recovery_submissions.discard(source_id)

    async def delete_task(self, request):
        """
        HTTP endpoint to delete a task from the queue.
        """
        task_id = request.match_info.get("task_id")
        if task_id in self.queued_tasks:
            task = self.queued_tasks.pop(task_id)
            terminal_entry = self._record_queued_cancellation(task_id, task)
            # Publish accepted cancellation before yielding to the preview
            # transaction, even if the requesting browser navigates away.
            self._persist_supervisor_queue_state(force=True)
            preview_state = await self._run_studio_history_mutation(
                self._mark_studio_preview_run_terminal, task_id, "cancelled"
            )
            self._persist_supervisor_queue_state(force=True)
            logger.info(f"Task {task_id} {task['name']} deleted from queue.")
            task_list, current_task = self._get_queue()
            self.queue_message(
                {
                    "type": "task_cancelled",
                    "task_id": task_id,
                    **self._run_identity_payload(task.get("runtimeHints")),
                    "status": terminal_entry["status"],
                    "message": terminal_entry["message"],
                    "completed_at": terminal_entry["completed_at"],
                    "recent": compact_task_history(self.recent_tasks),
                    "queued": task_list,
                    "current": current_task,
                }
            )
            response = {"error": False, "task_id": task_id, "queued": task_list, "current": current_task}
            if preview_state:
                response.update(
                    preview_slots=preview_state["previewSlots"],
                    preview_state_revision=preview_state["revision"],
                )
            return web.json_response(response)
        elif self.current_task and self.current_task["task_id"] == task_id:
            return web.json_response(
                {"error": True, "message": "Task is already running and cannot be cancelled.", "task_id": task_id},
                status=400,
            )

        return web.json_response(
            {"error": True, "message": "Task not found in queue.", "task_id": task_id}, status=404
        )

    async def _main_worker(self):
        try:
            while not self._shutdown_event.is_set():
                try:
                    # Use wait_for with a timeout to check shutdown periodically
                    queue_item = await asyncio.wait_for(self.main_queue.get(), timeout=1.0)

                    # Check for sentinel value (None) indicating shutdown
                    if queue_item is None:
                        self.main_queue.task_done()
                        break

                    task, args, future, task_id = queue_item

                    if task_id not in self.queued_tasks:
                        logger.debug(f"Task {task_id} was cancelled, skipping.")
                        if future:
                            future.set_exception(asyncio.CancelledError(f"Task {task_id} was cancelled"))
                        self.main_queue.task_done()
                        continue

                    current_task = self.queued_tasks.pop(task_id)
                    runtime_hints = current_task.get("runtimeHints")

                    self.current_task = {
                        "task_id": task_id,
                        "task": task,
                        "name": current_task["name"],
                        "sid": current_task["sid"],
                        "started_at": time.time(),
                        "progress": 0,
                        "attempt_index": 0,
                        "args": args,
                        "runtimeHints": runtime_hints,
                        # The selected Auto recipe is known at admission time.
                        # Expose it throughout execution instead of leaving the
                        # supervisor/notification snapshot blank until the
                        # terminal receipt is assembled.
                        "resourceCandidateId": (
                            runtime_hints.get("autoResourceCandidateId") if isinstance(runtime_hints, dict) else None
                        ),
                    }
                    if current_task.get("decode_recovery"):
                        self.current_task["decode_recovery"] = current_task["decode_recovery"]
                    if current_task.get("name") == "Graph execution":
                        self.current_task.update(self._initial_graph_execution_state(args))
                        self.current_task["_phase_started_at"] = time.time()
                        self.current_task["phase_timings"] = {}
                    runtime_deadline_handle = None
                    self._persist_supervisor_queue_state(force=True)
                    task_list, current_task = self._get_queue()
                    self.queue_message(
                        {
                            "type": "task_started",
                            "task_id": task_id,
                            "attempt_index": 0,
                            **self._current_run_identity_payload(),
                            "queued": task_list,
                            "current": current_task,
                        }
                    )
                    # Give aiohttp one scheduling turn to flush the graph-queued
                    # response before model loading begins in the executor. Some
                    # pipeline loaders hold the GIL for long stretches; without
                    # this grace period the client can time out even though the
                    # graph was accepted and is already running.
                    if current_task.get("name") == "Graph execution":
                        await asyncio.sleep(0.05)
                    terminal_status = "completed"
                    failure_payload = None
                    failure = None
                    try:
                        if isinstance(args, tuple):
                            callback = partial(task, *args)
                        elif isinstance(args, dict):
                            callback = partial(task, **args)
                        else:
                            callback = partial(task, args)
                        serialize_model_io = current_task.get("name") == "Graph execution"
                        waiting_for_cache = self._node_cache_lock.locked()
                        if waiting_for_cache or (serialize_model_io and self.serialize_model_io and self.model_io_lock.locked()):
                            self.current_task.update(
                                {
                                    "phase": "waiting_for_node_cache" if waiting_for_cache else "waiting_for_model_io",
                                    "message": (
                                        "Waiting for the previous model or node-cache operation to finish safely."
                                        if waiting_for_cache else
                                        "Waiting for the active app-managed model download to finish safely."
                                    ),
                                    "updated_at": time.time(),
                                }
                            )
                            self.queue_message(
                                {
                                    "type": "task_progress",
                                    "task_id": task_id,
                                    **self._current_run_identity_payload(),
                                    "progress": 0,
                                    "phase": self.current_task["phase"],
                                    "message": self.current_task["message"],
                                }
                            )
                        def arm_runtime_deadline():
                            nonlocal runtime_deadline_handle
                            runtime_deadline_handle = self._schedule_task_runtime_deadline(
                                task_id,
                                runtime_hints,
                            )

                        def run_unless_cancelled():
                            if self.current_task and self.current_task.get("interrupt_requested"):
                                return None
                            return callback()

                        result = await self._with_node_cache_lease(
                            lambda: self._run_executor_callback(
                                run_unless_cancelled,
                                serialize_model_io=serialize_model_io,
                                on_start=arm_runtime_deadline,
                            )
                        )

                        interrupt_reason = (
                            self.current_task.get("interrupt_reason")
                            if self.current_task
                            else None
                        )
                        if interrupt_reason == "runtime_deadline":
                            raise self._task_runtime_deadline_error(
                                self.current_task.get("runtime_deadline_seconds")
                            )
                        if self.current_task and self.current_task.get("interrupt_requested"):
                            terminal_status = "cancelled"
                        if future and terminal_status == "completed":
                            future.set_result(result)
                        elif future and terminal_status == "cancelled":
                            future.set_exception(asyncio.CancelledError("Execution interrupted by the user."))
                    except Exception as e:
                        interrupt_reason = (
                            self.current_task.get("interrupt_reason")
                            if self.current_task
                            else None
                        )
                        failure = (
                            self._task_runtime_deadline_error(
                                self.current_task.get("runtime_deadline_seconds")
                            )
                            if interrupt_reason == "runtime_deadline"
                            else e
                        )
                        interrupted_by_user = bool(
                            self.current_task
                            and self.current_task.get("interrupt_requested")
                            and interrupt_reason != "runtime_deadline"
                        )
                        terminal_status = "cancelled" if interrupted_by_user else "failed"
                        if interrupted_by_user:
                            if future:
                                future.set_exception(asyncio.CancelledError("Execution interrupted by the user."))
                            continue
                        traceback_text = getattr(failure, "modiff_traceback", None) or traceback.format_exc()
                        logger.error(f"Error occurred in {traceback_text}")
                        task_list, _ = self._get_queue()
                        failure_payload = self._exception_payload(
                            failure,
                            task_id=task_id,
                            sid=self.current_task["sid"] if self.current_task else None,
                            node_id=getattr(failure, "modiff_node_id", None),
                            node_name=getattr(failure, "modiff_node_name", None),
                            traceback_text=traceback_text,
                        )
                        self._record_auto_resource_failure(
                            failure,
                            {
                                "category": failure_payload.get("category"),
                                "error_code": failure_payload.get("error_code"),
                                "message": failure_payload.get("message"),
                                "recovery_hint": failure_payload.get("recovery_hint"),
                            },
                        )
                        if future:
                            future.set_exception(failure)
                    finally:
                        if runtime_deadline_handle is not None:
                            runtime_deadline_handle.cancel()
                        runtime_cleanup = None
                        from modiff.ancillary_owner_lifecycle import preserve_failed_attempt, clear_attempt
                        if terminal_status in {"cancelled", "failed"} and not preserve_failed_attempt(self):
                            # A failed or cancelled graph must not leave model,
                            # node, component, or allocator ownership behind for
                            # the next queued run. Cancellation is cooperative
                            # inside third-party model loading, so teardown runs
                            # immediately after that call returns and before the
                            # worker advances the queue.
                            def release_failed_attempt():
                                self._release_exception_frames(failure)
                                return self._release_runtime_caches_for_retry()

                            runtime_cleanup = await self._with_node_cache_lease(
                                lambda: self._run_executor_callback(release_failed_attempt)
                            )
                            self._last_auto_model_family = None
                            self._last_auto_resource_signature = None
                        clear_attempt(self)
                        if self.current_task:
                            task_sid = self.current_task.get("sid")
                            task_name = self.current_task.get("name")
                            attempt_index = self.current_task.get("attempt_index")
                            terminal_entry = self._record_terminal_task(terminal_status, error_payload=failure_payload)
                            preview_state = await self._run_studio_history_mutation(
                                self._mark_studio_preview_run_terminal, task_id, terminal_status
                            )
                            task_list, _ = self._get_queue()
                            terminal_message = {
                                "type": "task_completed"
                                if terminal_status == "completed"
                                else "task_cancelled"
                                if terminal_status == "cancelled"
                                else "task_failed",
                                "task_id": task_id,
                                "name": task_name,
                                "attempt_index": attempt_index,
                                **self._current_run_identity_payload(),
                                "completed_at": terminal_entry.get("completed_at") if terminal_entry else time.time(),
                                "queued": task_list,
                                "current": None,
                                "sid": task_sid,
                                "status": terminal_status,
                                "recent": self.recent_tasks,
                            }
                            if terminal_status == "completed":
                                terminal_message["args"] = args
                            elif terminal_status == "cancelled":
                                terminal_message["message"] = "Execution interrupted by the user."
                            elif isinstance(failure_payload, dict):
                                terminal_message.update(failure_payload)
                            if (
                                runtime_cleanup is not None
                                and not (
                                    isinstance(failure_payload, dict)
                                    and failure_payload.get("category")
                                    == "optional_runtime"
                                )
                            ):
                                terminal_message["runtimeCleanup"] = runtime_cleanup
                            if preview_state:
                                terminal_message["preview_slots"] = preview_state["previewSlots"]
                                terminal_message["preview_state_revision"] = preview_state["revision"]
                            self.queue_message(terminal_message)
                            self.current_task = None
                            self._persist_supervisor_queue_state(force=True)
                        self.main_queue.task_done()
                        self.interrupt_flag = False

                except asyncio.TimeoutError:
                    # Timeout is expected, just continue to check shutdown
                    continue

        except Exception as e:
            logger.error(f"Main worker error: {e}")
        finally:
            logger.debug("Main worker shutting down")

    async def _with_node_cache_lease(self, operation, *, busy_operation=None):
        return await self._with_action_lease(self._node_cache_lock, operation, busy_operation=busy_operation)

    async def _with_action_lease(self, lock, operation, *, busy_operation=None):
        # asyncio.Lock acquires an unlocked lock without yielding. Check here,
        # immediately before acquisition, so advisory HTTP inspection never
        # queues behind model work that started after its initial idle check.
        if busy_operation is not None and lock.locked():
            return await busy_operation()
        async with lock:
            task = asyncio.ensure_future(operation())
            cancelled = False
            while True:
                try:
                    result = await asyncio.shield(task)
                    break
                except asyncio.CancelledError:
                    if task.done():
                        raise
                    # HTTP cancellation does not stop an executor thread. Even
                    # repeated cancellation must retain ownership until it ends.
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
            return result

    async def _run_executor_callback(self, callback, *, serialize_model_io=False, on_start=None, model_work=True):
        loop = self.loop or asyncio.get_running_loop()
        # Accelerator libraries retain workspaces per thread. The shared HTTP
        # pool rotates workers between runs, accumulating one workspace per
        # worker. Keep model calls/teardown on one thread, separate from control
        # requests, while retaining the existing graph and ownership leases.
        if model_work and self._model_executor is None:
            self._model_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="modiff-model")
        executor = self._model_executor if model_work else None

        def run_after_resource_probe():
            # A probe that began while idle must finish before model allocator
            # activity begins. Once current_task is set, subsequent resource
            # samples take the non-Torch path. Never wait on this lock in aiohttp.
            with self._runtime_resource_lock:
                pass
            if model_work:
                previous_binding = getattr(self, '_model_executor_thread_binding', None)
                self._model_executor_thread_binding = (id(self._model_executor), threading.get_ident())
                try:
                    return callback()
                finally:
                    self._model_executor_thread_binding = previous_binding
            return callback()

        if serialize_model_io and self.serialize_model_io:
            async with self.model_io_lock:
                if on_start is not None:
                    on_start()
                return await loop.run_in_executor(executor, run_after_resource_probe)
        if on_start is not None:
            on_start()
        return await loop.run_in_executor(executor, run_after_resource_probe)

    async def _background_worker(self):
        try:
            while not self._shutdown_event.is_set():
                try:
                    # Use wait_for with a timeout to check shutdown periodically
                    queue_item = await asyncio.wait_for(self.background_queue.get(), timeout=1.0)

                    # Check for sentinel value (None) indicating shutdown
                    if queue_item is None:
                        self.background_queue.task_done()
                        break

                    task, args = queue_item

                    try:
                        if isinstance(args, tuple):
                            await task(*args)
                        elif isinstance(args, dict):
                            await task(**args)
                        else:
                            await task(args)
                    except Exception as e:
                        logger.error(f"Error processing background task: {e}")
                        # logger.error(f"Error occurred in {traceback.format_exc()}")
                    finally:
                        self.background_queue.task_done()

                except asyncio.TimeoutError:
                    # Timeout is expected, just continue to check shutdown
                    continue

        except Exception as e:
            logger.error(f"Background worker error: {e}")
        finally:
            logger.debug("Background worker shutting down")

    """
    ╭─────────────────────╮
       Basic HTTP Routes
    ╰─────────────────────╯
    """

    async def index(self, _):
        response = web.FileResponse("web/index.html")
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

    async def favicon(self, _):
        return web.FileResponse("web/favicon.ico")

    async def user_assets(self, request):
        module = request.match_info.get("module")
        file = request.match_info.get("file")
        try:
            content = await asyncio.to_thread(self._extension_store().asset, module, file)
        except (ValueError, OSError):
            return web.HTTPNotFound(text="Approved custom asset not found")
        import mimetypes
        response = web.Response(body=content, content_type=mimetypes.guess_type(file)[0] or 'application/octet-stream')
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

        return response

    """
    ╭─────────────────────────╮
       Nodes & Fields Routes
    ╰─────────────────────────╯
    """

    def _available_runtime_devices(self):
        # Keep both spellings because older node contracts expose ``cpu:0``
        # while newer Diffusers loaders use the canonical ``cpu`` spelling.
        # PyTorch accepts both and neither should be presented as unavailable.
        devices = ["cpu", "cpu:0"]
        try:
            import torch as torch_runtime

            if torch_runtime.cuda.is_available():
                devices.extend(f"cuda:{index}" for index in range(max(1, torch_runtime.cuda.device_count())))
        except Exception:
            torch_runtime = None
        try:
            xpu = getattr(torch_runtime, "xpu", None)
            if xpu is not None and callable(getattr(xpu, "is_available", None)) and xpu.is_available():
                count = xpu.device_count() if callable(getattr(xpu, "device_count", None)) else 1
                devices.extend(f"xpu:{index}" for index in range(max(1, int(count))))
        except Exception:
            pass
        try:
            mps = getattr(getattr(torch_runtime, "backends", None), "mps", None)
            if mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available():
                devices.append("mps")
        except Exception:
            pass
        return list(dict.fromkeys(devices))

    @staticmethod
    def _option_label(value, fallback):
        if isinstance(value, dict):
            label = value.get("label") or value.get("name") or value.get("title") or fallback
            if isinstance(label, (list, tuple)):
                label = next((item for item in label if str(item).strip()), fallback)
            return str(label)
        text = str(value)
        return text if text else str(fallback)

    def _runtime_choice_capabilities(self):
        cached = getattr(self, "_runtime_choice_capabilities_cache", None)
        if isinstance(cached, dict):
            return cached
        try:
            import torch as torch_runtime
            from modules.DiffusersRuntime.main import build_runtime_capabilities

            devices = self._available_runtime_devices()
            if any(value.startswith("cuda:") for value in devices):
                device = {"type": "cuda", "device": next(value for value in devices if value.startswith("cuda:"))}
            elif any(value.startswith("xpu:") for value in devices):
                device = {"type": "xpu", "device": next(value for value in devices if value.startswith("xpu:"))}
            elif "mps" in devices:
                device = {"type": "mps", "device": "mps"}
            else:
                device = {"type": "cpu", "device": "cpu"}
            cached = build_runtime_capabilities(
                {"devices": [device]},
                torch_module=torch_runtime,
            )
        except Exception as exc:
            logger.debug("Could not build runtime option capabilities: %s", exc)
            cached = {}
        self._runtime_choice_capabilities_cache = cached
        return cached

    def _runtime_choice_compatibility(self, field_name, value):
        capabilities = self._runtime_choice_capabilities()
        normalized_field = str(field_name or "").strip().lower()
        normalized_value = str(value or "").strip()
        if normalized_field == "weight_loading_mode" and normalized_value == "ssd_stream":
            if "cuda:0" not in self._available_runtime_devices() or (capabilities.get("dtypes") or {}).get("bfloat16") is False:
                return False, "SSD streaming requires a primary CUDA or ROCm device with BF16 support."
        if normalized_field == "attention_backend":
            if normalized_value == "auto":
                return True, None
            option = (capabilities.get("attention_backends") or {}).get(normalized_value)
            if normalized_value in SCOPED_ATTENTION_BACKENDS and not isinstance(option, dict):
                return False, "Could not verify this device. Refresh capabilities or choose Automatic."
            if isinstance(option, dict) and not option.get("available", False):
                return False, str(option.get("reason") or "This attention backend is unavailable.")
        quantization_fields = {"backend", "quant_type", "quantization_mode"}
        if normalized_field in quantization_fields:
            option = (capabilities.get("quantization_backends") or {}).get(normalized_value)
            if isinstance(option, dict) and not option.get("available", False):
                return False, str(option.get("reason") or "This quantization backend is unavailable.")
        if normalized_field in {"dtype", "compute_dtype", "bnb_4bit_compute_dtype"} and normalized_value:
            option = (capabilities.get("dtypes") or {}).get(normalized_value)
            if option is False:
                return False, f"{normalized_value} is not supported by the active runtime."
        return True, None

    def _option_descriptors(self, field_name, field_definition):
        options = field_definition.get("options")
        if not isinstance(options, (list, tuple, dict)):
            return None
        # UI groups use ``options`` as an ordered list of child field keys,
        # not as user-selectable choices. Keep that structural contract intact.
        if str(field_definition.get("display") or "").strip().lower() == "ui_group":
            return None
        dependencies = field_definition.get("optionDependencies")
        if dependencies is None:
            source = field_definition.get("optionsSource")
            dependencies = source if isinstance(source, dict) else None

        entries = []
        is_device_field = is_device_option_field(field_name)
        available_devices = set(self._available_runtime_devices()) if is_device_field else None
        if available_devices is not None:
            declared = options.keys() if isinstance(options, dict) else options
            declared_values = {str(value) for value in declared if not str(value).startswith("__")}
            additional_devices = sorted(
                (value for value in available_devices
                 if resolve_device_option(value, declared_values) not in declared_values),
                key=lambda value: (
                    0 if value.startswith(("cuda:", "xpu:")) or value == "mps" else 1,
                    value,
                ),
            )
            if isinstance(options, dict):
                options = {
                    **options,
                    **{value: value for value in additional_devices},
                }
            else:
                options = [*options, *additional_devices]
        iterable = options.items() if isinstance(options, dict) else ((str(value), value) for value in options)
        for value, option in iterable:
            if str(value).startswith("__"):
                entries.append((str(value), option))
                continue
            option_value = str(value) if isinstance(options, dict) else str(option)
            compatible = (
                available_devices is None or resolve_device_option(option_value, available_devices) in available_devices
            )
            disabled_reason = None
            if compatible:
                compatible, disabled_reason = self._runtime_choice_compatibility(field_name, option_value)
            descriptor = {
                "schemaVersion": 1,
                "value": option_value,
                "label": ("Stream weights from SSD" if field_name == "weight_loading_mode" and option_value == "ssd_stream"
                          else self._option_label(option, option_value)),
                "compatibility": "compatible" if compatible else "incompatible",
                "availability": "installed" if compatible else "unavailable",
                "installationState": "installed" if compatible else "unavailable",
            }
            if dependencies:
                descriptor["dependencies"] = deepcopy(dependencies)
            if not compatible:
                descriptor["disabledReason"] = disabled_reason or (
                    "This device is not available in the current runtime."
                    if available_devices is not None
                    else "This option is not available in the current runtime."
                )
            entries.append((str(value), descriptor))
        if isinstance(options, dict):
            return {key: value for key, value in entries}
        return [value for _, value in entries]

    def _runtime_option_catalog(self):
        catalog = {}
        for module, actions in self.modules.items():
            for action, values in actions.items():
                if values.get("hidden", False):
                    continue
                node_options = {}
                for field_name, field_definition in (values.get("params") or {}).items():
                    descriptors = self._option_descriptors(field_name, field_definition)
                    if descriptors is not None:
                        node_options[field_name] = descriptors
                if node_options:
                    catalog[f"{module}.{action}"] = node_options
        return catalog

    def describe_node_params(self, params):
        """Return browser-safe fields using the same versioned option contract."""
        described = deepcopy(params or {})
        for field_name, field_definition in described.items():
            if not isinstance(field_definition, dict):
                continue
            field_definition.pop("postProcess", None)
            field_definition.pop("runtimeOptions", None)
            option_descriptors = self._option_descriptors(field_name, field_definition)
            if option_descriptors is not None:
                field_definition["options"] = option_descriptors
                # The server owns these hardware/package statuses. Dynamic
                # model actions may still own other fields and enum membership.
                # Never inherit this marker from uploaded/saved field metadata.
                if "optionsSource" not in field_definition:
                    normalized = str(field_name or "").strip().lower()
                    if is_device_option_field(field_name):
                        field_definition["runtimeOptions"] = "choices"
                    elif normalized == "attention_backend":
                        # The installed Modular loader and execution recipe
                        # own their respective provider lists on saved cards.
                        values = {option.get("value") for option in option_descriptors if isinstance(option, dict)}
                        live = ({"inherit", "_native_flash", "_native_cudnn"} <= values
                                or values.issuperset(SCOPED_ATTENTION_BACKENDS))
                        field_definition["runtimeOptions"] = "choices" if live else "availability"
                    elif normalized == "weight_loading_mode" and any(
                        option.get("value") == "ssd_stream" for option in option_descriptors if isinstance(option, dict)
                    ):
                        # Fixed recipes still ship their authored choices. A
                        # live loader can offer the additional runtime mode.
                        field_definition["runtimeOptions"] = "choices"
                    elif normalized in {
                        "dtype", "compute_dtype", "bnb_4bit_compute_dtype",
                        "backend", "quant_type", "quantization_mode",
                    }:
                        field_definition["runtimeOptions"] = "availability"
        return described

    async def runtime_options(self, _request):
        return web.json_response(
            {
                "schemaVersion": 1,
                "generatedAt": time.time(),
                "nodes": self._runtime_option_catalog(),
            }
        )

    def _describe_registered_node(self, module, action, values):
        params = values.get("params", {})
        described = self.describe_node_params(params)
        if "operation" not in values:
            # Raw library cards haven't gone through operation authoring. Keep
            # resolved operations, saved graphs, and registry definitions intact.
            from modiff.operation_catalog import fresh_library_defaults
            for key, value in fresh_library_defaults(module, action, params).items():
                described[key]["value"] = value
        return {
            "module": module,
            "action": action,
            "type": values.get("type", "custom"),
            "label": values.get("label", f"{module}: {action}"),
            "category": values.get("category", "default"),
            "description": values.get("description", ""),
            **({"searchTerms": values["searchTerms"]} if values.get("searchTerms") else {}),
            "resizable": values.get("resizable", False),
            "skipParamsCheck": values.get("skipParamsCheck", False),
            "style": values.get("style", ""),
            "params": described,
            "time": [0, 0, 0],
            "memory": [0, 0, 0],
            "cache": False,
        }

    async def nodes(self, request):
        id = request.match_info.get("id", "").strip("/")
        modules = self.modules

        if id:
            m, n = id.split("/")
            if m not in modules:
                return web.json_response(
                    {"error": f"The module {m} was not found. Try refreshing the page and restarting the server."},
                    status=404,
                )
            if n not in modules[m]:
                return web.json_response(
                    {
                        "error": f"The node {n} was not found in the module {m}. Try refreshing the page and restarting the server."
                    },
                    status=404,
                )
            modules = {m: {n: modules[m][n]}}

        output = {}
        for module, actions in modules.items():
            for action, values in actions.items():
                if values.get("hidden", False) and not id:
                    continue
                output[f"{module}.{action}"] = self._describe_registered_node(module, action, values)

        response = {"instance": self.instance, "nodes": output}
        if not id:
            from modiff.visual_node_catalog import visual_node_catalog
            response["visualNodeCatalog"] = visual_node_catalog()
        return web.json_response(response)

    def _field_action_runtime_hints(self, data):
        if not isinstance(data, dict):
            return None
        return self._coerce_runtime_hints(
            {
                "workflowTabId": data.get("workflowTabId"),
                "workflowCanvasEpoch": data.get("workflowCanvasEpoch"),
                "workflowFormEpoch": data.get("workflowFormEpoch"),
            }
        )

    def _execute_field_action(
        self,
        fn,
        identity,
        include_current_task,
        module,
        action,
        values,
        ref,
    ):
        self._require_custom_module_enabled(module)
        assert_optional_runtime_ready(
            field_action_optional_runtime_requirement(
                module,
                action,
                fn.__name__,
                values,
            )
        )
        from modiff.NodeBase import node_message_context

        message_identity = dict(identity) if isinstance(identity, dict) else {}
        if include_current_task and self.current_task:
            task_id = self.current_task.get("task_id")
            attempt_index = self.current_task.get("attempt_index")
            if task_id:
                message_identity["task_id"] = task_id
            if attempt_index is not None:
                message_identity["attempt_index"] = attempt_index
        with node_message_context(message_identity):
            return fn(values, ref)

    @staticmethod
    def _declared_field_exec_actions(field_definition):
        """Collect backend method names from one authoritative field contract."""

        if not isinstance(field_definition, dict):
            return set()
        allowed = set()
        for event_name in ("onChange", "onSignal"):
            pending = [field_definition.get(event_name)]
            while pending:
                descriptor = pending.pop()
                if isinstance(descriptor, str):
                    if descriptor:
                        allowed.add(descriptor)
                elif isinstance(descriptor, (list, tuple)):
                    pending.extend(descriptor)
                elif isinstance(descriptor, dict) and descriptor.get("action") == "exec":
                    method_name = descriptor.get("data")
                    if isinstance(method_name, str) and method_name:
                        allowed.add(method_name)
        return allowed

    def _authorize_field_action(self, *, module, action, field_key, method_name):
        """Validate a field RPC against the live backend node definition."""

        if not all(isinstance(value, str) and value for value in (module, action, field_key, method_name)):
            raise ValueError("Field actions require non-empty module, action, fieldKey, and fn strings.")
        self._require_custom_module_enabled(module)
        module_definition = self.modules.get(module)
        if not isinstance(module_definition, dict):
            raise ValueError(f"Unknown field-action module {module!r}.")
        action_definition = module_definition.get(action)
        if not isinstance(action_definition, dict):
            raise ValueError(f"Unknown field-action node {module}.{action}.")
        params = action_definition.get("params")
        field_definition = params.get(field_key) if isinstance(params, dict) else None
        if not isinstance(field_definition, dict):
            raise ValueError(f"Unknown field {field_key!r} for field-action node {module}.{action}.")
        allowed = self._declared_field_exec_actions(field_definition)
        if method_name not in allowed:
            raise ValueError(
                f"Field {module}.{action}.{field_key} does not authorize backend action {method_name!r}."
            )

    async def field_action(self, request):
        data = await request.json()
        metadata_only = is_metadata_field_action(data)
        lock = self._field_metadata_lock if metadata_only else self._node_cache_lock
        return await self._with_action_lease(
            lock, lambda: self._field_action(data, metadata_only=metadata_only)
        )

    async def _field_action(self, data, *, metadata_only=False):
        if not isinstance(data, dict):
            return web.json_response(
                {"error": True, "message": "Field action payload must be a JSON object."},
                status=400,
            )
        if self._runtime_mutation_gate is not None:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "runtime_mutation_busy",
                    "message": "Field actions are unavailable during runtime mutation or recovery.",
                },
                status=409,
            )
        node = data.get("node")
        sid = data.get("sid")
        method_name = data.get("fn")
        values = data.get("values")
        key = data.get("fieldKey", None)
        queue = data.get("queue", False)
        module = data.get("module")
        action = data.get("action")
        if not isinstance(node, str) or not node:
            return web.json_response(
                {"error": True, "message": "Field actions require a non-empty node id."},
                status=400,
            )
        if not isinstance(values, dict):
            return web.json_response(
                {"error": True, "message": "Field action values must be a JSON object."},
                status=400,
            )
        if type(queue) is not bool:
            return web.json_response(
                {"error": True, "message": "Field action queue must be a JSON boolean."},
                status=400,
            )
        try:
            self._authorize_field_action(
                module=module,
                action=action,
                field_key=key,
                method_name=method_name,
            )
        except ValueError as error:
            return web.json_response(
                {"error": True, "message": str(error)},
                status=400,
            )
        optional_runtime_requirement = field_action_optional_runtime_requirement(
            module,
            action,
            method_name,
            values,
        )
        if optional_runtime_requirement_blocks_execution(
            optional_runtime_requirement
        ):
            return web.json_response(
                optional_runtime_blocker_payload(optional_runtime_requirement),
                status=409,
            )
        runtime_hints = self._field_action_runtime_hints(data)
        message_identity = self._run_identity_payload(runtime_hints)
        if sid:
            message_identity["sid"] = sid

        if metadata_only:
            callback = metadata_field_callback(action, method_name, node_id=node, sid=sid, module=module)
        elif node not in self.node_cache:
            work_module = import_module(f"{module}.main")
            work_action = getattr(work_module, action)
            work_action = work_action(node_id=node)
            self.node_cache[node] = work_action

        if not metadata_only:
            cached_node = self.node_cache[node]
            if (
                getattr(cached_node, "module_name", None) != module
                or getattr(cached_node, "class_name", None) != action
            ):
                return web.json_response(
                    {
                        "error": True,
                        "message": "The cached node does not match the requested field-action module and action.",
                    },
                    status=409,
                )
            cached_node._sid = sid  # always update the sid as it may change over time
            callback = getattr(cached_node, method_name, None)
        if not callable(callback):
            return web.json_response(
                {"error": True, "message": "The authorized backend field action is not callable."},
                status=409,
            )
        ref = {
            "node": node,
            "key": key,
            "queue": queue,
        }

        if queue:
            task = partial(
                self._execute_field_action,
                callback,
                message_identity,
                True,
                module,
                action,
            )
            task_id = await self.queue_task(
                task,
                (values, ref),
                None,
                sid,
                name="Field action",
                runtime_hints=runtime_hints,
                optional_runtime_requirement=optional_runtime_requirement,
            )
        else:
            # Run field action in executor to avoid blocking the event loop
            if not getattr(self, "loop", None):
                self.loop = asyncio.get_event_loop()
            try:
                await self.loop.run_in_executor(
                    None,
                    partial(
                        self._execute_field_action,
                        callback,
                        message_identity,
                        False,
                        module,
                        action,
                        values,
                        ref,
                    ),
                )
            except Exception as e:
                logger.error(f"Error executing field action synchronously: {e}")
                blocked_requirement = getattr(
                    e,
                    "modiff_optional_runtime_requirement",
                    None,
                )
                if isinstance(blocked_requirement, dict):
                    return web.json_response(
                        optional_runtime_blocker_payload(blocked_requirement),
                        status=409,
                    )
                classification = self._classify_exception(e)
                status = 409 if getattr(e, "modiff_error_code", None) else 500
                recovery_hint = classification.get("recovery_hint")
                response_message = f"Field action error: {e}"
                if recovery_hint:
                    response_message = f"{response_message} {recovery_hint}"
                return web.json_response(
                    {
                        "error": True,
                        "message": response_message,
                        "category": classification.get("category"),
                        "error_code": classification.get("error_code"),
                        "recovery_hint": recovery_hint,
                        "sid": sid,
                        "ref": ref,
                    },
                    status=status,
                )
            task_id = None

        return web.json_response(
            {
                "error": False,
                "message": f"Field action `{method_name}` for node `{node}` queued for processing",
                "sid": sid,
                "task_id": task_id,
                "ref": ref,
            }
        )

    """
    ╭─────────────────────╮
       Node Cache Routes
    ╰─────────────────────╯
    """

    def _prune_prompt_cache_observations(self, node_ids=()):
        if '_prompt_summary_observations' in self.__dict__:
            from modiff.prompt_enhancement_summary import prune_cache_observations
            prune_cache_observations(self, node_ids)

    def _proposal_cache_metadata(self, request):
        # Existing cache route, response-only observation. No execution,
        # processor/materialization, source refresh or Apply/release authority.
        if (set(request.query) != {'with_metadata'}
                or request.query.getall('with_metadata') != ['1']
                or request.match_info.get('index') is not None
                or request.match_info.get('field') not in ('proposal_summary', 'proposal_diagnostic')):
            return web.json_response({'error': 'Unsupported native proposal metadata option.'}, status=400)
        from modiff.prompt_enhancement_summary import (
            MAX_BYTES, OBSERVATION_MAX_BYTES, read_cache_observation, require_native_cache_output,
        )
        node_id = request.match_info.get('node')
        field = request.match_info.get('field')
        try:
            require_native_cache_output(self, node_id, field=field)
        except LookupError as error:
            return web.json_response({'error': str(error)}, status=404)
        except ValueError as error:
            return web.json_response({'error': str(error)}, status=400)
        try:
            value = read_cache_observation(self, node_id, field=field)
            # Explicit UTF-8 avoids the default ASCII serializer expanding
            # non-ASCII text beyond the bounded raw-string/envelope contract.
            encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            if len(encoded.encode('utf-8')) > 2 * MAX_BYTES + 2 * OBSERVATION_MAX_BYTES:
                raise ValueError('The native proposal metadata envelope exceeds its byte bound.')
        except (ValueError, OSError) as error:
            return web.json_response({'error': str(error)}, status=409)
        return web.Response(text=encoded, content_type='application/json', headers={'Cache-Control': 'no-store'})

    async def cache(self, request):
        if 'with_metadata' in request.query:
            return self._proposal_cache_metadata(request)
        node = request.match_info.get("node")
        field = request.match_info.get("field")
        index = request.match_info.get("index", None)
        if field == 'proposal_diagnostic':
            return web.HTTPBadRequest(text='Native proposal diagnostics require with_metadata=1.')

        if node not in self.node_cache:
            return web.HTTPNotFound(text=f"Node {node} not found in cache.")

        cached_node = self.node_cache[node]
        cached_output = getattr(cached_node, "output", None)
        cached_params = getattr(cached_node, "params", None)
        if isinstance(cached_output, dict) and dict.__contains__(cached_output, field):
            cached_values = cached_output
        elif isinstance(cached_params, dict) and dict.__contains__(cached_params, field):
            cached_values = cached_params
        else:
            return web.HTTPNotFound(text=f"Field {field} not found in node {node} cache.")

        # Dynamic outputs may carry process-local capabilities or other opaque
        # runtime state. Only fields in the authoritative static node contract
        # are cache-servable, and validate that contract before touching the
        # cached value or invoking any media conversion path.
        module = getattr(cached_node, "module_name", None)
        action = getattr(cached_node, "class_name", None)
        modules = self.modules
        module_definition = (
            dict.get(modules, module)
            if isinstance(modules, dict) and isinstance(module, str)
            else None
        )
        action_definition = (
            dict.get(module_definition, action)
            if isinstance(module_definition, dict) and isinstance(action, str)
            else None
        )
        params = dict.get(action_definition, "params") if isinstance(action_definition, dict) else None
        field_definition = dict.get(params, field) if isinstance(params, dict) else None
        if not isinstance(field_definition, dict) or not dict.__contains__(field_definition, "type"):
            return web.HTTPBadRequest(
                text=f"Field {field} is not declared as a cache-served field for node {node}."
            )

        type = dict.get(field_definition, "type")
        if not is_cache_servable_data_type(type):
            return web.HTTPBadRequest(
                text=f"Field {field} has a type that cannot be served from node cache."
            )

        data = dict.__getitem__(cached_values, field)
        if data is None:
            return web.HTTPNotFound(text=f"Field {field} is empty in node {node} cache.")

        if isinstance(data, list):
            index = max(0, min(len(data) - 1, int(index))) if index else 0
            data = data[index]

        fieldOptions = dict.get(field_definition, "fieldOptions", {})
        if not isinstance(fieldOptions, dict):
            fieldOptions = {}

        filename = request.query.get("filename", f"{field}")
        download_format = str(request.query.get("download_format") or "").strip().lower()
        export_options = None
        if download_format:
            try:
                export_options = self._media_export_options(request)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)

        charset = None
        if is_image_data_type(type):
            format = request.query.get("format", "WEBP").upper()
            quality = request.query.get("quality", 100)
            out = to_bytes(type, data, {"format": format, "quality": quality})
            if download_format:
                from modiff.media_io import export_media_bytes

                try:
                    export_path, content_type, export_filename = await asyncio.to_thread(
                        export_media_bytes,
                        out,
                        source_suffix=f".{format.lower()}",
                        kind="image",
                        format_id=download_format,
                        options=export_options,
                        cache_root=Path(self.data_dir) / ".media-exports",
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    return web.json_response({"error": str(exc)}, status=422)
                return web.FileResponse(
                    export_path,
                    headers={
                        "Content-Disposition": f'attachment; filename="{export_filename}"',
                        "Content-Type": content_type,
                        "Cache-Control": "private, max-age=31536000, immutable",
                    },
                )
            content_type = f"image/{format.lower()}"
            if not str(filename).lower().endswith(f".{format.lower()}"):
                filename = f"{filename}.{format.lower()}"
        elif type == "audio" or (isinstance(type, list) and "audio" in type):
            out = to_bytes("audio", data, fieldOptions)
            if download_format:
                from modiff.media_io import export_media_bytes

                try:
                    export_path, content_type, export_filename = await asyncio.to_thread(
                        export_media_bytes,
                        out,
                        source_suffix=".wav",
                        kind="audio",
                        format_id=download_format,
                        options=export_options,
                        cache_root=Path(self.data_dir) / ".media-exports",
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    return web.json_response({"error": str(exc)}, status=422)
                return web.FileResponse(
                    export_path,
                    headers={
                        "Content-Disposition": f'attachment; filename="{export_filename}"',
                        "Content-Type": content_type,
                        "Cache-Control": "private, max-age=31536000, immutable",
                    },
                )
            content_type = "audio/wav"
            if not str(filename).lower().endswith(".wav"):
                filename = f"{filename}.wav"
            try:
                download_sample_rate = parse_audio_download_sample_rate(request.query.get("download_sample_rate"))
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)
            if download_sample_rate is not None:
                try:
                    out = resample_wav_bytes(out, download_sample_rate)
                except (OSError, ValueError) as exc:
                    return web.json_response(
                        {"error": f"Could not prepare the requested WAV download: {exc}"},
                        status=422,
                    )
                filename = audio_download_filename(filename, download_sample_rate)
        elif type == "video" or (isinstance(type, list) and "video" in type):
            data_path = self._resolve_managed_path_identifier(data) if isinstance(data, (str, os.PathLike)) else None
            if download_format and data_path is not None and data_path.is_file():
                from modiff.media_io import export_media_file

                try:
                    export_path, content_type, export_filename = await asyncio.to_thread(
                        export_media_file,
                        data_path,
                        kind="video",
                        format_id=download_format,
                        options=export_options,
                        cache_root=Path(self.data_dir) / ".media-exports",
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    return web.json_response({"error": str(exc)}, status=422)
                return web.FileResponse(
                    export_path,
                    headers={
                        "Content-Disposition": f'attachment; filename="{export_filename}"',
                        "Content-Type": content_type,
                        "Cache-Control": "private, max-age=31536000, immutable",
                    },
                )
            if data_path is not None and data_path.is_file():
                resp = web.FileResponse(data_path)
                resp.headers["Content-Disposition"] = f'inline; filename="{filename}"'
                resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
                return resp
            return web.json_response(
                {"error": "Run an Export Video node before downloading this in-memory video."},
                status=422,
            )
        elif (
            type == "text"
            or (isinstance(type, str) and type.startswith("str"))
            or (isinstance(type, list) and any(isinstance(t, str) and t.startswith("str") for t in type))
        ):
            out = str(data).encode("utf-8")
            content_type = "text/plain"
            charset = "utf-8"
            filename = f"{filename}.txt"
        else:
            resp = web.FileResponse(data)
            resp.headers["Content-Disposition"] = f'inline; filename="{filename}"'
            resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["Expires"] = "0"
            return resp

        return byte_range_response(
            request,
            out,
            content_type=content_type,
            charset=charset,
            filename=filename,
        )

    def _release_cached_nodes(self, targets):
        """Release selected owners and dependents while holding the model/cache lease."""
        targets = self._dependent_cache_nodes(targets)
        released_components = self._release_node_modular_components(targets)
        # The standard manager also has shared owners. Destruction must
        # neither offload discarded weights nor remove a surviving owner's
        # model. Clear node destructor ownership only after pruning entries.
        surviving_models = {model_id for key, node in self.node_cache.items() if key not in targets
                            for model_id in getattr(node, "_mm_models", ())}
        for key in targets:
            cached = self.node_cache.get(key)
            for model_id in getattr(cached, "_mm_models", ()):
                if model_id not in surviving_models:
                    memory_manager.cache.pop(model_id, None)
            if cached is not None and hasattr(cached, "_mm_models"):
                cached._mm_models = []
        cached = None
        for node in targets:
            self._prune_prompt_cache_observations((node,))
            self.node_cache.pop(node, None)
        if targets or released_components:
            gc.collect()
            self._best_effort_device_cache_clear()
            self._best_effort_allocator_trim()
        logger.debug(f"Removed {len(targets)} nodes from cache.")
        return targets

    async def cache_status(self, request):
        # Match welcome's process-local membership without inspecting model
        # objects or waiting for inference/teardown ownership. This is a view,
        # not evidence that a cached output is reusable for another graph.
        return web.json_response({
            "error": False, "instance": self.instance, "cachedNodes": list(self.node_cache),
        })

    async def delete_cache(self, request):
        data = await request.json()
        if not isinstance(data, dict):
            return web.json_response({"error": True, "message": "Cache deletion requires an object."}, status=400)
        scope = data.get("scope", "all")
        if scope not in ("all", "outputs"):
            return web.json_response({"error": True, "message": "Cache scope must be all or outputs."}, status=400)
        nodes = data.get("nodes", [])
        if isinstance(nodes, str):
            nodes = nodes if nodes == "*" else [nodes]
        if nodes != "*" and (not isinstance(nodes, list) or any(not isinstance(node, str) for node in nodes)):
            return web.json_response({"error": True, "message": "Cache node ids must be strings."}, status=400)

        def release():
            targets = list(self.node_cache) if nodes == "*" else nodes
            # A root can have cached children from an earlier edited snapshot
            # that are no longer present in the imported/collapsed graph.
            # Drop its exact length-prefixed runtime namespace as well.
            prefixes = tuple(f"block-v2-node:{len(node.encode('utf-16-le')) // 2}:{node}:" for node in targets)
            targets = list(dict.fromkeys([*targets, *(key for key in self.node_cache if key.startswith(prefixes))]))
            if scope == "outputs":
                # Preserve component lifetime, model identity tokens and offload
                # hooks. Re-execution invalidates connected descendants through
                # the ordinary executor on the next Run. Published media stays
                # available until its producer successfully replaces it.
                manager = getattr(sys.modules.get("modules.ModularDiffusers"), "components", None)
                collections = getattr(manager, "collections", {})
                invalidated, retained = [], []
                for node_id in targets:
                    cached = self.node_cache.get(node_id)
                    if cached is None:
                        continue
                    if collections.get(node_id) or getattr(cached, "_mm_models", ()):
                        retained.append(node_id)
                    elif callable(getattr(cached, "invalidate_cache", None)):
                        cached.invalidate_cache()
                        invalidated.append(node_id)
                return {"nodes": invalidated, "retainedModelNodes": retained}
            return self._release_cached_nodes(targets)

        async def release_in_background():
            self._node_cache_teardown_active = True
            try:
                # Drain an already-running idle Torch probe; subsequent probes
                # use non-Torch observations while destructors own the device.
                return await self._run_executor_callback(release)
            finally:
                self._node_cache_teardown_active = False

        removed = await self._with_node_cache_lease(release_in_background)
        if scope == "outputs":
            return web.json_response({"error": False, "scope": scope, **removed})
        return web.json_response({"error": False, "nodes": removed})

    """
    ╭───────────────────╮
       File Management
    ╰───────────────────╯
    """

    @staticmethod
    def _resolve_path_under_root(value, root):
        """Resolve ``value`` and reject traversal or symlink escapes from ``root``."""

        root_path = Path(root).expanduser().resolve(strict=False)
        candidate = Path(str(value))
        if not candidate.is_absolute():
            candidate = root_path / candidate
        candidate = candidate.expanduser().resolve(strict=False)
        try:
            candidate.relative_to(root_path)
        except ValueError:
            return None
        return candidate

    def _resolve_managed_path_identifier(self, value):
        """Resolve a public file identifier within the configured local roots."""

        return resolve_managed_path_identifier(
            value,
            work_root=self.work_dir,
            data_root=self.data_dir,
        )

    def _public_path_identifier(self, path):
        """Return a portable identifier without exposing an absolute host path."""

        candidate = Path(path).expanduser().resolve(strict=False)
        work_root = Path(self.work_dir).expanduser().resolve(strict=False)
        try:
            return candidate.relative_to(work_root).as_posix()
        except ValueError:
            return data_path_identifier(candidate, self.data_dir)

    @staticmethod
    def _loopback_host(host):
        normalized = str(host or "").strip().strip("[]").lower()
        if normalized == "localhost":
            return True
        try:
            return ipaddress.ip_address(normalized).is_loopback
        except ValueError:
            return False

    @staticmethod
    def _request_host(request):
        headers = getattr(request, "headers", {}) or {}
        try:
            return urlparse(f"//{getattr(request, 'host', None) or headers.get('Host', '')}").hostname
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _request_peer_host(request):
        try:
            peer_host = getattr(request, "remote", None)
        except (AttributeError, RuntimeError):
            peer_host = None
        if peer_host:
            return peer_host
        transport = getattr(request, "transport", None)
        peer = transport.get_extra_info("peername") if transport is not None else None
        return peer[0] if isinstance(peer, tuple) and peer else peer

    def _loopback_request_boundary(self, request):
        return self._loopback_host(self._request_host(request)) and self._loopback_host(
            self._request_peer_host(request)
        )

    def _trusted_browser_origin(self, request):
        """Authorize one local browser or native client mutation.

        Comparing two attacker-controlled DNS hostnames is not a trust check:
        a DNS-rebinding page can make its Origin and Host names equal. Require
        literal loopback request/peer addresses, plus a literal loopback HTTP
        Origin whenever a browser supplied one.
        """

        headers = getattr(request, "headers", {}) or {}
        if not self._loopback_request_boundary(request):
            return False
        origin = headers.get("Origin")
        if not origin:
            return True
        try:
            parsed_origin = urlparse(origin)
        except (TypeError, ValueError):
            return False
        return parsed_origin.scheme in {"http", "https"} and self._loopback_host(parsed_origin.hostname)

    def _trusted_websocket_origin(self, request):
        """Restrict the unauthenticated WebSocket to the local trust boundary.

        Browsers always send an ``Origin`` header for a WebSocket handshake, so
        a present origin must itself be loopback. Native clients, including
        :class:`modiff.client.WebSocketClient`, do not necessarily send one;
        those clients remain supported only when both the HTTP destination and
        the connected peer are loopback.
        """

        headers = getattr(request, "headers", {}) or {}
        if not self._loopback_request_boundary(request):
            return False

        origin = headers.get("Origin")
        if not origin:
            return True
        try:
            parsed_origin = urlparse(origin)
        except (TypeError, ValueError):
            return False
        return parsed_origin.scheme in {"http", "https"} and self._loopback_host(parsed_origin.hostname)

    @web.middleware
    async def _mutation_origin_middleware(self, request, handler):
        # Every endpoint, including read-only workflow/queue/media metadata,
        # belongs to the same unauthenticated loopback trust boundary. Checking
        # only mutations would still let a DNS-rebinding hostname read local
        # state through an attacker-controlled Host header.
        origin_error = self._untrusted_origin_response(request)
        if origin_error is not None:
            return origin_error
        method = str(getattr(request, "method", "GET")).upper()
        path = str(getattr(request, "path", ""))
        runtime_transaction = bool(
            method == "POST"
            and (
                path
                in {
                    "/runtime/optimizations/install",
                    "/runtime/optimizations/activate",
                    "/runtime/optimizations/rollback",
                    "/runtime/optional-runtimes/install",
                    "/runtime/optional-runtimes/activate",
                    "/runtime/optional-runtimes/rollback",
                }
                or re.fullmatch(
                    r"/runtime/(?:optimizations|optional-runtimes)/jobs/optjob-[A-Za-z0-9_-]{12}/cancel",
                    path,
                )
            )
        )
        query = getattr(request, "query", {}) or {}
        converting_get = bool(
            method == "GET"
            and (
                path in {"/media/export", "/media/preview", "/preview"}
                or (path == "/file" and query.get("download_format"))
                or (path.startswith("/cache/") and query.get("download_format"))
            )
        )
        tracked_mutation = (
            method in {"POST", "PUT", "PATCH", "DELETE"} and not runtime_transaction
        ) or converting_get
        if tracked_mutation:
            if self._runtime_mutation_gate is not None:
                return web.json_response(
                    {
                        "error": True,
                        "error_code": "runtime_mutation_busy",
                        "message": "This mutation is unavailable during runtime mutation or recovery.",
                    },
                    status=409,
                )
            self._active_nonruntime_mutations += 1
        try:
            return await handler(request)
        finally:
            if tracked_mutation:
                self._active_nonruntime_mutations = max(
                    0, self._active_nonruntime_mutations - 1
                )

    def _untrusted_origin_response(self, request):
        if self._trusted_browser_origin(request):
            return None
        return web.json_response(
            {
                "error": "Requests require a loopback client, loopback Host, and loopback browser Origin.",
                "code": "untrusted_request_boundary",
            },
            status=403,
        )

    def _untrusted_websocket_origin_response(self, request):
        if self._trusted_websocket_origin(request):
            return None
        return web.json_response(
            {"error": "WebSocket connections require a trusted loopback client and browser origin."},
            status=403,
        )

    async def listdir(self, request):
        from modiff.material_checkpoints import is_private_material_path
        from modiff.media_io import media_capabilities

        req_basepath = self.data_dir if request.query.get("basepath") == "data" else self.work_dir
        req_path = request.query.get("path", req_basepath)
        data_namespace = request.query.get("basepath") == "data" or is_data_path_identifier(req_path)
        req_type = request.query.get("type", None)
        if req_type:
            req_type = [t.strip() for t in req_type.lower().split(",")]

        base_root = Path(req_basepath).expanduser().resolve(strict=False)
        if is_data_path_identifier(req_path):
            base_root = Path(self.data_dir).expanduser().resolve(strict=False)
            try:
                full_path = resolve_data_path_identifier(req_path, base_root)
            except ValueError:
                full_path = None
        else:
            full_path = self._resolve_path_under_root(req_path, base_root)

        runtime_media = media_capabilities()["media"]
        file_types = {
            "image": [extension.lstrip(".") for extension in runtime_media["image"]["importExtensions"]],
            "audio": [extension.lstrip(".") for extension in runtime_media["audio"]["importExtensions"]],
            "video": [extension.lstrip(".") for extension in runtime_media["video"]["importExtensions"]],
            "text": [
                "txt",
                "md",
                "csv",
                "json",
                "xml",
                "yaml",
                "yml",
                "ini",
                "toml",
                "cfg",
                "conf",
                "log",
                "html",
                "css",
                "js",
                "ts",
                "py",
                "rb",
                "php",
                "sql",
                "sh",
                "bash",
            ],
            "archive": ["zip", "rar", "tar", "gz", "bz2", "7z"],
            "3d": ["glb", "gltf", "stl", "obj", "fbx", "dae", "ply", "3ds", "max", "blend"],
        }

        if full_path is None or is_private_material_path(full_path, self.data_dir):
            return web.json_response({"error": f"Cannot access paths outside of {base_root}."}, status=403)

        contents = {
            "files": [],
            "path": "",
            "abs_path": "",
        }

        try:
            if full_path.exists():
                contents["path"] = (
                    data_path_identifier(full_path, self.data_dir)
                    if data_namespace
                    else self._public_path_identifier(full_path)
                )
                # Kept for the existing response schema, but deliberately no
                # longer contains an absolute host path.
                contents["abs_path"] = contents["path"]

                for item in full_path.iterdir():
                    if is_private_material_path(item, self.data_dir):
                        continue
                    suffix = item.suffix.lstrip(".").lower()
                    # if any of the requested types don't match the file type, skip it
                    if (
                        not item.is_dir()
                        and req_type
                        and not any(suffix in exts for ftype, exts in file_types.items() if ftype in req_type)
                    ):
                        continue

                    file = {
                        "is_dir": item.is_dir(),
                        "is_hidden": is_hidden_path(item),
                        "name": item.name,
                        "path": (
                            data_path_identifier(item, self.data_dir)
                            if data_namespace
                            else self._public_path_identifier(item)
                        ),
                        #'abs_path': str(item),
                        "modified": item.stat().st_mtime,
                        "size": None,
                        "ext": None,
                        "type": None,
                    }
                    if not item.is_dir():
                        file["size"] = item.stat().st_size
                        file["ext"] = suffix
                        file["type"] = next((ftype for ftype, exts in file_types.items() if suffix in exts), "other")

                    contents["files"].append(file)

                return web.json_response(contents)
            else:
                return web.json_response({"error": f"The path {req_path} does not exist."}, status=404)

        except Exception as e:
            logger.error(f"Error listing directory: {e}")
            return web.json_response({"error": str(e)}, status=500)

    async def listgraphs(self, request):
        path = Path(self.data_dir) / "graphs"
        try:
            path.stat()
        except FileNotFoundError:
            # A fresh installation has no legacy graphs. GET must not create it.
            return web.json_response([])

        graphs = list_files(str(path), recursive=True, extensions=["json"])
        workflow_metadata: dict[str, dict] = {}
        optional_runtime_catalog_snapshot = None

        def request_optional_runtime_catalog():
            nonlocal optional_runtime_catalog_snapshot
            if optional_runtime_catalog_snapshot is None:
                optional_runtime_catalog_snapshot = public_optional_runtime_catalog()
            return optional_runtime_catalog_snapshot

        manifest_path = Path(self.data_dir) / "workflow-library-manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_workflows = [
                    *manifest.get("workflows", []),
                    *manifest.get("experimentalWorkflows", []),
                ]
                workflow_metadata = {
                    str(item.get("graphPath", "")).replace("\\", "/"): item
                    for item in manifest_workflows
                    if isinstance(item, dict) and item.get("graphPath")
                }
            except (OSError, ValueError, TypeError) as exc:
                logger.warning(f"Could not read workflow library manifest: {exc}")

        # build a nested tree of directories and files
        tree: list[dict] = []

        for g in graphs:
            rel_dir = g.get("rel_directory") or "."
            # normalize and split directory parts
            parts = [] if rel_dir in (None, ".", "") else [p for p in rel_dir.strip("/").split("/") if p]

            parent_children = tree
            current_path_parts: list[str] = []
            # ensure directory nodes exist for each part
            for part in parts:
                current_path_parts.append(part)
                node = next((n for n in parent_children if n.get("isDir") and n.get("name") == part), None)
                if not node:
                    node = {
                        "isDir": True,
                        "name": part,
                        "path": f"{str(path)}/{'/'.join(current_path_parts)}",
                        "children": [],
                    }
                    parent_children.append(node)
                parent_children = node["children"]

            raw_name = g.get("name") or Path(g.get("path", "")).name
            try:
                relative_graph_path = Path(g.get("path", "")).resolve().relative_to(path.resolve()).as_posix()
            except (ValueError, TypeError):
                relative_graph_path = ""
            metadata = workflow_metadata.get(relative_graph_path, {})
            optional_runtime_profile_ids = optional_runtime_profile_ids_for_execution(
                metadata.get("modelType"),
                metadata.get("mode"),
            )
            optional_runtime_requirement = optional_runtime_requirement_for_execution(
                metadata.get("modelType"),
                metadata.get("mode"),
                catalog_resolver=request_optional_runtime_catalog,
            )
            file_item = {
                "isDir": False,
                "name": Path(raw_name).stem,
                "path": g.get("path"),
                "modelType": metadata.get("modelType"),
                "mode": metadata.get("mode"),
                "mediaKind": metadata.get("mediaKind"),
                "supportTier": metadata.get("supportTier"),
                "qualificationStatus": metadata.get("qualificationStatus"),
                "requiredArtifacts": metadata.get("requiredArtifacts", []),
                "optionalRuntimeProfileIds": list(optional_runtime_profile_ids),
                "optionalRuntimeProfiles": public_optional_runtime_profiles(
                    optional_runtime_profile_ids
                ),
                "optionalRuntimeRequirement": optional_runtime_requirement,
            }
            parent_children.append(file_item)

        # recursively sort directories (dirs first, then files) by name
        def sort_children(children: list[dict]):
            dirs = [c for c in children if c["isDir"]]
            files = [c for c in children if not c["isDir"]]
            dirs.sort(key=lambda x: x["name"].lower())
            files.sort(key=lambda x: x["name"].lower())
            for d in dirs:
                sort_children(d["children"])
            # mutate list in-place to preserve references
            children[:] = dirs + files

        sort_children(tree)

        return web.json_response(tree)

    async def workflows_list(self, request):
        from modiff.workflow_store import list_workflow_summaries, list_workflows

        view = request.query.get("view") if request is not None else None
        def build():
            workflows = list_workflow_summaries(self.data_dir) if view == "summary" else list_workflows(self.data_dir)
            return self._json_response_bytes({"workflows": workflows})

        body = await asyncio.to_thread(build)
        return web.Response(body=body, content_type="application/json")

    async def workflow_get(self, request):
        from modiff.workflow_store import get_workflow

        workflow_id = request.match_info.get("workflow_id")
        def build():
            record = get_workflow(self.data_dir, workflow_id)
            return self._json_response_bytes(record) if record is not None else None

        body = await asyncio.to_thread(build)
        if body is None:
            return web.json_response({"error": True, "message": "Workflow not found."}, status=404)
        return web.Response(body=body, content_type="application/json")

    async def workflow_put(self, request):
        from modiff.workflow_store import save_workflow

        try:
            workflow_id = request.match_info.get("workflow_id")
            payload = await request.json()
            def save():
                record = save_workflow(self.data_dir, workflow_id, payload)
                # Keep the notification with the durable write, even if the
                # requesting browser disconnects while this worker is running.
                self.queue_message({"type": "workflow_updated", "workflow": record})
                return self._json_response_bytes(record)

            body = await asyncio.to_thread(save)
        except (ValueError, json.JSONDecodeError) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        return web.Response(body=body, content_type="application/json")

    async def workflow_delete(self, request):
        from modiff.workflow_store import delete_workflow

        try:
            workflow_id = request.match_info.get("workflow_id")
            def delete():
                if not delete_workflow(self.data_dir, workflow_id):
                    return None
                self.queue_message({"type": "workflow_deleted", "workflow_id": workflow_id})
                return self._json_response_bytes({"error": False, "workflow_id": workflow_id})

            body = await asyncio.to_thread(delete)
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        if body is None:
            return web.json_response({"error": True, "message": "Workflow not found."}, status=404)
        return web.Response(body=body, content_type="application/json")

    async def fileGet(self, request):
        file = request.query.get("file")

        if not file:
            return web.json_response({"error": "Incorrect request, `file` is required."}, status=400)

        file_path = self._resolve_managed_path_identifier(file)
        if file_path is None:
            return web.json_response(
                {"error": "Files outside the configured MoDiff roots cannot be opened."}, status=403
            )

        if not file_path.exists():
            return web.json_response({"error": f"The file {file} does not exist."}, status=404)

        download_format = str(request.query.get("download_format") or "").strip().lower()
        if download_format:
            from modiff.media_io import export_media_file, probe_media_file

            try:
                media_kind = str(request.query.get("media_kind") or "").rstrip("s").lower()
                if not media_kind:
                    media_kind = str(probe_media_file(file_path).get("kind") or "")
                export_path, content_type, filename = await asyncio.to_thread(
                    export_media_file,
                    file_path,
                    kind=media_kind,
                    format_id=download_format,
                    options=self._media_export_options(request),
                    cache_root=Path(self.data_dir) / ".media-exports",
                )
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                return web.json_response({"error": str(exc)}, status=422)
            return web.FileResponse(
                export_path,
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "Content-Type": content_type,
                    "Cache-Control": "private, max-age=31536000, immutable",
                },
            )

        try:
            download_sample_rate = parse_audio_download_sample_rate(request.query.get("download_sample_rate"))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        if download_sample_rate is not None:
            if file_path.suffix.lower() != ".wav":
                return web.json_response(
                    {"error": "Sample-rate conversion is supported only for WAV downloads."},
                    status=422,
                )
            try:
                body = resample_wav_bytes(file_path.read_bytes(), download_sample_rate)
            except (OSError, ValueError) as exc:
                return web.json_response(
                    {"error": f"Could not prepare the requested WAV download: {exc}"},
                    status=422,
                )
            filename = audio_download_filename(file_path.name, download_sample_rate)
            return web.Response(
                body=body,
                content_type="audio/wav",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "Cache-Control": "no-store",
                    "X-MoDiff-Audio-Sample-Rate": str(download_sample_rate),
                },
            )

        return web.FileResponse(file_path)

    async def filePost(self, request):
        data = await request.post()
        file = data.get("file")
        if file is None or not getattr(file, "filename", None):
            return web.json_response({"error": "A file upload is required."}, status=400)
        type = data.get("type", "images")
        type = type if type in ["images", "audio", "videos", "text", "3d"] else "images"
        safe_name = Path(str(file.filename).replace("\\", "/")).name
        if not safe_name or safe_name in {".", ".."}:
            return web.json_response({"error": "The uploaded filename is invalid."}, status=400)
        file_path = (Path(self.data_dir) / type / safe_name).resolve()
        destination_root = (Path(self.data_dir) / type).resolve()
        try:
            file_path.relative_to(destination_root)
        except ValueError:
            return web.json_response({"error": "The uploaded filename is invalid."}, status=400)

        if file_path.exists():
            file_path = file_path.with_name(f"{file_path.stem}_{nanoid.generate(size=6)}{file_path.suffix}")

        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            max_upload_bytes = int(self.client_max_size)
            with open(file_path, "wb") as f:
                total = 0
                while True:
                    chunk = file.file.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_upload_bytes:
                        limit_mib = max_upload_bytes // (1024 * 1024)
                        raise ValueError(f"The uploaded file exceeds the {limit_mib} MB local import limit.")
                    f.write(chunk)

            from modiff.media_io import probe_media_file

            expected_kind = {"images": "image", "videos": "video", "audio": "audio", "text": "text"}.get(type)
            metadata = (
                await asyncio.to_thread(
                    probe_media_file, file_path, expected_kind,
                    # Audio inputs already advertise MP4 soundtrack sources.
                    # Keep the original container/kind; require a real audio
                    # stream, as for the explicit converted-audio preview.
                    allow_audio_from_video=expected_kind == "audio",
                )
                if expected_kind
                else {
                    "filename": file_path.name,
                    "extension": file_path.suffix.lower(),
                    "sizeBytes": file_path.stat().st_size,
                    "kind": "3d",
                }
            )
            return web.json_response(
                {
                    "error": False,
                    "path": data_path_identifier(file_path, self.data_dir),
                    "media": metadata,
                }
            )
        except Exception as e:
            file_path.unlink(missing_ok=True)
            logger.error(f"Error saving file: {e}")
            return web.json_response({"error": str(e)}, status=400 if isinstance(e, ValueError) else 500)

    @staticmethod
    def _media_export_options(request):
        options = {}
        fields = {
            "sample_rate": ("sampleRate", int),
            "channels": ("channels", int),
            "bit_depth": ("bitDepth", int),
            "bitrate": ("bitrate", int),
            "quality": ("quality", int),
            "compression": ("compression", int),
            "fps": ("fps", int),
            "width": ("width", int),
            "background": ("background", str),
            "speed": ("speed", str),
        }
        for query_key, (option_key, converter) in fields.items():
            value = request.query.get(query_key)
            if value in (None, ""):
                continue
            try:
                options[option_key] = converter(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid media export option: {query_key}.") from exc
        return options

    async def media_capabilities(self, _request):
        from modiff.media_io import media_capabilities

        return web.json_response(await asyncio.to_thread(media_capabilities))

    async def media_probe(self, request):
        from modiff.media_io import probe_media_file

        file = request.query.get("file")
        if not file:
            return web.json_response({"error": "`file` is required."}, status=400)
        file_path = self._resolve_managed_path_identifier(file)
        if file_path is None:
            return web.json_response(
                {"error": "Files outside the configured MoDiff roots cannot be inspected."}, status=403
            )
        try:
            metadata = await asyncio.to_thread(
                probe_media_file,
                file_path,
                request.query.get("media_kind"),
            )
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return web.json_response({"error": str(exc)}, status=422)
        return web.json_response(metadata)

    async def media_timeline(self, request):
        from modiff.source_timeline import inspect_source_window

        source = self._resolve_managed_path_identifier(request.query.get("file"))
        if source is None:
            return web.json_response({"error": "Select a file inside a configured media root."}, status=403)
        try:
            async with self.source_edit_semaphore:
                result = await asyncio.to_thread(
                    inspect_source_window, source, track=request.query.get("track", "video"),
                    start=float(request.query.get("start", 0)), span=float(request.query.get("span", 10)),
                    bins=int(request.query.get("bins", 128)),
                    details=request.query.get("details") == "1",
                    snap=request.query.get("snap"),
                    target=float(request.query["target"]) if "target" in request.query else None,
                )
            return web.json_response(result)
        except FileNotFoundError:
            return web.json_response({"error": "Source file is missing. Relink the source."}, status=404)
        except OSError:
            return web.json_response({"error": "Could not read this source. Check its media format and file permissions."}, status=422)
        except (ValueError, OverflowError) as exc:
            return web.json_response({"error": str(exc)}, status=422)

    async def media_source_record(self, request):
        from modiff.source_edits import revision_record

        source = self._resolve_managed_path_identifier(request.query.get("file"))
        if source is None:
            return web.json_response({"error": "Choose a managed local source."}, status=403)
        try:
            return web.json_response({"revision": await asyncio.to_thread(revision_record, source, self.data_dir)})
        except (OSError, ValueError):
            return web.json_response({"error": "The source revision could not be reopened."}, status=422)

    async def media_source_backup(self, request):
        from tempfile import TemporaryDirectory
        from modiff.source_backup import write_backup

        source = self._resolve_managed_path_identifier(request.query.get("file"))
        if source is None:
            return web.json_response({"error": "Choose a saved local source edit."}, status=422)
        async with self.source_edit_semaphore:
            with TemporaryDirectory(dir=self.data_dir) as work:
                archive = Path(work) / "source.zip"
                try:
                    await asyncio.to_thread(write_backup, source, self.data_dir, archive)
                except (OSError, ValueError, TypeError, KeyError):
                    return web.json_response({"error": "Could not package the complete source. Check its original files and the 512 MiB limit."}, status=422)
                response = web.StreamResponse(headers={
                    "Content-Type": "application/zip",
                    "Content-Disposition": 'attachment; filename="modiff-source-' + source.parent.name + '.zip"',
                    "Cache-Control": "no-store",
                })
                response.content_length = archive.stat().st_size
                await response.prepare(request)
                with archive.open("rb") as file:
                    while part := await asyncio.to_thread(file.read, 1024 * 1024):
                        await response.write(part)
                await response.write_eof()
                return response

    async def media_source_restore(self, request):
        from tempfile import TemporaryDirectory
        from modiff.source_backup import BACKUP_LIMIT, restore_backup

        kinds = set(request.query.get("kinds", "").split(","))
        if not kinds or not kinds <= {"image", "audio", "video"}:
            return web.json_response({"error": "Choose the source's media types."}, status=422)
        if request.content_length is not None and request.content_length > BACKUP_LIMIT:
            return web.json_response({"error": "Source backup exceeds 512 MiB."}, status=413)
        try:
            async with self.source_edit_semaphore:
                with TemporaryDirectory(dir=self.data_dir) as work:
                    archive = Path(work) / "source.zip"
                    size = 0
                    with archive.open("xb") as file:
                        async for part in request.content.iter_chunked(1024 * 1024):
                            size += len(part)
                            if size > BACKUP_LIMIT:
                                return web.json_response({"error": "Source backup exceeds 512 MiB."}, status=413)
                            await asyncio.to_thread(file.write, part)
                    path = await asyncio.to_thread(restore_backup, archive, self.data_dir, accepted_kinds=kinds)
            return web.json_response({"file": path})
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=422)
        except OSError:
            return web.json_response({"error": "Could not restore the source. Check file permissions and storage."}, status=422)

    async def source_selection_setup(self, request):
        from modiff.source_object_models import selection_setup

        return web.json_response(await asyncio.to_thread(selection_setup))

    async def _source_selection(self, request, source, recipe, options):
        from modiff.source_objects import propose
        from modiff.source_edit_worker import run_source_edit

        if not isinstance(options, dict):
            raise ValueError("Choose an object selection method.")
        if options.get("method") == "edge":
            return await run_source_edit(request, propose, source, recipe, options)

        def busy():
            raise ValueError("Wait for the current model operation to finish, then retry.")

        transport = request.transport

        async def select():
            if self._workflow_auto_inspection_busy(owns_cache_lease=True):
                busy()
            try:
                return await self._run_executor_callback(
                    lambda: propose(source, recipe, options,
                                    cancelled=lambda: transport is None or transport.is_closing()),
                    serialize_model_io=True,
                )
            except (RuntimeError, MemoryError, ImportError) as error:
                logger.warning("Local object selection failed (%s)", type(error).__name__)
                raise ValueError("Could not run object selection. Check memory and model files or use Magic Select.") from error

        return await self._with_node_cache_lease(select, busy_operation=busy)

    async def media_source_edit(self, request):
        from modiff.source_edits import preview_image, save_revision
        from modiff.source_edit_worker import SourceEditCancelled, run_source_edit

        try:
            body = bytearray()
            async for chunk in request.content.iter_chunked(64 * 1024):
                body.extend(chunk)
                if len(body) > 2_000_000:
                    return web.json_response({"error": "The edit exceeds 2 MB."}, status=413)
            payload = json.loads(body)
            if not isinstance(payload, dict) or not isinstance(payload.get("recipe"), dict):
                raise ValueError("Select a valid source edit.")
            recipe = payload["recipe"]
            identifier = payload.get("source")
            source = self._resolve_managed_path_identifier(identifier) if identifier is not None else None
            if identifier is not None and (source is None or not source.is_file()):
                return web.json_response({"error": "Relink the source inside a configured media root."}, status=422)
            async with self.source_edit_semaphore:
                if request.path == "/media/source-selection":
                    result = await self._source_selection(request, source, recipe, payload.get("selection"))
                elif request.path == "/media/source-preview":
                    if recipe.get("kind") != "image" or recipe.get("version") != 1:
                        raise ValueError("Choose a supported image edit.")
                    result = await run_source_edit(
                        request, preview_image, source, recipe, self.data_dir,
                        payload.get("pixelWindow"), payload.get("activeRegion"),
                    )
                else:
                    result = await run_source_edit(request, save_revision, source, recipe, self.data_dir,
                                                   payload.get("prepareSelection"))
            return web.json_response(result)
        except SourceEditCancelled:
            return web.json_response({"error": "Source edit cancelled."}, status=499)
        except OSError:
            return web.json_response({"error": "Could not read or save the media. Check the files and available storage."}, status=422)
        except subprocess.SubprocessError:
            return web.json_response({"error": "Media processing did not finish. Try a shorter selection."}, status=422)
        except (ValueError, TypeError, OverflowError) as exc:
            return web.json_response({"error": str(exc)}, status=422)

    async def media_export(self, request):
        from modiff.media_io import export_media_file

        file = request.query.get("file")
        format_id = request.query.get("format")
        media_kind = request.query.get("media_kind")
        if not file or not format_id or not media_kind:
            return web.json_response({"error": "`file`, `format`, and `media_kind` are required."}, status=400)
        file_path = self._resolve_managed_path_identifier(file)
        if file_path is None:
            return web.json_response(
                {"error": "Files outside the configured MoDiff roots cannot be exported."}, status=403
            )
        try:
            export_path, content_type, filename = await asyncio.to_thread(
                export_media_file,
                file_path,
                kind=media_kind,
                format_id=format_id,
                options=self._media_export_options(request),
                cache_root=Path(self.data_dir) / ".media-exports",
            )
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return web.json_response({"error": str(exc)}, status=422)
        return web.FileResponse(
            export_path,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Type": content_type,
                "Cache-Control": "private, max-age=31536000, immutable",
            },
        )

    async def media_preview(self, request):
        """Serve a cached browser-safe representation of imported media."""

        from modiff.media_io import export_media_file, media_capabilities

        file = request.query.get("file")
        media_kind = str(request.query.get("media_kind") or "").rstrip("s").lower()
        if not file or media_kind not in {"audio", "video"}:
            return web.json_response({"error": "`file` and an audio/video `media_kind` are required."}, status=400)
        file_path = self._resolve_managed_path_identifier(file)
        if file_path is None:
            return web.json_response(
                {"error": "Files outside the configured MoDiff roots cannot be previewed."}, status=403
            )

        available = {descriptor["value"] for descriptor in media_capabilities()["media"][media_kind]["exportFormats"]}
        format_id = (
            ("mp3" if "mp3" in available else "wav")
            if media_kind == "audio"
            else ("mp4" if "mp4" in available else "webm")
        )
        if format_id not in available:
            return web.json_response({"error": f"No browser-safe {media_kind} preview is available."}, status=422)
        options = (
            {"sampleRate": 48000, "bitrate": 192} if media_kind == "audio" else {"quality": 23, "speed": "veryfast"}
        )
        try:
            preview_path, content_type, filename = await asyncio.to_thread(
                export_media_file,
                file_path,
                kind=media_kind,
                format_id=format_id,
                options=options,
                cache_root=Path(self.data_dir) / ".media-previews",
            )
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return web.json_response({"error": str(exc)}, status=422)
        return web.FileResponse(
            preview_path,
            headers={
                "Content-Disposition": f'inline; filename="{filename}"',
                "Content-Type": content_type,
                "Cache-Control": "private, max-age=31536000, immutable",
            },
        )

    async def preview(self, request):
        file = request.query.get("file")
        if not file:
            return web.json_response({"error": "Incorrect request, `file` is required."}, status=400)

        file_path = self._resolve_managed_path_identifier(file)
        if file_path is None:
            return web.json_response({"error": "Cannot access paths outside the configured MoDiff roots."}, status=403)

        if not file_path.exists():
            return web.json_response({"error": f"The file {file} does not exist."}, status=404)

        try:
            width = int(request.query.get("width", 0))
            height = int(request.query.get("height", 0))
            format_id = str(request.query.get("format", "jpeg")).lower()
            quality = int(request.query.get("quality", 95))
            body, content_type = await asyncio.to_thread(
                render_image_preview,
                file_path,
                width,
                height,
                format_id,
                quality,
            )
        except (OSError, ValueError):
            return web.json_response({"error": f"The file {file} is not a supported image."}, status=400)

        return web.Response(
            body=body,
            content_type=content_type,
            headers={
                "Content-Disposition": f'inline; filename="{file_path.name}"',
                "Content-Length": str(len(body)),
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    async def stream(self, request):
        file = request.query.get("file")
        if not file:
            return web.json_response({"error": "Incorrect request, `file` is required."}, status=400)

        file_path = self._resolve_managed_path_identifier(file)
        if file_path is None:
            return web.json_response({"error": "Cannot access paths outside the configured MoDiff roots."}, status=403)

        if not file_path.exists():
            return web.json_response({"error": f"The file {file} does not exist."}, status=404)

        resp = web.FileResponse(file_path)
        resp.headers["Content-Disposition"] = f'inline; filename="{file_path.name}"'
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"

        return resp

    async def local_models(self, request):
        refresh = str(request.query.get("refresh", "")).lower() in ("1", "true", "yes")
        path_match = request.query.get("match", "")

        if refresh:
            await self._refresh_model_indexes()
        else:
            await self._settled_model_discovery_generation()

        # Keep even local-model directory filtering off the aiohttp loop. The
        # index is in memory, but a large installation can still contain many
        # thousands of entries and an active refresh must settle first.
        files = await asyncio.to_thread(modelstore.get_local_ids, path_match)

        return web.json_response(files)

    def _studio_history_file(self):
        return Path(self.data_dir) / "studio" / "outputs.json"

    def _studio_outputs_dir(self):
        return Path(self.data_dir) / "studio" / "outputs"

    def _studio_blocks_dir(self):
        return Path(self.data_dir) / "studio" / "blocks"

    def _safe_block_id(self, block_id=None):
        raw_id = str(block_id or nanoid.generate(size=12))
        # V2 IDs are immutable identities, not display-name slugs. In
        # particular nanoid may end in '_': trimming it randomly rejects Save
        # and aliases a distinct valid neighbouring ID. Keep legacy sanitation
        # only for input that is not already a safe bounded filename stem.
        if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", raw_id):
            return raw_id
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_id).strip("_")[:80]
        return safe_id or nanoid.generate(size=12)

    def _studio_block_file(self, block_id):
        return self._studio_blocks_dir() / f"{self._safe_block_id(block_id)}.json"

    def _studio_block_identity(self, block):
        if block.get("schemaVersion") == 2:
            return str(block["definitionId"])
        return str(block["id"])

    def _validate_studio_block(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("User block must be a JSON object.")

        if payload.get("schemaVersion") == 2:
            return validate_user_store_block_definition_v2(payload)
        if "schemaVersion" in payload and "version" not in payload:
            raise ValueError("Unsupported user block schemaVersion.")

        source = payload.get("source")
        ownership = payload.get("ownership")
        if (
            isinstance(source, dict)
            and source.get("kind") in {"diffusers_catalog", "transformers_catalog"}
        ) or (isinstance(ownership, dict) and ownership.get("kind") == "registered"):
            raise ValueError(
                "Registered catalog definitions cannot be saved or overwritten through /studio/blocks."
            )

        block_id = self._safe_block_id(payload.get("id"))
        name = str(payload.get("name") or "User Block").strip()[:120] or "User Block"
        version = payload.get("version", 1)
        if version != 1:
            raise ValueError("Unsupported user block version.")

        required_arrays = ["nodes", "edges", "inputs", "outputs", "exposedParams"]
        for key in required_arrays:
            if not isinstance(payload.get(key), list):
                raise ValueError(f"User block field {key} must be a list.")

        for node in payload["nodes"]:
            if not isinstance(node, dict):
                raise ValueError("User block nodes must be JSON objects.")
            data = node.get("data")
            if not isinstance(data, dict):
                raise ValueError("User block node data must be a JSON object.")
            if (
                node.get("type") == "block"
                or data.get("type") == "block"
                or data.get("userBlockId")
                or data.get("userBlockSnapshot")
            ):
                raise ValueError("Nested user blocks are not supported. Flatten the selected block before saving.")

        block = dict(payload)
        block["id"] = block_id
        block["name"] = name
        block["version"] = 1
        block["nodes"] = payload["nodes"]
        block["edges"] = payload["edges"]
        block["inputs"] = payload["inputs"]
        block["outputs"] = payload["outputs"]
        block["exposedParams"] = payload["exposedParams"]
        now = int(time.time() * 1000)
        block["createdAt"] = int(payload.get("createdAt") or now)
        block["updatedAt"] = int(payload.get("updatedAt") or now)
        return block

    def _read_studio_block(self, block_id):
        with STUDIO_PERSISTENCE_LOCK:
            block_file = self._studio_block_file(block_id)
            if not block_file.exists():
                return None
            with open(block_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            block = self._validate_studio_block(payload)
            if block.get("schemaVersion") == 2 and self._studio_block_identity(block) != str(block_id):
                return None
            return block

    def _write_studio_block(self, block):
        with STUDIO_PERSISTENCE_LOCK:
            blocks_dir = self._studio_blocks_dir()
            blocks_dir.mkdir(parents=True, exist_ok=True)
            validated = self._validate_studio_block(block)
            if validated.get("schemaVersion") != 2:
                validated["updatedAt"] = int(time.time() * 1000)
            block_id = self._studio_block_identity(validated)
            if validated.get("schemaVersion") == 2 and self._safe_block_id(block_id) != block_id:
                raise ValueError(
                    "BlockDefinitionV2.definitionId must use at most 80 ASCII letters, digits, '_' or '-' "
                    "when saved through /studio/blocks."
                )
            target = self._studio_block_file(block_id)
            if target.exists():
                try:
                    with open(target, "r", encoding="utf-8") as f:
                        existing = self._validate_studio_block(json.load(f))
                except (ValueError, json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                    raise ValueError(
                        "The existing Studio block record is invalid and will not be overwritten."
                    ) from exc
                if self._studio_block_identity(existing) != block_id:
                    raise ValueError("The Studio block identifier conflicts with an existing block record.")
            temp_file = target.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(validated, f, ensure_ascii=validated.get("schemaVersion") == 2)
            temp_file.replace(target)
            return validated, target

    def _list_studio_blocks(self):
        with STUDIO_PERSISTENCE_LOCK:
            blocks_dir = self._studio_blocks_dir()
            if not blocks_dir.exists():
                return []

            blocks = []
            for block_file in blocks_dir.glob("*.json"):
                try:
                    with open(block_file, "r", encoding="utf-8") as f:
                        blocks.append(self._validate_studio_block(json.load(f)))
                except (ValueError, json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
                    logger.error(f"Error reading Studio user block {block_file}: {e}")
            return sorted(blocks, key=lambda block: block.get("updatedAt") or 0, reverse=True)

    def _studio_preview_slot_key(self, workflow_tab_id, node_id, field_key):
        if not workflow_tab_id or not node_id or not field_key:
            return None
        return json.dumps(
            [str(workflow_tab_id), str(node_id), str(field_key)],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def _studio_state_int(self, value, default=0):
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return default

    def _normalize_studio_preview_slot(self, slot):
        if not isinstance(slot, dict):
            return None
        key = self._studio_preview_slot_key(
            slot.get("workflowTabId"), slot.get("nodeId"), slot.get("fieldKey")
        )
        if key is None:
            return None
        status = str(slot.get("status") or "empty")
        if status not in {
            "empty",
            "pending",
            "ready",
            "failed",
            "cancelled",
            "completed_without_output",
        }:
            status = "empty"
        normalized = {
            "schemaVersion": 1,
            "workflowTabId": str(slot["workflowTabId"]),
            "nodeId": str(slot["nodeId"]),
            "fieldKey": str(slot["fieldKey"]),
            "currentOutputId": str(slot["currentOutputId"]) if slot.get("currentOutputId") else None,
            "pendingClientRunId": str(slot["pendingClientRunId"]) if slot.get("pendingClientRunId") else None,
            "pendingTaskId": str(slot["pendingTaskId"]) if slot.get("pendingTaskId") else None,
            "generation": max(self._studio_state_int(slot.get("generation"), 0), 0),
            "attemptIndex": (
                self._studio_state_int(slot["attemptIndex"])
                if slot.get("attemptIndex") is not None
                else None
            ),
            "status": status,
            "updatedAt": self._studio_state_int(slot.get("updatedAt"), 0),
        }
        return key, normalized

    def _legacy_studio_preview_slots(self, outputs):
        slots = {}
        for output in self._sort_studio_outputs(outputs):
            key = self._studio_preview_slot_key(
                output.get("workflowTabId"), output.get("nodeId"), output.get("fieldKey")
            )
            if key is None or key in slots or not output.get("id"):
                continue
            slots[key] = {
                "schemaVersion": 1,
                "workflowTabId": str(output["workflowTabId"]),
                "nodeId": str(output["nodeId"]),
                "fieldKey": str(output["fieldKey"]),
                "currentOutputId": str(output["id"]),
                "pendingClientRunId": None,
                "pendingTaskId": None,
                "generation": 1,
                "attemptIndex": output.get("attemptIndex"),
                "status": "ready",
                "updatedAt": int(output.get("createdAt") or 0),
            }
        return slots

    @staticmethod
    def _studio_history_signature(path, info=None):
        info = path.stat() if info is None else info
        return (str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _cache_studio_output_state(self, signature, state, encoded_outputs=None):
        # Keep compact immutable records, not a second retained Python object
        # graph. Decode each record separately so large histories never monopolize
        # the GIL in one native JSON decoder call. Readers own their copies.
        task_indices = {}
        for index, output in enumerate(state["outputs"]):
            for task_id in self._studio_output_identity_values(output, "taskId", "backendExecutionId"):
                task_indices.setdefault(task_id, []).append(index)
        self._studio_history_read_cache = {
            "taskIndices": {task_id: tuple(indices) for task_id, indices in task_indices.items()},
            "signature": signature,
            "revision": state["revision"],
            "previewSlots": deepcopy(state["previewSlots"]),
            "outputs": tuple(encoded_outputs) if encoded_outputs is not None else tuple(
                json.dumps(output, ensure_ascii=False).encode("utf-8") for output in state["outputs"]
            ),
        }

    def _read_studio_output_state(self):
        with self.studio_history_file_lock:
            history_file = self._studio_history_file()
            if not history_file.exists():
                self._studio_history_read_cache = None
                return {"revision": 0, "previewSlots": {}, "outputs": []}

            try:
                signature = self._studio_history_signature(history_file)
                cached = self._studio_history_read_cache
                if cached is not None and cached["signature"] == signature:
                    return {
                        "revision": cached["revision"],
                        "previewSlots": deepcopy(cached["previewSlots"]),
                        "outputs": [json.loads(record) for record in cached["outputs"]],
                    }
                self._studio_history_read_cache = None
                with open(history_file, "r", encoding="utf-8") as f:
                    signature = self._studio_history_signature(history_file, os.fstat(f.fileno()))
                    payload = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
                logger.error(f"Error reading Studio output history: {e}")
                return {"revision": 0, "previewSlots": {}, "outputs": []}

            state = self._normalize_studio_output_state(payload)
            self._cache_studio_output_state(signature, state)
            return state

    def _normalize_studio_output_state(self, payload):
        if isinstance(payload, list):
            outputs = payload
            version = 1
            revision = 0
            raw_slots = None
        elif isinstance(payload, dict) and isinstance(payload.get("outputs"), list):
            outputs = payload["outputs"]
            version = self._studio_state_int(payload.get("version"), 1)
            revision = max(self._studio_state_int(payload.get("revision"), 0), 0)
            raw_slots = payload.get("previewSlots")
        else:
            outputs = []
            version = 1
            revision = 0
            raw_slots = None

        outputs = [output for output in outputs if isinstance(output, dict)]
        slots = {}
        slot_values = list(raw_slots.values()) if isinstance(raw_slots, dict) else raw_slots
        if isinstance(slot_values, (list, tuple)):
            for slot in slot_values:
                normalized = self._normalize_studio_preview_slot(slot)
                if normalized is not None:
                    slots[normalized[0]] = normalized[1]
        if version < 2:
            slots = self._legacy_studio_preview_slots(outputs)
        return {"revision": revision, "previewSlots": slots, "outputs": outputs}

    def _read_studio_outputs(self, *, task_id=None):
        if task_id is None:
            return self._read_studio_output_state()["outputs"]
        with self.studio_history_file_lock:
            cached = self._studio_history_read_cache
            try:
                signature = self._studio_history_signature(self._studio_history_file())
            except OSError:
                signature = None
            if cached is not None and cached["signature"] == signature:
                # The index selects candidates, not trusted identities. The run
                # reader still rejects conflicting task/client provenance.
                return [json.loads(cached["outputs"][index])
                        for index in cached["taskIndices"].get(task_id, ())]
            # Cold reads and external replacements use the same normalization,
            # invalidation and error handling as every other history reader.
            outputs = self._read_studio_output_state()["outputs"]
            return [output for output in outputs
                    if task_id in self._studio_output_identity_values(output, "taskId", "backendExecutionId")]

    def _write_studio_output_state(self, outputs, preview_slots, *, revision=None):
        with self.studio_history_file_lock:
            return self._write_studio_output_state_locked(outputs, preview_slots, revision=revision)

    def _write_studio_output_state_locked(self, outputs, preview_slots, *, revision=None):
        history_file = self._studio_history_file()
        history_file.parent.mkdir(parents=True, exist_ok=True)
        current_ids = {
            str(slot.get("currentOutputId"))
            for slot in preview_slots.values()
            if isinstance(slot, dict) and slot.get("currentOutputId")
        }
        bounded_outputs = list(outputs[:200])
        bounded_ids = {str(output.get("id")) for output in bounded_outputs if output.get("id")}
        for output in outputs[200:]:
            output_id = str(output.get("id")) if output.get("id") else None
            if output_id in current_ids and output_id not in bounded_ids:
                bounded_outputs.append(output)
                bounded_ids.add(output_id)
        next_revision = max(self._studio_state_int(revision, 0), 0)
        payload = {
            "version": 2,
            "revision": next_revision,
            "updatedAt": int(time.time() * 1000),
            "previewSlots": preview_slots,
            "outputs": bounded_outputs,
        }
        encoded_outputs = []
        temp_file = history_file.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            # Encode each output with the accelerated encoder. json.dump walks
            # nested workflow snapshots token by token in Python while holding
            # the history lock. Encoding the entire history at once would instead
            # allocate a second history-sized string and hold the GIL throughout.
            f.write("{")
            for index, (key, value) in enumerate(payload.items()):
                if index:
                    f.write(", ")
                f.write(json.dumps(key) + ": ")
                if key == "outputs":
                    f.write("[")
                    for output_index, output in enumerate(value):
                        if output_index:
                            f.write(", ")
                        encoded = json.dumps(output, ensure_ascii=False)
                        f.write(encoded)
                        encoded_outputs.append(encoded.encode("utf-8"))
                    f.write("]")
                else:
                    f.write(json.dumps(value, ensure_ascii=False))
            f.write("}")
        written = temp_file.stat()
        temp_file.replace(history_file)
        signature = self._studio_history_signature(history_file)
        if signature[1:5] == (written.st_dev, written.st_ino, written.st_size, written.st_mtime_ns):
            self._cache_studio_output_state(
                signature, self._normalize_studio_output_state(payload), encoded_outputs,
            )
        else:
            # An external atomic replacement won the race; never cache our
            # old content under the replacement's filesystem identity.
            self._studio_history_read_cache = None
        return bounded_outputs

    def _write_studio_outputs(self, outputs):
        state = self._read_studio_output_state()
        return self._write_studio_output_state(
            outputs,
            state["previewSlots"],
            revision=state["revision"] + 1,
        )

    def _studio_output_key(self, output):
        return str(
            output.get("id") or f"{output.get('nodeId', '')}:{output.get('fieldKey', '')}:{output.get('url', '')}"
        )

    def _hash_file(self, path):
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return f"sha256:bytes:{digest.hexdigest()}"

    def _hash_collection(self, hashes):
        digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8"))
        return f"sha256:collection:{digest.hexdigest()}"

    def _sort_studio_outputs(self, outputs):
        return sorted(outputs, key=lambda output: output.get("createdAt") or 0, reverse=True)

    def _merge_studio_outputs(self, existing, incoming):
        merged = {}
        order = []

        # Existing records establish durable paths/favorites; incoming records
        # then enrich or replace the same logical output.  Processing in the
        # opposite order silently kept stale retry media and discarded richer
        # frontend metadata for backend-captured outputs.
        for output in existing + incoming:
            key = self._studio_output_key(output)
            if not key:
                continue
            if key not in merged:
                order.append(key)
                merged[key] = output
                continue

            previous = merged[key]
            self._assert_captured_output_identity(previous, output)
            merged[key] = {
                **previous,
                **output,
                "favorite": bool(previous.get("favorite", False) or output.get("favorite", False)),
                "backendImagePath": output.get("backendImagePath") or previous.get("backendImagePath"),
                "backendMediaPath": output.get("backendMediaPath") or previous.get("backendMediaPath"),
                "backendSyncedAt": output.get("backendSyncedAt") or previous.get("backendSyncedAt"),
            }
            # Browser enrichment must never replace actual resolved dispatch
            # inputs with a stale root-form summary. Retry identities must match.
            receipt = output.get("resolvedExecutionInputs") or previous.get("resolvedExecutionInputs")
            merged[key] = apply_resolved_execution_inputs(merged[key], receipt)

        return self._sort_studio_outputs([merged[key] for key in order])

    def _assert_captured_output_identity(self, previous, output):
        if not previous.get("resolvedExecutionInputs"):
            return
        attempt = output.get("attemptIndex", 0)
        if attempt is None:
            attempt = 0
        if type(attempt) is not int or any(
            str(previous.get(field)) != str(output.get(field)) for field in ("taskId", "nodeId")
        ) or int(previous.get("attemptIndex") or 0) != attempt:
            raise ValueError("A captured output cannot be reassigned to another task, attempt, or node.")

    def _generated_preview_fields_for_graph(self, graph):
        if not isinstance(graph, dict):
            return []
        runtime_hints = graph.get("runtimeHints")
        workflow_tab_id = runtime_hints.get("workflowTabId") if isinstance(runtime_hints, dict) else None
        nodes = graph.get("nodes")
        if not workflow_tab_id or not isinstance(nodes, dict):
            return []
        fields = []
        for node_id, node in nodes.items():
            if not isinstance(node, dict):
                continue
            module = node.get("module")
            action = node.get("action")
            definitions = self.modules.get(module, {}).get(action, {}).get("params", {})
            if not isinstance(definitions, dict):
                continue
            submitted_params = node.get("params") if isinstance(node.get("params"), dict) else {}
            for field_key, definition in definitions.items():
                if not isinstance(definition, dict):
                    continue
                if definition.get("display") not in {"ui_image", "ui_video", "ui_audio", "ui_text"}:
                    continue
                if definition.get("hidden") or (module == "modules.Audio" and action == "Load"):
                    continue
                # Only fields present in the submitted graph can receive an
                # update for this run. This avoids clearing unrelated optional
                # previews declared by a module but omitted from the graph.
                if field_key not in submitted_params:
                    continue
                fields.append((str(workflow_tab_id), str(node_id), str(field_key)))
        return fields

    def _mark_studio_preview_slots_pending(self, graph, task_id):
        fields = self._generated_preview_fields_for_graph(graph)
        if not fields:
            return {"revision": 0, "previewSlots": []}
        runtime_hints = graph.get("runtimeHints") if isinstance(graph, dict) else {}
        client_run_id = runtime_hints.get("clientRunId") if isinstance(runtime_hints, dict) else None
        attempt_index = runtime_hints.get("attemptIndex") if isinstance(runtime_hints, dict) else None
        now = int(time.time() * 1000)
        with self.studio_history_file_lock:
            state = self._read_studio_output_state()
            slots = state["previewSlots"]
            changed = []
            for workflow_tab_id, node_id, field_key in fields:
                key = self._studio_preview_slot_key(workflow_tab_id, node_id, field_key)
                previous = slots.get(key, {})
                slot = {
                    "schemaVersion": 1,
                    "workflowTabId": workflow_tab_id,
                    "nodeId": node_id,
                    "fieldKey": field_key,
                    "currentOutputId": None,
                    "pendingClientRunId": str(client_run_id) if client_run_id else None,
                    "pendingTaskId": str(task_id),
                    "generation": max(self._studio_state_int(previous.get("generation"), 0), 0) + 1,
                    "attemptIndex": self._studio_state_int(attempt_index) if attempt_index is not None else None,
                    "status": "pending",
                    "updatedAt": now,
                }
                slots[key] = slot
                changed.append(slot)
            revision = state["revision"] + 1
            self._write_studio_output_state(state["outputs"], slots, revision=revision)
        return {"revision": revision, "previewSlots": changed}

    def _studio_preview_slots_for_task(self, task_id):
        normalized_task_id = str(task_id or "")
        with self.studio_history_file_lock:
            state = self._read_studio_output_state()
        slots = [
            slot
            for slot in state["previewSlots"].values()
            if str(slot.get("pendingTaskId") or "") == normalized_task_id
            or (
                slot.get("currentOutputId")
                and any(
                    str(output.get("id") or "") == str(slot["currentOutputId"])
                    and str(output.get("taskId") or "") == normalized_task_id
                    for output in state["outputs"]
                )
            )
        ]
        return {"revision": state["revision"], "previewSlots": slots}

    def _mark_studio_preview_run_terminal(self, task_id, status):
        normalized_task_id = str(task_id or "")
        if not normalized_task_id:
            return None
        terminal_status = {
            "failed": "failed",
            "cancelled": "cancelled",
            "completed": "completed_without_output",
        }.get(status)
        if terminal_status is None:
            return None
        now = int(time.time() * 1000)
        with self.studio_history_file_lock:
            state = self._read_studio_output_state()
            changed = []
            for key, slot in state["previewSlots"].items():
                if str(slot.get("pendingTaskId") or "") != normalized_task_id:
                    continue
                updated = {
                    **slot,
                    "currentOutputId": None,
                    "pendingClientRunId": None,
                    "pendingTaskId": None,
                    "status": terminal_status,
                    "updatedAt": now,
                }
                state["previewSlots"][key] = updated
                changed.append(updated)
            if not changed:
                return None
            revision = state["revision"] + 1
            self._write_studio_output_state(
                state["outputs"], state["previewSlots"], revision=revision
            )
        return {"revision": revision, "previewSlots": changed}

    def _reconcile_terminal_preview_slots(self, tasks):
        updates = {}
        for task in tasks:
            if not isinstance(task, dict) or task.get("status") not in {"cancelled", "failed", "completed"}:
                continue
            task_id = task.get("task_id")
            if not task_id:
                continue
            state = self._mark_studio_preview_run_terminal(task_id, task["status"])
            if state:
                updates[task_id] = state
        return updates

    async def _publish_queued_cancellations(self, messages):
        if not messages:
            return
        # One drained history transaction settles every accepted cancellation
        # even if the requesting browser leaves while disk work is running.
        updates = await self._run_studio_history_mutation(self._reconcile_terminal_preview_slots, messages)
        for message in messages:
            preview_state = updates.get(message["task_id"])
            if preview_state:
                message.update(
                    preview_slots=preview_state["previewSlots"],
                    preview_state_revision=preview_state["revision"],
                )
            self.queue_message(message)

    def _save_studio_output_image(self, output):
        image_data = output.pop("image_data", None)
        if not image_data or output.get("backendImagePath"):
            return output

        try:
            header = ""
            payload = image_data
            if isinstance(image_data, str) and image_data.startswith("data:") and "," in image_data:
                header, payload = image_data.split(",", 1)

            if not isinstance(payload, str):
                return output

            mime_type = header.split(";")[0].removeprefix("data:") if header else ""
            extension = {
                "image/webp": ".webp",
                "image/png": ".png",
                "image/jpeg": ".jpg",
                "image/jpg": ".jpg",
                "image/gif": ".gif",
            }.get(mime_type, ".webp")

            output_id = "".join(
                ch for ch in str(output.get("id") or nanoid.generate(size=12)) if ch.isalnum() or ch in ("-", "_")
            )[:80]
            if not output_id:
                output_id = nanoid.generate(size=12)

            image_bytes = base64.b64decode(payload)
            output_dir = self._studio_outputs_dir()
            output_dir.mkdir(parents=True, exist_ok=True)
            image_path = output_dir / f"{output_id}{extension}"
            with open(image_path, "wb") as f:
                f.write(image_bytes)

            image_file = data_path_identifier(image_path, self.data_dir)
            output["backendImagePath"] = image_file
            output["url"] = f"/file?file={quote(image_file)}"
            output["backendSyncedAt"] = int(time.time() * 1000)
            output["mediaHash"] = self._hash_file(image_path)
        except Exception as e:
            logger.error(f"Error saving Studio output image: {e}")

        return output

    def _save_studio_output_media(self, output):
        output = self._save_studio_output_image(output)
        if output.get("backendMediaPath") or output.get("backendImagePath"):
            return output
        if isinstance(output.get("mediaItems"), list) and output.get("mediaItems"):
            return output

        display_type = output.get("displayType")
        preview_url = output.get("url")
        if display_type != "video" and not str(preview_url or "").lower().split("?")[0].endswith(
            (".mp4", ".webm", ".mov", ".mkv")
        ):
            return output

        try:
            media = self._share_media_bytes_from_url(preview_url)
            if not media or not media.get("bytes"):
                return output

            content_type = media.get("contentType") or "application/octet-stream"
            extension = self._content_type_extension(content_type, media.get("filename") or preview_url)
            if extension.lower() not in (".mp4", ".webm", ".mov", ".mkv"):
                extension = ".mp4"

            output_id = "".join(
                ch for ch in str(output.get("id") or nanoid.generate(size=12)) if ch.isalnum() or ch in ("-", "_")
            )[:80]
            if not output_id:
                output_id = nanoid.generate(size=12)

            output_dir = self._studio_outputs_dir()
            output_dir.mkdir(parents=True, exist_ok=True)
            media_path = output_dir / f"{output_id}{extension}"
            with open(media_path, "wb") as f:
                f.write(media["bytes"])

            media_file = data_path_identifier(media_path, self.data_dir)
            output["backendMediaPath"] = media_file
            output["url"] = f"/file?file={quote(media_file)}"
            output["backendSyncedAt"] = int(time.time() * 1000)
            output["mediaHash"] = self._hash_file(media_path)
        except Exception as e:
            logger.error(f"Error saving Studio output media: {e}")

        return output

    def _safe_studio_output_id(self, output):
        output_id = "".join(
            ch for ch in str(output.get("id") or nanoid.generate(size=12)) if ch.isalnum() or ch in ("-", "_")
        )[:80]
        return output_id or nanoid.generate(size=12)

    def _save_studio_output_media_items(self, output):
        media_items = output.get("mediaItems")
        if not isinstance(media_items, list) or len(media_items) == 0:
            return output

        output_dir = self._studio_outputs_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        output_id = self._safe_studio_output_id(output)
        saved_items = []

        for index, item in enumerate(media_items):
            if not isinstance(item, dict):
                continue

            normalized = deepcopy(item)
            normalized["index"] = int(normalized.get("index", index) or index)
            if normalized.get("backendPath") and normalized.get("mediaHash"):
                saved_items.append(normalized)
                continue

            preview_url = normalized.get("url") or normalized.get("value")
            media = self._share_media_bytes_from_url(preview_url)
            if not media or not isinstance(media.get("bytes"), (bytes, bytearray)):
                saved_items.append(normalized)
                continue

            media_bytes = bytes(media["bytes"])
            content_type = media.get("contentType") or "application/octet-stream"
            extension = self._content_type_extension(content_type, media.get("filename") or preview_url)
            filename = f"{output_id}_item_{normalized['index']:02d}{extension}"
            media_path = output_dir / filename
            with open(media_path, "wb") as f:
                f.write(media_bytes)

            media_file = data_path_identifier(media_path, self.data_dir)

            normalized["backendPath"] = media_file
            normalized["url"] = f"/file?file={quote(media_file)}"
            normalized["mediaHash"] = self._hash_file(media_path)
            normalized["contentType"] = content_type
            normalized["byteSize"] = len(media_bytes)
            if content_type.startswith("video/") or normalized.get("displayType") == "video":
                # Requested generation controls can differ from native crop and
                # encoder output. Preserve them and attach separately measured
                # geometry/timing to the retained media and backend provenance.
                normalized.pop("mediaMetadata", None)
                try:
                    from modiff.media_assets import probe_video_file

                    normalized["mediaMetadata"] = {"source": "encoded-file", **probe_video_file(media_path)}
                except Exception as exc:
                    logger.warning("Could not probe retained Studio video metadata: %s", exc)
            saved_items.append(normalized)

        if saved_items:
            output["mediaItems"] = saved_items
            first_item = saved_items[0]
            if first_item.get("url"):
                output["url"] = first_item["url"]
            if first_item.get("backendPath"):
                output["backendMediaPath"] = first_item["backendPath"]
                output["backendSyncedAt"] = int(time.time() * 1000)
            item_hashes = [item.get("mediaHash") for item in saved_items if item.get("mediaHash")]
            if item_hashes:
                output["mediaCollectionHash"] = self._hash_collection(item_hashes)
                if len(item_hashes) > 1:
                    output["mediaHash"] = output["mediaCollectionHash"]
                elif first_item.get("mediaHash"):
                    output["mediaHash"] = first_item["mediaHash"]

        return output

    def _normalize_studio_output(self, output, *, resolved_inputs=None):
        normalized = deepcopy(output)
        # HTTP history posts are not evidence of backend execution. Only the
        # private dispatch/persist path may introduce this receipt.
        normalized.pop("resolvedExecutionInputs", None)
        normalized.pop("decodeRecovery", None)
        normalized = apply_resolved_execution_inputs(normalized, resolved_inputs)
        if not isinstance(normalized.get("id"), str) or not normalized.get("id"):
            normalized["id"] = nanoid.generate(size=12)
        if not normalized.get("createdAt"):
            normalized["createdAt"] = int(time.time() * 1000)
        if "favorite" not in normalized:
            normalized["favorite"] = False
        normalized = self._save_studio_output_media(normalized)
        normalized = self._save_studio_output_media_items(normalized)
        provenance = normalized.get("provenance") if isinstance(normalized.get("provenance"), dict) else {}
        runtime_fingerprint = provenance.get("runtimeFingerprint")
        if not runtime_fingerprint and self.current_task:
            runtime_fingerprint = self.current_task.get("runtimeFingerprint")
        normalized["backendProvenance"] = {
            "schemaVersion": 1,
            "source": "backend-record",
            "capturedAt": int(time.time() * 1000),
            "backendExecutionId": normalized.get("taskId") or normalized.get("runId"),
            "clientRunId": normalized.get("clientRunId"),
            "runInputHash": normalized.get("runInputHash"),
            "workflowTabId": normalized.get("workflowTabId"),
            "attemptIndex": normalized.get("attemptIndex"),
            "nodeId": normalized.get("nodeId"),
            "fieldKey": normalized.get("fieldKey"),
            "historyPath": str(self._studio_history_file()),
            "mediaPath": normalized.get("backendMediaPath") or normalized.get("backendImagePath"),
            "mediaHash": normalized.get("mediaHash"),
            "mediaCollectionHash": normalized.get("mediaCollectionHash"),
            "mediaItems": normalized.get("mediaItems"),
            "runtimeFingerprint": runtime_fingerprint,
            "templateId": normalized.get("templateId"),
            "templateLockHash": normalized.get("templateLockHash"),
            "promptSettingsHash": normalized.get("promptSettingsHash"),
        }
        return normalized

    def _generated_output_id(self, task_id, attempt_index, node_id, field_key):
        identity = json.dumps(
            [str(task_id), int(attempt_index or 0), str(node_id), str(field_key)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
        return f"run-output-{digest}"

    def _generated_file_preview(self, value, *, node_id, field_key, index, display):
        """Publish executor-produced media without widening HTTP file access.

        Only the native dispatch path may copy from configured output folders
        or retained video assets. HTTP history/share requests retain work/data
        boundaries and do not gain direct access to temporary media.
        """
        preview = file_backed_media_preview(value)
        if not preview or not preview.startswith("/file?"):
            return preview
        raw_path = os.fspath(value)
        if self._resolve_managed_path_identifier(raw_path) is not None:
            return preview
        source = Path(raw_path).expanduser().resolve(strict=False)
        root_key = {"ui_audio": "audio", "ui_video": "videos"}.get(display)
        output_root = CONFIG.paths.get(root_key) if root_key else None
        output_roots = [output_root] if output_root else []
        if display == "ui_video":
            from modiff.media_assets import asset_root

            output_roots.append(asset_root())
        if not any(self._path_within(source, root) for root in output_roots) or not source.is_file():
            return preview
        if source.stat().st_size > MAX_WORKFLOW_SHARE_MEDIA_BYTES:
            raise ValueError("Generated preview media exceeds the 256 MB retention limit.")
        task = self.current_task or {}
        output_id = self._generated_output_id(
            task.get("task_id") or nanoid.generate(size=12), task.get("attempt_index"), node_id, field_key
        )
        target = self._studio_outputs_dir() / f"{output_id}_item_{index:02d}{source.suffix.lower()}"
        identifier = data_path_identifier(target, self.data_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{nanoid.generate(size=12)}.tmp")
        try:
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return f"/file?file={quote(identifier, safe='')}"

    def _persist_generated_output_update(self, message, *, display):
        """Capture a generated preview before its cache entry can be replaced.

        Frontend history enrichment is useful but must not be the only durable
        record: the browser can reload or disconnect between update_value and
        its POST to /studio_outputs.
        """
        if not isinstance(message, dict) or display not in {"ui_image", "ui_video", "ui_audio", "ui_text"}:
            return None, False

        task_id = message.get("task_id")
        node_id = message.get("node")
        field_key = message.get("key")
        if not task_id or not node_id or not field_key:
            return None, False

        display_type = {
            "ui_image": "image",
            "ui_video": "video",
            "ui_audio": "audio",
            "ui_text": "text",
        }[display]
        value = message.get("value")
        values = value if isinstance(value, list) else [value]
        artifacts = message.get("artifacts") if isinstance(message.get("artifacts"), list) else []
        media_items = []

        if display_type == "text":
            text_value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
            media_items.append(
                {
                    "index": 0,
                    "value": value,
                    "url": f"data:text/plain;charset=utf-8,{quote(text_value, safe='')}",
                    "displayType": "text",
                    "taskId": task_id,
                    "clientRunId": message.get("client_run_id"),
                    "runInputHash": message.get("run_input_hash"),
                    "attemptIndex": message.get("attempt_index"),
                }
            )
        else:
            for index, item in enumerate(values):
                artifact = artifacts[index] if index < len(artifacts) and isinstance(artifacts[index], dict) else {}
                url = artifact.get("url") if isinstance(artifact.get("url"), str) else item
                if not isinstance(url, str) or not url:
                    continue
                media_items.append(
                    {
                        "index": index,
                        "value": item,
                        "url": url,
                        "displayType": display_type,
                        "contentType": artifact.get("mimeType"),
                        "width": artifact.get("width"),
                        "height": artifact.get("height"),
                        "durationSeconds": artifact.get("durationSeconds"),
                        "taskId": task_id,
                        "clientRunId": message.get("client_run_id"),
                        "runInputHash": message.get("run_input_hash"),
                        "attemptIndex": message.get("attempt_index"),
                    }
                )

        if not media_items:
            return None, False

        graph = self.task_graphs.get(str(task_id))
        graph_runtime_hints = graph.get("runtimeHints") if isinstance(graph, dict) else None
        runtime_hints = (
            graph_runtime_hints
            if isinstance(graph_runtime_hints, dict)
            else (self.current_task.get("runtimeHints") if self.current_task else {})
        )
        runtime_hints = runtime_hints if isinstance(runtime_hints, dict) else {}
        workflow_snapshot = runtime_hints.get("workflowSnapshot") if isinstance(runtime_hints, dict) else None
        workflow_snapshot = workflow_snapshot if isinstance(workflow_snapshot, dict) else {}
        qualified_cluster_form = (
            runtime_hints.get("optimizationQualificationForm")
            if runtime_hints.get("source") == "hugging-face-cluster"
            else None
        )
        form_snapshot = (
            qualified_cluster_form if isinstance(qualified_cluster_form, dict) else workflow_snapshot.get("studioForm")
        )
        form_snapshot = form_snapshot if isinstance(form_snapshot, dict) else {}
        graph_snapshot = {
            key: deepcopy(workflow_snapshot[key]) for key in ("nodes", "edges", "viewport") if key in workflow_snapshot
        }
        # Some samplers never accept width or height. Prefer the worker's
        # realized geometry over an unrelated canvas default for their output.
        width, height = form_snapshot.get("width"), form_snapshot.get("height")
        if display_type == "image" and all(
            type(item.get(key)) is int and item[key] > 0
            for item in media_items for key in ("width", "height")
        ):
            sizes = {(item["width"], item["height"]) for item in media_items}
            width, height = next(iter(sizes)) if len(sizes) == 1 else (None, None)
        output_id = self._generated_output_id(task_id, message.get("attempt_index"), node_id, field_key)
        output = {
            "id": output_id,
            "taskId": task_id,
            "clientRunId": message.get("client_run_id"),
            "runInputHash": message.get("run_input_hash"),
            "workflowTabId": message.get("workflow_tab_id"),
            "attemptIndex": message.get("attempt_index"),
            "nodeId": node_id,
            "fieldKey": field_key,
            "value": value,
            "url": media_items[0]["url"],
            "createdAt": int(time.time() * 1000),
            "favorite": False,
            "displayType": "image_collection" if display_type == "image" and len(media_items) > 1 else display_type,
            "mediaItems": media_items,
            "sid": self.current_task.get("sid") if self.current_task else None,
            "mode": form_snapshot.get("mode"),
            "modelType": form_snapshot.get("modelType")
            or (runtime_hints.get("modelType") if isinstance(runtime_hints, dict) else None),
            "modelLabel": runtime_hints.get("modelName") if isinstance(runtime_hints, dict) else None,
            # User-owned graphs carry their resolved display metadata in the
            # workflow snapshot without claiming registered execution authority.
            "repo": (
                runtime_hints.get("resolvedArtifact") or runtime_hints.get("modelRepo")
                if isinstance(runtime_hints, dict)
                else None
            ) or form_snapshot.get("modelRepo"),
            "prompt": form_snapshot.get("prompt"),
            "negativePrompt": form_snapshot.get("negativePrompt"),
            "seed": form_snapshot.get("seed"),
            "width": width,
            "height": height,
            "steps": form_snapshot.get("steps"),
            "guidanceScale": form_snapshot.get("guidanceScale"),
            "referenceImages": form_snapshot.get("referenceImages"),
            "formSnapshot": deepcopy(form_snapshot) if form_snapshot else None,
            "graphSnapshot": graph_snapshot or None,
            "graphBindingSnapshot": deepcopy(workflow_snapshot.get("studioGraphBinding")),
            "templateId": workflow_snapshot.get("activeTemplateId"),
            "sourceOutputId": workflow_snapshot.get("sourceOutputId"),
            "provenance": {
                "schemaVersion": 1,
                "source": "backend-record",
                "capturedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "backendExecutionId": task_id,
                "clientRunId": message.get("client_run_id"),
                "runInputHash": message.get("run_input_hash"),
                "workflowTabId": message.get("workflow_tab_id"),
                "attemptIndex": message.get("attempt_index"),
                "nodeId": node_id,
                "runtimeFingerprint": message.get("runtimeFingerprint"),
                "mediaItems": media_items,
            },
        }
        output = {key: item for key, item in output.items() if item is not None}

        input_context = (str(task_id), int(message.get("attempt_index") or 0))
        resolved_inputs = None
        if self._resolved_input_context == input_context:
            resolved_inputs = build_resolved_execution_inputs(
                graph, self._resolved_input_records, task_id=task_id,
                attempt_index=message.get("attempt_index"), node_id=str(node_id),
            )
        if resolved_inputs:
            message["resolved_execution_inputs"] = deepcopy(resolved_inputs)

        try:
            with self.studio_history_file_lock:
                normalized = self._normalize_studio_output(output, resolved_inputs=resolved_inputs)
                task = self.current_task or {}
                recovery = (task.get("runtimePreparation") or {}).get("decodeRecovery")
                if str(task.get("task_id")) == str(task_id) and recovery:
                    normalized["decodeRecovery"] = deepcopy(recovery)
                state = self._read_studio_output_state()
                outputs = self._merge_studio_outputs(state["outputs"], [normalized])
                slot_key = self._studio_preview_slot_key(
                    output.get("workflowTabId"), node_id, field_key
                )
                promoted_slot = None
                if slot_key is not None:
                    previous = state["previewSlots"].get(slot_key)
                    pending_matches = bool(
                        previous
                        and str(previous.get("pendingTaskId") or "") == str(task_id)
                        and (
                            not previous.get("pendingClientRunId")
                            or str(previous.get("pendingClientRunId"))
                            == str(message.get("client_run_id") or "")
                        )
                    )
                    # A newer accepted run owns the pending slot and must not
                    # be displaced by a late output from the run ahead of it.
                    # Otherwise every update from the currently executing run
                    # may refresh its own durable current output (including an
                    # automatic retry with a new attempt index).
                    may_promote = previous is None or pending_matches or not previous.get("pendingTaskId")
                    if may_promote:
                        promoted_slot = {
                            "schemaVersion": 1,
                            "workflowTabId": str(output["workflowTabId"]),
                            "nodeId": str(node_id),
                            "fieldKey": str(field_key),
                            "currentOutputId": output_id,
                            "pendingClientRunId": None,
                            "pendingTaskId": None,
                            "generation": max(
                                self._studio_state_int((previous or {}).get("generation"), 0), 0
                            )
                            or 1,
                            "attemptIndex": message.get("attempt_index"),
                            "status": "ready",
                            "updatedAt": int(time.time() * 1000),
                        }
                        state["previewSlots"][slot_key] = promoted_slot
                revision = state["revision"] + 1
                self._write_studio_output_state(
                    outputs, state["previewSlots"], revision=revision
                )
                if promoted_slot is not None:
                    message["preview_slot"] = promoted_slot
                    message["preview_state_revision"] = revision
            return output_id, True
        except Exception as error:
            logger.error(f"Error preserving generated Studio output {output_id}: {error}")
            return output_id, False

    async def studio_outputs_get(self, request):
        limit = min(max(int(request.query.get("limit", 80)), 1), 200)
        body = await self._coalesced_control_response(
            ("studio_outputs", limit), lambda: self._studio_outputs_response_bytes(limit)
        )
        return web.Response(body=body, content_type="application/json")

    def _studio_outputs_response_bytes(self, limit):
        # Include JSON encoding in the worker: persisted workflows can make
        # this response large even when only a few media items are requested.
        with self.studio_history_file_lock:
            state = self._read_studio_output_state()
        outputs = state["outputs"]
        response_outputs = list(outputs[:limit])
        response_ids = {str(output.get("id")) for output in response_outputs if output.get("id")}
        current_ids = {
            str(slot.get("currentOutputId"))
            for slot in state["previewSlots"].values()
            if slot.get("currentOutputId")
        }
        for output in outputs[limit:]:
            output_id = str(output.get("id")) if output.get("id") else None
            if output_id in current_ids and output_id not in response_ids:
                response_outputs.append(output)
                response_ids.add(output_id)
        payload = {
            "error": False,
            "count": len(outputs),
            "outputs": response_outputs,
            "previewSlots": list(state["previewSlots"].values()),
            "revision": state["revision"],
            "path": str(self._studio_history_file()),
        }
        # Current previews can extend past the history limit. Encode their
        # records individually, just as persistence does, so one native encoder
        # call cannot hold the GIL across the entire retained collection.
        parts = [b"{"]
        for index, (key, value) in enumerate(payload.items()):
            if index:
                parts.append(b",")
            parts.extend((self._json_response_bytes(key), b":"))
            if key == "outputs":
                parts.append(b"[")
                for output_index, output in enumerate(value):
                    if output_index:
                        parts.append(b",")
                    parts.append(self._json_response_bytes(output))
                parts.append(b"]")
            else:
                parts.append(self._json_response_bytes(value))
        parts.append(b"}")
        return b"".join(parts)

    async def _run_studio_history_mutation(self, builder, *args):
        """Serialize whole file transactions without blocking the HTTP loop.

        A cancelled HTTP waiter must not release the ordering lock while its
        thread is still writing. Repeated cancellation also cannot interrupt
        that drain. The file lock additionally orders executor output writers.
        """
        async with self.studio_history_lock:
            task = asyncio.create_task(asyncio.to_thread(builder, *args))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not task.cancelled() and task.exception() is not None:
                    logger.error("Cancelled Studio history transaction failed: %s", task.exception())
                raise

    async def studio_outputs_post(self, request):
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)

        raw_outputs = (
            payload.get("outputs") if isinstance(payload, dict) and isinstance(payload.get("outputs"), list) else None
        )
        if raw_outputs is None:
            raw_outputs = [payload] if isinstance(payload, dict) else []

        return await self._run_studio_history_mutation(self._studio_outputs_post, raw_outputs)

    def _studio_outputs_post(self, raw_outputs):
        # Keep normalization, captured-identity checks, file IO, and response
        # serialization in one ordered off-loop transaction.
        with self.studio_history_file_lock:
            existing = self._read_studio_outputs()
            existing_by_id = {self._studio_output_key(output): output for output in existing}
            try:
                for output in raw_outputs:
                    if isinstance(output, dict):
                        self._assert_captured_output_identity(existing_by_id.get(self._studio_output_key(output), {}), output)
            except ValueError as error:
                return web.json_response({"error": True, "message": str(error)}, status=409)
            incoming = [
                self._normalize_studio_output(output) for output in raw_outputs if isinstance(output, dict)
            ]
            if not incoming:
                return web.json_response({"error": True, "message": "No Studio outputs supplied."}, status=400)
            outputs = self._write_studio_outputs(self._merge_studio_outputs(existing, incoming))
            state = self._read_studio_output_state()

        return web.json_response(
            {
                "error": False,
                "count": len(outputs),
                "outputs": outputs,
                "previewSlots": list(state["previewSlots"].values()),
                "revision": state["revision"],
            }
        )

    async def studio_outputs_patch(self, request):
        output_id = request.match_info.get("output_id")
        if not output_id:
            return web.json_response({"error": True, "message": "Missing Studio output id."}, status=400)

        try:
            payload = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)

        return await self._run_studio_history_mutation(self._studio_outputs_patch, output_id, payload)

    def _studio_outputs_patch(self, output_id, payload):
        if not isinstance(payload, dict) or set(payload) != {"favorite"} or type(payload["favorite"]) is not bool:
            return web.json_response(
                {"error": True, "message": "Studio output PATCH requires only a boolean favorite field; execution metadata is immutable."},
                status=400,
            )
        with self.studio_history_file_lock:
            outputs = self._read_studio_outputs()
            updated = False
            for index, output in enumerate(outputs):
                if str(output.get("id")) != output_id:
                    continue
                outputs[index] = {
                    **output,
                    **payload,
                    "id": output_id,
                    "updatedAt": int(time.time() * 1000),
                }
                updated = True
                break

            if not updated:
                return web.json_response(
                    {"error": True, "message": f"Studio output {output_id} was not found."}, status=404
                )

            outputs = self._write_studio_outputs(self._sort_studio_outputs(outputs))
            state = self._read_studio_output_state()

        return web.json_response(
            {
                "error": False,
                "count": len(outputs),
                "outputs": outputs,
                "previewSlots": list(state["previewSlots"].values()),
                "revision": state["revision"],
            }
        )

    async def studio_outputs_delete(self, request):
        output_id = request.match_info.get("output_id")
        if not output_id:
            return web.json_response({"error": True, "message": "Missing Studio output id."}, status=400)

        return await self._run_studio_history_mutation(self._studio_outputs_delete, output_id)

    def _studio_outputs_delete(self, output_id):
        with self.studio_history_file_lock:
            state = self._read_studio_output_state()
            outputs = state["outputs"]
            next_outputs = [output for output in outputs if str(output.get("id")) != output_id]
            if len(next_outputs) == len(outputs):
                return web.json_response(
                    {"error": True, "message": f"Studio output {output_id} was not found."}, status=404
                )
            now = int(time.time() * 1000)
            for key, slot in state["previewSlots"].items():
                if str(slot.get("currentOutputId") or "") != output_id:
                    continue
                state["previewSlots"][key] = {
                    **slot,
                    "currentOutputId": None,
                    "status": "empty",
                    "updatedAt": now,
                }
            revision = state["revision"] + 1
            outputs = self._write_studio_output_state(
                next_outputs, state["previewSlots"], revision=revision
            )

        return web.json_response(
            {
                "error": False,
                "count": len(outputs),
                "outputs": outputs,
                "previewSlots": list(state["previewSlots"].values()),
                "revision": revision,
            }
        )

    async def studio_blocks_get(self, request):
        limit = min(max(int(request.query.get("limit", 200)), 1), 500)
        body = await self._coalesced_control_response(
            ("studio_blocks", limit), lambda: self._studio_blocks_response_bytes(limit)
        )
        return web.Response(body=body, content_type="application/json")

    def _studio_blocks_response_bytes(self, limit):
        blocks = self._list_studio_blocks()
        return self._json_response_bytes({
            "error": False,
            "count": len(blocks),
            "blocks": blocks[:limit],
            "path": str(self._studio_blocks_dir()),
        })

    async def composite_migration_preview(self, request):
        from modiff.composite_migration import scan_composite_migration_preview

        try:
            preview = scan_composite_migration_preview(self.data_dir)
        except (OSError, TypeError, ValueError) as exc:
            logger.error(f"Error preparing composite migration preview: {exc}")
            return web.json_response(
                {"error": True, "message": "Could not prepare the composite migration preview."},
                status=500,
            )
        return web.json_response({"error": False, "preview": preview})

    async def composite_migration_compiled_preview(self, request):
        """Preview an exact registered-Cluster compiler supplement without writes."""

        from modiff.composite_migration import CompositeMigrationError, scan_composite_migration_preview

        try:
            payload = await request.json()
            if not isinstance(payload, dict) or set(payload) != {"compilerSupplement"}:
                raise CompositeMigrationError(
                    "Compiled migration preview body must contain only compilerSupplement."
                )
            preview = scan_composite_migration_preview(
                self.data_dir,
                compiler_supplement=payload.get("compilerSupplement"),
            )
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)
        except (CompositeMigrationError, TypeError, ValueError) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except OSError as exc:
            logger.error(f"Error preparing compiled composite migration preview: {exc}")
            return web.json_response(
                {"error": True, "message": "Could not prepare the compiled composite migration preview."},
                status=500,
            )
        return web.json_response({"error": False, "preview": preview})

    async def composite_migration_recovery_audit(self, request):
        """Expose redacted legacy evidence availability without conversion authority."""

        from modiff.composite_migration_recovery_audit import (
            scan_registered_cluster_recovery_audit,
        )

        try:
            # The audit walks every persisted workflow/User Node candidate and
            # verifies checked-in evidence hashes.  Keep that synchronous
            # filesystem/CPU work off aiohttp's event loop so the Studio does
            # not appear disconnected while the read-only audit is running.
            audit = await asyncio.to_thread(
                scan_registered_cluster_recovery_audit,
                self.data_dir,
            )
        except (OSError, TypeError, ValueError) as exc:
            logger.error(f"Error preparing composite migration recovery audit: {exc}")
            return web.json_response(
                {"error": True, "message": "Could not prepare the composite migration recovery audit."},
                status=500,
            )
        return web.json_response({"error": False, "audit": audit})

    async def composite_migrations_get(self, request):
        from modiff.composite_migration import list_composite_migrations

        try:
            return web.json_response({"error": False, **list_composite_migrations(self.data_dir)})
        except (OSError, TypeError, ValueError) as exc:
            logger.error(f"Error reading composite migration journals: {exc}")
            return web.json_response(
                {"error": True, "message": "Could not read composite migration recovery state."},
                status=500,
            )

    async def composite_migration_get(self, request):
        from modiff.composite_migration import composite_migration_status

        try:
            status = composite_migration_status(self.data_dir, request.match_info.get("migration_id"))
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except OSError as exc:
            logger.error(f"Error reading composite migration status: {exc}")
            return web.json_response(
                {"error": True, "message": "Could not read composite migration recovery state."},
                status=500,
            )
        if status is None:
            return web.json_response({"error": True, "message": "Migration journal was not found."}, status=404)
        return web.json_response({"error": False, "status": status})

    async def composite_migration_apply(self, request):
        from modiff.composite_migration import (
            CompositeMigrationAuthorizationError,
            CompositeMigrationConflictError,
            CompositeMigrationError,
            apply_composite_migration,
        )

        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise CompositeMigrationAuthorizationError("Migration apply body must be a JSON object.")
            result = apply_composite_migration(
                self.data_dir,
                migration_id=payload.get("migrationId"),
                plan_hash=payload.get("planHash"),
                confirmation=payload.get("confirmation"),
                allow_blocked_candidates=payload.get("allowBlockedCandidates") is True,
                compiler_supplement=payload.get("compilerSupplement"),
            )
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)
        except CompositeMigrationAuthorizationError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=403)
        except CompositeMigrationConflictError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)
        except CompositeMigrationError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except OSError as exc:
            logger.error(f"Error applying composite migration: {exc}")
            return web.json_response(
                {
                    "error": True,
                    "message": "Composite migration could not finish; inspect the recovery journal.",
                },
                status=500,
            )
        return web.json_response(result)

    async def composite_migration_rollback(self, request):
        from modiff.composite_migration import (
            CompositeMigrationAuthorizationError,
            CompositeMigrationConflictError,
            CompositeMigrationError,
            rollback_composite_migration,
        )

        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise CompositeMigrationAuthorizationError("Migration rollback body must be a JSON object.")
            result = rollback_composite_migration(
                self.data_dir,
                migration_id=request.match_info.get("migration_id"),
                confirmation=payload.get("confirmation"),
            )
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)
        except CompositeMigrationAuthorizationError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=403)
        except CompositeMigrationConflictError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)
        except CompositeMigrationError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except OSError as exc:
            logger.error(f"Error rolling back composite migration: {exc}")
            return web.json_response(
                {"error": True, "message": "Composite migration rollback could not finish."},
                status=500,
            )
        return web.json_response(result)

    async def studio_blocks_post(self, request):
        try:
            payload = await request.json()
            block, block_file = self._write_studio_block(payload)
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)
        except ValueError as e:
            return web.json_response({"error": True, "message": str(e)}, status=400)
        except OSError as e:
            logger.error(f"Error saving Studio user block: {e}")
            return web.json_response({"error": True, "message": "Could not save user block."}, status=500)

        return web.json_response(
            {
                "error": False,
                "block": block,
                "path": str(block_file),
            }
        )

    async def studio_block_get(self, request):
        block_id = request.match_info.get("block_id")
        if not block_id:
            return web.json_response({"error": True, "message": "Missing user block id."}, status=400)
        try:
            block = self._read_studio_block(block_id)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            logger.error(f"Error reading Studio user block {block_id}: {e}")
            return web.json_response({"error": True, "message": "Could not read user block."}, status=500)
        if block is None:
            return web.json_response({"error": True, "message": f"User block {block_id} was not found."}, status=404)
        return web.json_response(
            {
                "error": False,
                "block": block,
            }
        )

    async def studio_block_delete(self, request):
        block_id = request.match_info.get("block_id")
        if not block_id:
            return web.json_response({"error": True, "message": "Missing user block id."}, status=400)
        block_file = self._studio_block_file(block_id)
        if not block_file.exists():
            return web.json_response({"error": True, "message": f"User block {block_id} was not found."}, status=404)
        try:
            with STUDIO_PERSISTENCE_LOCK:
                block = self._read_studio_block(block_id)
                if block is None:
                    return web.json_response(
                        {"error": True, "message": f"User block {block_id} was not found."}, status=404
                    )
                block_file.unlink()
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            logger.error(f"Error deleting Studio user block {block_id}: {e}")
            return web.json_response({"error": True, "message": "Could not delete user block."}, status=500)
        return web.json_response(
            {
                "error": False,
                "id": self._studio_block_identity(block),
            }
        )

    def _workflow_shares_dir(self):
        return Path(self.data_dir) / "studio" / "shares"

    def _safe_share_id(self, share_id=None):
        raw_id = str(share_id or nanoid.generate(size=12))
        safe_id = "".join(ch for ch in raw_id if ch.isalnum() or ch in ("-", "_"))[:80]
        return safe_id or nanoid.generate(size=12)

    def _workflow_share_file(self, share_id):
        return self._workflow_shares_dir() / f"{self._safe_share_id(share_id)}.json"

    def _workflow_share_media_dir(self, share_id):
        return self._workflow_shares_dir() / self._safe_share_id(share_id) / "media"

    def _path_within(self, path, root):
        try:
            Path(path).resolve(strict=False).relative_to(Path(root).resolve(strict=False))
            return True
        except ValueError:
            return False

    def _safe_media_filename(self, filename, fallback="preview.bin"):
        raw_name = Path(str(filename or fallback)).name
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "-" for ch in raw_name)[:120].strip(".-")
        return safe_name or fallback

    def _share_media_hash(self, data):
        return f"sha256:bytes:{hashlib.sha256(data).hexdigest()}"

    def _content_type_extension(self, content_type, fallback_url=""):
        normalized = str(content_type or "").split(";")[0].strip().lower()
        explicit = {
            "image/webp": ".webp",
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/jpg": ".jpg",
            "image/gif": ".gif",
            "video/mp4": ".mp4",
            "video/webm": ".webm",
            "audio/wav": ".wav",
            "audio/mpeg": ".mp3",
            "audio/flac": ".flac",
            "application/json": ".json",
            "text/plain": ".txt",
        }.get(normalized)
        if explicit:
            return explicit

        parsed_suffix = Path(urlparse(str(fallback_url or "")).path).suffix.lower()
        if parsed_suffix:
            return parsed_suffix
        return (mimetypes.guess_extension(normalized) or ".bin") if normalized else ".bin"

    def _resolve_file_route_path(self, file):
        if not file:
            return None

        file_path = self._resolve_managed_path_identifier(unquote(str(file)))
        if file_path is None or not file_path.exists():
            return None
        return file_path

    def _cache_media_bytes_from_url(self, preview_url):
        parsed = urlparse(str(preview_url))
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        if len(parts) < 3 or parts[0] != "cache":
            return None

        node, field = parts[1], parts[2]
        index = parts[3] if len(parts) > 3 else None
        if node not in self.node_cache:
            return None

        cached_node = self.node_cache[node]
        if field in cached_node.output:
            data = cached_node.output[field]
        elif field in cached_node.params:
            data = cached_node.params[field]
        else:
            return None

        if data is None:
            return None

        if isinstance(data, list):
            try:
                selected_index = max(0, min(len(data) - 1, int(index))) if index is not None else 0
            except (TypeError, ValueError):
                selected_index = 0
            data = data[selected_index] if data else None

        if data is None:
            return None

        params = self.modules.get(cached_node.module_name, {}).get(cached_node.class_name, {}).get("params", {})
        data_type = params.get(field, {}).get("type")
        type_values = data_type if isinstance(data_type, list) else [data_type]
        query = parse_qs(parsed.query)
        filename = query.get("filename", [field])[0]

        if "image" in type_values:
            image_format = query.get("format", ["WEBP"])[0].upper()
            quality = query.get("quality", [100])[0]
            return {
                "bytes": to_bytes(data_type, data, {"format": image_format, "quality": quality}),
                "contentType": f"image/{image_format.lower()}",
                "filename": f"{filename}.{image_format.lower()}",
            }

        if data_type == "text" or any(isinstance(item, str) and item.startswith("str") for item in type_values):
            return {
                "bytes": str(data).encode("utf-8"),
                "contentType": "text/plain",
                "filename": f"{filename}.txt",
            }

        data_path = Path(str(data))
        if data_path.exists() and (
            self._path_within(data_path, self.work_dir) or self._path_within(data_path, self.data_dir)
        ):
            content_type = mimetypes.guess_type(str(data_path))[0] or "application/octet-stream"
            return {
                "bytes": data_path.read_bytes(),
                "contentType": content_type,
                "filename": data_path.name,
            }
        return None

    def _share_media_bytes_from_url(self, preview_url):
        if not isinstance(preview_url, str) or not preview_url:
            return None

        if preview_url.startswith("data:") and "," in preview_url:
            header, payload = preview_url.split(",", 1)
            content_type = header.split(";")[0].removeprefix("data:") or "application/octet-stream"
            if len(payload) > (MAX_WORKFLOW_SHARE_MEDIA_BYTES * 4 // 3) + 4:
                raise ValueError("Embedded workflow share media exceeds the 256 MB limit.")
            data = base64.b64decode(payload) if ";base64" in header else unquote_to_bytes(payload)
            if len(data) > MAX_WORKFLOW_SHARE_MEDIA_BYTES:
                raise ValueError("Embedded workflow share media exceeds the 256 MB limit.")
            return {
                "bytes": data,
                "contentType": content_type,
                "filename": f"preview{self._content_type_extension(content_type, preview_url)}",
            }

        parsed = urlparse(preview_url)
        if parsed.path.startswith("/workflows/share/"):
            return None
        if parsed.scheme in ("http", "https") and not parsed.path.startswith("/cache/") and parsed.path != "/file":
            return None

        if parsed.path.startswith("/cache/"):
            return self._cache_media_bytes_from_url(preview_url)

        if parsed.path == "/file":
            file_path = self._resolve_file_route_path(parse_qs(parsed.query).get("file", [""])[0])
            if not file_path:
                return None
            if file_path.stat().st_size > MAX_WORKFLOW_SHARE_MEDIA_BYTES:
                raise ValueError("Workflow share preview media exceeds the 256 MB limit.")
            return {
                "bytes": file_path.read_bytes(),
                "contentType": mimetypes.guess_type(str(file_path))[0] or "application/octet-stream",
                "filename": file_path.name,
            }

        return None

    def _persist_share_preview_media(self, share_id, package):
        preview = self._share_preview_url(package)
        media = self._share_media_bytes_from_url(preview)
        if not media:
            return package, None
        if len(media.get("bytes") or b"") > MAX_WORKFLOW_SHARE_MEDIA_BYTES:
            raise ValueError("Workflow share preview media exceeds the 256 MB limit.")

        try:
            safe_share_id = self._safe_share_id(share_id)
            content_type = media.get("contentType") or "application/octet-stream"
            filename = self._safe_media_filename(
                media.get("filename"), f"preview{self._content_type_extension(content_type, preview)}"
            )
            if not Path(filename).suffix:
                filename = f"{filename}{self._content_type_extension(content_type, preview)}"

            target_dir = self._workflow_share_media_dir(safe_share_id)
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = (target_dir / filename).resolve()
            if not self._path_within(target_path, target_dir):
                raise ValueError("Resolved share media path escaped the share media directory.")

            media_bytes = media.get("bytes")
            if not isinstance(media_bytes, (bytes, bytearray)):
                return package, None

            with open(target_path, "wb") as f:
                f.write(media_bytes)

            byte_hash = self._share_media_hash(bytes(media_bytes))
            media_url = f"/workflows/share/{quote(safe_share_id)}/media/{quote(filename)}"
            next_package = deepcopy(package)

            manifest = next_package.setdefault("manifest", {}) if isinstance(next_package, dict) else {}
            manifest_media = manifest.get("media") if isinstance(manifest.get("media"), dict) else {}
            manifest_media.update(
                {
                    "url": media_url,
                    "persistedUrl": media_url,
                    "byteHash": byte_hash,
                    "contentType": content_type,
                }
            )
            manifest_media.pop("backendShareMediaPath", None)
            manifest["media"] = manifest_media

            metadata = next_package.setdefault("metadata", {}) if isinstance(next_package, dict) else {}
            metadata["preview"] = media_url

            latest_output = (
                next_package.get("latestOutput") if isinstance(next_package.get("latestOutput"), dict) else None
            )
            if latest_output is not None:
                latest_output["url"] = media_url
                latest_output["backendShareMediaHash"] = byte_hash
                latest_output.pop("backendShareMediaPath", None)

            persisted = {
                "url": media_url,
                "filename": filename,
                "byteHash": byte_hash,
                "contentType": content_type,
            }
            return next_package, persisted
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Error persisting workflow share media {share_id}: {e}")
            return package, None

    def _public_workflow_share(self, share):
        """Strip backend filesystem details from old and new public shares."""

        public_share = deepcopy(share) if isinstance(share, dict) else {}
        persisted_media = public_share.get("persistedMedia")
        if isinstance(persisted_media, dict):
            persisted_media.pop("path", None)
        package = public_share.get("package")
        if isinstance(package, dict):
            manifest = package.get("manifest")
            media = manifest.get("media") if isinstance(manifest, dict) else None
            if isinstance(media, dict):
                media.pop("backendShareMediaPath", None)
            latest_output = package.get("latestOutput")
            if isinstance(latest_output, dict):
                latest_output.pop("backendShareMediaPath", None)
        return public_share

    def _share_summary(self, share):
        share = self._public_workflow_share(share)
        package = share.get("package", {}) if isinstance(share, dict) else {}
        metadata = package.get("metadata", {}) if isinstance(package, dict) else {}
        studio = metadata.get("studio", {}) if isinstance(metadata, dict) else {}
        return {
            "share_id": share.get("share_id"),
            "createdAt": share.get("createdAt"),
            "updatedAt": share.get("updatedAt"),
            "url": share.get("url"),
            "modelType": studio.get("modelType"),
            "mode": studio.get("mode"),
            "prompt": studio.get("prompt"),
            "preview": self._share_preview_url(package),
            "persistedMedia": share.get("persistedMedia"),
        }

    def _share_preview_url(self, package):
        if not isinstance(package, dict):
            return None
        metadata = package.get("metadata", {})
        manifest = package.get("manifest", {})
        media = manifest.get("media", {}) if isinstance(manifest, dict) else {}
        preview = metadata.get("preview") if isinstance(metadata, dict) else None
        if not preview and isinstance(media, dict):
            preview = media.get("url")
        if not isinstance(preview, str):
            return None
        if preview.startswith(("http://", "https://", "data:image/", "/")):
            return preview
        return None

    def _workflow_share_preview_html(self, request, share):
        share_id = self._safe_share_id(share.get("share_id"))
        package = share.get("package", {}) if isinstance(share, dict) else {}
        metadata = package.get("metadata", {}) if isinstance(package, dict) else {}
        manifest = package.get("manifest", {}) if isinstance(package, dict) else {}
        studio = metadata.get("studio", {}) if isinstance(metadata, dict) else {}
        template = manifest.get("template", {}) if isinstance(manifest, dict) else {}
        provenance = manifest.get("provenance", {}) if isinstance(manifest, dict) else {}
        frontend_url = f"/?share={quote(share_id)}"
        json_url = f"/workflows/share/{quote(share_id)}?format=json"
        preview = self._share_preview_url(package)
        title = studio.get("prompt") or template.get("templateLabel") or f"MoDiff workflow {share_id}"
        prompt = studio.get("prompt") or ""
        mode = studio.get("mode") or "workflow"
        model_type = studio.get("modelType") or "unknown model"
        exported_at = metadata.get("exportedAt") or manifest.get("exportedAt") or share.get("createdAt") or ""
        media_hash = None
        if isinstance(provenance, dict):
            frontend = provenance.get("frontend", {})
            backend = provenance.get("backend", {})
            if isinstance(frontend, dict):
                media_hash = frontend.get("mediaHash")
            if not media_hash and isinstance(backend, dict):
                media_hash = backend.get("mediaHash")

        def esc(value):
            return html.escape(str(value or ""), quote=True)

        preview_html = ""
        if preview:
            preview_html = f'<img class="preview" src="{esc(preview)}" alt="Shared workflow preview" />'

        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MoDiff Share - {esc(share_id)}</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{ margin: 0; font-family: system-ui, sans-serif; background: Canvas; color: CanvasText; }}
    main {{ max-width: 920px; margin: 0 auto; padding: 24px; }}
    .preview {{ display: block; max-width: 100%; max-height: 520px; object-fit: contain; border: 1px solid ButtonBorder; }}
    .panel {{ display: grid; gap: 12px; border: 1px solid ButtonBorder; padding: 16px; background: Field; }}
    .actions {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    a.button {{ display: inline-block; padding: 8px 12px; border: 1px solid ButtonBorder; color: LinkText; text-decoration: none; font-weight: 700; }}
    dl {{ display: grid; grid-template-columns: minmax(120px, max-content) 1fr; gap: 8px 12px; }}
    dt {{ font-weight: 700; }}
    dd {{ margin: 0; overflow-wrap: anywhere; }}
  </style>
</head>
<body>
  <main>
    <section class="panel">
      <h1>{esc(title)}</h1>
      {preview_html}
      <div class="actions">
        <a class="button" href="{esc(frontend_url)}">Open and restore in MoDiff</a>
        <a class="button" href="{esc(json_url)}">View JSON package</a>
      </div>
      <dl>
        <dt>Share</dt><dd>{esc(share_id)}</dd>
        <dt>Mode</dt><dd>{esc(mode)}</dd>
        <dt>Model</dt><dd>{esc(model_type)}</dd>
        <dt>Exported</dt><dd>{esc(exported_at)}</dd>
        <dt>Template</dt><dd>{esc(template.get("templateLabel") if isinstance(template, dict) else "")}</dd>
        <dt>Media hash</dt><dd>{esc(media_hash)}</dd>
        <dt>Prompt</dt><dd>{esc(prompt)}</dd>
      </dl>
    </section>
  </main>
</body>
</html>"""

    async def workflow_shares_list(self, request):
        limit = min(max(int(request.query.get("limit", 50)), 1), 200)
        shares_dir = self._workflow_shares_dir()
        summaries = []

        if shares_dir.exists():
            for share_file in shares_dir.glob("*.json"):
                try:
                    with open(share_file, "r", encoding="utf-8") as f:
                        share = json.load(f)
                    summaries.append(self._share_summary(share))
                except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
                    logger.error(f"Error reading workflow share {share_file}: {e}")

        summaries.sort(key=lambda item: item.get("createdAt") or "", reverse=True)
        return web.json_response(
            {
                "error": False,
                "count": len(summaries),
                "shares": summaries[:limit],
            }
        )

    async def workflow_share_post(self, request):
        try:
            package = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)

        if not isinstance(package, dict):
            return web.json_response(
                {"error": True, "message": "Workflow share package must be a JSON object."}, status=400
            )

        share_id = self._safe_share_id(package.get("share_id") or package.get("shareId"))
        try:
            package, persisted_media = self._persist_share_preview_media(share_id, package)
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=413)
        created_at = package.get("createdAt") or int(time.time() * 1000)
        url = f"/workflows/share/{share_id}"
        share = {
            "share_id": share_id,
            "createdAt": created_at,
            "updatedAt": int(time.time() * 1000),
            "url": url,
            "package": package,
        }
        if persisted_media:
            share["persistedMedia"] = persisted_media

        shares_dir = self._workflow_shares_dir()
        shares_dir.mkdir(parents=True, exist_ok=True)
        share_file = self._workflow_share_file(share_id)
        temp_file = share_file.with_suffix(".tmp")
        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(share, f, ensure_ascii=False)
            temp_file.replace(share_file)
        except OSError as e:
            logger.error(f"Error saving workflow share {share_id}: {e}")
            return web.json_response({"error": True, "message": str(e)}, status=500)

        return web.json_response(
            {
                "error": False,
                "share_id": share_id,
                "url": url,
                "persistedMedia": persisted_media,
                "share": self._public_workflow_share(share),
            }
        )

    async def workflow_share_media_get(self, request):
        share_id = self._safe_share_id(request.match_info.get("share_id"))
        filename = self._safe_media_filename(request.match_info.get("filename"))
        media_dir = self._workflow_share_media_dir(share_id)
        media_path = (media_dir / filename).resolve()

        if not self._path_within(media_path, media_dir):
            return web.json_response({"error": True, "message": "Invalid workflow share media path."}, status=403)
        if not media_path.exists() or not media_path.is_file():
            return web.json_response(
                {"error": True, "message": f"Workflow share media {filename} was not found."}, status=404
            )

        resp = web.FileResponse(media_path)
        resp.headers["Content-Disposition"] = f'inline; filename="{filename}"'
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return resp

    async def workflow_share_get(self, request):
        share_id = request.match_info.get("share_id")
        if not share_id:
            return web.json_response({"error": True, "message": "Missing workflow share id."}, status=400)

        share_file = self._workflow_share_file(share_id)
        if not share_file.exists():
            return web.json_response(
                {"error": True, "message": f"Workflow share {share_id} was not found."}, status=404
            )

        try:
            with open(share_file, "r", encoding="utf-8") as f:
                share = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            logger.error(f"Error reading workflow share {share_id}: {e}")
            return web.json_response({"error": True, "message": str(e)}, status=500)

        wants_html = request.query.get("format") != "json" and "text/html" in request.headers.get("Accept", "")
        if wants_html:
            return web.Response(
                text=self._workflow_share_preview_html(request, share),
                content_type="text/html",
            )

        return web.json_response(
            {
                "error": False,
                **self._public_workflow_share(share),
            }
        )

    """
    ╭────────────────────────╮
       Main graph execution
    ╰────────────────────────╯
    """

    async def graph(self, request):
        return await self._queue_graph_response(await request.json())

    async def _queue_graph_response(self, graph, *, decode_recovery=None):
        sid = graph.get("sid")
        # if not sid:
        #    return web.json_response({"error": True, "message": "Missing session id"}, status=400)

        if self._runtime_mutation_gate is not None:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "runtime_mutation_busy",
                    "message": "A runtime install, activation, rollback, or restart is in progress.",
                },
                status=409,
            )

        optional_runtime_requirement = graph_optional_runtime_requirement(graph)

        if optional_runtime_requirement_blocks_execution(optional_runtime_requirement):
            return web.json_response(
                optional_runtime_blocker_payload(optional_runtime_requirement),
                status=409,
            )

        runtime_block = self._auto_resource_runtime_block()
        if runtime_block:
            issue = runtime_block["issue"]
            repair_action = runtime_block["repairAction"]
            return web.json_response(
                {
                    "error": True,
                    "message": issue["message"],
                    "category": issue["category"],
                    "error_code": issue["code"],
                    "recovery_hint": repair_action["label"],
                    "repair_action": repair_action,
                    "runtime_profile": runtime_block["runtimeProfile"],
                },
                status=409,
            )

        from modiff.ancillary_execution import AncillaryExecutionError
        try:
            task_id = await self.queue_task(
                self.execute_graph,
                (graph,),
                None,
                sid,
                name="Graph execution",
                **({"decode_recovery": decode_recovery} if decode_recovery else {}),
            )
        except AncillaryExecutionError as error:
            return web.json_response({"error": True, "error_code": "ancillary_execution_mismatch",
                                      "message": str(error), "sid": sid}, status=400)
        except RuntimeError as error:
            if not getattr(error, "modiff_error_code", None):
                raise
            classification = self._classify_exception(error)
            return web.json_response(
                {
                    "error": True,
                    "message": classification["message"],
                    "category": classification["category"],
                    "error_code": classification["error_code"],
                    "recovery_hint": classification["recovery_hint"],
                    "sid": sid,
                },
                status=400,
            )
        preview_state = await asyncio.to_thread(self._studio_preview_slots_for_task, task_id)
        return web.json_response(
            {
                "error": False,
                "message": "Graph queued for processing",
                "sid": sid,
                "task_id": task_id,
                "preview_slots": preview_state["previewSlots"],
                "preview_state_revision": preview_state["revision"],
                **({"recoveredFromTaskId": decode_recovery["sourceTaskId"]} if decode_recovery else {}),
            }
        )

    def _exception_chain(self, e):
        chain = []
        seen = set()
        current = e
        while current is not None and id(current) not in seen:
            chain.append(current)
            seen.add(id(current))
            current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
        return chain

    def _loader_diagnostics_snapshot(self):
        diagnostics = {}
        runtime_hints = self.current_task.get("runtimeHints") if self.current_task else None
        runtime_hint_offload = runtime_hints.get("offloadMode") if isinstance(runtime_hints, dict) else None
        runtime_hint_resource_mode = runtime_hints.get("resourceMode") if isinstance(runtime_hints, dict) else None
        runtime_hint_resolved_mode = (
            runtime_hints.get("resolvedResourceMode") if isinstance(runtime_hints, dict) else None
        )

        node_cache = getattr(self, "node_cache", {}) or {}
        for node_id, node in node_cache.items():
            value = getattr(node, "_loader_diagnostics", None)
            if not isinstance(value, dict):
                continue
            entry = deepcopy(value)
            entry["runtime_hint_offload_mode"] = runtime_hint_offload
            entry["runtime_hint_resource_mode"] = runtime_hint_resource_mode
            entry["runtime_hint_resolved_resource_mode"] = runtime_hint_resolved_mode
            diagnostics[str(node_id)] = entry
        return diagnostics

    def _run_identity_payload(self, runtime_hints):
        if not isinstance(runtime_hints, dict):
            return {}
        payload = {}
        client_run_id = runtime_hints.get("clientRunId")
        run_input_hash = runtime_hints.get("runInputHash")
        workflow_tab_id = runtime_hints.get("workflowTabId")
        workflow_canvas_epoch = runtime_hints.get("workflowCanvasEpoch")
        workflow_form_epoch = runtime_hints.get("workflowFormEpoch")
        node_id = runtime_hints.get("nodeId")
        if client_run_id:
            payload["client_run_id"] = client_run_id
        if run_input_hash:
            payload["run_input_hash"] = run_input_hash
        if workflow_tab_id:
            payload["workflow_tab_id"] = workflow_tab_id
        if workflow_canvas_epoch is not None:
            payload["workflow_canvas_epoch"] = workflow_canvas_epoch
        if workflow_form_epoch is not None:
            payload["workflow_form_epoch"] = workflow_form_epoch
        if node_id:
            payload["node_id"] = node_id
        return payload

    def _run_navigation_payload(self, runtime_hints):
        """Expose the captured workflow needed to navigate while execution is busy.

        This payload is intentionally attached only to queue/current snapshots,
        not every progress event, so a reconnect or activity click can restore
        the owning graph without repeatedly broadcasting a full document.
        """
        if not isinstance(runtime_hints, dict):
            return {}
        payload = {}
        workflow_title = runtime_hints.get("workflowTitle")
        workflow_snapshot = runtime_hints.get("workflowSnapshot")
        if workflow_title:
            payload["workflow_title"] = workflow_title
        if isinstance(workflow_snapshot, dict):
            payload["workflow_snapshot"] = workflow_snapshot
        return payload

    def _current_run_identity_payload(self):
        runtime_hints = self.current_task.get("runtimeHints") if self.current_task else None
        return self._run_identity_payload(runtime_hints)

    def _current_dynamic_message_identity_payload(self):
        """Correlate node-owned UI mutations with the executing workflow."""

        payload = self._current_run_identity_payload()
        if not self.current_task:
            return payload
        task_id = self.current_task.get("task_id")
        attempt_index = self.current_task.get("attempt_index")
        sid = self.current_task.get("sid")
        if task_id:
            payload["task_id"] = task_id
        if attempt_index is not None:
            payload["attempt_index"] = attempt_index
        if sid:
            payload["sid"] = sid
        return payload

    def _exception_payload(self, e, task_id=None, sid=None, node_id=None, node_name=None, traceback_text=None):
        optional_runtime_requirement = getattr(
            e,
            "modiff_optional_runtime_requirement",
            None,
        )
        if isinstance(optional_runtime_requirement, dict):
            payload = optional_runtime_blocker_payload(
                optional_runtime_requirement
            )
            if isinstance(task_id, str) and re.fullmatch(
                r"[A-Za-z0-9_-]{1,64}", task_id
            ):
                payload["task_id"] = task_id
            if isinstance(node_id, str) and re.fullmatch(
                r"[A-Za-z0-9_-]{1,128}", node_id
            ):
                payload["node"] = node_id
            if isinstance(node_name, str) and re.fullmatch(
                r"[A-Za-z0-9_.:-]{1,256}", node_name
            ):
                payload["node_name"] = node_name
            return payload

        exception_type = type(e).__name__
        message = str(e) or exception_type
        classification = self._classify_exception(e, message=message, exception_type=exception_type)
        if classification["error_code"] == "missing_prompt_embeddings":
            message = "Prompt embeddings are missing from Encode Prompt. Update or recreate the Studio graph after node definitions finish refreshing."
        elif classification.get("message"):
            message = classification["message"]
        if classification["category"] == "custom_pipeline" and classification.get("recovery_hint"):
            message = f"{message} {classification['recovery_hint']}"
        oom = classification["category"] == "oom"
        memory_summary = None
        if oom:
            memory_summary = message.split("\n")[0]

        payload = {
            "task_id": task_id,
            "sid": sid,
            "node": node_id,
            **({"node_name": node_name} if node_name is not None else {}),
            "message": message,
            "exception_type": exception_type,
            "traceback": traceback_text,
            "category": classification["category"],
            "error_code": classification["error_code"],
            "recovery_hint": classification["recovery_hint"],
            "oom": oom,
            "memory_summary": memory_summary,
            "cuda_memory_snapshot": self._cuda_memory_snapshot(),
            "gpu_processes": self._gpu_process_snapshot(),
            "runtime_hints": self.current_task.get("runtimeHints") if self.current_task else None,
            "runtime_budget": self.current_task.get("runtimeBudget") if self.current_task else None,
            "loader_diagnostics": self._loader_diagnostics_snapshot(),
        }
        return payload

    def _classify_exception(self, e, message=None, exception_type=None):
        exception_type = exception_type or type(e).__name__
        message = message or str(e) or exception_type
        explicit_error_code = getattr(e, "modiff_error_code", None)
        if explicit_error_code:
            return {
                "category": getattr(e, "modiff_category", "runtime"),
                "error_code": explicit_error_code,
                "message": message,
                "recovery_hint": getattr(e, "modiff_recovery_hint", None),
            }
        if _file_descriptor_exhaustion(e):
            return {
                "category": "runtime_error",
                "error_code": "file_descriptor_limit",
                "message": "The backend exhausted its open-file limit while loading or executing the model.",
                "recovery_hint": (
                    "Raise the backend process/service open-file limit, investigate descriptor use, "
                    "and restart the idle worker before retrying."
                ),
            }
        chain = self._exception_chain(e)
        cache_layout_error = next(
            (item for item in reversed(chain) if isinstance(item, HuggingFaceCacheLayoutError)), None,
        )
        if cache_layout_error is not None:
            return {
                "category": "model_integrity",
                "error_code": "invalid_model_cache_layout",
                "message": str(cache_layout_error),
                "recovery_hint": (
                    "Open Model Manager and repair or reinstall the exact affected model snapshot. "
                    "Its installed cache layout failed validation; changing the prompt will not repair it."
                ),
            }
        chain_text = " | ".join(f"{type(item).__name__} {str(item) or type(item).__name__}" for item in chain)
        normalized = f"{exception_type} {message} {chain_text}".lower()

        if (
            "outofmemory" in normalized
            or "out of memory" in normalized
            or "cuda out of memory" in normalized
            or "cublas_status_alloc_failed" in normalized
            or "cusolver_status_alloc_failed" in normalized
        ):
            return {
                "category": "oom",
                "error_code": "cuda_oom",
                "message": next(
                    (
                        str(item)
                        for item in reversed(chain)
                        if "out of memory" in (str(item) or "").lower() or "outofmemory" in type(item).__name__.lower()
                    ),
                    message,
                ),
                "recovery_hint": "Release accelerator cache, close other accelerator-heavy apps, apply the Low VRAM preset, or switch to a smaller compatible model.",
            }

        if any(isinstance(item, MissingConnectedOutputError) for item in chain):
            return {
                "category": "graph_incomplete",
                "error_code": "missing_connected_output",
                "recovery_hint": "An upstream node did not produce a connected output. Update or recreate the graph; if this followed a loader failure, inspect loader diagnostics.",
            }

        if "illegal memory access" in normalized or "cudaerrorillegaladdress" in normalized:
            return {
                "category": "cuda_context",
                "error_code": "cuda_context_poisoned",
                "message": next(
                    (str(item) for item in reversed(chain) if "illegal memory access" in (str(item) or "").lower()),
                    message,
                ),
                "recovery_hint": "CUDA reported an illegal memory access. Stop this run, restart the backend process, and retry with a safer execution plan so the current Python CUDA context is not reused.",
            }

        if "cublas_status_not_supported" in normalized or "cublasltmatmulalgogetheuristic" in normalized:
            return {
                "category": "cuda_kernel",
                "error_code": "cuda_kernel_unsupported",
                "message": next(
                    (str(item) for item in reversed(chain) if "cublas" in (str(item) or "").lower()), message
                ),
                "recovery_hint": "The quantized CUDA kernel used by this model path is not supported by the current PyTorch/bitsandbytes/CUDA combination. Try a non-quantized smaller model path, update the CUDA/PyTorch/bitsandbytes stack, or use a backend path that provides compatible Qwen weights.",
            }

        if (
            "attn_mask" in normalized
            and "not supported" in normalized
            and ("native flash attention" in normalized or "flash-attn" in normalized)
        ):
            return {
                "category": "runtime_compatibility",
                "error_code": "attention_backend_mask_unsupported",
                "message": next(
                    (
                        str(item)
                        for item in reversed(chain)
                        if "attn_mask" in (str(item) or "").lower()
                        and "not supported" in (str(item) or "").lower()
                    ),
                    message,
                ),
                "recovery_hint": (
                    "Set Attention Backend to Auto or native and retry. This model supplies an attention mask, "
                    "which native Flash Attention cannot consume. If the Cluster has no attention control, "
                    "restart the backend to load the current runtime fix before retrying."
                ),
            }

        if (
            (isinstance(e, KeyError) and str(e).strip("'\"") == "embeddings")
            or "keyerror 'embeddings'" in normalized
            or 'keyerror "embeddings"' in normalized
        ):
            return {
                "category": "graph_incomplete",
                "error_code": "missing_prompt_embeddings",
                "recovery_hint": "Prompt embeddings were not ready or connected. Update or recreate the Studio graph after node definitions finish refreshing, then retry.",
            }

        if (
            isinstance(e, (ModuleNotFoundError, ImportError))
            or "no module named" in normalized
            or "cannot import name" in normalized
        ):
            return {
                "category": "missing_dependency",
                "error_code": "missing_dependency",
                "recovery_hint": "Install or repair the missing Python package, then restart the backend.",
            }

        if (
            isinstance(e, FileNotFoundError)
            or "model not found" in normalized
            or "missing model" in normalized
            or "no such file or directory" in normalized
            or "localentrynotfound" in normalized
            or "entrynotfound" in normalized
            or "repo not found" in normalized
            or "repository not found" in normalized
        ):
            return {
                "category": "missing_model",
                "error_code": "missing_model",
                "recovery_hint": "Open Setup, refresh model indexes, then install or relink the missing model package.",
            }

        if (
            isinstance(e, ConnectionError)
            or "connection refused" in normalized
            or "connection reset" in normalized
            or "backend unavailable" in normalized
            or "server disconnected" in normalized
        ):
            return {
                "category": "backend_unavailable",
                "error_code": "backend_unavailable",
                "recovery_hint": "Check that the backend is still running, then retry the workflow.",
            }

        if isinstance(e, PermissionError) or "permission denied" in normalized or "access is denied" in normalized:
            return {
                "category": "permission",
                "error_code": "permission_denied",
                "recovery_hint": "Check file permissions and whether another process is locking the target path.",
            }

        if isinstance(e, asyncio.CancelledError) or "cancelled" in normalized or "interrupted" in normalized:
            return {
                "category": "interrupted",
                "error_code": "run_interrupted",
                "recovery_hint": "The run was interrupted. Retry when the backend queue is idle.",
            }

        if _windows_disk_group_reload_failed(chain):
            return {
                "category": "runtime_compatibility",
                "error_code": "windows_disk_group_reload",
                "message": "Windows could not reload model weights during SSD group offload.",
                "recovery_hint": (
                    "Free system memory, then choose RAM/CPU model offload in Model Setup. "
                    "Check Workflow resources before running again."
                ),
            }

        if any(isinstance(item, (ValueError, TypeError)) for item in chain):
            return {
                "category": "input_validation",
                "error_code": "invalid_node_input",
                "message": next(
                    (str(item) for item in reversed(chain) if isinstance(item, (ValueError, TypeError)) and str(item)),
                    message,
                ),
                "recovery_hint": "Correct the referenced prompt, dimensions, mode, or node input and retry. The installed model remains runnable.",
            }

        return {
            "category": "runtime_error",
            "error_code": "runtime_error",
            "recovery_hint": "Review the run details, fix the referenced node or input, and retry.",
        }

    def _runtime_fingerprint(self, *, hardware_snapshot=None):
        packages = {
            "python": sys.version.split(" ")[0],
            "platform": platform.platform(),
        }
        for package_name in ("diffusers", "transformers", "peft", "accelerate", "safetensors", "bitsandbytes"):
            try:
                packages[package_name] = metadata.version(package_name)
            except Exception:
                packages[package_name] = None
        try:
            # Runtime proof must observe settings applied immediately before
            # execution. The normal hardware snapshot cache can otherwise retain
            # pre-run deterministic flags and make identical duplicate runs look
            # like different runtimes.
            hardware = (
                deepcopy(hardware_snapshot)
                if isinstance(hardware_snapshot, dict)
                else get_hardware_snapshot(self.data_dir, refresh=True)
            )
            torch_metadata = hardware.get("torch") if isinstance(hardware.get("torch"), dict) else {}
            legacy_status = legacy_torch_status(hardware)
            if torch_metadata.get("available"):
                packages["torch"] = torch_metadata.get("version")
                torch_state = {
                    "cuda_available": legacy_status.get("cuda_available", False),
                    "cuda_device_count": legacy_status.get("cuda_device_count", 0),
                    "cuda_device_name": legacy_status.get("cuda_device_name"),
                    "xpu_available": legacy_status.get("xpu_available", False),
                    "xpu_device_count": legacy_status.get("xpu_device_count", 0),
                    "xpu_devices": legacy_status.get("xpu_devices"),
                    "cudnn_version": torch_metadata.get("cudnn_version"),
                    "cudnn_deterministic": torch_metadata.get("cudnn_deterministic"),
                    "cudnn_benchmark": torch_metadata.get("cudnn_benchmark"),
                    "deterministic_algorithms": torch_metadata.get("deterministic_algorithms"),
                }
            else:
                errors = torch_metadata.get("errors") if isinstance(torch_metadata.get("errors"), dict) else {}
                torch_state = {"error": errors.get("import") or "torch is unavailable"}

            if torch_state.get("cuda_available") and torch_state.get("cuda_device_count", 0) > 0:
                torch_state.update(
                    {
                        "cuda_device_total_memory_bytes": legacy_status.get("cuda_device_total_memory_bytes"),
                        "cuda_memory_free_bytes": legacy_status.get("cuda_memory_free_bytes"),
                        "cuda_memory_total_bytes": legacy_status.get("cuda_memory_total_bytes"),
                    }
                )
                try:
                    torch = import_module("torch")
                    capability = torch.cuda.get_device_capability(0)
                    torch_state["cuda_device_capability"] = ".".join(str(item) for item in capability)
                except Exception as capability_error:
                    torch_state["cuda_device_capability_error"] = str(capability_error)
        except Exception as hardware_error:
            hardware = {"error": str(hardware_error)}
            torch_state = {"error": str(hardware_error)}

        returned_payload = {
            "packages": packages,
            "torch": torch_state,
            "work_dir": str(self.work_dir),
            "data_dir": str(self.data_dir),
        }
        execution_torch_identity = {
            key: value for key, value in torch_state.items() if key not in {"cuda_memory_free_bytes"}
        }
        resource_torch_identity = {
            key: value
            for key, value in execution_torch_identity.items()
            if key
            not in {
                "cudnn_deterministic",
                "cudnn_benchmark",
                "deterministic_algorithms",
            }
        }
        execution_identity = {
            **returned_payload,
            "torch": execution_torch_identity,
        }
        resource_identity = {
            **returned_payload,
            "torch": resource_torch_identity,
            # Earlier graph receipts could retain only the final node's peak.
            # Keep those historical proofs, but never reuse their resource key.
            "peakMeasurementVersion": 2,
        }
        fingerprint = hashlib.sha256(
            json.dumps(execution_identity, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        resource_fingerprint = hashlib.sha256(
            json.dumps(resource_identity, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        result = {
            "fingerprint": f"sha256:{fingerprint}",
            "resourceFingerprint": f"sha256:{resource_fingerprint}",
            **returned_payload,
            "backendSource": deepcopy(self.backend_source_identity),
            "hardware": hardware,
        }
        self._last_runtime_fingerprint = deepcopy(result)
        return result

    def _extract_graph_seed(self, graph, deterministic_options):
        seed = deterministic_options.get("seed") if isinstance(deterministic_options, dict) else None
        if seed is not None:
            try:
                return int(seed)
            except (TypeError, ValueError):
                return None

        for node in graph.get("nodes", {}).values():
            if not isinstance(node, dict):
                continue
            params = node.get("params", {})
            if not isinstance(params, dict):
                continue
            for key, param in params.items():
                if key != "seed" or not isinstance(param, dict):
                    continue
                value = param.get("value")
                try:
                    return int(value)
                except (TypeError, ValueError):
                    continue

        return None

    def _deterministic_warnings(self, graph):
        warnings = []
        for node_id, node in graph.get("nodes", {}).items():
            if not isinstance(node, dict):
                continue
            params = node.get("params", {})
            if not isinstance(params, dict):
                continue
            for key, param in params.items():
                if not isinstance(param, dict):
                    continue
                if param.get("display") == "random":
                    warnings.append(f"{node_id}.{key} is still marked random in the API graph.")
                if key == "seed" and param.get("value") in (None, "", -1):
                    warnings.append(f"{node_id}.seed is not locked.")
        return warnings

    def _apply_deterministic_mode(self, graph):
        options = graph.get("deterministicMode")
        if options is True:
            options = {"enabled": True}
        if not isinstance(options, dict) or not options.get("enabled"):
            return None

        seed = self._extract_graph_seed(graph, options)
        applied = {
            "enabled": True,
            "seed": seed,
            "strict": bool(options.get("strict", True)),
            "warnings": self._deterministic_warnings(graph),
            "settings": {
                "python_random": False,
                "numpy_random": False,
                "torch_manual_seed": False,
                "torch_cuda_manual_seed_all": False,
                "torch_deterministic_algorithms": False,
                "cudnn_benchmark": None,
                "cudnn_deterministic": None,
                "allow_tf32": None,
            },
        }

        if seed is None:
            if applied["strict"]:
                raise ValueError("Strict deterministic execution requires a fixed seed.")
            applied["warnings"].append("No fixed seed found for deterministic execution.")
        else:
            os.environ["PYTHONHASHSEED"] = str(seed)
            random.seed(seed)
            applied["settings"]["python_random"] = True

            try:
                import numpy as np

                np.random.seed(seed % (2**32))
                applied["settings"]["numpy_random"] = True
            except Exception as e:
                if applied["strict"]:
                    raise RuntimeError(f"Strict deterministic mode could not seed NumPy: {e}") from e
                applied["warnings"].append(f"NumPy seed was not applied: {e}")

            try:
                import torch

                torch.manual_seed(seed)
                applied["settings"]["torch_manual_seed"] = True
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                    applied["settings"]["torch_cuda_manual_seed_all"] = True
                if applied["strict"]:
                    if not hasattr(torch, "use_deterministic_algorithms"):
                        raise RuntimeError("This Torch build does not expose deterministic algorithm enforcement.")
                    torch.use_deterministic_algorithms(True, warn_only=False)
                    applied["settings"]["torch_deterministic_algorithms"] = True
                if applied["strict"] and hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.benchmark = False
                    torch.backends.cudnn.deterministic = True
                    applied["settings"]["cudnn_benchmark"] = False
                    applied["settings"]["cudnn_deterministic"] = True
                if applied["strict"] and hasattr(torch.backends, "cuda"):
                    torch.backends.cuda.matmul.allow_tf32 = False
                    applied["settings"]["allow_tf32"] = False
                if applied["strict"] and hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.allow_tf32 = False
            except Exception as e:
                if applied["strict"]:
                    raise RuntimeError(f"Strict deterministic Torch settings could not be applied: {e}") from e
                applied["warnings"].append(f"Torch deterministic settings were not fully applied: {e}")

        return applied

    @staticmethod
    def _bounded_auto_value(value, *, field_name, depth, budget):
        if depth > 8:
            raise ValueError("nested value is too deep")
        budget["entries"] += 1
        if budget["entries"] > 4096:
            raise ValueError("too many nested values")
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("numeric value is not finite")
            return value
        if isinstance(value, str):
            limit = 512 if field_name in {
                "id",
                "candidateId",
                "modelType",
                "mode",
                "loaderModule",
                "loaderAction",
                "executionPath",
                "pipelineClass",
                "artifact",
                "baseArtifact",
                "modelRepo",
                "resolvedArtifact",
                "repo",
                "revision",
            } else 4096
            if len(value) > limit:
                raise ValueError("string value is too long")
            budget["chars"] += len(value)
            if budget["chars"] > 65536:
                raise ValueError("too much string data")
            return value
        if isinstance(value, list):
            if len(value) > 32:
                raise ValueError("array is too large")
            return [
                WebServer._bounded_auto_value(
                    item,
                    field_name=field_name,
                    depth=depth + 1,
                    budget=budget,
                )
                for item in value
            ]
        if isinstance(value, dict):
            if len(value) > 128:
                raise ValueError("object is too large")
            output = {}
            for key, item in value.items():
                if not isinstance(key, str) or len(key) > 128:
                    raise ValueError("object key is invalid")
                output[key] = WebServer._bounded_auto_value(
                    item,
                    field_name=key,
                    depth=depth + 1,
                    budget=budget,
                )
            return output
        raise ValueError("value is not JSON-compatible")

    @staticmethod
    def _project_bounded_auto_mapping(value, *, retry=False):
        if not isinstance(value, dict):
            raise WebServer._auto_resource_contract_error(
                "Auto candidate data is malformed. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        allowed = {"id", *WebServer._auto_candidate_execution_fields()}
        if retry:
            allowed.update({"candidateId", "index", "reason", "onCategories", "onErrorCodes"})
        budget = {"entries": 0, "chars": 0}
        try:
            projected = {
                key: WebServer._bounded_auto_value(
                    value[key],
                    field_name=key,
                    depth=0,
                    budget=budget,
                )
                for key in allowed
                if key in value
            }
            if len(json.dumps(projected, ensure_ascii=False, separators=(",", ":"))) > 65536:
                raise ValueError("mapping is too large")
        except (OverflowError, RecursionError, TypeError, ValueError):
            raise WebServer._auto_resource_contract_error(
                "Auto candidate data exceeds the supported execution contract. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            ) from None
        return projected

    @staticmethod
    def _bounded_runtime_container_value(
        value,
        *,
        depth,
        budget,
        max_depth,
        max_entries,
        max_items,
        max_keys,
        max_string_chars,
        max_total_chars,
    ):
        if depth > max_depth:
            raise ValueError("nested value is too deep")
        budget["entries"] += 1
        if budget["entries"] > max_entries:
            raise ValueError("too many nested values")
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("numeric value is not finite")
            return value
        if isinstance(value, str):
            if len(value) > max_string_chars:
                raise ValueError("string value is too long")
            budget["chars"] += len(value)
            if budget["chars"] > max_total_chars:
                raise ValueError("too much string data")
            return value
        if isinstance(value, list):
            if len(value) > max_items:
                raise ValueError("array is too large")
            return [
                WebServer._bounded_runtime_container_value(
                    item,
                    depth=depth + 1,
                    budget=budget,
                    max_depth=max_depth,
                    max_entries=max_entries,
                    max_items=max_items,
                    max_keys=max_keys,
                    max_string_chars=max_string_chars,
                    max_total_chars=max_total_chars,
                )
                for item in value
            ]
        if isinstance(value, dict):
            if len(value) > max_keys:
                raise ValueError("object is too large")
            output = {}
            for key, item in value.items():
                if not isinstance(key, str) or len(key) > 256:
                    raise ValueError("object key is invalid")
                budget["chars"] += len(key)
                if budget["chars"] > max_total_chars:
                    raise ValueError("too much string data")
                output[key] = WebServer._bounded_runtime_container_value(
                    item,
                    depth=depth + 1,
                    budget=budget,
                    max_depth=max_depth,
                    max_entries=max_entries,
                    max_items=max_items,
                    max_keys=max_keys,
                    max_string_chars=max_string_chars,
                    max_total_chars=max_total_chars,
                )
            return output
        raise ValueError("value is not JSON-compatible")

    @staticmethod
    def _project_bounded_runtime_container(
        value,
        *,
        expected_type,
        max_depth=8,
        max_entries=4096,
        max_items=256,
        max_keys=256,
        max_string_chars=65536,
        max_total_chars=262144,
        max_serialized_chars=262144,
    ):
        if not isinstance(value, expected_type):
            raise WebServer._auto_resource_contract_error(
                "Runtime hints contain malformed structured data. Refresh the workflow before running it.",
                code="auto_resource_candidate_mismatch",
            )
        budget = {"entries": 0, "chars": 0}
        try:
            projected = WebServer._bounded_runtime_container_value(
                value,
                depth=0,
                budget=budget,
                max_depth=max_depth,
                max_entries=max_entries,
                max_items=max_items,
                max_keys=max_keys,
                max_string_chars=max_string_chars,
                max_total_chars=max_total_chars,
            )
            if len(json.dumps(projected, ensure_ascii=False, separators=(",", ":"))) > max_serialized_chars:
                raise ValueError("structured value is too large")
        except (OverflowError, RecursionError, TypeError, ValueError):
            raise WebServer._auto_resource_contract_error(
                "Runtime hints exceed the supported structured-data contract. Refresh the workflow before running it.",
                code="auto_resource_candidate_mismatch",
            ) from None
        return projected

    def _coerce_runtime_hints(self, value):
        if not isinstance(value, dict):
            return None

        if "executionPurpose" in value:
            from modiff.ancillary_execution import parse_execution_purpose
            execution_purpose = parse_execution_purpose(value["executionPurpose"])

        allowed = {
            "executionPurpose",
            "source",
            "device",
            "cudaIndex",
            "cudaMemoryFreeBytes",
            "cudaMemoryTotalBytes",
            "modelType",
            "mode",
            "modelRepo",
            "modelName",
            "resolvedModelRepo",
            "resolvedArtifact",
            "modelDependencies",
            "loaderModule",
            "loaderAction",
            "executionPath",
            "pipelineClass",
            "dtype",
            "resourceMode",
            "resolvedResourceMode",
            "quantizationMode",
            "quantizedComponents",
            "autoOffload",
            "offloadMode",
            "deviceMap",
            "attentionBackend",
            "regionalCompile",
            "denoiserCache",
            "channelsLast",
            "layerwiseCasting",
            "offloadDiskPath",
            "supportedOffloadModes",
            "resourcePlan",
            "autoResourcePlan",
            "workflowAutoPlan",
            "autoResourceCandidates",
            "autoResourceProofStatus",
            "autoResourceCandidateId",
            "resourceRetryModes",
            "resourceRetryPlans",
            "resourceRetryAttempt",
            "resourceRetryHistory",
            "resourceRetryLastError",
            "resourceRetryLastCode",
            "cudaBudgetPolicy",
            "enforceCudaBudget",
            "compatibilityProbe",
            "compatibilityStatus",
            "requestedCudaReserveBytes",
            "requestedCudaBudgetBytes",
            "clientRunId",
            "runInputHash",
            "workflowTabId",
            "workflowCanvasEpoch",
            "workflowFormEpoch",
            "workflowTitle",
            "workflowSnapshot",
            "nodeId",
            "maxRuntimeSeconds",
            "verifyAttention",
            "autoFieldOverrides",
            "optimizationQualificationForm",
            "studioExecutionSpec",
            "controlledGraphContracts",
        }
        hints = {key: value.get(key) for key in allowed if key in value}
        if 'verifyAttention' in hints and type(hints['verifyAttention']) is not bool:
            raise ValueError('verifyAttention must be a boolean.')
        if "executionPurpose" in value:
            hints["executionPurpose"] = execution_purpose
        if "workflowAutoPlan" in hints:
            receipt = hints["workflowAutoPlan"]
            if not isinstance(receipt, dict) or not {"schemaVersion", "graphHash"} <= set(receipt) or bool(set(receipt) - {"schemaVersion", "graphHash", "resourceControlGroups"}) or receipt.get("schemaVersion") != 1 or not isinstance(receipt.get("graphHash"), str):
                raise self._auto_resource_contract_error("The workflow Auto plan is malformed.")
            groups = receipt.get("resourceControlGroups", [])
            if not isinstance(groups, list) or len(groups) > 2048 or any(
                not isinstance(group, list) or not 2 <= len(group) <= 2048 or any(
                    not isinstance(item, dict) or set(item) != {"nodeId", "field"} or not isinstance(item["nodeId"], str)
                    or type(item["field"]) is not str
                    or item["field"] not in {"offload_mode", "auto_offload", "weight_loading_mode"} for item in group)
                for group in groups) or sum(map(len, groups)) > 4096:
                raise self._auto_resource_contract_error("The workflow Auto shared-control groups are malformed.")

        for key in (
            "source",
            "device",
            "modelType",
            "mode",
            "modelRepo",
            "modelName",
            "resolvedModelRepo",
            "resolvedArtifact",
            "loaderModule",
            "loaderAction",
            "executionPath",
            "pipelineClass",
            "dtype",
            "resourceMode",
            "resolvedResourceMode",
            "quantizationMode",
            "offloadMode",
            "offloadDiskPath",
            "cudaBudgetPolicy",
            "compatibilityStatus",
            "autoResourceProofStatus",
            "autoResourceCandidateId",
            "clientRunId",
            "runInputHash",
            "workflowTabId",
            "nodeId",
        ):
            if key in hints and hints[key] is not None and not isinstance(hints[key], str):
                raw_value = hints[key]
                if (
                    not isinstance(raw_value, (bool, int, float))
                    or isinstance(raw_value, float) and not math.isfinite(raw_value)
                ):
                    raise self._auto_resource_contract_error(
                        "Runtime hint identity has an invalid primitive shape. Refresh the workflow before running it.",
                        code="auto_resource_candidate_mismatch",
                    )
                hints[key] = str(raw_value)
            if key in hints and isinstance(hints[key], str) and len(hints[key]) > 512:
                raise self._auto_resource_contract_error(
                    "Auto runtime identity exceeds the supported execution contract. "
                    "Refresh Auto before running this workflow.",
                    code="auto_resource_candidate_mismatch",
                )

        enum_fields = {
            "deviceMap": RUNTIME_DEVICE_MAPS,
            "attentionBackend": RUNTIME_ATTENTION_BACKENDS,
            "denoiserCache": RUNTIME_DENOISER_CACHE_MODES,
        }
        for key, admitted_values in enum_fields.items():
            if key not in hints or hints[key] is None:
                hints.pop(key, None)
                continue
            if not isinstance(hints[key], str) or hints[key] not in admitted_values:
                raise self._auto_resource_contract_error(
                    "Runtime hint execution selector is unsupported. Refresh the workflow before running it.",
                    code="auto_resource_candidate_mismatch",
                )

        for key in (
            "autoOffload",
            "enforceCudaBudget",
            "regionalCompile",
            "channelsLast",
            "layerwiseCasting",
        ):
            if key not in hints or hints[key] is None:
                hints.pop(key, None)
                continue
            if not isinstance(hints[key], bool):
                raise self._auto_resource_contract_error(
                    "Runtime hint flag has an invalid primitive shape. Refresh the workflow before running it.",
                    code="auto_resource_candidate_mismatch",
                )

        workflow_canvas_epoch = hints.get("workflowCanvasEpoch")
        if workflow_canvas_epoch is not None and (
            isinstance(workflow_canvas_epoch, bool)
            or not isinstance(workflow_canvas_epoch, int)
            or workflow_canvas_epoch < 0
            or workflow_canvas_epoch > 9_007_199_254_740_991
        ):
            hints.pop("workflowCanvasEpoch", None)

        workflow_form_epoch = hints.get("workflowFormEpoch")
        if workflow_form_epoch is not None and (
            isinstance(workflow_form_epoch, bool)
            or not isinstance(workflow_form_epoch, int)
            or workflow_form_epoch < 0
            or workflow_form_epoch > 9_007_199_254_740_991
        ):
            hints.pop("workflowFormEpoch", None)

        known_offload_modes = {
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_SEQUENTIAL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        }
        for key in ("quantizedComponents", "supportedOffloadModes", "resourceRetryModes"):
            if key in hints and hints[key] is not None:
                if isinstance(hints[key], list):
                    if len(hints[key]) > 32:
                        raise self._auto_resource_contract_error(
                            "Runtime hint list exceeds the supported execution contract. Refresh the workflow before running it.",
                            code="auto_resource_candidate_mismatch",
                        )
                    normalized = [
                        item
                        for item in hints[key]
                        if isinstance(item, str) and len(item) <= 128
                    ]
                    if key != "quantizedComponents":
                        normalized = [item for item in normalized if item in known_offload_modes]
                    hints[key] = normalized
                else:
                    hints.pop(key, None)

        if "controlledGraphContracts" in hints:
            contracts = hints["controlledGraphContracts"]
            if (
                not isinstance(contracts, list)
                or len(contracts) > 16
                or len(set(contracts)) != len(contracts)
                or any(
                    not isinstance(item, str)
                    or re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}", item) is None
                    for item in contracts
                )
            ):
                raise self._auto_resource_contract_error(
                    "Controlled graph contract receipt is malformed. Rebuild the managed graph.",
                    code="studio_execution_spec_mismatch",
                )
            hints["controlledGraphContracts"] = list(contracts)

        if "modelDependencies" in hints and hints["modelDependencies"] is not None:
            dependencies = self._model_dependencies_signature(hints["modelDependencies"])
            if dependencies is None:
                raise self._auto_resource_contract_error(
                    "Model dependency receipt is malformed. Refresh Auto before running this workflow.",
                    code="auto_resource_candidate_mismatch",
                )
            hints["modelDependencies"] = dependencies

        if (
            "resourcePlan" in hints
            and hints["resourcePlan"] is not None
            and not isinstance(hints["resourcePlan"], dict)
        ):
            hints.pop("resourcePlan", None)
        elif isinstance(hints.get("resourcePlan"), dict):
            hints["resourcePlan"] = self._project_bounded_runtime_container(
                hints["resourcePlan"],
                expected_type=dict,
                max_depth=8,
                max_entries=4096,
                max_items=64,
                max_keys=128,
                max_string_chars=4096,
                max_total_chars=65536,
                max_serialized_chars=65536,
            )
            # Active retry state is produced only by this worker after a
            # failed attempt; submitted copies are not execution authority.
            hints["resourcePlan"].pop("activeRetryPlan", None)

        if "studioExecutionSpec" in hints:
            receipt = hints["studioExecutionSpec"]
            if not isinstance(receipt, dict):
                raise self._auto_resource_contract_error(
                    "Studio execution specification receipt is malformed. Rebuild the managed graph.",
                    code="studio_execution_spec_mismatch",
                )
            allowed_receipt_keys = {"schemaVersion", "id", "contentHash", "nodes"}
            if set(receipt) != allowed_receipt_keys or not isinstance(receipt.get("nodes"), dict):
                raise self._auto_resource_contract_error(
                    "Studio execution specification receipt is malformed. Rebuild the managed graph.",
                    code="studio_execution_spec_mismatch",
                )
            nodes = receipt["nodes"]
            if (
                receipt.get("schemaVersion") != 1
                or not isinstance(receipt.get("id"), str)
                or len(receipt["id"]) > 128
                or not isinstance(receipt.get("contentHash"), str)
                or re.fullmatch(r"studio-spec-v1-[0-9a-f]{8}", receipt["contentHash"]) is None
                or len(nodes) > 32
                or any(
                    not isinstance(role, str)
                    or not role
                    or len(role) > 64
                    or not isinstance(node_id, str)
                    or not node_id
                    or len(node_id) > 128
                    for role, node_id in nodes.items()
                )
            ):
                raise self._auto_resource_contract_error(
                    "Studio execution specification receipt is invalid. Rebuild the managed graph.",
                    code="studio_execution_spec_mismatch",
                )
            hints["studioExecutionSpec"] = {
                key: deepcopy(receipt[key]) for key in ("schemaVersion", "id", "contentHash", "nodes")
            }
            specification = studio_execution_spec_for_pair(
                str(hints.get("modelType") or ""),
                str(hints.get("mode") or ""),
                content_hash=receipt["contentHash"],
            )
            if (
                specification is None
                or receipt["id"] != specification["id"]
                or receipt["contentHash"] != specification["contentHash"]
                or set(nodes) != {role[0] for role in specification["roles"]}
            ):
                raise self._auto_resource_contract_error(
                    "Studio execution specification receipt does not match this workflow. Rebuild the managed graph.",
                    code="studio_execution_spec_mismatch",
                )

        if (
            "autoResourcePlan" in hints
            and hints["autoResourcePlan"] is not None
            and not isinstance(hints["autoResourcePlan"], dict)
        ):
            hints.pop("autoResourcePlan", None)
        elif isinstance(hints.get("autoResourcePlan"), dict):
            hints["autoResourcePlan"] = self._project_bounded_auto_mapping(hints["autoResourcePlan"])

        if (
            "autoResourceCandidates" in hints
            and hints["autoResourceCandidates"] is not None
            and not isinstance(hints["autoResourceCandidates"], list)
        ):
            hints.pop("autoResourceCandidates", None)
        elif isinstance(hints.get("autoResourceCandidates"), list):
            if len(hints["autoResourceCandidates"]) > 64:
                raise self._auto_resource_contract_error(
                    "Auto candidate list exceeds the supported execution contract. Refresh Auto before running this workflow.",
                    code="auto_resource_candidate_mismatch",
                )
            if any(not isinstance(candidate, dict) for candidate in hints["autoResourceCandidates"]):
                raise self._auto_resource_contract_error(
                    "Auto candidate list is malformed. Refresh Auto before running this workflow.",
                    code="auto_resource_candidate_mismatch",
                )
            hints["autoResourceCandidates"] = [
                self._project_bounded_auto_mapping(candidate)
                for candidate in hints["autoResourceCandidates"]
                if isinstance(candidate, dict)
            ]
            if len(json.dumps(hints["autoResourceCandidates"], ensure_ascii=False)) > 1_048_576:
                raise self._auto_resource_contract_error(
                    "Auto candidate list exceeds the supported execution contract. Refresh Auto before running this workflow.",
                    code="auto_resource_candidate_mismatch",
                )

        # Retry state is derived by the worker. Submitted copies must never
        # influence a new run or survive into queue/completion payloads.
        for key in (
            "resourceRetryAttempt",
            "resourceRetryHistory",
            "resourceRetryLastError",
            "resourceRetryLastCode",
        ):
            hints.pop(key, None)

        if "resourceRetryPlans" in hints and hints["resourceRetryPlans"] is not None:
            if isinstance(hints["resourceRetryPlans"], list):
                if len(hints["resourceRetryPlans"]) > 32:
                    raise self._auto_resource_contract_error(
                        "Auto retry list exceeds the supported execution contract. Refresh Auto before running this workflow.",
                        code="auto_resource_candidate_mismatch",
                    )
                if any(not isinstance(item, dict) for item in hints["resourceRetryPlans"]):
                    raise self._auto_resource_contract_error(
                        "Auto retry list is malformed. Refresh Auto before running this workflow.",
                        code="auto_resource_candidate_mismatch",
                    )
                plans = []
                for item in hints["resourceRetryPlans"]:
                    if isinstance(item, dict):
                        plans.append(self._project_bounded_auto_mapping(item, retry=True))
                hints["resourceRetryPlans"] = plans
            else:
                hints.pop("resourceRetryPlans", None)

        if (
            "compatibilityProbe" in hints
            and hints["compatibilityProbe"] is not None
            and not isinstance(hints["compatibilityProbe"], dict)
        ):
            hints.pop("compatibilityProbe", None)
        elif isinstance(hints.get("compatibilityProbe"), dict):
            hints["compatibilityProbe"] = self._project_bounded_runtime_container(
                hints["compatibilityProbe"],
                expected_type=dict,
                max_depth=8,
                max_entries=4096,
                max_items=256,
                max_keys=256,
                max_string_chars=4096,
                max_total_chars=262144,
                max_serialized_chars=262144,
            )

        for key in (
            "cudaIndex",
            "cudaMemoryFreeBytes",
            "cudaMemoryTotalBytes",
            "requestedCudaReserveBytes",
            "requestedCudaBudgetBytes",
            "resourceRetryAttempt",
            "maxRuntimeSeconds",
        ):
            if key in hints and hints[key] is not None:
                try:
                    hints[key] = int(hints[key])
                except (TypeError, ValueError):
                    hints.pop(key, None)
        if "workflowTitle" in hints:
            workflow_title = hints["workflowTitle"]
            if workflow_title is None:
                hints.pop("workflowTitle", None)
            elif not isinstance(workflow_title, (str, bool, int, float)) or (
                isinstance(workflow_title, float) and not math.isfinite(workflow_title)
            ):
                raise self._auto_resource_contract_error(
                    "Workflow title has an invalid primitive shape. Refresh the workflow before running it.",
                    code="auto_resource_candidate_mismatch",
                )
            else:
                hints["workflowTitle"] = str(workflow_title).strip()[:256]
                if not hints["workflowTitle"]:
                    hints.pop("workflowTitle", None)
        if "workflowSnapshot" in hints:
            workflow_snapshot = hints["workflowSnapshot"]
            if isinstance(workflow_snapshot, dict):
                hints["workflowSnapshot"] = self._project_bounded_runtime_container(
                    workflow_snapshot,
                    expected_type=dict,
                    max_depth=32,
                    max_entries=200000,
                    max_items=20000,
                    max_keys=20000,
                    max_string_chars=1_048_576,
                    max_total_chars=8_388_608,
                    max_serialized_chars=8_388_608,
                )
            else:
                hints.pop("workflowSnapshot", None)
        if "autoFieldOverrides" in hints:
            overrides = hints["autoFieldOverrides"]
            if isinstance(overrides, list):
                if len(overrides) > 256:
                    raise self._auto_resource_contract_error(
                        "Auto field override list exceeds the supported execution contract. Refresh the workflow before running it.",
                        code="auto_resource_candidate_mismatch",
                    )
                projected_overrides = []
                for item in overrides:
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item.get("nodeId"), str)
                        or not isinstance(item.get("fieldKey"), str)
                        or len(item["nodeId"]) > 512
                        or len(item["fieldKey"]) > 512
                    ):
                        raise self._auto_resource_contract_error(
                            "Auto field override identity is malformed. Refresh the workflow before running it.",
                            code="auto_resource_candidate_mismatch",
                        )
                    projected_overrides.append(
                        self._project_bounded_runtime_container(
                            {
                                key: item[key]
                                for key in ("schemaVersion", "nodeId", "fieldKey", "formKey", "value", "updatedAt")
                                if key in item
                            },
                            expected_type=dict,
                            max_depth=8,
                            max_entries=4096,
                            max_items=64,
                            max_keys=16,
                            max_string_chars=4096,
                            max_total_chars=65536,
                            max_serialized_chars=65536,
                        )
                    )
                if len(json.dumps(projected_overrides, ensure_ascii=False)) > 1_048_576:
                    raise self._auto_resource_contract_error(
                        "Auto field override data exceeds the supported execution contract. Refresh the workflow before running it.",
                        code="auto_resource_candidate_mismatch",
                    )
                hints["autoFieldOverrides"] = projected_overrides
            else:
                hints.pop("autoFieldOverrides", None)
        if "optimizationQualificationForm" in hints:
            form = hints["optimizationQualificationForm"]
            if isinstance(form, dict):
                hints["optimizationQualificationForm"] = self._project_bounded_runtime_container(
                    form,
                    expected_type=dict,
                    max_depth=12,
                    max_entries=16384,
                    max_items=512,
                    max_keys=512,
                    max_string_chars=65536,
                    max_total_chars=524288,
                    max_serialized_chars=524288,
                )
            else:
                hints.pop("optimizationQualificationForm", None)
        if "maxRuntimeSeconds" in hints:
            # Quality-first local video models can legitimately need more than
            # six hours at their upstream-recommended step count. Keep a hard
            # safety ceiling, but do not force users to reduce sampling quality
            # merely to fit the old gallery-oriented limit.
            hints["maxRuntimeSeconds"] = max(60, min(43200, hints["maxRuntimeSeconds"]))

        if hints.get("cudaBudgetPolicy") not in (None, "advisory", "enforced"):
            hints.pop("cudaBudgetPolicy", None)

        if isinstance(hints.get("resourceRetryPlans"), list):
            canonical_plans = self._coerce_retry_plan_list(hints)
            hints["resourceRetryPlans"] = [
                self._sanitize_retry_plan_for_hints(plan)
                for plan in canonical_plans
            ]

        return hints

    def _cuda_index_from_runtime_hints(self, hints):
        if not hints:
            return None
        if isinstance(hints.get("cudaIndex"), int):
            return hints.get("cudaIndex")

        device = str(hints.get("device") or "").strip().lower()
        match = re.match(r"^cuda(?::(\d+))?$", device)
        if not match:
            return None
        return int(match.group(1) or 0)

    def _apply_cuda_runtime_budget(self, runtime_hints):
        result = {
            "applied": False,
            "reason": "No CUDA runtime hints were provided.",
        }
        cuda_index = self._cuda_index_from_runtime_hints(runtime_hints)
        if cuda_index is None:
            if runtime_hints:
                result["reason"] = "Runtime hints did not target a CUDA device."
            return result

        try:
            torch = import_module("torch")
        except Exception as e:
            return {
                **result,
                "reason": f"torch import failed: {e}",
                "cuda_index": cuda_index,
            }

        if not torch.cuda.is_available():
            return {
                **result,
                "reason": "CUDA is not available in this backend process.",
                "cuda_index": cuda_index,
            }

        device_count = int(torch.cuda.device_count())
        if cuda_index < 0 or cuda_index >= device_count:
            return {
                **result,
                "reason": f"CUDA device {cuda_index} is not available.",
                "cuda_index": cuda_index,
                "device_count": device_count,
            }

        enforce_budget = (runtime_hints or {}).get("enforceCudaBudget") is True or (runtime_hints or {}).get(
            "cudaBudgetPolicy"
        ) == "enforced"
        if not enforce_budget:
            try:
                torch.cuda.set_per_process_memory_fraction(1.0, cuda_index)
                reset_reason = "CUDA budget is advisory; reset PyTorch process memory fraction to full device."
            except Exception as e:
                reset_reason = f"CUDA budget is advisory; could not reset PyTorch process memory fraction: {e}"
            return {
                **result,
                "reason": reset_reason,
                "cuda_index": cuda_index,
                "cuda_budget_policy": "advisory",
                "fraction": 1.0,
                "model_repo": runtime_hints.get("modelRepo") if runtime_hints else None,
                "model_name": runtime_hints.get("modelName") if runtime_hints else None,
                "execution_path": runtime_hints.get("executionPath") if runtime_hints else None,
                "offload_mode": runtime_hints.get("offloadMode") if runtime_hints else None,
            }

        try:
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(cuda_index)
            except TypeError:
                with torch.cuda.device(cuda_index):
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_bytes = int(free_bytes)
            total_bytes = int(total_bytes)
        except Exception as e:
            return {
                **result,
                "reason": f"CUDA memory info unavailable: {e}",
                "cuda_index": cuda_index,
            }

        gib = 1024**3
        requested_reserve = runtime_hints.get("requestedCudaReserveBytes") if runtime_hints else None
        reserve_bytes = (
            requested_reserve
            if isinstance(requested_reserve, int) and requested_reserve > 0
            else max(gib, int(total_bytes * 0.1))
        )
        reserve_bytes = min(reserve_bytes, max(total_bytes - 1, 0))

        free_budget = max(0, free_bytes - reserve_bytes)
        total_budget = max(0, total_bytes - reserve_bytes)
        requested_budget = runtime_hints.get("requestedCudaBudgetBytes") if runtime_hints else None
        budget_candidates = [free_budget, total_budget]
        if isinstance(requested_budget, int) and requested_budget > 0:
            budget_candidates.append(requested_budget)
        applied_budget = (
            min(candidate for candidate in budget_candidates if candidate > 0)
            if any(candidate > 0 for candidate in budget_candidates)
            else 0
        )

        if applied_budget <= 0:
            return {
                **result,
                "reason": "No CUDA budget remained after reserve calculation.",
                "cuda_index": cuda_index,
                "free_bytes": free_bytes,
                "total_bytes": total_bytes,
                "reserve_bytes": reserve_bytes,
            }

        fraction = max(0.05, min(1.0, applied_budget / total_bytes))
        try:
            torch.cuda.set_per_process_memory_fraction(fraction, cuda_index)
        except Exception as e:
            return {
                **result,
                "reason": f"Could not apply CUDA memory fraction: {e}",
                "cuda_index": cuda_index,
                "free_bytes": free_bytes,
                "total_bytes": total_bytes,
                "reserve_bytes": reserve_bytes,
                "applied_budget_bytes": applied_budget,
                "fraction": fraction,
            }

        return {
            "applied": True,
            "reason": "Applied CUDA memory fraction from runtime hints.",
            "cuda_index": cuda_index,
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
            "reserve_bytes": reserve_bytes,
            "applied_budget_bytes": applied_budget,
            "fraction": fraction,
            "model_repo": runtime_hints.get("modelRepo") if runtime_hints else None,
            "model_name": runtime_hints.get("modelName") if runtime_hints else None,
            "dtype": runtime_hints.get("dtype") if runtime_hints else None,
            "quantization_mode": runtime_hints.get("quantizationMode") if runtime_hints else None,
            "auto_offload": runtime_hints.get("autoOffload") if runtime_hints else None,
            "offload_mode": runtime_hints.get("offloadMode") if runtime_hints else None,
        }

    def _resource_retry_modes(self, runtime_hints):
        if not runtime_hints:
            return []
        allowed = [
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_SEQUENTIAL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ]
        if runtime_hints.get("resourceMode") == "auto":
            selected = runtime_hints.get("autoResourcePlan")
            target = selected if isinstance(selected, dict) else runtime_hints
            profile = self._resource_plan_execution_profile(target, runtime_hints=runtime_hints)
            modes = list(profile.retry_offload_modes)
        else:
            requested = runtime_hints.get("resourceRetryModes")
            modes = requested if isinstance(requested, list) else allowed
        modes = [mode for mode in modes if mode in allowed]
        current_mode = runtime_hints.get("offloadMode")
        if current_mode in allowed:
            current_index = allowed.index(current_mode)
            return [mode for mode in modes if allowed.index(mode) > current_index]
        return modes

    def _coerce_retry_plan_list(self, runtime_hints):
        if not runtime_hints:
            return []

        raw_plans = runtime_hints.get("resourceRetryPlans")
        if isinstance(raw_plans, list):
            plans = []
            for index, raw_plan in enumerate(raw_plans):
                if not isinstance(raw_plan, dict):
                    continue
                if runtime_hints.get("resourceMode") == "auto":
                    plan = self._canonical_auto_retry_plan(runtime_hints, raw_plan, index=index)
                else:
                    plan = deepcopy(raw_plan)
                    plan["index"] = index
                    plan["reason"] = f"retry_plan_{index + 1}"
                    plan.pop("candidateId", None)
                    plan.pop("id", None)
                    self._normalize_retry_plan_triggers(plan)
                    profile = self._resource_plan_execution_profile(plan, runtime_hints=runtime_hints)
                    self._assert_resource_plan_values_supported(plan, profile)
                plans.append(plan)
            return plans

        selected = runtime_hints.get("autoResourcePlan")
        target_source = selected if isinstance(selected, dict) else runtime_hints
        target = {
            key: target_source.get(key)
            for key in (
                "modelType",
                "mode",
                "loaderModule",
                "loaderAction",
                "executionPath",
                "pipelineClass",
            )
        }
        target.update(
            (key, target_source[key])
            for key in ("autoResourceSchemaVersion", "executionProfileId")
            if key in target_source
        )
        if not all(isinstance(target[key], str) and target[key] for key in (
            "modelType",
            "mode",
            "loaderModule",
            "loaderAction",
            "executionPath",
            "pipelineClass",
        )):
            return []
        return [
            {
                "index": index,
                "reason": f"{mode}_after_oom",
                "candidateId": target_source.get("id"),
                **target,
                "offloadMode": mode,
                "onCategories": ["oom"],
            }
            for index, mode in enumerate(self._resource_retry_modes(runtime_hints))
        ]

    @staticmethod
    def _auto_resource_contract_error(message, *, code="auto_resource_target_mismatch"):
        error = RuntimeError(message)
        setattr(error, "modiff_error_code", code)
        setattr(error, "modiff_category", "auto_resource")
        setattr(
            error,
            "modiff_recovery_hint",
            "Refresh Auto so every plan is resolved from the current exact candidate and loader contract.",
        )
        setattr(error, "modiff_auto_resource_status", "expert_only")
        return error

    @staticmethod
    def _controlled_artifact_contract_error():
        error = RuntimeError(
            "A controlled workflow artifact does not match its exact executable receipt. "
            "Repair or rebuild the workflow before running it."
        )
        setattr(error, "modiff_error_code", "controlled_artifact_mismatch")
        setattr(error, "modiff_category", "model")
        setattr(
            error,
            "modiff_recovery_hint",
            "Repair the pinned artifact in Model Manager or rebuild the controlled workflow block.",
        )
        return error

    def _bind_controlled_artifact_receipts(self, graph, runtime_hints):
        if not isinstance(runtime_hints, dict):
            return []
        try:
            selected = runtime_hints.get("autoResourcePlan")
            receipts = controlled_artifact_receipts_from_graph(
                graph,
                primary_candidate=selected if isinstance(selected, dict) else None,
            )
        except Exception as exc:
            raise self._controlled_artifact_contract_error() from exc
        runtime_hints["controlledArtifacts"] = deepcopy(receipts)
        if runtime_hints.get("resourceMode") == "auto":
            if isinstance(selected, dict):
                selected["controlledArtifacts"] = deepcopy(receipts)
            candidates = runtime_hints.get("autoResourceCandidates")
            if isinstance(candidates, list):
                for candidate in candidates:
                    if isinstance(candidate, dict):
                        candidate["controlledArtifacts"] = deepcopy(receipts)
            if receipts:
                runtime_fingerprint = self._runtime_fingerprint()
                auto_history = read_auto_resource_history(self.data_dir)
                candidates_to_check = [selected] if isinstance(selected, dict) else []
                candidates_to_check.extend(
                    candidate
                    for candidate in (candidates if isinstance(candidates, list) else [])
                    if isinstance(candidate, dict)
                )
                for candidate in candidates_to_check:
                    proof = candidate.get("proof")
                    if not isinstance(proof, dict) or proof.get("status") != "live_proven":
                        continue
                    exact_history = matching_auto_resource_success_history(
                        self.data_dir,
                        candidate=candidate,
                        runtime_fingerprint=runtime_fingerprint,
                        history=auto_history,
                    )
                    if exact_history is None:
                        candidate["proof"] = {
                            **proof,
                            "status": "skipped",
                            "source": "controlled_artifact_history_required",
                            "message": (
                                "Earlier base-only Auto evidence does not qualify this exact controlled artifact set."
                            ),
                        }
                        candidate["successHistory"] = None
                    else:
                        candidate["successHistory"] = exact_history
        return receipts

    @staticmethod
    def _normalize_retry_plan_triggers(plan):
        # These are the stable resource-pressure classifications for which a
        # loader recipe change can be corrective. Keep this narrower than the
        # full runtime classifier while preserving the existing Qwen kernel
        # fallback contract.
        allowed_categories = {"oom", "cuda_kernel"}
        allowed_error_codes = {"cuda_oom", "cuda_kernel_unsupported"}
        if "onCategories" in plan:
            plan["onCategories"] = [
                value
                for value in plan.get("onCategories") or []
                if isinstance(value, str) and value in allowed_categories
            ]
        if "onErrorCodes" in plan:
            plan["onErrorCodes"] = [
                value
                for value in plan.get("onErrorCodes") or []
                if isinstance(value, str) and value in allowed_error_codes
            ]

    @staticmethod
    def _auto_candidate_execution_fields():
        return (
            "autoResourceSchemaVersion",
            "executionProfileId",
            "modelType",
            "mode",
            "loaderModule",
            "loaderAction",
            "executionPath",
            "pipelineClass",
            "artifact",
            "baseArtifact",
            "modelRepo",
            "resolvedArtifact",
            "artifactRevision",
            "artifactResolution",
            "dtype",
            "quantizationMode",
            "loadedQuantization",
            "quantizedComponents",
            "bnb4ComputeDtype",
            "offloadMode",
            "autoOffload",
            "deviceMap",
            "generation",
            "attentionBackend",
            "regionalCompile",
            "denoiserCache",
            "channelsLast",
            "layerwiseCasting",
            "modelDependencies",
            "optionalRuntimeProfileIds",
            "optionalRuntimeRequirement",
            "studioExecutionSpecContract",
            "proof",
            "readiness",
            "canAutoRun",
            "exactPairDeclared",
            "profileArtifactCompatible",
            "requiresConfirmation",
            "artifactTrust",
            "knownBadReasons",
            "requirementsMissing",
            "requirements",
        )

    def _runtime_auto_candidate(self, runtime_hints, candidate_id):
        candidates = runtime_hints.get("autoResourceCandidates") if isinstance(runtime_hints, dict) else None
        if (
            not isinstance(candidate_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", candidate_id) is None
            or not isinstance(candidates, list)
        ):
            raise self._auto_resource_contract_error(
                "Auto candidate binding is missing. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        matches = [
            candidate
            for candidate in candidates
            if isinstance(candidate, dict) and candidate.get("id") == candidate_id
        ]
        if len(matches) != 1:
            raise self._auto_resource_contract_error(
                "Auto candidate binding is stale or ambiguous. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        return matches[0]

    def _assert_same_auto_candidate_recipe(self, plan, candidate):
        if not isinstance(plan, dict) or not isinstance(candidate, dict):
            raise self._auto_resource_contract_error(
                "Auto candidate recipe is unavailable. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        mismatches = [
            key
            for key in self._auto_candidate_execution_fields()
            if plan.get(key) != candidate.get(key)
        ]
        if plan.get("controlledArtifacts") != candidate.get("controlledArtifacts"):
            mismatches.append("controlledArtifacts")
        if mismatches:
            raise self._auto_resource_contract_error(
                "Auto candidate recipe does not match the current candidate list. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )

    @staticmethod
    def _resource_plan_artifact(plan):
        if not isinstance(plan, dict):
            return None
        resolution = plan.get("artifactResolution")
        resolved = resolution.get("resolved") if isinstance(resolution, dict) else None
        values = [
            plan.get("modelRepo"),
            plan.get("resolvedArtifact"),
            plan.get("artifact"),
            resolved.get("repo") if isinstance(resolved, dict) else None,
        ]
        repos = [value for value in values if isinstance(value, str) and value]
        if not repos:
            return None
        if any(repo != repos[0] for repo in repos[1:]):
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains inconsistent artifact identities. Refresh Auto before running this workflow."
            )
        return repos[0]

    @staticmethod
    def _assert_resource_plan_artifact_compatible(plan, profile):
        repo = WebServer._resource_plan_artifact(plan)
        if repo is None:
            return
        compatible = {
            item
            for item in (profile.default_repo, profile.fallback_repo, *profile.compatible_repos)
            if isinstance(item, str) and item
        }
        if repo not in compatible:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan artifact is not admitted by its exact execution profile. "
                "Refresh Auto before running this workflow."
            )

    @staticmethod
    def _assert_resource_plan_values_supported(plan, profile):
        offload_mode = plan.get("offloadMode")
        if offload_mode is not None and offload_mode not in profile.supported_offload_modes:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains an unsupported offload mode. Refresh Auto before running this workflow."
            )
        dtype = plan.get("dtype")
        if dtype is not None and dtype not in {"float32", "float16", "bfloat16"}:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains an unsupported dtype. Refresh Auto before running this workflow."
            )
        compute_dtype = plan.get("bnb4ComputeDtype")
        if compute_dtype is not None and compute_dtype not in {"float32", "float16", "bfloat16"}:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains an unsupported compute dtype. Refresh Auto before running this workflow."
            )
        quantization_mode = plan.get("quantizationMode")
        if quantization_mode is not None and quantization_mode not in {
            "none",
            "bnb_4bit",
            "bnb_8bit",
            "quanto_float8",
            "quanto_int8",
            "torchao_float8",
            "torchao_int8_weight_only",
        }:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains an unsupported quantization mode. Refresh Auto before running this workflow."
            )
        device_map = plan.get("deviceMap")
        if device_map is not None and device_map not in RUNTIME_DEVICE_MAPS:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains an unsupported device map. Refresh Auto before running this workflow."
            )
        attention_backend = plan.get("attentionBackend")
        if attention_backend is not None and attention_backend not in RUNTIME_ATTENTION_BACKENDS:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains an unsupported attention backend. Refresh Auto before running this workflow."
            )
        denoiser_cache = plan.get("denoiserCache")
        if denoiser_cache is not None and denoiser_cache not in RUNTIME_DENOISER_CACHE_MODES:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan contains an unsupported denoiser cache. Refresh Auto before running this workflow."
            )
        for key in ("autoOffload", "regionalCompile", "channelsLast", "layerwiseCasting"):
            if key in plan and plan.get(key) is not None and not isinstance(plan.get(key), bool):
                raise WebServer._auto_resource_contract_error(
                    "Auto resource plan contains an invalid runtime flag. Refresh Auto before running this workflow."
                )
        components = plan.get("quantizedComponents")
        if components is not None:
            admitted = set(profile.quantizable_components)
            if (
                not isinstance(components, list)
                or any(not isinstance(item, str) or item not in admitted for item in components)
            ):
                raise WebServer._auto_resource_contract_error(
                    "Auto resource plan contains unsupported quantized components. "
                    "Refresh Auto before running this workflow."
                )

    def _canonical_auto_retry_plan(self, runtime_hints, raw_plan, *, index):
        candidate_id = raw_plan.get("candidateId") if isinstance(raw_plan, dict) else None
        candidate = self._runtime_auto_candidate(runtime_hints, candidate_id)
        retry_identity_fields = (
            "modelType",
            "mode",
            "loaderModule",
            "loaderAction",
            "executionPath",
            "pipelineClass",
        )
        if any(raw_plan.get(key) != candidate.get(key) for key in retry_identity_fields):
            raise self._auto_resource_contract_error(
                "Auto retry identity does not match its current candidate. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        if any(
            key in raw_plan and raw_plan.get(key) != candidate.get(key)
            for key in self._auto_candidate_execution_fields()
            if key not in retry_identity_fields
        ):
            raise self._auto_resource_contract_error(
                "Auto retry recipe does not match its current candidate. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        selected = runtime_hints.get("autoResourcePlan")
        selected_id = selected.get("id") if isinstance(selected, dict) else None
        selected_candidate = self._runtime_auto_candidate(runtime_hints, selected_id)
        self._assert_same_auto_candidate_recipe(selected, selected_candidate)

        selected_profile = self._resource_plan_execution_profile(selected, runtime_hints=runtime_hints)
        retry_profile = self._resource_plan_execution_profile(candidate, runtime_hints=runtime_hints)
        if retry_profile.id != selected_profile.id:
            raise self._auto_resource_contract_error(
                "Auto retry candidate does not belong to the selected execution profile. "
                "Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        if not self._auto_resource_candidate_is_proven(candidate):
            raise self._auto_resource_contract_error(
                "Auto retry candidate is not runnable. Refresh Auto before running this workflow.",
                code="auto_resource_candidate_mismatch",
            )
        self._assert_resource_plan_artifact_compatible(candidate, retry_profile)
        self._assert_resource_plan_values_supported(candidate, retry_profile)

        plan = deepcopy(candidate)
        plan["candidateId"] = candidate_id
        plan["index"] = index
        plan["reason"] = f"candidate_retry_{index + 1}"
        for key in ("onCategories", "onErrorCodes"):
            values = raw_plan.get(key)
            if isinstance(values, list):
                plan[key] = list(values)
        self._normalize_retry_plan_triggers(plan)
        return plan

    def _set_param_value_if_present(self, node, key, value):
        params = node.get("params") if isinstance(node, dict) else None
        if not isinstance(params, dict) or key not in params or not isinstance(params[key], dict):
            return False
        current = params[key].get("value", params[key].get("default"))
        try:
            if bool(current == value):
                return False
        except (TypeError, ValueError):
            # Retry-controlled parameters are expected to be JSON-like. An
            # exotic value must remain replaceable without pulling tensor
            # comparison into the server planner.
            pass
        params[key]["value"] = deepcopy(value)
        return True

    def _set_model_repo_if_present(self, node, key, repo):
        params = node.get("params") if isinstance(node, dict) else None
        if not repo or not isinstance(params, dict) or key not in params or not isinstance(params[key], dict):
            return False
        current = params[key].get("value")
        current_repo = current.get("value") if isinstance(current, dict) else current
        current_source = current.get("source") if isinstance(current, dict) else "hub"
        if current_repo == repo and current_source == "hub":
            return False
        if isinstance(current, dict):
            params[key]["value"] = {**current, "source": "hub", "value": repo}
        else:
            params[key]["value"] = {"source": "hub", "value": repo}
        return True

    @staticmethod
    def _auto_resource_artifact_revision(plan, repo):
        """Resolve the exact Hub commit owned by one Auto artifact."""

        if not isinstance(plan, dict) or not isinstance(repo, str) or not repo:
            raise WebServer._auto_resource_contract_error(
                "Auto repository mutation requires a reviewed artifact identity."
            )
        resolution = plan.get("artifactResolution")
        resolved = resolution.get("resolved") if isinstance(resolution, dict) else None
        declared = plan.get("artifactRevision")
        if declared in (None, "") and isinstance(resolved, dict):
            declared = resolved.get("revision")
        if declared not in (None, ""):
            if (
                not isinstance(declared, str)
                or declared != declared.strip()
                or declared != declared.lower()
                or not IMMUTABLE_HUB_REVISION.fullmatch(declared)
            ):
                raise WebServer._auto_resource_contract_error(
                    "Auto artifact requires an exact lowercase 40-character commit revision."
                )
        else:
            declared = None

        reviewed = catalog_revision(repo)
        if reviewed is not None and declared is not None and declared != reviewed:
            raise WebServer._auto_resource_contract_error(
                "Auto artifact revision does not match the reviewed catalog commit."
            )
        revision = reviewed or declared
        if revision is None:
            raise WebServer._auto_resource_contract_error(
                "Auto artifact has no immutable reviewed revision."
            )
        return revision

    def _set_model_repo_and_revision_if_present(
        self,
        node,
        key,
        repo,
        revision,
        *,
        node_id,
        pinned_fields,
        dry_run=False,
    ):
        """Mutate a generic loader's Hub repository and commit as one identity."""

        params = node.get("params") if isinstance(node, dict) else None
        field = params.get(key) if isinstance(params, dict) else None
        if not repo or not isinstance(field, dict):
            return False
        node_key = str(node_id)
        if (node_key, key) in pinned_fields:
            # A pinned repository selection owns its existing revision too.
            return False

        current = field.get("value", field.get("default"))
        current_repo = current.get("value") if isinstance(current, dict) else current
        current_source = current.get("source") if isinstance(current, dict) else "hub"
        repository_changes = current_repo != repo or current_source != "hub"
        revision_field = params.get("revision") if isinstance(params, dict) else None
        if not isinstance(revision_field, dict):
            if repository_changes:
                raise self._auto_resource_contract_error(
                    "Auto cannot change a loader repository without a revision field on the same loader."
                )
            return False

        revision_is_pinned = (node_key, "revision") in pinned_fields
        current_revision = revision_field.get("value", revision_field.get("default"))
        if revision_is_pinned and repository_changes and current_revision != revision:
            raise self._auto_resource_contract_error(
                "Auto cannot change a loader repository while its revision override is pinned to a different commit. "
                "Unpin both fields or switch to Expert."
            )

        revision_changes = not revision_is_pinned and current_revision != revision
        if dry_run:
            return repository_changes or revision_changes
        changed = self._set_model_repo_if_present(node, key, repo)
        if revision_changes:
            revision_field["value"] = revision
            changed = True
        return changed

    @staticmethod
    def _resource_plan_execution_profile(plan, *, runtime_hints=None):
        """Resolve and validate the one backend-owned target for a plan."""

        if not isinstance(plan, dict):
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan must be a JSON object with an exact loader target."
            )
        hints = runtime_hints if isinstance(runtime_hints, dict) else {}
        for key in ("modelType", "mode"):
            plan_value = plan.get(key)
            hint_value = hints.get(key)
            if (
                isinstance(plan_value, str)
                and isinstance(hint_value, str)
                and hint_value
                and plan_value != hint_value
            ):
                raise WebServer._auto_resource_contract_error(
                    f"Auto resource plan {key} does not match the active workflow. "
                    "Refresh Auto before running this workflow."
                )
        model_type = plan.get("modelType")
        mode = plan.get("mode")
        if (
            not isinstance(model_type, str)
            or not model_type
            or model_type != model_type.strip()
            or not isinstance(mode, str)
            or not mode
            or mode != mode.strip()
        ):
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan requires an exact modelType and mode before it can target a loader."
            )
        profiles = execution_profiles_for_execution(model_type, mode)
        if len(profiles) != 1:
            raise WebServer._auto_resource_contract_error(
                "Auto resource plan does not resolve to one exact execution profile."
            )
        profile = profiles[0]
        expected = {
            "loaderModule": profile.loader_module,
            "loaderAction": profile.loader_action,
            "executionPath": profile.execution_path,
            "pipelineClass": profile.pipeline_class,
        }
        if hints.get("resourceMode") == "auto" or any(
            key in plan for key in ("autoResourceSchemaVersion", "executionProfileId")
        ):
            expected.update(
                autoResourceSchemaVersion=AUTO_RESOURCE_SCHEMA_VERSION,
                executionProfileId=profile.id,
            )
        mismatches = [
            key
            for key, value in expected.items()
            if plan.get(key) != value
        ]
        if mismatches:
            raise WebServer._auto_resource_contract_error(
                f"Auto resource plan target does not match execution profile {profile.id!r}: "
                + ", ".join(mismatches)
                + ". Refresh Auto before running this workflow."
            )
        hint_mismatches = [
            key
            for key, value in expected.items()
            if hints.get(key) not in (None, "") and hints.get(key) != value
        ]
        if hint_mismatches:
            raise WebServer._auto_resource_contract_error(
                f"Active workflow target does not match execution profile {profile.id!r}: "
                + ", ".join(hint_mismatches)
                + ". Refresh Auto before running this workflow."
            )
        if hints.get("resourceMode") == "auto" or any(
            key in plan for key in ("optionalRuntimeProfileIds", "optionalRuntimeRequirement")
        ):
            expected_profile_ids = list(
                optional_runtime_profile_ids_for_execution(model_type, mode)
            )
            expected_requirement = WebServer._optional_runtime_contract_signature(
                optional_runtime_requirement_for_execution(model_type, mode)
            )
            if (
                plan.get("optionalRuntimeProfileIds") != expected_profile_ids
                or WebServer._optional_runtime_contract_signature(
                    plan.get("optionalRuntimeRequirement")
                )
                != expected_requirement
            ):
                raise WebServer._auto_resource_contract_error(
                    "Auto resource plan optional-runtime receipt does not match its execution profile. "
                    "Refresh Auto before running this workflow."
                )
        if hints.get("resourceMode") == "auto" or "studioExecutionSpecContract" in plan:
            specification = studio_execution_spec_for_pair(model_type, mode)
            expected_contract = WebServer._studio_execution_spec_contract_signature(
                specification
            )
            declared_contract = plan.get("studioExecutionSpecContract")
            declared_keys_are_exact = (
                isinstance(declared_contract, dict)
                and set(declared_contract)
                == {"schemaVersion", "id", "contentHash", "executionProfileId"}
            )
            if (
                (expected_contract is None and declared_contract is not None)
                or (
                    expected_contract is not None
                    and (
                        not declared_keys_are_exact
                        or WebServer._studio_execution_spec_contract_signature(declared_contract)
                        != expected_contract
                    )
                )
            ):
                raise WebServer._auto_resource_contract_error(
                    "Auto resource plan graph receipt does not match the current Studio execution specification. "
                    "Refresh Auto before running this workflow."
                )
        if hints.get("resourceMode") == "auto" or "modelDependencies" in plan:
            expected_dependencies = WebServer._model_dependencies_signature(
                studio_model_dependencies_for_pair(model_type, mode)
            )
            if (
                WebServer._model_dependencies_signature(plan.get("modelDependencies"))
                != expected_dependencies
                or "modelDependencies" in hints
                and WebServer._model_dependencies_signature(hints.get("modelDependencies"))
                != expected_dependencies
            ):
                raise WebServer._auto_resource_contract_error(
                    "Auto resource plan model dependencies do not match the current reviewed artifact contract. "
                    "Refresh Auto before running this workflow."
                )
        return profile

    @staticmethod
    def _optional_runtime_contract_signature(requirement):
        if not isinstance(requirement, dict):
            return None
        profile_ids = requirement.get("profileIds")
        execution_profile_ids = requirement.get("executionProfileIds")
        if (
            isinstance(requirement.get("schemaVersion"), bool)
            or not isinstance(requirement.get("schemaVersion"), int)
            or not isinstance(requirement.get("delivery"), str)
            or type(requirement.get("requiredNow")) is not bool
            or not isinstance(profile_ids, list)
            or any(not isinstance(item, str) for item in profile_ids)
            or not isinstance(execution_profile_ids, list)
            or any(not isinstance(item, str) for item in execution_profile_ids)
        ):
            return None
        return {
            "schemaVersion": requirement["schemaVersion"],
            "delivery": requirement["delivery"],
            "requiredNow": requirement["requiredNow"],
            "profileIds": list(profile_ids),
            "executionProfileIds": list(execution_profile_ids),
        }

    @staticmethod
    def _studio_execution_spec_contract_signature(contract):
        if not isinstance(contract, dict):
            return None
        if (
            isinstance(contract.get("schemaVersion"), bool)
            or not isinstance(contract.get("schemaVersion"), int)
            or not isinstance(contract.get("id"), str)
            or not isinstance(contract.get("contentHash"), str)
            or not isinstance(contract.get("executionProfileId"), str)
        ):
            return None
        return {
            "schemaVersion": contract["schemaVersion"],
            "id": contract["id"],
            "contentHash": contract["contentHash"],
            "executionProfileId": contract["executionProfileId"],
        }

    @staticmethod
    def _model_dependencies_signature(dependencies):
        if not isinstance(dependencies, list) or len(dependencies) > 32:
            return None
        output = []
        for dependency in dependencies:
            if not isinstance(dependency, dict) or set(dependency) != {
                "id",
                "kind",
                "repo",
                "revision",
            }:
                return None
            if not all(
                isinstance(dependency.get(key), str)
                and dependency[key]
                and len(dependency[key]) <= 512
                for key in dependency
            ):
                return None
            output.append({key: dependency[key] for key in ("id", "kind", "repo", "revision")})
        if len({dependency["id"] for dependency in output}) != len(output):
            return None
        return sorted(output, key=lambda dependency: (dependency["kind"], dependency["id"], dependency["repo"]))

    @staticmethod
    def _resource_plan_node_matches_profile(node, profile):
        if (
            not isinstance(node, dict)
            or node.get("module") != profile.loader_module
            or node.get("action") != profile.loader_action
        ):
            return False
        params = node.get("params")
        if not isinstance(params, dict):
            return False
        identity_key = "model_type" if profile.loader_action == "ModelsLoader" else "pipeline_class"
        identity_param = params.get(identity_key)
        if not isinstance(identity_param, dict):
            return False
        identity = identity_param.get("value", identity_param.get("default"))
        expected_identity = profile.model_type if identity_key == "model_type" else profile.pipeline_class
        return identity == expected_identity

    def _resource_plan_targets_node_family(self, node, plan, *, runtime_hints=None):
        profile = self._resource_plan_execution_profile(plan, runtime_hints=runtime_hints)
        return self._resource_plan_node_matches_profile(node, profile)

    def _retry_plan_matches(self, plan, classification):
        if not isinstance(plan, dict) or not isinstance(classification, dict):
            return False

        error_code = classification.get("error_code")
        category = classification.get("category")
        on_error_codes = plan.get("onErrorCodes")
        on_categories = plan.get("onCategories")

        if isinstance(on_error_codes, list) and error_code in on_error_codes:
            return True
        if isinstance(on_categories, list) and category in on_categories:
            return True
        if on_error_codes is None and on_categories is None:
            return category == "oom"
        return False

    def _next_retry_plan_index(self, plans, current_index, classification):
        for index in range(current_index + 1, len(plans)):
            if self._retry_plan_matches(plans[index], classification):
                return index
        return None

    def _next_applicable_retry_plan_index(self, graph, plans, current_index, classification):
        """Return a retry that can change at least one unpinned runtime field."""
        skipped = []
        index = self._next_retry_plan_index(plans, current_index, classification)
        while index is not None:
            graph_copy = deepcopy(graph)
            if self._apply_resource_retry_plan_to_graph(graph_copy, plans[index]):
                return index, skipped
            skipped.append(index)
            index = self._next_retry_plan_index(plans, index, classification)
        return None, skipped

    def _sanitize_retry_plan_for_hints(self, plan):
        if not isinstance(plan, dict):
            return None
        allowed = {
            "index",
            "reason",
            "autoResourceSchemaVersion",
            "executionProfileId",
            "modelType",
            "mode",
            "loaderModule",
            "loaderAction",
            "executionPath",
            "modelRepo",
            "resolvedArtifact",
            "artifactRevision",
            "artifactResolution",
            "quantizationMode",
            "quantizedComponents",
            "bnb4ComputeDtype",
            "dtype",
            "pipelineClass",
            "candidateId",
            "id",
            "offloadMode",
            "deviceMap",
            "generation",
            "onCategories",
            "onErrorCodes",
        }
        sanitized = {key: deepcopy(plan.get(key)) for key in allowed if key in plan}
        for key in ("candidateId", "id"):
            value = sanitized.get(key)
            if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value) is None:
                sanitized.pop(key, None)
        index = sanitized.get("index")
        sanitized["reason"] = (
            f"retry_plan_{index + 1}"
            if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < 32
            else "retry_plan"
        )
        self._normalize_retry_plan_triggers(sanitized)
        return sanitized

    def _apply_resource_retry_to_graph(self, graph, offload_mode):
        nodes = graph.get("nodes", {})
        if not isinstance(nodes, dict):
            return []

        updated = []
        for node_id, node in nodes.items():
            if not isinstance(node, dict):
                continue
            action = node.get("action")
            module = node.get("module")
            compatible_loader = (
                module == "modules.ModularDiffusers" and action in ("ModelsLoader", "DynamicPipelineLoader")
            ) or (
                module in ("modules.DiffusersImage", "modules.DiffusersAudio", "modules.DiffusersVideo")
                and action == "LoadPipeline"
            )
            if not compatible_loader:
                continue
            changed = self._set_param_value_if_present(node, "offload_mode", offload_mode)
            changed = (
                self._set_param_value_if_present(node, "auto_offload", offload_mode != OFFLOAD_MODE_NONE) or changed
            )
            if changed:
                updated.append(str(node_id))

        return updated

    def _apply_resource_retry_plan_to_graph(self, graph, plan):
        nodes = graph.get("nodes", {})
        if not isinstance(nodes, dict) or not isinstance(plan, dict):
            return []

        runtime_hints = self._coerce_runtime_hints(graph.get("runtimeHints"))
        profile = self._resource_plan_execution_profile(plan, runtime_hints=runtime_hints)
        if isinstance(runtime_hints, dict) and runtime_hints.get("resourceMode") == "auto":
            self._assert_resource_plan_artifact_compatible(plan, profile)
            self._assert_resource_plan_values_supported(plan, profile)
        paths = graph.get("paths")
        executable_node_ids = None
        if isinstance(paths, list):
            executable_node_ids = {
                str(node_id)
                for path in paths
                if isinstance(path, list)
                for node_id in path
            }
        target_nodes = [
            (node_id, node)
            for node_id, node in nodes.items()
            if (executable_node_ids is None or str(node_id) in executable_node_ids)
            and self._resource_plan_node_matches_profile(node, profile)
        ]
        if not target_nodes:
            raise self._auto_resource_contract_error(
                f"Auto resource plan target {profile.loader_module}.{profile.loader_action} matched zero exact "
                "loader identities. Refresh Auto before running this workflow."
            )
        target_node_ids = {str(node_id) for node_id, _node in target_nodes}
        raw_overrides = runtime_hints.get("autoFieldOverrides") if isinstance(runtime_hints, dict) else None
        pinned_fields = {
            (str(item.get("nodeId")), str(item.get("fieldKey")))
            for item in (raw_overrides if isinstance(raw_overrides, list) else [])
            if isinstance(item, dict) and isinstance(item.get("nodeId"), str) and isinstance(item.get("fieldKey"), str)
        }

        def set_param(node_id, node, param_key, value):
            if (str(node_id), param_key) in pinned_fields:
                return False
            return self._set_param_value_if_present(node, param_key, value)

        def set_model_repo(node_id, node, param_key, value):
            return self._set_model_repo_and_revision_if_present(
                node,
                param_key,
                value,
                artifact_revision,
                node_id=node_id,
                pinned_fields=pinned_fields,
            )

        offload_mode = plan.get("offloadMode")
        device_map = plan.get("deviceMap")
        model_repo = plan.get("modelRepo") or plan.get("resolvedArtifact")
        artifact_revision = (
            self._auto_resource_artifact_revision(plan, model_repo)
            if isinstance(model_repo, str) and model_repo
            else None
        )
        quantization_mode = plan.get("quantizationMode")
        quantized_components = plan.get("quantizedComponents")
        compute_dtype = plan.get("bnb4ComputeDtype")
        dtype = plan.get("dtype")
        applicable_param_keys = set()
        if isinstance(offload_mode, str):
            applicable_param_keys.update(("offload_mode", "auto_offload"))
        if isinstance(device_map, str):
            applicable_param_keys.add("device_map")
        if isinstance(model_repo, str) and model_repo:
            applicable_param_keys.update(("model_id", "repo_id"))
        if isinstance(dtype, str):
            applicable_param_keys.add("dtype")
        if profile.loader_module == "modules.DiffusersImage":
            if isinstance(quantization_mode, str):
                applicable_param_keys.add("quantization_mode")
            if isinstance(quantized_components, list):
                applicable_param_keys.add("quantized_components")
            if isinstance(compute_dtype, str):
                applicable_param_keys.add("bnb_4bit_compute_dtype")
        if not any(
            isinstance(node.get("params"), dict)
            and any(key in node["params"] for key in applicable_param_keys)
            for _node_id, node in target_nodes
        ):
            raise self._auto_resource_contract_error(
                f"Auto resource plan target {profile.loader_module}.{profile.loader_action} matched loader nodes "
                "but none exposes an applicable plan field. Refresh Auto before running this workflow."
            )
        target_recipe_ids = set()
        for _node_id, node in target_nodes:
            recipe_param = (node.get("params") or {}).get("execution_recipe")
            recipe_source_id = recipe_param.get("sourceId") if isinstance(recipe_param, dict) else None
            if isinstance(recipe_source_id, str) and recipe_source_id:
                target_recipe_ids.add(recipe_source_id)

        # Validate every target before mutating any node. A pinned stale commit
        # must fail the whole Auto rewrite without leaving a partially changed
        # graph behind.
        if isinstance(model_repo, str) and model_repo:
            for node_id, node in target_nodes:
                for param_key in ("model_id", "repo_id"):
                    self._set_model_repo_and_revision_if_present(
                        node,
                        param_key,
                        model_repo,
                        artifact_revision,
                        node_id=node_id,
                        pinned_fields=pinned_fields,
                        dry_run=True,
                    )

        updated = []
        for node_id, node in nodes.items():
            if not isinstance(node, dict):
                continue
            action = node.get("action")
            module = node.get("module")
            if (
                str(node_id) in target_recipe_ids
                and (executable_node_ids is None or str(node_id) in executable_node_ids)
                and module == "modules.DiffusersRuntime"
                and action == "DiffusersExecutionRecipe"
            ):
                recipe_changed = False
                if isinstance(offload_mode, str):
                    recipe_changed = set_param(node_id, node, "offload_mode", offload_mode) or recipe_changed
                if isinstance(device_map, str):
                    recipe_changed = set_param(node_id, node, "device_map", device_map) or recipe_changed
                if recipe_changed:
                    updated.append(str(node_id))

            if str(node_id) in target_node_ids:
                changed = False
                if isinstance(offload_mode, str):
                    changed = set_param(node_id, node, "offload_mode", offload_mode) or changed
                    changed = set_param(node_id, node, "auto_offload", offload_mode != OFFLOAD_MODE_NONE) or changed
                if isinstance(device_map, str):
                    changed = set_param(node_id, node, "device_map", device_map) or changed
                if isinstance(model_repo, str) and model_repo:
                    changed = set_model_repo(node_id, node, "model_id", model_repo) or changed
                    changed = set_model_repo(node_id, node, "repo_id", model_repo) or changed
                if profile.loader_action == "ModelsLoader":
                    changed = set_param(node_id, node, "model_type", profile.model_type) or changed
                else:
                    changed = set_param(node_id, node, "pipeline_class", profile.pipeline_class) or changed
                if isinstance(dtype, str):
                    changed = set_param(node_id, node, "dtype", dtype) or changed
                if module == "modules.DiffusersImage" and action == "LoadPipeline":
                    if isinstance(quantization_mode, str):
                        changed = set_param(node_id, node, "quantization_mode", quantization_mode) or changed
                    if isinstance(quantized_components, list):
                        changed = (
                            set_param(
                                node_id,
                                node,
                                "quantized_components",
                                [str(item) for item in quantized_components],
                            )
                            or changed
                        )
                    if isinstance(compute_dtype, str):
                        changed = set_param(node_id, node, "bnb_4bit_compute_dtype", compute_dtype) or changed
                    if model_repo == QWEN_IMAGE_2512_PREQUANTIZED_REPO:
                        changed = set_param(node_id, node, "quantization_mode", "none") or changed
                        changed = set_param(node_id, node, "quantized_components", []) or changed
                if changed:
                    updated.append(str(node_id))

        return updated

    def _auto_resource_candidate_is_proven(self, candidate):
        if not isinstance(candidate, dict):
            return False
        proof = candidate.get("proof")
        status = proof.get("status") if isinstance(proof, dict) else None
        return status in PROVEN_PROOF_STATUSES

    def _auto_resource_requires_proven_candidate(self, runtime_hints):
        # Proof is qualification evidence, not a deterministic execution
        # prerequisite. Missing artifacts, inputs, devices, and incompatible
        # types are rejected by graph/runtime validation; an otherwise
        # complete but not-yet-qualified Auto recipe remains runnable with a
        # warning.
        return False

    def _assert_auto_resource_candidate_ready(self, runtime_hints):
        if not isinstance(runtime_hints, dict) or runtime_hints.get("resourceMode") != "auto":
            return

        auto_plan = runtime_hints.get("autoResourcePlan")
        plan_model_type = str(auto_plan.get("modelType") or "").strip() if isinstance(auto_plan, dict) else ""
        plan_mode = str(auto_plan.get("mode") or "").strip() if isinstance(auto_plan, dict) else ""
        hint_model_type = str(runtime_hints.get("modelType") or "").strip()
        hint_mode = str(runtime_hints.get("mode") or "").strip()
        pair_mismatch = bool(
            (plan_model_type and hint_model_type and plan_model_type != hint_model_type)
            or (plan_mode and hint_mode and plan_mode != hint_mode)
        )
        if pair_mismatch:
            error = RuntimeError(
                "Auto resource plan pair does not match the requested workflow pair. "
                "Refresh the Auto plan or switch to Expert before executing this workflow."
            )
            setattr(error, "modiff_error_code", "auto_resource_pair_mismatch")
            setattr(error, "modiff_category", "auto_resource")
            setattr(
                error,
                "modiff_recovery_hint",
                "Refresh Auto so the selected candidate is resolved for the current model and task. "
                "Structurally valid workflows can still be configured explicitly in Expert mode.",
            )
            setattr(error, "modiff_auto_resource_status", "expert_only")
            raise error

        model_type = plan_model_type
        mode = plan_mode
        if (
            not isinstance(auto_plan, dict)
            or not model_type
            or not mode
            or not auto_resource_pair_is_declared(model_type, mode)
        ):
            error = RuntimeError(
                "Auto has no declared execution recipe for the exact model/task pair. "
                "Refresh the Auto plan or switch to Expert before executing this workflow."
            )
            setattr(error, "modiff_error_code", "auto_resource_pair_undeclared")
            setattr(error, "modiff_category", "auto_resource")
            setattr(
                error,
                "modiff_recovery_hint",
                "Use Auto only for a model and task pair declared by both the backend resource requirements "
                "and execution profiles. Structurally valid workflows can still be configured explicitly in Expert mode.",
            )
            setattr(error, "modiff_auto_resource_status", "expert_only")
            raise error

        plan_candidate_id = auto_plan.get("id")
        selected_candidate_id = runtime_hints.get("autoResourceCandidateId")
        if (
            not isinstance(plan_candidate_id, str)
            or not plan_candidate_id
            or not isinstance(selected_candidate_id, str)
            or not selected_candidate_id
            or selected_candidate_id != plan_candidate_id
        ):
            error = RuntimeError(
                "Auto resource candidate ID does not match the selected plan ID. "
                "Refresh Auto before executing this workflow."
            )
            setattr(error, "modiff_error_code", "auto_resource_candidate_mismatch")
            setattr(error, "modiff_category", "auto_resource")
            setattr(error, "modiff_recovery_hint", "Refresh Auto and reselect a candidate for the current graph.")
            setattr(error, "modiff_auto_resource_status", "expert_only")
            raise error

        candidate = self._runtime_auto_candidate(runtime_hints, plan_candidate_id)
        self._assert_same_auto_candidate_recipe(auto_plan, candidate)

        try:
            profile = self._resource_plan_execution_profile(auto_plan, runtime_hints=runtime_hints)
            self._assert_resource_plan_artifact_compatible(auto_plan, profile)
            self._assert_resource_plan_values_supported(auto_plan, profile)
        except RuntimeError as exc:
            error = RuntimeError(str(exc))
            setattr(error, "modiff_error_code", "auto_resource_target_mismatch")
            setattr(error, "modiff_category", "auto_resource")
            setattr(
                error,
                "modiff_recovery_hint",
                "Refresh Auto so the selected candidate targets the exact loader contract in this workflow.",
            )
            setattr(error, "modiff_auto_resource_status", "expert_only")
            raise error from exc

        if not self._auto_resource_requires_proven_candidate(runtime_hints):
            return
        if self._auto_resource_candidate_is_proven(auto_plan):
            return

        candidates = runtime_hints.get("autoResourceCandidates") if isinstance(runtime_hints, dict) else None
        proven_candidates = (
            [candidate for candidate in candidates if self._auto_resource_candidate_is_proven(candidate)]
            if isinstance(candidates, list)
            else []
        )
        if proven_candidates:
            runtime_hints["autoResourcePlan"] = proven_candidates[0]
            runtime_hints["autoResourceCandidateId"] = proven_candidates[0].get("id")
            proof = proven_candidates[0].get("proof") if isinstance(proven_candidates[0].get("proof"), dict) else {}
            runtime_hints["autoResourceProofStatus"] = proof.get("status")
            return

        status = runtime_hints.get("compatibilityStatus") or runtime_hints.get("autoResourceProofStatus") or "unproven"
        error = RuntimeError(
            "Auto resource plan is not ready for this workflow. Refresh the Auto plan or choose Expert "
            "settings before executing this workflow."
        )
        setattr(error, "modiff_error_code", "auto_resource_unproven")
        setattr(error, "modiff_category", "auto_resource")
        setattr(
            error,
            "modiff_recovery_hint",
            (
                "Auto has not found a runnable artifact in the local model/cache and hardware metadata. "
                "Install the suggested compatible artifact or switch to Expert if you want to choose the configuration yourself."
            ),
        )
        setattr(error, "modiff_auto_resource_status", status)
        raise error

    def _record_auto_resource_success(self, runtime_hints, runtime_fingerprint, measurement=None):
        try:
            record_auto_resource_success(
                self.data_dir,
                runtime_fingerprint=runtime_fingerprint
                if isinstance(runtime_fingerprint, dict)
                else self._runtime_fingerprint(),
                runtime_hints=runtime_hints,
                measurement=measurement,
            )
        except Exception as exc:
            logger.debug(f"Could not record Auto resource success: {exc}")

    def _record_optimization_observations(
        self,
        runtime_hints,
        runtime_fingerprint,
        measurement=None,
        graph=None,
    ):
        if not isinstance(runtime_hints, dict) or not isinstance(measurement, dict):
            return []
        if not isinstance(graph, dict):
            task_id = str((getattr(self, "current_task", None) or {}).get("task_id") or "")
            task_graphs = getattr(self, "task_graphs", {})
            graph = task_graphs.get(task_id) if isinstance(task_graphs, dict) else None
        if not isinstance(graph, dict):
            return []
        selections = optimization_selections_from_graph(graph)
        form = runtime_hints.get("optimizationQualificationForm")
        workload_key = optimization_workload_key_for_form(form if isinstance(form, dict) else {})
        runtime_identity = (
            runtime_fingerprint.get("resourceFingerprint")
            if isinstance(runtime_fingerprint, dict)
            else runtime_fingerprint
        )
        model_type = str(runtime_hints.get("modelType") or "")
        mode = str((form or {}).get("mode") or "") if isinstance(form, dict) else ""
        artifact = str(
            runtime_hints.get("resolvedArtifact")
            or runtime_hints.get("resolvedModelRepo")
            or runtime_hints.get("modelRepo")
            or ""
        )
        receipts = []
        if not selections:
            try:
                return [
                    record_optimization_workload_baseline(
                        runtime_fingerprint=runtime_identity,
                        model_type=model_type,
                        mode=mode,
                        artifact=artifact,
                        workload_key=workload_key,
                        measurement=measurement,
                    )
                ]
            except Exception as exc:
                logger.debug("Could not record optimization workload baseline: %s", exc)
                return []
        for selection in selections:
            capability_id = str(selection.get("capabilityId") or "")
            try:
                receipts.append(
                    record_optimization_workload_observation(
                        capability_id=capability_id,
                        runtime_fingerprint=runtime_identity,
                        model_type=model_type,
                        mode=mode,
                        artifact=artifact,
                        workload_key=workload_key,
                        selection={key: value for key, value in selection.items() if key != "capabilityId"},
                        measurement=measurement,
                    )
                )
            except Exception as exc:
                logger.debug("Could not record optimization workload observation: %s", exc)
        return receipts

    def _record_auto_resource_failure(self, error, classification=None):
        # Auto history is a machine/artifact admission signal. User-authored
        # prompt, dimension, graph, or media-input failures must never poison a
        # model candidate and prevent the corrected graph from running.
        resource_categories = {"oom", "cuda_context", "cuda_kernel", "missing_dependency", "missing_model"}
        if not isinstance(classification, dict) or classification.get("category") not in resource_categories:
            return
        try:
            runtime_hints = self.current_task.get("runtimeHints") if self.current_task else None
            record_auto_resource_failure(
                self.data_dir,
                runtime_fingerprint=self._runtime_fingerprint(),
                runtime_hints=runtime_hints,
                classification=classification,
                error=error,
            )
        except Exception as exc:
            logger.debug(f"Could not record Auto resource failure: {exc}")

    def _reset_runtime_measurement(self):
        """Reset accelerator peak counters immediately before one graph attempt."""
        self._runtime_memory_peaks = {}
        self._runtime_memory_peak_error = None
        self._mps_memory_sampler = None
        try:
            torch = import_module("torch")
            if bool(torch.cuda.is_available()):
                for index in range(int(torch.cuda.device_count())):
                    try:
                        torch.cuda.reset_peak_memory_stats(index)
                    except TypeError:
                        with torch.cuda.device(index):
                            torch.cuda.reset_peak_memory_stats()
            elif bool(getattr(getattr(torch, "xpu", None), "is_available", lambda: False)()):
                xpu = torch.xpu
                for index in range(int(xpu.device_count())):
                    reset = getattr(xpu, "reset_peak_memory_stats", None)
                    if callable(reset):
                        reset(index)
            elif getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available():
                from modiff.mps_memory import MPSMemorySampler

                sampler = MPSMemorySampler(torch.mps)
                sampler.start()
                self._mps_memory_sampler = sampler
        except Exception as exc:
            self._runtime_memory_peak_error = str(exc)
            logger.debug(f"Could not reset runtime memory counters: {exc}")

    def _finish_mps_memory_sampling(self):
        sampler = getattr(self, "_mps_memory_sampler", None)
        self._mps_memory_sampler = None
        return sampler.finish() if sampler is not None else {}

    def _reset_node_runtime_measurement(self):
        """Keep graph high-water marks before resetting the next node's counters.

        Called only on the serial model worker, never by active-run telemetry.
        Per-node UI measurements and graph-attempt resource proof share Torch's
        counters; a small final Preview must not erase an earlier denoiser peak.
        """
        peaks = getattr(self, "_runtime_memory_peaks", None)
        if isinstance(peaks, dict):
            try:
                torch = import_module("torch")
                for kind in ("cuda", "xpu"):
                    runtime = getattr(torch, kind, None)
                    if not runtime or not bool(getattr(runtime, "is_available", lambda: False)()):
                        continue
                    for index in range(int(runtime.device_count())):
                        device = peaks.setdefault(f"{kind}:{index}", {})
                        for key, method in (
                            ("peakAllocatedBytes", "max_memory_allocated"),
                            ("peakReservedBytes", "max_memory_reserved"),
                        ):
                            read_peak = getattr(runtime, method, None)
                            if callable(read_peak):
                                device[key] = max(device.get(key, 0), int(read_peak(index)))
            except Exception as exc:
                self._runtime_memory_peak_error = str(exc)
                logger.debug(f"Could not preserve graph memory counters: {exc}")
        reset_memory_stats()

    def _runtime_measurement(self, *, elapsed_seconds):
        measurement = {"elapsedSeconds": max(0.0, float(elapsed_seconds)), "peakMeasurementVersion": 2}
        try:
            torch = import_module("torch")
            if bool(torch.cuda.is_available()):
                index = 0
                hip_version = getattr(getattr(torch, "version", None), "hip", None)
                measurement.update(
                    {
                        "backend": "rocm" if hip_version else "cuda",
                        "device": f"cuda:{index}",
                        "allocatedBytes": int(torch.cuda.memory_allocated(index)),
                        "reservedBytes": int(torch.cuda.memory_reserved(index)),
                        "peakAllocatedBytes": int(torch.cuda.max_memory_allocated(index)),
                        "peakReservedBytes": int(torch.cuda.max_memory_reserved(index)),
                    }
                )
            elif bool(getattr(getattr(torch, "xpu", None), "is_available", lambda: False)()):
                index = 0
                xpu = torch.xpu
                measurement.update({"backend": "xpu", "device": f"xpu:{index}"})
                for key, method_name in (
                    ("allocatedBytes", "memory_allocated"),
                    ("reservedBytes", "memory_reserved"),
                    ("peakAllocatedBytes", "max_memory_allocated"),
                    ("peakReservedBytes", "max_memory_reserved"),
                ):
                    method = getattr(xpu, method_name, None)
                    if callable(method):
                        measurement[key] = int(method(index))
            elif bool(getattr(getattr(torch, "backends", None), "mps", None)) and torch.backends.mps.is_available():
                mps = getattr(torch, "mps", None)
                measurement.update({"backend": "mps", "device": "mps:0"})
                current = getattr(mps, "current_allocated_memory", None)
                driver = getattr(mps, "driver_allocated_memory", None)
                if callable(current):
                    measurement["allocatedBytes"] = int(current())
                if callable(driver):
                    measurement["driverAllocatedBytes"] = int(driver())
            else:
                measurement.update({"backend": "cpu", "device": "cpu:0"})
        except Exception as exc:
            measurement["acceleratorMeasurementError"] = str(exc)
        peaks = getattr(self, "_runtime_memory_peaks", {})
        device_peaks = peaks.get(measurement.get("device"), {}) if isinstance(peaks, dict) else {}
        for key in ("peakAllocatedBytes", "peakReservedBytes"):
            if key in device_peaks:
                measurement[key] = max(measurement.get(key, 0), device_peaks[key])
        peak_error = getattr(self, "_runtime_memory_peak_error", None) or measurement.get("acceleratorMeasurementError")
        if peak_error:
            # Missing a boundary makes the graph high-water mark unknown, not
            # safely equal to the lower final-node observation.
            measurement.pop("peakAllocatedBytes", None)
            measurement.pop("peakReservedBytes", None)
            measurement["acceleratorMeasurementError"] = peak_error
        try:
            import psutil

            measurement["processRssBytes"] = int(psutil.Process().memory_info().rss)
        except Exception:
            pass
        return measurement

    @staticmethod
    def _release_exception_frames(error):
        """Keep diagnostics/types but release tensors held by completed frames.

        Futures and exception chains can outlive a failed attempt. Empty model
        registries alone cannot release locals retained by their tracebacks.
        Call on the model worker after formatting the diagnostic traceback.
        """
        pending, seen = [error], set()
        while pending:
            current = pending.pop()
            if current is None or id(current) in seen:
                continue
            seen.add(id(current))
            pending.extend((current.__cause__, current.__context__))
            if isinstance(current, BaseExceptionGroup):
                pending.extend(current.exceptions)
            if current.__traceback__ is not None:
                frame_trace = current.__traceback__
                while frame_trace is not None:
                    frame = frame_trace.tb_frame
                    # The async queue worker is suspended awaiting this very
                    # cleanup. Clearing a suspended coroutine closes it; only
                    # finished ordinary model-call frames may be cleared here.
                    if not frame.f_code.co_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR | inspect.CO_GENERATOR):
                        try:
                            frame.clear()
                        except RuntimeError:  # A synchronous retry's caller is still executing.
                            pass
                    frame_trace = frame_trace.tb_next
                current.__traceback__ = None

    def _release_runtime_caches_for_retry(self):
        from modiff.native_component_lora import checked_component_cleanup
        with checked_component_cleanup(self):
            return self._release_runtime_caches_for_retry_inner()

    def _release_runtime_caches_for_retry_inner(self):
        errors = []
        released = {
            "nodes": len(self.node_cache),
            "models": 0,
            "diffusers_components": 0,
            "offload_files": 0,
        }

        try:
            released["models"] = memory_manager.clear()
        except Exception as e:
            errors.append(f"memory manager: {e}")
            try:
                memory_manager.cache.clear()
            except Exception as clear_error:
                errors.append(f"memory manager fallback: {clear_error}")

        # Detach both model registries before destroying cached nodes. Modular
        # loader destructors call ComponentsManager.remove_from_collection();
        # while auto offload is enabled, each individual removal rebuilds the
        # remaining hook set and can offload the whole large model again. On
        # unified-memory ROCm that repeated teardown exhausts RAM and swap.
        # Releasing the manager once first makes every destructor a no-op.
        released["diffusers_components"], diffusers_errors = self._release_modular_diffusers_components()
        errors.extend(diffusers_errors)

        try:
            self._prune_prompt_cache_observations(tuple(self.node_cache))
            self.node_cache.clear()
        except Exception as e:
            errors.append(f"node cache: {e}")
        try:
            gc.collect()
        except Exception as e:
            errors.append(f"gc.collect: {e}")
        released["offload_files"], offload_errors = self._release_diffusers_offload_cache()
        errors.extend(offload_errors)
        errors.extend(self._best_effort_device_cache_clear())
        allocator_trimmed, allocator_errors = self._best_effort_allocator_trim()
        errors.extend(allocator_errors)

        return {
            "released": released,
            "allocatorTrimmed": allocator_trimmed,
            "errors": errors,
        }

    @staticmethod
    def _auto_candidate_minimums(runtime_hints):
        if not isinstance(runtime_hints, dict):
            return {}
        candidate = runtime_hints.get("autoResourcePlan")
        if not isinstance(candidate, dict):
            candidate = runtime_hints.get("resourcePlan")
        if not isinstance(candidate, dict):
            return {}
        requirements = candidate.get("requirements")
        if not isinstance(requirements, dict):
            return {}
        if requirements.get("memorySemantics") == "machine_capacity":
            # Advertised machine tiers are not free working memory. Explicit
            # model demands may still participate in the live cleanup policy.
            from modiff.workflow_auto_resource import select_memory_requirement

            working = candidate.get("workingMemoryRequirements")
            if working is None:
                working = requirements.get("workingMemoryRequirements")
            return select_memory_requirement(working, candidate.get("offloadMode", "none"))
        minimum = requirements.get("minimum")
        return minimum if isinstance(minimum, dict) else {}

    @staticmethod
    def _auto_candidate_cache_signature(runtime_hints):
        if not isinstance(runtime_hints, dict):
            return None
        candidate = runtime_hints.get("autoResourcePlan")
        if not isinstance(candidate, dict):
            candidate = runtime_hints.get("resourcePlan")
        if not isinstance(candidate, dict):
            candidate = {}
        payload = {
            "modelType": candidate.get("modelType") or runtime_hints.get("modelType"),
            "artifact": (
                candidate.get("resolvedArtifact")
                or candidate.get("artifact")
                or candidate.get("modelRepo")
                or runtime_hints.get("resolvedArtifact")
                or runtime_hints.get("modelRepo")
            ),
            "loaderModule": candidate.get("loaderModule") or runtime_hints.get("loaderModule"),
            "loaderAction": candidate.get("loaderAction") or runtime_hints.get("loaderAction"),
            "executionPath": candidate.get("executionPath") or runtime_hints.get("executionPath"),
            "pipelineClass": candidate.get("pipelineClass") or runtime_hints.get("pipelineClass"),
            # The same model/artifact can be represented by an assembled
            # Diffusers pipeline node or by Diffusers component-loader nodes.
            # Those resident objects are not interchangeable.
            "loaderContract": runtime_hints.get("loaderContract"),
            # Direct loaders construct independent pipeline objects per node.
            # Matching model settings alone cannot reuse another node's owner.
            "independentLoaderNodeIds": runtime_hints.get("independentLoaderNodeIds") or [],
            "dtype": candidate.get("dtype") or runtime_hints.get("dtype"),
            "modelRevision": candidate.get("revision") or runtime_hints.get("modelRevision"),
            "quantizationMode": (candidate.get("quantizationMode") or runtime_hints.get("quantizationMode")),
            "quantizedComponents": sorted(
                str(item)
                for item in (candidate.get("quantizedComponents") or runtime_hints.get("quantizedComponents") or [])
            ),
            "offloadMode": candidate.get("offloadMode") or runtime_hints.get("offloadMode"),
            "deviceMap": candidate.get("deviceMap") or runtime_hints.get("deviceMap"),
            "attentionBackend": candidate.get("attentionBackend") or runtime_hints.get("attentionBackend"),
            "regionalCompile": candidate.get("regionalCompile") or runtime_hints.get("regionalCompile"),
            "denoiserCache": candidate.get("denoiserCache") or runtime_hints.get("denoiserCache"),
            "channelsLast": candidate.get("channelsLast") or runtime_hints.get("channelsLast"),
            "layerwiseCasting": candidate.get("layerwiseCasting") or runtime_hints.get("layerwiseCasting"),
            "controlledArtifacts": runtime_hints.get("controlledArtifacts") or [],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    @staticmethod
    def _graph_loader_contract(nodes):
        if not isinstance(nodes, dict):
            return []
        loader_actions = {"LoadPipeline", "ModelsLoader", "AutoModelLoader"}
        contract = {
            f"{node.get('module', '')}.{node.get('action', '')}"
            for node in nodes.values()
            if isinstance(node, dict) and node.get("action") in loader_actions
        }
        return sorted(item for item in contract if item != ".")

    @staticmethod
    def _graph_loader_param_value(params, *names):
        if not isinstance(params, dict):
            return None
        for name in names:
            value = params.get(name)
            # API graphs normally contain already-resolved values, while a
            # few imported/legacy graphs retain a NodeParam-like wrapper.
            if isinstance(value, dict) and "value" in value and set(value).intersection(
                {"type", "label", "display", "required", "fieldOptions", "value"}
            ):
                value = value.get("value")
            # Hub selectors are durable source/value objects by design.
            if isinstance(value, dict) and isinstance(value.get("value"), str):
                value = value.get("value")
            if value not in (None, ""):
                return value
        return None

    def _runtime_cleanup_hints_for_graph(self, nodes, runtime_hints):
        """Derive cleanup identity from the loader without granting authority.

        A structurally customized registered Block deliberately loses its
        exact route/admission receipt. That must prevent publication and Auto
        authority, but it must not prevent process-wide memory cleanup. The
        submitted loader is the execution truth for that narrow purpose.
        """
        hints = deepcopy(runtime_hints) if isinstance(runtime_hints, dict) else {}
        hints["loaderContract"] = self._graph_loader_contract(nodes)
        if not isinstance(nodes, dict):
            return hints or None
        direct_owner_ids = sorted(
            node_id for node_id, node in nodes.items()
            if isinstance(node, dict) and node.get("action") == "LoadPipeline"
            and node.get("module") in {
                "modules.DiffusersAudio", "modules.DiffusersImage", "modules.DiffusersVideo",
            }
        )
        hints["independentLoaderNodeIds"] = direct_owner_ids
        loader_actions = {"LoadPipeline", "ModelsLoader", "AutoModelLoader"}
        loaders = [
            node
            for node in nodes.values()
            if isinstance(node, dict) and node.get("action") in loader_actions
        ]
        if not loaders:
            return hints or None
        if len(loaders) > 1:
            # Identical independent owners do not change the resident recipe.
            # Keep their common identity when one is later removed; otherwise
            # a multi-owner run records an empty identity and forces a needless
            # process-wide reload of the surviving owner on the next run.
            derived = [self._runtime_cleanup_hints_for_graph({"loader": loader}, hints) for loader in loaders]
            if len({self._auto_candidate_cache_signature(item) for item in derived}) == 1:
                return {**derived[0], "independentLoaderNodeIds": direct_owner_ids}
            return hints or None
        loader = loaders[0]
        params = loader.get("params") if isinstance(loader.get("params"), dict) else {}
        model_type = self._graph_loader_param_value(
            params,
            "model_type",
            "pipeline_class",
            "pipeline_type",
            "model_class",
        )
        artifact = self._graph_loader_param_value(
            params,
            "repo_id",
            "model_id",
            "model_repo",
            "pretrained_model_name_or_path",
        )
        dtype = self._graph_loader_param_value(params, "dtype", "torch_dtype")
        revision = self._graph_loader_param_value(params, "revision")
        offload_mode = self._graph_loader_param_value(params, "offload_mode")
        device_map = self._graph_loader_param_value(params, "device_map")
        if not hints.get("resourceMode"):
            # Graph-derived identity is advisory cleanup metadata only. It is
            # never an Auto candidate or an execution qualification receipt.
            hints["resourceMode"] = "expert"
        if model_type and not hints.get("modelType"):
            hints["modelType"] = str(model_type)
        if model_type and not hints.get("pipelineClass"):
            hints["pipelineClass"] = str(model_type)
        if artifact and not hints.get("resolvedArtifact"):
            hints["resolvedArtifact"] = str(artifact)
        if artifact and not hints.get("modelRepo"):
            hints["modelRepo"] = str(artifact)
        if dtype and not hints.get("dtype"):
            hints["dtype"] = str(dtype)
        if revision and not hints.get("modelRevision"):
            hints["modelRevision"] = str(revision)
        if offload_mode and not hints.get("offloadMode"):
            hints["offloadMode"] = str(offload_mode)
        if device_map and not hints.get("deviceMap"):
            hints["deviceMap"] = str(device_map)
        hints["cleanupIdentitySource"] = "submitted_graph_loader"
        return hints

    def _refresh_resident_mps_ram(self, hardware, available_ram, total_ram, ram_floor):
        """Release only idle Metal allocator blocks on the graph's executor lease."""
        def unified_metal(snapshot):
            devices = snapshot.get("devices") if isinstance(snapshot, dict) else None
            if not isinstance(devices, list) or not all(isinstance(d, dict) for d in devices):
                return False
            active = [d for d in devices if d.get("type") != "cpu"]
            return (len(active) == 1 and active[0].get("type") == "mps"
                    and active[0].get("device") == "mps:0" and active[0].get("memory_kind") == "unified")

        budget = getattr(self, "_workflow_auto_allocator_budget", None)
        task = self.current_task
        if (platform.system() != "Darwin" or not unified_metal(hardware)
                or type(total_ram) is not int or not 0 <= available_ram <= total_ram
                or not isinstance(budget, dict) or budget.get("used") is not False
                or not self._workflow_auto_owned_callback() or self.queued_tasks
                or not isinstance(task, dict) or task.get("name") != "Graph execution"
                or not task.get("task_id") or task.get("interrupt_requested")):
            return None
        mps = getattr(sys.modules.get("torch"), "mps", None)
        receipt = None
        try:
            if mps is None or not mps.is_available():
                return None
            live = mps.current_allocated_memory()
            if not 0 < live < mps.driver_allocated_memory():
                return None
            budget["used"] = True
            receipt = {"backend": "mps", "capacityObserved": False,
                       "beforeAvailableRamBytes": available_ram, "afterAvailableRamBytes": None}
            mps.synchronize()
            mps.empty_cache()
            # Metal can release heaps before Darwin updates its VM page counts.
            # Bound the wait and never count hypothetical reclaimed capacity.
            for delay in (0, 0.1, 0.2, 0.3, 0.4):
                if delay:
                    time.sleep(delay)
                    if self.current_task is not task or task.get("interrupt_requested") or self.queued_tasks:
                        return receipt
                fresh = get_hardware_snapshot(self.data_dir, refresh=True)
                system = fresh.get("system") if unified_metal(fresh) else None
                free = system.get("ram_available") if isinstance(system, dict) else None
                if (type(free) is not int or not 0 <= free <= total_ram or system.get("ram_total") != total_ram
                        or self.current_task is not task or task.get("interrupt_requested") or self.queued_tasks):
                    return receipt
                if free >= ram_floor:
                    break
            receipt.update(capacityObserved=True, afterAvailableRamBytes=free)
        except Exception:
            logger.debug("Could not refresh unified memory after Metal allocator pressure", exc_info=True)
        return receipt

    def _prepare_auto_runtime_for_graph(self, runtime_hints):
        """Release stale app-owned caches before any model-backed graph run.

        Same-family cache is intentionally retained while memory has headroom;
        it is useful, not stale. A model-family/artifact/recipe switch or live
        RAM/VRAM pressure releases all app-owned graph/model caches before
        loading the selected candidate. The historical method name is retained
        because Auto callers and tests use it, but Expert Cluster runs require
        the same process-wide memory boundary.
        """
        if not isinstance(runtime_hints, dict):
            return None

        resource_mode = str(runtime_hints.get("resourceMode") or "").strip().lower()
        if resource_mode not in {"auto", "expert"}:
            return None

        candidate = runtime_hints.get("autoResourcePlan")
        if not isinstance(candidate, dict):
            candidate = runtime_hints.get("resourcePlan")
        previous_family = getattr(self, "_last_auto_model_family", None)
        previous_signature = getattr(self, "_last_auto_resource_signature", None)
        incoming_family = str(
            (candidate.get("modelType") if isinstance(candidate, dict) else None)
            or runtime_hints.get("modelType")
            or ""
        ).strip()
        incoming_signature = self._auto_candidate_cache_signature(runtime_hints)
        modular_diffusers = sys.modules.get("modules.ModularDiffusers")
        modular_manager = getattr(modular_diffusers, "components", None) if modular_diffusers is not None else None
        modular_components = getattr(modular_manager, "components", None)
        has_runtime_cache = bool(
            getattr(self, "node_cache", None)
            or memory_manager.cache
            or (modular_components is not None and len(modular_components) > 0)
        )
        resident_recipe_reusable = bool(
            has_runtime_cache
            and previous_family
            and incoming_family
            and previous_family == incoming_family
            and previous_signature
            and incoming_signature
            and previous_signature == incoming_signature
        )
        reasons = []
        if has_runtime_cache and incoming_family and not previous_family:
            reasons.append("cached model family is unknown")
        if has_runtime_cache and previous_family and incoming_family and previous_family != incoming_family:
            reasons.append(f"model family changed from {previous_family} to {incoming_family}")
        if (
            has_runtime_cache
            and previous_family
            and previous_family == incoming_family
            and previous_signature
            and incoming_signature
            and previous_signature != incoming_signature
        ):
            recipe_label = "Auto resource recipe" if resource_mode == "auto" else "resource recipe"
            reasons.append(f"{recipe_label} changed within {incoming_family}")

        minimums = self._auto_candidate_minimums(runtime_hints)
        try:
            hardware = get_hardware_snapshot(self.data_dir, refresh=True)
        except Exception:
            logger.debug("Could not sample resources before Auto execution", exc_info=True)
            hardware = {}

        system = hardware.get("system") if isinstance(hardware, dict) else {}
        available_ram = system.get("ram_available") if isinstance(system, dict) else None
        total_ram = system.get("ram_total") if isinstance(system, dict) else None
        required_ram = minimums.get("systemRamBytes")
        ram_floor = max(
            4 * 1024**3,
            int(total_ram * 0.1) if isinstance(total_ram, int) else 0,
        )
        allocator_refresh = None
        if resident_recipe_reusable and not reasons and type(available_ram) is int and available_ram < ram_floor:
            allocator_refresh = self._refresh_resident_mps_ram(hardware, available_ram, total_ram, ram_floor)
            if allocator_refresh and allocator_refresh["capacityObserved"]:
                available_ram = allocator_refresh["afterAvailableRamBytes"]
        if has_runtime_cache and isinstance(available_ram, int):
            if available_ram < ram_floor:
                reasons.append("available system memory is below the safety floor")
            elif not resident_recipe_reusable and isinstance(required_ram, int) and available_ram < required_ram:
                reasons.append("available system memory is below the selected candidate minimum")

        cuda_devices = [
            device
            for device in (hardware.get("devices") if isinstance(hardware, dict) else []) or []
            if isinstance(device, dict) and device.get("type") == "cuda"
        ]
        accelerator = cuda_devices[0] if cuda_devices else None
        from modiff.auto_resource import _first_known_int
        available_vram = (_first_known_int(accelerator.get("torch_vram_free"), accelerator.get("vram_free"))
                          if isinstance(accelerator, dict) else None)
        total_vram = (_first_known_int(accelerator.get("torch_vram_total"), accelerator.get("vram_total"))
                      if isinstance(accelerator, dict) else None)
        required_vram = minimums.get("vramBytes")
        vram_floor = max(
            2 * 1024**3,
            int(total_vram * 0.1) if isinstance(total_vram, int) else 0,
        )
        def complete_native_owner_ids():
            # This is an allocator observation, never a model-execution or
            # cache-hit grant. Read only issued native metadata/weak identities;
            # normal dispatch still validates artifacts, hooks and every input.
            from modiff.native_component_lora import _GRAPH_SCOPE, current_component_lora_context
            from modiff.native_disk_lora import graph_dispatch_inputs
            from modiff.node_cache_identity import implementation_identity, input_snapshot
            from weakref import ReferenceType
            scope = _GRAPH_SCOPE.get()
            task = self.current_task
            source = getattr(self, 'backend_source_identity', None)
            if (resource_mode != 'expert' or not self._workflow_auto_owned_callback()
                    or scope is None or not isinstance(task, dict) or not task.get('task_id')
                    or task.get('interrupt_requested') or self.queued_tasks or memory_manager.cache
                    or not isinstance(source, dict) or scope[1] != source.get('fingerprint')
                    or not isinstance(task.get('args'), (tuple, list)) or not task['args']
                    or task['args'][0] is not scope[0] or task.get('sid') != scope[0].get('sid')):
                return None
            manager = getattr(sys.modules.get('modules.ModularDiffusers'), 'components', None)
            registered = getattr(manager, 'components', None)
            collections = getattr(manager, 'collections', None)
            loaded = sys.modules.get('modules.ModularDiffusers.main')
            native_class = vars(loaded).get('ModelsLoader') if loaded is not None else None
            if not isinstance(registered, dict) or not isinstance(collections, dict) or native_class is None:
                return None
            owners, covered = [], set()
            try:
                for owner_id, component_ids in collections.items():
                    if not component_ids:
                        continue
                    cached = self.node_cache.get(owner_id)
                    node = scope[0]['nodes'].get(owner_id)
                    if (type(cached) is not native_class or not isinstance(node, dict)
                            or (node.get('module'), node.get('action')) != ('modules.ModularDiffusers', 'ModelsLoader')
                            or not cached._cache_valid or cached._cache_invalidated):
                        return None
                    state = vars(cached).get('_native_disk_lora_state')
                    context = current_component_lora_context(owner_id)
                    if (not isinstance(state, dict) or state.get('componentComplete') is not True
                            or context is None or state.get('componentContext') != context.signature
                            or type(state.get('pipeline')) is not ReferenceType
                            or state['pipeline']() is not vars(cached).get('loader')
                            or state.get('outputIdentity') != id(cached.output)
                            or state.get('implementation') != implementation_identity(cached)
                            or state.get('componentOutput') != input_snapshot(cached.output)
                            or cached._cache_input_snapshot != input_snapshot(cached.params)):
                        return None
                    submitted, changed = graph_dispatch_inputs(scope[0], owner_id, self.node_cache)
                    if changed or submitted != state.get('dispatchInputs'):
                        return None
                    members = set()
                    pipeline_state = vars(cached.loader)
                    for name, ids, reference in state['components']:
                        if (type(reference) is not ReferenceType or reference() is None
                                or pipeline_state.get(name) is not reference()
                                or any(registered.get(key) is not reference() or key not in component_ids for key in ids)):
                            return None
                        members.update(ids)
                    if members != set(component_ids):
                        return None
                    covered.update(members)
                    owners.append(owner_id)
                return sorted(owners) if owners and covered == set(registered) else None
            except (AttributeError, KeyError, TypeError, ValueError):
                return None

        if (has_runtime_cache and type(available_vram) is int and available_vram < vram_floor
                and resident_recipe_reusable and not reasons):
            owners = complete_native_owner_ids()
            if owners:
                # Never add reserved-minus-allocated as fictional free memory.
                # The existing one-shot helper owns thread/lease/source checks,
                # releases only unused blocks, then observes actual capacity.
                observed = self._refresh_workflow_auto_cuda_capacity(
                    self._runtime_fingerprint(), getattr(self, '_workflow_auto_allocator_budget', None))
                refreshed = observed.get('hardware') if isinstance(observed, dict) else None
                new_system = refreshed.get('system') if isinstance(refreshed, dict) else None
                new_devices = refreshed.get('devices') if isinstance(refreshed, dict) else None
                new_primary = next((item for item in new_devices or []
                    if isinstance(item, dict) and item.get('type') == 'cuda'), None)
                new_ram = new_system.get('ram_available') if isinstance(new_system, dict) else None
                new_total_ram = new_system.get('ram_total') if isinstance(new_system, dict) else None
                new_vram = new_primary.get('torch_vram_free') if isinstance(new_primary, dict) else None
                new_total_vram = new_primary.get('torch_vram_total') if isinstance(new_primary, dict) else None
                valid = (observed is not None and observed.get('backendSource') == self.backend_source_identity
                    and all(type(value) is int for value in (new_ram, new_total_ram, new_vram, new_total_vram))
                    and 0 <= new_ram <= new_total_ram and 0 <= new_vram <= new_total_vram
                    and new_total_ram == total_ram and new_total_vram == total_vram)
                allocator_refresh = {'nativeOwnerIds': owners, 'capacityObserved': valid,
                    'beforeAvailableVramBytes': available_vram,
                    'afterAvailableVramBytes': new_vram if valid else None}
                if valid:
                    available_ram, available_vram = new_ram, new_vram
                    if available_ram < ram_floor:
                        reasons.append('available system memory is below the safety floor')

        if has_runtime_cache and isinstance(available_vram, int):
            if available_vram < vram_floor:
                reasons.append("available accelerator memory is below the safety floor")
            elif not resident_recipe_reusable and isinstance(required_vram, int) and available_vram < required_vram:
                reasons.append("available accelerator memory is below the selected candidate minimum")

        cleanup = self._release_runtime_caches_for_retry() if reasons else None
        if incoming_family:
            self._last_auto_model_family = incoming_family
        if incoming_signature:
            self._last_auto_resource_signature = incoming_signature
        result = {
            "performed": cleanup is not None,
            "reasons": reasons,
            "resourceMode": resource_mode,
            "incomingModelFamily": incoming_family or None,
            "previousModelFamily": previous_family,
            "residentRecipeReusable": resident_recipe_reusable,
            "resourceRecipeChanged": bool(
                previous_signature and incoming_signature and previous_signature != incoming_signature
            ),
            "availableRamBytes": available_ram,
            "availableVramBytes": available_vram,
            "cleanup": cleanup,
        }
        if allocator_refresh is not None:
            result['allocatorRefresh'] = allocator_refresh
        if cleanup is not None:
            self.queue_message(
                {
                    "type": "auto_resource_cleanup" if resource_mode == "auto" else "runtime_resource_cleanup",
                    "task_id": self.current_task.get("task_id") if self.current_task else None,
                    **self._current_run_identity_payload(),
                    **result,
                }
            )
        return result

    def _prepare_graph_loops(self, graph):
        raw_loops = graph.get("loops")
        if raw_loops in (None, []):
            return {"loops": [], "by_node": {}}
        if not isinstance(raw_loops, list):
            raise ValueError("Graph loops must be a list.")

        nodes = graph.get("nodes") if isinstance(graph.get("nodes"), dict) else {}
        paths = graph.get("paths") if isinstance(graph.get("paths"), list) else []
        global_order = []
        for path in paths:
            if not isinstance(path, list):
                continue
            for node_id in path:
                if node_id in nodes and node_id not in global_order:
                    global_order.append(node_id)

        prepared = []
        for position, item in enumerate(raw_loops):
            if not isinstance(item, dict):
                raise ValueError(f"Loop {position + 1} must be an object.")
            loop_id = str(item.get("id") or "").strip()
            if not loop_id:
                raise ValueError(f"Loop {position + 1} needs an id.")
            body_ids = [str(value) for value in item.get("bodyNodeIds") or []]
            body_ids = list(dict.fromkeys(body_ids))
            if not body_ids:
                raise ValueError(f"Loop {loop_id} needs at least one body node.")
            missing = [node_id for node_id in body_ids if node_id not in nodes]
            if missing:
                raise ValueError(f"Loop {loop_id} references missing body nodes: {', '.join(missing)}.")
            max_iterations = max(1, min(10000, int(item.get("maxIterations") or 100)))
            iterations = int(item.get("iterations") or 1)
            if iterations < 1 or iterations > max_iterations:
                raise ValueError(f"Loop {loop_id} iterations must be between 1 and its maximum of {max_iterations}.")
            ordered_body = [node_id for node_id in global_order if node_id in body_ids]
            if set(ordered_body) != set(body_ids):
                unresolved = sorted(set(body_ids) - set(ordered_body))
                raise ValueError(f"Loop {loop_id} body is not present in executable paths: {', '.join(unresolved)}.")

            input_id = str(item.get("inputNodeId") or "").strip() or None
            index_id = str(item.get("indexNodeId") or "").strip() or None
            item_id = str(item.get("itemNodeId") or "").strip() or None
            result_id = str(item.get("resultNodeId") or "").strip() or None
            for label, boundary_id in (
                ("input", input_id),
                ("index", index_id),
                ("items", item_id),
                ("result", result_id),
            ):
                if boundary_id and boundary_id not in body_ids:
                    raise ValueError(f"Loop {loop_id} {label} node must be inside its visual container.")
            if not result_id:
                raise ValueError(f"Loop {loop_id} needs one Loop Result node.")
            iteration_mode = str(item.get("iterationMode") or "count")
            if iteration_mode not in {"count", "collection"}:
                raise ValueError(f"Loop {loop_id} has unsupported iteration mode {iteration_mode!r}.")
            if iteration_mode == "collection" and not item_id:
                raise ValueError(f"Loop {loop_id} needs a Loop Items node in collection mode.")
            ordered_body = [node_id for node_id in ordered_body if node_id != result_id] + [result_id]

            body_set = set(body_ids)
            for target_id, target in nodes.items():
                if target_id in body_set and target_id != result_id:
                    for param in (target.get("params") or {}).values():
                        if isinstance(param, dict) and param.get("sourceId") == result_id:
                            raise ValueError(
                                f"Loop {loop_id} result cannot feed another node inside the same iteration; "
                                "use Loop Input for carried state."
                            )
                if target_id in body_set:
                    continue
                for param in (target.get("params") or {}).values():
                    if not isinstance(param, dict):
                        continue
                    source_id = param.get("sourceId")
                    if source_id in body_set and source_id != result_id:
                        raise ValueError(
                            f"Loop {loop_id} can only expose values through its Loop Result node; "
                            f"{target_id} reads directly from {source_id}."
                        )

            prepared_loop = {
                "id": loop_id,
                "body": ordered_body,
                "iterations": iterations,
                "max_iterations": max_iterations,
                "input_id": input_id,
                "index_id": index_id,
                "item_id": item_id,
                "result_id": result_id,
                "iteration_mode": iteration_mode,
                "carry": bool(item.get("carry", True)),
                "collect": bool(item.get("collect", True)),
                "durable": bool(item.get("durable", False)),
                "max_retries": max(0, min(10, int(item.get("maxRetries") or 0))),
            }
            prepared.append(prepared_loop)
        body_sets = {loop["id"]: set(loop["body"]) for loop in prepared}
        for index, loop in enumerate(prepared):
            for other in prepared[index + 1 :]:
                left = body_sets[loop["id"]]
                right = body_sets[other["id"]]
                overlap = left & right
                if overlap and not (left < right or right < left):
                    raise ValueError(
                        f"Loop {other['id']} overlaps another loop at: {', '.join(sorted(overlap))}. "
                        "Nested loop bodies must be strictly contained rather than partially overlapping."
                    )

        loops_by_id = {loop["id"]: loop for loop in prepared}
        for loop in prepared:
            supersets = [other for other in prepared if body_sets[loop["id"]] < body_sets[other["id"]]]
            parent = min(supersets, key=lambda item: len(body_sets[item["id"]])) if supersets else None
            loop["parent_id"] = parent["id"] if parent else None
            loop["child_by_node"] = {}
        for child in prepared:
            if not child["parent_id"]:
                continue
            parent = loops_by_id[child["parent_id"]]
            for node_id in child["body"]:
                parent["child_by_node"][node_id] = child

        root_by_node = {}
        for loop in prepared:
            root = loop
            while root["parent_id"]:
                root = loops_by_id[root["parent_id"]]
            for node_id in loop["body"]:
                root_by_node[node_id] = root
        return {"loops": prepared, "by_node": root_by_node, "loops_by_id": loops_by_id}

    def _durable_loop_checkpoint_path(self, loop, checkpoint_key):
        """Resolve one input-scoped checkpoint without exposing identity in its filename."""

        if not loop.get("durable"):
            return None
        runtime_hints = (self.current_task or {}).get("runtimeHints") or {}
        workflow_id = str(runtime_hints.get("workflowTabId") or "").strip()
        run_input_hash = str(runtime_hints.get("runInputHash") or "").strip()
        if not workflow_id or not run_input_hash:
            raise ValueError(
                f"Durable loop {loop['id']} needs workflowTabId and runInputHash runtime identity."
            )
        identity = json.dumps(
            [workflow_id, run_input_hash, checkpoint_key],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        data_dir = Path(getattr(self, "data_dir", "data")).resolve()
        return data_dir / "runtime" / "loop-checkpoints" / f"{digest}.json"

    @staticmethod
    def _durable_loop_asset(value):
        """Validate and normalize the retained-video value a durable loop may save."""

        if not isinstance(value, dict) or value.get("storage") != "file" or value.get("media_type") != "video":
            raise ValueError("Durable loops may checkpoint only retained file-backed video assets.")
        from modiff.media_assets import asset_root, coerce_video_asset

        asset = coerce_video_asset(value)
        path = Path(asset["path"]).resolve()
        try:
            path.relative_to(asset_root())
        except ValueError as exc:
            raise ValueError("Durable loop assets must be inside MoDiff's retained-media directory.") from exc
        projected = {
            key: asset[key]
            for key in (
                "schema_version",
                "asset_id",
                "storage",
                "path",
                "media_type",
                "width",
                "height",
                "fps",
                "frame_count",
                "duration_seconds",
                "task_id",
                "temporary",
                "pinned",
                "created_at",
                "updated_at",
                "source_asset_ids",
                "operation",
            )
            if key in asset
        }
        encoded = json.dumps(projected, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 65536:
            raise ValueError("Durable loop asset metadata exceeds the 64 KiB checkpoint limit.")
        return projected

    def _load_durable_loop_checkpoint(self, path, signature):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(f"Durable loop checkpoint {path.name} is unreadable.") from exc
        if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("signature") != signature:
            raise ValueError(f"Durable loop checkpoint {path.name} does not match this loop contract.")
        try:
            next_index = int(value["next_index"])
            collection = [self._durable_loop_asset(item) for item in value.get("collection") or []]
            carry_value = value.get("carry_value")
            carry_value = self._durable_loop_asset(carry_value) if carry_value is not None else None
            stopped = bool(value.get("stopped"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Durable loop checkpoint {path.name} contains unusable retained media.") from exc
        if next_index < 0 or next_index != len(collection):
            raise ValueError(f"Durable loop checkpoint {path.name} has inconsistent iteration metadata.")
        return {
            "signature": signature,
            "next_index": next_index,
            "collection": collection,
            "carry_value": carry_value,
            "stopped": stopped,
            "durable_path": path,
        }

    def _persist_durable_loop_checkpoint(self, checkpoint):
        path = checkpoint.get("durable_path")
        if path is None:
            return
        collection = [self._durable_loop_asset(item) for item in checkpoint["collection"]]
        carry_value = checkpoint.get("carry_value")
        carry_value = self._durable_loop_asset(carry_value) if carry_value is not None else None
        payload = {
            "schema_version": 1,
            "signature": checkpoint["signature"],
            "next_index": int(checkpoint["next_index"]),
            "collection": collection,
            "carry_value": carry_value,
            "stopped": bool(checkpoint["stopped"]),
            "updated_at": time.time(),
        }
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 8 * 1024 * 1024:
            raise ValueError("Durable loop checkpoint exceeds the 8 MiB metadata limit.")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary.write_text(encoded, encoding="utf-8")
            os.replace(temporary, path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def _clear_loop_checkpoints(self, task_id):
        checkpoints = self.__dict__.setdefault("_loop_checkpoints", {}).pop(str(task_id), {})
        for checkpoint in checkpoints.values():
            path = checkpoint.get("durable_path") if isinstance(checkpoint, dict) else None
            if isinstance(path, Path):
                path.unlink(missing_ok=True)

    def _loop_checkpoint(self, loop, *, iterations, scope=""):
        """Return a compatible in-process or retained-media checkpoint."""
        task_id = str((self.current_task or {}).get("task_id") or "session")
        checkpoints = self.__dict__.setdefault("_loop_checkpoints", {})
        if len(checkpoints) > 20:
            oldest_task = next(iter(checkpoints))
            if oldest_task != task_id:
                checkpoints.pop(oldest_task, None)
        task_checkpoints = checkpoints.setdefault(task_id, {})
        checkpoint_key = f"{scope}/{loop['id']}" if scope else loop["id"]
        checkpoint = task_checkpoints.get(checkpoint_key)
        signature = {
            "iteration_mode": loop["iteration_mode"],
            "iterations": int(iterations),
            "carry": bool(loop["carry"]),
            "collect": bool(loop["collect"]),
            "durable": bool(loop.get("durable")),
        }
        if not isinstance(checkpoint, dict) or checkpoint.get("signature") != signature:
            path = self._durable_loop_checkpoint_path(loop, checkpoint_key)
            checkpoint = self._load_durable_loop_checkpoint(path, signature) if path is not None else None
            if checkpoint is None:
                checkpoint = {
                    "signature": signature,
                    "next_index": 0,
                    "collection": [],
                    "carry_value": None,
                    "stopped": False,
                    "durable_path": path,
                }
            task_checkpoints[checkpoint_key] = checkpoint
        return checkpoint

    def _restore_loop_result(self, loop, nodes, sid, checkpoint):
        """Recreate the lightweight result boundary after a cache-clearing graph retry."""
        result_id = loop["result_id"]
        if result_id not in self.node_cache:
            result_node = nodes[result_id]
            work_module = import_module(f"{result_node['module']}.main")
            self.node_cache[result_id] = getattr(work_module, result_node["action"])(result_id)
        result_node = self.node_cache[result_id]
        result_node._sid = sid
        result_node.output = {
            "collection": list(checkpoint["collection"]) if loop["collect"] else [],
            "value": checkpoint["carry_value"],
            "stopped": bool(checkpoint["stopped"]),
        }
        return result_node

    def _execute_graph_loop(self, loop, nodes, sid, checkpoint_scope=""):
        iterations = loop["iterations"]
        if loop["iteration_mode"] == "collection":
            self.execute_node(
                loop["item_id"],
                nodes[loop["item_id"]],
                sid,
                param_overrides={"item_index": 0},
            )
            iterations = int(self.node_cache[loop["item_id"]].output.get("count") or 0)
            if iterations < 1:
                raise ValueError(f"Loop {loop['id']} cannot iterate an empty collection.")
            if iterations > loop["max_iterations"]:
                raise ValueError(
                    f"Loop {loop['id']} collection has {iterations} items, above its maximum of {loop['max_iterations']}."
                )
        checkpoint = self._loop_checkpoint(loop, iterations=iterations, scope=checkpoint_scope)
        collected = list(checkpoint["collection"])
        carry_value = checkpoint["carry_value"]
        stopped = bool(checkpoint["stopped"])
        completed_iterations = min(int(checkpoint["next_index"]), iterations)
        if completed_iterations:
            self.queue_message(
                {
                    "type": "progress",
                    "node": loop["id"],
                    "task_id": self.current_task.get("task_id") if self.current_task else None,
                    "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                    **self._current_run_identity_payload(),
                    "status": "running",
                    "phase": "loop",
                    "message": f"Resuming after {completed_iterations} completed iteration(s)",
                    "progress": int(completed_iterations / iterations * 100),
                    "current_step": completed_iterations,
                    "total_steps": iterations,
                }
            )
        for index in range(completed_iterations, iterations):
            if self.interrupt_flag:
                raise InterruptedError(f"Loop {loop['id']} was interrupted before iteration {index + 1}.")
            runtime_limit = ((self.current_task or {}).get("runtimeHints") or {}).get("maxRuntimeSeconds")
            started_at = (self.current_task or {}).get("started_at")
            if runtime_limit and started_at and time.time() - float(started_at) >= float(runtime_limit):
                raise TimeoutError(
                    f"Loop {loop['id']} reached the configured {int(runtime_limit)} second runtime limit."
                )
            self.queue_message(
                {
                    "type": "progress",
                    "node": loop["id"],
                    "task_id": self.current_task.get("task_id") if self.current_task else None,
                    "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                    **self._current_run_identity_payload(),
                    "status": "running",
                    "phase": "loop",
                    "message": f"Iteration {index + 1}/{iterations}",
                    "progress": int(index / iterations * 100),
                    "current_step": index + 1,
                    "total_steps": iterations,
                }
            )
            retry = 0
            while True:
                try:
                    executed_children = set()
                    for node_id in loop["body"]:
                        child_loop = loop.get("child_by_node", {}).get(node_id)
                        if child_loop is not None:
                            if child_loop["id"] not in executed_children:
                                child_scope = f"{checkpoint_scope}/{loop['id']}:{index}".strip("/")
                                self._execute_graph_loop(child_loop, nodes, sid, checkpoint_scope=child_scope)
                                executed_children.add(child_loop["id"])
                            continue
                        overrides = None
                        if node_id == loop["index_id"]:
                            overrides = {"index_value": index, "iteration_count": iterations}
                        elif node_id == loop["item_id"]:
                            overrides = {"item_index": index}
                        elif node_id == loop["input_id"] and index > 0 and loop["carry"]:
                            overrides = {"initial": carry_value}
                        self.execute_node(node_id, nodes[node_id], sid, param_overrides=overrides)
                    break
                except InterruptedError:
                    raise
                except Exception:
                    if retry >= loop["max_retries"]:
                        raise
                    retry += 1
                    for node_id in loop["body"]:
                        self._prune_prompt_cache_observations((node_id,))
                        self.node_cache.pop(node_id, None)
                    self.queue_message(
                        {
                            "type": "progress",
                            "node": loop["id"],
                            "task_id": self.current_task.get("task_id") if self.current_task else None,
                            "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                            **self._current_run_identity_payload(),
                            "status": "running",
                            "phase": "loop",
                            "message": f"Retrying iteration {index + 1}/{iterations} ({retry}/{loop['max_retries']})",
                            "progress": int(index / iterations * 100),
                            "current_step": index + 1,
                            "total_steps": iterations,
                        }
                    )

            result = self.node_cache[loop["result_id"]].output
            carry_value = result.get("value")
            collected.append(carry_value)
            stopped = bool(result.get("stopped"))
            completed_iterations = index + 1
            checkpoint.update(
                {
                    "next_index": completed_iterations,
                    "collection": list(collected),
                    "carry_value": carry_value,
                    "stopped": stopped,
                }
            )
            self._persist_durable_loop_checkpoint(checkpoint)
            if stopped:
                break

        result_node = self._restore_loop_result(loop, nodes, sid, checkpoint)
        result_node.output["collection"] = collected if loop["collect"] else []
        result_node.output["value"] = carry_value
        result_node.output["stopped"] = stopped
        self.queue_message(
            {
                "type": "progress",
                "node": loop["id"],
                "task_id": self.current_task.get("task_id") if self.current_task else None,
                "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                **self._current_run_identity_payload(),
                "status": "succeeded",
                "phase": "loop",
                "message": f"Completed {completed_iterations} iteration(s)",
                "progress": 100,
                "current_step": completed_iterations,
                "total_steps": iterations,
            }
        )
        return {"iterations": completed_iterations, "stopped": stopped, "collection": collected}

    def _capture_execution_process_state(self):
        """Capture process-wide RNG and Torch backend settings changed by a run."""

        state = {
            "python_random": random.getstate(),
            "python_hash_seed_present": "PYTHONHASHSEED" in os.environ,
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        }
        try:
            np = import_module("numpy")
            state["numpy_module"] = np
            state["numpy_random"] = np.random.get_state()
        except Exception:
            pass
        try:
            torch = import_module("torch")
            state["torch_module"] = torch
            get_rng_state = getattr(torch, "get_rng_state", None)
            if callable(get_rng_state):
                state["torch_rng"] = get_rng_state()
            deterministic_probe = getattr(torch, "are_deterministic_algorithms_enabled", None)
            if callable(deterministic_probe):
                state["torch_deterministic_algorithms"] = bool(deterministic_probe())
            warn_only_probe = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None)
            if callable(warn_only_probe):
                state["torch_deterministic_warn_only"] = bool(warn_only_probe())

            cuda = getattr(torch, "cuda", None)
            is_initialized = getattr(cuda, "is_initialized", None)
            get_cuda_rng = getattr(cuda, "get_rng_state_all", None)
            if callable(is_initialized) and is_initialized() and callable(get_cuda_rng):
                state["torch_cuda_rng"] = get_cuda_rng()

            cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
            if cudnn is not None:
                for name in ("benchmark", "deterministic", "allow_tf32"):
                    if hasattr(cudnn, name):
                        state[f"cudnn_{name}"] = getattr(cudnn, name)
            matmul = getattr(getattr(getattr(torch, "backends", None), "cuda", None), "matmul", None)
            if matmul is not None and hasattr(matmul, "allow_tf32"):
                state["cuda_matmul_allow_tf32"] = matmul.allow_tf32
        except Exception:
            pass
        return state

    def _restore_execution_process_state(self, state, graph):
        try:
            random.setstate(state["python_random"])
            if state.get("python_hash_seed_present"):
                os.environ["PYTHONHASHSEED"] = state.get("python_hash_seed") or ""
            else:
                os.environ.pop("PYTHONHASHSEED", None)

            np = state.get("numpy_module")
            if np is not None and "numpy_random" in state:
                np.random.set_state(state["numpy_random"])

            torch = state.get("torch_module")
            if torch is None:
                return
            set_rng_state = getattr(torch, "set_rng_state", None)
            if callable(set_rng_state) and "torch_rng" in state:
                set_rng_state(state["torch_rng"])
            set_cuda_rng = getattr(getattr(torch, "cuda", None), "set_rng_state_all", None)
            if callable(set_cuda_rng) and "torch_cuda_rng" in state:
                set_cuda_rng(state["torch_cuda_rng"])

            deterministic = state.get("torch_deterministic_algorithms")
            deterministic_setter = getattr(torch, "use_deterministic_algorithms", None)
            if deterministic is not None and callable(deterministic_setter):
                deterministic_setter(
                    deterministic,
                    warn_only=bool(state.get("torch_deterministic_warn_only", False)),
                )
            cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
            if cudnn is not None:
                for name in ("benchmark", "deterministic", "allow_tf32"):
                    key = f"cudnn_{name}"
                    if key in state:
                        setattr(cudnn, name, state[key])
            matmul = getattr(getattr(getattr(torch, "backends", None), "cuda", None), "matmul", None)
            if matmul is not None and "cuda_matmul_allow_tf32" in state:
                matmul.allow_tf32 = state["cuda_matmul_allow_tf32"]

            runtime_hints = graph.get("runtimeHints") if isinstance(graph, dict) else None
            cuda_index = self._cuda_index_from_runtime_hints(runtime_hints)
            cuda = getattr(torch, "cuda", None)
            if cuda_index is not None and callable(getattr(cuda, "set_per_process_memory_fraction", None)):
                cuda.set_per_process_memory_fraction(1.0, cuda_index)
        except Exception as exc:
            logger.warning("Could not fully restore process-wide execution settings: %s", exc)

    def execute_graph(self, graph):
        # A queued optional Preview may become inactive before its callback.
        # Mint preservation on the actual lease before any first-use refusal;
        # readiness failure must never authorize historical global eviction.
        from modiff.ancillary_owner_lifecycle import observe_claimed_attempt
        from modiff.ancillary_execution import validate_execution_purpose
        observe_claimed_attempt(self, graph)
        validate_execution_purpose(graph, getattr(self, 'modules', None))
        assert_optional_runtime_ready(graph_optional_runtime_requirement(graph))
        with prevent_idle_sleep():
            process_state = self._capture_execution_process_state()
            try:
                from modiff.custom_sample import SampleGraph, execute_sample
                if isinstance(graph, SampleGraph):
                    return execute_sample(self, graph, self._execute_graph)
                return self._execute_graph(graph)
            finally:
                self._restore_execution_process_state(process_state, graph)

    def _execute_graph(self, graph):
        from modiff.ancillary_owner_lifecycle import observe_claimed_attempt, owner_scope
        observe_claimed_attempt(self, graph)
        from modiff.ancillary_execution import validate_execution_purpose
        purpose = validate_execution_purpose(graph, getattr(self, 'modules', None))
        from modiff.native_component_lora import native_component_graph_scope, preflight_component_graph
        source = getattr(self, 'backend_source_identity', {})
        fingerprint = source.get('fingerprint') if isinstance(source, dict) else None
        with owner_scope(self, graph, purpose), native_component_graph_scope(graph, fingerprint):
            preflight_component_graph(self, graph)
            return self._execute_graph_inner(graph)

    def _execute_graph_inner(self, graph):
        from modiff.ancillary_owner_lifecycle import active_preview, before_node, record_dispatched_owner, finish_preview, preview_execution_paths, bind_preview_auto_plan
        if "servicePackage" in graph:
            self._validate_service_graph(graph)
        sid = graph["sid"]
        nodes = graph["nodes"]
        # API paths share ancestor prefixes. Visit each outer graph node once
        # per attempt, retaining mutable outputs (notably Generators) across
        # consumers. The existing loop executor still owns repeated body calls.
        paths = [list(dict.fromkeys(node_id for path in graph["paths"] for node_id in path))]
        paths = preview_execution_paths(self, paths)
        self._active_graph_node_ids = set(nodes)
        self._workflow_auto_resolved_fields = {}
        self._workflow_auto_allocator_budget = {'used': False}
        prepared_data_nodes = set()
        graph_loops = self._prepare_graph_loops(graph)

        graph_execution_time = time.time()
        base_runtime_hints = self._coerce_runtime_hints(graph.get("runtimeHints"))
        workflow_auto_plan = None
        if base_runtime_hints and "workflowAutoPlan" in base_runtime_hints:
            receipt = base_runtime_hints["workflowAutoPlan"]
            if receipt["graphHash"] != workflow_graph_hash(graph):
                raise self._auto_resource_contract_error("The workflow changed after Auto planning. Plan the current graph again.")
            workflow_auto_plan = self._build_workflow_auto_plan(graph, dispatch=True)
            workflow_auto_plan, cache_preparation = self._prepare_workflow_auto_cache(graph, workflow_auto_plan)
            if workflow_auto_plan.get("requiresPreparation") and workflow_auto_plan["canAutoRun"]:
                workflow_auto_plan, prepared_data_nodes = self._prepare_workflow_auto_data(graph, workflow_auto_plan)
                workflow_auto_plan, data_cache_preparation = self._prepare_workflow_auto_cache(graph, workflow_auto_plan, prepared_data_nodes)
                cache_preparation = data_cache_preparation or cache_preparation
            if prepared_data_nodes and workflow_auto_plan["canAutoRun"] and workflow_auto_plan["patches"]:
                changes = {(item["nodeId"], item["field"]): item["value"] for item in workflow_auto_plan["patches"]}
                for group in receipt.get("resourceControlGroups", []):
                    if not any((item["nodeId"], item["field"]) in changes for item in group):
                        continue
                    values = []
                    for item in group:
                        param = nodes.get(item["nodeId"], {}).get("params", {}).get(item["field"])
                        if param is None or param.get("sourceId"):
                            raise self._auto_resource_contract_error("A computed Auto plan would change a shared control outside this run scope.")
                        values.append(changes.get((item["nodeId"], item["field"]), param.get("value")))
                    if any(value != values[0] for value in values):
                        raise self._auto_resource_contract_error("A computed Auto plan requires conflicting values on one shared resource control.")
                updates = []
                for item in workflow_auto_plan["patches"]:
                    param = nodes[item["nodeId"]]["params"][item["field"]]
                    if param.get("sourceId"):
                        raise self._auto_resource_contract_error("Auto cannot replace a connected resource control.")
                    updates.append({**item, "previousValue": param.get("value")})
                    param["value"] = item["value"]
                    workflow_auto_plan.setdefault("resolvedFields", {}).setdefault(item["nodeId"], {})[item["field"]] = item["value"]
                if workflow_graph_hash(graph) != workflow_auto_plan["plannedGraphHash"]:
                    raise self._auto_resource_contract_error("Computed Auto resource updates changed an unplanned field.")
                workflow_auto_plan["appliedUpdates"] = updates
                workflow_auto_plan["patches"] = []
                receipt["graphHash"] = workflow_auto_plan["plannedGraphHash"]
                self.queue_message({"type": "auto_resource_plan_applied", "sid": sid,
                    "task_id": self.current_task.get("task_id") if self.current_task else None,
                    **self._current_run_identity_payload(), "resourceUpdates": updates,
                    "updatedNodes": sorted({item["nodeId"] for item in updates}),
                    "message": "Auto applied resource settings for the computed inputs. Model and creative controls were preserved."})
            self._workflow_auto_resolved_fields = workflow_auto_plan.get("resolvedFields", {})
            if not workflow_auto_plan["canAutoRun"] or workflow_auto_plan["patches"]:
                changes = [f"{item['nodeId']}.{item['field']} = {item['value']}" for item in workflow_auto_plan["patches"]]
                raise self._auto_resource_contract_error("Workflow Auto needs a fresh plan: " + "; ".join(workflow_auto_plan["issues"] or changes or ["resource settings changed"]))
        assert_studio_execution_graph(graph, base_runtime_hints)
        if base_runtime_hints and base_runtime_hints.get("resourceMode") == "auto" and workflow_auto_plan is None:
            raise self._auto_resource_contract_error(
                "A whole-workflow Auto plan is required before execution. Plan the current graph again or select Custom memory.",
                code="workflow_auto_plan_required",
            )
        if workflow_auto_plan is not None:
            bind_preview_auto_plan(self, workflow_auto_plan)
        if isinstance(base_runtime_hints, dict):
            self._bind_controlled_artifact_receipts(graph, base_runtime_hints)
            base_runtime_hints["loaderContract"] = self._graph_loader_contract(nodes)
            graph["runtimeHints"] = deepcopy(base_runtime_hints)
        from modiff.diffusers_pipeline_mutations import (
            cleanup_hints_without_owned_mutations,
            inspect_direct_pipeline_mutations,
        )
        direct_mutation_policies = inspect_direct_pipeline_mutations(graph, self.modules)
        self._direct_pipeline_mutation_policies = direct_mutation_policies
        mutation_preparation = self._prepare_direct_pipeline_owner_policies(graph, direct_mutation_policies)
        cleanup_runtime_hints = self._runtime_cleanup_hints_for_graph(nodes, base_runtime_hints)
        cleanup_runtime_hints = cleanup_hints_without_owned_mutations(cleanup_runtime_hints, direct_mutation_policies)
        if workflow_auto_plan is not None:
            # Reuse the existing cache-switch/pressure cleanup. Resource identity
            # excludes prompts, seeds and placement, so unchanged model owners
            # remain reusable across runs of an edited creative workload.
            owners = [{"nodeId": item["nodeId"], "repository": item["repository"], "candidateId": item["candidateId"],
                       "settings": {key: item["settings"].get(key) for key in ("device", "dtype", "offloadMode", "autoOffload", "quantizationMode")}}
                      for item in workflow_auto_plan["loaders"]]
            resource_identity = hashlib.sha256(json.dumps({"owners": owners, "adapters": workflow_auto_plan["adapters"]}, sort_keys=True).encode()).hexdigest()
            cleanup_runtime_hints = {"resourceMode": "auto", "modelType": "workflow", "loaderContract": self._graph_loader_contract(nodes),
                                     "resourcePlan": {"modelType": "workflow", "artifact": resource_identity,
                                                      "requirements": {"minimum": workflow_auto_plan["requirements"]}}}
        owner_schedule = workflow_auto_plan.get("schedule") if workflow_auto_plan else None
        if workflow_auto_plan:
            logger.info("Workflow Auto strategy: %s, %s owners, requirements %s", workflow_auto_plan["strategy"],
                        len(workflow_auto_plan["loaders"]), workflow_auto_plan["requirements"])
        if owner_schedule:
            if active_preview(self):
                raise self._auto_resource_contract_error('A declared Preview cannot enter global owner-schedule cleanup.')
            # Start the planned lifetime from an empty model cache. Prior-run
            # owners must not occupy slots reserved for this schedule.
            prepared_cache = {key: self.node_cache[key] for key in prepared_data_nodes if key in self.node_cache}
            self._runtime_gpu_cleanup_idle()
            self.node_cache.update(prepared_cache)
            del prepared_cache
            paths = [owner_schedule["executionOrder"]]
            if self.current_task:
                self.current_task["workflowAutoSchedule"] = deepcopy(owner_schedule)
        prepared_cache = {key: self.node_cache[key] for key in prepared_data_nodes if key in self.node_cache}
        policy_preparation = self._prepare_workflow_auto_owner_policies(graph, workflow_auto_plan, prepared_data_nodes) if workflow_auto_plan and not owner_schedule and not active_preview(self) else None
        runtime_preparation = None if active_preview(self) else self._prepare_auto_runtime_for_graph(cleanup_runtime_hints)
        if mutation_preparation:
            runtime_preparation = {**(runtime_preparation or {}), 'performed': True,
                'residentRecipeReusable': False,
                'reasons': [*(runtime_preparation or {}).get('reasons', []), 'direct pipeline mutation policy changed'],
                'mutationPreparation': mutation_preparation}
        if policy_preparation:
            runtime_preparation = {**(runtime_preparation or {}), 'performed': True,
                'resourceRecipeChanged': True, 'residentRecipeReusable': False,
                'reasons': [*(runtime_preparation or {}).get('reasons', []), 'native model owner policy changed'],
                'policyPreparation': policy_preparation}
        if prepared_cache:
            self.node_cache.update(prepared_cache)
        del prepared_cache
        if workflow_auto_plan is not None:
            if (runtime_preparation or {}).get("performed") or owner_schedule:
                # Cleanup can invalidate a warm-owner credit. Replan after it,
                # using the already executed data suppliers, before any model.
                from modiff.workflow_auto_values import RUNTIME_VALUES
                values = {(key, field): value for key in prepared_data_nodes
                          for field, value in self.node_cache[key].output.items()}
                token = RUNTIME_VALUES.set(values)
                try:
                    refreshed = self._build_workflow_auto_plan(graph, dispatch=True)
                finally:
                    RUNTIME_VALUES.reset(token)
                if not refreshed["canAutoRun"] or refreshed["patches"] or refreshed.get("requiresCachePreparation"):
                    raise self._auto_resource_contract_error("Auto memory changed after cache preparation: " + "; ".join(refreshed["issues"] or ["the selected resource settings need a fresh plan"]))
                if owner_schedule:
                    refreshed.update(schedule=owner_schedule, strategy="dependency_order_release_owners")
                if workflow_auto_plan.get("appliedUpdates"):
                    refreshed["appliedUpdates"] = workflow_auto_plan["appliedUpdates"]
                workflow_auto_plan = refreshed
            runtime_preparation = {**(runtime_preparation or {}), "workflowAuto": {
                "strategy": workflow_auto_plan["strategy"], "schedule": owner_schedule,
                "cachePreparation": cache_preparation,
                "reusedOwnerIds": workflow_auto_plan.get("reusedOwnerIds", []),
                "preparedDataNodes": sorted(prepared_data_nodes), "resolvedFields": workflow_auto_plan.get("resolvedFields", {}),
                "appliedUpdates": workflow_auto_plan.get("appliedUpdates", []),
                "releases": [],
            }}
        if self.current_task and runtime_preparation is not None:
            self.current_task["runtimePreparation"] = runtime_preparation
        # A complete Auto plan grants one attempt. Primary-model retry recipes
        # cannot reconfigure a combined graph without a fresh whole-scope plan.
        retry_plans = self._coerce_retry_plan_list(base_runtime_hints) if workflow_auto_plan is None and not active_preview(self) else []
        retry_history = []
        deterministic_receipt = None
        attempt_index = 0
        retry_plan_index = -1

        while True:
            if self.current_task:
                self.current_task["attempt_index"] = attempt_index
                self.current_task.pop("attentionObservations", None)
                self.current_task["progress"] = 0
            runtime_hints = deepcopy(base_runtime_hints) if base_runtime_hints else None
            active_retry_plan = (
                retry_plans[retry_plan_index]
                if retry_plan_index >= 0 and retry_plan_index < len(retry_plans)
                else None
            )
            if self.current_task and runtime_hints is not None:
                self.current_task["runtimeHints"] = runtime_hints
            if runtime_hints and active_retry_plan is None and attempt_index == 0:
                if workflow_auto_plan is None:
                    self._assert_auto_resource_candidate_ready(runtime_hints)
                auto_plan = runtime_hints.get("autoResourcePlan")
                # The complete plan already owns resource settings. A primary
                # Studio candidate describes one model, not the whole graph.
                if isinstance(auto_plan, dict) and workflow_auto_plan is None:
                    proven = self._auto_resource_candidate_is_proven(auto_plan)
                    # Every Auto plan must address one exact visible loader,
                    # even when qualification is still advisory.  Simulate
                    # unproven plans on a copy so validation cannot mutate the
                    # user's graph.
                    target_graph = graph if proven else deepcopy(graph)
                    updated_nodes = self._apply_resource_retry_plan_to_graph(target_graph, auto_plan)
                    if proven and updated_nodes:
                        self.queue_message(
                            {
                                "type": "auto_resource_plan_applied",
                                "sid": sid,
                                "task_id": self.current_task.get("task_id") if self.current_task else None,
                                "attempt": attempt_index,
                                "attempt_index": attempt_index,
                                "candidateId": auto_plan.get("id"),
                                "updatedNodes": updated_nodes,
                                "message": "Applied the proven Auto resource plan before execution.",
                            }
                        )
            if runtime_hints and active_retry_plan:
                updated_nodes = self._apply_resource_retry_plan_to_graph(graph, active_retry_plan)
                retry_mode = active_retry_plan.get("offloadMode")
                if isinstance(retry_mode, str):
                    runtime_hints["offloadMode"] = retry_mode
                    runtime_hints["autoOffload"] = retry_mode != OFFLOAD_MODE_NONE
                    runtime_hints["offloadDiskPath"] = (
                        "data/offload/diffusers" if retry_mode == OFFLOAD_MODE_GROUP_DISK else None
                    )
                if isinstance(active_retry_plan.get("modelRepo"), str):
                    runtime_hints["modelRepo"] = active_retry_plan["modelRepo"]
                    runtime_hints["resolvedModelRepo"] = active_retry_plan["modelRepo"]
                if isinstance(active_retry_plan.get("resolvedArtifact"), str):
                    runtime_hints["resolvedArtifact"] = active_retry_plan["resolvedArtifact"]
                elif isinstance(active_retry_plan.get("modelRepo"), str):
                    runtime_hints["resolvedArtifact"] = active_retry_plan["modelRepo"]
                if isinstance(active_retry_plan.get("executionPath"), str):
                    runtime_hints["executionPath"] = active_retry_plan["executionPath"]
                if isinstance(active_retry_plan.get("quantizationMode"), str):
                    runtime_hints["quantizationMode"] = active_retry_plan["quantizationMode"]
                if isinstance(active_retry_plan.get("quantizedComponents"), list):
                    runtime_hints["quantizedComponents"] = [
                        str(item) for item in active_retry_plan["quantizedComponents"]
                    ]
                runtime_hints["resourceRetryAttempt"] = attempt_index
                runtime_hints["resourceRetryHistory"] = retry_history
                plan = runtime_hints.get("resourcePlan")
                if isinstance(plan, dict):
                    plan["activeRetryPlan"] = self._sanitize_retry_plan_for_hints(active_retry_plan)
                    if isinstance(retry_mode, str):
                        plan["offloadMode"] = retry_mode
                        plan["autoOffload"] = retry_mode != OFFLOAD_MODE_NONE
                retry_message = (
                    f"Retrying with validated resource plan {retry_plan_index + 1} "
                    f"after {retry_history[-1]['errorCode'] if retry_history else 'resource pressure'}."
                )
                retry_progress = self.record_node_progress(
                    {
                        "type": "progress",
                        "node": self.current_task.get("current_node") if self.current_task else None,
                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                        "attempt_index": attempt_index,
                        **self._current_run_identity_payload(),
                        "status": "running",
                        "phase": "retry",
                        "message": retry_message,
                        "progress": -1,
                    }
                )
                self.queue_message(retry_progress)
                self.queue_message(
                    {
                        "type": "resource_retry",
                        "sid": sid,
                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                        "attempt": attempt_index,
                        "attempt_index": attempt_index,
                        "offloadMode": retry_mode,
                        "retryPlan": self._sanitize_retry_plan_for_hints(active_retry_plan),
                        "updatedNodes": updated_nodes,
                        "message": retry_message,
                        "history": retry_history,
                    }
                )

            runtime_budget = self._apply_cuda_runtime_budget(runtime_hints)
            deterministic = self._apply_deterministic_mode(graph)
            if deterministic is not None:
                deterministic_receipt = deterministic
            runtime_fingerprint = self._runtime_fingerprint()
            if self.current_task:
                self.current_task["runtimeFingerprint"] = runtime_fingerprint.get("fingerprint")
                if deterministic is not None:
                    self.current_task["deterministicMode"] = deterministic
                self.current_task["runtimeHints"] = runtime_hints
                self.current_task["runtimeBudget"] = runtime_budget

            decode_plan = None
            active_paths = paths
            recovery_request = (self.current_task or {}).get("decode_recovery")
            if recovery_request:
                from modiff.material_decode_recovery import prepare_retry
                decode_plan = prepare_retry(self, graph, recovery_request, runtime_fingerprint["fingerprint"])
                active_paths = [decode_plan["path"]]
                self.current_task["decodeRecoverySettings"] = {
                    "originalVaeTiling": decode_plan["originalTiling"],
                    "requestedVaeTiling": decode_plan["tiling"],
                }
                runtime_preparation = {**(runtime_preparation or {}), "decodeRecovery": {
                    "sourceTaskId": recovery_request["sourceTaskId"],
                    "reusedStage": "denoise",
                    **self.current_task["decodeRecoverySettings"],
                }}
                self.current_task["runtimePreparation"] = runtime_preparation

            if deterministic:
                self.queue_message(
                    {
                        "type": "deterministic_execution",
                        "sid": sid,
                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                        "attempt_index": attempt_index,
                        "deterministicMode": deterministic,
                        "runtimeFingerprint": runtime_fingerprint,
                    }
                )

            node_weights = {
                id: node_execution_weight(nodes[id].get("module", ""), nodes[id].get("action", ""))
                for path in active_paths
                for id in path
                if id in nodes
            }
            total_task_weight = sum(node_weights.values()) or 1
            task_progress = 0.0
            attempt_wall_start = time.time()
            attempt_started_at = time.monotonic()
            host_start = None
            if (runtime_hints or {}).get('verifyAttention') is True:
                from modiff.attention_observation import sample_host_resources
                host_start = sample_host_resources()
            self._reset_runtime_measurement()
            cached_generation = False
            executed_loops = set()
            execution_index = -1

            try:
                for path in active_paths:
                    for id in path:
                        execution_index += 1
                        if self.interrupt_flag:
                            if self.current_task:
                                self.current_task["interrupt_requested"] = True
                            return

                        before_node(self, id)
                        if self.current_task:
                            node = nodes.get(id, {})
                            module = node.get("module", "")
                            action = node.get("action", "")
                            node_started_at = time.time()
                            next_phase = node_execution_phase(module, action)
                            prior_phase = self.current_task.get("phase")
                            prior_phase_started_at = self.current_task.get("_phase_started_at")
                            phase_timings = self.current_task.setdefault("phase_timings", {})
                            if (
                                prior_phase
                                and prior_phase != next_phase
                                and isinstance(phase_timings, dict)
                                and isinstance(prior_phase_started_at, (int, float))
                            ):
                                phase_timings[prior_phase] = float(phase_timings.get(prior_phase, 0.0)) + max(
                                    0.0, node_started_at - float(prior_phase_started_at)
                                )
                            self.current_task.update(
                                {
                                    "updated_at": node_started_at,
                                    "last_heartbeat_at": node_started_at,
                                    "current_node": id,
                                    "current_node_name": f"{module}.{action}",
                                    "node_progress": -1,
                                    "phase": next_phase,
                                    "_phase_started_at": node_started_at,
                                    "message": node_execution_message(module, action, next_phase),
                                    "current_step": None,
                                    "total_steps": None,
                                    "component": None,
                                    "shard_current": None,
                                    "shard_total": None,
                                    "elapsed_seconds": None,
                                    "average_step_seconds": None,
                                    "eta_seconds": None,
                                    "completed_progress": task_progress,
                                    "current_node_weight": node_weights.get(id, 1.0) / total_task_weight * 100,
                                }
                            )
                            self._persist_supervisor_queue_state(force=True)
                        if owner_schedule:
                            from modiff.workflow_auto_lifecycle import assert_next_owner_capacity
                            for owner in owner_schedule["owners"]:
                                if owner["first"] == execution_index:
                                    assert_next_owner_capacity(self, owner)
                        elif workflow_auto_plan and not active_preview(self):
                            # Auxiliary models allocate after their upstream
                            # generation. Recheck current memory at this boundary
                            # even when retaining the diffusion owner was viable
                            # at submission. Only an exact, still-live loader
                            # cache hit can remove its measured weight demand;
                            # projected reclamation is never available memory.
                            from modiff.workflow_auto_lifecycle import assert_next_owner_capacity
                            for owner in workflow_auto_plan["loaders"]:
                                if owner["nodeId"] == id and owner.get("resourceOwnerKind") == "auxiliary_model":
                                    requirements = dict(owner["requirements"])
                                    if id in workflow_auto_plan.get("reusedOwnerIds", ()):
                                        cached = self._workflow_auto_cache_snapshot().get("owners", {}).get(id, {})
                                        if cached.get("cacheKey") == owner.get("cacheKey"):
                                            for key in ("systemRamBytes", "vramBytes"):
                                                measured = cached.get(key)
                                                if type(measured) is int and measured > 0:
                                                    requirements[key] -= min(requirements[key], measured)
                                    assert_next_owner_capacity(self, {
                                        "ownerId": id, "requirements": requirements,
                                        "capacityRequirements": owner["capacityRequirements"],
                                        "workingMemoryPolicy": owner["workingMemoryPolicy"],
                                        "device": owner["settings"]["device"],
                                        "offloadMode": owner["settings"]["offloadMode"],
                                    })
                        graph_loop = graph_loops["by_node"].get(id)
                        if graph_loop is not None:
                            loop_id = graph_loop["id"]
                            if loop_id in executed_loops:
                                continue
                            self._execute_graph_loop(graph_loop, nodes, sid)
                            executed_loops.add(loop_id)
                        elif id not in prepared_data_nodes:
                            node = nodes[id]
                            if decode_plan and id == decode_plan["decodeId"]:
                                from modiff.material_decode_recovery import restored_decoder_node
                                node = restored_decoder_node(self, node, decode_plan)
                            from modiff.safetensors_streaming import streaming_cache_scope
                            with streaming_cache_scope(workflow_auto_plan, id):
                                if getattr(graph, "overrides", None):
                                    self.execute_node(id, node, sid, param_overrides=graph.overrides)
                                else:
                                    self.execute_node(id, node, sid)
                            if node["module"] == "modules.ModularDiffusers" and node["action"] == "ModelsLoader":
                                # Capture before Auto releases an owner and its loader diagnostics.
                                diagnostics = getattr(self.node_cache.get(id), "_loader_diagnostics", None) or {}
                                placement = diagnostics.get("weight_loading", {}).get("placement")
                                if placement:
                                    if runtime_preparation is None:
                                        runtime_preparation = {}
                                    runtime_preparation.setdefault("streamedWeights", {})[id] = dict(placement)
                                    if self.current_task:
                                        self.current_task["runtimePreparation"] = runtime_preparation
                            if node_execution_phase(node["module"], node["action"]) == "denoising":
                                cached_generation |= getattr(self.node_cache.get(id), "_cache_reason", None) in {
                                    "unchanged_inputs", "usage_changed"
                                }
                            if decode_plan and id == decode_plan["decodeId"]:
                                inputs = getattr(self.node_cache.get(id), "_execution_input_record", None)
                                tiling = (inputs or {}).get("fields", {}).get("vae_tiling", {}).get("value")
                                if type(tiling) is bool:
                                    self.current_task["decodeRecoverySettings"]["effectiveVaeTiling"] = tiling
                                    runtime_preparation["decodeRecovery"]["effectiveVaeTiling"] = tiling
                            record_dispatched_owner(self, id)
                            if workflow_auto_plan:
                                for owner in workflow_auto_plan["loaders"]:
                                    if owner["nodeId"] == id:
                                        self._record_workflow_auto_owner(owner)

                        if owner_schedule:
                            from modiff.workflow_auto_lifecycle import release_owner_caches
                            for event in owner_schedule["releases"]:
                                if event["afterIndex"] == execution_index:
                                    released = release_owner_caches(self, event, memory_manager)
                                    runtime_preparation["workflowAuto"]["releases"].append(released)
                                    self.queue_message({"type": "auto_resource_cleanup", "sid": sid, "performed": True, "reasons": ["completed model owners"],
                                                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                                                        **released})

                        # broadcast the task progress
                        if self.current_task:
                            task_progress += node_weights.get(id, 1.0) / total_task_weight * 100
                            self.current_task["progress"] = int(task_progress)
                            self.current_task["completed_progress"] = task_progress
                            self.current_task["node_progress"] = 100
                            self.current_task["updated_at"] = time.time()
                        self.queue_message(
                            {
                                "type": "task_progress",
                                "task_id": self.current_task["task_id"],
                                "attempt_index": self.current_task.get("attempt_index"),
                                **self._current_run_identity_payload(),
                                "progress": self.current_task["progress"],
                            }
                        )
            except Exception as e:
                classification = self._classify_exception(e)
                next_retry_plan_index = None
                pinned_retry_plan_indexes = []
                if classification["error_code"] != "cuda_context_poisoned":
                    next_retry_plan_index, pinned_retry_plan_indexes = self._next_applicable_retry_plan_index(
                        graph,
                        retry_plans,
                        retry_plan_index,
                        classification,
                    )
                can_retry = next_retry_plan_index is not None
                if not can_retry:
                    if pinned_retry_plan_indexes:
                        setattr(e, "modiff_error_code", "auto_retry_requires_override_approval")
                        setattr(e, "modiff_category", "auto_resource")
                        setattr(
                            e,
                            "modiff_recovery_hint",
                            "A safer Auto retry would change one or more pinned workflow fields. "
                            "Reset the conflicting field to Auto or change it explicitly, then retry.",
                        )
                        self.queue_message(
                            {
                                "type": "auto_retry_requires_approval",
                                "sid": sid,
                                "task_id": self.current_task.get("task_id") if self.current_task else None,
                                "attempt_index": attempt_index,
                                **self._current_run_identity_payload(),
                                "node": getattr(e, "modiff_node_id", None),
                                "message": getattr(e, "modiff_recovery_hint"),
                                "retryPlans": [
                                    self._sanitize_retry_plan_for_hints(retry_plans[index])
                                    for index in pinned_retry_plan_indexes
                                ],
                            }
                        )
                    raise

                retry_history.append(
                    {
                        "attempt": attempt_index,
                        "offloadMode": runtime_hints.get("offloadMode") if runtime_hints else None,
                        "retryPlan": self._sanitize_retry_plan_for_hints(active_retry_plan),
                        "category": classification.get("category"),
                        "errorCode": classification.get("error_code"),
                        "error": str(e) or type(e).__name__,
                        "node": getattr(e, "modiff_node_id", None),
                        "nodeName": getattr(e, "modiff_node_name", None),
                        "loaderDiagnostics": self._loader_diagnostics_snapshot(),
                        "nextRetryPlan": self._sanitize_retry_plan_for_hints(retry_plans[next_retry_plan_index]),
                    }
                )
                if runtime_hints is not None:
                    runtime_hints["resourceRetryLastError"] = str(e) or type(e).__name__
                    runtime_hints["resourceRetryLastCode"] = classification.get("error_code")
                    runtime_hints["resourceRetryHistory"] = retry_history
                    if self.current_task:
                        self.current_task["runtimeHints"] = runtime_hints

                cleanup_progress = self.record_node_progress(
                    {
                        "type": "progress",
                        "node": getattr(e, "modiff_node_id", None)
                        or (self.current_task.get("current_node") if self.current_task else None),
                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                        "attempt_index": attempt_index,
                        **self._current_run_identity_payload(),
                        "status": "running",
                        "phase": "cleanup",
                        "message": "Releasing failed-attempt model and accelerator caches before retry",
                        "progress": -1,
                    }
                )
                self.queue_message(cleanup_progress)
                self._release_exception_frames(e)
                cleanup = self._release_runtime_caches_for_retry()
                self.queue_message(
                    {
                        "type": "resource_retry_cleanup",
                        "sid": sid,
                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                        "attempt": attempt_index,
                        "attempt_index": attempt_index,
                        **cleanup,
                    }
                )
                attempt_index += 1
                retry_plan_index = next_retry_plan_index
                continue
            finally:
                sampled_memory = self._finish_mps_memory_sampling()

            # NodeBase/execute_node argument frames have unwound. A scoped
            # release failure must occur before completion is announced.
            finish_preview(self)
            # the graph has completed
            attempt_seconds = time.monotonic() - attempt_started_at
            attempt_wall_seconds = time.time() - attempt_wall_start
            runtime_measurement = self._runtime_measurement(elapsed_seconds=attempt_seconds)
            runtime_measurement.update(sampled_memory)
            host_measurement = {}
            if host_start is not None:
                from modiff.attention_observation import host_resource_measurement, sample_host_resources
                host_measurement = host_resource_measurement(host_start, sample_host_resources())
            # macOS monotonic time pauses during sleep. Compare only clocks
            # sampled around the same attempt, excluding queue and setup work.
            clock_gap = attempt_wall_seconds - attempt_seconds
            observations = (self.current_task or {}).get("attentionObservations") or []
            cached_generation |= any(row.get("status") == "cached" for row in observations)
            profiled = host_start is not None and bool(observations)
            if abs(clock_gap) >= 1.0:
                runtime_measurement["clockDiscontinuitySeconds"] = clock_gap
                optimization_receipts = []
            elif cached_generation or decode_plan or profiled:
                # Neither a partial run nor a profiler run is a new baseline.
                runtime_measurement["timingExcludedReason"] = (
                    "cached_generation" if cached_generation else "decode_recovery" if decode_plan else "attention_probe"
                )
                optimization_receipts = []
            else:
                self._record_auto_resource_success(runtime_hints, runtime_fingerprint, runtime_measurement)
                optimization_receipts = self._record_optimization_observations(
                    runtime_hints,
                    runtime_fingerprint,
                    runtime_measurement,
                    graph=graph,
                )
            if host_measurement:
                # Host availability describes this run; it never enters the
                # stable optimization qualification or resource-plan identity.
                runtime_measurement = {**runtime_measurement, 'hostResources': host_measurement}
            completed_at = time.time()
            if self.current_task:
                started_at = self.current_task.get("started_at")
                if isinstance(started_at, (int, float)):
                    runtime_measurement = {
                        **runtime_measurement,
                        "wallSeconds": max(0.0, completed_at - started_at),
                        "attemptWallSeconds": max(0.0, attempt_wall_seconds),
                    }
                self.current_task.update(
                    {
                        "runtimeFingerprint": runtime_fingerprint,
                        "resourceCandidateId": (
                            runtime_hints.get("autoResourceCandidateId") if isinstance(runtime_hints, dict) else None
                        ),
                        "runtimeMeasurement": runtime_measurement,
                        "optimizationReceiptIds": [item.get("id") for item in optimization_receipts],
                        "updated_at": completed_at,
                    }
                )
            task_id = str((self.current_task or {}).get("task_id") or "session")
            self._clear_loop_checkpoints(task_id)
            self.queue_message(
                {
                    "type": "graph_completed",
                    "sid": sid,
                    "task_id": self.current_task.get("task_id") if self.current_task else None,
                    **self._current_run_identity_payload(),
                    "executionTime": max(0.0, completed_at - graph_execution_time),
                    **({"attentionObservations": self.current_task["attentionObservations"]}
                       if self.current_task and "attentionObservations" in self.current_task else {}),
                    "runtimeFingerprint": runtime_fingerprint,
                    "deterministicMode": deterministic_receipt,
                    "runtimeHints": runtime_hints,
                    "runtimeBudget": runtime_budget,
                    "runtimeMeasurement": runtime_measurement,
                    "runtimePreparation": runtime_preparation,
                    "resourceRetryHistory": retry_history,
                }
            )
            return

    @staticmethod
    def _task_runtime_deadline_error(runtime_limit):
        try:
            normalized_limit = max(1, int(runtime_limit))
        except (TypeError, ValueError):
            normalized_limit = 1
        error = TimeoutError(
            f"Graph execution reached its configured {normalized_limit} second runtime limit."
        )
        setattr(error, "modiff_error_code", "runtime_deadline_exceeded")
        setattr(error, "modiff_category", "execution")
        setattr(
            error,
            "modiff_recovery_hint",
            "Use a qualified accelerator or select a smaller bounded recipe before retrying.",
        )
        return error

    def _schedule_task_runtime_deadline(self, task_id, runtime_hints):
        if not self.current_task or self.current_task.get("name") != "Graph execution":
            return None
        runtime_limit = runtime_hints.get("maxRuntimeSeconds") if isinstance(runtime_hints, dict) else None
        if not isinstance(runtime_limit, (int, float)) or isinstance(runtime_limit, bool) or runtime_limit <= 0:
            return None
        started_at = self.current_task.get("started_at")
        elapsed = max(0.0, time.time() - float(started_at)) if isinstance(started_at, (int, float)) else 0.0
        delay = max(0.0, float(runtime_limit) - elapsed)
        return self.loop.call_later(
            delay,
            self._task_runtime_deadline_reached,
            task_id,
            int(runtime_limit),
        )

    def _task_runtime_deadline_reached(self, task_id, runtime_limit):
        current = self.current_task if isinstance(self.current_task, dict) else {}
        if current.get("task_id") != task_id or current.get("interrupt_requested"):
            return
        error = self._task_runtime_deadline_error(runtime_limit)
        failure_payload = self._exception_payload(
            error,
            task_id=task_id,
            sid=current.get("sid"),
            node_id=current.get("current_node"),
            node_name=current.get("current_node_name"),
            traceback_text=None,
        )
        self.interrupt_flag = True
        current.update(
            {
                "interrupt_requested": True,
                "interrupt_reason": "runtime_deadline",
                "runtime_deadline_seconds": int(runtime_limit),
                "runtime_deadline_failure": failure_payload,
                "updated_at": time.time(),
                "phase": "stopping",
                "message": str(error),
            }
        )
        for node in self.node_cache.values():
            node._interrupt = True
            active_pipeline = getattr(node, "_active_pipeline", None)
            if active_pipeline is not None and hasattr(active_pipeline, "_interrupt"):
                active_pipeline._interrupt = True
        self._persist_supervisor_queue_state(force=True)
        self.queue_message(
            {
                "type": "task_progress",
                "task_id": task_id,
                **self._current_run_identity_payload(),
                "status": "running",
                "phase": "stopping",
                "progress": current.get("progress", 0),
                "message": str(error),
                "category": failure_payload["category"],
                "error_code": failure_payload["error_code"],
                "recovery_hint": failure_payload["recovery_hint"],
            }
        )
        self._schedule_forced_restart_if_still_running(task_id)

    async def stop_execution(self, request):
        # Separate route so that a client talking to an older server cannot
        # accidentally issue an unscoped Stop by passing an unknown query key.
        target = getattr(request, "match_info", {}).get("task_id")
        sample = getattr(request, "query", {}).get("sample")
        if (target is not None or sample is not None) and (
            not self.current_task or self.queued_tasks
            or (target is not None and self.current_task["task_id"] != target)
            or (sample is not None and (
                self.current_task["task_id"] != sample or not hasattr(self.task_graphs.get(sample), "sample")
            ))
        ):
            return web.json_response({"error": True, "message": "Cannot stop a different run or clear other queued work."}, status=409)
        # check if there is a current task or any queued task
        if not self.current_task and not self.queued_tasks:
            return web.json_response(
                {
                    "error": True,
                    "message": "Nothing to do. No task is currently running or queued.",
                }
            )

        if self.interrupt_flag:
            return web.json_response(
                {
                    "error": True,
                    "message": "Execution is already set for interruption.",
                }
            )

        cancelled_queued = []
        cancelled_messages = []
        for task_id, task in list(self.queued_tasks.items()):
            self.queued_tasks.pop(task_id, None)
            terminal_entry = self._record_queued_cancellation(task_id, task)
            cancelled_queued.append(task_id)
            cancelled_messages.append(
                {
                    "type": "task_cancelled",
                    "task_id": task_id,
                    **self._run_identity_payload(task.get("runtimeHints")),
                    "status": "cancelled",
                    "message": terminal_entry["message"],
                    "completed_at": terminal_entry["completed_at"],
                    "recent": compact_task_history(self.recent_tasks),
                }
            )

        if not self.current_task:
            self.interrupt_flag = False
            self._persist_supervisor_queue_state(force=True)
            await self._publish_queued_cancellations(cancelled_messages)
            return web.json_response(
                {
                    "error": False,
                    "message": f"Cancelled {len(cancelled_queued)} queued task(s).",
                    "cancelled_queued_task_ids": cancelled_queued,
                    "cleanup_pending": False,
                }
            )

        self.interrupt_flag = True
        if self.current_task:
            self.current_task["interrupt_requested"] = True
            self.current_task["updated_at"] = time.time()
            self.current_task["phase"] = "stopping"
            self.current_task["message"] = "Stopping and releasing runtime resources"
            self._persist_supervisor_queue_state(force=True)
            self.queue_message(
                {
                    "type": "task_progress",
                    "task_id": self.current_task.get("task_id"),
                    **self._current_run_identity_payload(),
                    "status": "running",
                    "phase": "stopping",
                    "progress": self.current_task.get("progress", 0),
                    "message": self.current_task["message"],
                }
            )

        # set the interrupt flag for all the nodes in the cache
        for node in self.node_cache:
            self.node_cache[node]._interrupt = True
            active_pipeline = getattr(self.node_cache[node], "_active_pipeline", None)
            if active_pipeline is not None and hasattr(active_pipeline, "_interrupt"):
                active_pipeline._interrupt = True

        active_task_id = self.current_task.get("task_id")
        hard_restart_after_ms = self._schedule_forced_restart_if_still_running(active_task_id)
        # Mark the active owner interrupted and arm its existing deadline before
        # awaiting history work; queued cancellation never delays that policy.
        await self._publish_queued_cancellations(cancelled_messages)
        return web.json_response(
            {
                "error": False,
                "message": (
                    "Execution is stopping. Runtime resources will be released before the queue can advance."
                    if hard_restart_after_ms is None
                    else "Execution is stopping. If the active model call does not return promptly, "
                    "MoDiff will restart its backend worker to release RAM and VRAM."
                ),
                "task_id": active_task_id,
                "cancelled_queued_task_ids": cancelled_queued,
                "cleanup_pending": True,
                "hard_restart_scheduled": hard_restart_after_ms is not None,
                "hard_restart_after_ms": hard_restart_after_ms,
            }
        )

    def _schedule_forced_restart_if_still_running(self, task_id):
        """Escalate cooperative cancellation by replacing the supervised worker."""
        if not task_id or os.environ.get("MODIFF_WORKER_SUPERVISED") != "1":
            return None
        try:
            grace_seconds = max(0.25, float(os.environ.get("MODIFF_HARD_CANCEL_GRACE_SECONDS", "2")))
        except (TypeError, ValueError):
            grace_seconds = 2.0
        prior = self._forced_restart_timer
        if prior is not None:
            prior.cancel()
        timer = threading.Timer(grace_seconds, self._force_restart_if_task_is_active, args=(task_id,))
        timer.daemon = True
        self._forced_restart_timer = timer
        timer.start()
        return int(grace_seconds * 1000)

    def _force_restart_if_task_is_active(self, task_id):
        current = self.current_task if isinstance(self.current_task, dict) else {}
        if current.get("task_id") != task_id or not current.get("interrupt_requested"):
            return
        deadline_failure = (
            current.get("runtime_deadline_failure")
            if current.get("interrupt_reason") == "runtime_deadline"
            else None
        )
        if isinstance(deadline_failure, dict):
            terminal_entry = self._record_terminal_task(
                "failed",
                error_payload=deadline_failure,
            )
            self._mark_studio_preview_run_terminal(task_id, "failed")
            self._persist_supervisor_queue_state(force=True)
            self.queue_message(
                {
                    "type": "task_failed",
                    "task_id": task_id,
                    **self._current_run_identity_payload(),
                    "status": "failed",
                    "completed_at": (
                        terminal_entry.get("completed_at")
                        if terminal_entry
                        else time.time()
                    ),
                    "backend_restart": True,
                    **deadline_failure,
                }
            )
        else:
            message = "The backend worker is restarting to finish cancellation and release RAM/VRAM."
            # A websocket acknowledgement is not durable history. Record the
            # terminal task before os._exit so reconnecting clients can inspect
            # the cancelled run even when they missed the final socket event.
            terminal_entry = self._record_terminal_task("cancelled", error_payload={"message": message})
            self._mark_studio_preview_run_terminal(task_id, "cancelled")
            self._persist_supervisor_queue_state(force=True)
            self.queue_message(
                {
                    "type": "task_cancelled",
                    "task_id": task_id,
                    **self._current_run_identity_payload(),
                    "status": "cancelled",
                    "completed_at": terminal_entry.get("completed_at") if terminal_entry else time.time(),
                    "message": message,
                    "backend_restart": True,
                }
            )
        logger.error(
            "Task %s did not honor cancellation; replacing the supervised backend worker to release runtime memory.",
            task_id,
        )
        # Give the event-loop queue one brief opportunity to flush the terminal
        # notification. The supervisor immediately replaces this process; the
        # operating system, rather than Python object finalizers, releases all
        # remaining accelerator allocations.
        time.sleep(0.05)
        os._exit(SUPERVISED_RESTART_EXIT_CODE)

    def _connected_output_value(self, *, target_node_id, target_node_name, target_param, source_node_id, source_key):
        source_node = self.node_cache.get(source_node_id)
        if source_node is None:
            error = MissingConnectedOutputError(
                f"Connected input '{target_param}' on {target_node_name} expected output '{source_key}' "
                f"from upstream node {source_node_id}, but that node has not executed."
            )
            setattr(error, "modiff_node_id", source_node_id)
            setattr(error, "modiff_node_name", "Unknown upstream node")
            setattr(error, "modiff_target_node_id", target_node_id)
            setattr(error, "modiff_target_node_name", target_node_name)
            raise error

        output = getattr(source_node, "output", None)
        source_name = (
            f"{getattr(source_node, 'module_name', 'unknown')}.{getattr(source_node, 'class_name', 'unknown')}"
        )
        if not isinstance(output, dict) or source_key not in output or output.get(source_key) is None:
            available = sorted(output.keys()) if isinstance(output, dict) else []
            error = MissingConnectedOutputError(
                f"Connected input '{target_param}' on {target_node_name} expected output '{source_key}' "
                f"from upstream node {source_name}, but that output was not produced. "
                f"Available outputs: {available or 'none'}."
            )
            setattr(error, "modiff_node_id", source_node_id)
            setattr(error, "modiff_node_name", source_name)
            setattr(error, "modiff_target_node_id", target_node_id)
            setattr(error, "modiff_target_node_name", target_node_name)
            raise error

        return output[source_key]

    def _adopt_reusable_loader_node(self, node_id, module, action):
        """Move a compatible loader cache entry to a new workflow node id.

        Workflow node ids are document-local, while an unchanged loader
        contract can safely keep its resident pipeline between sequential
        workflows. NodeBase revalidates every argument on the subsequent call;
        if anything differs, it performs the normal unload/reload path.
        """
        if action not in {"LoadPipeline", "ModelsLoader"}:
            return None
        for cached_id, cached_node in list(self.node_cache.items()):
            if cached_id == node_id or cached_id in self._active_graph_node_ids:
                continue
            if getattr(cached_node, "module_name", None) != module:
                continue
            if getattr(cached_node, "class_name", None) != action:
                continue
            from modiff.native_component_lora import is_component_policy
            state = getattr(cached_node, "_native_disk_lora_state", None)
            if isinstance(state, dict) and is_component_policy(state.get("policy")):
                continue  # Target AND mandatory checker transfer have no reviewed adoption contract.
            prepare_for_reuse = getattr(cached_node, "prepare_for_workflow_reuse", None)
            if callable(prepare_for_reuse):
                prepare_for_reuse()
            rebind_owner = getattr(cached_node, "rebind_cache_owner", None)
            if callable(rebind_owner):
                rebind_owner(node_id)
            for dependent in self.node_cache.values():
                sources = getattr(dependent, "_cache_input_sources", ())
                if cached_id in sources:
                    dependent._cache_input_sources = frozenset(node_id if source == cached_id else source for source in sources)
            self._prune_prompt_cache_observations((cached_id, node_id))
            self.node_cache.pop(cached_id, None)
            cached_node.node_id = node_id
            self.node_cache[node_id] = cached_node
            return cached_id
        return None

    def execute_node(self, id, node, sid, quiet=False, param_overrides=None):
        module = node["module"]
        action = node["action"]
        params = node["params"]
        if '_reviewed_component_lora_identity' in params:
            raise ValueError('Private component authority cannot be supplied by a workflow.')

        if module not in self.modules:
            raise ValueError(f"Invalid module: {module}")

        if action not in self.modules[module]:
            raise ValueError(f"Invalid action: {action}")

        self._require_custom_module_enabled(module)

        # get the arguments values
        args = {}
        ui_fields = {}
        upstream_changed = False

        for p in params:
            data_source_id = params[p].get("sourceId")
            data_param_key = params[p].get("sourceKey")

            # the field is a UI element, used mostly to display the data in the UI
            if "display" in params[p] and params[p]["display"] in [
                "ui_group",
                "ui_text",
                "ui_image",
                "ui_imagecompare",
                "ui_areaselect",
                "ui_audio",
                "ui_video",
                "ui_3d",
                "ui_label",
                "ui_button",
            ]:
                ui_fields[p] = data_param_key if data_param_key else None

            # the field is an input that gets its value from an output of another node
            elif data_source_id and data_param_key:
                source_node = self.node_cache.get(data_source_id)
                upstream_changed = upstream_changed or bool(getattr(source_node, "_has_changed", False))
                # spawn field handling
                # if '>>>' in p or self.modules[module][action]['params'][p].get('spawn'):
                if params[p].get("spawn"):
                    spawn_key = p.split(">>>")[0]
                    if not spawn_key in args:
                        args[spawn_key] = []

                    args[spawn_key].append(
                        self._connected_output_value(
                            target_node_id=id,
                            target_node_name=f"{module}.{action}",
                            target_param=p,
                            source_node_id=data_source_id,
                            source_key=data_param_key,
                        )
                    )
                else:
                    args[p] = self._connected_output_value(
                        target_node_id=id,
                        target_node_name=f"{module}.{action}",
                        target_param=p,
                        source_node_id=data_source_id,
                        source_key=data_param_key,
                    )
            # the field is a static value
            else:
                args[p] = params[p].get("value")

        if param_overrides:
            if not isinstance(param_overrides, dict):
                raise TypeError("Node parameter overrides must be a dictionary.")
            args.update(param_overrides)

        for field, expected in getattr(self, "_workflow_auto_resolved_fields", {}).get(id, {}).items():
            from modiff.workflow_auto_values import resource_value_matches
            if field in args and not resource_value_matches(expected, args[field], module=module, action=action, field=field):
                raise self._auto_resource_contract_error(f"{id}.{field} changed after resource planning. Auto stopped before allocating its resources.")

        # Re-resolve the exact loader from authoritative node arguments at the
        # last boundary before importing its module.  This closes admission to
        # worker and connected-parameter TOCTOU gaps without trusting runtime
        # hints or triggering an install/activation path.
        assert_optional_runtime_ready(
            loader_optional_runtime_requirement(module, action, args)
        )

        if not quiet:
            self._reset_node_runtime_measurement()
            start_time = time.time()
            phase = node_execution_phase(module, action)

            # tell the client that the node is running
            starting_progress = self.record_node_progress(
                {
                    "type": "progress",
                    "node": id,
                    "name": f"{module}.{action}",
                    "task_id": self.current_task.get("task_id") if self.current_task else None,
                    "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                    **self._current_run_identity_payload(),
                    "status": "running",
                    "phase": phase,
                    **dict.fromkeys(_PHASE_PROGRESS_FIELDS),
                    "message": node_execution_message(module, action, phase),
                    "current_node": id,
                    "progress": -1,  # -1 sets the progress to indeterminate
                }
            )
            self.queue_message(starting_progress)

        component_context = None
        if (module, action) == ('modules.ModularDiffusers', 'ModelsLoader'):
            from modiff.native_component_lora import current_component_lora_context, prepare_former_component_owners
            component_context = current_component_lora_context(id)
            if component_context is not None:
                if '_reviewed_component_lora_identity' in args:
                    raise ValueError('Private component authority cannot be supplied by a dispatch override.')
                if getattr(component_context, 'weight_format_contract', None) is not None:
                    from modiff.artifact_verification import artifact_verification_for_current_node
                    verification = artifact_verification_for_current_node(self, id, sid)
                    component_context.validate_source_submission(args, _verification_callback=verification)
                else:
                    component_context.validate_source_submission(args)
            prepare_former_component_owners(self, id, component_context, sid=sid)

        # Workflow node ids are document-local. A later graph may legitimately
        # reuse the same id for a different module/action, so never dispatch
        # through a cached instance whose executable identity no longer
        # matches the current graph.
        cached_node = self.node_cache.get(id)
        loaded_action = getattr(sys.modules.get(f"{module}.main"), action, None)
        if cached_node is not None and (
            getattr(cached_node, "module_name", None) != module
            or getattr(cached_node, "class_name", None) != action
            or (isinstance(loaded_action, type) and type(cached_node) is not loaded_action)
        ):
            self._prune_prompt_cache_observations((id,))
            self.node_cache.pop(id, None)
        cached_node = None

        # if the node is not in the cache, initialize it
        if id not in self.node_cache:
            reused_node_id = None if component_context is not None else self._adopt_reusable_loader_node(id, module, action)
            if reused_node_id is None:
                work_module = import_module(f"{module}.main")
                work_action = getattr(work_module, action)
                self.node_cache[id] = work_action(id)
            else:
                self.queue_message(
                    {
                        "type": "runtime_loader_reused",
                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                        **self._current_run_identity_payload(),
                        "node": id,
                        "previous_node": reused_node_id,
                        "module": module,
                        "action": action,
                        "message": "Reusing the resident loader across workflows; inputs will be revalidated.",
                    }
                )

        if (module, action) == ('modules.ModularDiffusers', 'ModelsLoader'):
            # Expert uses the same native owner, including adoption across
            # document-local IDs. Controls are now ordinary resolved arguments;
            # no supplier execution or invented Auto budget is needed here.
            if self._prepare_native_owner_runtime_policies({id: args}, sid, resolved=True, recompute=upstream_changed):
                work_module = import_module(f'{module}.main')
                self.node_cache[id] = getattr(work_module, action)(id)

        if not callable(self.node_cache[id]):
            raise TypeError(
                f"The class `{module}.{action}` is not callable. Make sure the class has a `__call__` method or extends `NodeBase`."
            )

        # set the session id, it can be used to send messages from the node back to the client
        self.node_cache[id]._sid = sid
        self.node_cache[id]._cache_input_sources = frozenset(
            field["sourceId"] for key, field in params.items()
            if field.get("sourceId") and key in args and key not in (param_overrides or {})
        )
        if upstream_changed:
            invalidate_cache = getattr(self.node_cache[id], "invalidate_cache", None)
            if callable(invalidate_cache):
                invalidate_cache()

        heartbeat_stop = threading.Event()
        heartbeat_thread = None
        if not quiet:
            heartbeat_task_id = self.current_task.get("task_id") if self.current_task else None

            def publish_node_heartbeat():
                while not heartbeat_stop.wait(5.0):
                    current_task = self.current_task
                    if (
                        not current_task
                        or current_task.get("task_id") != heartbeat_task_id
                        or current_task.get("current_node") != id
                    ):
                        return
                    heartbeat_at = time.time()
                    progress_value = current_task.get("node_progress")
                    if not isinstance(progress_value, (int, float)):
                        progress_value = -1
                    try:
                        resource_snapshot = self._runtime_resource_snapshot(max_age_seconds=1.5)
                    except Exception:
                        resource_snapshot = None
                    heartbeat_payload = self.record_node_progress(
                        {
                            "type": "progress",
                            "node": id,
                            "name": f"{module}.{action}",
                            "task_id": heartbeat_task_id,
                            "attempt_index": current_task.get("attempt_index"),
                            **self._current_run_identity_payload(),
                            "status": "running",
                            "phase": current_task.get("phase") or node_execution_phase(module, action),
                            "message": current_task.get("message")
                            or node_execution_message(module, action, node_execution_phase(module, action)),
                            "component": current_task.get("component"),
                            "shard_current": current_task.get("shard_current"),
                            "shard_total": current_task.get("shard_total"),
                            "current_step": current_task.get("current_step"),
                            "total_steps": current_task.get("total_steps"),
                            "elapsed_seconds": max(0.0, heartbeat_at - start_time),
                            "average_step_seconds": current_task.get("average_step_seconds"),
                            "eta_seconds": current_task.get("eta_seconds"),
                            "last_heartbeat_at": heartbeat_at,
                            "resource_snapshot": resource_snapshot,
                            "progress": progress_value,
                        }
                    )
                    self.queue_message(heartbeat_payload)

            heartbeat_thread = threading.Thread(
                target=publish_node_heartbeat,
                name=f"modiff-progress-{id}",
                daemon=True,
            )
            heartbeat_thread.start()

        # *** execute the node ***
        input_task = getattr(self, "current_task", None)
        input_context = (
            str(input_task.get("task_id")), int(input_task.get("attempt_index") or 0)
        ) if input_task and input_task.get("task_id") else None
        try:
            from modiff.diffusers_pipeline_mutations import begin_mutation, record_mutation_output

            begin_mutation(self, id)
            if (module, action) == ('modules.ModularDiffusers', 'ModelsLoader'):
                self.node_cache[id]._selected_component_lora_context = component_context
                if component_context is not None:
                    args['_reviewed_component_lora_identity'] = component_context.signature
            try:
                from modiff.attention_observation import observe_node
                with observe_node(input_task, id, self.node_cache[id], module):
                    self.node_cache[id](**args)
            finally:
                if (module, action) == ('modules.ModularDiffusers', 'ModelsLoader'):
                    self.node_cache[id]._selected_component_lora_context = None
            if (module, action) == ('modules.ModularDiffusers', 'ModelsLoader'):
                from modiff.native_disk_lora import record_disk_lora_output
                record_disk_lora_output(self.node_cache[id], args)
            record_mutation_output(self, id)
            from modiff.prompt_enhancement_summary import seal_dispatch_observation
            seal_dispatch_observation(self, id)
            # Preserve eligible material separately from model/cache ownership.
            # A failed decoder still receives ordinary complete runtime cleanup.
            try:
                from modiff.material_checkpoints import capture_completed_material
                capture_completed_material(self, id)
            except Exception:
                logger.warning('Completed material checkpoint could not be retained.', exc_info=True)
        except Exception as e:
            self._prune_prompt_cache_observations((id,))
            if component_context is not None:
                failed = self.node_cache.get(id)
                state = getattr(failed, "_native_disk_lora_state", None)
                if isinstance(state, dict):
                    state["componentComplete"] = False
                if failed is not None:
                    failed.invalidate_cache()
                failed = None
            heartbeat_stop.set()
            if heartbeat_thread is not None:
                heartbeat_thread.join(timeout=0.2)
            traceback_text = traceback.format_exc()
            logger.error(f"Error executing node {id} ({module}.{action})")
            logger.error(traceback_text)
            setattr(e, "modiff_node_id", id)
            setattr(e, "modiff_node_name", f"{module}.{action}")
            setattr(e, "modiff_traceback", traceback_text)
            self.queue_message(
                {
                    "type": "node_error",
                    **self._exception_payload(
                        e,
                        task_id=self.current_task.get("task_id") if self.current_task else None,
                        sid=sid,
                        node_id=id,
                        node_name=f"{module}.{action}",
                        traceback_text=traceback_text,
                    ),
                    **self._current_run_identity_payload(),
                    "status": "failed",
                    "current_node": id,
                }
            )
            if not quiet:
                self.queue_message(
                    {
                        "type": "progress",
                        "node": id,
                        "task_id": self.current_task.get("task_id") if self.current_task else None,
                        "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                        **self._current_run_identity_payload(),
                        "status": "failed",
                        "phase": node_execution_phase(module, action),
                        "message": f"{module}.{action} failed",
                        "progress": 0,
                    }
                )
            raise e

        # Commit only successful calls. The node snapshots after its actual
        # normalization, before library mutation, and retains that evidence for
        # cache reuse. A non-NodeBase extension without capture remains missing
        # evidence instead of being mislabelled with unnormalized form values.
        if input_context is not None:
            if getattr(self, "_resolved_input_context", None) != input_context:
                self._resolved_input_context = input_context
                self._resolved_input_records = {}
            input_record = bind_generation_input_origins(
                id, node, getattr(self.node_cache[id], "_execution_input_record", None), param_overrides,
                source_fields=getattr(self.node_cache[id], "_execution_input_source_fields", None),
            )
            if input_record is not None:
                self._resolved_input_records[str(id)] = input_record

        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=0.2)

        if not quiet:
            execution_time = time.time() - start_time
            self.node_cache[id]._execution_time["last"] = execution_time
            self.node_cache[id]._execution_time["min"] = (
                min(self.node_cache[id]._execution_time["min"], execution_time)
                if self.node_cache[id]._execution_time["min"] is not None
                else execution_time
            )
            self.node_cache[id]._execution_time["max"] = (
                max(self.node_cache[id]._execution_time["max"], execution_time)
                if self.node_cache[id]._execution_time["max"] is not None
                else execution_time
            )

            memory_stats = get_memory_stats()
            if memory_stats:
                self.node_cache[id]._memory_usage["last"] = memory_stats["peak"]
                self.node_cache[id]._memory_usage["min"] = (
                    min(self.node_cache[id]._memory_usage["min"], memory_stats["peak"])
                    if self.node_cache[id]._memory_usage["min"] is not None
                    else memory_stats["peak"]
                )
                self.node_cache[id]._memory_usage["max"] = (
                    max(self.node_cache[id]._memory_usage["max"], memory_stats["peak"])
                    if self.node_cache[id]._memory_usage["max"] is not None
                    else memory_stats["peak"]
                )

            # the node has completed
            self.queue_message(
                {
                    "type": "executed",
                    "node": id,
                    "name": f"{module}.{action}",
                    "task_id": self.current_task.get("task_id") if self.current_task else None,
                    "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                    **self._current_run_identity_payload(),
                    "status": "cached" if not self.node_cache[id]._has_changed else "succeeded",
                    "phase": node_execution_phase(module, action),
                    "progress": 100,
                    "current_node": id,
                    "hasChanged": self.node_cache[id]._has_changed,
                    "message": {
                        "empty": "Computed: no reusable output was available.",
                        "invalidated": "Recomputed: output was invalidated by an upstream change or recompute request.",
                        "inputs_changed": "Recomputed: node inputs changed.",
                        "implementation_changed": "Recomputed: loaded node implementation changed.",
                        "usage_changed": "Resident object reused; changed usage settings invalidate dependent outputs.",
                        "unchanged_inputs": "Cached result reused: node inputs are unchanged.",
                    }.get(getattr(self.node_cache[id], "_cache_reason", None), "Node completed."),
                    "executionTime": self.node_cache[id]._execution_time,
                    "memoryUsage": self.node_cache[id]._memory_usage,
                }
            )

        for ui_key, data_key in ui_fields.items():
            message = None
            display = self.modules[module][action]["params"][ui_key].get("display")

            # skip for button and group fields
            if display in ["ui_button", "ui_group"]:
                continue

            else:
                # if the data key is an output, get the value from the output otherwise from the params
                if data_key in self.node_cache[id].output:
                    source_value = self.node_cache[id].output[data_key]
                elif data_key in self.node_cache[id].params:
                    source_value = self.node_cache[id].params[data_key]
                else:
                    continue

            data_type = self.modules[module][action]["params"][data_key].get("type")  # data type of the source field
            data_format = self.modules[module][action]["params"][ui_key].get(
                "type", "text"
            )  # format of the returned value: text, raw, url
            fieldOptions = self.modules[module][action]["params"][ui_key].get("fieldOptions", {})

            source_value = source_value if isinstance(source_value, list) else [source_value]
            artifacts = None
            if data_format == "url":
                if is_image_data_type(data_type):
                    image_format = fieldOptions.get("format", "WEBP")
                    image_quality = fieldOptions.get("quality", 100)
                    data_value = []
                    artifacts = []
                    task_id = self.current_task.get("task_id") if self.current_task else None
                    attempt_index = self.current_task.get("attempt_index") if self.current_task else None
                    runtime_hints = self.current_task.get("runtimeHints") if self.current_task else None
                    for i in range(len(source_value)):
                        if source_value[i] is None:
                            continue
                        filename = f"modiff-{id}-{data_key}-{i}.{str(image_format).lower()}"
                        url = (
                            cache_media_url(id, data_key, i)
                            + f"?format={quote(str(image_format))}"
                            f"&quality={quote(str(image_quality))}"
                            f"&filename={quote(filename, safe='')}"
                            f"&t={time.time()}"
                        )
                        data_value.append(url)
                        artifacts.append(
                            attach_run_identity_to_artifact(
                                cache_image_artifact(id, data_key, i, url, source_value[i], image_format),
                                task_id=task_id,
                                attempt_index=attempt_index,
                                runtime_hints=runtime_hints,
                            )
                        )
                elif display in {"ui_audio", "ui_video"}:
                    data_value = []
                    artifacts = []
                    for i, item in enumerate(source_value):
                        if item is None:
                            continue
                        file_url = self._generated_file_preview(item, node_id=id, field_key=ui_key, index=i, display=display)
                        url = file_url or f"{cache_media_url(id, data_key, i)}?t={time.time()}"
                        data_value.append(url)
                        if file_url:
                            filename = os.fspath(item)
                            mime_type, _ = mimetypes.guess_type(filename)
                            artifacts.append(
                                {
                                    "url": url,
                                    "nodeId": id,
                                    "fieldKey": data_key,
                                    "index": i,
                                    "mimeType": mime_type,
                                    "filename": filename,
                                    "source": "file",
                                }
                            )
                        else:
                            artifacts.append(
                                {
                                    "url": url,
                                    "nodeId": id,
                                    "fieldKey": data_key,
                                    "index": i,
                                    "source": "cache",
                                }
                            )
                else:
                    data_value = [
                        f"{cache_media_url(id, data_key, i)}?t={time.time()}"
                        for i in range(len(source_value))
                        if source_value[i] is not None
                    ]
            elif data_format == "raw":
                data_value = [to_bytes(data_type, item, fieldOptions) for item in source_value if item is not None]
            else:
                data_value = [to_base64(data_type, item, fieldOptions) for item in source_value if item is not None]

            message = {
                "client_id": sid,
                "type": "update_value",
                "node": id,
                "key": ui_key,
                "data_type": data_type,
                "value": data_value,
                "task_id": self.current_task.get("task_id") if self.current_task else None,
                "attempt_index": self.current_task.get("attempt_index") if self.current_task else None,
                **self._current_run_identity_payload(),
                "runtimeFingerprint": self.current_task.get("runtimeFingerprint") if self.current_task else None,
            }
            if artifacts is not None:
                message["artifacts"] = artifacts

            if message:
                ui_field_hidden = bool(self.modules[module][action]["params"][ui_key].get("hidden"))
                if not ui_field_hidden and not (module == "modules.Audio" and action == "Load"):
                    output_id, backend_persisted = self._persist_generated_output_update(message, display=display)
                    if output_id:
                        message["output_id"] = output_id
                        message["backend_persisted"] = backend_persisted
                self.queue_message(message)

    def trigger_node(self, source_id, output, sid):
        if not self.current_task:
            return

        graph = self.current_task["args"][0]
        nodes = graph["nodes"]

        for id in nodes:
            params = nodes[id]["params"]

            for p in params:
                data_source_id = params[p].get("sourceId")
                data_param_key = params[p].get("sourceKey")
                if data_source_id == source_id and data_param_key == output:
                    self.execute_node(id, nodes[id], sid, quiet=True)

    """
    ╭────────────────╮
       Hugging Face
    ╰────────────────╯
    """

    async def _refresh_model_indexes(self):
        async with self.model_discovery_lock:
            task = self.model_discovery_task
            if task is None or task.done():
                task = asyncio.create_task(asyncio.to_thread(modelstore.actualize))
                self.model_discovery_task = task
        try:
            await asyncio.shield(task)
        finally:
            if task.done():
                async with self.model_discovery_lock:
                    if self.model_discovery_task is task:
                        if not task.cancelled() and task.exception() is None:
                            self.model_discovery_generation += 1
                        self.model_discovery_task = None
        return self.model_discovery_generation

    async def _settled_model_discovery_generation(self):
        """Return an index generation without observing a half-finished refresh."""
        async with self.model_discovery_lock:
            pending = self.model_discovery_task
            generation = self.model_discovery_generation
        if pending is None:
            return generation
        return await self._refresh_model_indexes()

    async def _build_model_discovery_snapshot(self, kind, generation, builder):
        """Build and publish one immutable generation-scoped discovery value."""
        key = (kind, generation)
        current = asyncio.current_task()
        try:
            payload = await asyncio.to_thread(builder)
            frozen = deepcopy(payload)
            async with self.model_discovery_snapshot_lock:
                cached = self.model_discovery_snapshot_cache.get(kind)
                if cached is None or generation >= cached[0]:
                    self.model_discovery_snapshot_cache[kind] = (generation, frozen)
            return frozen
        finally:
            async with self.model_discovery_snapshot_lock:
                if self.model_discovery_snapshot_tasks.get(key) is current:
                    self.model_discovery_snapshot_tasks.pop(key, None)

    async def _model_discovery_snapshot(self, kind, generation, builder):
        """Return one fresh cached value while coalescing identical slow scans."""
        key = (kind, generation)
        async with self.model_discovery_snapshot_lock:
            cached = self.model_discovery_snapshot_cache.get(kind)
            if cached is not None and cached[0] == generation:
                return deepcopy(cached[1])
            task = self.model_discovery_snapshot_tasks.get(key)
            if task is None or task.done():
                task = asyncio.create_task(
                    self._build_model_discovery_snapshot(kind, generation, builder)
                )
                self.model_discovery_snapshot_tasks[key] = task
        return deepcopy(await asyncio.shield(task))

    def _build_hf_cache_inventory(self):
        """Validate the complete indexed Hub inventory outside the aiohttp loop."""
        from utils.huggingface import cache_observation_scope
        with cache_observation_scope():
            return self._annotate_hf_cache_inventory()

    def _annotate_hf_cache_inventory(self):
        models = deepcopy(modelstore.get_hf_models(return_type="full"))
        annotated = []
        for model in models:
            status = artifact_cache_status(model.get("id"), models)
            entry = dict(model)
            entry.update(
                {
                    "cached": bool(status.get("installed")),
                    "installed": bool(status.get("complete")),
                    "complete": bool(status.get("complete")),
                    "repair_required": bool(status.get("repairRequired")),
                    "metadata_only": bool(status.get("metadataOnly")),
                    "install_reason": status.get("reason"),
                    "active_files": status.get("activeFiles") or [],
                    "missing_files": status.get("missingFiles") or [],
                    "corrupt_files": status.get("corruptFiles") or [],
                    "planned_revision": status.get("plannedRevision"),
                    "planned_files": status.get("plannedFiles") or [],
                    **({"observed_selections": status["observedSelections"]} if "observedSelections" in status else {}),
                    **({"observed_revisions": status["observedRevisions"]} if "observedRevisions" in status else {}),
                }
            )
            annotated.append(entry)
        return annotated

    @staticmethod
    def _filter_hf_cache_inventory(models, id=None, class_name=None):
        output = models
        if isinstance(id, list) and id:
            try:
                output = [
                    model
                    for model in output
                    if any(str(item).lower() == str(model["id"]).lower() for item in id)
                ]
            except Exception:
                output = models
        elif isinstance(id, str):
            output = [model for model in output if re.search(id, model["id"], re.IGNORECASE)]

        if isinstance(class_name, list) and class_name:
            try:
                output = [
                    model
                    for model in output
                    if any(str(item).lower() in model["class_names"] for item in class_name)
                ]
            except Exception:
                pass
        elif isinstance(class_name, str):
            try:
                output = [
                    model
                    for model in output
                    if any(re.search(class_name, name, re.IGNORECASE) for name in model["class_names"])
                ]
            except Exception:
                pass
        return output

    async def hf_cache(self, request):
        refresh = str(request.query.get("refresh", "")).lower() in ("1", "true", "yes")
        id = request.match_info.get("id", None)
        class_name = request.query.get("className", None)
        compact = request.query.get("compact", False)
        if refresh:
            generation = await self._refresh_model_indexes()
        else:
            generation = await self._settled_model_discovery_generation()

        inventory = await self._model_discovery_snapshot(
            "hf_cache_inventory",
            generation,
            self._build_hf_cache_inventory,
        )
        models = self._filter_hf_cache_inventory(inventory, id, class_name)
        annotated = []
        for entry in models:
            if compact:
                entry = {
                    key: entry[key]
                    for key in (
                        "id",
                        "class_names",
                        "cached",
                        "installed",
                        "complete",
                        "repair_required",
                        "install_reason",
                        "metadata_only",
                        "active_files",
                        "missing_files",
                        "corrupt_files",
                        "planned_revision",
                        "planned_files",
                        "observed_selections",
                        "observed_revisions",
                    )
                    if key in entry
                }
            annotated.append(entry)

        return web.json_response(annotated)

    def _package_status(self, module_name, distribution_name=None, *, loaded_only=False):
        package = {
            "available": False,
            "module": module_name,
            "distribution": distribution_name or module_name,
        }

        try:
            package["version"] = metadata.version(distribution_name or module_name)
        except Exception:
            pass

        try:
            module = sys.modules.get(module_name) if loaded_only else import_module(module_name)
            if module is None:
                raise RuntimeError("Package availability was not observed before runtime cleanup.")
            validate_package_capabilities(module_name, module)
            package["available"] = True
            package["version"] = getattr(module, "__version__", package.get("version"))
        except Exception as e:
            package["error"] = str(e)

        return package

    def _runtime_fingerprint_for_control_request(self):
        """Return the startup/run identity without probing accelerators from HTTP."""
        with self.runtime_fingerprint_lock:
            if isinstance(self._last_runtime_fingerprint, dict):
                return deepcopy(self._last_runtime_fingerprint)
            if self._node_cache_teardown_active:
                raise _RuntimeCleanupSnapshotUnavailable("Runtime cleanup is active without a current validated runtime snapshot. Wait for cleanup to finish.")
            # Directly constructed test/integration servers have not executed
            # ``run`` and therefore lack the startup snapshot. Only one worker
            # may perform that fallback probe.
            return self._runtime_fingerprint()

    @staticmethod
    def _json_response_bytes(payload):
        """Serialize a JSON response in the worker that built the payload."""
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    async def _coalesced_control_response(self, key, builder):
        """Build one identical control response off-loop for concurrent callers."""
        async with self.control_snapshot_lock:
            task = self.control_snapshot_tasks.get(key)
            if task is None or task.done():
                task = asyncio.create_task(asyncio.to_thread(builder))
                self.control_snapshot_tasks[key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done():
                async with self.control_snapshot_lock:
                    if self.control_snapshot_tasks.get(key) is task:
                        self.control_snapshot_tasks.pop(key, None)

    async def system_stats(self, _request):
        def collect():
            # A shielded builder can outlive its request and start after the
            # initial HTTP idle check. Recheck inside the actual worker.
            with self._runtime_resource_lock:
                if self._node_cache_teardown_active:
                    fingerprint, _ = self._cleanup_runtime_snapshot()
                    return self._json_response_bytes(fingerprint['hardware'])
                if self.current_task and isinstance(self._last_runtime_fingerprint, dict):
                    cached_hardware = self._last_runtime_fingerprint.get("hardware")
                    if isinstance(cached_hardware, dict):
                        return self._json_response_bytes(deepcopy(cached_hardware))
                return self._json_response_bytes(get_hardware_snapshot(self.data_dir))

        try:
            body = await self._coalesced_control_response("system_stats", collect)
        except _RuntimeCleanupSnapshotUnavailable as error:
            return self._runtime_cleanup_busy_response(str(error))
        return web.Response(body=body, content_type="application/json")

    @staticmethod
    def _runtime_cleanup_busy_response(message):
        return web.json_response({'error': True, 'error_code': 'runtime_cleanup_busy', 'message': message}, status=409)

    def _cleanup_runtime_snapshot(self):
        try:
            fingerprint = self._cached_workflow_auto_fingerprint()
        except ValueError as error:
            raise _RuntimeCleanupSnapshotUnavailable("Runtime cleanup is active without a current validated runtime snapshot. Wait for cleanup to finish.") from error
        return fingerprint, deepcopy(self._validated_runtime_profile['profile'])

    def _build_runtime_status_payload(self):
        with self._runtime_resource_lock:
            return self._collect_runtime_status_payload()

    def _collect_runtime_status_payload(self):
        cleaning = self._node_cache_teardown_active
        if cleaning:
            runtime_fingerprint, profile = self._cleanup_runtime_snapshot()
        else:
            runtime_fingerprint = self._runtime_fingerprint_for_control_request()
        hardware = runtime_fingerprint.get("hardware")
        cached_while_running = bool(self.current_task) and isinstance(hardware, dict)
        if not cleaning and not cached_while_running:
            # The identity snapshot survives a run and cache release. Memory
            # counters in status must reflect the idle process now; never
            # probe accelerator APIs alongside active inference.
            hardware = get_hardware_snapshot(self.data_dir, refresh=True)
        if not cleaning:
            profile = self._observe_runtime_profile(hardware, runtime_fingerprint)
        packages = {
            name: self._package_status(name, distribution, loaded_only=True) if cleaning else self._package_status(name, distribution)
            for name, distribution in PACKAGE_CHECKS["required"]
        }
        packages["torch"].update(legacy_torch_status(hardware))
        missing_required = [name for name, package in packages.items() if not package.get("available")]
        if cleaning and missing_required:
            raise _RuntimeCleanupSnapshotUnavailable("Runtime cleanup is active without prior required package observations. Wait for cleanup to finish.")

        current_task = None
        if self.current_task:
            current_task = {
                "task_id": self.current_task.get("task_id"),
                "name": self.current_task.get("name"),
                "sid": self.current_task.get("sid"),
                "started_at": self.current_task.get("started_at"),
                "progress": self.current_task.get("progress"),
            }

        ready = len(missing_required) == 0 and bool(profile.get("execution_ready"))
        return {
            "error": False,
            "ready": ready,
            "workerControl": self._worker_control_status(),
            "workflowSetupExecutionCheck": True,
            "runtime_fingerprint": (
                runtime_fingerprint.get("resourceFingerprint") or runtime_fingerprint.get("fingerprint")
            ),
            "runtime_profile": profile,
            "instance": self.instance,
            "backend_source": deepcopy(self.backend_source_identity),
            "server": {
                "host": self.host,
                "port": self.port,
                "scheme": "https" if self.ssl_context else "http",
                "work_dir": self.work_dir,
                "data_dir": self.data_dir,
                "client_max_size": self.client_max_size,
            },
            "python": {
                "version": sys.version,
                "executable": sys.executable,
                "platform": platform.platform(),
                "cwd": os.getcwd(),
            },
            "config": {
                "hf_cache_dir": CONFIG.hf.get("cache_dir"),
                "hf_online_status": CONFIG.hf.get("online_status"),
                "hf_token_configured": bool(CONFIG.hf.get("token")),
                "pytorch_alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF"),
                "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "paths": CONFIG.paths,
            },
            "packages": packages,
            "hardware": hardware,
            "hardware_snapshot_state": "cached_during_cleanup" if cleaning else "cached_while_running" if cached_while_running else "current_idle",
            "missing_required_packages": missing_required,
            "modules": {
                "registered_count": len(self.modules),
                "module_map_count": len(MODULE_MAP),
            },
            "queue": {
                "current": current_task,
                "queued_count": len(self.queued_tasks),
                "main_queue_size": self.main_queue.qsize(),
                "background_queue_size": self.background_queue.qsize(),
                "interrupt_requested": self.interrupt_flag,
            },
        }

    def _worker_control_status(self):
        address = os.environ.get("MODIFF_SUPERVISOR_CONTROL_ADDRESS", "")
        if os.environ.get("MODIFF_WORKER_SUPERVISED") == "1":
            try:
                parsed = urlparse(address)
                if (
                    parsed.scheme == "http"
                    and parsed.hostname == "127.0.0.1"
                    and parsed.netloc == f"127.0.0.1:{parsed.port}"
                    and parsed.port is not None
                    and 1 <= parsed.port <= 65535
                    and parsed.path in {"", "/"}
                    and not parsed.query
                    and not parsed.fragment
                ):
                    return {"available": True, "address": f"http://{parsed.netloc}"}
            except ValueError:
                pass
        return {"available": False, "address": None}

    async def runtime_status(self, _request):
        try:
            body = await self._coalesced_control_response(
                "runtime_status",
                lambda: self._json_response_bytes(self._build_runtime_status_payload()),
            )
        except _RuntimeCleanupSnapshotUnavailable as error:
            return self._runtime_cleanup_busy_response(str(error))
        return web.Response(body=body, content_type="application/json")

    def _optimization_runtime_context(self):
        runtime_fingerprint = self._runtime_fingerprint_for_control_request()
        hardware = runtime_fingerprint.get("hardware")
        if not isinstance(hardware, dict):
            hardware = get_hardware_snapshot(self.data_dir, refresh=not bool(self.current_task))
        return runtime_fingerprint, hardware, runtime_profile(hardware, venv=Path(sys.prefix))

    def _runtime_job_root(self, *, create=False):
        data_root_path = Path(self.data_dir)
        if create:
            data_root_path.mkdir(parents=True, exist_ok=True)
        data_root_info = data_root_path.lstat()
        if (
            not stat.S_ISDIR(data_root_info.st_mode)
            or stat.S_ISLNK(data_root_info.st_mode)
            or bool(
                getattr(data_root_info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            )
        ):
            raise OSError("The configured runtime data root is unsafe.")
        data_root = data_root_path.resolve(strict=True)
        current = data_root
        for name in ("runtime", "optimization-jobs"):
            candidate = current / name
            if create:
                try:
                    candidate.mkdir()
                except FileExistsError:
                    pass
            details = candidate.lstat()
            if (
                not stat.S_ISDIR(details.st_mode)
                or stat.S_ISLNK(details.st_mode)
                or bool(
                    getattr(details, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                )
            ):
                raise OSError("The runtime job receipt directory is unsafe.")
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(data_root)
            current = resolved
        return current

    @staticmethod
    def _parse_runtime_job_document(raw):
        def reject_duplicates(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError("duplicate JSON key")
                value[key] = item
            return value

        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("non-finite")),
        )

    def _read_runtime_job_file(self, job_id):
        if not self._valid_runtime_job_id(job_id):
            return None
        try:
            job_root = self._runtime_job_root(create=False)
            path = job_root / f"{job_id}.json"
            details = path.lstat()
            if (
                not stat.S_ISREG(details.st_mode)
                or stat.S_ISLNK(details.st_mode)
                or details.st_nlink != 1
                or details.st_size > 64 * 1024
                or bool(
                    getattr(details, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                )
            ):
                return None
            resolved = path.resolve(strict=True)
            resolved.relative_to(job_root)
            raw = path.read_bytes()
            if len(raw) != details.st_size:
                return None
            value = self._parse_runtime_job_document(raw)
            return value if isinstance(value, dict) and value.get("id") == job_id else None
        except (OSError, TypeError, ValueError, UnicodeDecodeError, RecursionError):
            return None

    def _load_runtime_jobs(self):
        try:
            job_root = self._runtime_job_root(create=False)
        except OSError:
            return
        jobs = []
        scanned = 0
        try:
            with os.scandir(job_root) as entries:
                for entry in entries:
                    scanned += 1
                    if scanned > 10_000:
                        os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "repair_required"
                        break
                    match = re.fullmatch(r"(optjob-[A-Za-z0-9_-]{12})\.json", entry.name)
                    if not match:
                        continue
                    job = self._read_runtime_job_file(match.group(1))
                    if not isinstance(job, dict):
                        continue
                    if job.get("kind") not in {"optimization", "optional_runtime", "optional_runtime_activation"}:
                        continue
                    if job.get("kind") == "optional_runtime_activation" and job.get("status") in {"queued", "running"}:
                        job["status"] = "verifying"
                        job["progress"] = {"phase": "verifying", "updatedAt": time.time()}
                        job["updatedAt"] = time.time()
                        try:
                            self._persist_optimization_job(job)
                        except (OSError, TypeError, ValueError):
                            logger.warning("Could not reconcile an interrupted runtime activation", exc_info=True)
                            os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "repair_required"
                    elif job.get("status") in {"queued", "running", "cancelling"}:
                        job["status"] = "failed"
                        job["error"] = "Optional-runtime installation failed."
                        job["progress"] = {
                            "phase": "failed",
                            "message": "The prior worker exited before this installation completed.",
                            "updatedAt": time.time(),
                        }
                        job["updatedAt"] = time.time()
                        try:
                            self._persist_optimization_job(job)
                        except (OSError, TypeError, ValueError):
                            logger.warning(
                                "Could not reconcile an interrupted runtime job", exc_info=True
                            )
                            os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "repair_required"
                    jobs.append(job)
        except OSError:
            return
        for job in sorted(
            jobs,
            key=lambda item: item.get("updatedAt")
            if isinstance(item.get("updatedAt"), (int, float))
            else 0,
            reverse=True,
        )[:100]:
            self.optimization_jobs[job["id"]] = job

    def _persist_optimization_job(self, job):
        job_id = str(job.get("id") or "") if isinstance(job, dict) else ""
        if not self._valid_runtime_job_id(job_id):
            raise OSError("The runtime job ID is invalid.")
        job_dir = self._runtime_job_root(create=True)
        path = job_dir / f"{job_id}.json"
        try:
            existing = path.lstat()
            if (
                not stat.S_ISREG(existing.st_mode)
                or stat.S_ISLNK(existing.st_mode)
                or existing.st_nlink != 1
                or bool(
                    getattr(existing, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                )
            ):
                raise OSError("The runtime job receipt target is unsafe.")
        except FileNotFoundError:
            pass
        temporary = job_dir / f".{job_id}.{nanoid.generate(size=12)}.tmp"
        body = (json.dumps(job, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if len(body) > 64 * 1024:
            raise OSError("The runtime job receipt exceeds its safe size.")
        try:
            with temporary.open("xb") as output:
                output.write(body)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _update_optimization_job(self, job_id, **updates):
        job = self.optimization_jobs.get(job_id)
        if not isinstance(job, dict):
            return
        current_status = str(job.get("status") or "")
        requested_status = updates.get("status", current_status)
        terminal = {"ready", "failed", "cancelled"}
        transitions = {
            "queued": {"queued", "running", "cancelling", "cancelled", "failed", "ready"},
            "running": {"running", "cancelling", "cancelled", "failed", "ready"},
            "cancelling": {"cancelling", "cancelled", "failed"},
        }
        if job.get("kind") == "optional_runtime_activation":
            transitions = {
                "queued": {"running", "failed"},
                "running": {"restarting", "verifying", "failed"},
                "restarting": {"verifying", "ready", "failed"},
                "verifying": {"verifying", "ready", "failed"},
            }
        if current_status in terminal or requested_status not in transitions.get(
            current_status, set()
        ):
            return
        next_job = deepcopy(job)
        next_job.update(updates)
        next_job["updatedAt"] = time.time()
        try:
            self._persist_optimization_job(next_job)
        except (OSError, TypeError, ValueError):
            logger.warning("Could not persist optional-runtime installation job", exc_info=True)
            os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "repair_required"
            return
        self.optimization_jobs[job_id] = next_job

    def _reserve_worker_runtime_gate(self, kind, identifier):
        if (
            self._runtime_mutation_gate is not None
            or self.current_task
            or self.queued_tasks
            or self._active_nonruntime_mutations
            or self._field_metadata_lock.locked()
            or self.hf_download_tasks
            or (self.template_gallery_install_task is not None and not self.template_gallery_install_task.done())
        ):
            raise OverlayInstallBusy(
                "Finish or stop active and queued runs before changing the runtime environment."
            )
        token = f"runtime-gate-{nanoid.generate(size=16)}"
        self._runtime_mutation_gate = {
            "token": token,
            "kind": str(kind)[:64],
            "identifier": str(identifier)[:256],
        }
        return token

    def _release_worker_runtime_gate(self, token):
        gate = self._runtime_mutation_gate
        if isinstance(gate, dict) and gate.get("token") == token:
            self._runtime_mutation_gate = None

    async def _strict_runtime_control_json(self, request, *, allowed, required=(), allow_empty=False, max_bytes=4096):
        content_length = getattr(request, "content_length", None)
        if content_length is not None and (
            not isinstance(content_length, int)
            or isinstance(content_length, bool)
            or content_length < 0
            or content_length > max_bytes
        ):
            raise ValueError(f"Runtime control request exceeds {max_bytes} bytes.")

        def reject_duplicates(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError("Runtime control request contains a duplicate JSON key.")
                value[key] = item
            return value

        content = getattr(request, "content", None)
        if content is not None and hasattr(content, "read"):
            chunks = []
            total = 0
            while not content.at_eof():
                chunk = await content.read(min(max_bytes + 1 - total, 65536))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Runtime control request exceeds {max_bytes} bytes.")
            raw = b"".join(chunks)
        elif hasattr(request, "read"):
            raw = await request.read()
            if len(raw) > max_bytes:
                raise ValueError(f"Runtime control request exceeds {max_bytes} bytes.")
        else:
            raw = None
        if raw is not None:
            if not raw and allow_empty:
                body = {}
            else:
                try:
                    body = json.loads(
                        raw.decode("utf-8"),
                        object_pairs_hook=reject_duplicates,
                        parse_constant=lambda _value: (_ for _ in ()).throw(
                            ValueError("Runtime control request contains a non-finite number.")
                        ),
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
                    raise ValueError("Runtime control request must be a JSON object.") from exc
        else:
            try:
                body = await request.json()
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError("Runtime control request must be a JSON object.") from exc
        if not isinstance(body, dict):
            raise ValueError("Runtime control request must be a JSON object.")
        keys = set(body)
        if not keys.issubset(set(allowed)) or not set(required).issubset(keys):
            raise ValueError("Runtime control request has missing or unknown fields.")
        return body

    @staticmethod
    def _valid_runtime_job_id(job_id):
        return bool(re.fullmatch(r"optjob-[A-Za-z0-9_-]{12}", str(job_id or "")))

    @staticmethod
    def _public_runtime_job(job):
        if not isinstance(job, dict):
            return None
        job_id = str(job.get("id") or "")
        if not WebServer._valid_runtime_job_id(job_id):
            return None
        def environment_id(value):
            return (
                value
                if isinstance(value, str)
                and re.fullmatch(r"runtime-[0-9]{1,16}-[0-9a-f]{8}", value)
                else None
            )

        def contract_id(value):
            return (
                value
                if isinstance(value, str)
                and re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,127}", value)
                else None
            )

        def spec_digest(value):
            return (
                value
                if isinstance(value, str)
                and re.fullmatch(r"sha256:[0-9a-f]{64}", value)
                else None
            )

        def utc_timestamp(value):
            if not isinstance(value, str) or not re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z",
                value,
            ):
                return None
            try:
                parsed = time.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                return None
            return value if time.strftime("%Y-%m-%dT%H:%M:%SZ", parsed) == value else None

        def finite_time(value):
            return (
                float(value)
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                else None
            )

        result = job.get("result") if isinstance(job.get("result"), dict) else {}
        public_result = {
            "environmentId": environment_id(result.get("environmentId")),
            "specs": [
                {
                    "kind": item.get("kind"),
                    "id": contract_id(item.get("id")),
                    "specDigest": spec_digest(item.get("specDigest")),
                }
                for item in (result.get("specs") or [])
                if isinstance(item, dict)
                and item.get("kind") in {"optimization", "optional_runtime"}
                and contract_id(item.get("id")) is not None
                and spec_digest(item.get("specDigest")) is not None
            ][:32],
            "requiresActivation": result.get("requiresActivation") is True,
            "activeRuntimeChanged": result.get("activeRuntimeChanged") is True,
        }
        capabilities = result.get("capabilities")
        if isinstance(capabilities, list):
            public_result["capabilities"] = [
                item for item in capabilities[:32] if contract_id(item) is not None
            ]
        validation = result.get("validation")
        if isinstance(validation, dict):
            public_result["validation"] = {
                "status": (
                    validation.get("status")
                    if validation.get("status") in {"passed", "failed"}
                    else None
                ),
                "validatedAt": utc_timestamp(validation.get("validatedAt")),
                "bindingDigest": spec_digest(validation.get("bindingDigest")),
            }
        progress = job.get("progress") if isinstance(job.get("progress"), dict) else {}
        status = (
            str(job.get("status"))
            if job.get("status")
            in {"queued", "running", "cancelling", "cancelled", "failed", "ready", "restarting", "verifying"}
            else "failed"
        )
        phase = str(progress.get("phase") or "")
        phase_messages = {
            "queued": "Installation is queued.",
            "copying": "Preparing the isolated staged environment.",
            "downloading": "Acquiring reviewed runtime artifacts.",
            "installing": "Installing reviewed artifacts into the isolated stage.",
            "validating": "Validating the staged runtime in an isolated process.",
            "promoting": "Promoting the validated staged runtime.",
            "ready": "Validation passed. Explicit activation and restart are required.",
            "cancelling": "Cancelling the staged installation.",
            "cancelled": "Installation was cancelled; the active environment was unchanged.",
            "failed": "Installation failed; the active environment was unchanged.",
        }
        activation = job.get("kind") == "optional_runtime_activation"
        if activation:
            public_result["restartRequired"] = result.get("restartRequired") is True
            phase_messages.update({
                "queued": "Activation is queued.",
                "validating": "Validating the runtime before activation.",
                "activating": "Selecting the validated runtime.",
                "restarting": "MoDiff is restarting. Waiting for the replacement worker.",
                "restart_required": "Restart MoDiff to finish activation; this launch is not supervised.",
                "verifying": "Verifying the loaded runtime and backend readiness.",
                "ready": "The runtime is loaded and MoDiff is ready.",
                "failed": "Runtime activation could not be verified. Refresh Setup and inspect runtime status.",
            })
        if phase not in phase_messages:
            phase = status if status in phase_messages else "failed"
        public = {
            "id": job_id,
            "operation": "activate" if activation else "install",
            "status": status,
            "progress": {
                "phase": phase,
                "message": phase_messages[phase],
                "updatedAt": finite_time(progress.get("updatedAt")),
            },
            "createdAt": finite_time(job.get("createdAt")),
            "updatedAt": finite_time(job.get("updatedAt")),
        }
        for key in ("capabilityId", "profileId"):
            normalized = contract_id(job.get(key))
            if normalized is not None:
                public[key] = normalized
        normalized_digest = spec_digest(job.get("specDigest"))
        if normalized_digest is not None:
            public["specDigest"] = normalized_digest
        if result:
            public["result"] = public_result
        if job.get("error"):
            public["error"] = "Optional-runtime activation failed." if activation else "Optional-runtime installation failed."
        return public

    @staticmethod
    def _public_optimization_receipt(receipt):
        if not isinstance(receipt, dict):
            return None
        receipt_id = receipt.get("id")
        if not isinstance(receipt_id, str) or not re.fullmatch(
            r"(?:probe|workload|baseline)-[0-9a-f]{32}", receipt_id
        ):
            return None
        kind = receipt.get("kind")
        status = receipt.get("status")
        if kind not in {"compatibility_probe", "workload", "workload_baseline"} or status not in {
            "probe_passed",
            "probe_failed",
            "observed",
            "qualified",
        }:
            return None

        def contract_id(value):
            return (
                value
                if isinstance(value, str)
                and re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,127}", value)
                else None
            )

        def environment_id(value):
            return (
                value
                if isinstance(value, str)
                and re.fullmatch(r"runtime-[0-9]{1,16}-[0-9a-f]{8}", value)
                else None
            )

        def timestamp(value):
            if not isinstance(value, str) or not re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z",
                value,
            ):
                return None
            try:
                parsed = time.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                return None
            return value if time.strftime("%Y-%m-%dT%H:%M:%SZ", parsed) == value else None

        public = {
            "id": receipt_id,
            "schemaVersion": 1,
            "kind": kind,
            "status": status,
            "capabilityId": contract_id(receipt.get("capabilityId")),
            "environmentId": environment_id(receipt.get("environmentId")),
            "createdAt": timestamp(receipt.get("createdAt")),
            "qualifiedAt": timestamp(receipt.get("qualifiedAt")),
            "autoEligible": receipt.get("autoEligible") is True,
        }
        fingerprint = receipt.get("runtimeFingerprintHash")
        if isinstance(fingerprint, str) and re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            public["runtimeFingerprintHash"] = fingerprint
        if kind == "compatibility_probe":
            result = receipt.get("result") if isinstance(receipt.get("result"), dict) else {}
            public["validationStatus"] = (
                result.get("status") if result.get("status") in {"passed", "failed"} else "failed"
            )
        evidence = receipt.get("benchmarkEvidence")
        if isinstance(evidence, dict):
            public_evidence = {"improved": evidence.get("improved") is True}
            for key in ("elapsedRatio", "peakMemoryRatio"):
                value = evidence.get(key)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):
                    public_evidence[key] = float(value)
            public["benchmarkEvidence"] = public_evidence
        baseline_id = receipt.get("baselineReceiptId")
        if isinstance(baseline_id, str) and re.fullmatch(r"baseline-[0-9a-f]{32}", baseline_id):
            public["baselineReceiptId"] = baseline_id
        return public

    @staticmethod
    def _public_runtime_mutation_result(result):
        value = result if isinstance(result, dict) else {}
        state = value.get("state") if isinstance(value.get("state"), dict) else {}
        enabled_capabilities = (
            state.get("enabledCapabilities")
            if isinstance(state.get("enabledCapabilities"), list)
            else []
        )

        def environment_id(raw):
            if not isinstance(raw, str) or not re.fullmatch(
                r"runtime-[0-9]{1,16}-[0-9a-f]{8}", raw
            ):
                return None
            return raw

        def timestamp(raw):
            if not isinstance(raw, str) or not re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z",
                raw,
            ):
                return None
            try:
                parsed = time.strptime(raw, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                return None
            return raw if time.strftime("%Y-%m-%dT%H:%M:%SZ", parsed) == raw else None

        return {
            "state": {
                "schemaVersion": state.get("schemaVersion")
                if isinstance(state.get("schemaVersion"), int)
                and not isinstance(state.get("schemaVersion"), bool)
                else 2,
                "activeEnvironmentId": environment_id(state.get("activeEnvironmentId")),
                "previousEnvironmentId": environment_id(state.get("previousEnvironmentId")),
                "enabledCapabilities": [
                    str(item)[:128]
                    for item in enabled_capabilities
                    if isinstance(item, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", item)
                ][:64],
                "updatedAt": timestamp(state.get("updatedAt")),
            },
            "restartRequired": value.get("restartRequired") is True,
        }

    async def runtime_optimizations(self, _request):
        _fingerprint, hardware, profile = self._optimization_runtime_context()
        return web.json_response(public_optimization_catalog(runtime_profile=profile, hardware=hardware))

    async def runtime_optional_runtimes(self, _request):
        body = await self._coalesced_control_response(
            "runtime_optional_runtimes",
            lambda: self._json_response_bytes(self._optional_runtime_catalog_snapshot()),
        )
        return web.Response(body=body, content_type="application/json")

    async def runtime_workflow_setup(self, request):
        """Inspect the submitted execution closure without preparing or running it.

        This is advisory, not graph admission. The ordinary execution boundary
        independently resolves the same declarations again before loading code.
        Connected values are unknown here; never execute their suppliers.
        """
        from modiff.workflow_auto_resource import graph_material, workflow_graph_hash

        try:
            body = await self._strict_runtime_control_json(
                request, allowed={"schemaVersion", "graph"}, required={"schemaVersion", "graph"},
                max_bytes=8 * 1024 * 1024 + 1024,
            )
            if type(body["schemaVersion"]) is not int or body["schemaVersion"] != 1 or not isinstance(body["graph"], dict):
                raise ValueError("Workflow setup requires schema version 1 and a concrete graph.")
            graph = graph_material(body["graph"])
            if any(not node_id or len(node_id) > 1024 for node_id in graph["nodes"]):
                raise ValueError("Workflow setup node identifiers must be bounded.")
        except (ValueError, TypeError, KeyError, RecursionError):
            return web.json_response({"error": True, "message": "Workflow setup needs a valid, bounded execution scope."}, status=400)
        requirements = {}
        catalog = None

        def catalog_resolver():
            nonlocal catalog
            if catalog is None:
                catalog = public_optional_runtime_catalog()
            return catalog

        for node_id in dict.fromkeys(node_id for path in graph["paths"] for node_id in path):
            node = graph["nodes"][node_id]
            values = {key: param.get("value") for key, param in node["params"].items()
                      if not param.get("sourceId")}
            requirement = loader_optional_runtime_requirement(
                node["module"], node["action"], values, catalog_resolver=catalog_resolver,
            )
            identity = json.dumps(requirement, sort_keys=True, separators=(",", ":"))
            row = requirements.setdefault(identity, {"nodeIds": [], "requirement": requirement})
            row["nodeIds"].append(node_id)
        aggregate = graph_optional_runtime_requirement(graph, catalog_resolver=catalog_resolver)
        blocker = (optional_runtime_blocker_payload(aggregate)["message"]
                   if optional_runtime_requirement_blocks_execution(aggregate) else None)
        return web.json_response({"schemaVersion": 1, "instance": self.instance,
                                  "executionBlocker": blocker,
                                  "graphHash": workflow_graph_hash(graph),
                                  "requirements": list(requirements.values())})

    def _optional_runtime_catalog_snapshot(self):
        catalog = public_optional_runtime_catalog()
        overlay = catalog.get("overlay") or {}
        state = overlay.get("state") or {}
        for job in list(self.optimization_jobs.values()):
            if job.get("kind") != "optional_runtime_activation" or job.get("status") not in {
                "restarting", "verifying"
            }:
                continue
            result = job.get("result") if isinstance(job.get("result"), dict) else {}
            if result.get("restartRequired") and job.get("restartFromInstance") == self.instance:
                continue
            process = overlay.get("processLoadStatus")
            profile = next(
                (item for item in catalog.get("profiles", []) if item.get("id") == job.get("profileId")),
                None,
            )
            matched = (
                process == "active"
                and state.get("activeEnvironmentId") == job.get("environmentId")
                and isinstance(profile, dict)
                and profile.get("specDigest") == job.get("specDigest")
                and profile.get("overlayStatus") == "active"
                and profile.get("contractState") == "qualified"
                and profile.get("cutoverReady") is True
            )
            ready = self._build_runtime_status_payload().get("ready") is True
            if matched and ready:
                self._update_optimization_job(
                    job["id"], status="ready", progress={"phase": "ready", "updatedAt": time.time()}
                )
            elif process in {"active", "base", "repair_required", "busy_recovery_only"}:
                self._update_optimization_job(
                    job["id"], status="failed", error="Activation verification failed.",
                    progress={"phase": "failed", "updatedAt": time.time()},
                )
        jobs = [
            job for job in list(self.optimization_jobs.values())
            if job.get("kind") in {"optional_runtime", "optional_runtime_activation"}
        ]
        latest = max(
            jobs,
            key=lambda job: job.get("createdAt", 0)
            if isinstance(job.get("createdAt"), (int, float))
            and not isinstance(job["createdAt"], bool)
            and math.isfinite(job["createdAt"]) else 0,
            default=None,
        )
        catalog["latestJob"] = self._public_runtime_job(latest)
        return catalog

    async def _run_optimization_install_job(
        self, job_id, capability_id, profile, hardware, lease, gate_token
    ):
        loop = asyncio.get_running_loop()

        def progress(update):
            loop.call_soon_threadsafe(
                partial(
                    self._update_optimization_job,
                    job_id,
                    status="running",
                    progress=update,
                )
            )

        try:
            result = await asyncio.to_thread(
                install_optimization_capability,
                capability_id,
                runtime_profile=profile,
                hardware=hardware,
                progress=progress,
                lease=lease,
            )
            self._update_optimization_job(
                job_id,
                status="ready",
                progress={
                    "phase": "ready",
                    "message": "Validation passed. Activate to restart MoDiff with this optional environment.",
                    "updatedAt": time.time(),
                },
                result=result,
            )
        except OverlayCancelled:
            self._update_optimization_job(
                job_id,
                status="cancelled",
                progress={
                    "phase": "cancelled",
                    "message": "Optional-runtime installation was cancelled and staging was removed.",
                    "updatedAt": time.time(),
                },
            )
        except Exception as exc:
            logger.warning("Optional runtime package installation failed: %s", exc)
            self._update_optimization_job(
                job_id,
                status="failed",
                progress={
                    "phase": "failed",
                    "message": "Optional-runtime installation failed. The active environment was unchanged.",
                    "updatedAt": time.time(),
                },
                error="Optional-runtime installation failed.",
            )
        finally:
            self._runtime_install_leases.pop(job_id, None)
            self._runtime_install_gate_tokens.pop(job_id, None)
            release_runtime_install(lease)
            self._release_worker_runtime_gate(gate_token)

    async def _run_optional_runtime_install_job(
        self, job_id, profile_id, spec_digest, lease, gate_token
    ):
        loop = asyncio.get_running_loop()

        def progress(update):
            loop.call_soon_threadsafe(
                partial(
                    self._update_optimization_job,
                    job_id,
                    status="running",
                    progress=update,
                )
            )

        try:
            result = await asyncio.to_thread(
                install_optional_runtime,
                profile_id,
                spec_digest,
                consent=True,
                lease=lease,
                progress=progress,
            )
            self._update_optimization_job(
                job_id,
                status="ready",
                result=result,
                progress={
                    "phase": "ready",
                    "message": "Validation passed. Explicit activation and restart are required.",
                    "updatedAt": time.time(),
                },
            )
        except OverlayCancelled:
            self._update_optimization_job(
                job_id,
                status="cancelled",
                progress={
                    "phase": "cancelled",
                    "message": "Optional-runtime installation was cancelled and staging was removed.",
                    "updatedAt": time.time(),
                },
            )
        except Exception:
            logger.warning("Optional model-runtime installation failed", exc_info=True)
            self._update_optimization_job(
                job_id,
                status="failed",
                error="Optional-runtime installation failed.",
                progress={
                    "phase": "failed",
                    "message": "Optional-runtime installation failed. The active environment was unchanged.",
                    "updatedAt": time.time(),
                },
            )
        finally:
            self._runtime_install_leases.pop(job_id, None)
            self._runtime_install_gate_tokens.pop(job_id, None)
            release_runtime_install(lease)
            self._release_worker_runtime_gate(gate_token)

    async def runtime_optimization_install(self, request):
        if self.current_task or self.queued_tasks:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "optimization_install_busy",
                    "message": "Finish or stop active and queued runs before changing optional runtime packages.",
                },
                status=409,
            )
        try:
            body = await self._strict_runtime_control_json(
                request,
                allowed={"capabilityId"},
                required={"capabilityId"},
            )
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        capability_id = str(body.get("capabilityId") or "").strip()
        if not capability_id:
            return web.json_response({"error": True, "message": "capabilityId is required."}, status=400)
        _fingerprint, hardware, profile = self._optimization_runtime_context()
        catalog = public_optimization_catalog(runtime_profile=profile, hardware=hardware)
        capability = next(
            (item for item in catalog.get("capabilities", []) if item.get("id") == capability_id),
            None,
        )
        if (
            not capability
            or capability.get("kind") != "package"
            or not capability.get("compatible")
            or capability.get("canInstall") is not True
        ):
            return web.json_response(
                {"error": True, "message": "This optimization package is unavailable."},
                status=400,
            )
        try:
            gate_token = self._reserve_worker_runtime_gate("optimization_install", capability_id)
        except OverlayInstallBusy as exc:
            return web.json_response(
                {"error": True, "error_code": "optimization_install_busy", "message": str(exc)},
                status=409,
            )
        try:
            lease = reserve_runtime_install("optimization", capability_id)
        except OverlayInstallBusy as exc:
            self._release_worker_runtime_gate(gate_token)
            return web.json_response(
                {"error": True, "error_code": "optimization_install_busy", "message": str(exc)},
                status=409,
            )
        try:
            job_id = f"optjob-{nanoid.generate(size=12)}"
            job = {
                "id": job_id,
                "kind": "optimization",
                "capabilityId": capability_id,
                "status": "queued",
                "progress": {
                    "phase": "queued",
                    "message": "Waiting to stage the optional package.",
                    "updatedAt": time.time(),
                },
                "createdAt": time.time(),
                "updatedAt": time.time(),
            }
            self.optimization_jobs[job_id] = job
            self._runtime_install_leases[job_id] = lease
            self._runtime_install_gate_tokens[job_id] = gate_token
            self._persist_optimization_job(job)
            asyncio.create_task(
                self._run_optimization_install_job(
                    job_id, capability_id, profile, hardware, lease, gate_token
                )
            )
        except Exception:
            self.optimization_jobs.pop(locals().get("job_id", ""), None)
            self._runtime_install_leases.pop(locals().get("job_id", ""), None)
            self._runtime_install_gate_tokens.pop(locals().get("job_id", ""), None)
            release_runtime_install(lease)
            self._release_worker_runtime_gate(gate_token)
            logger.exception("Could not start the optional-runtime installation job")
            return web.json_response(
                {"error": True, "message": "Could not start the optional-runtime installation job."},
                status=500,
            )
        return web.json_response(
            {"error": False, "job": self._public_runtime_job(job)}, status=202
        )

    async def _assert_optional_runtime_profile_is_not_base(self, profile_id):
        catalog = await asyncio.to_thread(public_optional_runtime_catalog)
        if any(
            profile.get("id") == profile_id and profile.get("baseIncluded") is True
            for profile in catalog.get("profiles", [])
        ):
            raise RuntimeError(
                "Transformers and PEFT are required in the base runtime. "
                "Repair or update the base installation using the matching accelerator instructions in "
                "docs/developer-setup.md: native uv sync with the same accelerator extra, or the reviewed "
                "vendor uv pip commands for a specialized runtime, "
                "then restart MoDiff. These libraries cannot be installed or activated as optional overlays."
            )

    async def runtime_optional_runtime_install(self, request):
        if self.current_task or self.queued_tasks:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "optional_runtime_install_busy",
                    "message": "Finish or stop active and queued runs before changing optional runtimes.",
                },
                status=409,
            )
        try:
            body = await self._strict_runtime_control_json(
                request,
                allowed={"profileId", "specDigest", "consent"},
                required={"profileId", "specDigest", "consent"},
            )
            profile_id = body.get("profileId")
            spec_digest = body.get("specDigest")
            if (
                not isinstance(profile_id, str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", profile_id)
                or not isinstance(spec_digest, str)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", spec_digest)
                or body.get("consent") is not True
            ):
                raise ValueError(
                    "profileId, exact specDigest, and literal consent=true are required."
                )
            await self._assert_optional_runtime_profile_is_not_base(profile_id)
            # Qualification, digest, artifact-lock, base binding, and managed
            # installer checks all run before a lease, job, staging path, or
            # subprocess can be created.
            validate_optional_runtime_install_request(profile_id, spec_digest, consent=True)
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except RuntimeError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)
        try:
            gate_token = self._reserve_worker_runtime_gate("optional_runtime_install", profile_id)
        except OverlayInstallBusy as exc:
            return web.json_response(
                {"error": True, "error_code": "optional_runtime_install_busy", "message": str(exc)},
                status=409,
            )
        try:
            lease = reserve_runtime_install("optional_runtime", profile_id)
        except OverlayInstallBusy as exc:
            self._release_worker_runtime_gate(gate_token)
            return web.json_response(
                {"error": True, "error_code": "optional_runtime_install_busy", "message": str(exc)},
                status=409,
            )
        try:
            job_id = f"optjob-{nanoid.generate(size=12)}"
            job = {
                "id": job_id,
                "kind": "optional_runtime",
                "profileId": profile_id,
                "specDigest": spec_digest,
                "status": "queued",
                "progress": {
                    "phase": "queued",
                    "message": "Waiting to stage the reviewed optional runtime.",
                    "updatedAt": time.time(),
                },
                "createdAt": time.time(),
                "updatedAt": time.time(),
            }
            self.optimization_jobs[job_id] = job
            self._runtime_install_leases[job_id] = lease
            self._runtime_install_gate_tokens[job_id] = gate_token
            self._persist_optimization_job(job)
            asyncio.create_task(
                self._run_optional_runtime_install_job(
                    job_id, profile_id, spec_digest, lease, gate_token
                )
            )
        except Exception:
            self.optimization_jobs.pop(locals().get("job_id", ""), None)
            self._runtime_install_leases.pop(locals().get("job_id", ""), None)
            self._runtime_install_gate_tokens.pop(locals().get("job_id", ""), None)
            release_runtime_install(lease)
            self._release_worker_runtime_gate(gate_token)
            logger.exception("Could not start the optional-runtime installation job")
            return web.json_response(
                {"error": True, "message": "Could not start the optional-runtime installation job."},
                status=500,
            )
        return web.json_response(
            {"error": False, "job": self._public_runtime_job(job)}, status=202
        )

    async def runtime_optimization_job(self, request):
        job_id = str(request.match_info.get("job_id") or "")
        expected_kind = (
            "optional_runtime"
            if str(getattr(request, "path", "")).startswith("/runtime/optional-runtimes/")
            else "optimization"
        )
        if not self._valid_runtime_job_id(job_id):
            return web.json_response(
                {"error": True, "message": "Optimization installation job not found."}, status=404
            )
        job = self.optimization_jobs.get(job_id)
        if not isinstance(job, dict):
            job = self._read_runtime_job_file(job_id)
        if isinstance(job, dict) and job.get("kind") == "optional_runtime_activation" and expected_kind == "optional_runtime":
            await self.runtime_optional_runtimes(request)
            job = self.optimization_jobs.get(job_id, job)
        elif isinstance(job, dict) and job.get("kind") != expected_kind:
            job = None
        public_job = self._public_runtime_job(job)
        if not public_job:
            return web.json_response(
                {"error": True, "message": "Optimization installation job not found."}, status=404
            )
        return web.json_response({"error": False, "job": public_job})

    async def runtime_optimization_job_cancel(self, request):
        job_id = str(request.match_info.get("job_id") or "")
        expected_kind = (
            "optional_runtime"
            if str(getattr(request, "path", "")).startswith("/runtime/optional-runtimes/")
            else "optimization"
        )
        if not self._valid_runtime_job_id(job_id):
            return web.json_response(
                {"error": True, "message": "Optimization installation job not found."}, status=404
            )
        try:
            await self._strict_runtime_control_json(
                request, allowed=set(), required=set(), allow_empty=True
            )
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        job = self.optimization_jobs.get(job_id)
        if not isinstance(job, dict) or job.get("kind") != expected_kind:
            return web.json_response(
                {"error": True, "message": "The installation is not active in this worker."},
                status=409,
            )
        if job.get("status") in {"ready", "failed", "cancelled"}:
            return web.json_response(
                {"error": True, "message": "The installation job is already complete."}, status=409
            )
        lease = self._runtime_install_leases.get(job_id)
        cancelled = (
            await asyncio.to_thread(cancel_runtime_install, lease.token)
            if lease is not None
            else False
        )
        if not cancelled:
            return web.json_response(
                {"error": True, "message": "The installation can no longer be cancelled."}, status=409
            )
        self._update_optimization_job(
            job_id,
            status="cancelling",
            progress={
                "phase": "cancelling",
                "message": "Cancelling the exact installer process tree and removing staging.",
                "updatedAt": time.time(),
            },
        )
        return web.json_response(
            {"error": False, "job": self._public_runtime_job(self.optimization_jobs[job_id])},
            status=202,
        )

    async def runtime_optional_runtime_activate(self, request):
        if self.current_task or self.queued_tasks:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "optional_runtime_activation_busy",
                    "message": "Finish or stop active and queued runs before activating an optional runtime.",
                },
                status=409,
            )
        gate_token = None
        try:
            body = await self._strict_runtime_control_json(
                request,
                allowed={"environmentId", "profileId", "specDigest", "consent"},
                required={"environmentId", "profileId", "specDigest", "consent"},
            )
            environment_id = body.get("environmentId")
            profile_id = body.get("profileId")
            spec_digest = body.get("specDigest")
            if (
                not isinstance(environment_id, str)
                or not re.fullmatch(r"runtime-[0-9]{1,16}-[0-9a-f]{8}", environment_id)
                or not isinstance(profile_id, str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", profile_id)
                or not isinstance(spec_digest, str)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", spec_digest)
                or body.get("consent") is not True
            ):
                raise ValueError(
                    "environmentId, profileId, exact specDigest, and literal consent=true are required."
                )
            await self._assert_optional_runtime_profile_is_not_base(profile_id)
            validate_optional_runtime_activation_request(
                profile_id, spec_digest, consent=True
            )
            for job in self.optimization_jobs.values():
                if (
                    job.get("kind") == "optional_runtime_activation"
                    and job.get("status") in {"queued", "running", "restarting", "verifying"}
                    and job.get("environmentId") == environment_id
                    and job.get("profileId") == profile_id
                    and job.get("specDigest") == spec_digest
                ):
                    return web.json_response(
                        {"error": False, "job": self._public_runtime_job(job)}, status=202
                    )
            gate_token = self._reserve_worker_runtime_gate(
                "optional_runtime_activation", environment_id
            )
            job_id = f"optjob-{nanoid.generate(size=12)}"
            created_at = time.time()
            job = {
                "id": job_id,
                "kind": "optional_runtime_activation",
                "environmentId": environment_id,
                "profileId": profile_id,
                "specDigest": spec_digest,
                "restartFromInstance": self.instance,
                "status": "queued",
                "progress": {"phase": "queued", "updatedAt": created_at},
                "createdAt": created_at,
                "updatedAt": created_at,
            }
            self._persist_optimization_job(job)
            self.optimization_jobs[job_id] = job
            asyncio.create_task(self._run_optional_runtime_activation_job(job_id, gate_token))
            gate_token = None  # The durable operation now owns the mutation gate.
            return web.json_response(
                {"error": False, "job": self._public_runtime_job(job)}, status=202
            )
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except (RuntimeError, OverlayInstallBusy) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)
        except OSError:
            return web.json_response(
                {"error": True, "message": "Could not persist the runtime activation operation."},
                status=500,
            )
        finally:
            if gate_token is not None:
                self._release_worker_runtime_gate(gate_token)

    async def _run_optional_runtime_activation_job(self, job_id, gate_token):
        restarting = False
        job = self.optimization_jobs[job_id]
        try:
            self._update_optimization_job(
                job_id, status="running", progress={"phase": "validating", "updatedAt": time.time()}
            )
            if self.optimization_jobs[job_id].get("status") != "running":
                raise RuntimeError("Activation progress could not be persisted.")
            result = await asyncio.to_thread(
                activate_optional_runtime_environment,
                job["environmentId"], job["profileId"], job["specDigest"], consent=True,
            )
            restart_required = (
                result.get("restartRequired") is True
                or os.environ.get("MODIFF_RUNTIME_OVERLAY_STATUS") != "active"
            )
            phase = "restarting" if os.environ.get("MODIFF_WORKER_SUPERVISED") == "1" else "restart_required"
            self._update_optimization_job(
                job_id,
                status="restarting" if restart_required else "verifying",
                result={
                    "environmentId": job["environmentId"],
                    "requiresActivation": False,
                    "restartRequired": restart_required,
                },
                progress={"phase": phase if restart_required else "verifying", "updatedAt": time.time()},
            )
            if self.optimization_jobs[job_id].get("status") not in {"restarting", "verifying"}:
                raise RuntimeError("Activation restart state could not be persisted.")
            if restart_required:
                os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "restart_required"
                restarting = self._schedule_optional_runtime_restart()
        except Exception:
            logger.warning("Optional-runtime activation failed", exc_info=True)
            self._update_optimization_job(
                job_id, status="failed", error="Runtime activation failed.",
                progress={"phase": "failed", "updatedAt": time.time()},
            )
        finally:
            if not restarting:
                self._release_worker_runtime_gate(gate_token)

    async def runtime_optional_runtime_rollback(self, request):
        if self.current_task or self.queued_tasks:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "optional_runtime_rollback_busy",
                    "message": "Finish or stop active and queued runs before rolling back an optional runtime.",
                },
                status=409,
            )
        gate_token = None
        keep_gate = False
        try:
            body = await self._strict_runtime_control_json(
                request, allowed={"consent", "targetBase"}, required={"consent"}
            )
            if body.get("consent") is not True:
                raise ValueError("Literal consent=true is required to roll back an optional runtime.")
            if "targetBase" in body and body["targetBase"] is not True:
                raise ValueError("Optional targetBase must be literal true.")
            target_base = body.get("targetBase") is True
            gate_token = self._reserve_worker_runtime_gate(
                "optional_runtime_rollback", "base_environment" if target_base else "previous_environment"
            )
            result = await asyncio.to_thread(
                reset_optional_runtime_to_base if target_base else rollback_optional_runtime_environment,
                consent=True,
            )
            result = self._public_runtime_mutation_result(result)
            restarting = bool(result.get("restartRequired")) and self._schedule_optional_runtime_restart()
            if result.get("restartRequired"):
                os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "restart_required"
            keep_gate = restarting
            if target_base:
                message = (
                    "The base runtime is selected. MoDiff is restarting."
                    if restarting
                    else "The base runtime is selected. Restart MoDiff to finish reset."
                    if result.get("restartRequired")
                    else "Optional selections are cleared; the base runtime is ready."
                )
            else:
                message = (
                    "The previous optional runtime is restored. MoDiff is restarting."
                    if restarting
                    else "The previous optional runtime is selected. Restart MoDiff to finish rollback."
                )
            return web.json_response(
                {
                    "error": False,
                    **result,
                    "restarting": restarting,
                    "message": message,
                }
            )
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except (RuntimeError, OverlayInstallBusy) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)
        finally:
            if gate_token is not None and not keep_gate:
                self._release_worker_runtime_gate(gate_token)

    def _schedule_optional_runtime_restart(self):
        if os.environ.get("MODIFF_WORKER_SUPERVISED") != "1":
            return False

        def restart_worker():
            os._exit(SUPERVISED_RESTART_EXIT_CODE)

        timer = threading.Timer(0.75, restart_worker)
        timer.daemon = True
        timer.start()
        return True

    async def runtime_optimization_activate(self, request):
        if self.current_task or self.queued_tasks:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "optimization_activation_busy",
                    "message": "Finish or stop active and queued runs before activating an optional runtime.",
                },
                status=409,
            )
        gate_token = None
        keep_gate = False
        try:
            body = await self._strict_runtime_control_json(
                request, allowed={"environmentId"}, required={"environmentId"}
            )
            environment_id = body.get("environmentId")
            if not isinstance(environment_id, str) or not re.fullmatch(
                r"runtime-[0-9]{1,16}-[0-9a-f]{8}", environment_id
            ):
                raise ValueError("A valid environmentId is required.")
            gate_token = self._reserve_worker_runtime_gate(
                "optimization_activation", environment_id
            )
            result = await asyncio.to_thread(
                activate_optimization_environment, environment_id
            )
            result = self._public_runtime_mutation_result(result)
            restarting = bool(result.get("restartRequired")) and self._schedule_optional_runtime_restart()
            if result.get("restartRequired"):
                os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "restart_required"
            keep_gate = restarting
            return web.json_response(
                {
                    "error": False,
                    **result,
                    "restarting": restarting,
                    "message": (
                        "The validated optional runtime is active. MoDiff is restarting."
                        if restarting
                        else "The validated optional runtime is active. Restart MoDiff to load it."
                        if result.get("restartRequired")
                        else "This optional runtime is already active."
                    ),
                }
            )
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except (RuntimeError, OverlayInstallBusy) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)
        finally:
            if gate_token is not None and not keep_gate:
                self._release_worker_runtime_gate(gate_token)

    async def runtime_optimization_rollback(self, request):
        if self.current_task or self.queued_tasks:
            return web.json_response(
                {
                    "error": True,
                    "error_code": "optimization_rollback_busy",
                    "message": "Finish or stop active and queued runs before rolling back the optional runtime.",
                },
                status=409,
            )
        gate_token = None
        keep_gate = False
        try:
            await self._strict_runtime_control_json(
                request, allowed=set(), required=set(), allow_empty=True
            )
            gate_token = self._reserve_worker_runtime_gate(
                "optimization_rollback", "previous_environment"
            )
            result = await asyncio.to_thread(rollback_optimization_environment)
            result = self._public_runtime_mutation_result(result)
            restarting = bool(result.get("restartRequired")) and self._schedule_optional_runtime_restart()
            if result.get("restartRequired"):
                os.environ["MODIFF_RUNTIME_OVERLAY_STATUS"] = "restart_required"
            keep_gate = restarting
            return web.json_response(
                {
                    "error": False,
                    **result,
                    "restarting": restarting,
                    "message": (
                        "The previous optional runtime is restored. MoDiff is restarting."
                        if restarting
                        else "The previous optional runtime is selected. Restart MoDiff to finish rollback."
                    ),
                }
            )
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except (RuntimeError, OverlayInstallBusy) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)
        finally:
            if gate_token is not None and not keep_gate:
                self._release_worker_runtime_gate(gate_token)

    async def runtime_optimization_enable(self, request):
        try:
            body = await request.json()
            capability_id = str(body.get("capabilityId") or "")
            enabled = body.get("enabled") is True
            _fingerprint, hardware, profile = self._optimization_runtime_context()
            catalog = public_optimization_catalog(runtime_profile=profile, hardware=hardware)
            capability = next(
                (item for item in catalog.get("capabilities", []) if item.get("id") == capability_id),
                None,
            )
            if not capability:
                raise ValueError("Unknown optimization capability.")
            if enabled and not capability.get("compatible"):
                raise ValueError(capability.get("disabledReason") or "This optimization is incompatible.")
            if enabled and not capability.get("canEnable"):
                raise ValueError(capability.get("disabledReason") or "This optimization is not available to enable.")
            if (
                enabled
                and capability.get("kind") in {"package", "profile", "external"}
                and not capability.get("installed")
            ):
                raise ValueError("Install and validate this package before enabling it.")
            state = set_optimization_capability_enabled(capability_id, enabled)
        except (ValueError, RuntimeError) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        return web.json_response(
            {
                "error": False,
                "state": state,
                "message": (
                    "Opt-in enabled. Auto will still require an exact qualified workload receipt."
                    if enabled
                    else "Opt-in disabled. Auto will not select this optimization."
                ),
            }
        )

    async def runtime_attention_check(self, request):
        from modiff.attention_probe import normalize_attention_device, probe_device_attention

        async def busy():
            return web.json_response({"error": True, "message": "Wait for the active run before checking attention."}, status=409)

        if self.current_task or self.queued_tasks:
            return await busy()
        try:
            body = await self._strict_runtime_control_json(request, allowed={"device"}, required={"device"}, max_bytes=128)
            device = normalize_attention_device(body["device"])

            async def check():
                return web.json_response(await asyncio.to_thread(probe_device_attention, device))

            return await self._with_node_cache_lease(check, busy_operation=busy)
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except (RuntimeError, ImportError):
            logger.exception("Attention device check failed")
            return web.json_response({"error": True, "message": "The execution worker could not complete the attention check."}, status=503)

    async def runtime_optimization_probe(self, request):
        if self.current_task:
            return web.json_response(
                {
                    "error": True,
                    "message": "Compatibility probes cannot run while a graph owns the accelerator.",
                },
                status=409,
            )
        try:
            body = await request.json()
            capability_id = str(body.get("capabilityId") or "")
            runtime_fingerprint, hardware, profile = self._optimization_runtime_context()
            catalog = public_optimization_catalog(runtime_profile=profile, hardware=hardware)
            capability = next(
                (item for item in catalog.get("capabilities", []) if item.get("id") == capability_id),
                None,
            )
            if not capability:
                raise ValueError("Unknown optimization capability.")
            if not capability.get("canEnable"):
                raise ValueError(capability.get("disabledReason") or "This optimization is unavailable.")
            receipt = await asyncio.to_thread(
                probe_optimization_capability,
                capability_id,
                runtime_fingerprint=runtime_fingerprint,
            )
        except (ValueError, RuntimeError) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        return web.json_response(
            {
                "error": False,
                "receipt": self._public_optimization_receipt(receipt),
                "message": (
                    "Compatibility probe passed. This does not authorize Auto until a real workload is qualified."
                    if receipt.get("status") == "probe_passed"
                    else "Compatibility probe failed. The optimization remains unavailable to Auto."
                ),
            }
        )

    async def runtime_optimization_receipts(self, _request):
        document = read_optimization_receipts()
        receipts = document.get("receipts") if isinstance(document, dict) else []
        if not isinstance(receipts, list):
            receipts = []
        return web.json_response(
            {
                "schemaVersion": 1,
                "receipts": [
                    projected
                    for item in receipts
                    if (projected := self._public_optimization_receipt(item)) is not None
                ][:500],
            }
        )

    async def runtime_optimization_qualify(self, request):
        try:
            body = await request.json()
            receipt = qualify_optimization_receipt(
                str(body.get("receiptId") or ""),
                output_reviewed=body.get("outputReviewed") is True,
            )
        except (ValueError, RuntimeError) as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        return web.json_response(
            {
                "error": False,
                "receipt": self._public_optimization_receipt(receipt),
                "message": "This exact runtime, model, workload, and optimization selection is now eligible for Auto.",
            }
        )

    def _cuda_memory_snapshot(self, *, owned_teardown=False):
        lock = getattr(self, "_runtime_resource_lock", None)
        if lock is None:
            # Diagnostics must not replace the original execution exception
            # when reporting from a partially initialized server/embedding.
            return {"available": False, "device_count": 0, "devices": [],
                    "error": "Runtime resource monitor is not initialized."}
        with lock:
            return self._collect_cuda_memory_snapshot(owned_teardown=True) if owned_teardown else self._collect_cuda_memory_snapshot()

    def _collect_cuda_memory_snapshot(self, *, owned_teardown=False):
        if self.current_task or self._node_cache_teardown_active and not (owned_teardown and self._workflow_auto_owned_callback()):
            identity = self._last_runtime_fingerprint
            hardware = identity.get("hardware") if isinstance(identity, dict) else None
            return accelerator_cuda_diagnostic(active_accelerator_snapshot(hardware))
        snapshot = {
            "available": False,
            "device_count": 0,
            "devices": [],
        }
        try:
            torch = import_module("torch")
            cuda_available = bool(torch.cuda.is_available())
            snapshot["available"] = cuda_available
            if cuda_available:
                device_count = int(torch.cuda.device_count())
                snapshot["device_count"] = device_count
                devices = []
                for index in range(device_count):
                    device = {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                    }
                    try:
                        properties = torch.cuda.get_device_properties(index)
                        device["total_memory"] = int(getattr(properties, "total_memory", 0))
                    except Exception as properties_error:
                        device["properties_error"] = str(properties_error)
                    try:
                        try:
                            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                        except TypeError:
                            with torch.cuda.device(index):
                                free_bytes, total_bytes = torch.cuda.mem_get_info()
                        device["free_bytes"] = int(free_bytes)
                        device["total_bytes"] = int(total_bytes)
                    except Exception as memory_error:
                        device["mem_get_info_error"] = str(memory_error)
                    try:
                        device["allocated_bytes"] = int(torch.cuda.memory_allocated(index))
                        device["reserved_bytes"] = int(torch.cuda.memory_reserved(index))
                        device["max_allocated_bytes"] = int(torch.cuda.max_memory_allocated(index))
                        device["max_reserved_bytes"] = int(torch.cuda.max_memory_reserved(index))
                    except Exception as stats_error:
                        device["memory_stats_error"] = str(stats_error)
                    devices.append(device)

                snapshot["devices"] = devices
                if devices:
                    first_device = devices[0]
                    snapshot["free_bytes"] = first_device.get("free_bytes")
                    snapshot["total_bytes"] = first_device.get("total_bytes")
                    snapshot["allocated_bytes"] = first_device.get("allocated_bytes")
                    snapshot["reserved_bytes"] = first_device.get("reserved_bytes")
                    snapshot["device_name"] = first_device.get("name")
        except Exception as e:
            snapshot["error"] = str(e)
        return snapshot

    def _gpu_process_snapshot(self):
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            return {
                "available": False,
                "reason": "nvidia-smi not found",
                "gpus": [],
                "processes": [],
            }

        snapshot = {
            "available": True,
            "gpus": [],
            "processes": [],
        }

        try:
            gpu_result = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=index,name,memory.used,memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if gpu_result.returncode == 0:
                for row in csv.reader(gpu_result.stdout.splitlines()):
                    if len(row) < 5:
                        continue
                    index, name, used_mb, free_mb, total_mb = [item.strip() for item in row[:5]]
                    snapshot["gpus"].append(
                        {
                            "index": int(index) if index.isdigit() else index,
                            "name": name,
                            "memory_used_mb": self._safe_int(used_mb),
                            "memory_free_mb": self._safe_int(free_mb),
                            "memory_total_mb": self._safe_int(total_mb),
                        }
                    )
            else:
                snapshot["gpu_query_error"] = gpu_result.stderr.strip() or gpu_result.stdout.strip()
        except Exception as e:
            snapshot["gpu_query_error"] = str(e)

        try:
            process_result = subprocess.run(
                [
                    nvidia_smi,
                    "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if process_result.returncode == 0:
                for row in csv.reader(process_result.stdout.splitlines()):
                    if len(row) < 4:
                        continue
                    gpu_uuid, pid, process_name, used_memory_mb = [item.strip() for item in row[:4]]
                    snapshot["processes"].append(
                        {
                            "gpu_uuid": gpu_uuid,
                            "pid": self._safe_int(pid),
                            "process_name": process_name,
                            "used_memory_mb": self._safe_int(used_memory_mb),
                        }
                    )
            else:
                snapshot["process_query_error"] = process_result.stderr.strip() or process_result.stdout.strip()
        except Exception as e:
            snapshot["process_query_error"] = str(e)

        return snapshot

    def _safe_int(self, value):
        try:
            return int(str(value).strip())
        except Exception:
            return None

    def _storage_kind_for_path(self, path, *, sys_dev_root=Path("/sys/dev/block")):
        """Return a storage kind only when Linux exposes an authoritative rotational flag."""
        if platform.system() != "Linux":
            return "unknown", None
        candidate = Path(path).expanduser()
        while not candidate.exists() and candidate != candidate.parent:
            candidate = candidate.parent
        try:
            device_number = candidate.stat().st_dev
            device_link = Path(sys_dev_root) / f"{os.major(device_number)}:{os.minor(device_number)}"
            device_path = device_link.resolve(strict=True)
        except (OSError, RuntimeError):
            return "unknown", None

        for device_or_parent in (device_path, *device_path.parents):
            rotational_path = device_or_parent / "queue" / "rotational"
            try:
                rotational = rotational_path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if rotational == "0":
                return "ssd", "linux-sysfs"
            if rotational == "1":
                return "hdd", "linux-sysfs"
            return "unknown", None
        return "unknown", None

    def _runtime_storage_snapshot(self):
        path = Path(self.data_dir).expanduser()
        existing_path = path
        while not existing_path.exists() and existing_path != existing_path.parent:
            existing_path = existing_path.parent
        kind, detection_source = self._storage_kind_for_path(existing_path)
        active_percent, activity_source = self._runtime_disk_activity_sampler.sample(existing_path)
        usage = shutil.disk_usage(existing_path)
        total = int(usage.total)
        free = int(usage.free)
        used = int(usage.used)
        destinations = {}
        # Only probe server-configured destinations. Sampling capacity must
        # neither create the directory nor start a second disk activity probe.
        for role, target in (
            ("modelCache", model_download_cache_root()),
            ("offload", default_offload_root()),
            ("outputs", self._studio_outputs_dir()),
        ):
            destination = target.absolute()
            free_bytes = None
            try:
                for parent in (destination, *destination.parents):
                    if parent.exists():
                        free_bytes = int(shutil.disk_usage(parent).free)
                        break
            except OSError:
                pass
            destinations[role] = {"path": str(destination), "freeBytes": free_bytes}
        return {
            "path": str(existing_path.resolve()),
            "totalBytes": total,
            "freeBytes": free,
            "usedBytes": used,
            "percent": (used / total * 100.0) if total > 0 else None,
            "destinations": destinations,
            "activePercent": active_percent,
            "activitySource": activity_source,
            "kind": kind,
            "detectionSource": detection_source,
        }

    async def runtime_gpu_processes(self, request):
        body = await self._coalesced_control_response(
            "runtime_gpu_processes",
            lambda: self._json_response_bytes({
                "error": False,
                "cuda_memory_snapshot": self._cuda_memory_snapshot(),
                "gpu_processes": self._gpu_process_snapshot(),
            }),
        )
        return web.Response(body=body, content_type="application/json")

    def _runtime_resource_snapshot(self, *, max_age_seconds=1.0):
        with self._runtime_resource_lock:
            now = time.monotonic()
            task = self.current_task
            run_key = (bool(task), task.get("task_id") if isinstance(task, dict) else None, self._node_cache_teardown_active)
            if (
                isinstance(self._runtime_resource_cached_snapshot, dict)
                and self._runtime_resource_cached_run_key == run_key
                and now - self._runtime_resource_cached_at <= max(0.0, float(max_age_seconds))
            ):
                return deepcopy(self._runtime_resource_cached_snapshot)
            snapshot = self._collect_runtime_resource_snapshot()
            self._runtime_resource_cached_at = time.monotonic()
            self._runtime_resource_cached_snapshot = snapshot
            self._runtime_resource_cached_run_key = run_key
            return deepcopy(snapshot)

    def _runtime_accelerator_snapshot(self, *, ram_total):
        errors = []
        if self.current_task or self._node_cache_teardown_active:
            identity = self._last_runtime_fingerprint
            hardware = identity.get("hardware") if isinstance(identity, dict) else None
            accelerators = active_accelerator_snapshot(hardware)
            if not isinstance(hardware, dict):
                errors.append("Accelerator topology unavailable during execution.")
        else:
            cuda_snapshot = self._cuda_memory_snapshot()
            accelerators = []
            try:
                torch = import_module("torch")
                hardware_snapshot = get_hardware_snapshot(self.data_dir)
                topology_by_device = {
                    str(item.get("device")): item
                    for item in (hardware_snapshot.get("devices") or [])
                    if isinstance(item, dict) and item.get("device")
                }
                hip_version = getattr(getattr(torch, "version", None), "hip", None)
                runtime_backend = "rocm" if hip_version else "cuda"
                for raw_device in cuda_snapshot.get("devices") or []:
                    device_name = f"cuda:{raw_device.get('index', len(accelerators))}"
                    topology = topology_by_device.get(device_name, {})
                    total = self._safe_int(raw_device.get("total_bytes") or raw_device.get("total_memory"))
                    free = self._safe_int(raw_device.get("free_bytes"))
                    allocated = self._safe_int(raw_device.get("allocated_bytes"))
                    reserved = self._safe_int(raw_device.get("reserved_bytes"))
                    used = max(0, total - free) if total is not None and free is not None else reserved
                    memory_kind = topology.get("memory_kind")
                    # Hardware topology is authoritative when available. Large
                    # discrete Instinct GPUs can have VRAM close to host RAM; the
                    # capacity-only fallback must not override a dedicated result.
                    shared = (
                        memory_kind == "shared"
                        if memory_kind in {"shared", "dedicated"}
                        else bool(
                            hip_version and total is not None and ram_total is not None and total >= int(ram_total * 0.75)
                        )
                    )
                    planning_total = self._safe_int(topology.get("planning_memory_total")) or total
                    planning_free = self._safe_int(topology.get("planning_memory_free"))
                    if planning_free is None:
                        planning_free = free
                    accelerators.append(
                        {
                            "device": device_name,
                            "index": raw_device.get("index", len(accelerators)),
                            "name": raw_device.get("name") or raw_device.get("device_name") or runtime_backend.upper(),
                            "backend": runtime_backend,
                            "vendor": topology.get("vendor") or ("amd" if hip_version else "nvidia"),
                            "architecture": topology.get("architecture"),
                            "memoryKind": "shared" if shared else "dedicated",
                            "utilizationPercent": None,
                            "utilizationSource": None,
                            "memoryTotalBytes": planning_total,
                            "memoryFreeBytes": planning_free,
                            "memoryUsedBytes": (
                                max(0, planning_total - planning_free)
                                if planning_total is not None and planning_free is not None
                                else used
                            ),
                            "accessibleMemoryTotalBytes": total,
                            "accessibleMemoryFreeBytes": free,
                            "dedicatedMemoryTotalBytes": self._safe_int(topology.get("dedicated_memory_total")),
                            "dedicatedMemoryFreeBytes": self._safe_int(topology.get("dedicated_memory_free")),
                            "sharedMemoryTotalBytes": self._safe_int(topology.get("shared_memory_total")),
                            "sharedMemoryFreeBytes": self._safe_int(topology.get("shared_memory_free")),
                            "allocatedBytes": allocated,
                            "reservedBytes": reserved,
                            "peakAllocatedBytes": self._safe_int(raw_device.get("max_allocated_bytes")),
                            "peakReservedBytes": self._safe_int(raw_device.get("max_reserved_bytes")),
                        }
                    )

                xpu = getattr(torch, "xpu", None)
                if not accelerators and xpu is not None and bool(getattr(xpu, "is_available", lambda: False)()):
                    for index in range(int(xpu.device_count())):
                        device_name = f"xpu:{index}"
                        topology = topology_by_device.get(device_name, {})
                        total = free = allocated = reserved = None
                        try:
                            properties = xpu.get_device_properties(index)
                            total = self._safe_int(getattr(properties, "total_memory", None))
                        except Exception:
                            pass
                        try:
                            free, runtime_total = xpu.mem_get_info(index)
                            free = self._safe_int(free)
                            total = total or self._safe_int(runtime_total)
                        except Exception:
                            pass
                        try:
                            allocated = self._safe_int(xpu.memory_allocated(index))
                            reserved = self._safe_int(xpu.memory_reserved(index))
                        except Exception:
                            pass
                        accelerators.append(
                            {
                                "device": device_name,
                                "index": index,
                                "name": str(getattr(xpu, "get_device_name", lambda _index: f"Intel XPU {index}")(index)),
                                "backend": "xpu",
                                "vendor": "intel",
                                "architecture": topology.get("architecture"),
                                "memoryKind": topology.get("memory_kind") or "dedicated",
                                "utilizationPercent": None,
                                "utilizationSource": None,
                                "memoryTotalBytes": self._safe_int(topology.get("planning_memory_total")) or total,
                                "memoryFreeBytes": self._safe_int(topology.get("planning_memory_free")) or free,
                                "accessibleMemoryTotalBytes": total,
                                "accessibleMemoryFreeBytes": free,
                                "dedicatedMemoryTotalBytes": self._safe_int(topology.get("dedicated_memory_total")),
                                "dedicatedMemoryFreeBytes": self._safe_int(topology.get("dedicated_memory_free")),
                                "sharedMemoryTotalBytes": self._safe_int(topology.get("shared_memory_total")),
                                "sharedMemoryFreeBytes": self._safe_int(topology.get("shared_memory_free")),
                                "memoryUsedBytes": max(0, total - free)
                                if total is not None and free is not None
                                else reserved,
                                "allocatedBytes": allocated,
                                "reservedBytes": reserved,
                            }
                        )

                mps = getattr(torch, "mps", None)
                if not accelerators and bool(
                    getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available()
                ):
                    allocated = None
                    driver_allocated = None
                    recommended_max = None
                    try:
                        allocated = self._safe_int(mps.current_allocated_memory())
                        driver_allocated = self._safe_int(mps.driver_allocated_memory())
                        recommended = getattr(mps, "recommended_max_memory", None)
                        recommended_max = self._safe_int(recommended()) if callable(recommended) else None
                    except Exception:
                        pass
                    accelerators.append(
                        {
                            "device": "mps:0",
                            "index": 0,
                            "name": "Apple Metal Performance Shaders",
                            "backend": "mps",
                            "vendor": "apple",
                            "architecture": platform.machine(),
                            "memoryKind": "shared",
                            "utilizationPercent": None,
                            "utilizationSource": None,
                            "memoryTotalBytes": recommended_max,
                            "memoryFreeBytes": (
                                max(0, recommended_max - driver_allocated)
                                if recommended_max is not None and driver_allocated is not None
                                else None
                            ),
                            "memoryUsedBytes": driver_allocated,
                            "allocatedBytes": allocated,
                            "reservedBytes": driver_allocated,
                        }
                    )
            except Exception as exc:
                errors.append(f"accelerator telemetry: {exc}")

        # Whole-device utilization is deliberately separate from Torch's
        # allocator counters. Prefer low-overhead vendor sources and leave the
        # value unavailable rather than inventing activity from allocation.
        try:
            if accelerators and accelerators[0].get("backend") == "cuda":
                nvidia_smi = shutil.which("nvidia-smi")
                if not nvidia_smi:
                    raise FileNotFoundError("nvidia-smi is unavailable")
                result = subprocess.run(
                    [
                        nvidia_smi,
                        "--query-gpu=index,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                if result.returncode == 0:
                    for row in csv.reader(result.stdout.splitlines()):
                        if len(row) < 2:
                            continue
                        index = self._safe_int(row[0])
                        utilization = self._safe_int(row[1])
                        for accelerator in accelerators:
                            if accelerator.get("index") == index:
                                accelerator["utilizationPercent"] = utilization
                                accelerator["utilizationSource"] = "nvidia-smi"
            elif accelerators and accelerators[0].get("backend") == "rocm":
                amd_cards = []
                drm_root = Path("/sys/class/drm")
                if drm_root.is_dir():
                    for busy_path in sorted(drm_root.glob("card*/device/gpu_busy_percent")):
                        vendor_path = busy_path.parent / "vendor"
                        try:
                            if vendor_path.read_text(encoding="utf-8").strip().lower() != "0x1002":
                                continue
                            amd_cards.append(self._safe_int(busy_path.read_text(encoding="utf-8").strip()))
                        except Exception:
                            continue
                for index, utilization in enumerate(amd_cards):
                    if index < len(accelerators):
                        accelerators[index]["utilizationPercent"] = utilization
                        accelerators[index]["utilizationSource"] = "sysfs"
        except Exception as exc:
            errors.append(f"device utilization: {exc}")

        return accelerators, errors

    def _collect_runtime_resource_snapshot(self):
        sampled_at = time.time()
        system = {
            "cpuPercent": None,
            "ramTotalBytes": None,
            "ramAvailableBytes": None,
            "ramUsedBytes": None,
            "ramPercent": None,
        }
        process = {
            "cpuPercent": None,
            "rssBytes": None,
        }
        errors = []
        storage = {
            "path": None,
            "totalBytes": None,
            "freeBytes": None,
            "usedBytes": None,
            "percent": None,
            "activePercent": None,
            "activitySource": None,
            "kind": "unknown",
            "detectionSource": None,
        }

        try:
            storage = self._runtime_storage_snapshot()
        except Exception as exc:
            errors.append(f"storage telemetry: {exc}")

        try:
            import psutil

            memory = psutil.virtual_memory()
            system.update(
                {
                    "cpuPercent": float(psutil.cpu_percent(interval=None)),
                    "ramTotalBytes": int(memory.total),
                    "ramAvailableBytes": int(memory.available),
                    "ramUsedBytes": int(memory.total - memory.available),
                    "ramPercent": float(memory.percent),
                }
            )
            current_process = self._runtime_resource_process or psutil.Process()
            self._runtime_resource_process = current_process
            process.update(
                {
                    "cpuPercent": float(current_process.cpu_percent(interval=None)),
                    "rssBytes": int(current_process.memory_info().rss),
                }
            )
        except Exception as exc:
            errors.append(f"process telemetry: {exc}")

        accelerators, accelerator_errors = self._runtime_accelerator_snapshot(
            ram_total=system.get("ramTotalBytes")
        )
        errors.extend(accelerator_errors)

        active_device = None
        if self.current_task:
            runtime_hints = self.current_task.get("runtimeHints")
            if isinstance(runtime_hints, dict):
                active_device = runtime_hints.get("device")
        if not active_device and accelerators:
            active_device = accelerators[0].get("device")

        current_run = None
        if self.current_task:
            current_run = {
                "taskId": self.current_task.get("task_id"),
                "name": self.current_task.get("name"),
                "startedAt": self.current_task.get("started_at"),
                "progress": self.current_task.get("progress"),
            }

        return {
            "schemaVersion": 1,
            "sampledAt": sampled_at,
            "system": system,
            "process": process,
            "storage": storage,
            "activeDevice": active_device,
            "accelerators": accelerators,
            "currentRun": current_run,
            "errors": errors,
        }

    async def runtime_resources(self, _request):
        # Share the in-flight sample before submitting work to the thread pool.
        # Otherwise concurrent polls each consume a worker while waiting for
        # the resource snapshot lock and can starve unrelated health requests.
        body = await self._coalesced_control_response(
            "runtime_resources",
            lambda: self._json_response_bytes(self._runtime_resource_snapshot()),
        )
        return web.Response(body=body, content_type="application/json")

    def _best_effort_device_cache_clear(self):
        errors = []
        try:
            torch = import_module("torch")
        except Exception as e:
            return [f"torch import failed: {e}"]

        if torch.cuda.is_available():
            # These cleanup callers own the model/cache lease. A ROCm BLAS
            # workspace can pin a much larger split allocator block even after
            # all graph owners are gone. Use Torch's own cleanup primitive only
            # at that idle boundary; never disturb an active or cached owner.
            # It clears global workspaces, so a current-device synchronization
            # is sufficient only with one visible accelerator.
            clear_workspaces = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
            if (getattr(getattr(torch, "version", None), "hip", None)
                    and self.current_task is None and not self.node_cache
                    and torch.cuda.is_initialized() and callable(clear_workspaces)):
                label = "torch.cuda.device_count"
                try:
                    if torch.cuda.device_count() == 1:
                        label = "torch.cuda.synchronize"
                        torch.cuda.synchronize()
                        label = "torch._C._cuda_clearCublasWorkspaces"
                        clear_workspaces()
                except Exception as e:
                    logger.debug(f"{label} failed during accelerator cleanup", exc_info=True)
                    errors.append(f"{label}: {e}")
            for label, callback in (
                ("torch.cuda.empty_cache", torch.cuda.empty_cache),
                ("torch.cuda.ipc_collect", torch.cuda.ipc_collect),
            ):
                try:
                    callback()
                except Exception as e:
                    logger.debug(f"{label} failed during accelerator cleanup", exc_info=True)
                    errors.append(f"{label}: {e}")

        mps = getattr(torch, "mps", None)
        if mps is not None:
            try:
                if mps.is_available():
                    mps.empty_cache()
            except Exception as e:
                logger.debug("torch.mps.empty_cache failed during accelerator cleanup", exc_info=True)
                errors.append(f"torch.mps.empty_cache: {e}")

        return errors

    def _best_effort_allocator_trim(self):
        """Return freed glibc arenas to the OS after large unified-memory pipelines."""
        if platform.system() != "Linux":
            return False, []
        try:
            import ctypes

            libc = ctypes.CDLL(None)
            malloc_trim = getattr(libc, "malloc_trim", None)
            if malloc_trim is None:
                return False, []
            malloc_trim.argtypes = [ctypes.c_size_t]
            malloc_trim.restype = ctypes.c_int
            return bool(malloc_trim(0)), []
        except Exception as e:
            logger.debug("malloc_trim failed during accelerator cleanup", exc_info=True)
            return False, [f"malloc_trim: {e}"]

    def _dependent_cache_nodes(self, node_ids):
        """Include cached consumers retaining pipelines, tensors or adapter state."""
        targets = set(node_ids)
        while True:
            added = {key for key, node in self.node_cache.items()
                     if key not in targets and targets.intersection(getattr(node, "_cache_input_sources", ())) }
            if not added:
                return list(dict.fromkeys([*node_ids, *(key for key in self.node_cache if key in targets)]))
            targets.update(added)

    def _release_node_modular_components(self, node_ids):
        """Destroy unshared ownership without offloading soon-to-be-dead models.

        The pinned manager's remove() rebuilds all offload hooks (or calls
        component.to('cpu')). Either can duplicate a whole accelerator model in
        RAM. Prune only the selected collections and their now-unowned entries;
        surviving components retain their exact hooks, device and strategy.
        Called only while the node-cache lease excludes model work.
        """
        module = sys.modules.get("modules.ModularDiffusers")
        manager = getattr(module, "components", None)
        collections = getattr(manager, "collections", None)
        components = getattr(manager, "components", None)
        if not isinstance(collections, dict) or not isinstance(components, dict):
            return 0
        targets = set(node_ids).intersection(collections)
        if not targets:
            return 0
        selected = set().union(*(set(collections[key]) for key in targets))
        retained = set().union(*(set(value) for key, value in collections.items() if key not in targets))
        removed = selected - retained
        for key in targets:
            collections.pop(key, None)
        hooks = getattr(manager, "model_hooks", None)
        if isinstance(hooks, list):
            remaining_hooks = []
            for wrapper in hooks:
                hook = getattr(wrapper, "hook", None)
                peers = getattr(hook, "other_hooks", None)
                if isinstance(peers, list):
                    hook.other_hooks = [peer for peer in peers if getattr(peer, "model_id", None) not in removed]
                if getattr(wrapper, "model_id", None) not in removed:
                    remaining_hooks.append(wrapper)
            manager.model_hooks = remaining_hooks or None
            if not remaining_hooks:
                manager._auto_offload_enabled = False
                manager._auto_offload_device = None
                manager._offload_strategy = None
        for component_id in removed:
            components.pop(component_id, None)
            added_time = getattr(manager, "added_time", None)
            if isinstance(added_time, dict):
                added_time.pop(component_id, None)
        return len(removed)

    def _release_modular_diffusers_components(self):
        try:
            modular_diffusers = import_module("modules.ModularDiffusers")
            manager = getattr(modular_diffusers, "components", None)
        except Exception as e:
            return 0, [f"Modular Diffusers components unavailable: {e}"]

        if manager is None:
            return 0, []

        components_dict = getattr(manager, "components", None)
        released_count = len(components_dict) if components_dict is not None else 0
        errors = []

        # A full family/recipe turnover is a destruction path, not an offload
        # path. Calling hook.offload() or component.to("cpu") first can
        # transiently materialize an accelerator-sized CPU copy. On unified-
        # memory ROCm machines that RAM spike can make the kernel OOM-kill the
        # worker before the old model is released. Detach the manager-owned
        # hook/component references instead; clearing node_cache immediately
        # afterwards releases the remaining owners before gc/allocator trim.
        hooks = getattr(manager, "model_hooks", None)
        try:
            manager.model_hooks = None
            manager._auto_offload_enabled = False
            if hasattr(manager, "_auto_offload_device"):
                manager._auto_offload_device = None
        except Exception as e:
            errors.append(f"Modular Diffusers offload reset: {e}")

        if components_dict is not None:
            try:
                components_dict.clear()
            except Exception as e:
                errors.append(f"Modular Diffusers component clear: {e}")

        for attr in ("added_time", "collections"):
            try:
                value = getattr(manager, attr, None)
                if value is not None:
                    value.clear()
            except Exception as e:
                errors.append(f"Modular Diffusers {attr} clear: {e}")

        # Do not keep hooks alive through the caller's gc.collect(). Hooks can
        # retain the same large modules after the manager registries are empty.
        del hooks

        return released_count, errors

    def _release_diffusers_offload_cache(self):
        from modiff.diffusers_offload import release_disk_offload_cache

        return release_disk_offload_cache()

    async def runtime_gpu_cleanup(self, request):
        # Clearing node_cache while a graph node is executing invalidates the
        # executor's own node object.  The node can finish its model call and
        # then fail with a KeyError for its node id when execution metrics or
        # outputs are recorded.  Refuse cleanup while the worker owns a task;
        # callers can retry once /queue reports no current task.
        if self.current_task or self._node_cache_lock.locked():
            task_id = (self.current_task or {}).get("task_id")
            return web.json_response(
                {
                    "error": True,
                    "error_code": "runtime_cleanup_busy",
                    "message": "Accelerator cleanup cannot run while model work or cache cleanup is active. Wait for it to finish, then retry.",
                    "task_id": task_id,
                },
                status=409,
            )

        async def release_in_background():
            previous_teardown = self._node_cache_teardown_active
            self._node_cache_teardown_active = True
            try:
                return await self._run_executor_callback(self._runtime_gpu_cleanup_idle, serialize_model_io=True)
            finally:
                self._node_cache_teardown_active = previous_teardown

        return await self._with_node_cache_lease(release_in_background)

    def _runtime_gpu_cleanup_idle(self):
        # Only this owned cleanup callback may take fresh diagnostics while
        # outside control builders remain on the no-probe teardown path.
        before = self._cuda_memory_snapshot(owned_teardown=True)
        cleanup_errors = []
        released_nodes = len(self.node_cache)
        released_models = 0
        released_diffusers_components = 0
        released_offload_files = 0

        # Drop both model registries before destroying cached nodes. Generic
        # node destructors consult MemoryManager; Modular loader destructors
        # consult ComponentsManager. Leaving either manager attached makes
        # destruction materialize/offload and flush large components one at a
        # time, which can turn cleanup into minutes of RAM/swap thrashing on a
        # unified-memory ROCm host.
        try:
            released_models = memory_manager.clear()
        except Exception as e:
            logger.debug("Failed to clear managed models during accelerator cleanup", exc_info=True)
            cleanup_errors.append(f"memory manager: {e}")
            try:
                released_models = len(memory_manager.cache)
                memory_manager.cache.clear()
            except Exception as clear_error:
                cleanup_errors.append(f"memory manager fallback: {clear_error}")

        released_diffusers_components, diffusers_errors = self._release_modular_diffusers_components()
        cleanup_errors.extend(diffusers_errors)

        try:
            self._prune_prompt_cache_observations(tuple(self.node_cache))
            self.node_cache.clear()
        except Exception as e:
            logger.debug("Failed to clear node cache during accelerator cleanup", exc_info=True)
            cleanup_errors.append(f"node cache: {e}")

        try:
            gc.collect()
        except Exception as e:
            cleanup_errors.append(f"gc.collect: {e}")

        released_offload_files, offload_cache_errors = self._release_diffusers_offload_cache()
        cleanup_errors.extend(offload_cache_errors)

        cleanup_errors.extend(self._best_effort_device_cache_clear())
        allocator_trimmed, allocator_errors = self._best_effort_allocator_trim()
        cleanup_errors.extend(allocator_errors)
        after = self._cuda_memory_snapshot(owned_teardown=True)

        message = (
            f"Accelerator cleanup complete. Released {released_nodes} cached node object(s), "
            f"{released_models} managed model(s), {released_diffusers_components} Modular Diffusers component(s), "
            f"and {released_offload_files} Diffusers disk offload file(s)."
        )
        if cleanup_errors:
            message += " Some cleanup calls reported errors but references were dropped where possible."

        return web.json_response(
            {
                "error": False,
                "message": message,
                "released_node_count": released_nodes,
                "released_model_count": released_models,
                "released_diffusers_component_count": released_diffusers_components,
                "released_diffusers_offload_file_count": released_offload_files,
                "allocator_trimmed": allocator_trimmed,
                "cleanup_errors": cleanup_errors,
                "before": before,
                "after": after,
            }
        )

    async def huggingface_node_library(self, _request):
        return web.json_response(await asyncio.to_thread(reviewed_huggingface_node_library))

    async def huggingface_registered_block_interfaces(self, _request):
        try:
            interfaces = await asyncio.to_thread(registered_block_v2_interfaces)
        except ValueError as exc:
            logger.exception("Could not validate the registered Block interfaces")
            return web.json_response({"error": True, "message": str(exc)}, status=500)
        return web.json_response(interfaces)

    async def huggingface_registered_block_v2(self, request):
        definition_id = request.query.get("definition_id", "")
        admission_id = request.query.get("admission_id", "")
        if not definition_id or not admission_id:
            return web.json_response(
                {
                    "error": True,
                    "message": "definition_id and admission_id are required.",
                },
                status=400,
            )
        try:
            entry = await asyncio.to_thread(
                registered_block_v2_catalog_entry,
                definition_id,
                admission_id,
            )
        except ValueError as exc:
            logger.exception("Could not validate the registered Block V2 catalog")
            return web.json_response({"error": True, "message": str(exc)}, status=500)
        if entry is None:
            return web.json_response(
                {
                    "error": True,
                    "message": "No exact compiled BlockDefinitionV2 is registered for this admission.",
                },
                status=404,
            )
        return web.json_response({"error": False, "schemaVersion": 1, "entry": entry})

    async def huggingface_modular_conditionals(self, _request):
        return web.json_response(await asyncio.to_thread(reviewed_modular_conditional_collection))

    async def huggingface_modular_composition_rebuild(self, request):
        """Rebuild a pinned official block recipe without loading model weights."""

        try:
            payload = await request.json()
            receipt = await asyncio.to_thread(rebuild_reviewed_modular_composition, payload)
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Could not rebuild the reviewed Modular Diffusers composition")
            return web.json_response(
                {"error": True, "message": str(exc) or type(exc).__name__},
                status=500,
            )
        return web.json_response({"error": False, "receipt": receipt})

    async def huggingface_cluster_runtime_qualification(self, request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("The Cluster runtime qualification payload must be an object.")
            runtime_fingerprint = self._runtime_fingerprint_for_control_request()
            receipt = await asyncio.to_thread(
                qualify_huggingface_cluster_expert_runtime,
                payload,
                library=reviewed_huggingface_node_library(),
                runtime_fingerprint=runtime_fingerprint,
                local_models=get_local_models(),
            )
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Could not qualify the Hugging Face Cluster Node Expert runtime")
            return web.json_response(
                {"error": True, "message": str(exc) or type(exc).__name__},
                status=500,
            )
        return web.json_response({"error": False, "receipt": receipt})

    async def huggingface_cluster_auto_authority(self, request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("The Cluster Auto authority payload must be an object.")
            runtime_fingerprint = self._runtime_fingerprint_for_control_request()
            receipt = await asyncio.to_thread(
                qualify_huggingface_cluster_auto_authority,
                payload,
                library=reviewed_huggingface_node_library(),
                runtime_fingerprint=runtime_fingerprint,
                local_models=get_local_models(),
                data_dir=self.data_dir,
            )
        except json.JSONDecodeError:
            return web.json_response({"error": True, "message": "Invalid JSON body."}, status=400)
        except ValueError as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Could not issue the Hugging Face Cluster Node Auto authority")
            return web.json_response(
                {"error": True, "message": str(exc) or type(exc).__name__},
                status=500,
            )
        return web.json_response({"error": False, "receipt": receipt})

    def _build_model_capabilities_payload(self, query=""):
        from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES
        from modiff.operation_contracts import OPERATION_CONTRACT_SCHEMA_VERSION
        from modiff.operation_catalog import build_evaluation_authoring_catalog, build_operation_catalog
        from modiff.optional_runtime_execution import optional_runtime_requirement_for_profiles
        from modiff.model_artifact_catalog import catalog_profile_repository_revisions, catalog_weight_format_bytes
        from modiff.studio_execution_specs import evaluation_image_capabilities

        optional_runtime_catalog_snapshot = None
        execution_specs = validate_studio_execution_specs(self.modules)
        specs_by_model = {}
        for specification in execution_specs:
            specs_by_model.setdefault(specification["modelType"], []).append(specification)

        def request_optional_runtime_catalog():
            nonlocal optional_runtime_catalog_snapshot
            if optional_runtime_catalog_snapshot is None:
                optional_runtime_catalog_snapshot = public_optional_runtime_catalog()
            return optional_runtime_catalog_snapshot

        published_execution_profiles = public_execution_profiles(
            observe_optional_runtime=True,
            optional_runtime_catalog_resolver=request_optional_runtime_catalog,
        )
        _fingerprint, optimization_hardware, optimization_profile = self._optimization_runtime_context()
        optimization_catalog = public_optimization_catalog(
            runtime_profile=optimization_profile,
            hardware=optimization_hardware,
            optional_runtime_catalog=request_optional_runtime_catalog(),
        )
        optimization_by_id = {
            item.get("id"): item
            for item in optimization_catalog.get("capabilities", [])
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        quantization_capabilities = {
            "bnb_4bit": "bitsandbytes",
            "bnb_8bit": "bitsandbytes",
            "quanto_float8": "optimum_quanto",
            "torchao_float8": "torchao",
        }
        for profile in published_execution_profiles:
            declared_modes = profile.get("expert_quantization_modes")
            if not isinstance(declared_modes, list):
                continue
            profile["available_expert_quantization_modes"] = [
                mode
                for mode in declared_modes
                if (
                    isinstance(mode, str)
                    and isinstance(optimization_by_id.get(quantization_capabilities.get(mode)), dict)
                    and optimization_by_id[quantization_capabilities[mode]].get("availableForExecution") is True
                )
            ]

        profiles_by_model = {}
        for profile in published_execution_profiles:
            profiles_by_model.setdefault(profile.get("model_type"), []).append(profile)

        evaluation_authoring = build_evaluation_authoring_catalog(
            self.modules, catalog_resolver=request_optional_runtime_catalog,
        )
        evaluated = evaluation_image_capabilities(
            [profile["id"] for profile in (evaluation_authoring or {}).get("executionProfiles", [])]
        )
        capabilities = []
        for raw_capability in (*STUDIO_MODEL_CAPABILITIES.values(), *evaluated):
            capability = deepcopy(raw_capability)
            totals = catalog_weight_format_bytes(capability)
            if totals and len(totals) == len(capability["weightFormatSelections"]) + 1:
                capability["weightFormatBytes"] = totals
            for mode in capability.get("modes") or []:
                requirements = studio_model_requirements_for_pair(capability.get("modelType"), mode)
                if requirements:
                    capability.setdefault("modeRequirements", {}).setdefault(mode, {})[
                        "modelRequirements"
                    ] = requirements
            profiles = profiles_by_model.get(capability.get("modelType"), [])
            pipeline_classes = sorted(
                {profile.get("pipeline_class") for profile in profiles if profile.get("pipeline_class")}
            )
            runnable_modes = sorted({mode for profile in profiles for mode in profile.get("modes", [])})
            output_kind = capability.get("outputKind") or "image"
            additional_requirements = capability.get("additionalRequirements") or []
            artifact_candidates = list(capability.get("artifactCandidates") or [capability.get("defaultRepo")])
            artifact_candidates.extend(
                artifact
                for profile in profiles
                for artifact in (profile.get("default_repo"), profile.get("fallback_repo"))
                if artifact
            )
            artifact_candidates.extend(
                requirement.get("repo") for requirement in additional_requirements if requirement.get("repo")
            )
            quantized_components = sorted(
                {component for profile in profiles for component in profile.get("quantizable_components", [])}
            )
            optional_runtime_profile_ids = list(
                dict.fromkeys(
                    profile_id
                    for profile in profiles
                    for profile_id in profile.get("optional_runtime_profiles", [])
                )
            )
            capability.update(
                {
                    "schemaVersion": 2,
                    "mediaKind": output_kind,
                    "supportTier": capability.get("supportTier") or "supported",
                    "pipelineClasses": pipeline_classes,
                    "executionProfiles": profiles,
                    "studioExecutionSpecs": specs_by_model.get(capability.get("modelType"), []),
                    "runnableModes": runnable_modes,
                    "inputContracts": capability.get("modeRequirements") or {},
                    "parameterAliases": {
                        "modelRepository": ["model_id", "model", "repo"],
                        "guidanceScale": ["guidance_scale", "true_cfg_scale", "guidance"],
                        "steps": ["num_inference_steps", "steps"],
                        "sourceImage": ["image", "reference_images"],
                        "maskImage": ["mask_image", "mask"],
                        "controlImage": ["control_image", "conditioning_image"],
                    },
                    "defaults": {
                        "dtype": capability.get("defaultDtype"),
                        "size": capability.get("defaultSize"),
                        "steps": capability.get("recommendedSteps"),
                        "guidanceScale": capability.get("recommendedGuidance"),
                        "offloadMode": (capability.get("offloadSupport") or {}).get("default"),
                    },
                    "artifactCandidates": list(dict.fromkeys(filter(None, artifact_candidates))),
                    "revisionCandidates": capability.get("revisionCandidates") or [],
                    "quantizationSupport": {
                        "defaultMode": (capability.get("lowVram") or {}).get("quantizationMode", "none"),
                        "components": quantized_components,
                        "offloadModes": (capability.get("offloadSupport") or {}).get("modes", []),
                    },
                    "qualificationStatus": capability.get("qualificationStatus") or "graph-qualified",
                    "optionalRuntimeProfileIds": optional_runtime_profile_ids,
                    "optionalRuntimeProfiles": public_optional_runtime_profiles(
                        optional_runtime_profile_ids
                    ),
                    # Aggregate the same public records sent above. Retained
                    # hidden loader profiles are compatibility authority, not
                    # undisclosed requirements of a new catalog admission.
                    "optionalRuntimeRequirement": optional_runtime_requirement_for_profiles(
                        tuple(DIFFUSERS_EXECUTION_PROFILES[profile["id"]] for profile in profiles),
                        catalog_resolver=request_optional_runtime_catalog,
                    ),
                }
            )
            if capability["studioExecutionSpecs"]:
                capability["studioExecutionSpecSchemaVersion"] = 1
                capability["studioExecutionSpecModes"] = sorted(
                    specification["mode"] for specification in capability["studioExecutionSpecs"]
                )
            capabilities.append(capability)
        experimental_capabilities = public_experimental_pipelines(
            observe_optional_runtime=True,
            optional_runtime_catalog_resolver=request_optional_runtime_catalog,
        )
        repository_profiles = {}
        profile_tasks_by_media = {}
        for capability in capabilities + experimental_capabilities:
            for profile in capability["executionProfiles"]:
                policy = DIFFUSERS_EXECUTION_PROFILES[profile["id"]].adapter_authoring
                for mode in profile["modes"]:
                    media = (capability.get("modeOutputKinds") or {}).get(mode, capability["mediaKind"])
                    profile_tasks_by_media.setdefault(profile["id"], {}).setdefault(media, set()).add(mode)
                    # Preserve every existing image sidecar; add other media
                    # only for an explicit reviewed policy of that same kind.
                    if media == "image" or (policy is not None and media == policy.media_kind):
                        repository_profiles[profile["id"]] = profile
        repository_revisions = catalog_profile_repository_revisions(list(repository_profiles.values()))
        for profiles in [published_execution_profiles, *[
            capability["executionProfiles"] for capability in capabilities + experimental_capabilities
        ]]:
            for profile in profiles:
                policy = DIFFUSERS_EXECUTION_PROFILES[profile["id"]].adapter_authoring
                if policy is None and "adapterAuthoring" in profile:
                    raise ValueError(f"Execution profile {profile['id']!r} published undeclared adapter authoring.")
                if policy is not None and policy.required_controls:
                    owner = self.modules.get(profile["loader_module"], {}).get(profile["loader_action"])
                    if type(owner) is not dict:
                        raise ValueError("Adapter authoring requires current registered loader metadata.")
                    policy.validate_required_controls(owner.get("params"))
                if policy is not None and policy.media_kind == "audio":
                    from modules.DiffusersAudio.main import AUDIO_PIPELINE_ADAPTERS

                    adapter = AUDIO_PIPELINE_ADAPTERS.get(profile["pipeline_class"])
                    registered = self.modules.get("modules.DiffusersAudio", {}).get("LoadAdapter", {})
                    params = registered.get("params", {}) if type(registered) is dict else {}
                    input_ = params.get("pipeline") if type(params) is dict else None
                    output = params.get("output") if type(params) is dict else None
                    signal = output.get("signal") if type(output) is dict else None
                    if (adapter is None or type(input_) is not dict or type(output) is not dict or type(signal) is not dict
                            or input_.get("type") != "audio_diffusion_pipeline"
                            or input_.get("display") != "input"
                            or input_.get("signalCompatibility") != {"required": True, "action": "$node"}
                            or input_.get("onSignal") != {"action": "signal", "target": "output"}
                            or signal.get("direction") != "output" or signal.get("origin") != "pipeline"
                            or output.get("type") != "audio_diffusion_pipeline"
                            or output.get("display") != "output"
                            or any(task not in adapter.modes or task not in adapter.contract_for_mode(task).signal_value(
                                adapter.pipeline_class, profile["default_repo"],
                            )["actions"].get("LoadAdapter", []) for task in policy.tasks)):
                        raise ValueError("Adapter authoring requires its current registered audio adapter contract.")
                if policy is not None and (
                    not set(policy.tasks).issubset(profile_tasks_by_media.get(profile["id"], {}).get(policy.media_kind, set()))
                    or profile.get("adapterAuthoring") != policy.to_public_dict()
                    or any(
                        {"repo": repo, "revision": revision} not in repository_revisions.get(profile["id"], [])
                        for repo, revision in policy.repository_revisions
                    )
                ):
                    raise ValueError(
                        f"Execution profile {profile['id']!r} adapter authoring does not match its reviewed {policy.media_kind} task and catalog."
                    )
                if profile["id"] in repository_revisions:
                    profile["repository_revisions"] = deepcopy(repository_revisions[profile["id"]])
        operation_contracts, pipeline_support = build_operation_catalog(
            self.modules, published_execution_profiles, catalog_resolver=request_optional_runtime_catalog,
        )
        if evaluation_authoring is not None:
            for profile in evaluation_authoring["executionProfiles"]:
                owners = [capability for capability in capabilities
                    if capability["modelType"] == profile["model_type"]
                    and capability["defaultRepo"] == profile["default_repo"]]
                if (len(owners) != 1 or any(owners[0].get(key) is not False for key in
                        ("autoEligible", "templateEligible", "galleryEligible", "liveProof"))
                        or any(row["pipelineClass"] == profile["pipeline_class"]
                            and any(task["executionProfileIds"] for task in row["tasks"])
                            for row in pipeline_support)):
                    raise ValueError("Evaluation authoring requires separate private model and pipeline metadata.")
        task_template_contracts = build_task_template_contracts(capabilities, execution_specs)
        task_contracts_by_model = {}
        for contract in task_template_contracts:
            task_contracts_by_model.setdefault(contract["modelType"], []).append(contract)
        for capability in capabilities:
            contracts = task_contracts_by_model.get(capability["modelType"], [])
            capability["taskTemplateContracts"] = contracts
            if contracts:
                capability["taskTemplateContractSchemaVersion"] = TASK_TEMPLATE_CONTRACT_SCHEMA_VERSION
                capability["taskTemplateContractModes"] = sorted(contract["mode"] for contract in contracts)
        if query:
            capabilities = [
                capability
                for capability in capabilities
                if query in capability.get("modelType", "").lower()
                or query in capability.get("label", "").lower()
                or query in capability.get("family", "").lower()
                or query in capability.get("defaultRepo", "").lower()
            ]
            returned_models = {capability["modelType"] for capability in capabilities}
            returned_pipelines = returned_models | {
                pipeline for capability in capabilities for pipeline in capability["pipelineClasses"]
            }
            operation_contracts = [
                contract for contract in operation_contracts
                if contract["pipelineClass"] in returned_pipelines or query in contract["pipelineClass"].lower()
            ]
            pipeline_support = [
                item for item in pipeline_support
                if item["pipelineClass"] in returned_pipelines or query in item["pipelineClass"].lower()
            ]
            task_template_contracts = [
                contract for contract in task_template_contracts if contract["modelType"] in returned_models
            ]
            if evaluation_authoring is not None:
                evaluation_authoring["executionProfiles"] = [
                    profile for profile in evaluation_authoring["executionProfiles"]
                    if profile["model_type"] in returned_models
                ]
                evaluation_profile_ids = {profile["id"]
                    for profile in evaluation_authoring["executionProfiles"]}
                evaluation_authoring["pipelineSupport"] = [
                    {**row, "tasks": [{**task, "executionProfileIds": [identity
                        for identity in task["executionProfileIds"] if identity in evaluation_profile_ids]}
                        for task in row["tasks"] if evaluation_profile_ids.intersection(task["executionProfileIds"])]}
                    for row in evaluation_authoring["pipelineSupport"]
                    if any(evaluation_profile_ids.intersection(task["executionProfileIds"]) for task in row["tasks"])
                ]
                if "authoringRecipes" in evaluation_authoring:
                    evaluation_authoring["authoringRecipes"] = [row for row in evaluation_authoring["authoringRecipes"]
                        if row["executionProfileId"] in evaluation_profile_ids]
                if not evaluation_authoring["executionProfiles"]:
                    evaluation_authoring = None

        return {
            "error": False,
            "schemaVersion": 2,
            "count": len(capabilities),
            "capabilities": capabilities,
            "taskTemplateContractSchemaVersion": TASK_TEMPLATE_CONTRACT_SCHEMA_VERSION,
            "taskTemplateContracts": task_template_contracts,
            "operationContractSchemaVersion": OPERATION_CONTRACT_SCHEMA_VERSION,
            "operationContracts": operation_contracts,
            "pipelineSupportSchemaVersion": 1,
            "pipelineSupport": pipeline_support,
            "sourceControlKinds": dict(SOURCE_CONTROL_KINDS),
            "diffusersExecutionProfiles": published_execution_profiles,
            "studioExecutionSpecs": execution_specs,
            "optionalRuntimeProfiles": public_optional_runtime_profiles(),
            "experimentalCapabilities": experimental_capabilities,
            **({"evaluationAuthoring": evaluation_authoring} if evaluation_authoring is not None else {}),
            "source": "modiff-backend",
        }

    async def _model_capabilities_response(self, query):
        """Return one pre-serialized capability catalog for the active generation."""
        async with self.control_snapshot_lock:
            generation = self.model_capabilities_cache_generation
            cached = self.model_capabilities_response_cache.get(query)
            if cached is not None and cached[0] == generation:
                return cached[1]

        body = await self._coalesced_control_response(
            ("model_capabilities", generation, query),
            lambda: self._json_response_bytes(self._build_model_capabilities_payload(query)),
        )
        async with self.control_snapshot_lock:
            if self.model_capabilities_cache_generation == generation:
                # The unfiltered Studio request is primed at startup. Bound
                # optional query variants so arbitrary search strings cannot
                # turn the response cache into unbounded process memory.
                if query == "" or query in self.model_capabilities_response_cache:
                    self.model_capabilities_response_cache[query] = (generation, body)
                elif len(self.model_capabilities_response_cache) < 16:
                    self.model_capabilities_response_cache[query] = (generation, body)
        return body

    async def _invalidate_model_capabilities_response(self):
        """Advance the catalog generation after an in-process runtime mutation."""
        async with self.control_snapshot_lock:
            self.model_capabilities_cache_generation += 1
            self.model_capabilities_response_cache.clear()

    async def model_capabilities(self, request):
        query = str(request.query.get("q", "")).lower().strip()
        body = await self._model_capabilities_response(query)
        return web.Response(body=body, content_type="application/json")

    async def resolve_operation(self, request):
        """Read-only authoring schema over the same ordinary registered actions."""
        from modiff.operation_catalog import resolve_operation

        try:
            selection = await request.json()
            catalog_bytes = await self._model_capabilities_response("")

            def describe():
                contracts = json.loads(catalog_bytes)["operationContracts"]
                resolved = resolve_operation(self.modules, contracts, selection)
                return {
                    "schemaVersion": 1,
                    "operation": resolved["operation"],
                    "node": self._describe_registered_node(resolved["module"], resolved["action"], resolved),
                }

            payload = await asyncio.to_thread(describe)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(payload)

    async def resolve_operation_starter(self, request):
        """Describe ordinary nodes and reviewed wires; never execute or install."""
        from modiff.operation_starters import resolve_operation_starter

        try:
            selection = await request.json()
            catalog_bytes = await self._model_capabilities_response("")

            def describe():
                contracts = json.loads(catalog_bytes)["operationContracts"]
                payload = resolve_operation_starter(self.modules, contracts, selection)
                payload["nodes"] = [
                    {"operation": node["operation"],
                     "node": self._describe_registered_node(node["module"], node["action"], node)}
                    for node in payload["nodes"]
                ]
                return payload

            payload = await asyncio.to_thread(describe)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(payload)

    async def resolve_task_starter(self, request):
        """Task-first authoring; only inspect existing artifacts and memory recipes."""
        from modiff.task_authoring import resolve_task_starter
        from modiff.auto_resource import artifact_revision_cache_status
        from modiff.model_artifact_catalog import require_catalog_revision
        from modiff.workflow_auto_resource import build_workflow_auto_plan

        try:
            selection = await request.json()
            catalog_bytes = await self._model_capabilities_response("")

            def describe():
                local_models = get_local_models(models_only=True)
                if self.current_task:
                    # Authoring cannot observe live model ownership while an
                    # active task may hold accelerator/runtime locks. Run will
                    # recheck the submitted graph using actual free capacity.
                    fingerprint = self._runtime_fingerprint_for_control_request()
                    cache_snapshot = {}
                else:
                    # New starter IDs cannot reuse a previous graph owner, but
                    # measured prior weights may permit release-and-recheck.
                    # Do not also uplift allocator capacity for this graph plan.
                    fingerprint = self._runtime_fingerprint()
                    cache_snapshot = self._workflow_auto_cache_snapshot()
                artifacts = {}

                def installed(profile):
                    # These reviewed local processors have no model artifact.
                    # Runtime readiness and Auto capacity are checked separately.
                    if profile["execution_path"] == "builtin-image-operation":
                        return True
                    repo = profile["default_repo"]
                    try:
                        revision = require_catalog_revision(repo, model_type=profile["model_type"])
                    except ValueError:
                        return False
                    key = (repo, revision)
                    if key not in artifacts:
                        artifacts[key] = artifact_revision_cache_status(repo, revision, local_models)
                    return artifacts[key].get("complete") is True

                def inspect(graph):
                    return build_workflow_auto_plan(
                        graph, runtime_fingerprint=fingerprint, local_models=local_models, data_dir=self.data_dir,
                        cache_snapshot=cache_snapshot,
                    )

                result = resolve_task_starter(
                    self.modules, json.loads(catalog_bytes), selection,
                    installed=installed, inspect_resources=inspect,
                )
                result["starter"]["nodes"] = [
                    {"operation": node["operation"],
                     "node": self._describe_registered_node(node["module"], node["action"], node)}
                    for node in result["starter"]["nodes"]
                ]
                return result

            return web.json_response(await asyncio.to_thread(describe))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

    def _auto_resource_runtime_block(self, *, runtime_fingerprint=None):
        cached = (
            runtime_fingerprint.get('hardware') if isinstance(runtime_fingerprint, dict) else
            self._last_runtime_fingerprint.get("hardware")
            if self.current_task and isinstance(self._last_runtime_fingerprint, dict)
            else None
        )
        hardware = deepcopy(cached) if isinstance(cached, dict) else get_hardware_snapshot(self.data_dir, refresh=True)
        profile = self._observe_runtime_profile(hardware, runtime_fingerprint or getattr(self, '_last_runtime_fingerprint', None))
        if profile.get("execution_ready"):
            return None
        profile_issues = [issue for issue in profile.get("issues", []) if issue.get("severity") == "error"]
        message = (
            profile_issues[0].get("message")
            if profile_issues
            else "The managed runtime environment is not ready for execution."
        )
        return {
            "error": False,
            "schemaVersion": 2,
            "resourceMode": "auto",
            "status": "needs_setup",
            "readiness": "needs_setup",
            "statusLabel": "Runtime needs repair",
            "blockingReason": message,
            "healthBadge": "Needs setup",
            "compatibility": {
                "state": "needs_setup",
                "severity": "error",
                "code": "runtime_profile_mismatch",
                "summary": "Runtime needs repair",
                "detail": message,
                "action": {
                    "type": "repair_environment",
                    "label": "Open Setup",
                    "command": profile.get("repair_command"),
                },
                "source": "backend_auto_planner",
            },
            "canAutoRun": False,
            "issue": {
                "code": "runtime_profile_mismatch",
                "category": "environment",
                "message": message,
                "issues": profile_issues,
            },
            "repairAction": {
                "type": "open_setup",
                "label": "Open Setup",
                "command": profile.get("repair_command"),
            },
            "runtimeProfile": profile,
            "selectedCandidate": None,
            "candidates": [],
            "checkedAt": int(time.time() * 1000),
        }

    def _auto_planning_runtime_fingerprint(self):
        """Forecast free capacity plus idle CUDA allocator reservations.

        Form and model-catalog plans are advisory cold-load forecasts. Between
        graph runs, idle allocator blocks can be released without unloading a
        resident pipeline; live weight storage requires an owner-aware graph
        plan or a real release followed by another capacity sample.

        Add only reserved-minus-allocated storage back to the free-memory
        sample, capped by physical capacity. Live weights and outputs remain
        allocated; they do not become free through this form-level forecast.
        Workflow planning separately measures and validates reusable owners.
        External process memory remains unavailable. Dispatch samples actual
        resources again before execution.
        """
        cached_identity = isinstance(self._last_runtime_fingerprint, dict)
        fingerprint = self._runtime_fingerprint_for_control_request()
        # During an active model call the cached fingerprint was captured
        # immediately before execution and already describes the capacity that
        # will be available after that run. Do not call torch.cuda memory APIs
        # here: some ROCm/CUDA loaders hold runtime locks while materializing
        # weights, and a refresh-time planning request must remain responsive.
        if self.current_task:
            return fingerprint
        if cached_identity and isinstance(fingerprint.get("hardware"), dict):
            # Runtime identity is cached, but host capacity changes after model
            # release and with external pressure. An old RAM sample can reject
            # every subsequent Run even after enough memory becomes available.
            # Refresh only the inexpensive OS sample; never probe accelerators
            # here or rewrite the fingerprint used by execution receipts.
            from modiff.hardware import system_memory_snapshot

            try:
                memory = system_memory_snapshot()
            except Exception:
                memory = {}
            system = fingerprint["hardware"].setdefault("system", {})
            if isinstance(system, dict):
                for field, source in (
                    ("ram_total", "total_bytes"),
                    ("ram_free", "free_bytes"),
                    ("ram_available", "available_bytes"),
                ):
                    value = memory.get(source)
                    system[field] = value if type(value) is int and value >= 0 else None
        if not (self.node_cache or memory_manager.cache):
            return fingerprint

        hardware = fingerprint.get("hardware") if isinstance(fingerprint, dict) else None
        devices = hardware.get("devices") if isinstance(hardware, dict) else None
        if not isinstance(devices, list):
            return fingerprint

        try:
            torch = import_module("torch")
            if not bool(torch.cuda.is_available()):
                return fingerprint
        except Exception:
            return fingerprint

        adjusted = deepcopy(fingerprint)
        adjusted_hardware = adjusted.get("hardware")
        adjusted_devices = adjusted_hardware.get("devices") if isinstance(adjusted_hardware, dict) else None
        if not isinstance(adjusted_devices, list):
            return fingerprint

        reclaimable_by_index = {}
        for index in range(int(torch.cuda.device_count())):
            try:
                reserved = int(torch.cuda.memory_reserved(index))
                allocated = int(torch.cuda.memory_allocated(index))
                reclaimable_by_index[index] = max(0, reserved - allocated) if min(reserved, allocated) >= 0 else 0
            except Exception:
                reclaimable_by_index[index] = 0

        for device in adjusted_devices:
            if not isinstance(device, dict) or device.get("type") != "cuda":
                continue
            try:
                index = int(device.get("index") or 0)
            except (TypeError, ValueError):
                index = 0
            reclaimable = reclaimable_by_index.get(index, 0)
            if reclaimable <= 0:
                continue
            totals = [
                value
                for value in (
                    device.get("torch_vram_total"),
                    device.get("vram_total"),
                )
                if isinstance(value, int) and value > 0
            ]
            total = min(totals) if totals else None
            for key in ("torch_vram_free", "vram_free"):
                free = device.get(key)
                if not isinstance(free, int):
                    continue
                capacity = total
                if key == "torch_vram_free" and device.get("memory_kind") in {"shared", "unified"}:
                    accessible = device.get("torch_vram_total")
                    if isinstance(accessible, int) and accessible > 0:
                        capacity = accessible
                device[key] = min(capacity, free + reclaimable) if capacity is not None else free + reclaimable
            device["modiff_reclaimable_vram"] = reclaimable

        torch_state = adjusted_hardware.get("torch") if isinstance(adjusted_hardware, dict) else None
        if isinstance(torch_state, dict):
            reclaimable = reclaimable_by_index.get(0, 0)
            free = torch_state.get("cuda_memory_free_bytes")
            total = torch_state.get("cuda_memory_total_bytes") or torch_state.get("cuda_device_total_memory_bytes")
            if reclaimable > 0 and isinstance(free, int):
                torch_state["cuda_memory_free_bytes"] = (
                    min(total, free + reclaimable) if isinstance(total, int) and total > 0 else free + reclaimable
                )
        return adjusted

    async def _auto_resource_response(self, payload, *, batch=False):
        # Wait for the same in-flight disk scan on the event loop. Waiting
        # inside a worker would still exhaust the executor used to serve files.
        def inspect_inventory():
            runtime_block = self._auto_resource_runtime_block()
            return runtime_block, None if runtime_block else get_local_models(models_only=True)

        runtime_block, local_models = await self._coalesced_control_response(
            "auto_plan_inventory", inspect_inventory
        )
        return await asyncio.to_thread(
            self._build_auto_resource_response, payload, runtime_block, local_models, batch=batch
        )

    def _build_auto_resource_response(self, payload, runtime_block, local_models, *, batch=False):
        """Evaluate each advisory plan with its own resource forecast and request."""
        if runtime_block:
            if not batch:
                return self._json_response_bytes(runtime_block)
            forms = payload.get("forms", []) if isinstance(payload, dict) else []
            keys = payload.get("keys", []) if isinstance(payload, dict) else []
            plans = []
            for index, _form in enumerate(forms):
                plan = {**runtime_block, "requestIndex": index}
                if index < len(keys) and keys[index]:
                    plan["planKey"] = str(keys[index])
                plans.append(plan)
            return self._json_response_bytes({
                "error": False,
                "schemaVersion": 2,
                "resourceMode": "auto",
                "count": len(plans),
                "plans": plans,
                "checkedAt": int(time.time() * 1000),
            })
        kwargs = {
            "runtime_fingerprint": self._auto_planning_runtime_fingerprint(),
            "local_models": local_models,
            "data_dir": self.data_dir,
        }
        if batch:
            result = build_auto_resource_plans(payload if isinstance(payload, dict) else {}, **kwargs)
        else:
            result = build_auto_resource_plan(
                payload if isinstance(payload, dict) else {},
                history=read_auto_resource_history(self.data_dir),
                **kwargs,
            )
        return self._json_response_bytes(result)

    def _prepare_workflow_auto_data(self, graph, plan):
        from modiff.workflow_auto_values import RUNTIME_VALUES
        prepared, values = set(), {}
        order = list(dict.fromkeys(key for path in graph["paths"] for key in path))
        # The same executor dispatches each supplier exactly once for this run.
        # No prior-run cache output is accepted as a resource bound.
        for _ in range(len(order) + 1):
            needed = set(plan.get("preparationNodeIds", [])) - prepared
            if not needed:
                if plan.get("requiresPreparation"):
                    raise self._auto_resource_contract_error("Auto data preparation could not resolve a resource control.")
                return plan, prepared
            for node_id in order:
                if node_id not in needed:
                    continue
                if self.interrupt_flag:
                    raise self._auto_resource_contract_error("Auto data preparation was cancelled.")
                cached = self.node_cache.get(node_id)
                if callable(getattr(cached, "invalidate_cache", None)):
                    cached.invalidate_cache()
                self.execute_node(node_id, graph["nodes"][node_id], graph["sid"])
                output = self.node_cache[node_id].output
                if not isinstance(output, dict):
                    raise self._auto_resource_contract_error("The data supplier returned an invalid output contract.")
                values.update({(node_id, key): value for key, value in output.items()})
                prepared.add(node_id)
            token = RUNTIME_VALUES.set(values)
            try:
                plan = self._build_workflow_auto_plan(graph, dispatch=True)
            finally:
                RUNTIME_VALUES.reset(token)
            if not plan["canAutoRun"]:
                return plan, prepared
        raise self._auto_resource_contract_error("Auto data preparation exceeded its graph bound.")

    def _prepare_workflow_auto_cache(self, graph, plan, prepared_nodes=()):
        if not plan.get("requiresCachePreparation") or not plan["canAutoRun"]:
            return plan, None
        from modiff.ancillary_owner_lifecycle import defer_preview_auto_cache
        scoped = defer_preview_auto_cache(self, plan)
        if scoped is not None:
            return scoped
        from modiff.workflow_auto_values import RUNTIME_VALUES
        self.queue_message({"type": "auto_resource_cleanup", "sid": graph["sid"],
            "task_id": self.current_task.get("task_id") if self.current_task else None,
            "performed": False, "reasons": ["checking memory after releasing previous model cache"],
            "message": "Releasing previous model cache, then checking actual available memory."})
        retained = {key: self.node_cache[key] for key in prepared_nodes if key in self.node_cache}
        values = {(key, field): value for key, node in retained.items() for field, value in node.output.items()}
        cleanup = self._release_runtime_caches_for_retry()
        self.node_cache.update(retained)
        if cleanup.get("errors"):
            raise self._auto_resource_contract_error("Auto cache preparation failed: " + "; ".join(cleanup["errors"]))
        token = RUNTIME_VALUES.set(values)
        try:
            refreshed = self._build_workflow_auto_plan(graph, dispatch=True)
        finally:
            RUNTIME_VALUES.reset(token)
        if refreshed.get("requiresCachePreparation"):
            raise self._auto_resource_contract_error("Auto cache preparation did not release enough memory. Close other memory-heavy applications and Run again.")
        self.queue_message({"type": "auto_resource_cleanup", "sid": graph["sid"],
            "task_id": self.current_task.get("task_id") if self.current_task else None,
            "performed": True, "reasons": ["previous model cache released; actual memory rechecked"],
            "cleanup": cleanup, "available": refreshed.get("available", {})})
        return refreshed, cleanup

    def _record_workflow_auto_owner(self, owner):
        """Bind reuse to a successful live loader without retaining its model."""
        import weakref
        cached = self.node_cache.get(owner["nodeId"])
        if not getattr(cached, "_cache_valid", False) or getattr(cached, "_cache_invalidated", False):
            return
        try:
            reference = weakref.ref(cached)
        except TypeError:
            return
        records = getattr(self, "_workflow_auto_owner_records", None)
        if records is None:
            self._workflow_auto_owner_records = records = {}
        dependencies, pending = {}, list(getattr(cached, "_cache_input_sources", ()))
        while pending:
            node_id = pending.pop()
            if node_id in dependencies or node_id == owner["nodeId"]:
                continue
            source = self.node_cache.get(node_id)
            if source is None:
                return
            try:
                dependencies[node_id] = (weakref.ref(source), id(source.output),
                    getattr(source, "_cache_input_snapshot", None), getattr(source, "_cache_implementation", None))
            except TypeError:
                return
            pending.extend(getattr(source, "_cache_input_sources", ()))
        from modiff.modular_runtime_policy import runtime_policy_from_settings
        policy_settings = (getattr(cached, '_loader_diagnostics', {}) or {}).get('runtime_policy', {}).get('requested')
        if policy_settings is None and (getattr(cached, 'module_name', None), getattr(cached, 'class_name', None)) == ('modules.ModularDiffusers', 'ModelsLoader'):
            policy_settings = owner.get('settings')
        native_binding = None
        if owner.get('parameterResidencyRequirements'):
            manager = getattr(sys.modules.get('modules.ModularDiffusers'), 'components', None)
            registered = getattr(manager, 'components', {})
            collection = frozenset(getattr(manager, 'collections', {}).get(owner['nodeId'], ()))
            required = (getattr(cached, '_loader_diagnostics', {}) or {}).get('required_components')
            bundle = cached.output.get('pipeline_components') if isinstance(cached.output, dict) else None
            pipeline = getattr(cached, 'loader', None)
            # Only a complete ordinary native loader result can waive a cold
            # loading phase. No metadata/property/model method is executed.
            if (not isinstance(required, list) or not 0 < len(required) <= 128
                    or any(not isinstance(name, str) for name in required)
                    or not isinstance(bundle, dict) or len(bundle) > 128
                    or not set(required) <= bundle.keys() or not collection or len(collection) > 128):
                records.pop(owner['nodeId'], None)
                return
            try:
                pipeline_state = vars(pipeline)
                members, supporting_models = {}, {}
                for name, descriptor in bundle.items():
                    component_id = descriptor.get('model_id') if isinstance(descriptor, dict) else None
                    if not component_id and name not in required:
                        continue  # Non-component annotations are not loader weights.
                    component = registered.get(component_id) if isinstance(component_id, str) else None
                    if (component is None and name not in required
                            and component_id in getattr(cached, '_mm_models', ())
                            and descriptor.get('owner_node_id') == owner['nodeId']):
                        supporting = memory_manager.cache.get(component_id, {}).get('model')
                        if supporting is None:
                            records.pop(owner['nodeId'], None)
                            return
                        supporting_models[name] = (component_id, weakref.ref(supporting))
                        continue
                    if component is None or component_id not in collection or pipeline_state.get(name) is not component:
                        records.pop(owner['nodeId'], None)
                        return
                    members[name] = (component_id, weakref.ref(component))
                native_binding = {'pipeline': weakref.ref(pipeline), 'collection': collection,
                                  'required': tuple(required), 'members': members,
                                  'supportingModels': supporting_models}
            except TypeError:
                records.pop(owner['nodeId'], None)
                return
        records[owner["nodeId"]] = {"node": reference, "outputIdentity": id(cached.output),
                                   "cacheKey": owner["cacheKey"], "dependencies": dependencies,
                                   "runtimePolicy": runtime_policy_from_settings(policy_settings) if policy_settings is not None else None,
                                   "inputSnapshot": getattr(cached, "_cache_input_snapshot", None),
                                   "implementation": getattr(cached, "_cache_implementation", None),
                                   **({'nativeComponentBinding': native_binding} if native_binding else {})}

    def _prepare_workflow_auto_owner_policies(self, graph, plan, prepared_nodes=()):
        """Destroy a policy-incompatible owner before replacement allocation.

        The aggregate resource signature owns family/placement turnover. Native
        policy changes are local to the affected owner and its cached consumers:
        clearing every collection would destroy unrelated shared hooks/models.
        This runs on the ordinary executor's cache lease, after data preparation.
        """
        policies = {owner['nodeId']: owner['settings'] for owner in plan['loaders']
                    if (graph['nodes'][owner['nodeId']]['module'], graph['nodes'][owner['nodeId']]['action'])
                    == ('modules.ModularDiffusers', 'ModelsLoader')}
        from modiff.native_disk_lora import graph_disk_lora_policy, graph_dispatch_inputs
        disk_policies, disk_inputs, recompute = {}, {}, set()
        for owner in plan['loaders']:
            node_id = owner['nodeId']
            if node_id not in policies:
                continue
            settings = {**owner['settings'],
                        'model_type': owner.get('modelType', owner['settings'].get('model_type')),
                        'repo_id': owner.get('repository', owner['settings'].get('repo_id'))}
            from modiff.native_component_lora import current_component_lora_context
            disk_policies[node_id] = graph_disk_lora_policy(settings, graph, node_id,
                component_context=current_component_lora_context(node_id))
            if disk_policies[node_id] is None and not getattr(self.node_cache.get(node_id), '_native_disk_lora_state', None):
                continue
            disk_inputs[node_id], changed = graph_dispatch_inputs(graph, node_id, self.node_cache, prepared_nodes)
            if changed:
                recompute.add(node_id)
        return self._prepare_native_owner_runtime_policies(
            policies, graph['sid'], disk_policies=disk_policies, disk_inputs=disk_inputs, recompute=recompute,
        )

    def _prepare_direct_pipeline_owner_policies(self, graph, policies):
        """Destroy changed direct mutation owners on the ordinary cache lease."""
        from modiff.diffusers_pipeline_mutations import changed_mutation_owners
        from modiff.workflow_auto_lifecycle import release_owner_caches

        changed = changed_mutation_owners(self, policies)
        if not changed:
            return None
        targets = set(self._dependent_cache_nodes(changed))
        # Cached edges retain the former owner; submitted edges identify newly
        # reassigned consumers. Neither traversal executes or trusts suppliers.
        executable = {key for path in graph['paths'] for key in path}
        while True:
            added = {key for key in executable - targets if any(
                param.get('sourceId') in targets for param in graph['nodes'][key].get('params', {}).values()
            )}
            if not added:
                break
            targets.update(added)
        released = release_owner_caches(self, {
            'ownerIds': changed, 'nodeIds': sorted(targets), 'retainOutputs': {}, 'retainMaterialOutputs': True,
        }, memory_manager)
        records = getattr(self, '_direct_pipeline_mutation_records', {})
        for node_id in targets:
            records.pop(node_id, None)
        self.queue_message({'type': 'runtime_resource_cleanup', 'sid': graph['sid'], 'performed': True,
            'task_id': self.current_task.get('task_id') if self.current_task else None,
            'reasons': ['direct pipeline mutation policy changed'], **released})
        return released

    def _prepare_native_owner_runtime_policies(self, policies, sid, *, resolved=False, recompute=False,
                                               disk_policies=None, disk_inputs=None):
        """Release exact incompatible native ownership on the executor lease."""
        from modiff.modular_runtime_policy import runtime_policy_from_settings
        from modiff.attention_probe import preflight_required_attention
        from modiff.workflow_auto_lifecycle import release_owner_caches
        from modiff.native_disk_lora import disk_lora_binding_matches, dispatch_inputs, requested_disk_lora_policy
        native_manager = getattr(sys.modules.get('modules.ModularDiffusers'), 'components', None)

        records = getattr(self, '_workflow_auto_owner_records', {})
        changed = []
        for node_id, settings in policies.items():
            preflight_required_attention(settings.get('attention_backend'), settings.get('device'), settings.get('model_type'))
            cached = self.node_cache.get(node_id)
            if cached is None:
                continue
            diagnostics = getattr(cached, '_loader_diagnostics', {}) or {}
            previous = diagnostics.get('runtime_policy', {}).get('requested')
            if previous is None:
                record = records.get(node_id, {})
                if record.get('node', lambda: None)() is cached and record.get('outputIdentity') == id(cached.output):
                    previous = record.get('runtimePolicy')
            policy_changed = previous is not None and runtime_policy_from_settings(previous) != runtime_policy_from_settings(settings)
            from modiff.native_component_lora import current_component_lora_context
            component_context = current_component_lora_context(node_id)
            if resolved and component_context is not None:
                from modiff.auxiliary_lora import resolve_lora_descriptors
                from modiff.native_component_lora import validate_retained_factor_shapes
                submitted_loras = settings.get('lora_list')
                validate_retained_factor_shapes(cached, component_context,
                    resolve_lora_descriptors(submitted_loras) if submitted_loras not in (None, []) else [], native_manager)
            disk_policy = requested_disk_lora_policy(settings, component_context=component_context) \
                if resolved else (disk_policies or {}).get(node_id)
            state = getattr(cached, '_native_disk_lora_state', None)
            if resolved or disk_policies is not None:
                if disk_policy is not None or state:
                    snapshot = dispatch_inputs(settings) if resolved else (disk_inputs or {}).get(node_id)
                    force = recompute is True or isinstance(recompute, set) and node_id in recompute
                    policy_changed = policy_changed or force or not disk_lora_binding_matches(cached, disk_policy, native_manager) \
                        or snapshot is None or state.get('dispatchInputs') != snapshot
            if policy_changed:
                changed.append(node_id)
        # Do not keep the last cached loader alive through the destruction check.
        cached = None
        if not changed:
            return None
        from modiff.native_component_lora import assert_component_release_exclusive
        supporting = assert_component_release_exclusive(self, changed, native_manager)
        targets = self._dependent_cache_nodes(changed)
        released = release_owner_caches(self, {
            'ownerIds': changed, 'nodeIds': targets, 'retainOutputs': {}, 'retainMaterialOutputs': True,
        }, memory_manager)
        if any(reference() is not None for _model_id, reference in supporting):
            raise ValueError('Stopped before replacement: native component/safety references remain alive.')
        for node_id in targets:
            records.pop(node_id, None)
        self.queue_message({'type': 'auto_resource_cleanup', 'sid': sid, 'performed': True,
            'task_id': self.current_task.get('task_id') if self.current_task else None,
            'reasons': ['native model owner policy changed'], **released})
        return released

    def _workflow_auto_cache_snapshot(self):
        """Count unique live weight storage, not RSS or presumed freed bytes.

        Read registered component ownership and ordinary model-manager records.
        Walking base Module dictionaries avoids invoking custom model methods
        or executing data suppliers. Unknown/meta/packed storage earns no credit.
        """
        torch_runtime = import_module("torch")
        module_type, tensor_type = torch_runtime.nn.Module, torch_runtime.Tensor
        tensor_types = {tensor_type, torch_runtime.nn.Parameter}
        group_runtime = sys.modules.get('diffusers.hooks.group_offloading')
        hook_runtime = sys.modules.get('diffusers.hooks.hooks')
        group_types = vars(group_runtime) if group_runtime is not None else {}
        registry_type = vars(hook_runtime).get('HookRegistry') if hook_runtime is not None else None
        accelerate_hooks = sys.modules.get('accelerate.hooks')
        accelerate_types = vars(accelerate_hooks) if accelerate_hooks is not None else {}
        accelerate_offload = sys.modules.get('accelerate.utils.offload')
        prefixed_type = vars(accelerate_offload).get('PrefixedDataset') if accelerate_offload is not None else None

        def base_state(value):
            try:
                return object.__getattribute__(value, '__dict__')
            except AttributeError:
                return {}

        def storage_key(tensor):
            if type(tensor) not in tensor_types or tensor.device.type not in {'cpu', 'cuda', 'mps', 'xpu'}:
                return None
            try:
                storage = tensor_type.untyped_storage(tensor)
                size = int(storage.nbytes())
                return (str(tensor.device), int(storage.data_ptr()), size) if size else None
            except (RuntimeError, NotImplementedError):
                return None

        def disk_placeholder_keys(state):
            registry = state.get('_diffusers_hook')
            if registry_type is None or type(registry) is not registry_type:
                return ()
            hooks = base_state(registry).get('hooks')
            if type(hooks) is not dict:
                return ()
            keys = set()
            for hook in hooks.values():
                if type(hook) is not group_types.get('GroupOffloadingHook'):
                    continue
                group = base_state(hook).get('group')
                if type(group) is not group_types.get('ModuleGroup'):
                    continue
                values = base_state(group)
                if (values.get('_is_offloaded_to_disk') is not True
                        or type(values.get('offload_to_disk_path')) is not str
                        or not values['offload_to_disk_path']
                        or type(values.get('offload_device')) is not torch_runtime.device
                        or values['offload_device'].type != 'cpu'
                        or type(values.get('onload_device')) is not torch_runtime.device
                        or values['onload_device'].type not in {'cuda', 'xpu', 'mps'}
                        or type(values.get('tensor_to_key')) is not dict):
                    continue
                # The SDK keeps its disk flag true after onload. Only the exact
                # CPU tensor storage is a placeholder; live GPU weights and
                # unrelated CPU parameters/buffers remain measurable storage.
                for tensor in values['tensor_to_key']:
                    key = storage_key(tensor)
                    if key is not None and key[0] == 'cpu':
                        keys.add(key)
            return keys

        def accelerate_cpu_storages(state):
            # Sequential CPU hooks replace Module tensors with meta tensors;
            # their original CPU storage remains in the official hook's map.
            # Inspect only already-loaded exact hook types and plain dicts.
            # Lazy/disk/custom mappings must never be queried or materialized.
            pending, seen, result = [state.get('_hf_hook')], set(), {}
            while pending and len(seen) < 256:
                hook = pending.pop()
                if id(hook) in seen:
                    continue
                seen.add(id(hook))
                if (type(hook) is not accelerate_types.get('SequentialHook')
                        and type(hook) is not accelerate_types.get('AlignDevicesHook')):
                    continue
                values = base_state(hook)
                if type(hook) is accelerate_types.get('SequentialHook'):
                    children = values.get('hooks')
                    if type(children) is tuple and len(children) <= 32:
                        pending.extend(children)
                    continue
                if type(hook) is not accelerate_types.get('AlignDevicesHook') or values.get('offload') is not True:
                    continue
                names, mapping = values.get('original_devices'), values.get('weights_map')
                if type(names) is not dict or len(names) > 100_000:
                    continue
                prefix = ''
                for _ in range(32):
                    if prefixed_type is None or type(mapping) is not prefixed_type:
                        break
                    data = base_state(mapping)
                    part = data.get('prefix')
                    if type(part) is not str or len(prefix) + len(part) > 4096:
                        mapping = None
                        break
                    prefix, mapping = part + prefix, data.get('dataset')
                if type(mapping) is not dict:
                    continue
                for name in names:
                    if type(name) is not str:
                        continue
                    key = storage_key(mapping.get(prefix + name))
                    if key is not None and key[0] == 'cpu':
                        result[key] = ('systemRamBytes', key[2])
            return result

        excluded_storage = set()

        def storages(models):
            pending, seen, result, placeholders = list(models), set(), {}, set()
            while pending:
                model = pending.pop()
                if id(model) in seen:
                    continue
                seen.add(id(model))
                try:
                    state = object.__getattribute__(model, "__dict__")
                except AttributeError:
                    state = {}
                if isinstance(model, module_type):
                    placeholders.update(disk_placeholder_keys(state))
                    result.update(accelerate_cpu_storages(state))
                    pending.extend((state.get("_modules") or {}).values())
                    tensors = [*(state.get("_parameters") or {}).values(), *(state.get("_buffers") or {}).values()]
                    for tensor in tensors:
                        key = storage_key(tensor)
                        if key is not None:
                            result[key] = ("systemRamBytes" if tensor.device.type == "cpu" else "vramBytes", key[2])
                else:
                    # Official pipeline components are stored as direct Module
                    # attributes; no pipeline.components property is called.
                    pending.extend(value for value in state.values() if isinstance(value, module_type))
            excluded_storage.update(placeholders)
            return {key: value for key, value in result.items() if key not in excluded_storage}

        manager = getattr(sys.modules.get("modules.ModularDiffusers"), "components", None)
        collections = dict(getattr(manager, "collections", {}) or {})
        components = dict(getattr(manager, "components", {}) or {})
        models = dict(memory_manager.cache)
        records = getattr(self, "_workflow_auto_owner_records", {})
        from modiff.node_cache_identity import implementation_identity, input_snapshot

        def reusable(node):
            if not getattr(node, "_cache_valid", False) or getattr(node, "_cache_invalidated", False):
                return False
            if any(key not in models for key in getattr(node, "_mm_models", ())):
                return False
            implementation = getattr(node, "_cache_implementation", None)
            if implementation is not None and implementation != implementation_identity(node):
                return False
            loaded = sys.modules.get(f"{getattr(node, 'module_name', '')}.main")
            action = getattr(loaded, getattr(node, "class_name", ""), None)
            if isinstance(action, type) and type(node) is not action:
                return False
            snapshot = getattr(node, "_cache_input_snapshot", None)
            if snapshot is not None:
                ignored = set(getattr(node, "cache_ignored_params", ()) or ())
                if snapshot != input_snapshot({key: value for key, value in node.params.items() if key not in ignored}):
                    return False
            return True

        def complete_native_owner(node_id, cached, binding):
            pipeline = getattr(cached, 'loader', None)
            bundle = cached.output.get('pipeline_components') if isinstance(cached.output, dict) else None
            required = (getattr(cached, '_loader_diagnostics', {}) or {}).get('required_components')
            if (binding['pipeline']() is not pipeline or pipeline is None or not isinstance(bundle, dict)
                    or tuple(required or ()) != binding['required']
                    or frozenset(collections.get(node_id, ())) != binding['collection']):
                return False
            state = vars(pipeline)
            current_members = {name: item.get('model_id') for name, item in bundle.items()
                               if isinstance(item, dict) and item.get('model_id')}
            expected_members = {name: item[0] for name, item in
                                {**binding['members'], **binding['supportingModels']}.items()}
            if current_members != expected_members:
                return False
            if any(reference() is None or models.get(component_id, {}).get('model') is not reference()
                   or component_id not in getattr(cached, '_mm_models', ())
                   or bundle[name].get('owner_node_id') != node_id
                   for name, (component_id, reference) in binding['supportingModels'].items()):
                return False
            return all(reference() is not None and components.get(component_id) is reference()
                       and state.get(name) is reference()
                       for name, (component_id, reference) in binding['members'].items())

        owned, owner_storages = {}, {}
        all_storage = storages([*components.values(), *(item.get("model") for item in models.values())])
        for node_id, record in list(records.items()):
            cached = self.node_cache.get(node_id)
            if (record["node"]() is not cached or cached is None
                    or not reusable(cached) or record["outputIdentity"] != id(cached.output)
                    or record["inputSnapshot"] != getattr(cached, "_cache_input_snapshot", None)
                    or record["implementation"] != getattr(cached, "_cache_implementation", None)
                    or record.get('nativeComponentBinding') and not complete_native_owner(
                        node_id, cached, record['nativeComponentBinding'])
                    or any(reference() is not self.node_cache.get(key)
                           or reference() is None or id(reference().output) != output_id
                           or snapshot != getattr(reference(), "_cache_input_snapshot", None)
                           or implementation != getattr(reference(), "_cache_implementation", None)
                           or not reusable(reference())
                           for key, (reference, output_id, snapshot, implementation) in record["dependencies"].items())):
                records.pop(node_id, None)
                continue
            selected = [components[key] for key in collections.get(node_id, ()) if key in components]
            selected.extend(models[key].get("model") for key in getattr(cached, "_mm_models", ()) if key in models)
            selected.extend(value for key, value in vars(cached).items() if key in {"loader", "pipeline"})
            found = storages(selected)
            all_storage.update(found)
            entry = {"cacheKey": record["cacheKey"], "systemRamBytes": 0, "vramBytes": 0, "weightStorage": []}
            if record.get('nativeComponentBinding'):
                entry['loadingPhaseReusable'] = True
            owned[node_id] = entry
            owner_storages[node_id] = found
        # An alias owned by a plain component cannot revive storage excluded by
        # another installed disk hook. Finish discovery before granting credit.
        for node_id, found in owner_storages.items():
            for key, (pool, size) in found.items():
                if key not in excluded_storage:
                    # Preserve each eligible owner's storage until the planner
                    # selects current owners, then deduplicate their reuse credit.
                    owned[node_id][pool] += size
                    owned[node_id]["weightStorage"].append({
                        "id": f"{key[0]}:{key[1]}:{key[2]}", "pool": pool, "bytes": size,
                    })
        reclaimable = {"systemRamBytes": 0, "vramBytes": 0}
        for key, (pool, size) in all_storage.items():
            if key not in excluded_storage:
                reclaimable[pool] += size
        return {"owners": owned, "reclaimable": reclaimable}

    def _workflow_auto_inspection_busy(self, *, owned=False, owns_cache_lease=False):
        cache_lock = getattr(self, '_node_cache_lock', None)
        io_lock = getattr(self, 'model_io_lock', None)
        return bool(self.current_task or getattr(self, '_runtime_mutation_gate', None)
                    or getattr(self, '_node_cache_teardown_active', False)
                    or not (owned or owns_cache_lease) and cache_lock is not None and cache_lock.locked()
                    or not owned and getattr(self, 'serialize_model_io', False) and io_lock is not None and io_lock.locked())

    def _workflow_auto_owned_callback(self):
        executor = getattr(self, '_model_executor', None)
        cache_lock = getattr(self, '_node_cache_lock', None)
        io_lock = getattr(self, 'model_io_lock', None)
        return bool(executor is not None and cache_lock is not None and cache_lock.locked()
                    and getattr(self, '_model_executor_thread_binding', None) == (id(executor), threading.get_ident())
                    and (not getattr(self, 'serialize_model_io', False) or io_lock is not None and io_lock.locked()))

    def _runtime_profile_validation_key(self, fingerprint, profile=None):
        """Bind an actual idle validation to immutable process/contract inputs."""
        from modiff.base_runtime import base_runtime_status
        from modiff.runtime_profile import MANIFEST_PATH, PROJECT_ROOT, state_path
        source = getattr(self, 'backend_source_identity', None)
        if (not isinstance(fingerprint, dict) or not getattr(self, 'instance', None)
                or not isinstance(source, dict) or not source.get('fingerprint')
                or fingerprint.get('backendSource') != source
                or not (fingerprint.get('resourceFingerprint') or fingerprint.get('fingerprint'))):
            return None
        # Observe only the small files already read by runtime_profile. A saved
        # specialist receipt can change readiness without changing Torch or the
        # native package digest. Hashes bind cached advice, not a second check.
        missing_file = object()
        def metadata_body(path, limit, *, missing=False):
            try:
                with path.open('rb') as stream:
                    body = stream.read(limit + 1)
                return body if len(body) <= limit else None
            except FileNotFoundError:
                return missing_file if missing else None
            except OSError:
                return None

        manifest_body = metadata_body(MANIFEST_PATH, 512 * 1024)
        receipt_body = metadata_body(state_path(Path(sys.prefix)), 64 * 1024, missing=True)
        if manifest_body is None or receipt_body is None:
            return None
        try:
            manifest = json.loads(manifest_body)
            saved = {} if receipt_body is missing_file else json.loads(receipt_body)
        except (ValueError, UnicodeDecodeError):
            return None
        if (not isinstance(manifest, dict) or manifest.get('schema_version') != 1
                or not isinstance(manifest.get('profiles'), dict) or len(manifest['profiles']) > 32
                or not isinstance(saved, dict)):
            return None
        if receipt_body is missing_file:
            receipt_body = b''
        actual_profile = profile or (getattr(self, '_validated_runtime_profile', None) or {}).get('profile') or {}
        selected = saved.get('profile') or actual_profile.get('requested') or actual_profile.get('installed') or actual_profile.get('detected')
        if selected is not None and not isinstance(selected, str):
            return None
        specialist_files = []
        specialist_packages = []
        if selected in {'amd-rocm-linux', 'amd-instinct-rocm-linux', 'amd-pytorch-windows'}:
            spec = manifest['profiles'].get(selected)
            if not isinstance(spec, dict) or not isinstance(spec.get('requirements'), str):
                return None
            for name in ('requirements', 'uv_config'):
                value = spec.get(name)
                if value is None and name == 'uv_config':
                    continue
                if not isinstance(value, str) or not value or len(value) > 512:
                    return None
                path = PROJECT_ROOT / value
                try:
                    if not path.resolve().is_relative_to(PROJECT_ROOT.resolve()):
                        return None
                    body = metadata_body(path, 512 * 1024)
                except (OSError, RuntimeError, ValueError):
                    return None
                if body is None:
                    return None
                specialist_files.append((value, hashlib.sha256(body).hexdigest()))
                if selected == 'amd-instinct-rocm-linux' and name == 'requirements':
                    # The specialist validator also observes SDK packages not
                    # necessarily present in the base dependency contract.
                    from packaging.requirements import Requirement, InvalidRequirement
                    try:
                        lines = body.decode('utf-8').splitlines()
                        names = spec.get('required', []) + spec.get('prohibited', [])
                        if (len(lines) > 512 or not isinstance(names, list) or len(names) > 128
                                or any(not isinstance(item, str) for item in names)):
                            return None
                        names = set(names)
                        for line in lines:
                            line = line.strip()
                            if not line or line.startswith('#') or line == '-e .':
                                continue
                            requirement = Requirement(line)
                            if requirement.marker is None or requirement.marker.evaluate():
                                names.add(requirement.name)
                        for package in sorted(names):
                            try:
                                version = metadata.version(package)
                            except metadata.PackageNotFoundError:
                                version = None
                            if version is not None and not isinstance(version, str):
                                return None
                            specialist_packages.append((package, version))
                    except (OSError, UnicodeDecodeError, InvalidRequirement, TypeError, ValueError):
                        return None
        try:
            base_digest = base_runtime_status()['current_digest']
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not isinstance(base_digest, str) or not base_digest:
            return None
        return (self.instance, source['fingerprint'],
                fingerprint.get('resourceFingerprint') or fingerprint['fingerprint'], sys.executable, sys.prefix,
                base_digest, os.environ.get('MODIFF_RUNTIME_OVERLAY_STATUS', 'base'),
                os.environ.get('MODIFF_OPTIMIZATION_ENVIRONMENT'),
                hashlib.sha256(manifest_body).hexdigest(), hashlib.sha256(receipt_body).hexdigest(),
                tuple(specialist_files), tuple(specialist_packages))

    def _observe_runtime_profile(self, hardware, fingerprint):
        """Cache the existing actual validation, never infer readiness from RAM."""
        before = self._runtime_profile_validation_key(fingerprint)
        profile = runtime_profile(hardware, venv=Path(sys.prefix))
        if not self._workflow_auto_inspection_busy(owned=self._workflow_auto_owned_callback()):
            key = self._runtime_profile_validation_key(fingerprint, profile)
            self._validated_runtime_profile = (
                {'key': key if before == key else None, 'profile': deepcopy(profile)}
                if key is not None and profile.get('execution_ready') is True else None
            )
        return profile

    def _cached_workflow_auto_fingerprint(self):
        fingerprint = getattr(self, '_last_runtime_fingerprint', None)
        validated = getattr(self, '_validated_runtime_profile', None)
        key = self._runtime_profile_validation_key(fingerprint)
        if (key is None or not isinstance(validated, dict) or validated.get('key') != key
                or validated.get('profile', {}).get('execution_ready') is not True
                or not isinstance(fingerprint.get('hardware'), dict)):
            raise ValueError('Auto inspection is busy without a current validated runtime snapshot. Wait for model work to finish and plan again.')
        return deepcopy(fingerprint)

    def _refresh_workflow_auto_cuda_capacity(self, fingerprint, budget):
        """Release unused CUDA blocks once on the existing owned model thread."""
        if (not isinstance(budget, dict) or budget.get('used') is not False
                or not self._workflow_auto_owned_callback()
                or getattr(self, '_runtime_mutation_gate', None)
                or getattr(self, '_node_cache_teardown_active', False)
                or not isinstance(fingerprint, dict)
                or not isinstance(fingerprint.get('backendSource'), dict)
                or not fingerprint['backendSource'].get('fingerprint')
                or fingerprint['backendSource'] != getattr(self, 'backend_source_identity', None)):
            return None
        budget['used'] = True  # A failed attempt must not become a retry loop.
        try:
            with self._runtime_resource_lock:
                torch = import_module('torch')
                if getattr(getattr(torch, 'version', None), 'hip', None) or not torch.cuda.is_available():
                    return None
                # The admitted resource snapshot covers the primary device,
                # irrespective of a previous Expert caller's current device.
                with torch.cuda.device(0):
                    torch.cuda.empty_cache()
                    return self._runtime_fingerprint()
        except Exception as error:
            logger.warning('Could not refresh unused CUDA capacity for workflow Auto: %s', error)
            return None

    def _build_workflow_auto_plan(self, graph, *, dispatch=False, allocator_budget=None, cached_only=False):
        from modiff.ancillary_execution import validate_execution_purpose
        validate_execution_purpose(graph, getattr(self, 'modules', None))
        if dispatch and allocator_budget is None:
            allocator_budget = getattr(self, '_workflow_auto_allocator_budget', None)
        owned = allocator_budget is not None and self._workflow_auto_owned_callback()
        cached_inspection = not dispatch and (cached_only or self._workflow_auto_inspection_busy(owned=owned))
        if cached_inspection:
            # Preserve a busy request's cached-only decision even if work drains
            # before its control thread starts. No fallback accelerator probe.
            fingerprint, cache = self._cached_workflow_auto_fingerprint(), {}
        else:
            fingerprint = self._runtime_fingerprint()
            runtime_block = self._auto_resource_runtime_block(runtime_fingerprint=fingerprint)
            if runtime_block:
                raise ValueError(runtime_block.get('message') or 'The installed runtime requires repair before Auto can run.')
            cache = self._workflow_auto_cache_snapshot()
        diagnostic = {}
        def plan(actual_fingerprint, actual_cache):
            return build_workflow_auto_plan(graph, runtime_fingerprint=actual_fingerprint, local_models=get_local_models(models_only=True),
                data_dir=self.data_dir, cache_snapshot=actual_cache, _preferred_diagnostic=diagnostic)
        result = plan(fingerprint, cache)
        keys = set(diagnostic.get('rawResourceIssueKeys') or ())
        if (owned and not cached_inspection and diagnostic.get('mayExplore') and diagnostic.get('rawResourceOnly')
                and 'vramBytes' in keys and keys <= {'systemRamBytes', 'vramBytes'}
                and (diagnostic.get('knownGpuOwnerIds') or diagnostic.get('completeWarmGpuOwnerIds'))
                and (not result['canAutoRun'] or diagnostic.get('completeWarmGpuOwnerIds'))):
            refreshed = self._refresh_workflow_auto_cuda_capacity(fingerprint, allocator_budget)
            if refreshed is not None:
                result = plan(refreshed, self._workflow_auto_cache_snapshot())
        return result

    async def workflow_auto_resource_plan(self, request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict) or set(payload) != {"schemaVersion", "graph"} or payload.get("schemaVersion") != 1 or not isinstance(payload.get("graph"), dict):
                raise ValueError("Invalid workflow Auto planning request.")
            graph = payload['graph']
            from modiff.ancillary_execution import validate_execution_purpose
            validate_execution_purpose(graph, getattr(self, 'modules', None))
            if self._workflow_auto_inspection_busy():
                plan = await asyncio.to_thread(self._build_workflow_auto_plan, graph, cached_only=True)
            else:
                async def inspect_owned():
                    # Model I/O may have started after the initial idle check.
                    # Return cached advice rather than waiting for that work.
                    if self._workflow_auto_inspection_busy(owns_cache_lease=True):
                        return await asyncio.to_thread(self._build_workflow_auto_plan, graph, cached_only=True)
                    budget = {'used': False}
                    return await self._run_executor_callback(
                        lambda: self._build_workflow_auto_plan(graph, allocator_budget=budget),
                        serialize_model_io=True,
                    )
                plan = await self._with_node_cache_lease(
                    inspect_owned,
                    busy_operation=lambda: asyncio.to_thread(self._build_workflow_auto_plan, graph, cached_only=True),
                )
            return web.json_response(plan)
        except (ValueError, TypeError) as error:
            return web.json_response({"error": True, "message": str(error)}, status=400)

    async def auto_resource_plan(self, request):
        try:
            payload = await request.json()
        except Exception:
            payload = {}

        try:
            body = await self._auto_resource_response(payload)
            return web.Response(body=body, content_type="application/json")
        except Exception as exc:
            return web.json_response(
                {
                    "error": True,
                    "schemaVersion": 2,
                    "status": "needs_setup",
                    "statusLabel": "Needs setup",
                    "message": str(exc) or type(exc).__name__,
                    "compatibility": {
                        "state": "needs_setup",
                        "severity": "error",
                        "code": "auto_planner_error",
                        "summary": "Auto planning failed",
                        "detail": str(exc) or type(exc).__name__,
                        "action": {"type": "open_setup", "label": "Open Setup"},
                        "source": "backend_auto_planner",
                    },
                },
                status=500,
            )

    async def model_artifact_catalog(self, request):
        try:
            live_metadata = None
            if request.query.get("refresh") in {"1", "true", "yes"}:
                live_metadata = await asyncio.to_thread(
                    refreshed_hub_metadata,
                    model_type=request.query.get("modelType"),
                    repo=request.query.get("repo"),
                )
            return web.json_response(
                {
                    "error": False,
                    **public_model_artifact_catalog(),
                    "liveMetadata": live_metadata,
                }
            )
        except Exception as exc:
            return web.json_response(
                {
                    "error": True,
                    "message": str(exc) or type(exc).__name__,
                    "models": [],
                },
                status=500,
            )

    async def auto_resource_plans(self, request):
        try:
            payload = await request.json()
        except Exception:
            payload = {}

        try:
            body = await self._auto_resource_response(payload, batch=True)
            return web.Response(body=body, content_type="application/json")
        except Exception as exc:
            return web.json_response(
                {
                    "error": True,
                    "message": str(exc) or type(exc).__name__,
                    "plans": [],
                    "count": 0,
                },
                status=500,
            )

    async def auto_resource_history(self, _request):
        return web.json_response(
            {
                "error": False,
                "history": read_auto_resource_history(self.data_dir),
            }
        )

    async def media_assets_list(self, _request):
        from modiff.media_assets import list_media_assets

        assets = list_media_assets()
        return web.json_response({"error": False, "assets": assets, "count": len(assets)})

    async def media_assets_cleanup(self, request):
        from modiff.media_assets import cleanup_media_assets

        if self.current_task is not None:
            return web.json_response(
                {
                    "error": True,
                    "message": "Temporary media cannot be cleaned while a generation is active.",
                },
                status=409,
            )
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        payload = payload if isinstance(payload, dict) else {}
        scope = str(payload.get("scope") or "all_unpinned")
        task_id = str(payload.get("taskId") or "").strip() or None
        older_seconds = None
        if scope == "older_than":
            older_seconds = max(0.0, float(payload.get("olderThanHours") or 24)) * 3600
        elif scope == "task":
            if not task_id:
                return web.json_response({"error": True, "message": "Task cleanup needs a taskId."}, status=400)
        elif scope != "all_unpinned":
            return web.json_response(
                {"error": True, "message": f"Unsupported media cleanup scope {scope!r}."}, status=400
            )
        report = cleanup_media_assets(
            task_id=task_id if scope == "task" else None,
            older_than_seconds=older_seconds,
        )
        return web.json_response({"error": bool(report["errors"]), **report})

    async def auto_resource_history_clear(self, request):
        model_type = request.query.get("modelType") or None
        mode = request.query.get("mode") or None
        artifact = request.query.get("artifact") or None
        removed = clear_auto_resource_history(
            self.data_dir,
            model_type=model_type,
            mode=mode,
            artifact=artifact,
        )
        return web.json_response(
            {
                "error": False,
                "removed": removed,
                "history": read_auto_resource_history(self.data_dir),
            }
        )

    def _timestamp_seconds(self, value):
        if hasattr(value, "timestamp"):
            return int(value.timestamp())
        if isinstance(value, (int, float)):
            return int(value)
        return None

    def _model_revision_records(self, model):
        revisions = []
        for index, revision in enumerate(model.get("revisions") or []):
            commit_hash = revision.get("hash") if isinstance(revision, dict) else None
            if not commit_hash:
                continue
            revisions.append(
                {
                    "hash": commit_hash,
                    "size": revision.get("size", 0),
                    "lastModified": self._timestamp_seconds(revision.get("last_modified")),
                    "order": index,
                }
            )
        revisions.sort(key=lambda item: ((item.get("lastModified") or 0), item.get("order") or 0))
        return revisions

    def _model_fingerprint(self, repo_id, revisions):
        payload = {
            "repoId": repo_id,
            "revisions": [revision.get("hash") for revision in revisions],
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return f"sha256:{digest}"

    async def model_fingerprints(self, request):
        query = str(request.query.get("q", "")).lower().strip()
        model_type = str(request.query.get("modelType", "")).strip()
        repo_query = str(request.query.get("repo") or request.query.get("repoId") or "").strip()
        capability_by_model = {
            capability.get("modelType"): capability for capability in STUDIO_MODEL_CAPABILITIES.values()
        }
        repo_to_model_types = {}
        for capability in STUDIO_MODEL_CAPABILITIES.values():
            repo_id = capability.get("defaultRepo")
            if repo_id:
                repo_to_model_types.setdefault(repo_id, []).append(capability.get("modelType"))

        requested_repos = []
        if model_type and model_type in capability_by_model:
            default_repo = capability_by_model[model_type].get("defaultRepo")
            if default_repo:
                requested_repos.append(default_repo)
        if repo_query:
            requested_repos.append(repo_query)
        requested_repo_set = {repo.lower() for repo in requested_repos}

        models = []
        found_repo_ids = set()
        local_models = get_local_models()
        for model in local_models:
            repo_id = model.get("id")
            if not repo_id:
                continue
            repo_id_lower = repo_id.lower()
            if requested_repo_set and repo_id_lower not in requested_repo_set:
                continue
            if (
                query
                and query not in repo_id_lower
                and not any(query in str(name).lower() for name in model.get("class_names", []))
            ):
                continue

            revisions = self._model_revision_records(model)
            selected_revision = revisions[-1]["hash"] if revisions else None
            install_status = artifact_cache_status(repo_id, local_models)
            complete = bool(install_status.get("complete"))
            found_repo_ids.add(repo_id_lower)
            models.append(
                {
                    "repoId": repo_id,
                    "modelTypes": repo_to_model_types.get(repo_id, []),
                    "cached": bool(install_status.get("installed")),
                    "installed": complete,
                    "complete": complete,
                    "repairRequired": bool(install_status.get("repairRequired")),
                    "installReason": install_status.get("reason"),
                    "activeFiles": install_status.get("activeFiles") or [],
                    "missingFiles": install_status.get("missingFiles") or [],
                    "corruptFiles": install_status.get("corruptFiles") or [],
                    "selectedRevision": selected_revision,
                    "modelRevision": f"{repo_id}@{selected_revision}" if selected_revision else None,
                    "fingerprint": self._model_fingerprint(repo_id, revisions),
                    "size": model.get("size", 0),
                    "classNames": model.get("class_names", []),
                    "cacheDirs": model.get("cache_dirs")
                    or ([model.get("cache_dir")] if model.get("cache_dir") else []),
                    "revisions": revisions,
                }
            )

        for repo_id in requested_repos:
            if repo_id.lower() in found_repo_ids:
                continue
            models.append(
                {
                    "repoId": repo_id,
                    "modelTypes": repo_to_model_types.get(repo_id, [model_type] if model_type else []),
                    "installed": False,
                    "selectedRevision": None,
                    "modelRevision": None,
                    "fingerprint": None,
                    "size": 0,
                    "classNames": [],
                    "cacheDirs": [],
                    "revisions": [],
                }
            )

        runtime_fingerprint = self._runtime_fingerprint()
        return web.json_response(
            {
                "error": False,
                "count": len(models),
                "models": models,
                "runtimeFingerprint": runtime_fingerprint.get("fingerprint"),
                "source": "modiff-backend",
            }
        )

    async def model_cache_storage(self, request):
        refresh = str(request.query.get("refresh", "")).lower() in ("1", "true", "yes")
        root = model_download_cache_root()
        kind = ("model_storage", str(root))
        # This scan uses filesystem metadata only. Do not rebuild all model
        # indexes or block on unrelated artifact checks when refreshing it.
        async with self.model_discovery_snapshot_lock:
            if refresh:
                self.model_discovery_snapshot_cache.pop(kind, None)
            generation = self.model_discovery_generation
        summary = await self._model_discovery_snapshot(kind, generation, lambda: inspect_model_storage(root))
        capacity = await asyncio.to_thread(storage_capacity, root, Path(self.data_dir))
        return web.json_response({**summary, **capacity})

    async def model_cache_diagnostics(self, request):
        refresh = str(request.query.get("refresh", "")).lower() in ("1", "true", "yes")
        if refresh:
            generation = await self._refresh_model_indexes()
        else:
            generation = await self._settled_model_discovery_generation()

        diagnostics = await self._model_discovery_snapshot(
            "cache_diagnostics",
            generation,
            get_cache_diagnostics,
        )
        if not isinstance(diagnostics, dict):
            raise RuntimeError("Model cache diagnostics did not return a JSON object.")
        return web.json_response(diagnostics)

    @staticmethod
    def _template_gallery_error_response(error, *, plan=None):
        status = 409
        if isinstance(error, TemplateGalleryError):
            code = error.code
            if code in {"template_gallery_contract_missing"}:
                status = 404
            elif code in {"template_gallery_download_unavailable"}:
                status = 503
        else:
            code = "template_gallery_install_failed"
            status = 500
        return web.json_response(
            {
                "error": str(error) if isinstance(error, TemplateGalleryError) else "Template Gallery operation failed.",
                "code": code,
                "retryable": status >= 500,
                **({"plan": plan} if isinstance(plan, dict) else {}),
            },
            status=status,
        )

    def _template_gallery_queue_reservation(self):
        return sum(int(task.get("reserved_bytes") or 0) for task in self.hf_download_tasks.values())

    async def expert_templates(self, request):
        from modiff.expert_templates import expert_templates
        key = request.query.get("id")
        if set(request.query) - {"id"} or (key is not None and (
                len(request.query.getall("id")) != 1 or not re.fullmatch(r"[a-z0-9-]{1,80}", key))):
            raise web.HTTPBadRequest(text="Invalid template ID.")
        result = await asyncio.to_thread(expert_templates, self.work_dir, key)
        if result is None:
            raise web.HTTPNotFound(text="This private template is unavailable in the current runtime.")
        return web.json_response(result, headers={"Cache-Control": "private, no-store"})

    async def template_gallery_status(self, request):
        source = None
        try:
            source = load_template_gallery_source(TEMPLATE_GALLERY_SOURCE_PATH)
            installing = self.template_gallery_install_task is not None and not self.template_gallery_install_task.done()
            if not template_gallery_destination_present(TEMPLATE_GALLERY_ROOT):
                return web.json_response(
                    {
                        "error": False,
                        "schemaVersion": 1,
                        "status": "installing" if installing else "missing",
                        "installed": False,
                        "complete": False,
                        "repairRequired": False,
                        "installing": installing,
                        "repoId": source["repoId"],
                        "revision": source["revision"],
                        "assetSetId": source["assetSetId"],
                    }
                )
            source, manifest = await asyncio.to_thread(fetch_template_gallery_contract, TEMPLATE_GALLERY_SOURCE_PATH)
            verification = await asyncio.to_thread(verify_template_gallery_tree, TEMPLATE_GALLERY_ROOT, manifest)
            return web.json_response(
                {
                    "error": False,
                    "schemaVersion": 1,
                    "status": "installing" if installing else "ready",
                    "installing": installing,
                    "repoId": source["repoId"],
                    "revision": source["revision"],
                    **verification,
                }
            )
        except TemplateGalleryError as error:
            return web.json_response(
                {
                    "error": False,
                    "schemaVersion": 1,
                    "status": (
                        "repair_required"
                        if template_gallery_destination_present(TEMPLATE_GALLERY_ROOT)
                        else "unavailable"
                    ),
                    "installed": False,
                    "complete": False,
                    "repairRequired": template_gallery_destination_present(TEMPLATE_GALLERY_ROOT),
                    "installing": False,
                    "code": error.code,
                    "message": str(error),
                    **(
                        {
                            "repoId": source["repoId"],
                            "revision": source["revision"],
                            "assetSetId": source["assetSetId"],
                        }
                        if isinstance(source, dict)
                        else {}
                    ),
                }
            )
        except Exception as error:
            logger.error("Could not inspect the Template Gallery install", exc_info=True)
            return self._template_gallery_error_response(error)

    async def _template_gallery_plan(self):
        async with self.download_reservation_lock:
            queued_reservation = self._template_gallery_queue_reservation()
            _source, _manifest, plan = await asyncio.to_thread(
                partial(
                    plan_template_gallery_install,
                    TEMPLATE_GALLERY_SOURCE_PATH,
                    TEMPLATE_GALLERY_ROOT,
                    queued_reservation_bytes=queued_reservation,
                )
            )
        plan["installing"] = self.template_gallery_install_task is not None and not self.template_gallery_install_task.done()
        return plan

    async def template_gallery_plan(self, request):
        try:
            return web.json_response({"error": False, **(await self._template_gallery_plan())})
        except TemplateGalleryError as error:
            return self._template_gallery_error_response(error)
        except Exception as error:
            logger.error("Could not plan the Template Gallery install", exc_info=True)
            return self._template_gallery_error_response(error)

    async def _run_template_gallery_install(self):
        source = manifest = plan = None
        try:
            async with self.download_reservation_lock:
                queued_reservation = self._template_gallery_queue_reservation()
                source, manifest, plan = await asyncio.to_thread(
                    partial(
                        plan_template_gallery_install,
                        TEMPLATE_GALLERY_SOURCE_PATH,
                        TEMPLATE_GALLERY_ROOT,
                        queued_reservation_bytes=queued_reservation,
                    )
                )
                plan["installing"] = True
                if not plan["sizeKnown"] or not plan["fitsWithQueue"]:
                    return {
                        "complete": False,
                        "httpStatus": 507,
                        "code": "insufficient_template_gallery_space",
                        "error": (
                            "The app refused the Template Gallery install because its exact download and staging "
                            "reservation, active model reservations, and the 64 GiB safety reserve do not fit."
                        ),
                        "plan": plan,
                    }
                if plan["installed"]:
                    return {"complete": True, "alreadyInstalled": True, "plan": plan}
                self.template_gallery_reserved_bytes = int(plan["reservationBytes"])
            async with self.hf_download_semaphore:
                result = await asyncio.to_thread(
                    partial(
                        install_template_gallery,
                        source,
                        manifest,
                        TEMPLATE_GALLERY_ROOT,
                        receipt_path=Path(self.data_dir) / "template-gallery-install.v1.json",
                    )
                )
            return {"complete": True, "alreadyInstalled": False, "plan": plan, "result": result}
        except TemplateGalleryError as error:
            return {
                "complete": False,
                "httpStatus": 409,
                "code": error.code,
                "error": str(error),
                **({"plan": plan} if isinstance(plan, dict) else {}),
            }
        except Exception:
            logger.error("Template Gallery installation failed", exc_info=True)
            return {
                "complete": False,
                "httpStatus": 500,
                "code": "template_gallery_install_failed",
                "error": "Template Gallery installation failed.",
                **({"plan": plan} if isinstance(plan, dict) else {}),
            }
        finally:
            self.template_gallery_reserved_bytes = 0

    async def template_gallery_install(self, request):
        if getattr(request, "can_read_body", False):
            try:
                payload = await request.json()
            except (TypeError, ValueError):
                return web.json_response({"error": "Invalid JSON body."}, status=400)
            if not isinstance(payload, dict) or payload:
                return web.json_response(
                    {"error": "The Template Gallery install request must be an empty JSON object."}, status=400
                )

        if self.template_gallery_install_task is None or self.template_gallery_install_task.done():
            self.template_gallery_install_task = asyncio.create_task(self._run_template_gallery_install())
        task = self.template_gallery_install_task
        try:
            result = await asyncio.shield(task)
            if not isinstance(result, dict) or result.get("complete") is not True:
                status = int(result.get("httpStatus") or 409) if isinstance(result, dict) else 500
                return web.json_response(
                    {
                        "error": result.get("error") if isinstance(result, dict) else "Template Gallery install failed.",
                        "code": result.get("code") if isinstance(result, dict) else "template_gallery_install_failed",
                        "retryable": status >= 500,
                        **({"plan": result.get("plan")} if isinstance(result, dict) and result.get("plan") else {}),
                    },
                    status=status,
                )
            return web.json_response({"error": False, **result})
        finally:
            if self.template_gallery_install_task is task and task.done():
                self.template_gallery_install_task = None

    async def _hf_cache_deletion_plan(self, raw_hashes, *, allow_redownload=False):
        hashes = parse_revision_hashes(raw_hashes)
        models = await asyncio.to_thread(get_local_models)
        gallery_task = self.template_gallery_install_task
        gallery_active = gallery_task is not None and not gallery_task.done()
        return build_hf_cache_deletion_plan(
            project_root=Path(self.data_dir).resolve().parent,
            data_dir=Path(self.data_dir),
            revision_hashes=hashes,
            models=models,
            current_task=self.current_task,
            queued_tasks=self.queued_tasks,
            download_repos=self.hf_download_tasks,
            template_gallery_active=gallery_active,
            allow_redownload=allow_redownload,
        )

    async def _hf_incomplete_cleanup_plan(self):
        models = await asyncio.to_thread(get_local_models)
        gallery_task = self.template_gallery_install_task
        gallery_active = gallery_task is not None and not gallery_task.done()
        return build_hf_incomplete_cleanup_plan(
            models=models,
            current_task=self.current_task,
            queued_tasks=self.queued_tasks,
            download_repos=self.hf_download_tasks,
            template_gallery_active=gallery_active,
        )

    async def hf_incomplete_cleanup_plan(self, _request):
        return web.json_response({"error": False, **(await self._hf_incomplete_cleanup_plan())})

    async def hf_incomplete_cleanup(self, request):
        try:
            payload = await request.json() if getattr(request, "can_read_body", False) else {}
        except (TypeError, ValueError):
            return web.json_response({"error": "Invalid JSON body."}, status=400)
        if not isinstance(payload, dict) or set(payload) != {"planHash"} or not isinstance(payload["planHash"], str):
            return web.json_response(
                {
                    "error": "Incomplete-download cleanup requires the exact current plan hash.",
                    "code": "huggingface_incomplete_cleanup_plan_required",
                    "retryable": False,
                },
                status=409,
            )
        async with self.hf_cache_mutation_lock:
            plan = await self._hf_incomplete_cleanup_plan()
            if payload["planHash"] != plan["planHash"]:
                return web.json_response(
                    {
                        "error": "Incomplete-download state changed; review a fresh cleanup plan.",
                        "code": "huggingface_incomplete_cleanup_plan_stale",
                        "retryable": True,
                        "plan": plan,
                    },
                    status=409,
                )
            if not plan["canCleanup"]:
                return web.json_response(
                    {
                        "error": "Incomplete-download cleanup is blocked or has no eligible stale files.",
                        "code": "huggingface_incomplete_cleanup_blocked",
                        "retryable": False,
                        "plan": plan,
                    },
                    status=409,
                )
            try:
                result = await asyncio.to_thread(cleanup_hf_incomplete_files, plan)
            except HfIncompleteCleanupError as error:
                return web.json_response(
                    {
                        "error": str(error),
                        "code": "huggingface_incomplete_cleanup_target_changed",
                        "retryable": True,
                    },
                    status=409,
                )
            if result["removedFileCount"]:
                await self._refresh_model_indexes()
            return web.json_response({"error": False, **result, "plan": plan})

    async def hf_cache_delete_plan(self, request):
        try:
            query = getattr(request, "query", {}) or {}
            allow_redownload = query.get("allow_redownload") == "true"
            plan = await self._hf_cache_deletion_plan(
                request.match_info.get("hash"),
                allow_redownload=allow_redownload,
            )
        except HfCacheDeletionPlanError as error:
            return web.json_response(
                {"error": str(error), "code": "invalid_huggingface_revision", "retryable": False}, status=400
            )
        return web.json_response({"error": False, **plan})

    async def hf_cache_delete(self, request):
        try:
            hashes = parse_revision_hashes(request.match_info.get("hash"))
        except HfCacheDeletionPlanError as error:
            return web.json_response(
                {"error": str(error), "code": "invalid_huggingface_revision", "retryable": False}, status=400
            )
        try:
            payload = await request.json() if getattr(request, "can_read_body", False) else {}
        except (TypeError, ValueError):
            return web.json_response({"error": "Invalid JSON body."}, status=400)
        if (
            not isinstance(payload, dict)
            or set(payload) not in ({"planHash"}, {"planHash", "allowRedownload"})
            or not isinstance(payload.get("planHash"), str)
            or ("allowRedownload" in payload and not isinstance(payload["allowRedownload"], bool))
        ):
            return web.json_response(
                {
                    "error": "Cache deletion requires the exact current deletion-plan hash.",
                    "code": "huggingface_deletion_plan_required",
                    "retryable": False,
                },
                status=409,
            )

        async with self.hf_cache_mutation_lock:
            allow_redownload = payload.get("allowRedownload") is True
            plan = await self._hf_cache_deletion_plan(
                ",".join(hashes),
                allow_redownload=allow_redownload,
            )
            if payload["planHash"] != plan["planHash"]:
                return web.json_response(
                    {
                        "error": "Cache state or dependencies changed; review a fresh deletion plan.",
                        "code": "huggingface_deletion_plan_stale",
                        "retryable": True,
                        "plan": plan,
                    },
                    status=409,
                )
            if not plan["canDelete"]:
                return web.json_response(
                    {
                        "error": "Cache deletion is blocked by active work or unresolved dependencies.",
                        "code": "huggingface_deletion_blocked",
                        "retryable": False,
                        "plan": plan,
                    },
                    status=409,
                )
            # Cached Diffusers pipelines may retain mmap/file-descriptor
            # references to immutable snapshot blobs.  Deleting the Hub
            # revision before releasing those objects makes the directory
            # disappear while the filesystem space remains allocated until
            # the worker eventually exits.  The plan above guarantees there
            # is no active or queued graph, so release every app-owned model
            # cache inside the same mutation transaction before removing any
            # cache bytes.
            runtime_release = await asyncio.to_thread(self._release_runtime_caches_for_retry)
            result = await asyncio.to_thread(delete_model, *hashes)
            if result:
                await self._refresh_model_indexes()
            return web.json_response(
                {
                    "error": not result,
                    "deleted": bool(result),
                    "plan": plan,
                    "runtimeRelease": runtime_release,
                }
            )

    async def hf_hub(self, request):
        query = request.query.get("q", "")
        sid = request.query.get("sid")

        future = asyncio.Future()
        try:
            await self.queue_task(search_hub, query, future, sid, name="Hugging Face search")
        except OverlayInstallBusy as exc:
            return web.json_response({"error": True, "message": str(exc)}, status=409)

        try:
            result = await future
            return web.json_response(result)
        except Exception as e:
            logger.error(f"Error in hf_hub endpoint: {e}")
            return web.json_response({"error": str(e)}, status=500)

    async def custom_modular_inspect(self, request):
        """Inspect one exact installed declarative sidecar without executing repository code."""

        try:
            payload = await request.json()
        except (TypeError, ValueError):
            return web.json_response({"error": "Invalid JSON body."}, status=400)
        if not isinstance(payload, dict) or set(payload) != {"repo_id", "revision"}:
            return web.json_response(
                {
                    "error": "Custom Modular inspection requires only repo_id and revision.",
                    "code": "invalid_custom_modular_inspection_request",
                },
                status=400,
            )
        repo_id = payload.get("repo_id")
        revision = payload.get("revision")
        if not isinstance(repo_id, str) or not isinstance(revision, str):
            return web.json_response(
                {
                    "error": "Custom Modular inspection requires string repo_id and revision values.",
                    "code": "invalid_custom_modular_inspection_request",
                },
                status=400,
            )
        try:
            from modiff.custom_modular_inspection import inspect_installed_custom_modular_contract
            from modules.ModularDiffusers.pipeline_schema import HubPipelineSidecarNotInstalledError

            result = await asyncio.to_thread(inspect_installed_custom_modular_contract, repo_id, revision)
            return web.json_response({"error": False, **result})
        except ValueError as error:
            return web.json_response(
                {"error": str(error), "code": "invalid_custom_modular_inspection_request"},
                status=400,
            )
        except HubPipelineSidecarNotInstalledError as error:
            return web.json_response(
                {"error": str(error), "code": "custom_modular_revision_not_installed"},
                status=409,
            )
        except EnvironmentError as error:
            return web.json_response(
                {"error": str(error), "code": "custom_modular_inspection_failed"},
                status=422,
            )
        except Exception as error:
            logger.exception("Custom Modular contract inspection failed")
            return web.json_response(
                {"error": str(error), "code": "custom_modular_inspection_failed"},
                status=422,
            )

    async def hf_download_plan(self, request):
        query = getattr(request, "query", {}) or {}
        repo_id = query.get("repo_id")
        if not repo_id:
            return web.json_response({"error": "Incorrect request, `repo_id` is required."}, status=400)
        try:
            repo_id = validate_hf_repo_id(repo_id)
        except (TypeError, ValueError) as error:
            return web.json_response(
                {"error": str(error), "code": "invalid_huggingface_repo_id", "retryable": False},
                status=400,
            )

        raw_revision = query.get("revision")
        if raw_revision is not None and (
            not isinstance(raw_revision, str)
            or raw_revision != raw_revision.strip()
            or raw_revision != raw_revision.lower()
            or not IMMUTABLE_HUB_REVISION.fullmatch(raw_revision)
        ):
            return web.json_response(
                {
                    "error": "Model download plans require an exact lowercase 40-character commit revision.",
                    "code": "invalid_huggingface_revision",
                    "retryable": False,
                },
                status=400,
            )
        revision = raw_revision or catalog_revision(repo_id)
        requested_files = []
        if hasattr(query, "getall"):
            requested_files = query.getall("file", [])
        elif query.get("file"):
            requested_files = [query.get("file")]
        requested_files = sorted(
            {item.strip() for raw in requested_files for item in str(raw or "").split(",") if item.strip()}
        )
        try:
            revision, requested_files = _reviewed_download_request(
                repo_id, revision, requested_files, query.get("prequantized_component"),
            )
        except ValueError as error:
            return web.json_response(
                {'error': str(error), 'code': 'invalid_reviewed_model_selection', 'retryable': False}, status=400,
            )

        try:
            plan = await asyncio.to_thread(
                plan_hub_model_download,
                repo_id,
                requested_files,
                revision,
            )
        except Exception as error:
            return web.json_response(
                {
                    "error": str(error) or type(error).__name__,
                    "code": "huggingface_download_plan_failed",
                    "retryable": True,
                },
                status=503,
            )
        active_entry = self.hf_download_tasks.get(repo_id)
        joins_active_download = bool(
            isinstance(active_entry, dict)
            and sorted(active_entry.get("requested_files") or []) == requested_files
            and active_entry.get("revision") == revision
        )
        queued_reservation = self.template_gallery_reserved_bytes + sum(
            int(task.get("reserved_bytes") or 0)
            for task in self.hf_download_tasks.values()
            if not joins_active_download or task is not active_entry
        )
        remaining_bytes = plan.get("remainingBytes")
        fits_with_queue = bool(
            plan.get("sizeKnown")
            and isinstance(remaining_bytes, int)
            and remaining_bytes + queued_reservation + int(plan.get("reserveBytes") or 0)
            <= int(plan.get("effectiveFreeBytes") or plan.get("freeBytes") or 0)
        )
        return web.json_response(
            {
                "error": False,
                **plan,
                "queuedReservationBytes": queued_reservation,
                "fitsWithQueue": joins_active_download or fits_with_queue,
                "alreadyQueued": joins_active_download,
                "taskId": active_entry.get("task_id") if joins_active_download else None,
            }
        )

    @staticmethod
    def _update_hf_download_progress(download_repo_id, entry, **updates):
        previous = entry.get("progress")
        if not isinstance(previous, dict):
            previous = {}
        snapshot = {
            **previous,
            "type": "hf_download_progress",
            "repo_id": download_repo_id,
            "task_id": entry["task_id"],
            "download_id": entry["task_id"],
            "started_at": entry.get("started_at"),
            "updated_at": time.time(),
            **updates,
        }
        entry["progress"] = snapshot
        return snapshot

    def _hf_download_status_snapshots(self):
        snapshots = []
        for repo_id, entry in self.hf_download_tasks.items():
            progress = entry.get("progress")
            if not isinstance(progress, dict):
                progress = {
                    "type": "hf_download_progress",
                    "repo_id": repo_id,
                    "task_id": entry.get("task_id"),
                    "download_id": entry.get("task_id"),
                    "status": "queued",
                    "phase": "queued",
                    "progress": 0,
                    "started_at": entry.get("started_at"),
                    "updated_at": entry.get("started_at"),
                }
            snapshot = dict(progress)
            snapshot["revision"] = entry.get("revision")
            snapshot["repair"] = bool(entry.get("repair"))
            snapshot["requested_file_count"] = len(entry.get("requested_files") or [])
            reserved_bytes = entry.get("reserved_bytes")
            if isinstance(reserved_bytes, int) and reserved_bytes >= 0:
                snapshot["reserved_bytes"] = reserved_bytes
                if snapshot.get("remaining_bytes") is None:
                    snapshot["remaining_bytes"] = reserved_bytes
            plan = entry.get("download_plan")
            if isinstance(plan, dict):
                plan_fields = {
                    "total_bytes": "totalBytes",
                    "completed_bytes": "completedBytes",
                    "total_file_count": "totalFileCount",
                    "size_known": "sizeKnown",
                    "cache_dir": "cacheRoot",
                }
                for target, source in plan_fields.items():
                    if snapshot.get(target) is None and plan.get(source) is not None:
                        snapshot[target] = plan[source]
            interrupted_cleanup = entry.get("interrupted_partial_cleanup")
            if isinstance(interrupted_cleanup, dict):
                snapshot["reclaimed_interrupted_bytes"] = int(
                    interrupted_cleanup.get("allocated_bytes") or 0
                )
                snapshot["reclaimed_interrupted_file_count"] = len(
                    interrupted_cleanup.get("removed") or []
                )
            snapshots.append(snapshot)
        return sorted(
            snapshots,
            key=lambda snapshot: (
                float(snapshot.get("started_at") or 0),
                str(snapshot.get("repo_id") or ""),
            ),
        )

    async def hf_download_status(self, request):
        downloads = self._hf_download_status_snapshots()
        return web.json_response(
            {
                "error": False,
                "schemaVersion": 1,
                "downloads": downloads,
                "activeCount": len(downloads),
                "queuedReservationBytes": sum(
                    int(task.get("reserved_bytes") or 0) for task in self.hf_download_tasks.values()
                ),
                "templateGalleryReservationBytes": self.template_gallery_reserved_bytes,
            }
        )

    async def _reserve_hf_download_space(self, repo_id, entry):
        async with self.download_reservation_lock:
            try:
                plan = await asyncio.to_thread(
                    plan_hub_model_download,
                    repo_id,
                    entry.get("requested_files"),
                    entry.get("revision"),
                )
            except Exception as error:
                return {
                    "complete": False,
                    "errorCode": "huggingface_download_plan_failed",
                    "httpStatus": 503,
                    "validation": {"reason": str(error) or type(error).__name__},
                }

            remaining_bytes = plan.get("remainingBytes")
            if not plan.get("sizeKnown") or not isinstance(remaining_bytes, int):
                return {
                    "complete": False,
                    "errorCode": "huggingface_download_size_unknown",
                    "httpStatus": 503,
                    "downloadPlan": plan,
                    "validation": {
                        "reason": "The app could not prove the immutable model download size before writing files."
                    },
                }
            queued_reservation = self.template_gallery_reserved_bytes + sum(
                int(task.get("reserved_bytes") or 0)
                for task in self.hf_download_tasks.values()
                if task is not entry
            )
            cleanup = {"removed": [], "logical_bytes": 0, "allocated_bytes": 0}
            if int(plan.get("reclaimableIncompleteFileCount") or 0) > 0:
                cleanup = await asyncio.to_thread(
                    cleanup_interrupted_hub_download_files,
                    repo_id,
                    plan.get("cacheRoot"),
                    entry.get("requested_files"),
                    entry.get("revision"),
                    older_than=float(entry.get("started_at") or time.time()),
                )
                if cleanup.get("removed"):
                    plan = await asyncio.to_thread(
                        plan_hub_model_download,
                        repo_id,
                        entry.get("requested_files"),
                        entry.get("revision"),
                    )
                    remaining_bytes = plan.get("remainingBytes")
            entry["interrupted_partial_cleanup"] = cleanup
            required_with_reserve = remaining_bytes + queued_reservation + int(plan.get("reserveBytes") or 0)
            if required_with_reserve > int(plan.get("freeBytes") or 0):
                return {
                    "complete": False,
                    "errorCode": "insufficient_model_download_space",
                    "httpStatus": 507,
                    "downloadPlan": {**plan, "queuedReservationBytes": queued_reservation},
                    "validation": {
                        "reason": (
                            "The app refused the model download because its conservative remaining-size reservation, "
                            "the active download queue, and the 64 GiB safety reserve do not fit on the cache volume."
                        )
                    },
                }
            entry["reserved_bytes"] = remaining_bytes
            entry["download_plan"] = plan
            return None

    async def _run_hf_download_task(self, repo_id, entry):
        task_id = entry["task_id"]

        def progress_cb(progress):
            message = {
                "type": "hf_download_progress",
                "repo_id": repo_id,
                "task_id": task_id,
                "download_id": task_id,
            }
            if isinstance(progress, dict):
                message.update(progress)
                progress_value = message.get("progress")
                remaining_bytes = message.get("remaining_bytes")
                if isinstance(remaining_bytes, int) and remaining_bytes >= 0:
                    entry["reserved_bytes"] = remaining_bytes
            else:
                progress_value = float(progress or 0)
                message["progress"] = progress_value

            if "status" not in message:
                message["status"] = "downloading" if progress_value is None or progress_value < 1 else "complete"

            message = self._update_hf_download_progress(repo_id, entry, **message)

            for download_sid in list(entry.get("sids", [])):
                self.queue_message(message, download_sid)

        queued_message = self._update_hf_download_progress(
            repo_id,
            entry,
            progress=0,
            status="queued",
            phase="queued",
        )
        for download_sid in list(entry.get("sids", [])):
            self.queue_message(queued_message, download_sid)

        reservation_failure = await self._reserve_hf_download_space(repo_id, entry)
        if reservation_failure is not None:
            return reservation_failure

        try:
            return await self._run_reserved_hf_download(repo_id, entry, progress_cb)
        finally:
            entry["reserved_bytes"] = 0

    async def _run_reserved_hf_download(self, repo_id, entry, progress_cb):
        async with self.hf_download_semaphore:
            planning_message = self._update_hf_download_progress(
                repo_id,
                entry,
                progress=0,
                status="planning",
                phase="planning",
            )
            for download_sid in list(entry.get("sids", [])):
                self.queue_message(planning_message, download_sid)

            if self.serialize_model_io and self.model_io_lock.locked():
                waiting_message = self._update_hf_download_progress(
                    repo_id,
                    entry,
                    progress=0,
                    status="queued",
                    phase="waiting_for_model_io",
                    message="Waiting for active generation or model I/O to finish safely.",
                )
                for download_sid in list(entry.get("sids", [])):
                    self.queue_message(waiting_message, download_sid)
            result = await self._run_executor_callback(
                partial(
                    download_hub_model,
                    repo_id,
                    progress_cb,
                    bool(entry.get("repair")),
                    entry.get("repair_source_repo_id"),
                    entry.get("requested_files"),
                    entry.get("revision"),
                ),
                serialize_model_io=True,
                model_work=False,
            )
            if result:
                await self._refresh_model_indexes()
            return result

    async def hf_download(self, request):
        payload = {}
        if getattr(request, "can_read_body", False):
            try:
                payload = await request.json()
            except (ValueError, TypeError):
                return web.json_response({"error": "Invalid JSON body."}, status=400)
            if not isinstance(payload, dict):
                return web.json_response({"error": "The download request must be a JSON object."}, status=400)

        query = getattr(request, "query", {}) or {}
        repo_id = payload.get("repo_id") or query.get("repo_id")
        sid = payload.get("sid") or query.get("sid")
        raw_revision = payload.get("revision") if "revision" in payload else query.get("revision")
        revision = None
        if raw_revision is not None:
            if (
                not isinstance(raw_revision, str)
                or raw_revision != raw_revision.strip()
                or raw_revision != raw_revision.lower()
                or not IMMUTABLE_HUB_REVISION.fullmatch(raw_revision)
            ):
                return web.json_response(
                    {
                        "error": "Model downloads require an exact lowercase 40-character commit revision.",
                        "code": "invalid_huggingface_revision",
                        "retryable": False,
                    },
                    status=400,
                )
            revision = raw_revision
        repair_value = payload.get("repair") if "repair" in payload else query.get("repair")
        repair = repair_value is True or str(repair_value or "").lower() in {"1", "true", "yes"}
        repair_source_repo_id = (
            str(payload.get("repair_source_repo_id") or query.get("repair_source_repo_id") or "").strip() or None
        )
        raw_files = payload.get("files", payload.get("file", []))
        if isinstance(raw_files, str):
            raw_files = [raw_files]
        elif not isinstance(raw_files, list):
            raw_files = []
        if not raw_files and hasattr(query, "getall"):
            raw_files = query.getall("file", [])
        if not raw_files and query.get("file"):
            raw_files = [query.get("file")]
        requested_files = sorted(
            {item.strip() for raw in raw_files for item in str(raw or "").split(",") if item.strip()}
        )
        if repair and not repair_source_repo_id:
            repair_source_repo_id = VERIFIED_REPAIR_SOURCES.get(repo_id)

        if not repo_id:
            return web.json_response({"error": "Incorrect request, `repo_id` is required."}, status=400)
        try:
            repo_id = validate_hf_repo_id(repo_id)
            if repair_source_repo_id is not None:
                repair_source_repo_id = validate_hf_repo_id(repair_source_repo_id)
        except (TypeError, ValueError) as error:
            return web.json_response(
                {"error": str(error), "code": "invalid_huggingface_repo_id", "retryable": False},
                status=400,
            )

        if revision is None:
            revision = catalog_revision(repo_id)

        try:
            revision, requested_files = _reviewed_download_request(
                repo_id, revision, requested_files, payload.get("prequantized_component", query.get("prequantized_component")),
            )
        except ValueError as error:
            return web.json_response(
                {'error': str(error), 'code': 'invalid_reviewed_model_selection', 'retryable': False}, status=400,
            )

        async with self.hf_cache_mutation_lock:
            if repo_id in self.hf_download_tasks:
                entry = self.hf_download_tasks[repo_id]
                if (
                    sorted(entry.get("requested_files") or []) != requested_files
                    or entry.get("revision") != revision
                ):
                    return web.json_response(
                        {
                            "error": "A different immutable snapshot or file selection is already downloading for this repository.",
                            "repo_id": repo_id,
                            "retryable": True,
                        },
                        status=409,
                    )
                if sid:
                    entry["sids"].add(sid)
                    self.queue_message(
                        {
                            "type": "hf_download_progress",
                            "repo_id": repo_id,
                            "task_id": entry["task_id"],
                            "download_id": entry["task_id"],
                            "status": "joined",
                            "phase": "queued",
                            "progress": None,
                            "started_at": entry.get("started_at"),
                            "updated_at": time.time(),
                        },
                        sid,
                    )
            else:
                task_id = nanoid.generate(size=12)
                entry = {
                    "task_id": task_id,
                    "sids": set([sid] if sid else []),
                    "started_at": time.time(),
                    "repair": repair,
                    "repair_source_repo_id": repair_source_repo_id,
                    "requested_files": requested_files,
                    "revision": revision,
                }
                entry["future"] = self.loop.create_task(self._run_hf_download_task(repo_id, entry))
                self.hf_download_tasks[repo_id] = entry

        try:
            result = await asyncio.shield(entry["future"])
            complete = isinstance(result, dict) and result.get("complete") is True
            if not complete:
                reason = (
                    result.get("validation", {}).get("reason")
                    if isinstance(result, dict) and isinstance(result.get("validation"), dict)
                    else None
                ) or "The downloaded snapshot is incomplete and requires repair."
                response_status = (
                    int(result.get("httpStatus") or 409) if isinstance(result, dict) else 409
                )
                return web.json_response(
                    {
                        "error": reason,
                        "code": result.get("errorCode") if isinstance(result, dict) else None,
                        "result": result,
                        "task_id": entry["task_id"],
                        "repo_id": repo_id,
                        "repair_required": response_status == 409,
                    },
                    status=response_status,
                )
            interrupted_cleanup = entry.get("interrupted_partial_cleanup")
            public_cleanup = None
            if isinstance(interrupted_cleanup, dict):
                public_cleanup = {
                    "reclaimedBytes": int(interrupted_cleanup.get("allocated_bytes") or 0),
                    "reclaimedFileCount": len(interrupted_cleanup.get("removed") or []),
                }
            return web.json_response(
                {
                    "error": False,
                    "result": result,
                    "task_id": entry["task_id"],
                    "repo_id": repo_id,
                    "interruptedPartialCleanup": public_cleanup,
                }
            )
        except Exception as e:
            logger.error(f"Error in hf_download endpoint: {e}")
            status, code, message, retryable = classify_hf_download_error(e)
            return web.json_response(
                {
                    "error": message,
                    "code": code,
                    "repo_id": repo_id,
                    "task_id": entry["task_id"],
                    "retryable": retryable,
                    "preserved_partial_download": True,
                },
                status=status,
            )
        finally:
            if (
                repo_id in self.hf_download_tasks
                and self.hf_download_tasks[repo_id].get("future") is entry.get("future")
                and entry["future"].done()
            ):
                self.hf_download_tasks.pop(repo_id, None)

    async def hf_token(self, request):
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body."}, status=400)
        token = str(payload.get("token") or "").strip() if isinstance(payload, dict) else ""
        if not token:
            return web.json_response({"error": "A Hugging Face access token is required."}, status=400)

        try:
            from huggingface_hub import HfApi

            identity = await self.loop.run_in_executor(None, lambda: HfApi(token=token).whoami())
        except Exception as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            message = "Hugging Face rejected this token. Create a read token and try again."
            if status:
                message = f"{message} HTTP {status}."
            return web.json_response({"error": message}, status=401)

        try:
            from modiff.secret_config import set_dotenv_value

            set_dotenv_value(Path(__file__).resolve().parent.parent / ".env", "HF_TOKEN", token)
        except (OSError, ValueError):
            return web.json_response(
                {"error": "Could not store the Hugging Face token in the local .env file."},
                status=500,
            )
        CONFIG.hf["token"] = token
        CONFIG.hf["token_source"] = "dotenv"
        return web.json_response(
            {
                "error": False,
                "token_configured": True,
                "account_type": identity.get("type") if isinstance(identity, dict) else None,
            }
        )

    """
    ╭───────────────╮
        Websocket
    ╰───────────────╯
    """

    async def websocket(self, request):
        origin_error = self._untrusted_websocket_origin_response(request)
        if origin_error is not None:
            return origin_error

        ws = web.WebSocketResponse()
        await ws.prepare(request)
        sid = request.query.get("sid")
        if not sid:
            sid = nanoid.generate(size=10)
        if sid in self.ws_sessions:
            # close the connection and remove the old session
            logger.debug(f"Websocket session {sid} already exists, closing the old session.")
            # await self.ws_sessions[sid].close()
            sid = nanoid.generate(size=10)
            # del self.ws_sessions[sid]

        self.ws_sessions[sid] = ws
        logger.debug(f"Websocket connection opened: {sid}")

        # Restore global execution truth as part of the connection handshake so
        # panels never become responsible for discovering active work.
        queued_tasks, current_task = self._get_queue()
        await self.broadcast(
            {
                "type": "welcome",
                "instance": self.instance,
                "sid": sid,
                "cachedNodes": list(self.node_cache.keys()),
                "queued": queued_tasks,
                "current": current_task,
                "downloads": self._hf_download_status_snapshots(),
                # Keep the welcome contract aligned with /queue: workflow graphs
                # remain available lazily through /runs/{task_id}, but are not
                # disclosed or retransmitted in the initial handshake.
                "recent": compact_task_history(self.recent_tasks),
            },
            sid,
        )

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)

                    if data["type"] == "close":
                        await ws.close()
                        break
                    elif data["type"] == "ping":
                        await self.broadcast({"type": "pong"}, sid)
                    elif data["type"] == "signal_value":
                        request_id = data.get("request_id")
                        if not request_id:
                            logger.warning("[Websocket] signal_value received without request_id")
                            continue
                        # Resolve the pending request future if present
                        try:
                            promised_sid = data.get("sid", None)
                            future = self.pending_ws_requests.pop(request_id, None)
                            if future is None:
                                logger.debug(f"[Websocket] signal_value received for unknown request_id: {request_id}")
                                continue
                            if not future.done():
                                result = data.get("value")
                                if promised_sid != sid:
                                    result = {"__MODIFF_ERROR": "sid_mismatch"}
                                future.set_result(result)
                        except Exception as e:
                            logger.error(f"[Websocket] Error resolving signal_value for request_id {request_id}: {e}")

                    else:
                        logger.error(f"[Websocket] Invalid message type: {data['type']}")
                elif msg.type == WSMsgType.CLOSE:
                    await self.broadcast({"type": "close"}, sid)
                    break
                elif msg.type == WSMsgType.ERROR:
                    logger.error(f"[Websocket] Error: {ws.exception()}")
        except Exception as e:
            logger.error(f"[Websocket] Error: {e}")
        finally:
            if self.ws_sessions.get(sid) is ws:
                self.ws_sessions.pop(sid, None)
            self._cancel_session_signal_requests(sid)
            logger.debug(f"Websocket connection closed: {sid}")

        return ws

    def _cancel_session_signal_requests(self, sid):
        """Release schema callbacks when their browser leaves; never release another owner."""
        for request_id, owner in list(self.pending_ws_request_sessions.items()):
            if owner != sid:
                continue
            self.pending_ws_request_sessions.pop(request_id, None)
            future = self.pending_ws_requests.pop(request_id, None)
            if future is not None and not future.done():
                future.set_result({"__MODIFF_ERROR": "websocket_closed"})

    async def broadcast(self, message: dict | bytes, sid: list[str] | str = None, exclude: list[str] | str = None):
        sessions = []

        if sid:
            sessions = [sid] if not isinstance(sid, list) else sid
        else:
            sessions = list(self.ws_sessions.keys())

        if exclude:
            exclude = [exclude] if not isinstance(exclude, list) else exclude
            sessions = [s for s in sessions if s not in exclude]

        async def send_to_session(session):
            websocket = self.ws_sessions.get(session)
            if websocket is None:
                return
            if websocket.closed:
                if self.ws_sessions.get(session) is websocket:
                    self.ws_sessions.pop(session, None)
                    self._cancel_session_signal_requests(session)
                return
            try:
                if isinstance(message, dict):
                    sending = websocket.send_json(message)
                else:
                    sending = websocket.send_bytes(message)
                await asyncio.wait_for(sending, timeout=WEBSOCKET_SEND_TIMEOUT_SECONDS)
            except Exception as e:
                # A browser refresh can close the transport after the `closed`
                # check but before aiohttp begins the write. Prune that stale
                # session immediately; otherwise every subsequent progress
                # event repeats the same noisy failure until the receive loop's
                # finally block gets scheduled.
                if self.ws_sessions.get(session) is websocket:
                    self.ws_sessions.pop(session, None)
                    self._cancel_session_signal_requests(session)
                if websocket.closed or "closing transport" in str(e).lower():
                    logger.debug(f"[Websocket] Dropped closing session {session}: {e}")
                else:
                    logger.warning(f"[Websocket] Dropped failed session {session}: {e}")
                # A stalled transport must reconnect, not remain apparently
                # connected after being removed from progress delivery.
                if not websocket.closed:
                    try:
                        await asyncio.wait_for(websocket.close(code=1013), timeout=1.0)
                    except Exception:
                        logger.debug("[Websocket] Failed session close did not finish")

        # One non-reading browser must not delay every other client's progress,
        # previews and completion. Bound each write while retaining queue order
        # across broadcasts; only the stalled transport is discarded.
        await asyncio.gather(*(send_to_session(session) for session in dict.fromkeys(sessions)))

    def queue_message(self, message: dict | bytes, sid: list[str] | str = None, exclude: list[str] | str = None):
        loop = self.loop
        if loop is not None and loop.is_running() and not self._shutdown_event.is_set():
            asyncio.run_coroutine_threadsafe(
                self.background_queue.put((self.broadcast, (message, sid, exclude))), loop
            )

    def get_signal_value(self, node: str, field: str, sid: str, timeout: int = 60):
        try:
            if not sid or sid not in self.ws_sessions or self.ws_sessions[sid].closed:
                return {"__MODIFF_ERROR": "invalid_sid"}

            if not getattr(self, "loop", None) or not self.loop.is_running():
                return {"__MODIFF_ERROR": "server_not_running"}

            try:
                running_loop = asyncio.get_running_loop()
                if running_loop is self.loop:
                    logger.warning(
                        "[Server] get_signal_value called from event loop thread; returning None to avoid deadlock."
                    )
                    return {"__MODIFF_ERROR": "called_from_event_loop"}
            except RuntimeError:
                # No running loop in this thread; safe to proceed
                pass

            async def request_signal_value():
                # Create, register, send, and clean up on the owning event-loop
                # thread. Signal lookups are synchronous graph dependencies, so
                # dispatch them directly instead of parking them behind queued
                # progress and node-definition broadcasts from earlier graphs.
                request_id = nanoid.generate(size=12)
                future = self.loop.create_future()
                self.pending_ws_requests[request_id] = future
                self.pending_ws_request_sessions[request_id] = sid
                try:
                    await self.broadcast(
                        {
                            "type": "get_signal_value",
                            "request_id": request_id,
                            "node": node,
                            "field": field,
                            "sid": sid,
                        },
                        sid,
                    )
                    # Closing between registration and send must also resolve the
                    # lookup rather than occupy the field-action lease until timeout.
                    session = self.ws_sessions.get(sid)
                    if session is None or session.closed:
                        self._cancel_session_signal_requests(sid)
                    return await asyncio.wait_for(future, timeout=timeout)
                finally:
                    self.pending_ws_requests.pop(request_id, None)
                    self.pending_ws_request_sessions.pop(request_id, None)

            # The graph executor runs outside the HTTP event-loop thread. Run
            # the complete request there and synchronously await its bounded
            # result without touching loop-owned futures from this thread.
            cfut = asyncio.run_coroutine_threadsafe(request_signal_value(), self.loop)
            try:
                result = cfut.result(timeout=timeout + 0.5)
            except Exception:
                cfut.cancel()
                result = {"__MODIFF_ERROR": "timeout"}

            return result
        except Exception as e:
            logger.error(f"[Server] get_signal_value error: {e}")
            return {"__MODIFF_ERROR": "exception"}


def _preview_save_options(value, image_format, quality):
    if image_format == "WEBP" and getattr(value, "info", {}).get("modiff_lossless_preview") is True:
        return {"format": "WEBP", "lossless": True, "exact": True}
    return {"format": image_format, **({"quality": int(quality)} if quality is not None else {})}


def to_base64(type, value, options=None):
    import io
    import base64

    options = options or {}
    out = value

    if type == "image":
        format = options.get("format", "WEBP").upper()
        quality = options.get("quality")
        if format == "WEBP" and not quality:
            quality = 100
        elif format == "JPEG" and not quality:
            quality = 75
        elif format == "PNG" and not quality:
            quality = None
        mime_type = f"image/{format.lower()}"

        byte_arr = io.BytesIO()
        value.save(byte_arr, **_preview_save_options(value, format, quality))
        header = f"data:{mime_type};base64,"
        out = header + base64.b64encode(byte_arr.getvalue()).decode("utf-8")

    return out


def to_bytes(data_type, value, options=None):
    import io
    import wave
    from PIL import Image

    options = options or {}
    out = value

    if isinstance(value, Image.Image):
        format = options.get("format", "WEBP").upper()
        quality = options.get("quality")
        if format == "WEBP" and not quality:
            quality = 100
        elif format == "JPEG" and not quality:
            quality = 75
        elif format == "PNG" and not quality:
            quality = None

        byte_arr = io.BytesIO()
        value.save(byte_arr, **_preview_save_options(value, format, quality))
        out = byte_arr.getvalue()
    elif data_type == "audio" and isinstance(value, (str, os.PathLike)):
        from modiff.path_identifiers import resolve_runtime_input_path

        path = resolve_runtime_input_path(value)
        if path.is_file():
            out = path.read_bytes()
    elif data_type == "audio" and isinstance(value, dict):
        import numpy as np

        samples = value.get("samples", value.get("audio", value.get("array")))
        if samples is None:
            raise ValueError("Audio output must contain samples, audio, or array data.")
        if hasattr(samples, "detach"):
            samples = samples.detach().float().cpu().numpy()
        array = np.asarray(samples, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        elif array.ndim == 2 and array.shape[0] > array.shape[1]:
            array = array.T
        if array.ndim != 2:
            raise ValueError(f"Audio output must be one or two dimensional; received shape {array.shape}.")
        pcm = (np.clip(array, -1.0, 1.0).T * 32767.0).round().astype("<i2", copy=False)
        byte_arr = io.BytesIO()
        with wave.open(byte_arr, "wb") as wav:
            wav.setnchannels(int(array.shape[0]))
            wav.setsampwidth(2)
            wav.setframerate(int(value.get("sample_rate") or 48000))
            wav.writeframes(pcm.tobytes())
        out = byte_arr.getvalue()
    elif isinstance(value, str):
        out = value.encode("utf-8")

    return out


server = WebServer(
    MODULE_MAP,
    host=CONFIG.server["host"],
    port=CONFIG.server["port"],
    secure=CONFIG.server["secure"],
    certfile=CONFIG.server["certfile"],
    keyfile=CONFIG.server["keyfile"],
    cors=CONFIG.server["cors"],
    cors_routes=CONFIG.server["cors_routes"],
    client_max_size=CONFIG.server["client_max_size"],
    work_dir=CONFIG.paths["work_dir"],
    data_dir=CONFIG.paths["data"],
)
