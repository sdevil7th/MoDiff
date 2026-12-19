"""Resource planning for the existing concrete graph executor.

No model execution, installation, alternate graph format or source admission.
Machine capacity classes are checked against totals. Explicit working budgets
include every independent owner, with credit only for compatible live weight
storage. Unmeasured working demand uses the existing runtime headroom policy;
this is not a measured model-fit qualification or combined-fit authority for
independent models. Such models require nonoverlapping owner lifetimes and the
existing release/recheck schedule. Cache preparation is rechecked at Run.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import re
import time
from typing import Any, Callable

from modiff.auto_resource import READY_PROOF_STATUSES, build_auto_resource_plan, _hardware_snapshot, _requirements_for_offload, _requirements_missing_for_dict
from modiff.artifact_weight_memory import native_cpu_parameter_phase, native_cpu_parameter_residency, native_disk_lora_loading_floor, native_gpu_parameter_residency, native_primary_cuda_parameter_owner, native_parameter_conversion_reserve
from modiff.native_image_auto_placement import declared_image_owner
from modiff.native_weight_loading import declared_cuda_weight_loaders, native_disk_lora_conversion_reserve, normalize_weight_loading_mode
from modiff.safetensors_streaming import (
    SSD_STREAM, spare_cache_bytes, streaming_cache_limit, streaming_weight_budget, supports_streaming_profile,
)
from modiff.runtime_environment import diffusers_parallel_loading_enabled
from modiff.diffusers_profiles import resolve_execution_profiles_for_loader
from modiff.studio_execution_specs import studio_capability_definition
from modiff.huggingface_cluster_admission import REVIEWED_CLUSTER_EXECUTION_CANDIDATES
from modiff.workflow_task_identity import resource_consumers as _consumers

_WORKLOAD = {
    "width": "width", "height": "height", "num_inference_steps": "steps", "steps": "steps",
    "guidance_scale": "guidanceScale", "num_frames": "numFrames", "batch_size": "batchSize",
    "num_images_per_prompt": "batchSize", "max_sequence_length": "maxSequenceLength",
    "duration": "duration", "audio_duration": "audioDuration", "strength": "strength",
}
_SETTINGS = {"dtype": "dtype", "device": "device", "offload_mode": "offloadMode", "auto_offload": "autoOffload", "quantization_mode": "quantizationMode", "weight_loading_mode": "weight_loading_mode"}
_DATA_MODULES = {"modules.Primitive", "modules.Text", "modules.Image", "modules.ImageOperations", "modules.Audio", "modules.Video"}
from modiff.workflow_auto_values import DATA_ACTIONS as _DATA_ACTIONS


def _declared_image_owner(profile, repository, mode):
    """Use declared media metadata, including legacy specs without a capability.

    Public legacy capabilities default to image output. When that lightweight
    definition is absent, an exact existing profile/repository/spec must declare
    an image Preview terminal; class names and user graph labels are not media
    authority. This inspects ordinary immutable specification data only.
    """
    return declared_image_owner(profile, repository, mode, capability=studio_capability_definition(
        profile.model_type, repository=repository,
    ))


def _native_weight_loading_candidates(candidates, *, node, profile, repository, mode, form, hardware):
    """Declare reviewed native weight placement through the ordinary control.

    Legacy graphs have no such control and remain CPU loading. The first CUDA
    contract excludes mutation targets, quantization and external components.
    """
    control = node["params"].get("weight_loading_mode")
    if control is None or profile.execution_path != "modular-diffusers":
        return candidates
    selected = normalize_weight_loading_mode(form["weight_loading_mode"])
    result = []
    bindings = {field: param
        for field in ("lora_list", "unet", "vae", "controlnet", "quant_config")
        if (param := node["params"].get(field))
    }
    unsupported = any(param.get("sourceId") or param.get("value") is not None for param in bindings.values())
    streaming_unsupported = any(param.get("sourceId") or (
        param.get("value") is not None and (field != "lora_list" or param["value"] != [])
    ) for field, param in bindings.items())
    accelerator = hardware.get("accelerator", {})
    streaming_device = (
        accelerator.get("backend") == "cuda" and accelerator.get("memoryKind") == "dedicated"
        or hardware.get("platform") == "linux" and accelerator.get("backend") == "rocm"
        and accelerator.get("memoryKind") in {"dedicated", "shared"}
    )
    for candidate in candidates:
        cpu = {**candidate, "weight_loading_mode": "cpu"}
        if selected != SSD_STREAM and (not control.get("sourceId") or selected == "cpu"):
            result.append(cpu)
        bound, reserve = candidate.get("parameterStorageLowerBound"), candidate.get("parameterConversionReserve")
        if (not streaming_unsupported and candidate.get("offloadMode") == "group_disk"
                and candidate.get("artifactFormat") == "native"
                and candidate.get("quantizationMode", "none") == candidate.get("loadedQuantization", "none") == "none"
                and not candidate.get("optimizationQualification")
                and supports_streaming_profile(profile.model_type, repository, form.get("workflowId"), form["dtype"])
                and streaming_device
                and str(form["device"]) in {"cuda", "cuda:0"}
                and 0 < form.get("width", 0) <= 1024 and 0 < form.get("height", 0) <= 1024
                and form.get("batchSize", 1) == 1
                and (not control.get("sourceId") or selected == SSD_STREAM)):
            budget = streaming_weight_budget(reserve)
            if budget:
                transformer = reserve["components"].get("transformer", {})
                result.append({
                    **candidate, "id": candidate["id"] + "-ssd-stream",
                    "placementAlternativeOf": candidate.get("placementAlternativeOf") or candidate["id"],
                    "weight_loading_mode": SSD_STREAM,
                    "streamedTransformerBytes": transformer.get("requestedPayloadBytes"),
                    "requirements": {**budget, "diskFreeBytes": 0},
                })
        if selected == SSD_STREAM:
            continue
        if (unsupported or candidate.get("offloadMode") != "group_disk"
                or candidate.get("artifactFormat") != "native"
                or candidate.get("quantizationMode", "none") != "none"
                or candidate.get("loadedQuantization", "none") != "none"
                or candidate.get("optimizationQualification")
                or not _declared_image_owner(profile, repository, mode)
                or not declared_cuda_weight_loaders(reserve, bound)
                or not native_primary_cuda_parameter_owner(bound, execution_path=profile.execution_path,
                    device=form["device"], dtype=form["dtype"], hardware=hardware)
                or not native_parameter_conversion_reserve(reserve, lower_bound=bound,
                    execution_path=profile.execution_path, offload_mode="group_disk", device=form["device"],
                    dtype=form["dtype"], weight_loading_mode="cuda",
                    parallel_loading=diffusers_parallel_loading_enabled())):
            continue
        if control.get("sourceId") and selected != "cuda":
            continue
        result.append({**candidate, "id": candidate["id"] + "-loading-cuda",
                       "placementAlternativeOf": candidate.get("placementAlternativeOf") or candidate["id"],
                       "weight_loading_mode": "cuda"})
    return result


def graph_material(graph: dict) -> dict:
    nodes = graph.get("nodes")
    paths = graph.get("paths")
    if not isinstance(nodes, dict) or not nodes or len(nodes) > 2048 or not isinstance(paths, list):
        raise ValueError("Auto needs a nonempty executable graph with at most 2048 nodes.")
    if len(paths) > 2048 or any(not isinstance(path, list) or len(path) > 2048 or any(not isinstance(item, str) for item in path) for path in paths):
        raise ValueError("The executable paths exceed the Auto planning limit.")
    order = list(dict.fromkeys(item for path in paths for item in path if isinstance(item, str)))
    if set(order) != set(nodes) or sum(map(len, paths)) > 32768:
        raise ValueError("Auto paths must cover every executable node exactly by identity.")
    for node_id, node in nodes.items():
        if not isinstance(node_id, str) or not isinstance(node, dict) or not isinstance(node.get("params"), dict):
            raise ValueError("Auto received an invalid executable node.")
        if not isinstance(node.get("module"), str) or not isinstance(node.get("action"), str):
            raise ValueError("Auto received an invalid executable node identity.")
        for param in node["params"].values():
            if not isinstance(param, dict):
                raise ValueError("Auto requires the existing API parameter contract.")
            if param.get("sourceId") is not None and param["sourceId"] not in nodes:
                raise ValueError(f"{node_id} refers to a missing input source.")
    # Validate dependency ordering independently of client paths. Repeated path
    # prefixes are normal exports; dependencies must still precede consumers.
    seen: set[str] = set()
    for node_id in order:
        dependencies = {p["sourceId"] for p in nodes[node_id]["params"].values() if p.get("sourceId")}
        if not dependencies.issubset(seen):
            raise ValueError(f"{node_id} has a cycle or an input ordered after its consumer.")
        seen.add(node_id)
    material = {"nodes": nodes, "paths": paths}
    if "loops" in graph:
        material["loops"] = graph["loops"]
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode()) > 8 * 1024 * 1024:
        raise ValueError("The graph exceeds the Auto planning size limit.")
    return material


def workflow_graph_hash(graph: dict) -> str:
    return "sha256:workflow-auto-v1:" + hashlib.sha256(json.dumps(graph_material(graph), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def workflow_owner_cache_key(graph: dict, loader_id: str, resolved_fields: dict | None = None) -> str:
    """Identify a loader and upstream controls/adapters, excluding consumers.

    Consumer prompts/seeds may change without replacing model weights. Connected
    resource values are included after data preparation without executing their
    suppliers during inspection.
    """
    nodes = graph["nodes"]
    pending, selected = [loader_id], {}
    while pending:
        node_id = pending.pop()
        if node_id in selected:
            continue
        selected[node_id] = deepcopy(nodes[node_id])
        for field, param in selected[node_id]["params"].items():
            if param.get("sourceId"):
                pending.append(param["sourceId"])
                values = (resolved_fields or {}).get(node_id, {})
                if field in values:
                    param["resolvedResourceValue"] = values[field]
    encoded = json.dumps(selected, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:workflow-owner-v1:" + hashlib.sha256(encoded.encode()).hexdigest()


from modiff.workflow_auto_values import inspect_resource_value, inspect_execution_recipe_controls, inspect_native_runtime_controls, DeferredResourceValue
from contextvars import ContextVar

_RESOLVED_FIELDS = ContextVar("workflow_auto_resolved_fields", default=None)

def _literal(nodes, node_id, field, visited=frozenset()):
    value = inspect_resource_value(nodes, node_id, field, visited)
    try:
        encoded = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError(f"{node_id}.{field} did not resolve to a finite data value.") from error
    if len(encoded.encode()) > 1_048_576:
        raise ValueError(f"{node_id}.{field} exceeds the resource control size limit.")
    captured = _RESOLVED_FIELDS.get()
    if captured is not None and field in nodes[node_id]["params"]:
        captured.setdefault(node_id, {})[field] = value
    return value


def _values(nodes: dict, node_id: str) -> dict:
    return {key: param.get("value") for key, param in nodes[node_id]["params"].items() if not param.get("sourceId")}


def _effective_loader_variant_values(nodes, node_id, values, profile):
    """Inspect the same checkpoint as ModelsLoader without importing its runtime."""
    node = nodes[node_id]
    if ((node['module'], node['action']) != ('modules.ModularDiffusers', 'ModelsLoader')
            or 'reviewed_variant' not in node['params']):
        return values
    from modiff.modular_workflow_contracts import effective_reviewed_modular_selector

    values = dict(values)
    for field in ('reviewed_variant', 'workflow_id', 'revision'):
        if field in node['params']:
            values[field] = _literal(nodes, node_id, field)
    values['repo_id'], values['revision'] = effective_reviewed_modular_selector(
        model_type=values.get('model_type'), repo_id=values.get('repo_id'),
        revision=values.get('revision'), workflow_id=values.get('workflow_id'),
        reviewed_variant=values.get('reviewed_variant'), default_repository=profile.default_repo,
    )
    return values


def _repository(value: Any) -> str:
    if isinstance(value, dict):
        return value.get("value", "") if value.get("source") == "hub" else ""
    return value if isinstance(value, str) else ""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) and result >= 0 else None
    except (ValueError, TypeError):
        return None


def select_memory_requirement(envelope: dict, offload_mode: str) -> dict:
    """Select the same exact offload tier for capacity or working demands."""
    if not isinstance(envelope, dict):
        return {}
    if "minimum" not in envelope:
        return envelope
    return _requirements_for_offload(envelope, offload_mode, envelope["minimum"])


def _native_lora_owners(graph, loaders):
    """Resolve only the native descriptor chain consumed by a reviewed loader."""
    from modiff.auxiliary_lora import native_lora_chain_ids

    nodes = graph['nodes']
    owners = {}
    for loader_id in loaders:
        loader = nodes[loader_id]
        if (loader['module'], loader['action']) != ('modules.ModularDiffusers', 'ModelsLoader'):
            continue
        param = loader['params'].get('lora_list') or {}
        terminal = param.get('sourceId')
        if terminal is None:
            if param.get('value') not in (None, []):
                raise ValueError(f'{loader_id}: inline LoRA descriptors have no inspected workflow Auto memory envelope.')
            continue
        if param.get('sourceKey') != 'lora':
            raise ValueError(f'{loader_id}: the native LoRA chain must connect its exact lora output to lora_list.')
        for descriptor_id in native_lora_chain_ids(graph, terminal):
            owners.setdefault(descriptor_id, set()).add(loader_id)
    return owners


def _validate_direct_image_stage_workload(nodes, loader_id, profile, mode, values, consumers):
    """Inspect one source-declared stage route; never execute encoding suppliers."""
    if (nodes[loader_id]['module'], nodes[loader_id]['action']) != ('modules.DiffusersImage', 'LoadPipeline'):
        return
    stage_actions = {'EncodeInputs', 'Denoise', 'DecodeLatents'}
    stages = [key for key in consumers if nodes[key]['module'] == 'modules.DiffusersImage'
              and nodes[key]['action'] in stage_actions]
    if not stages:
        return  # Retained whole/compatible routes keep their existing behavior.
    from modiff.workflow_task_identity import direct_image_stage_owner
    owner, adapters = direct_image_stage_owner(nodes, stages[0])
    image_consumers = [key for key in consumers if nodes[key]['module'] == 'modules.DiffusersImage' and key not in adapters]
    if (owner != loader_id or len(stages) != 3 or len(image_consumers) != 3
            or {nodes[key]['action'] for key in stages} != stage_actions):
        raise ValueError('Auto requires one complete selected image stage route without mixed consumers.')
    ids = {nodes[key]['action']: key for key in stages}
    encode_id, denoise_id, decode_id = (ids[action] for action in ('EncodeInputs', 'Denoise', 'DecodeLatents'))
    for key in stages:
        if direct_image_stage_owner(nodes, key) != (loader_id, adapters):
            raise ValueError('The image stages have different declared pipeline/adapter owners.')
    for target, field, source, output in (
        (denoise_id, 'encoded_inputs', encode_id, 'encoded_inputs'),
        (decode_id, 'latents', denoise_id, 'latents_out'),
        (decode_id, 'latent_binding', denoise_id, 'latent_binding'),
        (decode_id, 'width', denoise_id, 'width_out'),
        (decode_id, 'height', denoise_id, 'height_out'),
    ):
        param = nodes[target]['params'].get(field) or {}
        if (param.get('sourceId'), param.get('sourceKey')) != (source, output):
            raise ValueError('The image stage route has no exact conditioning, latent binding and geometry wiring.')
    from modules.DiffusersImage.main import selected_image_stage_starter_spec, get_image_pipeline_adapter, _bounded_image_int
    spec = selected_image_stage_starter_spec(profile.pipeline_class, mode, values)
    if spec is None:
        raise ValueError('The image stage route has no exact selected source specification.')
    adapter = get_image_pipeline_adapter(profile.pipeline_class)

    def bounded_control(field, minimum, maximum, step=None):
        raw = _literal(nodes, denoise_id, field)
        if raw is None:
            raise ValueError(f'The image-stage {field} must have a known static value; use Expert.')
        return _bounded_image_int(raw, field=field, default=minimum,
                                  minimum=minimum, maximum=maximum, step=step)

    width, height = (bounded_control(field, adapter.min_output_side, adapter.max_output_side,
                                     adapter.output_side_step) for field in ('width', 'height'))
    if width * height > adapter.max_output_pixels:
        raise ValueError('Image stages exceed the reviewed output pixel bound.')
    bounded_control('seed', 0, 4294967295)
    bounded_control('max_sequence_length', 1, adapter.max_sequence_length)
    roles = {key: role for role, key, _x, _y in spec['roles']}
    encode_role = roles['modules.DiffusersImage.EncodeInputs']
    denoise_role = roles['modules.DiffusersImage.Denoise']
    encoder_bindings = {(field, source) for role, field, source in spec['bindings'] if role == encode_role}
    shared = {field for role, field, source in spec['bindings'] if role == denoise_role
              and (field, source) in encoder_bindings
              and field in {'width', 'height', 'seed', 'max_sequence_length'}}
    for field in shared:
        left, right = (_literal(nodes, key, field) for key in (encode_id, denoise_id))
        if (isinstance(left, bool) or isinstance(right, bool) or _number(left) is None or _number(right) is None
                or float(left) != int(float(left)) or float(right) != int(float(right))
                or float(left) < (0 if field == 'seed' else 1)
                or int(float(left)) != int(float(right))):
            raise ValueError(f'The declared image encoder and denoiser {field} controls must be known matching integers.')
    for field in ('generator', 'latents', 'masked_image_latents', 'prompt_embeds', 'pooled_prompt_embeds',
                  'negative_prompt_embeds', 'negative_pooled_prompt_embeds'):
        param = nodes[encode_id]['params'].get(field) or {}
        if (param.get('sourceId') or param.get('value') is not None
                or param.get('default') is not None):
            raise ValueError('Auto has no static batch bound for supplied image-stage material or external RNG/latents; use Expert.')
    for field in ('prompt', 'prompt_2'):
        prompt = _literal(nodes, encode_id, field)
        if prompt is not None and not isinstance(prompt, str) and not (
            isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str)
        ):
            raise ValueError('Auto has no accepted image-stage resource bound for an unknown or multiple-prompt batch.')
    batch = (_literal(nodes, encode_id, 'num_images_per_prompt')
             if 'num_images_per_prompt' in nodes[encode_id]['params'] else 1)
    if isinstance(batch, bool) or _number(batch) is None or float(batch) < 1 or float(batch) != int(float(batch)):
        raise ValueError('The image encoder must declare a known positive integer image count.')
    if int(float(batch)) > 8 or int(float(batch)) * width * height > 16 * 1024 * 1024:
        raise ValueError('The image encoder batch must produce at most 8 images and 16 megapixels in total.')
    if 'num_images_per_prompt' in nodes[denoise_id]['params']:
        raise ValueError('The selected image-stage image count belongs to Encode Inputs, not a second denoiser control.')


def _workload_values(nodes: dict, node_id: str):
    """Inspect the fields actually bound by the reviewed dispatch adapters.

    Keep the original API field name in resolvedFields so dispatch can compare
    connected values without rewriting the user's persisted graph. A carried
    loop value has no static upper bound; inspecting it must never execute the
    loop or substitute its initial value for all subsequent iterations.
    """
    node = nodes[node_id]
    reviewed_step = (node["module"], node["action"]) == (
        "modules.ModularDiffusers", "ReviewedModularWorkflowStep",
    )
    prefixes = ("", "state_input__", "iteration_input__") if reviewed_step else ("",)
    for name, target in _WORKLOAD.items():
        for prefix in prefixes:
            field = prefix + name
            if field in node["params"]:
                yield field, target, _literal(nodes, node_id, field)
    if reviewed_step and "iteration_bindings" in node["params"]:
        bindings = _literal(nodes, node_id, "iteration_bindings")
        if bindings is None:
            return
        if not isinstance(bindings, dict):
            raise ValueError(f"{node_id}.iteration_bindings must be an object.")
        for field, binding in bindings.items():
            if field not in _WORKLOAD:
                continue
            if not isinstance(binding, dict) or set(binding) != {"kind", "value"} or binding["kind"] != "constant":
                raise ValueError(
                    f"{node_id}.{field} changes inside an iteration and has no reviewed Auto resource bound. "
                    "Use a constant resource input or select Expert."
                )
            yield f"iteration_bindings.{field}", _WORKLOAD[field], binding["value"]


def _candidate_covers_workload(candidate: dict, form: dict) -> bool:
    generation = candidate.get("generation") or {}
    for key in set(_WORKLOAD.values()):
        if key not in form:
            continue
        actual = _number(generation.get(key))
        expected = _number(form[key])
        if key == "batchSize":
            # Historical recipes cover one item. Missing batch evidence is
            # never permission to reuse that envelope for a larger batch.
            if actual is None:
                if generation.get(key) is not None or expected != 1:
                    return False
            elif actual != expected:
                return False
        elif actual not in {None, expected}:
            return False
    return True


_REVIEWED_UPSCALER = {
    "repository": "amd/realesrgan-x4plus", "weightName": "RealESRGAN_x4plus.pth",
    "revision": "bda69abcaf525425b371622349e975245ae090c2",
    "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
    "byteSize": 67040989,
}
# Reviewed RRDBNet x4 float32 checkpoint: sum of the 702 serialized tensor
# storages in the exact file above. This is known weight storage, not a measured
# peak inference budget or qualification of a machine. Tiled inference retains
# the existing runtime headroom policy for its unmeasured activation demand.
_REVIEWED_UPSCALER_WEIGHT_BYTES = 66791948


_REVIEWED_QWEN_CONTROLNET = {
    "repository": "InstantX/Qwen-Image-ControlNet-Union",
    "revision": "b13036f066d6dee7c20513e263d3d673055e9de8",
    "weightName": "diffusion_pytorch_model.safetensors",
    "sha256": "d51dca0073366a675108d5b83c3b7ef941cf2214c9a1c95c23f1e9a228ddbdb0",
    "byteSize": 3536027816,
    "configSha256": "6d80a5e2ab3abeb773b06f917b54a72f60c35ce91091f59f79243fb0f5d3d4bd",
    "headerSha256": "82eea2a342aeb3d99dc32f9c084458d5d63d85f1c33b04943199f151affaa8ae",
}
_REVIEWED_QWEN_CONTROLNET_WEIGHT_BYTES = 3536007168


def _sdxl_auxiliary_inputs(nodes, loader_id, consumers, model, mode):
    """Unbound ordinary starters are editable, but cannot run without their required components."""
    from modiff.studio_execution_specs import studio_model_dependencies_for_pair

    dependencies = studio_model_dependencies_for_pair(model, mode)
    stages = {nodes[key]['action']: nodes[key]['params'] for key in consumers
              if nodes[key]['module'] == 'modules.ModularDiffusers'}
    if any(dep['id'] == 'sdxl-ip-adapter' for dep in dependencies) and 'IPAdapter' not in stages:
        return 'Connect an IP-Adapter and its reference image to the denoising stage.'
    if 'Controlnet' in stages or any(dep['kind'] == 'controlnet' for dep in dependencies):
        source = nodes[loader_id]['params'].get('controlnet', {})
        control = stages.get('Controlnet', {}).get('controlnet', {})
        component = nodes.get(source.get('sourceId'), {})
        if (not source.get('sourceId') or source.get('sourceId') != control.get('sourceId')
                or source.get('sourceKey') != 'model' or control.get('sourceKey') != 'model'
                or (component.get('module'), component.get('action')) != ('modules.ModularDiffusers', 'AutoModelLoader')):
            return 'Connect the ControlNet model output to both the SDXL model loader and the ControlNet stage.'
    return None


def _verified_auxiliary_size(pin, files, verified_files, label):
    """Check one immutable snapshot under the Hub root used by both runtime loaders."""
    from pathlib import Path
    from huggingface_hub import constants, try_to_load_from_cache
    from modiff.controlled_artifacts import _sha256_file
    from modiff.hf_cache_layout import resolve_snapshot_cache_file

    repo, revision = pin['repo'], pin['revision']
    root = Path(constants.HF_HUB_CACHE)
    snapshot = root / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
    size = 0
    for item in [pin, *files]:
        name = item.get('filename', pin['weightName'])
        alias = snapshot / name
        try:
            path = resolve_snapshot_cache_file(alias, snapshot=snapshot, cache_root=root, repository=repo)
            cached = try_to_load_from_cache(repo, name, revision=revision, cache_dir=root)
            if not isinstance(cached, str) or Path(cached) != alias:
                raise ValueError('The Hub did not resolve the exact snapshot alias.')
            stat = path.stat()
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f'Install the reviewed {label} file {name} in the active Hub cache.') from error
        # Re-resolve every alias on every pass. Only a successful digest of
        # the same file and pin in this placement search is reusable.
        identity = (repo, revision, name, item['byteSize'], item['sha256'], path,
                    stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if identity not in verified_files:
            if stat.st_size != item['byteSize'] or _sha256_file(path) != item['sha256']:
                raise ValueError(f'The installed {label} file {name} does not match its reviewed bytes.')
            verified_files.add(identity)
        size += item['byteSize']
    return size


def _ip_adapter_requirement(nodes, node_id, planned, verified_files):
    """Charge the reviewed image encoder and UNet mutation to their shared loader."""
    from modules import MODULE_MAP
    from modiff.block_definition_v2 import _block_connection_types_v2
    from modiff.model_artifact_catalog import catalog_repository_pin
    from modiff.studio_execution_specs import studio_model_dependencies_for_pair
    from modiff.workflow_task_identity import modular_graph_tasks

    def source(key, field):
        param = nodes[key]['params'].get(field, {})
        return param.get('sourceId'), param.get('sourceKey')

    image_id, socket = source(node_id, 'ip_adapter_image')
    producer = nodes.get(image_id, {})
    action = MODULE_MAP.get(producer.get('module'), {}).get(producer.get('action'), {})
    output = action.get('params', {}).get(socket, {}) if isinstance(socket, str) else {}
    if output.get('display') != 'output' or 'image' not in _block_connection_types_v2(output.get('type')):
        raise ValueError('Connect a declared image output to the IP-Adapter reference image input.')
    loader_id, port = source(node_id, 'unet')
    owner = next((row for row in planned if row['nodeId'] == loader_id), None)
    if (not owner or port != 'unet_out' or node_id not in owner['consumers']
            or owner['modelType'] != 'StableDiffusionXLModularPipeline'
            or (nodes[loader_id]['module'], nodes[loader_id]['action']) != ('modules.ModularDiffusers', 'ModelsLoader')):
        raise ValueError('Connect the reviewed SDXL IP-Adapter to the model loader’s UNet output.')
    consumers = [(key, field, param.get('sourceKey')) for key, node in nodes.items()
                 for field, param in node['params'].items() if param.get('sourceId') == node_id]
    if len(consumers) != 1 or consumers[0][1:] != ('ip_adapter', 'ip_adapter'):
        raise ValueError('Connect IP-Adapter to exactly one denoising stage’s IP-Adapter input.')
    denoise = consumers[0][0]
    guider, key = source(node_id, 'guider')
    if (guider not in nodes or key != 'guider_out'
            or (nodes[guider]['module'], nodes[guider]['action']) != ('modules.ModularDiffusers', 'Guider')
            or (nodes[denoise]['module'], nodes[denoise]['action']) != ('modules.ModularDiffusers', 'Denoise')
            or source(denoise, 'unet') != (loader_id, port) or source(denoise, 'guider') != (guider, key)):
        raise ValueError('IP-Adapter and denoising must share the same UNet and guider.')
    model, mode = owner['modelType'], owner['mode']
    workflows = {row['workflowId'] for row in REVIEWED_CLUSTER_EXECUTION_CANDIDATES
                 if row['pipelineClass'] == model and row['studioMode'] == mode}
    dependencies = [dep for dep in studio_model_dependencies_for_pair(model, mode)
                    if dep['id'] == 'sdxl-ip-adapter' and dep['kind'] == 'adapter']
    if (len(dependencies) != 1 or len(workflows) != 1
            or modular_graph_tasks(nodes, loader_id, owner['consumers'], model) != workflows):
        raise ValueError('This graph does not match the selected SDXL IP-Adapter workflow.')
    dependency = dependencies[0]
    repo, revision = dependency['repo'], dependency['revision']
    pin = catalog_repository_pin(repo)
    if (not pin or pin.get('purpose') != dependency['id'] or pin.get('revision') != revision
            or pin.get('repo') != repo or len(pin.get('imageEncoderFiles', ())) != 2):
        raise ValueError('The SDXL IP-Adapter and image encoder require a complete reviewed artifact pin.')
    expected = {'adapter_model': {'source': 'hub', 'value': repo}, 'adapter_revision': revision,
                'adapter_weight_name': pin['weightName']}
    if any(source(node_id, field)[0] or _literal(nodes, node_id, field) != value
           for field, value in expected.items()):
        raise ValueError('Select the reviewed SDXL IP-Adapter repository, revision and weight file directly.')
    size = _verified_auxiliary_size(pin, pin['imageEncoderFiles'], verified_files, 'SDXL IP-Adapter')
    # Reserve at least the whole pinned inventory even for half precision.
    # Loading float32 can double storage. Shared-memory policy combines both pools.
    settings = owner['settings']
    size *= 1 if settings['dtype'] in {'float16', 'bfloat16'} else 2
    return {'nodeId': node_id, 'loaderIds': [loader_id], 'systemRamBytes': size,
            'vramBytes': 0 if settings['device'].startswith('cpu') else size}


def _sdxl_commit_reserves(nodes, planned, adapters):
    """Extra Windows commit above the already counted cold owner and adapter bytes."""
    controls = {row['sharedWithModelOwnerId']: row['requirements']['systemRamBytes']
                for row in planned if row.get('workingDemandEvidence', {}).get('kind') == 'joint_control_working_floor'}
    references = {row['loaderIds'][0]: row['systemRamBytes'] for row in adapters
                  if nodes[row['nodeId']]['module'] == 'modules.ModularDiffusers'
                  and nodes[row['nodeId']]['action'] == 'IPAdapter'}
    for owner in planned:
        key, settings = owner['nodeId'], owner['settings']
        if (key not in controls and key not in references) or settings['device'].startswith('cpu'):
            continue
        placement = settings['offloadMode']
        if placement not in {'model_cpu', 'group_cpu'}:
            continue
        # Measured commit drops were 19.44 GiB for Canny and 19.74 GiB for
        # IP-Adapter (20.68 with grouped CPU offload). When both are present
        # keep the adapter additive to the base + ControlNet floor.
        floor = (21 if placement == 'group_cpu' else 20) * 1024 ** 3
        charged = owner['requirements']['systemRamBytes']
        charged += controls[key] if key in controls else references[key]
        yield max(0, floor - charged)


def _inspect_reviewed_controlnet_artifact():
    """Verify one immutable cached component, without importing/loading it."""
    from modiff.controlled_artifacts import _managed_hub_file, _sha256_file

    artifact = _REVIEWED_QWEN_CONTROLNET
    config = _managed_hub_file(artifact["repository"], artifact["revision"], "config.json")
    if config.stat().st_size != 491 or _sha256_file(config) != artifact["configSha256"]:
        raise ValueError("The reviewed Qwen ControlNet config bytes changed.")
    path = _managed_hub_file(artifact["repository"], artifact["revision"], artifact["weightName"])
    if path.stat().st_size != artifact["byteSize"] or _sha256_file(path) != artifact["sha256"]:
        raise ValueError("The reviewed Qwen ControlNet weight bytes changed.")
    # The exact SHA binds all bytes; additionally verify the bounded reviewed
    # header that establishes the 181 BF16 tensor storages. No tensor/model is
    # deserialized. Loading copies/activations remain unmeasured policy demand.
    with path.open("rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        if length != 20640 or hashlib.sha256(handle.read(length)).hexdigest() != artifact["headerSha256"]:
            raise ValueError("The reviewed Qwen ControlNet tensor storage header changed.")
    return {"weightStorageBytes": _REVIEWED_QWEN_CONTROLNET_WEIGHT_BYTES,
            "tensorCount": 181, "dtype": "bfloat16", "inferencePeakMeasured": False}


def _controlnet_owner(nodes, node_id, planned, hardware, verified_files, patches):
    """Bound a separate component to the reviewed pipeline that borrows it."""
    sdxl = [owner for owner in planned if owner['modelType'] == 'StableDiffusionXLModularPipeline'
            and nodes[owner['nodeId']]['params'].get('controlnet', {}).get('sourceId') == node_id]
    if sdxl:
        from modiff.sdxl_controlnet_auto import controlnet_owner
        return controlnet_owner(nodes, node_id, sdxl, hardware, patches, literal=_literal,
                                verify=_verified_auxiliary_size, verified_files=verified_files)
    params = nodes[node_id]["params"]
    expected = {"model_type": "controlnet", "model_id": {"source": "hub", "value": _REVIEWED_QWEN_CONTROLNET["repository"]},
                "revision": _REVIEWED_QWEN_CONTROLNET["revision"], "dtype": "bfloat16", "subfolder": "",
                "variant": "", "component_class": "", "trust_remote_code": False, "auto_offload": False,
                "offload_mode": "none"}
    if set(params) != {*expected, "device"} or any(
        _literal(nodes, node_id, key) != value
        or isinstance(value, bool) and type(_literal(nodes, node_id, key)) is not bool
        for key, value in expected.items()
    ):
        raise ValueError("Auto covers only the exact reviewed BF16 Qwen ControlNet Hub component and unchanged placement.")
    if any(params[key].get("sourceId") for key in params):
        raise ValueError("The reviewed auxiliary ControlNet selector and placement must be literal values.")
    device = _literal(nodes, node_id, "device")
    if hardware.get("accelerator", {}).get("kind") != "cuda" or device not in {"cuda", "cuda:0"}:
        raise ValueError("Auto covers this Qwen ControlNet only on the current primary CUDA device.")
    # API parameters also carry UI display metadata. Match executable edges,
    # rather than requiring their dictionaries to have no presentation keys.
    owners = [owner for owner in planned if owner["modelType"] == "QwenImageModularPipeline"
              and owner["mode"] == "control_image" and owner["repository"] == "Qwen/Qwen-Image-2512"
              and (nodes[owner["nodeId"]]["params"].get("controlnet", {}).get("sourceId"),
                   nodes[owner["nodeId"]]["params"].get("controlnet", {}).get("sourceKey")) == (node_id, "model")]
    if len(owners) != 1:
        raise ValueError("The auxiliary ControlNet needs exactly one accepted Qwen 2512 control-image model owner.")
    owner = owners[0]; loader_id = owner["nodeId"]
    from modiff.workflow_task_identity import modular_graph_tasks
    if modular_graph_tasks(nodes, loader_id, owner["consumers"], owner["modelType"]) != {"control_image"}:
        raise ValueError("The auxiliary ControlNet requires the complete reviewed control-image executable task.")
    if (_literal(nodes, loader_id, "revision") != "25468b98e3276ca6700de15c6628e51b7de54a26"
            or _literal(nodes, loader_id, "dtype") != "bfloat16"
            or _literal(nodes, loader_id, "device") != device
            or _literal(nodes, loader_id, "workflow_id") != "controlnet_text2image"):
        raise ValueError("The ControlNet owner identity, precision, device or workflow differs from the reviewed route.")
    members = set(owner["consumers"])
    def exact_action(action):
        ids = [key for key in members if (nodes[key]["module"], nodes[key]["action"]) == ("modules.ModularDiffusers", action)]
        if len(ids) != 1:
            raise ValueError("The reviewed auxiliary ControlNet needs one complete control, denoise and decode branch.")
        return ids[0]
    control_id, denoise_id, decode_id = (exact_action(action) for action in ("Controlnet", "Denoise", "DecodeLatents"))
    required_edges = [(loader_id, "controlnet", node_id, "model"), (control_id, "controlnet", node_id, "model"),
                      (control_id, "vae", loader_id, "vae_out"), (denoise_id, "unet", loader_id, "unet_out"),
                      (denoise_id, "scheduler", loader_id, "scheduler"),
                      (denoise_id, "controlnet_bundle", control_id, "controlnet_bundle"),
                      (denoise_id, "route_state_in", control_id, "route_state_out"),
                      (decode_id, "vae", loader_id, "vae_out"), (decode_id, "latents", denoise_id, "latents"),
                      (decode_id, "route_state_in", denoise_id, "route_state_out")]
    if any((nodes[target]["params"].get(field, {}).get("sourceId"),
            nodes[target]["params"].get(field, {}).get("sourceKey")) != (source, output)
           for target, field, source, output in required_edges):
        raise ValueError("The auxiliary ControlNet component, VAE or sealed route edges differ from the reviewed branch.")
    fanout = {(target, field, p.get("sourceKey")) for target, node in nodes.items()
              for field, p in node["params"].items() if p.get("sourceId") == node_id}
    if fanout != {(loader_id, "controlnet", "model"), (control_id, "controlnet", "model")}:
        raise ValueError("The auxiliary ControlNet has unreviewed consumers or output ports.")
    control = nodes[control_id]["params"]
    if set(control) - {"model_type", "control_image", "controlnet_conditioning_scale", "control_guidance_start",
                       "control_guidance_end", "height", "width", "seed", "route_state_in", "controlnet", "vae"}:
        raise ValueError("The ControlNet action has unreviewed additional inputs.")
    image = control.get("control_image", {})
    source = nodes.get(image.get("sourceId"), {})
    if ((source.get("module"), source.get("action"), image.get("sourceKey")) != ("modules.Image", "Load", "image")
            or _literal(nodes, control_id, "model_type") != "QwenImageModularPipeline"
            or control.get("route_state_in", {}).get("sourceId")
            or control.get("route_state_in", {}).get("value") is not None):
        raise ValueError("Auto needs the reviewed built-in control image and initial ControlNet route.")
    denoise = nodes[denoise_id]["params"]
    if (denoise.get("image_latents", {}).get("sourceId") or denoise.get("image_latents", {}).get("value") is not None
            or any(_literal(nodes, denoise_id, field) not in (None, 1) for field in ("batch_size", "num_images_per_prompt"))):
        raise ValueError("The auxiliary ControlNet storage contract covers only the reviewed single-image control branch.")
    for field in ("width", "height"):
        value = _number(_literal(nodes, control_id, field))
        if value is None or value != _number(_literal(nodes, denoise_id, field)) or value != 768:
            raise ValueError("The auxiliary ControlNet geometry or originating seed differs from its denoising route.")
    def exact_seed(target):
        value = _literal(nodes, target, "seed")
        if type(value) is float and math.isfinite(value) and value.is_integer():
            value = int(value)
        if type(value) is not int or not 0 <= value < 2 ** 64:
            raise ValueError("The reviewed ControlNet seed must be an exact unsigned 64-bit integer.")
        return value
    # Seeds are identities, not approximate resource amounts: converting
    # integer seeds to float would collapse adjacent values above 2**53.
    if exact_seed(control_id) != exact_seed(denoise_id):
        raise ValueError("The ControlNet originating seed differs from its denoising route.")
    scale, start, end = (_number(_literal(nodes, control_id, field)) for field in (
        "controlnet_conditioning_scale", "control_guidance_start", "control_guidance_end"))
    if scale is None or scale > 2 or start is None or end is None or not 0 <= start <= end <= 1:
        raise ValueError("The ControlNet strength or guidance window is outside its reviewed finite range.")
    evidence = _inspect_reviewed_controlnet_artifact()
    storage = evidence["weightStorageBytes"]
    return {"nodeId": node_id, "resourceOwnerKind": "auxiliary_model", "sharedWithModelOwnerId": loader_id,
            "modelType": "QwenImageControlNetModel", "mode": "control_image", "repository": _REVIEWED_QWEN_CONTROLNET["repository"],
            "candidateId": "reviewed-qwen-union-bf16-storage-v1", "proofStatus": "declared_safe",
            "consumers": sorted({loader_id, *members}), "capacityRequirements": {},
            "requirements": {"systemRamBytes": storage, "vramBytes": storage, "diskFreeBytes": 0},
            "workingMemoryPolicy": "runtime_headroom_policy", "artifact": dict(_REVIEWED_QWEN_CONTROLNET),
            "workingDemandEvidence": {"kind": "reviewed_static_storage", **evidence},
            "settings": {"device": device, "dtype": "bfloat16", "offloadMode": "none", "autoOffload": False,
                         "quantizationMode": "none"}}


def _upscaler_owner(nodes, node_id, planned, hardware):
    """Inspect a reviewed decoded-media branch without loading any model."""
    from modiff.controlled_artifacts import portable_upscaler_selection, resolve_upscaler_artifact

    params = nodes[node_id]["params"]
    if set(params) - {"image", "model_id", "downscale", "tile_size", "tile_overlap", "device"}:
        raise ValueError("Auto has no reviewed upscaler bound for these additional inputs; use Custom memory policy.")
    selection = _literal(nodes, node_id, "model_id")
    if not isinstance(selection, dict) or set(selection) - {"source", "value", "revision", "sha256", "byteSize", "license"}:
        raise ValueError("Auto needs the exact reviewed Hub upscaler selector.")
    artifact = portable_upscaler_selection(selection)
    from modiff.video_upscaler_resources import REVIEWED_VIDEO_UPSCALER, video_upscaler_owner
    if artifact == REVIEWED_VIDEO_UPSCALER:
        return video_upscaler_owner(nodes, node_id, planned, hardware, literal=_literal, number=_number,
                                    resolve_artifact=resolve_upscaler_artifact)
    if artifact != _REVIEWED_UPSCALER:
        raise ValueError("This upscaler artifact has no reviewed workflow Auto storage contract; use Custom memory policy.")
    controls = {field: _literal(nodes, node_id, field) for field in ("downscale", "tile_size", "tile_overlap", "device")}
    if (controls["downscale"] != .5 or type(controls["tile_size"]) is not int or controls["tile_size"] != 256
            or type(controls["tile_overlap"]) is not int or controls["tile_overlap"] != 32):
        raise ValueError("Auto covers this upscaler only with tile size 256, overlap 32 and downscale 0.5; use Custom for other settings.")
    device = controls["device"]
    kind = hardware.get("accelerator", {}).get("kind")
    if device != "cpu" and not (kind in {"cuda", "xpu", "mps"} and device in {kind, kind + ":0"}):
        raise ValueError("Auto needs an explicit CPU or the current primary accelerator for the reviewed upscaler.")

    image = params.get("image", {})
    decode_id = image.get("sourceId")
    decode = nodes.get(decode_id, {})
    if (image.get("sourceKey") != "images" or (decode.get("module"), decode.get("action"))
            != ("modules.ModularDiffusers", "DecodeLatents")):
        raise ValueError("Auto can bound this upscaler only from a reviewed native text-to-image DecodeLatents output.")
    latents = decode.get("params", {}).get("latents", {})
    denoise_id = latents.get("sourceId")
    denoise = nodes.get(denoise_id, {})
    from modiff.workflow_task_identity import modular_graph_tasks
    owners = [owner for owner in planned if {decode_id, denoise_id} <= set(owner["consumers"])
              and modular_graph_tasks(nodes, owner["nodeId"], owner["consumers"], owner["modelType"]) == {"text_to_image"}]
    if (latents.get("sourceKey") != "latents" or (denoise.get("module"), denoise.get("action"))
            != ("modules.ModularDiffusers", "Denoise") or len(owners) != 1):
        raise ValueError("The upscaler input needs one accepted native text-to-image model owner.")
    width, height = (_number(_literal(nodes, denoise_id, field)) for field in ("width", "height"))
    if any(value is None or value <= 0 or value > 1024 or value % 64 for value in (width, height)):
        raise ValueError("Auto bounds this upscaler to a single generated image of at most 1024 by 1024, with dimensions divisible by 64.")
    if any(field in decode["params"] and _number(_literal(nodes, decode_id, field)) not in (None, expected)
           for field, expected in (("width", width), ("height", height))):
        raise ValueError("The decoded image dimensions differ from the reviewed upscaler input bound.")
    denoise_params = denoise["params"]
    if any(_literal(nodes, denoise_id, field) not in (None, 1) for field in ("batch_size", "num_images_per_prompt")):
        raise ValueError("Auto has no reviewed upscaler bound for multiple generated images.")
    if denoise_params.get("image_latents", {}).get("sourceId") or denoise_params.get("image_latents", {}).get("value") is not None:
        raise ValueError("Conditioned image geometry needs its own reviewed upscaler bound.")
    embeddings = denoise_params.get("embeddings", {})
    encode_id = embeddings.get("sourceId")
    encode = nodes.get(encode_id, {})
    if (embeddings.get("sourceKey") != "embeddings" or (encode.get("module"), encode.get("action"))
            != ("modules.ModularDiffusers", "EncodePrompt") or encode_id not in owners[0]["consumers"]
            or not isinstance(_literal(nodes, encode_id, "prompt"), str)):
        raise ValueError("The upscaler input needs the reviewed single-prompt text-to-image encoding branch.")
    # Containment, size and SHA validation reuse the normal execution resolver.
    # A complete pin never resolves mutable refs or downloads missing files.
    resolve_upscaler_artifact(selection)
    width, height = int(width), int(height)
    weight_bytes = _REVIEWED_UPSCALER_WEIGHT_BYTES
    # Known float32 input and assembled CPU output storage. Activations, loading
    # transients and conversion copies are unmeasured and covered by the policy
    # floor, not falsely presented as a measured upper bound.
    host_storage = weight_bytes + width * height * 3 * 4 * (1 + 4 ** 2)
    return {"nodeId": node_id, "resourceOwnerKind": "auxiliary_model", "modelType": "SpandrelImageUpscale",
            "mode": "image_upscale", "repository": _REVIEWED_UPSCALER["repository"],
            "candidateId": "reviewed-spandrel-x4-tiled-storage-v1", "proofStatus": "declared_safe",
            "consumers": [], "requirements": {"systemRamBytes": host_storage,
                "vramBytes": 0 if device == "cpu" else weight_bytes, "diskFreeBytes": 0},
            "capacityRequirements": {}, "workingMemoryPolicy": "runtime_headroom_policy",
            "artifact": dict(_REVIEWED_UPSCALER),
            "workingDemandEvidence": {"kind": "reviewed_static_storage", "weightStorageBytes": weight_bytes,
                "inputWidth": width, "inputHeight": height, "scale": 4, "dtype": "float32",
                "inferencePeakMeasured": False},
            "settings": {"device": device, "dtype": "float32", "offloadMode": "none", "autoOffload": False,
                         "quantizationMode": "none", **controls}}


def _image_text_owner(graph, node_id, hardware):
    """Inspect one declared ancillary owner through the normal graph boundary.

    A registered generic node or matching model name alone grants no Auto
    recipe. The exact current ancillary declaration, closure and immutable NF4
    artifact must all join before a reviewed working envelope is consulted.
    No processor/model construction, cache release or installation occurs here.
    """
    from modules import MODULE_MAP
    from modiff.ancillary_execution import validate_execution_purpose
    from modiff.transformers_image_text_resources import (
        image_text_nf4_policy, inspect_image_text_nf4_storage,
        reviewed_image_text_auto_envelope, validate_image_text_t2i_request,
    )
    selected = validate_execution_purpose(graph, MODULE_MAP)
    if selected is None or selected['kind'] != 'explicit_preview':
        raise ValueError('Image/text Auto requires one exact declared Preview closure; a generic loader alone grants no resource recipe.')
    binding = selected['bindings'][0]
    if binding['roleNodes']['provider'] != node_id:
        raise ValueError('Image/text Auto provider differs from the selected declaration.')
    nodes = graph['nodes']
    values = {key: _literal(nodes, node_id, key) for key in
              ('model_id', 'revision', 'dtype', 'device', 'quantization_mode')}
    if values['quantization_mode'] != 'bnb_4bit':
        raise ValueError('Image/text Auto has no complete working envelope for the selected quantization mode.')
    recipe = image_text_nf4_policy(values['model_id'], values['revision'], values['dtype'], values['device'])
    if hardware.get('accelerator', {}).get('kind') != 'cuda':
        raise ValueError('The declared image/text NF4 Auto recipe requires the current primary NVIDIA CUDA accelerator.')
    proposal = binding['roleNodes']['proposal']
    inputs = {key: _literal(nodes, proposal, key) for key in
              ('max_input_tokens', 'max_image_pixels', 'enhancement_max_new_tokens')}
    image = nodes[proposal]['params'].get('images', {})
    references = 0
    if image.get('sourceId'):
        files = _literal(nodes, image['sourceId'], 'file')
        references = len(files) if type(files) is list else 1
    request_values = {key: _literal(nodes, proposal, key) for key in
        ('operation', 'do_sample', 'num_beams', 'repetition_penalty', 'use_chat_template',
         'min_new_tokens', 'enhancement_max_new_tokens', 'layout_conditioning', 'video')
        if key in nodes[proposal]['params']}
    literal_images = image.get('value')
    request_values['images'] = literal_images
    validate_image_text_t2i_request(request_values, references=references)
    # Inspect only the exact T2I structure before immutable metadata/header I/O.
    # Actual native runtime and per-run configuration guards remain mandatory
    # at Load/generate; these storage estimates grant no live qualification.
    bounds = dict(input_tokens=inputs['max_input_tokens'], image_pixels=inputs['max_image_pixels'],
                  references=references, new_tokens=inputs['enhancement_max_new_tokens'])
    reviewed_image_text_auto_envelope(None, **bounds)
    observation = inspect_image_text_nf4_storage(values['model_id'], values['revision'])
    envelope = reviewed_image_text_auto_envelope(observation, **bounds)
    return {'nodeId': node_id, 'resourceOwnerKind': 'auxiliary_model', 'modelType': 'ImageTextToText',
        'mode': 'image_text_to_text', 'repository': values['model_id']['value'],
        'candidateId': 'reviewed-image-text-nf4-bfloat16-envelope-v1', 'proofStatus': 'declared_safe',
        'consumers': [proposal], 'capacityRequirements': {},
        'requirements': dict(envelope['requirements']),
        'parameterResidencyRequirements': dict(envelope['parameterResidencyRequirements']),
        'parameterLoadingRequirements': dict(envelope['parameterLoadingRequirements']),
        'workingMemoryPolicy': 'runtime_headroom_policy',
        'artifact': observation['artifact'],
        'workingDemandEvidence': {'kind': 'reviewed_bounded_image_text_storage',
            'configSha256': observation['configSha256'],
            'weightHeaderSha256': observation['weightHeaderSha256'],
            'bounds': envelope['bounds'], 'quantization': recipe,
            'inferencePeakMeasured': envelope['inferencePeakMeasured'],
            **({'recipeId': envelope['recipeId'], 'budgetBounds': envelope['budgetBounds'],
                'cpuPreparationRequirements': envelope['cpuPreparationRequirements']}
               if envelope.get('recipeId') else {})},
        'settings': {'device': values['device'], 'dtype': values['dtype'], 'offloadMode': 'none',
            'autoOffload': False, 'quantizationMode': values['quantization_mode']}}


def _build_workflow_auto_plan(
    graph: dict, *, runtime_fingerprint: dict, local_models: list | None, data_dir: str,
    plan_recipe: Callable = build_auto_resource_plan, hardware: dict | None = None,
    cache_snapshot: dict | None = None,
    _placement_choices: dict | None = None, _placement_state: dict | None = None,
    _placement_verified_files: set | None = None,
) -> dict:
    material = graph_material(graph)
    nodes = material["nodes"]
    graph_hash = workflow_graph_hash(graph)
    hardware = hardware if hardware is not None else _hardware_snapshot(runtime_fingerprint, data_dir)
    issues: list[str] = []
    loaders: dict[str, Any] = {}
    data_nodes: set[str] = set()
    unresolved_extensions: set[str] = set()
    custom_nodes: set[str] = set()
    preparation_nodes: set[str] = set()
    auxiliary_owners: set[str] = set()
    deferred_fields: list[dict] = []
    for node_id, node in nodes.items():
        if node['module'].startswith('custom.'):
            from modiff.custom_extensions import ExtensionStore
            try:
                extension = ExtensionStore().require_enabled(node['module'].removeprefix('custom.'))
                if extension['preview']['kind'] == 'modular' and node['action'] == 'LoadModels':
                    raise ValueError('loading additional custom block models requires Custom memory policy; this supplier is not Auto-qualified.')
                if extension['runtimeRole'] == 'manual':
                    raise ValueError('this custom source declares manual resource management; use Expert or review its data/connected-components contract.')
                custom_nodes.add(node_id)
                if extension['runtimeRole'] == 'data':
                    data_nodes.add(node_id)
            except (ValueError, OSError, SyntaxError) as error:
                unresolved_extensions.add(node_id)
                issues.append(f'{node_id}: {error}')
            continue
        if (node["module"], node["action"]) in _DATA_ACTIONS:
            data_nodes.add(node_id)
            continue
        if (node["module"], node["action"]) in {("modules.Spandrel", "Upscaler"),
                                                 ("modules.ModularDiffusers", "AutoModelLoader"),
                                                 ("modules.HuggingFaceTransformers", "LoadImageTextToTextModel")}:
            # These concrete nodes own separate weights. Their exact auxiliary
            # contracts must not borrow unrelated pipeline/Expert profiles.
            auxiliary_owners.add(node_id)
            loaders[node_id] = None
            continue
        values = _values(nodes, node_id)
        try:
            for field in ("model_type", "pipeline_class", "execution_profile_id", "repo_id", "model_id"):
                if node["params"].get(field, {}).get("sourceId"):
                    values[field] = _literal(nodes, node_id, field)
        except DeferredResourceValue as error:
            preparation_nodes.update(error.node_ids)
            deferred_fields.append(error.target)
            loaders[node_id] = None
            continue
        except (ValueError, TypeError) as error:
            issues.append(f"{node_id}: {error}")
            continue
        profiles, reason = resolve_execution_profiles_for_loader(node["module"], node["action"], values)
        if len(profiles) == 1 and reason is None:
            try:
                values = _effective_loader_variant_values(nodes, node_id, values, profiles[0])
                profiles, reason = resolve_execution_profiles_for_loader(node["module"], node["action"], values)
            except DeferredResourceValue as error:
                preparation_nodes.update(error.node_ids)
                deferred_fields.append(error.target)
                loaders[node_id] = None
                continue
            except (ValueError, TypeError) as error:
                issues.append(f"{node_id}: {error}")
                continue
        if profiles and all(profile.execution_path.startswith("builtin-") for profile in profiles):
            data_nodes.add(node_id)
            continue  # Reviewed deterministic operations do not own model weights.
        if profiles:
            if reason or len(profiles) != 1:
                issues.append(f"{node_id}: the loader's exact execution profile is unresolved ({reason or 'ambiguous profile'}).")
            else:
                loaders[node_id] = profiles[0]
        elif re.search(r"load.*(?:model|pipeline|encoder)|modelsloader|automodelloader", node["action"], re.I):
            issues.append(f"{node_id}: no reviewed resource recipe exists for this model loader.")
        elif (node["module"] not in _DATA_MODULES and not node["module"].startswith("modules.Diffusers")
                and node["module"] != "modules.ModularDiffusers"
                and (node['module'], node['action']) != ('modules.HuggingFaceTransformers', 'GenerateImageVideoText')):
            issues.append(f"{node_id}: {node['module']}.{node['action']} has no workflow Auto resource contract.")

    owned = set(loaders)
    text_encoder_quantization = {}
    from modiff.flux3_auto_resource import PUBLIC_PROFILES, NF4_RECIPE_ID, LINUX_RECIPE_IDS, nf4_loading_requirements, linux_parameter_residency, linux_shared_hardware, linux_lora_controls
    linux_flux3 = linux_shared_hardware(hardware)
    if linux_flux3 and any(getattr(profile, 'id', None) in PUBLIC_PROFILES for profile in loaders.values()) and len(loaders) != 1:
        issues.append('FLUX.3 Auto on Linux supports a single primary model. Additional models require a separate reviewed recipe.')
    for loader_id, profile in loaders.items():
        if getattr(profile, 'id', None) not in PUBLIC_PROFILES:
            continue
        try:
            from modiff.flux3_text_encoder_quantization import inspect_text_encoder_nf4
            selected = inspect_text_encoder_nf4(nodes, loader_id)
            if selected is not None:
                text_encoder_quantization[loader_id] = selected
                owned.add(selected['producerId'])
        except (ValueError, TypeError) as error:
            issues.append(f'{loader_id}: {error}')
    for loader_id in loaders:
        owned.update(_consumers(nodes, loader_id, set(loaders)))
    for node_id, node in nodes.items():
        if node_id not in owned | data_nodes | unresolved_extensions and node["module"] not in _DATA_MODULES and node["action"] != "Lora":
            issues.append(f"{node_id}: this resource operation has no connected, reviewed model owner.")
    planned: list[dict] = []
    recipe_cache: dict[str, dict] = {}
    patches: list[dict] = []
    total = {"systemRamBytes": 0, "vramBytes": 0, "diskFreeBytes": 0}
    capacity_requirements = {"systemRamBytes": 0, "vramBytes": 0}
    for loader_id, profile in loaders.items():
        if profile is None:
            continue
        values = _values(nodes, loader_id)
        consumers = _consumers(nodes, loader_id, set(loaders))
        try:
            from modiff.flux3_auto_resource import PUBLIC_PROFILES
            if getattr(profile, 'id', None) in PUBLIC_PROFILES:
                for field in ('quant_config', 'unet', 'vae', 'controlnet', 'lora_list'):
                    param = nodes[loader_id]['params'].get(field) or {}
                    if field == 'lora_list' and linux_flux3:
                        linux_lora_controls(nodes, loader_id, profile.id, _literal)
                        continue
                    if field == 'quant_config' and loader_id in text_encoder_quantization:
                        continue
                    if param.get('sourceId') or param.get('value') not in (None, []):
                        raise ValueError('This FLUX.3 Auto recipe does not support the selected extra quantization, component override or LoRA.')
                for field in ('weight_format', 'weight_loading_mode'):
                    if field in nodes[loader_id]['params']:
                        try:
                            _literal(nodes, loader_id, field)
                        except DeferredResourceValue as error:
                            raise ValueError('Auto must be able to check the FLUX.3 weight format and loading mode before submission.') from error
            for field in ("repo_id", "model_id", "model_type", "pipeline_class", "execution_profile_id", "revision", *_SETTINGS):
                if field in nodes[loader_id]["params"]:
                    values[field] = _literal(nodes, loader_id, field)
            values = _effective_loader_variant_values(nodes, loader_id, values, profile)
            native_runtime_controls = inspect_native_runtime_controls(nodes, loader_id, _literal)
            values.update(native_runtime_controls)
            recipe_controls, recipe_bindings = inspect_execution_recipe_controls(nodes, loader_id, _literal)
            values.update(recipe_controls)
            modes = {str(_literal(nodes, id, "mode")) for id in [loader_id, *consumers] if _literal(nodes, id, "mode")}
            if not modes:
                workflow = values.get("workflow_id")
                modes = {item["studioMode"] for item in REVIEWED_CLUSTER_EXECUTION_CANDIDATES if item["pipelineClass"] == profile.model_type and item["workflowId"] == workflow and item["studioMode"] in profile.modes}
                if modes == {"edit_image", "multi_image_reference_edit"}:
                    modes = {"multi_image_reference_edit"}
            if not modes and profile.execution_path == "modular-diffusers":
                from modiff.workflow_task_identity import modular_graph_tasks

                modes = modular_graph_tasks(nodes, loader_id, consumers, profile.model_type)
                if modes == {"edit_image", "multi_image_reference_edit"}:
                    # These reviewed tasks share the same image-conditioned route.
                    # Prefer the conservative multi-reference mode when declared;
                    # explicit, conflicting mode literals must remain ambiguous.
                    modes = {"multi_image_reference_edit" if "multi_image_reference_edit" in profile.modes else "edit_image"}
                if len(modes) == 1 and not modes.issubset(profile.modes):
                    from modiff.modular_workflow_contracts import PINNED_MODULAR_WORKFLOW_TRUTH

                    # Operation tasks and historical resource modes can name the
                    # same reviewed upstream workflow differently. Use its existing
                    # mapping rather than a frontend/model-specific alias table.
                    truth = PINNED_MODULAR_WORKFLOW_TRUTH.get(profile.model_type)
                    route = truth.mode(next(iter(modes))) if truth else None
                    if route:
                        aliases = {item["studioMode"] for item in REVIEWED_CLUSTER_EXECUTION_CANDIDATES
                                   if item["pipelineClass"] == profile.model_type
                                   and item["workflowId"] == (route.upstream_workflow or "default")
                                   and item["studioMode"] in profile.modes}
                        modes = aliases or modes
            mode = next(iter(modes)) if len(modes) == 1 else profile.modes[0] if not modes and len(profile.modes) == 1 else None
            if mode not in profile.modes:
                raise ValueError("The model's task is ambiguous; select an explicit mode on its loader or consumer.")
            if profile.model_type == 'StableDiffusionXLModularPipeline':
                problem = _sdxl_auxiliary_inputs(nodes, loader_id, consumers, profile.model_type, mode)
                if problem:
                    issues.append(f'{loader_id}: {problem}')
            from modiff.flux3_auto_resource import PUBLIC_PROFILES
            if profile.id in PUBLIC_PROFILES:
                from modiff.workflow_task_identity import modular_graph_tasks
                if modular_graph_tasks(nodes, loader_id, consumers, profile.model_type) != {mode}:
                    raise ValueError('The bounded FLUX 3 Auto recipe requires its exact unambiguous T2I or reference-edit graph.')
            repo = _repository(values.get("repo_id") or values.get("model_id"))
            if not repo:
                raise ValueError("Auto requires an exact installed Hub model repository.")
            form = {"modelType": profile.model_type, "modelRepo": repo, "mode": mode, "resourceMode": "auto",
                    "executionProfileId": profile.id,
                    "device": values.get("device", "cpu"), "dtype": values.get("dtype", "float32"),
                    "offloadMode": values.get("offload_mode", "none"), "autoOffload": values.get("auto_offload", False),
                    "quantizationMode": values.get("quantization_mode", "none")}
            if loader_id in text_encoder_quantization:
                form['textEncoderQuantization'] = deepcopy(text_encoder_quantization[loader_id])
            if 'weight_format' in nodes[loader_id]['params']:
                values['weight_format'] = _literal(nodes, loader_id, 'weight_format')
                form['weightFormat'] = values['weight_format']
            if values.get('revision'):
                form['revision'] = values['revision']
            if "weight_loading_mode" in nodes[loader_id]["params"]:
                form["weight_loading_mode"] = normalize_weight_loading_mode(values["weight_loading_mode"])
                form["workflowId"] = values.get("workflow_id")
            device = str(form["device"])
            kind = hardware.get("accelerator", {}).get("kind")
            if device != "cpu" and kind and (device.split(":", 1)[0] != kind or (":" in device and device.rsplit(":", 1)[1] != "0")):
                raise ValueError("This device differs from the accelerator covered by the resource snapshot.")
            _validate_direct_image_stage_workload(nodes, loader_id, profile, mode, values, consumers)
            for id in [loader_id, *consumers]:
                for field, target, raw in _workload_values(nodes, id):
                    if raw is None:
                        continue
                    value = _number(raw)
                    if value is None:
                        raise ValueError(f"{id}.{field} is not a finite resource value.")
                    form[target] = max(form.get(target, 0), value)
            from modiff.flux3_auto_resource import PUBLIC_PROFILES
            if profile.id in PUBLIC_PROFILES:
                guiders = [key for key in consumers if (nodes[key]['module'], nodes[key]['action']) == ('modules.ModularDiffusers', 'Guider')]
                if profile.id.startswith('flux3-klein-base:'):
                    if len(guiders) != 1:
                        raise ValueError('Base Auto requires its exact classifier-free guidance owner.')
                    guider = guiders[0]
                    for field, expected in {'guider': 'ClassifierFreeGuidance', 'enabled': True,
                                           'use_original_formulation': False, 'start': 0.0, 'stop': 1.0}.items():
                        actual = _literal(nodes, guider, field) if field in nodes[guider]['params'] else expected
                        if actual != expected or isinstance(expected, bool) and type(actual) is not bool:
                            raise ValueError('Base Auto requires the unchanged reviewed classifier-free guidance policy.')
                    form['guidanceScale'] = _literal(nodes, guider, 'guidance_scale')
                    form['guidanceRescale'] = (_literal(nodes, guider, 'guidance_rescale')
                                              if 'guidance_rescale' in nodes[guider]['params'] else 0.0)
                elif guiders:
                    raise ValueError('Distilled Auto does not substitute an additional guidance policy.')
            if profile.id in PUBLIC_PROFILES and mode == 'edit_image':
                from modiff.workflow_auto_values import inspect_reference_image_workload
                encoders = [key for key in consumers if (nodes[key]['module'], nodes[key]['action']) == ('modules.ModularDiffusers', 'ImageEncode')]
                if len(encoders) != 1:
                    raise ValueError('The bounded edit recipe requires one exact reference encoder.')
                encoder = encoders[0]
                witness = inspect_reference_image_workload(nodes, encoder)
                captured = _RESOLVED_FIELDS.get()
                if captured is not None:
                    captured.setdefault(encoder, {})['image'] = witness
                form['referenceWorkload'] = [{key: row[key] for key in ('sourceSize', 'processedSize')}
                                             for row in witness['references']]
            form_key = json.dumps(form, sort_keys=True)
            if form_key not in recipe_cache:
                recipe_cache[form_key] = plan_recipe({"form": form}, runtime_fingerprint=runtime_fingerprint, local_models=local_models, data_dir=data_dir)
            plan = recipe_cache[form_key]
            candidates = [candidate for candidate in plan.get("candidates", []) if isinstance(candidate, dict)
                          and candidate.get("canAutoRun") is True and candidate.get("proof", {}).get("status") in READY_PROOF_STATUSES
                          and candidate.get("modelRepo") == repo and candidate.get("modelType") == profile.model_type
                          and candidate.get("mode") == mode and candidate.get("loaderModule") == profile.loader_module
                          and candidate.get("executionProfileId") == profile.id
                          and candidate.get("loaderAction") == profile.loader_action and candidate.get("executionPath") == profile.execution_path
                          and candidate.get("dtype") == form["dtype"] and candidate.get("quantizationMode", "none") == form["quantizationMode"]]
            candidates = [candidate for candidate in candidates
                          if candidate.get('weightFormat', 'native') == form.get('weightFormat', 'native')]
            candidates = [candidate for candidate in candidates
                          if candidate.get('textEncoderQuantization') == form.get('textEncoderQuantization')]
            revision = values.get("revision")
            if revision:
                candidates = [candidate for candidate in candidates if (candidate.get("artifactResolution", {}).get("resolved", {}).get("revision") or candidate.get("artifactRevision")) == revision]
            candidates = [candidate for candidate in candidates if _candidate_covers_workload(candidate, form)]
            candidates = [candidate for candidate in candidates if not candidate.get("placementAlternativeOf")
                          or native_cpu_parameter_residency(
                              candidate.get("parameterStorageLowerBound"), execution_path=profile.execution_path,
                              offload_mode=candidate.get("offloadMode", "none"), device=form["device"], dtype=form["dtype"],
                          )]
            candidates = _native_weight_loading_candidates(
                candidates, node=nodes[loader_id], profile=profile, repository=repo,
                mode=mode, form=form, hardware=hardware,
            )
            from modiff.workflow_auto_values import filter_adapter_authoring_candidates
            candidates = filter_adapter_authoring_candidates(
                candidates, nodes=nodes, loader_id=loader_id, consumers=consumers,
                profile=profile, mode=mode, repository=repo, literal=_literal,
                recipe_controls=recipe_controls, candidate_fields=_SETTINGS,
            )
            # Exclude the unsafe reload before comparing the saved preference.
            # A valid CPU placement may still fit the complete workflow.
            if (hardware.get('platform') == 'windows' and profile.model_type == 'StableDiffusionXLModularPipeline'
                    and mode.startswith('ip_adapter_') and not device.startswith('cpu')
                    and any(item.get('offloadMode') == 'group_disk' for item in candidates)):
                candidates = [item for item in candidates if item.get('offloadMode') != 'group_disk']
                if not candidates:
                    raise ValueError('SDXL IP-Adapter disk offload on Windows can fail while reloading UNet '
                                     'weights. Free memory for model CPU offload and retry.')
            if (profile.model_type == 'StableDiffusionXLModularPipeline'
                    and nodes[loader_id]['params'].get('controlnet', {}).get('sourceId')):
                # Both owners must share the same global policy. Only choose
                # among candidates already admitted for the exact base model.
                candidates = [item for item in candidates if item.get('offloadMode') == 'model_cpu'
                              and item.get('autoOffload') is True]
                if not candidates:
                    raise ValueError('SDXL ControlNet Auto requires an admitted model CPU offload recipe.')
            candidates.sort(key=lambda candidate: (
                candidate.get("offloadMode") != form["offloadMode"],
                candidate.get("weight_loading_mode", "cpu") != form.get("weight_loading_mode", "cpu"),
            ))
            if not candidates:
                if form.get("weight_loading_mode") == SSD_STREAM:
                    raise ValueError("The exact checkpoint or workload has no reviewed SSD-streaming recipe. "
                                     "Choose another weight-loading mode or restore supported settings.")
                batch_reason = (
                    f"No accepted recipe covers batchSize={form['batchSize']:g}. "
                    "Use a covered batch size or select Expert."
                    if form.get("batchSize", 1) > 1 else None
                )
                reason = plan.get("blockingReason") or batch_reason or (
                    "No accepted recipe preserves this graph's model, precision and requested workload. "
                    f"Requested {repo}, {form['dtype']}, {form['quantizationMode']} quantization, "
                    f"{form.get('width', 'default')}x{form.get('height', 'default')}, "
                    f"{form.get('steps', 'default')} steps. "
                    "Installed model files do not establish Auto resource qualification. "
                    "Review the model's resource recipes or select Custom memory to keep your settings."
                )
                raise ValueError(reason)
            choice = (_placement_choices or {}).get(loader_id)
            candidate = next((item for item in candidates if item["id"] == choice), None) if choice else candidates[0]
            if candidate is None:
                raise ValueError("The internal placement choice is no longer an accepted exact recipe.")
            if _placement_state is not None:
                family = candidate.get("placementAlternativeOf") or candidate["id"]
                alternatives = [item["id"] for item in candidates
                                if (item.get("placementAlternativeOf") or item["id"]) == family]
                if len(alternatives) > 1:
                    _placement_state.setdefault("options", {})[loader_id] = alternatives
            envelope = candidate.get("requirements", {})
            if (values.get("attention_backend") == "_native_math"
                    and envelope.get("memorySemantics") == "machine_capacity"
                    and not isinstance(candidate.get("workingMemoryRequirements") or envelope.get("workingMemoryRequirements"), dict)):
                raise ValueError(
                    "Forced math attention has no declared working-memory budget for this Auto recipe. "
                    "Select automatic attention or Custom memory to preserve the original policy. "
                    "A machine-capacity tier does not cover the math attention working set."
                )
            declared = select_memory_requirement(envelope, candidate.get("offloadMode"))
            if not isinstance(declared, dict) or any(_number(declared.get(key)) is None for key in capacity_requirements):
                raise ValueError("The accepted recipe has no complete memory requirement contract.")
            capacity = {}
            working_policy = "explicit_working_demand"
            if envelope.get("memorySemantics") == "machine_capacity":
                capacity = {**declared, **{key: int(_number(declared[key])) for key in capacity_requirements}}
                for key in capacity_requirements:
                    capacity_requirements[key] = max(capacity_requirements[key], capacity[key])
                issues.extend(f"{loader_id}: {missing}" for missing in _requirements_missing_for_dict(
                    hardware, declared, offload_mode=candidate.get("offloadMode", "none")))
                working = candidate.get("workingMemoryRequirements")
                if working is None:
                    working = envelope.get("workingMemoryRequirements")
                if working is None:
                    requirements = {key: 0 for key in capacity_requirements}
                    working_policy = "runtime_headroom_policy"
                else:
                    requirements = select_memory_requirement(working, candidate.get("offloadMode"))
                    if not isinstance(requirements, dict) or any(_number(requirements.get(key)) is None for key in capacity_requirements):
                        raise ValueError("The explicit working-memory demand is incomplete or invalid.")
                    requirements = {key: int(_number(requirements[key])) for key in capacity_requirements}
                # Disk remains a free-space demand, never a machine-memory tier.
                requirements["diskFreeBytes"] = int(_number(declared.get("diskFreeBytes")) or 0)
            else:
                # Historical flat contracts and explicit extension/test budgets
                # keep their strict additive working-demand meaning.
                requirements = declared
            native_image = _declared_image_owner(profile, repo, mode)
            parameter_residency = native_cpu_parameter_residency(
                candidate.get("parameterStorageLowerBound"), execution_path=profile.execution_path,
                offload_mode=candidate.get("offloadMode", "none"), device=form["device"], dtype=form["dtype"],
            ) if (candidate.get('quantizationMode', 'none') == 'none'
                  and candidate.get('loadedQuantization', 'none') == 'none'
                  and native_image and candidate.get("weight_loading_mode") != SSD_STREAM) else {}
            parameter_phase = native_cpu_parameter_phase(
                offload_mode=candidate.get("offloadMode", "none"), device=form["device"],
            ) if parameter_residency else None
            if parameter_residency:
                if (_placement_state is not None and native_primary_cuda_parameter_owner(
                    candidate.get('parameterStorageLowerBound'), execution_path=profile.execution_path,
                    device=form['device'], dtype=form['dtype'], hardware=hardware,
                )):
                    _placement_state.setdefault('cudaParameterOwnerIds', []).append(loader_id)
                parameter_residency = {**parameter_residency, **native_gpu_parameter_residency(
                    candidate.get('parameterStorageLowerBound'), execution_path=profile.execution_path,
                    offload_mode=candidate.get('offloadMode', 'none'), device=form['device'],
                    dtype=form['dtype'], hardware=hardware,
                )}
                if candidate.get('boundedWeightFormatRecipe') in LINUX_RECIPE_IDS:
                    parameter_residency.update(linux_parameter_residency(
                        candidate.get('parameterStorageLowerBound'), execution_path=profile.execution_path,
                        offload_mode=candidate.get('offloadMode'), device=form['device'],
                        dtype=form['dtype'], hardware=hardware))
                dequantization = candidate.get('parameterDequantizationRequirements')
                if candidate.get('weightFormat') in {'fp8r', 'nvfp4'}:
                    if (type(dequantization) is not dict or dequantization.get('proofScope') != f"largest_{candidate['weightFormat']}_linear_dequantization_only"
                            or type(dequantization.get('vramBytes')) is not int or not 0 < dequantization['vramBytes'] <= 2**63
                            or not parameter_residency.get('vramBytes')):
                        raise ValueError('The FP8r recipe has no exact per-layer dequantization reserve.')
                    parameter_residency['vramBytes'] += dequantization['vramBytes']
            native_loras = nodes[loader_id].get('params', {}).get('lora_list', {})
            has_native_loras = bool(native_loras.get('sourceId')) or native_loras.get('value') not in (None, [])
            if (profile.execution_path == 'modular-diffusers' and native_image
                    and candidate.get('offloadMode') == 'group_disk' and not device.startswith('cpu')
                    and has_native_loras):
                parameter_residency = native_disk_lora_loading_floor(
                    candidate.get('parameterStorageLowerBound'), targets=getattr(profile, 'lora_loadable_components', ()),
                    dtype=form['dtype'],
                ) if candidate.get('quantizationMode', 'none') == 'none' and candidate.get('loadedQuantization', 'none') == 'none' else {}
                if not parameter_residency:
                    raise ValueError('Native image disk LoRA needs reviewed loading targets and complete unquantized target parameter headers; select Custom memory for unknown storage.')
                parameter_phase = 'cpu_loading'
            from modiff.modular_runtime_policy import requires_resident_upcast_vae
            if (requires_resident_upcast_vae(profile.model_type)
                    and candidate.get('offloadMode') in {'group_cpu', 'group_disk'}
                    and not device.startswith('cpu')):
                # A validated native lower bound reports bytes at the requested
                # dtype. The VAE stays resident even when other components stream.
                if not parameter_residency or 'vae' not in candidate['parameterStorageLowerBound']['components']:
                    raise ValueError('Grouped SDXL requires verified VAE parameter storage for its FP32 forward pass.')
                vae_bytes = candidate['parameterStorageLowerBound']['components']['vae']
                parameter_residency['vramBytes'] = max(
                    parameter_residency['vramBytes'], vae_bytes * (1 if form['dtype'] == 'float32' else 2),
                )
            conversion_additional = gpu_loading_additional = 0
            conversion = {}
            if parameter_residency:
                conversion_args = {
                    'lower_bound': candidate.get('parameterStorageLowerBound'),
                    'dtype': form['dtype'], 'device': form['device'],
                    'parallel_loading': diffusers_parallel_loading_enabled(),
                }
                if candidate.get('boundedWeightFormatRecipe') == NF4_RECIPE_ID:
                    phases = nf4_loading_requirements(candidate)
                    conversion = {'systemRamBytes': phases['systemRamBytes'], 'vramBytes': 0}
                elif has_native_loras and candidate.get('offloadMode') == 'group_disk' and not device.startswith('cpu'):
                    conversion = native_disk_lora_conversion_reserve(
                        candidate.get('parameterConversionReserve'),
                        targets=getattr(profile, 'lora_loadable_components', ()), **conversion_args,
                    )
                else:
                    conversion = native_parameter_conversion_reserve(
                        candidate.get('parameterConversionReserve'), execution_path=profile.execution_path,
                        offload_mode=candidate.get('offloadMode', 'none'),
                        weight_loading_mode=candidate.get('weight_loading_mode', 'cpu'), **conversion_args,
                    )
                if not conversion:
                    raise ValueError('Native image loading needs complete source and converted-weight headers; select Custom memory for unknown loading storage.')
                if parameter_phase == 'cpu_loading':
                    parameter_residency = {**parameter_residency, 'systemRamBytes': max(
                        parameter_residency['systemRamBytes'], conversion['systemRamBytes'],
                    )}
                else:
                    # Retained CPU weights and transient conversion overlap are
                    # different allocations. Only a complete warm loader can
                    # waive the latter; actual storage credit stays bounded.
                    conversion_additional = max(0, conversion['systemRamBytes'] - max(
                        parameter_residency['systemRamBytes'], int(_number(requirements.get('systemRamBytes')) or 0),
                    ))
            gpu_loading = {}
            if candidate.get('boundedWeightFormatRecipe') == NF4_RECIPE_ID:
                gpu_loading = {'vramBytes': nf4_loading_requirements(candidate)['vramBytes']}
                gpu_loading_additional = max(0, gpu_loading['vramBytes'] - max(
                    parameter_residency.get('vramBytes', 0), int(_number(requirements.get('vramBytes')) or 0)))
            elif candidate.get('weight_loading_mode') == 'cuda':
                gpu_loading = {'vramBytes': candidate['parameterStorageLowerBound']['largestComponentBytes']}
                gpu_loading_additional = max(0, gpu_loading['vramBytes'] - int(_number(requirements.get('vramBytes')) or 0))
            loading_additional = (max(0, parameter_residency['systemRamBytes']
                                      - int(_number(requirements.get('systemRamBytes')) or 0))
                                  if parameter_phase == 'cpu_loading' else 0)
            if parameter_residency:
                requirements = {**requirements, **{
                    key: max(int(_number(requirements.get(key)) or 0), amount)
                    for key, amount in parameter_residency.items()
                }}
            if conversion:
                requirements = {**requirements, 'systemRamBytes': max(
                    requirements['systemRamBytes'], conversion['systemRamBytes'],
                )}
            from modiff.direct_video_auto_resource import shared_video_storage
            video_storage = shared_video_storage(candidate, form, hardware)
            if video_storage:
                parameter_residency = {'systemRamBytes': video_storage['systemRamBytes'], 'vramBytes': 0}
                parameter_phase = 'cpu_resident'
                conversion = {'systemRamBytes': video_storage['coldSystemRamBytes'], 'vramBytes': 0}
                conversion_additional = conversion['systemRamBytes'] - parameter_residency['systemRamBytes']
                requirements = {**requirements, 'systemRamBytes': max(
                    requirements['systemRamBytes'], conversion['systemRamBytes'])}
            if gpu_loading:
                requirements = {**requirements, 'vramBytes': max(requirements['vramBytes'], gpu_loading['vramBytes'])}
            working_additional = {}
            if candidate.get('boundedWeightFormatRecipe') in LINUX_RECIPE_IDS:
                working_additional = candidate.get('workingMemoryAdditionalRequirements')
                if (type(working_additional) is not dict
                        or working_additional.get('proofScope') != 'flux3_linux_source_working_reserve_v1'
                        or any(type(working_additional.get(key)) is not int or not 0 < working_additional[key] <= 2**63
                               for key in ('systemRamBytes', 'vramBytes'))):
                    raise ValueError('Linux FLUX.3 requires its exact source-derived working reservations.')
                requirements = {**requirements, **{key: int(requirements[key]) + working_additional[key]
                    for key in ('systemRamBytes', 'vramBytes')}}
            parameter_disk = {}
            disk_additional = 0
            if parameter_residency and candidate.get("offloadMode") == "group_disk" and not device.startswith("cpu"):
                parameter_disk = {"diskFreeBytes": candidate["parameterStorageLowerBound"]["totalBytes"]}
                disk_additional = max(0, parameter_disk["diskFreeBytes"] - int(_number(requirements.get("diskFreeBytes")) or 0))
                requirements = {**requirements, "diskFreeBytes": max(
                    int(_number(requirements.get("diskFreeBytes")) or 0), parameter_disk["diskFreeBytes"],
                )}
            for key in total:
                total[key] += int(_number(requirements.get(key)) or 0)
            settings = {"offloadMode": candidate.get("offloadMode", "none"), "autoOffload": candidate.get("autoOffload", False)}
            if 'weight_loading_mode' in nodes[loader_id]['params']:
                settings['weight_loading_mode'] = candidate.get('weight_loading_mode', 'cpu')
            if recipe_controls and values['offload_mode'] != settings['offloadMode']:
                recipe_id, recipe_field = recipe_bindings['offload_mode']
                if nodes[recipe_id]['params'].get(recipe_field, {}).get('sourceId'):
                    raise ValueError(f"Connected {recipe_id}.{recipe_field} must select the planned value {settings['offloadMode']}.")
                if recipe_field not in nodes[recipe_id]['params']:
                    raise ValueError('Auto needs an existing offload control on the connected execution recipe.')
                patches.append({"nodeId": recipe_id, "field": recipe_field, "value": settings['offloadMode']})
            for field, key in _SETTINGS.items():
                if key in settings and field in nodes[loader_id]["params"] and (
                    values.get(field) != settings[key] or recipe_controls and field in {'offload_mode', 'auto_offload'}
                    and nodes[loader_id]['params'][field].get('value') != settings[key]
                ):
                    if nodes[loader_id]["params"][field].get("sourceId"):
                        raise ValueError(f"Connected {field} must select the planned value {settings[key]}.")
                    patches.append({"nodeId": loader_id, "field": field, "value": settings[key]})
            cache = {}
            if candidate.get("weight_loading_mode") == SSD_STREAM:
                cache["ssdRamCacheBytes"] = streaming_cache_limit(candidate.get("streamedTransformerBytes"))
            planned.append({"nodeId": loader_id, "modelType": profile.model_type, "mode": mode, "repository": repo,
                            "candidateId": candidate["id"], "proofStatus": candidate["proof"]["status"],
                            "consumers": consumers, "requirements": requirements, **cache,
                            "capacityRequirements": capacity, "workingMemoryPolicy": working_policy,
                            **({"parameterResidencyRequirements": parameter_residency,
                                "parameterResidencyPhase": parameter_phase} if parameter_residency else {}),
                            **({"parameterLoadingAdditionalBytes": loading_additional}
                               if parameter_phase == 'cpu_loading' else {}),
                            **({'parameterConversionRequirements': conversion,
                                'parameterConversionAdditionalBytes': conversion_additional} if conversion else {}),
                            **({'workingMemoryAdditionalRequirements': working_additional} if working_additional else {}),
                            **({'parameterLoadingRequirements': gpu_loading,
                                'parameterGpuLoadingAdditionalBytes': gpu_loading_additional} if gpu_loading else {}),
                            **({"parameterDiskRequirements": parameter_disk,
                                "parameterDiskAdditionalBytes": disk_additional} if parameter_disk else {}),
                            "settings": {**form, **native_runtime_controls, **settings,
                                         **({"attention_backend": recipe_controls["attention_backend"]}
                                            if "attention_backend" in recipe_controls else {})}})
        except DeferredResourceValue as error:
            preparation_nodes.update(error.node_ids)
            deferred_fields.append(error.target)
        except (ValueError, TypeError) as error:
            issues.append(f"{loader_id}: {error}")
    for node_id in nodes:
        if node_id not in auxiliary_owners:
            continue
        if (issues or preparation_nodes) and any(
            getattr(profile, 'model_type', None) == 'StableDiffusionXLModularPipeline'
            and nodes[key]['params'].get('controlnet', {}).get('sourceId') == node_id
            and not any(owner['nodeId'] == key for owner in planned)
            for key, profile in loaders.items()
        ):
            # A blocked or deferred base cannot identify a component budget.
            # Do not diagnose its component as an unrelated Qwen workflow.
            continue
        try:
            if nodes[node_id]['module'] == 'modules.HuggingFaceTransformers':
                owner = _image_text_owner(graph, node_id, hardware)
            elif nodes[node_id]["module"] == "modules.Spandrel":
                owner = _upscaler_owner(nodes, node_id, planned, hardware)
            else:
                owner = _controlnet_owner(nodes, node_id, planned, hardware,
                                          _placement_verified_files if _placement_verified_files is not None else set(),
                                          patches)
            planned.append(owner)
            for key in total:
                total[key] += owner["requirements"][key]
        except (ValueError, TypeError, OSError) as error:
            issues.append(f"{node_id}: {error}")
    adapters = []
    direct_adapter_owners = set()
    adapter_names = {}
    try:
        native_lora_owners = _native_lora_owners(material, loaders)
    except (ValueError, TypeError) as error:
        issues.append(str(error))
        native_lora_owners = {}
    execution_order = dict.fromkeys(node_id for path in material['paths'] for node_id in path)
    for node_id in execution_order:
        node = nodes[node_id]
        if re.search("lora|adapter|quantconfig", node["action"], re.I) and node_id not in loaders:
            try:
                from modiff.auxiliary_lora import lora_resource_requirement
                native = (node['module'], node['action']) == ('modules.ModularDiffusers', 'Lora')
                if (node['module'], node['action']) == ('modules.ModularDiffusers', 'IPAdapter'):
                    adapter = _ip_adapter_requirement(
                        nodes, node_id, planned, _placement_verified_files if _placement_verified_files is not None else set(),
                    )
                    direct_adapter_owners.update(adapter['loaderIds'])
                    for key in ('systemRamBytes', 'vramBytes'):
                        total[key] += adapter[key]
                    adapters.append(adapter)
                    continue
                if (node['module'], node['action']) == ('modules.DiffusersImage', 'LoadAdapter'):
                    from modiff.workflow_task_identity import direct_image_stage_owner
                    # Resolve the existing downstream resource scope backwards
                    # through its exact declared builtin adapter chain.
                    stages = [key for key in nodes if nodes[key]['module'] == 'modules.DiffusersImage'
                              and nodes[key]['action'] == 'EncodeInputs']
                    owners = set()
                    for stage in stages:
                        owner, chain = direct_image_stage_owner(nodes, stage)
                        if node_id in chain:
                            owners.add(owner)
                    if len(owners) != 1:
                        raise ValueError('The direct adapter needs one exclusive selected stage owner.')
                    artifact = node['params'].get('adapter_path') or {}
                    selection = artifact.get('value', artifact.get('default'))
                    empty = (selection is None or isinstance(selection, str) and not selection.strip()
                             or isinstance(selection, dict) and isinstance(selection.get('value'), str)
                             and not selection['value'].strip())
                    if not artifact.get('sourceId') and empty:
                        continue  # Ordinary cleared LoadAdapter is an exact no-op.
                    requirements = lora_resource_requirement(node_id, node, graph=material)
                    direct_adapter_owners.update(owners)
                    for owner_id in owners:
                        names = adapter_names.setdefault(owner_id, set())
                        if requirements['adapterName'] in names:
                            raise ValueError('The direct LoRA chain contains a duplicate adapter name.')
                        names.add(requirements['adapterName'])
                    for key in ('systemRamBytes', 'vramBytes'):
                        total[key] += requirements[key]
                    adapters.append({'nodeId': node_id, 'loaderIds': sorted(owners), **requirements})
                    continue

                # One ordered descriptor may reach several independent owners.
                # Arbitrary data/list suppliers and unrelated input ports cannot
                # establish model ownership or hide unbudgeted adapter storage.
                owners = native_lora_owners.get(node_id, set()) if native else {
                    target for target, loader in nodes.items() if target in loaders
                    and any(p.get("sourceId") == node_id for p in loader["params"].values())}
                if not owners:
                    raise ValueError("The adapter's model owners cannot be resolved from its reviewed loader connections.")
                requirements = lora_resource_requirement(node_id, node, graph=material) if native else lora_resource_requirement(node_id, node)
                for owner_id in owners:
                    names = adapter_names.setdefault(owner_id, set())
                    name = requirements.get('adapterName')
                    if name in names:
                        raise ValueError(f'The native LoRA chain for {owner_id} contains a duplicate adapter name {name}.')
                    names.add(name)
                for key in ("systemRamBytes", "vramBytes"):
                    total[key] += requirements[key] * len(owners)
                adapters.append({"nodeId": node_id, "loaderIds": sorted(owners), **requirements})
            except (ValueError, TypeError, OSError) as error:
                issues.append(f"{node_id}: {error}")
    accelerator = hardware.get("accelerator", {})
    system = hardware.get("systemMemory", {})
    disk = hardware.get("offloadDisk", {})
    available = {"systemRamBytes": system.get("availableBytes"), "vramBytes": accelerator.get("freeBytes"), "diskFreeBytes": disk.get("freeBytes")}
    # Shared accelerator bytes come from system RAM, never an additional pool.
    topology = str(accelerator.get("memoryKind", ""))
    shared = topology in {"shared", "unified", "shared_system", "system_shared"} or accelerator.get("sharedMemory") is True
    if shared:
        # The standard planner intentionally publishes dedicated VRAM in
        # freeBytes. This combined envelope also needs the actual shared pool,
        # which is already present in the same runtime hardware snapshot.
        devices = hardware.get("runtime", {}).get("hardware", {}).get("devices", [])
        device = next((item for item in devices if item.get("memory_kind") in {"shared", "unified"} and item.get("type") == accelerator.get("kind")), {})
        shared_free = _number(device.get("shared_memory_free"))
        accessible_free = _number(device.get("torch_vram_free"))
        if shared_free is not None or accessible_free is not None:
            available["vramBytes"] = min(value for value in (shared_free, accessible_free, _number(system.get("availableBytes"))) if value is not None)
    # Unknown model working demand is not silently equated to a machine tier.
    # Retain the established minimum free headroom once for this workflow.
    floors = {"systemRamBytes": max(4 * 1024 ** 3, int((_number(system.get("totalBytes")) or 0) * .1)),
              "vramBytes": max(2 * 1024 ** 3, int((_number(accelerator.get("totalBytes")) or 0) * .1))}
    policy_owners = [owner for owner in planned if owner["capacityRequirements"]
                     or owner["workingMemoryPolicy"] == "runtime_headroom_policy"]
    policy_floors = {"systemRamBytes": floors["systemRamBytes"] if policy_owners else 0,
                     "vramBytes": floors["vramBytes"] if any(
                         not str(owner["settings"].get("device", "")).startswith("cpu")
                         and (str(owner["settings"].get("device", "")).startswith(("cuda", "xpu", "mps"))
                              or accelerator.get("kind") in {"cuda", "xpu", "mps"})
                         for owner in policy_owners) else 0}
    for key, floor in policy_floors.items():
        known_parameters = any((owner.get('parameterResidencyRequirements', {}).get(key)
                                or owner.get('parameterLoadingRequirements', {}).get(key))
                               and owner['workingMemoryPolicy'] == 'runtime_headroom_policy'
                               for owner in planned)
        # Known parameters are a minimum additional cold allocation, not
        # the inference headroom itself. Adapter storage remains additive.
        total[key] = total[key] + floor if known_parameters else max(total[key], floor)
    retained_total = dict(total)
    cache_snapshot = cache_snapshot if isinstance(cache_snapshot, dict) else {}
    cached_owners = cache_snapshot.get("owners") or {}
    candidate_graph = deepcopy(material)
    for patch in patches:
        candidate_graph["nodes"][patch["nodeId"]]["params"][patch["field"]]["value"] = patch["value"]
    captured = _RESOLVED_FIELDS.get() or {}
    resident_credit = {"systemRamBytes": 0, "vramBytes": 0}
    credited_weight_storage = {}
    reused = []
    for owner in planned:
        owner["cacheKey"] = workflow_owner_cache_key(candidate_graph, owner["nodeId"], captured)
        # Direct mutation nodes are downstream of the loader cache key. Without
        # an exact adapter-state owner attestation, reserve cold storage rather
        # than granting loader or adapter residency/conversion reuse credits.
        if owner['nodeId'] in direct_adapter_owners:
            continue

        cached = cached_owners.get(owner["nodeId"], {})
        if custom_nodes or preparation_nodes or cached.get("cacheKey") != owner["cacheKey"]:
            continue
        loading_additional = owner.get('parameterLoadingAdditionalBytes', 0)
        if owner.get('parameterResidencyPhase') == 'cpu_loading':
            # A complete successful loader cache hit does not allocate its CPU
            # staging set again. Partial storage or a surviving pipeline object
            # cannot prove that every selected manager component is still live.
            if cached.get('loadingPhaseReusable') is not True:
                continue
            resident_credit['systemRamBytes'] += loading_additional
        conversion_additional = owner.get('parameterConversionAdditionalBytes', 0)
        gpu_loading_additional = owner.get('parameterGpuLoadingAdditionalBytes', 0)
        if cached.get('loadingPhaseReusable') is True:
            resident_credit['systemRamBytes'] += conversion_additional
            resident_credit['vramBytes'] += gpu_loading_additional
        reused.append(owner["nodeId"])
        if cached.get('loadingPhaseReusable') is True:
            total['diskFreeBytes'] -= owner.get('parameterDiskAdditionalBytes', 0)
        budgets = {}
        for key in resident_credit:
            if (key == 'vramBytes' and owner.get('parameterResidencyRequirements', {}).get(key)
                    and cached.get('loadingPhaseReusable') is not True):
                continue  # Preserve CPU credit; GPU weights need a complete native bundle.
            budget = owner["requirements"][key] + sum(
                adapter[key] for adapter in adapters if owner["nodeId"] in adapter["loaderIds"]
            )
            if key == 'systemRamBytes':
                budget -= loading_additional + conversion_additional
                # Upstream disk hooks replace tensors with CPU empty_like
                # placeholders. Their logical nbytes do not attest retained
                # weight residency or physical RAM available for a warm run.
                if owner['settings']['offloadMode'] == 'group_disk':
                    continue
            else:
                budget -= gpu_loading_additional
            budgets[key] = max(0, budget)
        if isinstance(cached.get("weightStorage"), list):
            for storage in cached["weightStorage"]:
                if not isinstance(storage, dict):
                    continue
                identity, pool, size = storage.get("id"), storage.get("pool"), _number(storage.get("bytes"))
                if not isinstance(identity, str) or pool not in budgets or size is None:
                    continue
                unused = max(0, int(size) - credited_weight_storage.get(identity, 0))
                credit = min(budgets[pool], unused)
                resident_credit[pool] += credit
                budgets[pool] -= credit
                credited_weight_storage[identity] = credited_weight_storage.get(identity, 0) + credit
        else:
            # Preserve callers with older aggregate-only private snapshots.
            for key, budget in budgets.items():
                resident_credit[key] += min(budget, int(_number(cached.get(key)) or 0))
    # Explicit budgets and verified parameter floors receive only actual live
    # storage credit. A machine tier alone contributes no cold-load bytes;
    # GPU-resident weights never receive credit against a CPU storage floor.
    for key, credit in resident_credit.items():
        if credit:
            total[key] = max(min(retained_total[key], floors[key]), total[key] - credit)
    from modiff.workflow_auto_lifecycle import plan_owner_lifetimes
    schedule = plan_owner_lifetimes(material, planned, adapters, parameter_headroom=policy_floors)
    for key, floor in policy_floors.items():
        schedule["peak"][key] = max(schedule["peak"][key], floor)
    schedule["sharedPeakBytes"] = max(schedule["sharedPeakBytes"], sum(policy_floors.values()))
    # A machine tier and one free-memory floor do not bound the sum of distinct
    # primary model weights/activations. Never retain several such owners on the
    # assumption that their zero, unmeasured working demands establish fit.
    # Reviewed auxiliary storage remains additive, but a sequential upscaler's
    # known buffers cannot establish combined fit with an unmeasured generator.
    # Supporting components such as ControlNet retain their reviewed dependent
    # placement; they are not independent postprocessing models.
    primary_ids = {owner["nodeId"] for owner in planned
                   if owner.get("resourceOwnerKind") != "auxiliary_model"}
    independent_model_ids = primary_ids | {owner["nodeId"] for owner in planned
                                           if owner.get("resourceOwnerKind") == "auxiliary_model"
                                           and owner.get("mode") == "image_upscale"}
    unknown_primary_ids = {owner["nodeId"] for owner in planned
                           if owner["nodeId"] in primary_ids
                           and owner["workingMemoryPolicy"] == "runtime_headroom_policy"}
    unknown_combined_demand = len(independent_model_ids) > 1 and bool(unknown_primary_ids)
    unknown_overlap = any(
        first["ownerId"] in unknown_primary_ids and second["ownerId"] in independent_model_ids
        and first["ownerId"] != second["ownerId"]
        and first["first"] <= second["last"] and second["first"] <= first["last"]
        for first in schedule["owners"] for second in schedule["owners"]
    ) if unknown_combined_demand else False
    # The established executor starts scheduled runs cold, detaches retained
    # material outputs, destroys expired ownership and checks real free memory
    # before the next load. Custom Python cannot grant that release guarantee.
    unknown_release_required = (unknown_combined_demand and not custom_nodes
                                and not unknown_overlap and bool(schedule["releases"]))
    if unknown_combined_demand and not unknown_release_required:
        issues.append(
            "One or more independent model owners lack a complete working-memory demand, "
            "and cannot be safely released before another owner is needed. "
            "Auto cannot establish combined model fit from machine capacity tiers. "
            "Use separate sequential image stages, a reviewed working-memory recipe, "
            "or Custom memory to keep this workflow."
        )
    # Model CPU offload belongs to the shared native ComponentsManager. A new
    # resident owner would otherwise disable surviving CPU hooks, while
    # enabling CPU offload would move/re-hook resident owners. Group hooks
    # preserve their own placement alongside CPU hooks in installed Diffusers.
    # Ample memory cannot make a resident-policy mutation safe.
    managed_ids = {owner['nodeId'] for owner in planned
                   if nodes[owner['nodeId']]['module'] == 'modules.ModularDiffusers'
                   and nodes[owner['nodeId']]['action'] in {'ModelsLoader', 'AutoModelLoader'}}
    streamed_owners = {owner['nodeId'] for owner in planned if owner['settings'].get('weight_loading_mode') == SSD_STREAM}
    managed_intervals = [owner for owner in schedule['owners'] if owner['ownerId'] in managed_ids]
    mixed_pairs = [(first, second) for first in managed_intervals for second in managed_intervals
                   if nodes[first['ownerId']]['action'] == 'ModelsLoader'
                   and first['offloadMode'] == 'model_cpu' and (second['offloadMode'] == 'none'
                       or second['ownerId'] in streamed_owners)]
    mixed_overlap = any(first['first'] <= second['last'] and second['first'] <= first['last']
                        for first, second in mixed_pairs)
    mixed_release_required = bool(mixed_pairs) and not mixed_overlap and not custom_nodes and bool(schedule['releases'])
    if mixed_pairs and not mixed_release_required:
        issues.append(
            "Native model owners with incompatible global CPU offload policies must finish and release "
            "before the next owner loads. Their lifetimes overlap or cannot be safely released. "
            "Use separate sequential image stages or the same compatible offload policy."
        )
    # Retain independent owners only when their complete combined working
    # envelope fits. Under pressure use the existing release/recheck schedule.
    # Unknown primary demands always need safe release, even when headroom fits.
    retained_demand = {**total, "systemRamBytes": total["systemRamBytes"] + (total["vramBytes"] if shared else 0)}
    retention_fits = all(
        not required or required <= (_number(available[key]) or 0)
        for key, required in retained_demand.items()
    )
    # Custom Python can retain references outside the graph. Its approval grants
    # execution, not a proof that early model eviction is safe.
    use_schedule = unknown_release_required or mixed_release_required or (
        not custom_nodes and not retention_fits and len(planned) > 1 and bool(schedule["releases"]) and any(
            schedule["peak"][key] < total[key] for key in ("systemRamBytes", "vramBytes")
        )
    )
    if use_schedule:
        total = {**total, **schedule["peak"]}
        total['diskFreeBytes'] = retained_total['diskFreeBytes']
        reused = []  # The scheduled executor starts from an empty model cache.
    if hardware.get("platform") == "windows":
        reserves = list(_sdxl_commit_reserves(nodes, planned, adapters))
        if streamed_owners or reserves:
            # Physical storage reclamation does not guarantee free commit.
            total["systemCommitBytes"] = sum(reserves) + sum(
                owner["requirements"].get("systemCommitBytes", owner["requirements"]["systemRamBytes"])
                for owner in planned
            ) + sum(adapter["systemRamBytes"] * len(adapter["loaderIds"]) for adapter in adapters)
            retained_total["systemCommitBytes"] = total["systemCommitBytes"]
            available["systemCommitBytes"] = system.get("pageFileAvailableBytes")
    memory_required = (schedule["sharedPeakBytes"] if shared and use_schedule else total["systemRamBytes"] + (total["vramBytes"] if shared else 0))
    demand = {**total, "systemRamBytes": memory_required}
    memory_issues = [key for key, required in demand.items()
                     if required and (_number(available[key]) is None or required > _number(available[key]))]
    if _placement_state is not None:
        # Preserve the observed pressure before projected owner destruction can
        # turn it into an admitted cache-preparation plan. Only internal exact
        # complete native bundles establish a preferred warm CUDA placement.
        gpu_owners = [owner['nodeId'] for owner in planned
                      if owner.get('parameterResidencyRequirements', {}).get('vramBytes')
                      or owner.get('parameterLoadingRequirements', {}).get('vramBytes')]
        _placement_state.update(
            rawResourceIssueKeys=tuple(memory_issues),
            rawResourceOnly=bool(memory_issues) and not issues and not custom_nodes and not preparation_nodes,
            knownGpuOwnerIds=tuple(gpu_owners),
            # Complete warm group owners may refresh unused reservations too;
            # their group GPU peak remains unknown and receives no new floor.
            completeWarmGpuOwnerIds=tuple(node_id for node_id in _placement_state.get('cudaParameterOwnerIds', ())
                if node_id in reused and cached_owners.get(node_id, {}).get('loadingPhaseReusable') is True),
        )
    # Only measured app-owned weight storage can make cleanup a plausible plan.
    # Dispatch destroys ownership and rechecks real free memory: external
    # references or OS arenas may prevent the projected reclamation.
    reclaimable = cache_snapshot.get("reclaimable") or {}
    projected = dict(available)
    for key in resident_credit:
        free = _number(available[key])
        if free is not None:
            credit = _number(reclaimable.get(key)) or 0
            if key == "systemRamBytes" and shared:
                credit += _number(reclaimable.get("vramBytes")) or 0
            capacity = _number((system if key == "systemRamBytes" else accelerator).get("totalBytes"))
            if key == 'vramBytes' and shared:
                # freeBytes above was resolved from the shared/accessible pool,
                # so its forecast cannot be capped by dedicated VRAM alone.
                limits = [_number(value) for value in (
                    system.get('totalBytes'), accelerator.get('accessibleTotalBytes'),
                    accelerator.get('sharedTotalBytes'), device.get('torch_vram_total'),
                    device.get('shared_memory_total'),
                )]
                limits = [value for value in limits if value is not None and value > 0]
                capacity = min(limits) if limits else None
            projected[key] = min(capacity, free + credit) if capacity is not None else free + credit
    cold_total = dict(total) if use_schedule else dict(retained_total)
    cold_demand = {**cold_total, "systemRamBytes": cold_total["systemRamBytes"] + (cold_total["vramBytes"] if shared else 0)}
    requires_cache_preparation = bool(
        memory_issues and not custom_nodes and not preparation_nodes and not issues
        and any((_number(reclaimable.get(key)) or 0) > 0 for key in resident_credit)
        and all(not required or (_number(projected[key]) is not None and required <= _number(projected[key]))
                for key, required in cold_demand.items())
    )
    if requires_cache_preparation:
        total, demand, reused = cold_total, cold_demand, []
        memory_issues = []
    labels = {"systemRamBytes": "System RAM", "vramBytes": "Accelerator memory", "diskFreeBytes": "Offload disk space",
              "systemCommitBytes": "Windows commit"}
    def format_bytes(value):
        return f"{int(value)} bytes" if value < 1024 ** 2 else f"{value / 1024 ** 3:.2f} GiB"
    for key in memory_issues:
        required = demand[key]
        free = _number(available[key])
        available_label = format_bytes(free) if free is not None else "unknown capacity"
        required_label = format_bytes(required)
        if free is not None and required_label == available_label:
            shortage = math.ceil(required - free)
            detail = f"needs {required_label}, short by {shortage:,} byte{'s' if shortage != 1 else ''}"
        else:
            detail = f"needs {required_label}; {available_label} available"
        issues.append(f"Combined {labels[key]} ({key}): {detail}.")
    if _placement_state is not None:
        # Structured private diagnostics gate placement exploration. No error
        # message substring, user flag or client-selected candidate grants it.
        _placement_state['resourceIssueKeys'] = tuple(memory_issues)
        _placement_state['resourceOnly'] = bool(memory_issues) and len(issues) == len(memory_issues)
        # One primary image owner can borrow a reviewed resident component.
        # Its preferred global CPU hooks may conflict even though an existing
        # declared group placement is compatible. Explore complete alternatives;
        # never waive the ownership refusal or alter the auxiliary's placement.
        _placement_state['sharedComponentPolicyOnly'] = (
            bool(mixed_pairs) and not mixed_release_required and not memory_issues
            and len(issues) == 1 and len(primary_ids) == 1
            and all(owner.get('sharedWithModelOwnerId') in primary_ids
                    for owner in planned if owner['nodeId'] not in primary_ids)
        )
        _placement_state['coldCpuBytes'] = sum(owner['requirements']['systemRamBytes'] for owner in planned)
        _placement_state['coldGpuBytes'] = sum(owner['requirements']['vramBytes'] for owner in planned)
        _placement_state['mayExplore'] = not custom_nodes and not preparation_nodes
    # Only after admission, reserve spare physical RAM and Windows commit.
    # Never rely on a projected release, replace a fitting recipe, or alter
    # a graph field for this discardable optimization.
    if streamed_owners:
        cache_allowed = not (
            issues or custom_nodes or preparation_nodes or use_schedule or requires_cache_preparation
        )
        for owner in planned:
            if owner["nodeId"] not in streamed_owners:
                continue
            extra = 0
            if cache_allowed:
                spare = spare_cache_bytes(demand, available, owner["ssdRamCacheBytes"])
                extra = spare // len(streamed_owners)
            owner["ssdRamCacheBytes"] = extra
            owner["requirements"] = dict(owner["requirements"])
            for key in ("systemRamBytes", "systemCommitBytes"):
                if key in total:
                    total[key] += extra
                    retained_total[key] += extra
                if key in owner["requirements"]:
                    owner["requirements"][key] += extra
    # The hash must describe exactly the patches returned to the client. Any
    # deferred supplier postpones all mutations until dispatch-time replanning.
    patches = patches if not issues and not preparation_nodes else []
    patched_graph = deepcopy(material)
    for patch in patches:
        patched_graph["nodes"][patch["nodeId"]]["params"][patch["field"]]["value"] = patch["value"]
    return {"schemaVersion": 1, "graphHash": graph_hash, "plannedGraphHash": workflow_graph_hash(patched_graph),
            "canAutoRun": not issues, "issues": issues, "loaders": planned, "adapters": adapters, "patches": patches,
            "requirements": total, "retainedRequirements": retained_total, "available": available, "sharedMemory": shared,
            "capacityRequirements": capacity_requirements,
            "workingMemoryPolicy": ("runtime_headroom_policy" if any(
                owner["workingMemoryPolicy"] == "runtime_headroom_policy" for owner in planned)
                else "explicit_working_demand"),
            "reusedOwnerIds": reused, "requiresCachePreparation": requires_cache_preparation,
            "schedule": schedule if use_schedule else None,
            "requiresPreparation": bool(preparation_nodes), "preparationNodeIds": sorted(preparation_nodes), "deferredFields": deferred_fields,
            "strategy": "dependency_order_release_owners" if use_schedule else "dependency_order_retained_owners", "checkedAt": int(time.time() * 1000),
            "message": ("Run will release previous model cache and recheck actual available memory before loading models. " if requires_cache_preparation else "") + ("Auto reuses compatible loaded weights and reserves additional inference headroom. " if reused else "") + ("Run will first execute the data suppliers and validate their actual resource values before loading models. " if preparation_nodes else "") + ("Auto finishes dependent work and releases completed model owners before loading the next owner. Downstream material outputs are retained." if use_schedule else "Auto uses the existing dependency order and budgets all retained model owners.") + " Shared loader nodes are counted once. Model, precision and creative controls are preserved."}


_PLACEMENT_EVALUATION_LIMIT = 64


def build_workflow_auto_plan(graph, **kwargs):
    """Choose declared image placements using the same complete graph admission.

    Preserve an already admitted default/warm plan. Under known cold pressure
    or a sole shared-component policy conflict, explore at most 64 complete
    plans, sharing immutable recipe/header reads.
    A refused search returns the original refusal with no graph mutations.
    """
    preferred_diagnostic = kwargs.pop('_preferred_diagnostic', None)
    if preferred_diagnostic is not None and not isinstance(preferred_diagnostic, dict):
        raise TypeError('The private preferred diagnostic must be an output dictionary.')
    if any(key.startswith('_placement_') for key in kwargs):
        raise TypeError('Placement choices are private planner state, not request options.')
    if kwargs.get('hardware') is None:
        kwargs['hardware'] = _hardware_snapshot(kwargs['runtime_fingerprint'], kwargs['data_dir'])
    recipe = kwargs.pop('plan_recipe', build_auto_resource_plan)
    recipes = {}
    verified_files = set()

    def cached_recipe(payload, **recipe_kwargs):
        payload = {**payload, 'hardwareOverride': kwargs['hardware']}
        key = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if key not in recipes:
            recipes[key] = recipe(payload, **recipe_kwargs)
        return recipes[key]

    def evaluate(choices):
        captured, state = {}, {}
        token = _RESOLVED_FIELDS.set(captured)
        try:
            result = _build_workflow_auto_plan(
                graph, **kwargs, plan_recipe=cached_recipe,
                _placement_choices=choices, _placement_state=state, _placement_verified_files=verified_files,
            )
            result['resolvedFields'] = captured
            return result, state
        finally:
            _RESOLVED_FIELDS.reset(token)

    original, state = evaluate({})
    if preferred_diagnostic is not None:
        preferred_diagnostic.clear()
        preferred_diagnostic.update({key: state.get(key) for key in (
            'rawResourceIssueKeys', 'rawResourceOnly', 'knownGpuOwnerIds',
            'completeWarmGpuOwnerIds', 'mayExplore',
        )})
    if ((original['canAutoRun'] and not original.get('requiresCachePreparation'))
            or not (state.get('resourceOnly') or state.get('rawResourceOnly')
                    or state.get('sharedComponentPolicyOnly')) or not state.get('mayExplore')):
        return original
    choices, current, evaluations = {}, original, 1
    inspected = {(): (original, state)}

    def inspect(proposal):
        nonlocal evaluations
        key = tuple(sorted(proposal.items()))
        if key not in inspected:
            if evaluations >= _PLACEMENT_EVALUATION_LIMIT:
                return None
            inspected[key] = evaluate(proposal)
            evaluations += 1
        return inspected[key]

    # A template may retain its authored placement while a previous Auto run
    # selected another declared mode. Prefer its exact complete warm owner to
    # any plan that only fits after destroying caches. Normal graph admission
    # still owns identity, headroom, scheduling and actual available capacity.
    for owner_id, options in state.get('options', {}).items():
        selected = next(owner['candidateId'] for owner in original['loaders'] if owner['nodeId'] == owner_id)
        for candidate_id in options:
            if candidate_id == selected:
                continue
            inspected_plan = inspect({owner_id: candidate_id})
            if inspected_plan is None:
                return original
            result, diagnostic = inspected_plan
            if (result['canAutoRun'] and not result.get('requiresCachePreparation')
                    and not result.get('requiresPreparation') and not result.get('schedule')
                    and owner_id in diagnostic.get('completeWarmGpuOwnerIds', ())):
                return result
    if original['canAutoRun']:
        return original

    def score(result, diagnostic):
        return (result['requirements']['systemRamBytes'], result['requirements']['vramBytes'],
                diagnostic['coldCpuBytes'], diagnostic['coldGpuBytes'])

    # Peak demands remain primary. Cold CPU/GPU sums break scheduled-owner
    # plateaus without replacing the actual peak or granting memory credit.
    for owner_id, options in state.get('options', {}).items():
        best, best_state, best_choices = current, state, choices
        selected = next(owner['candidateId'] for owner in current['loaders'] if owner['nodeId'] == owner_id)
        for candidate_id in options:
            if candidate_id == selected:
                continue
            inspected_plan = inspect({**choices, owner_id: candidate_id})
            if inspected_plan is None:
                return original
            proposal = {**choices, owner_id: candidate_id}
            result, diagnostic = inspected_plan
            if result['canAutoRun']:
                return result
            if (diagnostic.get('resourceOnly') and diagnostic.get('mayExplore')
                    and set(diagnostic['resourceIssueKeys']) <= {'systemRamBytes', 'vramBytes', 'systemCommitBytes'}
                    and score(result, diagnostic) < score(best, best_state)):
                best, best_state, best_choices = result, diagnostic, proposal
        current, state, choices = best, best_state, best_choices
    return original
