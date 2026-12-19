"""Private offline qualification of one sharded Klein graph on Apple Silicon.

This is an explicit process-level probe, not a published placement profile.
Keep the ordinary graph dispatcher, native nodes and MoDiff component manager.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from modiff.flux3_qualification import LEAF_BYTES as _LEAF, require_graph, verify_files
from modiff.safetensors_streaming import GIB, planned_cache_bytes


_MODEL = 'Flux3DistilledModularPipeline'
_REPO = 'black-forest-labs/flux-3-image-klein'
_REVISION = '8454017f9ebaada30c998fccd9f67a80c7580f68'
# SHA-256 of sorted compact JSON {catalogPath: [byteLength, SHA256]} for the
# 22 reviewed Native artifacts. Packed variants in the same snapshot are unused.
_MANIFEST = 'b5a316950c7f230f8ba1c0b1a7520281704200e355378bca3f9adf92448d6a46'
_BYTES = 20_320_976_972
_VAE = 336_213_556  # FP32 VAE file including header.


def _require_graph(graph):
    require_graph(graph, platform='Metal', side=256, max_sequence=128, prompt_bytes=220)


def _verify_files(snapshot):
    from modiff.studio_execution_specs import _FLUX3_DIFFUSERS_FILES

    verify_files(snapshot, _FLUX3_DIFFUSERS_FILES, manifest_digest=_MANIFEST, total_bytes=_BYTES,
                 platform='Metal', format_name='Native')


def _check_capacity(*, loading):
    import torch
    from modiff.hardware import system_memory_snapshot

    # The transient CPU leaf and a separate MPS allocation can overlap.
    # Reserve an additional active leaf, a cold VAE copy, and 2 GiB for each
    # of the Metal and host workspaces. Both draw on the same physical RAM.
    gpu = (2 * _LEAF + _VAE + 2 * GIB) if loading else (_LEAF + GIB)
    shared = gpu + _LEAF + (_VAE + 2 * GIB if loading else GIB)
    available = system_memory_snapshot().get('available_bytes')
    recommended, used = torch.mps.recommended_max_memory(), torch.mps.driver_allocated_memory()
    if (type(available) is not int or available < shared or type(recommended) is not int
            or type(used) is not int or used < 0 or recommended - used < gpu):
        headroom = recommended - used if type(recommended) is int and type(used) is int and used >= 0 else None
        raise ValueError(f'Metal qualification requires {shared} bytes available unified memory '
                         f'and {gpu} bytes free within the recommended MPS working set. '
                         f'Current availability is {available} bytes and {headroom} bytes respectively.')
    return {'systemRamBytes': shared, 'vramBytes': gpu}


def prepare(model_type, repository, revision, index_filename, workflow_id, controls):
    import torch
    from modiff.diffusers_base_routes import reviewed_base_diffusers_available
    from modiff.flux3_auto_resource import parameter_census, selected_artifacts
    from modiff.native_component_lora import _GRAPH_SCOPE
    from modiff.safetensors_streaming import METAL_QUALIFICATION

    scope = _GRAPH_SCOPE.get()
    if (not METAL_QUALIFICATION or sys.platform != 'darwin' or not torch.backends.mps.is_available()
            or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0'
            or os.environ.get('HF_HUB_OFFLINE') != '1' or not reviewed_base_diffusers_available()
            or scope is None or planned_cache_bytes() is not None
            or (model_type, repository, revision, index_filename, workflow_id) != (
                _MODEL, _REPO, _REVISION, 'modular_model_index.json', 'text2image')
            or str(controls.get('device')) != 'mps:0' or str(controls.get('dtype')).removeprefix('torch.') != 'bfloat16'
            or controls.get('offload_mode') != 'none' or controls.get('auto_offload') is not False
            or controls.get('weight_format') != 'native' or controls.get('weight_loading_mode') != 'ssd_stream'
            or controls.get('attention_backend', 'inherit') != 'inherit' or controls.get('lora_list') not in (None, [])
            or any(controls.get(field) is not None for field in
                   ('quant_config', 'unet', 'vae', 'controlnet', 'vae_slicing', 'vae_tiling'))):
        raise ValueError('Metal qualification is restricted to offline Expert FLUX.3 Klein Native on MPS.')
    _require_graph(scope[0])
    _check_capacity(loading=True)
    status = selected_artifacts(_MODEL, _REPO, _REVISION, 'native')
    if status.get('complete') is not True:
        raise ValueError('Metal qualification requires a complete cached Klein Native snapshot.')
    snapshot = Path(status['snapshots'][0]['path']).absolute()
    _verify_files(snapshot)
    _, census, _ = parameter_census(status, _MODEL, _REPO, _REVISION, 'bfloat16', weight_format='native')
    return {'snapshot': snapshot, 'repository': repository, 'revision': revision, 'device': 'mps:0',
            'cache_limit': 0, 'cache_bytes': 0, 'weighted': census['components'], 'metal_qualification': True,
            'streamed': {'text_encoder', 'transformer'}, 'resident': {'vae'}, 'budget': _check_capacity(loading=True)}


def _before_large_leaf(module, args):
    import torch

    # Bound queued copies independently of Metal's allocator watermark.
    torch.mps.synchronize()
    try:
        _check_capacity(loading=False)
    except ValueError as exc:
        # A live allocation refusal is a run failure. Native stages handle
        # ValueError as invalid input and can otherwise hide the real cause.
        raise RuntimeError(str(exc)) from exc


def attach_mapped_weights(model, name, weights, paths, device):
    from modiff.flux3_qualification import attach_mapped_weights as attach

    return attach(model, name, weights, paths, device, before_large_leaf=_before_large_leaf)
