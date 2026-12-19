"""Opt-in, offline FLUX.3 Klein FP8r qualification on Windows CUDA.

Keep the official packed denoiser on the selected Group CPU path. Stream
only the BF16 Qwen3-VL encoder from the same verified snapshot.
"""
from __future__ import annotations

import logging
import os
import sys

from modiff.flux3_qualification import attach_mapped_weights, require_graph, verify_files
from modiff.safetensors_streaming import GIB, planned_cache_bytes, require_streaming_capacity


_MODEL = 'Flux3DistilledModularPipeline'
_REPO = 'black-forest-labs/flux-3-image-klein'
_REVISION = '8454017f9ebaada30c998fccd9f67a80c7580f68'
# SHA-256 of the 20 selected FP8r files' {catalogPath: [byteLength, SHA256]}.
_MANIFEST = 'bdefdfb7c16aac2ac10d65dadef913afd727bbbda90f820c1c773d856e1ea35b'
_BYTES = 15_494_480_749
# Bounds for the isolated RTX 4080 experiment, never an Auto memory credit.
_COLD = dict(systemRamBytes=11 * GIB, vramBytes=7 * GIB, systemCommitBytes=17 * GIB)
_LIVE = dict(systemRamBytes=GIB, vramBytes=GIB, systemCommitBytes=7 * GIB // 2)


def _require_graph(graph):
    require_graph(graph, platform='Windows', side=512, max_sequence=8192, prompt_bytes=704)


def _require_device():
    import torch

    if (sys.platform != 'win32' or torch.version.hip is not None or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(0) != (8, 9)
            or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 4080'):
        raise ValueError('Windows qualification requires the tested CUDA RTX 4080 on cuda:0.')


def prepare(model_type, source, repository, revision, workflow, binding, controls, *, loading):
    """Check the graph on every request, including retained model owners."""
    from modiff.diffusers_base_routes import reviewed_base_diffusers_available
    from modiff.native_component_lora import _GRAPH_SCOPE
    from modiff.safetensors_streaming import WINDOWS_QUALIFICATION

    scope = _GRAPH_SCOPE.get()
    if (not WINDOWS_QUALIFICATION or os.environ.get('HF_HUB_OFFLINE') != '1'
            or not reviewed_base_diffusers_available() or scope is None or planned_cache_bytes() is not None
            or (model_type, source, repository, revision, workflow) != (_MODEL, 'hub', _REPO, _REVISION, 'text2image')
            or binding is None or binding.contract[:4] != (_MODEL, _REPO, _REVISION, 'fp8r')
            or binding.text_encoder_quantization is not None
            or controls.get('weight_format') != 'fp8r' or controls.get('weight_loading_mode', 'cpu') != 'cpu'
            or controls.get('offload_mode') != 'group_cpu' or controls.get('auto_offload') is not True
            or str(controls.get('device')) != 'cuda:0'
            or str(controls.get('dtype')).removeprefix('torch.') != 'bfloat16'
            or controls.get('attention_backend', 'inherit') != 'inherit' or controls.get('lora_list') not in (None, [])
            or any(controls.get(key) is not None for key in
                   ('unet', 'vae', 'controlnet', 'quant_config', 'vae_slicing', 'vae_tiling'))):
        raise ValueError('Windows qualification requires offline Expert FLUX.3 Klein FP8r with Group CPU.')
    _require_graph(scope[0])
    _require_device()
    require_streaming_capacity(_COLD if loading else _LIVE, 'cuda:0')
    verify_files(binding.snapshot, binding.recipe['downloadFiles'], manifest_digest=_MANIFEST, total_bytes=_BYTES,
                 platform='Windows', format_name='FP8r')
    return {
        'snapshot': binding.snapshot, 'repository': repository, 'revision': revision, 'device': 'cuda:0',
        'cache_limit': 0, 'cache_bytes': 0, 'windows_qualification': True, 'budget': dict(_COLD),
        'streamed': {'text_encoder'}, 'resident': set(),
        'weighted': {'text_encoder': {'loaderLibrary': 'transformers', 'loaderClass': 'Qwen3VLForConditionalGeneration'}},
    }


def _before_large_leaf(module, args):
    try:
        require_streaming_capacity(_LIVE, 'cuda:0')
    except ValueError as exc:
        # Native stages distinguish invalid input from a failed active run.
        raise RuntimeError(str(exc)) from exc


def attach(model, weights, paths, device):
    model = attach_mapped_weights(model, 'text_encoder', weights, paths, device, before_large_leaf=_before_large_leaf)
    logging.getLogger('modiff').info(
        'Windows FP8r Accelerate pread text encoder: %s tensors, %s bytes, tied alias, zero tensor cache',
        len(weights), model._modiff_stream_placement['diskBytes'],
    )
    return model
