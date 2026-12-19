"""Shared bounds for private FLUX.3 Klein qualification on a single local device."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

from modiff.safetensors_streaming import snapshot_component_file


LEAF_BYTES = 151936 * 2560 * 2  # BF16 token embeddings, also the tied output head.


def require_graph(graph, *, platform, side, max_sequence, prompt_bytes):
    from modiff.native_component_lora import _literal

    hints = graph.get('runtimeHints') or {}
    nodes, paths = graph.get('nodes', {}), graph.get('paths', [])
    if (hints.get('resourceMode') != 'expert' or {'workflowAutoPlan', 'autoResourcePlan', 'resourcePlan'} & hints.keys()
            or graph.get('loops') or getattr(graph, 'overrides', None)
            or len(nodes) != 5 or not all(isinstance(key, str) and key for key in nodes)
            or len(paths) != 1 or len(paths[0]) != 5 or set(paths[0]) != nodes.keys()):
        raise ValueError(f'{platform} qualification needs one Expert text-to-image path without overrides.')
    loader, encoder, sampler, decoder, preview = paths[0]
    stages = ['ModelsLoader', 'EncodePrompt', 'Denoise', 'DecodeLatents', 'Preview']
    widgets = {
        (loader, 'refresh_pipeline_identity_button'): ('ui_button', None),
        (preview, 'preview'): ('ui_image', 'output'),
    }
    fields = {
        encoder: {'prompt', 'max_sequence_length', 'text_encoder_out_layers', 'guider', 'layout_conditioning',
                  'prompt_input', 'reference_binding', 'text_encoders'},
        sampler: {'embeddings', 'height', 'image_cond_latents', 'num_images_per_prompt', 'num_inference_steps',
                  'reference_binding', 'scheduler', 'seed', 'unet', 'width'},
        decoder: {'latents', 'vae'},
        preview: {'device', 'export', 'image', 'preview', 'vae'},
    }
    edges = {
        (encoder, 'text_encoders'): (loader, 'text_encoders'),
        (sampler, 'embeddings'): (encoder, 'embeddings'),
        (sampler, 'unet'): (loader, 'unet_out'),
        (sampler, 'scheduler'): (loader, 'scheduler'),
        (decoder, 'latents'): (sampler, 'latents'),
        (decoder, 'vae'): (loader, 'vae_out'),
        (preview, 'image'): (decoder, 'images'),
    }
    params = {}
    for key, action in zip(paths[0], stages, strict=True):
        module = 'modules.Image' if key == preview else 'modules.ModularDiffusers'
        if (nodes[key]['module'], nodes[key]['action']) != (module, action):
            raise ValueError(f'{platform} qualification needs the exact native stage sequence.')
        params[key] = nodes[key]['params']
        if key in fields and params[key].keys() - fields[key]:
            raise ValueError(f'{platform} qualification encountered an unreviewed stage control.')
        for name, field in params[key].items():
            # WebServer.execute_node omits UI widgets, wraps spawned inputs
            # in lists and reads only explicit values for unwired controls.
            if not isinstance(field, dict) or field.get('spawn'):
                raise ValueError(f'{platform} qualification requires ordinary single inputs.')
            if str(field.get('display', '')).startswith('ui_'):
                if (field.get('sourceId') is not None
                        or widgets.get((key, name)) != (field['display'], field.get('sourceKey'))):
                    raise ValueError(f'{platform} qualification encountered an unexpected UI widget.')
                continue
            if field.get('sourceId') is not None:
                if edges.pop((key, name), None) != (field['sourceId'], field.get('sourceKey')):
                    raise ValueError(f'{platform} qualification forbids additional or redirected wires.')
            elif field.get('sourceKey') is not None:
                raise ValueError(f'{platform} qualification encountered an incomplete wire.')
            elif 'value' not in field and field.get('default') is not None:
                raise ValueError(f'{platform} qualification needs an explicit value for {action}.{name}.')
    prompt = _literal(params[encoder], 'prompt')
    seed = _literal(params[sampler], 'seed')
    # Edited Studio seed fields can arrive as decimal strings. Validate the
    # same uint32 range without rewriting the stored or submitted workflow.
    if type(seed) is str and len(seed) <= 10 and seed.isascii() and seed.isdecimal():
        seed = int(seed)
    if (edges or type(prompt) is not str or not 1 <= len(prompt.encode()) <= prompt_bytes
            or type(seed) is not int or not 0 <= seed <= 4294967295
            or _literal(params[preview], 'vae') is not None
            or _literal(params[encoder], 'text_encoder_out_layers') != list(range(4, 33, 4))
            or any(type(_literal(params[node], field)) is not int or _literal(params[node], field) != value
                   for node, field, value in ((encoder, 'max_sequence_length', max_sequence), (sampler, 'height', side),
                                              (sampler, 'width', side), (sampler, 'num_images_per_prompt', 1),
                                              (sampler, 'num_inference_steps', 16)))
            or any(_literal(params[node], field) is not None
                   for node, fields in ((encoder, ('prompt_input', 'guider', 'layout_conditioning', 'reference_binding')),
                                        (sampler, ('image_cond_latents', 'reference_binding')))
                   for field in fields)):
        raise ValueError(f'{platform} qualification requires one {side}×{side} image, 16 steps and a short prompt.')


@lru_cache(maxsize=22)
def _verified_digest(path, identity):
    from modiff.controlled_artifacts import _sha256_file

    return _sha256_file(path)


def verify_files(snapshot, files, *, manifest_digest, total_bytes, platform, format_name):
    """Bind every permitted file to the reviewed digest, including small tokenizer assets."""
    from modiff.artifact_weight_memory import _snapshot_file

    manifest = {}
    for relative in files:
        folder, _, filename = relative.rpartition('/')
        if relative == 'variants/fp8r/model.safetensors':
            path = _snapshot_file(snapshot / relative, snapshot)
        else:
            path = snapshot_component_file(snapshot, folder or None, filename)
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        if not 0 < stat.st_size <= total_bytes:
            raise ValueError(f'{platform} qualification found an invalid artifact size.')
        manifest[relative] = [stat.st_size, _verified_digest(path, identity)]
    encoded = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(encoded).hexdigest() != manifest_digest:
        raise ValueError(f'{platform} qualification requires the exact reviewed Klein {format_name} files.')


def attach_mapped_weights(model, name, weights, paths, device, *, before_large_leaf):
    """Use the original read-only source shards, never a second disk copy."""
    import torch
    from accelerate import cpu_offload
    from modiff.safetensors_leaf_map import SafetensorsLeafMap
    from modiff.safetensors_streaming import dispose_streamed_component

    if name == 'transformer':
        if tuple(model._keep_in_fp32_modules or ()) != ('norm_q', 'norm_k'):
            raise ValueError('The reviewed Klein normalization policy changed.')
        for path, module in model.named_modules():
            if path.split('.')[-1] in model._keep_in_fp32_modules:
                module.float()
    params = dict(model.named_parameters(remove_duplicate=False))
    if any(not p.is_meta or p.dtype != (torch.float32 if name == 'transformer'
           and key.endswith(('.norm_q.weight', '.norm_k.weight')) else torch.bfloat16)
           for key, p in params.items()):
        raise ValueError('Unexpected Klein component materialization or parameter precision.')
    aliases = {}
    if name == 'text_encoder':
        if (model.config.tie_word_embeddings is not True or 'lm_head.weight' in weights
                or 'model.language_model.embed_tokens.weight' not in weights):
            raise ValueError('Expected the original tied Qwen3-VL token embeddings.')
        aliases['lm_head.weight'] = 'model.language_model.embed_tokens.weight'
    mapped = SafetensorsLeafMap(weights, paths, params, aliases=aliases)
    leaves = [(module, sum(p.nbytes for p in module.parameters(recurse=False))) for module in model.modules()]
    if max(size for _, size in leaves) > LEAF_BYTES:
        raise ValueError('Klein leaf exceeds its reviewed working-memory bound.')
    handles = model._modiff_leaf_handles = []
    try:
        cpu_offload(model.eval(), execution_device=torch.device(device), state_dict=mapped)
        for module, size in leaves:
            if size >= 8 * 1024**2:
                handles.append(module.register_forward_pre_hook(before_large_leaf))
        model._modiff_stream_placement = {
            'cacheLimitBytes': 0, 'plannedRamBytes': None, 'ramBytes': 0, 'ramTensorCount': 0,
            'diskBytes': mapped.disk_bytes, 'diskTensorCount': len(weights),
        }
        model._modiff_ssd_streamed = True
        return model
    except BaseException:
        dispose_streamed_component(model)
        raise
