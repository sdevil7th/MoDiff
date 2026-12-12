"""Explicit opt-in inputs for reviewed ordinary image pipeline calls.

No reflective kwargs forwarding: this allow-list is checked against the pinned
upstream source in tests. Omitted inputs keep existing workflow behavior. Tensor
shape compatibility stays with the actual upstream consumer, not JSON coercion.
"""
from __future__ import annotations

import math
from typing import Any
from .image_prompt_adapter import IP_ADAPTER_INPUTS


_COMMON = ('num_images_per_prompt', 'sigmas', 'generator', 'latents', 'prompt_embeds')
_FLUX1 = (*_COMMON, 'prompt_2', 'pooled_prompt_embeds', 'joint_attention_kwargs')
_NEGATIVE = ('negative_prompt_2', 'negative_prompt_embeds', 'negative_pooled_prompt_embeds')
_FLUX2 = (*_COMMON, 'text_encoder_out_layers', 'attention_kwargs')
PIPELINE_CALL_INPUTS = {
    'QwenImage21Pipeline': ('num_images_per_prompt', 'sigmas', 'generator', 'latents', 'use_kv_cache'),
    'FluxPipeline': (*_FLUX1, *_NEGATIVE, *IP_ADAPTER_INPUTS),
    'FluxImg2ImgPipeline': (*_FLUX1, *_NEGATIVE, *IP_ADAPTER_INPUTS),
    'FluxInpaintPipeline': (*_FLUX1, *_NEGATIVE, 'masked_image_latents', *IP_ADAPTER_INPUTS),
    'FluxKontextPipeline': (*_FLUX1, *_NEGATIVE, 'max_area', '_auto_resize', *IP_ADAPTER_INPUTS),
    'FluxKontextInpaintPipeline': (*_FLUX1, *_NEGATIVE, 'image_reference', 'max_area', '_auto_resize', *IP_ADAPTER_INPUTS),
    'FluxFillPipeline': (*_FLUX1, 'masked_image_latents'),
    'FluxControlPipeline': _FLUX1,
    'FluxControlImg2ImgPipeline': _FLUX1,
    'FluxControlInpaintPipeline': (*_FLUX1, 'masked_image_latents'),
    'FluxControlNetPipeline': (*_FLUX1, *_NEGATIVE, *IP_ADAPTER_INPUTS, 'control_mode'),
    'FluxControlNetImg2ImgPipeline': (*_FLUX1, 'control_mode'),
    'FluxControlNetInpaintPipeline': (*_FLUX1, 'masked_image_latents', 'control_mode'),
    'Flux2Pipeline': (*_FLUX2, 'caption_upsample_temperature'),
    'Flux2KleinPipeline': (*_FLUX2, 'negative_prompt_embeds'),
    'Flux2KleinInpaintPipeline': (*_FLUX2, 'negative_prompt_embeds', 'image_reference'),
    'Flux2KleinKVPipeline': _FLUX2,
    'FluxReduxPipeline': ('prompt_embeds_scale', 'pooled_prompt_embeds_scale',
                          'prompt_2', 'prompt_embeds', 'pooled_prompt_embeds'),
}

# Materialize reviewed native defaults at dispatch so receipts describe the
# actual choice even when an older workflow has no corresponding input field.
CALL_INPUT_DEFAULTS = {'QwenImage21Pipeline': {'use_kv_cache': True}}

# Append-only presentation revisions allow old saved contracts without admitting
# arbitrary partial field maps or changing any historical execution values.
CALL_INPUT_ADDITIONS = (
    frozenset({'prompt_embeds_scale', 'pooled_prompt_embeds_scale'}),
    frozenset({'joint_attention_kwargs', 'attention_kwargs'}),
    frozenset({'output_type', 'latents_out'}),
    frozenset(IP_ADAPTER_INPUTS),
    frozenset({'control_mode'}),
    frozenset({'use_kv_cache'}),
)

_TENSORS = {
    'latents': 'tensor', 'prompt_embeds': 'tensor', 'pooled_prompt_embeds': 'tensor',
    'negative_prompt_embeds': 'tensor', 'negative_pooled_prompt_embeds': 'tensor',
    'masked_image_latents': 'tensor',
}
_TYPES = {
    **_TENSORS, 'generator': 'generator', 'prompt_2': 'text', 'negative_prompt_2': 'text',
    'num_images_per_prompt': 'int', 'sigmas': 'float', 'text_encoder_out_layers': 'int',
    'caption_upsample_temperature': 'float', 'max_area': 'int', '_auto_resize': 'bool',
    'image_reference': 'image',
    'prompt_embeds_scale': 'float', 'pooled_prompt_embeds_scale': 'float',
    'joint_attention_kwargs': 'object', 'attention_kwargs': 'object',
    'ip_adapter_image': 'image', 'negative_ip_adapter_image': 'image',
    'ip_adapter_image_embeds': 'tensor', 'negative_ip_adapter_image_embeds': 'tensor',
    'control_mode': 'int',
    'use_kv_cache': 'bool',
}
CALL_INPUT_PARAMS = {
    name: {
        'label': name.replace('_', ' ').strip().title(), 'type': kind,
        'display': 'input', 'hidden': True,
        'description': 'Optional upstream input. Leave disconnected to preserve the current call defaults.',
    }
    for name, kind in _TYPES.items()
}
CALL_INPUT_PARAMS['use_kv_cache'] = {
    'label': 'Reuse attention context', 'type': 'bool', 'hidden': True,
    'description': 'Prefill fixed prompt and reference context once, then reuse it during denoising. '
                   'Uses extra memory. Changing this setting can change reduced-precision outputs. '
                   'The cache belongs to one generation and is never shared with another request.',
}


def _number(value: Any, field: str, lower: float, upper: float, *, integer: bool = False):
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError
        numeric = float(value)
        if not math.isfinite(numeric) or not lower <= numeric <= upper or (integer and not numeric.is_integer()):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f'{field} must be a finite {"integer" if integer else "number"} between {lower:g} and {upper:g}.') from None
    return int(numeric) if integer else numeric


def normalize_call_inputs(pipeline_class: str, values: dict[str, Any]) -> dict[str, Any]:
    allowed = PIPELINE_CALL_INPUTS.get(pipeline_class, ())
    selected = {
        **CALL_INPUT_DEFAULTS.get(pipeline_class, {}),
        **{key: values[key] for key in CALL_INPUT_PARAMS if values.get(key) is not None},
    }
    unsupported = selected.keys() - set(allowed)
    if unsupported:
        raise ValueError(f'{pipeline_class} does not support optional input(s): {", ".join(sorted(unsupported))}. Disconnect these inputs or choose a compatible pipeline.')
    result = {}
    for key, value in selected.items():
        if key in ('prompt_2', 'negative_prompt_2'):
            if not isinstance(value, str) and not (isinstance(value, list) and 1 <= len(value) <= 8 and all(isinstance(item, str) for item in value)):
                raise ValueError(f'{key} must be text or a list of 1–8 prompt strings.')
            result[key] = list(value) if isinstance(value, list) else value
        elif key == 'num_images_per_prompt':
            result[key] = _number(value, key, 1, 8, integer=True)
        elif key == 'control_mode':
            if isinstance(value, (tuple, list)):
                if not 1 <= len(value) <= 4:
                    raise ValueError('control_mode requires 1–4 per-condition mode IDs.')
                result[key] = [None if item is None else _number(item, key, -1, 255, integer=True) for item in value]
            else:
                result[key] = _number(value, key, 0, 255, integer=True)
        elif key in ('joint_attention_kwargs', 'attention_kwargs'):
            # Data-only upstream arguments; never inject processors, callbacks,
            # or mutable KV execution state through a graph input.
            if not isinstance(value, dict) or value.keys() - {'scale', 'attention_mask'}:
                raise ValueError(f'{key} must contain only reviewed scale and attention_mask keys.')
            options = {'scale': _number(value['scale'], f'{key}.scale', -100, 100)} if 'scale' in value else {}
            if 'attention_mask' in value:
                if pipeline_class == 'Flux2KleinKVPipeline':
                    raise ValueError('Flux2KleinKVPipeline does not apply attention_mask during reference KV caching. Disconnect the mask or choose ordinary Klein.')
                from modiff.attention_arguments import validate_attention_mask
                options['attention_mask'] = validate_attention_mask(value['attention_mask'], f'{key}.attention_mask')
            result[key] = options
        elif key in ('prompt_embeds_scale', 'pooled_prompt_embeds_scale'):
            if isinstance(value, (list, tuple)):
                if not 1 <= len(value) <= 8:
                    raise ValueError(f'{key} must be a finite scale or 1–8 per-reference scales.')
                result[key] = [_number(item, key, -100, 100) for item in value]
            else:
                result[key] = _number(value, key, -100, 100)
        elif key == 'sigmas':
            if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 100:
                raise ValueError('sigmas must be a list of 1–100 finite descending noise levels.')
            sigmas = [_number(item, key, 0, 1) for item in value]
            if any(first <= second for first, second in zip(sigmas, sigmas[1:])):
                raise ValueError('sigmas must be strictly descending.')
            result[key] = sigmas
        elif key == 'text_encoder_out_layers':
            if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 128:
                raise ValueError('text_encoder_out_layers must be a nonempty bounded list of layer indices.')
            result[key] = [_number(item, key, -128, 128, integer=True) for item in value]
        elif key == 'max_area':
            result[key] = _number(value, key, 4096, 16 * 1024 * 1024, integer=True)
        elif key == 'caption_upsample_temperature':
            result[key] = _number(value, key, 0, 10)
        elif key in ('_auto_resize', 'use_kv_cache'):
            if type(value) is not bool:
                raise ValueError(f'{key} must be a boolean.')
            result[key] = value
        elif key in _TENSORS or key == 'generator':
            import torch
            if key == 'generator':
                generators = value if isinstance(value, list) else [value]
                if not 1 <= len(generators) <= 8 or not all(isinstance(item, torch.Generator) for item in generators):
                    raise ValueError('generator must be a Torch Generator or list of 1–8 Generators, not a serialized object.')
            elif not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.device.type == 'meta' or not value.is_floating_point():
                raise ValueError(f'{key} must be a materialized floating-point Tensor.')
            elif key.endswith('prompt_embeds'):
                rank = 2 if 'pooled' in key else 3
                if value.ndim != rank or any(size <= 0 for size in value.shape):
                    raise ValueError(f'{key} must have {rank} nonempty dimensions.')
            result[key] = value
        else:
            # The action's existing media boundary validates image_reference.
            result[key] = value
    for prefix in ('', 'negative_'):
        embedding, pooled = f'{prefix}prompt_embeds', f'{prefix}pooled_prompt_embeds'
        if pooled in allowed and ((embedding in result) != (pooled in result)):
            raise ValueError(f'{embedding} and {pooled} must be connected together.')
        if pooled in result and result[embedding].shape[0] != result[pooled].shape[0]:
            raise ValueError(f'{embedding} and {pooled} must have matching batch sizes.')
    return result


def apply_call_inputs(options: dict[str, Any], target: dict[str, Any]) -> None:
    target.update(options)
    for prefix in ('', 'negative_'):
        if f'{prefix}prompt_embeds' in options:
            target[f'{prefix}prompt'] = None
            target.pop(f'{prefix}prompt_2', None)


def is_reviewed_direct_image_edit(adapter, pipeline):
    from modiff.model_artifact_catalog import catalog_revision

    reviewed_pipelines = {
        'DreamLiteMobilePipeline',
        'LatentConsistencyModelImg2ImgPipeline',
        'SanaSprintImg2ImgPipeline',
        'StableDiffusionImg2ImgPipeline',
        'StableDiffusionXLImg2ImgPipeline',
    }
    if (adapter.pipeline_class not in reviewed_pipelines
            or getattr(pipeline, '_modiff_image_mode', None) != 'edit_image'
            or getattr(pipeline, '_modiff_image_source', None) != 'hub'
            or getattr(pipeline, '_modiff_image_repo', None) != adapter.default_repo):
        return False
    revision = catalog_revision(adapter.default_repo)
    return revision is not None and getattr(pipeline, '_modiff_image_revision', None) == revision


def direct_image_accounting_fields(action, adapter, pipeline):
    """Pick the bounded field contract for the actual generic action and owner."""
    from modiff.execution_input_provenance import (
        CONDITIONAL_IMAGE_ACCOUNTING_FIELDS, DIRECT_IMAGE_EDIT_ACCOUNTING_FIELDS,
    )
    from modiff.model_artifact_catalog import catalog_revision

    if action == 'Generate':
        return CONDITIONAL_IMAGE_ACCOUNTING_FIELDS
    if action == 'Edit' and is_reviewed_direct_image_edit(adapter, pipeline):
        return DIRECT_IMAGE_EDIT_ACCOUNTING_FIELDS
    if (action == 'Inpaint'
            and adapter.pipeline_class in {'StableDiffusionInpaintPipeline', 'StableDiffusionXLInpaintPipeline'}
            and getattr(pipeline, '_modiff_image_mode', None) == 'inpaint'
            and getattr(pipeline, '_modiff_image_source', None) == 'hub'
            and getattr(pipeline, '_modiff_image_repo', None) == adapter.default_repo):
        revision = catalog_revision(adapter.default_repo)
        if revision is not None and getattr(pipeline, '_modiff_image_revision', None) == revision:
            return DIRECT_IMAGE_EDIT_ACCOUNTING_FIELDS
    return frozenset()


def restoration_inputs(values):
    """Report the effective pipeline + postprocessor, including mask-only defaults."""
    from modiff.builtin_media_evidence import media_identity

    actual = {key: values[key] for key in ("edit_size", "snapback")}
    if not actual["snapback"]:
        return actual
    advanced = bool(values.get("restoration_advanced"))
    actual["restoration_advanced"] = advanced
    mask = values.get("restoration_mask")
    if advanced or mask is not None:
        for key in ("restoration_threshold", "restoration_blur", "restoration_feather", "restoration_shading"):
            actual[key] = values[key]
    if mask is not None:
        try:
            actual["restoration_mask_sha256"] = media_identity(mask)["sha256"]
        except (MemoryError, TypeError, ValueError, OSError):
            # Never substitute an authored path or fail inference for optional evidence.
            actual["restoration_mask_sha256"] = None
    return actual


def record_image_call_inputs(node, values, call_kwargs, adapter, encoded_inputs=None, *, requested_inputs=None):
    """Capture effective bounded controls without claiming opaque RNG state.

    The adapter may consume text while preparing embeddings before dispatch.
    Supplied embeddings replace that text; supplied generators and custom
    schedules do not establish the saved seed or number of executed steps.
    """
    from modiff.execution_input_provenance import FIELD_NAMES
    from .main import IMAGE_ACTION_MODES

    effective = {**call_kwargs, **(encoded_inputs or {})}
    # Called after action validation: capture the selected runtime mode, never
    # an advisory graph/form label. Legacy shared-mode pipelines stay unknown.
    mode = getattr(values.get('pipeline'), '_modiff_image_mode', None)
    allowed = set(adapter.modes) & set(IMAGE_ACTION_MODES[node.class_name])
    effective['executed_task'] = mode if mode in allowed else (next(iter(allowed)) if len(allowed) == 1 else None)
    source_fields = {}
    for source, destination in (
        ('guidance_scale', adapter.guidance_parameter),
        ('guidance_scale_2', adapter.secondary_guidance_parameter),
    ):
        if destination and destination in call_kwargs:
            source_fields[destination] = source
    # These aliases retain the generic receipt field's existing meaning.
    for source, destination in (
        ('max_sequence_length', adapter.max_sequence_length_parameter),
        ('conditioning_scale', adapter.conditioning_scale_parameter),
    ):
        if destination and destination in call_kwargs:
            effective[source] = call_kwargs[destination]
    for prefix in ('', 'negative_'):
        if values.get(f'{prefix}prompt_embeds') is not None:
            effective[f'{prefix}prompt'] = None
            effective[f'{prefix}prompt_2'] = None
    effective['seed'] = values.get('seed') if values.get('generator') is None else None
    if call_kwargs.get('sigmas') is not None:
        effective['num_inference_steps'] = None
    # Explicit absence prevents stale saved controls or ancestor values from
    # being presented as the final consumer's effective controls.
    for key in values.keys() & FIELD_NAMES.keys():
        effective.setdefault(key, None)
    if node.class_name == 'Generate' and values.get('_applied_layout') and effective.get('prompt'):
        effective['layout_sha256'] = values['_applied_layout']
        source_fields['layout_sha256'] = 'layout_conditioning'
    if node.class_name == 'Edit' and adapter.supports_reference_snapback and 'snapback' in call_kwargs:
        effective.update(restoration_inputs(values))
        source_fields['restoration_mask_sha256'] = 'restoration_mask'
    node.record_generation_inputs(effective)
    node._execution_input_source_fields = source_fields
    if node.class_name == 'UnconditionalGenerate':
        # Account for the generic controls at this actual pipeline call. A
        # class label is not consumed by DDIM; its saved sentinel is evidence
        # of inactivity, never a claim that class_labels was passed.
        from .main import image_pipeline_contract
        consumed = {key: call_kwargs[key] for key in ('batch_size', 'num_inference_steps', 'output_type', 'eta')
                    if key in call_kwargs}
        consumed['seed'] = effective['seed']
        inactive = {}
        for field in ('eta', 'class_label'):
            call_field = 'class_labels' if field == 'class_label' else field
            if call_field in call_kwargs:
                consumed[field] = call_kwargs[call_field]
            else:
                inactive[field] = 'adapter-inactive'
        expected = image_pipeline_contract(adapter, effective['executed_task'])
        node.record_field_accounting(values, consumed=consumed, inactive=inactive,
                                     metadata={'image_contract': expected})
    elif not encoded_inputs and requested_inputs is not None:
        task = effective['executed_task']
        supported_tasks = {'Generate': 'text_to_image', 'Edit': 'edit_image', 'Inpaint': 'inpaint'}
        if task != supported_tasks.get(node.class_name):
            return
        fields = direct_image_accounting_fields(node.class_name, adapter, values['pipeline'])
        if fields:
            _record_direct_image_accounting(node, requested_inputs, values, call_kwargs, adapter, task=task,
                                            allowed=fields)


def _record_direct_image_accounting(node, requested, values, call_kwargs, adapter, *, task, allowed):
    # Observe only reviewed scalar controls and the actual PIL arguments at dispatch.
    from modiff.execution_input_provenance import decoded_image_projection
    from .main import image_pipeline_contract

    # Optional schedules, supplied state and other runtime inputs need their
    # own provenance. This boundary uses a node-created generator and PIL output.
    if (call_kwargs['output_type'] != 'pil' or values['use_guidance_scale_2']
            or any(values.get(key) is not None for key in CALL_INPUT_PARAMS)):
        return
    disabled_guidance = {'use_guidance_scale_2', 'guidance_scale_2'}
    aliases = {key: key for key in allowed
               - {'image_contract', 'seed'} - disabled_guidance}
    aliases.update(guidance_scale=adapter.guidance_parameter,
                   image_guidance_scale=adapter.image_guidance_parameter,
                   max_sequence_length=adapter.max_sequence_length_parameter)
    internal = {'generator', 'return_dict', 'callback_on_step_end', 'callback_on_step_end_tensor_inputs'}
    # The adapter fixes caption cleanup independently of graph controls.
    if adapter.clean_caption is not None and call_kwargs.get('clean_caption') is adapter.clean_caption:
        internal.add('clean_caption')
    image_ports = {'edit_image': ('image',), 'inpaint': ('image', 'mask_image')}.get(task, ())
    internal.update(image_ports)
    if call_kwargs.keys() - internal - set(aliases.values()):
        return
    input_projections = {}
    for port in image_ports:
        source = decoded_image_projection(call_kwargs.get(port), mask=port == 'mask_image')
        if source is None:
            return
        input_projections[port] = source
    consumed = {key: call_kwargs[argument] for key, argument in aliases.items()
                if key in requested and argument in call_kwargs}
    if 'seed' in requested:
        consumed['seed'] = call_kwargs['generator'].initial_seed()
    inactive_fields = (requested.keys() & allowed) - consumed.keys() - {'image_contract'}
    inactive = {key: 'feature-disabled' if key in disabled_guidance else 'adapter-inactive'
                for key in inactive_fields}
    node.record_field_accounting(requested, consumed=consumed, inactive=inactive,
                                 metadata={'image_contract': image_pipeline_contract(adapter, task)},
                                 input_projections=input_projections)
