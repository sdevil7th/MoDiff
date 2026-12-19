"""Pure native loader policy shared by inspection and component ownership.

Keep this module free of model-library imports: Auto inspects controls before
the executor is allowed to load weights or execute data suppliers.
"""

RUNTIME_POLICY_FIELDS = ('attention_backend', 'vae_slicing', 'vae_tiling', 'inpaint_compatibility', 'weight_loading_mode')
ROCM_BF16_VISION_MATH = 'modiff_rocm_bf16_vision_math_v1'


def requires_resident_upcast_vae(model_type):
    """SDXL changes VAE precision inside encode/decode, after hook installation."""
    return model_type == 'StableDiffusionXLModularPipeline'


def reviewed_reference_component_attention(model_type, workflow_id, *, rocm=False, bfloat16=False):
    """Exact reference-route policy; existing text/keyframe identities stay empty."""
    if (rocm is True and bfloat16 is True and workflow_id == 'ref2va'
            and model_type in {'MiniMaxH3ModularPipeline', 'PikaH3FlexModularPipeline'}):
        return {'text_encoder': ROCM_BF16_VISION_MATH}
    if (rocm is True and bfloat16 is True and workflow_id == 'image_conditioned'
            and model_type == 'MiniMaxH3ImageModularPipeline'):
        return {'text_encoder': ROCM_BF16_VISION_MATH}
    return {}


def normalize_modular_runtime_policy(
    attention_backend='inherit', vae_slicing=None, vae_tiling=None, inpaint_compatibility='native',
    weight_loading_mode='cpu',
):
    """Missing native controls inherit; explicit False remains a distinct policy."""
    if attention_backend is None or attention_backend == '':
        attention_backend = 'inherit'
    if not isinstance(attention_backend, str):
        raise TypeError('Native Modular attention must be a declared backend string.')
    if attention_backend not in {'inherit', 'auto', 'native', '_native_math', '_native_flash', '_native_cudnn'}:
        raise ValueError('Select a declared Modular attention provider or Automatic.')
    for name, value in (('vae_slicing', vae_slicing), ('vae_tiling', vae_tiling)):
        if value is not None and type(value) is not bool:
            raise TypeError(f'{name} must be an explicit boolean or unset.')
    if type(inpaint_compatibility) is not str or inpaint_compatibility not in {'native', 'whole_v1'}:
        raise ValueError("Qwen inpaint compatibility must be 'native' or 'whole_v1'.")
    policy = {'attention_backend': attention_backend, 'vae_slicing': vae_slicing, 'vae_tiling': vae_tiling}
    if inpaint_compatibility == 'whole_v1':
        policy['inpaint_compatibility'] = 'whole_v1'
    from modiff.native_weight_loading import normalize_weight_loading_mode

    # Missing/default CPU loading keeps historical ownership identities.
    if normalize_weight_loading_mode(weight_loading_mode) != 'cpu':
        policy['weight_loading_mode'] = weight_loading_mode
    return policy


def runtime_policy_from_settings(settings):
    """Project a plan/diagnostic onto the same policy the native loader uses."""
    return normalize_modular_runtime_policy(**{
        field: settings[field] for field in RUNTIME_POLICY_FIELDS if field in settings
    })
