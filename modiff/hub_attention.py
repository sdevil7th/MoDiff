"""Scoped use of reviewed Hugging Face attention variants by Diffusers.

Nothing here acquires code. Only a validated, explicitly activated local
overlay can provide an entry point. Use the stock Diffusers projections and
normalization. Intercept just the SDPA operation in the selected processor.
"""

from __future__ import annotations

from contextlib import contextmanager
import sys

from modiff.attention_observation import HUB_PROCESSOR_BACKENDS, scoped_attention_size_label


_TARGETS = {"metal_flash_hub": ("darwin", "mps", "Metal"), "aiter_flash_hub": ("linux", "cuda", "AMD AITER")}


def _check_device(provider, device):
    if provider not in HUB_PROCESSOR_BACKENDS:
        raise ValueError("Unknown Hub attention provider.")
    platform, kind, name = _TARGETS[provider]
    if sys.platform != platform or str(device) not in {kind, kind + ":0"}:
        raise ValueError(f"{name} requires its matching accelerator. Choose Automatic on this device.")


def validate_device(provider, device):
    _check_device(provider, device)
    from modiff.hub_kernel_artifacts import kernel_ready

    if not kernel_ready(provider):
        raise ValueError(
            f"Install and activate the reviewed {_TARGETS[provider][2]} kernel under Optional runtimes "
            "or choose Automatic."
        )


def availability(provider, device):
    """Do not import or probe accelerator code during discovery."""
    try:
        validate_device(provider, device)
    except ValueError as exc:
        return {"available": False, "reason": str(exc)}
    sizes = scoped_attention_size_label(provider)
    return {"available": True, "reason": f"Active Hub kernel for SD 1.5 FP16 text to image at {sizes}."}


def _flash_attention(operation, provider, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
    """Convert SDPA [batch,heads,tokens,width] to the reviewed fixed-length API."""
    from torch.nn import functional as F

    if (provider not in HUB_PROCESSOR_BACKENDS or attn_mask is not None or dropout_p != 0.0 or is_causal
            or kwargs or query.ndim != 4 or key.ndim != 4 or key.shape != value.shape
            or key.shape[:2] != query.shape[:2] or query.shape[-1] != key.shape[-1]
            or min(*query.shape, key.shape[2]) <= 0):
        raise ValueError("This Hub kernel accepts only standard unmasked SD 1.5 attention. Choose Automatic.")
    # The fixed attention interface supports only specific head widths.
    # Zero padding leaves QK unchanged. Scale by the *original* width and
    # trim the padded value channels so the projected output is unchanged.
    width = query.shape[-1]
    padded = {40: 64, 80: 80 if provider == "metal_flash_hub" else 128,
              160: 192 if provider == "metal_flash_hub" else 256}.get(width)
    if padded is None:
        raise ValueError("Unsupported attention head dimension. Choose Automatic.")

    def prepare(tensor):
        tensor = tensor.transpose(1, 2)
        if width != padded:
            tensor = F.pad(tensor, (0, padded - width))
        return tensor.contiguous()

    q, k, v = map(prepare, (query, key, value))
    result = operation(q, k, v, dropout_p=0.0, softmax_scale=width ** -0.5, causal=False)
    if result.shape != q.shape or result.dtype != q.dtype or result.device != q.device:
        raise RuntimeError("The selected Hub kernel returned an incompatible output.")
    return result[..., :width].transpose(1, 2)


@contextmanager
def hub_attention(unet, provider):
    """Require the selected kernel at each stock processor, then restore by identity."""
    import torch
    from diffusers.models.attention_processor import AttnProcessor2_0
    from modiff.hub_kernel_artifacts import load_kernel

    parameter = next(unet.parameters())
    _check_device(provider, parameter.device)
    saved = dict(unet.attn_processors)
    if (parameter.dtype != torch.float16 or unet.training or not saved
            or any(type(item) is not AttnProcessor2_0 for item in saved.values())):
        raise ValueError("Hub attention requires unmodified FP16 SD 1.5 processors. Choose Automatic.")
    operation = load_kernel(provider).flash_attn_func
    state = {"firstForwardObserved": False}
    calls = 0

    class LocalAttention(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            nonlocal calls
            if func is not torch.nn.functional.scaled_dot_product_attention:
                return func(*args, **(kwargs or {}))
            if torch.is_grad_enabled() or any(
                t.device != parameter.device or t.dtype != torch.float16 for t in args[:3]
            ):
                raise ValueError("Hub attention requires inference with resident FP16 inputs.")
            result = _flash_attention(operation, provider, *args, **(kwargs or {}))
            calls += 1
            return result

    class Processor(AttnProcessor2_0):
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
            before = calls
            with LocalAttention():
                output = super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs)
            if calls != before + 1:
                raise RuntimeError("Diffusers did not use the required Hub attention operation.")
            return output

    def verify_forward(_module, _inputs, _output):
        nonlocal calls
        if calls != len(saved):
            raise RuntimeError("Hub attention coverage is incomplete for this denoiser.")
        state["firstForwardObserved"] = True
        calls = 0

    hook = unet.register_forward_hook(verify_forward)
    try:
        unet.set_attn_processor({key: Processor() for key in saved})
        yield state
        if not state["firstForwardObserved"]:
            raise RuntimeError("The selected Hub kernel did not run.")
    finally:
        hook.remove()
        unet.set_attn_processor(saved.copy())
