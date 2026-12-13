"""Bounded SDPA checks for the active worker. Importing this module never loads Torch."""

import re
import warnings
from contextlib import nullcontext


_PROVIDER_OPS = {
    "aten::_scaled_dot_product_flash_attention": "_native_flash",
    "aten::_flash_attention_forward": "_native_flash",
    "aten::_scaled_dot_product_cudnn_attention": "_native_cudnn",
    "aten::_cudnn_attention_forward": "_native_cudnn",
    "aten::_scaled_dot_product_efficient_attention": "_native_efficient",
    "aten::_efficient_attention_forward": "_native_efficient",
    "aten::_scaled_dot_product_attention_math_for_mps": "_native_math",
    "aten::_scaled_dot_product_attention_math": "_native_math",
    "aten::_scaled_dot_product_flash_attention_for_cpu": "cpu_flash",
}


def classify_sdpa_operators(names):
    """Return only providers directly identified by the observed operators."""
    return sorted({_PROVIDER_OPS[name] for name in names if name in _PROVIDER_OPS})


def preflight_required_attention(backend, device, model_type):
    """Reject an impossible Modular GPU policy before touching resident or disk weights."""
    if backend in ('_native_flash', '_native_cudnn'):
        from modules.DiffusersRuntime.main import require_attention_backend
        require_attention_backend(backend, device=device, model_type=model_type)


def normalize_attention_device(device):
    # MoDiff's device registry emits cpu:0. Torch's CPU allocator is unindexed.
    if device == "cpu:0":
        return "cpu"
    if device in ("mps", "mps:0"):
        return "mps"
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]?))?", device):
        raise ValueError("Choose a CPU, MPS or CUDA/ROCm device available in this worker.")
    return device


def probe_device_attention(device_name):
    device_name = normalize_attention_device(device_name)
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    device = torch.device(device_name)
    accelerator = device.type == "cuda"
    metal = device.type == "mps"
    if metal and not torch.backends.mps.is_available():
        raise ValueError("This worker has no available Apple MPS device.")
    if accelerator:
        if not torch.cuda.is_available():
            raise ValueError("This worker has no CUDA or ROCm device.")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError("The selected GPU is unavailable in this worker.")
        device = torch.device("cuda", index)

    # A private generator keeps a device check independent of workflow RNG.
    dtype = torch.float16 if accelerator else torch.float32
    generator = torch.Generator(device="cpu").manual_seed(121)
    shape = (1, 8, 256, 64)
    q, k, v = [
        torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
        for _ in range(3)
    ]
    mask = torch.zeros((1, 1, 256, 256), dtype=dtype, device=device)
    mask[..., ::7] = -5
    choices = [("auto", None)]
    if accelerator:
        choices.extend([("_native_flash", SDPBackend.FLASH_ATTENTION), ("_native_cudnn", SDPBackend.CUDNN_ATTENTION)])
    cases = []
    with torch.inference_mode():
        for bias in (None, mask):
            with sdpa_kernel(SDPBackend.MATH):
                # MPS does not use CUDA's backend selector. Compare against an
                # independent CPU math path rather than the same Metal operation.
                if metal:
                    reference = scaled_dot_product_attention(
                        q.cpu(), k.cpu(), v.cpu(), attn_mask=None if bias is None else bias.cpu()
                    )
                else:
                    reference = scaled_dot_product_attention(q, k, v, attn_mask=bias)
            for requested, backend in choices:
                result = {"requested": requested, "masked": bias is not None, "status": "unavailable",
                          "providers": [], "matchesMath": None, "reason": ""}
                cases.append(result)
                selection = sdpa_kernel(backend) if backend is not None else nullcontext()
                try:
                    with warnings.catch_warnings(record=True) as notices, selection:
                        warnings.simplefilter("always", UserWarning)
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
                            output = scaled_dot_product_attention(q, k, v, attn_mask=bias)
                        providers = classify_sdpa_operators(event.key for event in trace.key_averages())
                        matches = torch.allclose(output.cpu() if metal else output, reference, rtol=.01, atol=.002)
                except torch.OutOfMemoryError:
                    result.update(status="failed", reason="The worker had insufficient memory for the check.")
                    continue
                except (RuntimeError, NotImplementedError) as exc:
                    if requested == "_native_flash" and not torch.version.hip and not torch.backends.cuda.is_flash_attention_available():
                        reason = "This Torch build does not include native FlashAttention."
                    elif requested == "_native_cudnn" and torch.version.hip:
                        reason = "NVIDIA cuDNN is unavailable on ROCm."
                    elif bias is not None and any("attn_mask" in str(item.message) for item in notices):
                        reason = "This provider declined the tested additive attention mask."
                    elif backend and ("no available kernel" in str(exc).lower() or isinstance(exc, NotImplementedError)):
                        reason = "This provider could not execute the reference input on this worker."
                    else:
                        result["status"] = "failed"
                        reason = "The worker could not complete the attention calculation or its trace."
                    result["reason"] = reason
                    continue
                result.update(providers=providers, matchesMath=matches)
                if not matches:
                    result.update(status="failed", reason="The output differs from the math reference.")
                elif not providers or (backend and providers != [requested]):
                    result.update(status="failed", reason="The calculation completed but its provider could not be verified.")
                else:
                    result["status"] = "passed"
    return {
        "scope": "device_probe", "device": str(device), "deviceName": torch.cuda.get_device_name(device) if accelerator else ("Apple MPS" if metal else "CPU"),
        "dtype": str(dtype).removeprefix("torch."), "shape": list(shape), "torchVersion": str(torch.__version__),
        "cases": cases,
    }


def optional_attention_check(device_name):
    """Expose optional acceleration failures without failing ordinary setup."""
    try:
        return probe_device_attention(device_name)
    except ValueError as exc:
        return {"scope": "device_probe", "device": device_name, "cases": [], "error": str(exc)}
    except (ImportError, RuntimeError) as exc:
        return {"scope": "device_probe", "device": device_name, "cases": [],
                "error": f"Attention check unavailable ({type(exc).__name__})."}
