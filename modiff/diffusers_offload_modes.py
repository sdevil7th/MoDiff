"""Torch-free public constants for Diffusers residency planning."""

from collections.abc import Mapping

OFFLOAD_MODE_NONE = "none"
OFFLOAD_MODE_MODEL_CPU = "model_cpu"
OFFLOAD_MODE_SEQUENTIAL_CPU = "sequential_cpu"
OFFLOAD_MODE_GROUP_CPU = "group_cpu"
OFFLOAD_MODE_GROUP_DISK = "group_disk"
OFFLOAD_MODE_AUTO_CPU = "auto_cpu"

OFFLOAD_MODE_OPTIONS = [
    OFFLOAD_MODE_NONE,
    OFFLOAD_MODE_MODEL_CPU,
    OFFLOAD_MODE_SEQUENTIAL_CPU,
    OFFLOAD_MODE_GROUP_CPU,
    OFFLOAD_MODE_GROUP_DISK,
]
OFFLOAD_MODE_LEGACY_OPTIONS = [OFFLOAD_MODE_AUTO_CPU, *OFFLOAD_MODE_OPTIONS]


def disk_quantization_issue(offload_mode, quantizer):
    """Explain a pinned Diffusers disk-hook incompatibility without importing optional providers."""
    if offload_mode != OFFLOAD_MODE_GROUP_DISK:
        return None
    method = getattr(quantizer, "quant_method", None)
    if (isinstance(quantizer, str) and quantizer == "quanto_float8") or (
            method == "quanto" and getattr(quantizer, "weights_dtype", None) == "float8"):
        provider = "Quanto FP8"
    elif method == "torchao" or (isinstance(quantizer, str) and quantizer.startswith("torchao_")):
        provider = "TorchAO"
    else:
        return None
    return (f"{provider} weights cannot be streamed to SSD with the installed Diffusers group-offload hooks. "
            "Choose unquantized weights for SSD offload, or a resident quantized model that fits this GPU.")


def packed_transformer_disk_provider(offload_mode, config):
    """The execution-recipe stage knows the provider and component, but not the model yet."""
    mapping = getattr(config, "quant_mapping", config)
    if offload_mode != OFFLOAD_MODE_GROUP_DISK or not isinstance(mapping, Mapping) or set(mapping) != {"transformer"}:
        return None
    quantizer = mapping["transformer"]
    method = getattr(quantizer, "quant_method", None)
    if method == "quanto" and getattr(quantizer, "weights_dtype", None) == "float8":
        return "quanto"
    if method == "torchao":
        config_type = type(getattr(quantizer, "quant_type", None))
        if (config_type.__name__, config_type.__module__) == ("Float8WeightOnlyConfig", "torchao.quantization.quant_api"):
            return "torchao"
    return None


def validate_disk_quantizers(offload_mode, config, *, components=None):
    """Only components actually assigned to disk must pass the hook's storage contract."""
    mapping = getattr(config, "quant_mapping", config)
    if offload_mode != OFFLOAD_MODE_GROUP_DISK or not isinstance(mapping, Mapping):
        return
    for name, quantizer in mapping.items():
        if components is None or name in components:
            issue = disk_quantization_issue(offload_mode, quantizer)
            if issue:
                raise ValueError(f"{name}: {issue}")
