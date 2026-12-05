"""Expose frozen Quanto FP8 storage to the native Diffusers disk hook on a fresh FLUX denoiser."""

import torch
from torch.nn.utils import parametrize


class _PackedWeight(torch.nn.Module):
    def right_inverse(self, weight):
        names, metadata = weight.__tensor_flatten__()
        if names != ["_data", "_scale"] or metadata["qtype"] != "qfloat8_e4m3fn":
            raise ValueError("Unsupported frozen Quanto FP8 weight layout.")
        self.weight_type = type(weight)
        self.metadata = metadata
        return weight._data, weight._scale

    def forward(self, data, scale):
        # Parametrizations register their originals as Parameters. Quanto's exporter
        # expects plain Tensor leaves. Detach shares the current storage after every onload.
        leaves = {"_data": data.detach(), "_scale": scale.detach()}
        return self.weight_type.__tensor_unflatten__(leaves, self.metadata, None, None)


def _preserve_quanto_state_dict(module, state, prefix, local_metadata):
    # QLinear's own state exporter already emits both tensors under their original keys.
    for name in ("original0", "original1"):
        state.pop(f"{prefix}parametrizations.weight.{name}")


def prepare_quanto_disk_transformer(transformer):
    from optimum.quanto import QLinear, qfloat8
    from optimum.quanto.tensor.weights.qbytes import WeightQBytesTensor

    layers = [module for module in transformer.modules() if isinstance(module, QLinear)]
    if not layers:
        raise ValueError("SSD offload requires a loaded FLUX transformer with frozen Quanto FP8 linear weights.")
    # Check all weights before changing their representation. Each layer owns the two
    # plain tensors for its entire lifetime. QLinear still calls its native quantized forward.
    seen = set()
    for layer in layers:
        weight = layer.weight
        if (
            type(weight) is not WeightQBytesTensor
            or weight.qtype != qfloat8
            or weight.requires_grad
            or parametrize.is_parametrized(layer)
            or id(weight) in seen
            or type(weight._data) is not torch.Tensor
            or type(weight._scale) is not torch.Tensor
        ):
            raise ValueError("SSD offload requires independent, frozen Quanto FP8 weights in the reviewed tensor layout.")
        seen.add(id(weight))
    for layer in layers:
        parametrize.register_parametrization(layer, "weight", _PackedWeight())
        layer.register_state_dict_post_hook(_preserve_quanto_state_dict)
    return len(layers)
