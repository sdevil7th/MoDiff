"""Present frozen weight-only TorchAO tensors to Diffusers' ordinary SSD group hooks."""

import torch
from torch.nn.utils import parametrize


def _export_native_weight(layer, state, prefix, local_metadata):
    # Diffusers' TorchAO quantizer owns checkpoint serialization. Give its
    # flattening routine the same tensor subclass as a resident model.
    originals = layer.parametrizations.weight
    for name, _ in originals.named_parameters(recurse=False):
        del state[f"{prefix}parametrizations.weight.{name}"]
    state[f"{prefix}weight"] = layer.weight.detach()


def prepare_torchao_disk_transformer(transformer):
    from torchao.quantization.quantize_.workflows.float8.float8_tensor import Float8Tensor
    from torchao.utils import TorchAOBaseTensor, unwrap_tensor_subclass

    layers = []
    seen = set()
    for layer in transformer.modules():
        weight = getattr(layer, "weight", None)
        if not isinstance(weight, TorchAOBaseTensor):
            continue
        if (not isinstance(layer, torch.nn.Linear) or type(weight) is not Float8Tensor
                or weight.qdata.dtype != torch.float8_e4m3fn or weight.requires_grad
                or id(weight) in seen or parametrize.is_parametrized(layer)):
            raise ValueError("SSD offload requires independent, frozen TorchAO FP8 weight-only linear layers.")
        layers.append(layer)
        seen.add(id(weight))
    if not layers:
        raise ValueError("No frozen TorchAO FP8 linear weights were loaded for SSD offload.")
    unwrap_tensor_subclass(transformer)
    for layer in layers:
        layer.register_state_dict_post_hook(_export_native_weight)
    return len(layers)
