"""Reviewed FLUX FP8 storage and placement shared by the ordinary and modular loaders."""

import sys

from modiff.model_artifact_catalog import require_catalog_revision


def supports_packed_disk(provider, model_id, pipeline_class, source, revision, dtype, device, device_map):
    import torch

    routes = {
        ("quanto", "black-forest-labs/FLUX.1-dev"): {"FluxPipeline", "FluxModularPipeline"},
        ("quanto", "black-forest-labs/FLUX.1-Fill-dev"): {"FluxFillPipeline"},
        ("torchao", "black-forest-labs/FLUX.1-Kontext-dev"): {"FluxKontextPipeline", "FluxKontextModularPipeline"},
    }
    return (
        pipeline_class in routes.get((provider, model_id), ())
        and source == "hub" and revision == require_catalog_revision(model_id)
        and dtype == torch.bfloat16 and sys.platform == "linux" and bool(torch.version.hip)
        and str(device) in {"cuda", "cuda:0"} and device_map in (None, "", "none", "cuda")
        and torch.cuda.is_available()
        and getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] == "gfx1151"
    )


def fp8_config(method, excluded=None):
    if method == "quanto_float8":
        from diffusers import QuantoConfig
        return QuantoConfig(weights_dtype="float8", modules_to_not_convert=excluded)
    if method == "torchao_float8":
        from diffusers import TorchAoConfig
        try:
            from torchao.quantization import Float8WeightOnlyConfig
        except ImportError as exc:
            raise RuntimeError("TorchAO FP8 requires the optional torchao quantization package.") from exc
        return TorchAoConfig(quant_type=Float8WeightOnlyConfig(), modules_to_not_convert=excluded)
    raise ValueError("Unknown FP8 provider.")


def prepare_packed_transformer(transformer, provider):
    if provider == "quanto":
        from modiff.quanto_disk import prepare_quanto_disk_transformer
        return prepare_quanto_disk_transformer(transformer)
    if provider == "torchao":
        from modiff.torchao_disk import prepare_torchao_disk_transformer
        return prepare_torchao_disk_transformer(transformer)
    raise ValueError("Unknown FP8 provider.")
