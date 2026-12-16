"""Reviewed, opt-in single-file Diffusers components. This module never downloads weights."""

from __future__ import annotations

from dataclasses import dataclass

from modiff.model_artifact_catalog import catalog_artifact_file, read_model_artifact_catalog, require_catalog_revision


@dataclass(frozen=True)
class ComfyComponent:
    repo: str
    revision: str
    filename: str
    sha256: str
    byte_size: int
    base_repo: str
    base_revision: str
    component_class: str
    pipeline_class: str
    label: str
    formats: tuple[str, ...]

    def loader_fields(self):
        return dict(filename=self.filename, revision=self.revision, component_class=self.component_class,
                    config_model=self.base_repo, config_revision=self.base_revision,
                    subfolder="transformer", compute_dtype="bfloat16")

    def contract(self):
        return {
            "schemaVersion": 1, "artifactRepo": self.repo, "artifactRevision": self.revision,
            "filename": self.filename, "sha256": self.sha256, "byteSize": self.byte_size,
            "componentClass": self.component_class, "baseConfigRepo": self.base_repo,
            "baseConfigRevision": self.base_revision, "subfolder": "transformer", "computeDtype": "bfloat16",
        }


COMFY_COMPONENTS = {item.repo: item for item in (
    ComfyComponent(
        "Comfy-Org/Z-Image-Turbo", "6fc90a3b1b653e935a0d175e260736de25b84df5",
        "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
        "be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635", 6_201_001_296,
        "Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6",
        "ZImageTransformer2DModel", "ZImagePipeline", "Comfy INT8 ConvRot", ("int8_tensorwise",),
    ),
    ComfyComponent(
        "Comfy-Org/Qwen-Image", "1f12b17be14c89b026c51a91d67c32f84bb047bc",
        "split_files/diffusion_models/qwen_image_fp8mixed.safetensors",
        "0ee8375df948e428b5cee97b62f7311ab11a6085eb5b1918f66bfab047fedc18", 20_533_672_381,
        "Qwen/Qwen-Image", "75e0b4be04f60ec59a75f475837eced720f823b6",
        "QwenImageTransformer2DModel", "QwenImagePipeline", "Comfy FP8 mixed", ("float8_e4m3fn", "float8_e5m2"),
    ),
)}


def _reviewed(artifact: str) -> ComfyComponent:
    spec = COMFY_COMPONENTS.get(artifact) if isinstance(artifact, str) else None
    if spec is None or require_catalog_revision(spec.base_repo) != spec.base_revision:
        raise ValueError("Choose a reviewed Comfy component and its exact base revision.")
    return spec


def _download_contract(artifact):
    if artifact == "city96/FLUX.1-schnell-gguf":
        contract = catalog_artifact_file(artifact, "flux1-schnell-Q4_0.gguf")
        if not contract or require_catalog_revision(contract["baseConfigRepo"]) != contract["baseConfigRevision"]:
            raise ValueError("The reviewed GGUF component needs its exact base configuration.")
        return require_catalog_revision(artifact), contract["filename"], contract["baseConfigRepo"], contract["baseConfigRevision"]
    spec = _reviewed(artifact)
    return spec.revision, spec.filename, spec.base_repo, spec.base_revision


def base_files(artifact: str) -> tuple[str, ...]:
    """Keep the original transformer config, omit its replaced weight shards and shard index."""
    _, _, base_repo, base_revision = _download_contract(artifact)
    matches = [record for record in read_model_artifact_catalog()["downloadInventories"]
               if record["repo"] == base_repo and record["revision"] == base_revision]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous reviewed base inventory.")
    paths = tuple(item["path"] for item in matches[0]["files"]
                  if item["path"] in ("model_index.json", "transformer/config.json")
                  or item["path"].startswith(("scheduler/", "text_encoder/", "text_encoder_2/",
                                              "tokenizer/", "tokenizer_2/", "vae/")))
    required = {"model_index.json", "transformer/config.json", "text_encoder/config.json",
                "tokenizer/tokenizer_config.json", "vae/config.json", "scheduler/scheduler_config.json"}
    if base_repo == "black-forest-labs/FLUX.1-schnell":
        required.update({"text_encoder_2/config.json", "tokenizer_2/tokenizer_config.json"})
    if not required <= set(paths):
        raise ValueError("Incomplete reviewed base inventory.")
    return paths


def reviewed_download_selection(repo, revision, files, *, prequantized_component=None):
    """Scope a component or an explicitly requested base to one pinned file selection."""
    if prequantized_component is None and repo not in COMFY_COMPONENTS and repo != "city96/FLUX.1-schnell-gguf":
        return None
    artifact = repo if prequantized_component is None else prequantized_component
    pin, filename, base_repo, base_revision = _download_contract(artifact)
    if repo == artifact:
        expected_revision, expected_files = pin, [filename]
    elif repo == base_repo:
        expected_revision, expected_files = base_revision, list(base_files(artifact))
    else:
        raise ValueError("The requested pre-quantized component does not match this repository.")
    if revision not in (None, expected_revision) or (files and sorted(files) != sorted(expected_files)):
        raise ValueError("Select the exact reviewed component revision and files.")
    return {"revision": expected_revision, "downloadFiles": expected_files}


def _require_runtime():
    from modiff.optional_runtimes import DIFFUSERS_COMFY_RUNTIME_PROFILE_ID, OPTIONAL_RUNTIME_PROFILES
    from modiff.runtime_overlays import exact_diffusers_provider_available

    if not exact_diffusers_provider_available(DIFFUSERS_COMFY_RUNTIME_PROFILE_ID):
        profile = OPTIONAL_RUNTIME_PROFILES[DIFFUSERS_COMFY_RUNTIME_PROFILE_ID]
        if not profile.contract_for_target().activation_available:
            raise RuntimeError("Comfy weight loading is pending runtime qualification on this machine. "
                               "Use the original Diffusers base without a pre-quantized transformer.")
        raise RuntimeError("Activate the reviewed Diffusers and Comfy Kitchen provider and restart MoDiff first.")


def _bindings(spec):
    import diffusers
    from diffusers.quantizers.comfy.utils import ComfyLinear

    return getattr(diffusers, spec.component_class), diffusers.ComfyQuantizationConfig, ComfyLinear


def _check_layers(spec, model, packed_linear):
    """Inspect actual loaded layers, including ConvRot options stored in nested params."""
    import torch

    quantized = rotated = unquantized = False
    for layer in model.modules():
        if isinstance(layer, packed_linear):
            marker = getattr(layer.weight, "comfy_quant", {})
            if marker.get("format") not in spec.formats:
                raise ValueError("A quantized layer does not match the reviewed Comfy file format.")
            quantized = True
            if marker.get("convrot", marker.get("params", {}).get("convrot")) is True:
                rotated = True
        elif isinstance(layer, torch.nn.Linear) and layer.weight.dtype in (torch.bfloat16, torch.float32):
            unquantized = True
    if not quantized or not (rotated if "int8_tensorwise" in spec.formats else unquantized):
        raise ValueError(f"Expected {spec.label} quantized layers were not retained.")


def load_component(artifact, *, filename, revision, component_class, config_model, config_revision,
                   subfolder, compute_dtype):
    """Check file and base identities before handing a local alias to the official converter."""
    spec = _reviewed(artifact)
    if (filename != spec.filename or revision != spec.revision or component_class != spec.component_class
            or config_model not in (None, "", spec.base_repo) or config_revision not in (None, "", spec.base_revision)
            or subfolder != "transformer" or compute_dtype != "bfloat16"):
        raise ValueError("Choose the reviewed Comfy file, transformer class, base revision and BF16 compute dtype.")
    _require_runtime()
    import torch
    from modules.DiffusersRuntime.main import verify_cataloged_artifact_file
    from utils.huggingface import exact_cached_snapshot_path

    source = exact_cached_snapshot_path(spec.repo, spec.revision, spec.filename) / spec.filename
    base = exact_cached_snapshot_path(spec.base_repo, spec.base_revision, "transformer/config.json")
    verify_cataloged_artifact_file(source, spec.contract())
    model_type, config, packed_linear = _bindings(spec)
    model = model_type.from_single_file(
        str(source), config=str(base), subfolder="transformer", device="cpu", local_files_only=True,
        low_cpu_mem_usage=True, torch_dtype=torch.bfloat16, quantization_config=config(compute_dtype=torch.bfloat16),
    )
    _check_layers(spec, model, packed_linear)
    model._modiff_prequantized_component_contract = spec.contract()
    return {"component": model, "resolved_artifact": f"{artifact}@{revision}:{filename}", "quantization": spec.label}


def check_base(model, *, pipeline_class, base_repo, base_revision):
    """Never substitute a family default for a different base on a wired component."""
    contract = getattr(model, "_modiff_prequantized_component_contract", None)
    spec = _reviewed(contract.get("artifactRepo") if isinstance(contract, dict) else None)
    if (contract != spec.contract() or pipeline_class != spec.pipeline_class
            or base_repo != spec.base_repo or base_revision != spec.base_revision):
        raise ValueError("The transformer must match the reviewed Comfy component and exact base pipeline.")
    _require_runtime()
    return spec


def reviewed_component(model, *, pipeline_class, base_repo, base_revision):
    """Recheck a wired component before the ordinary image loader assembles the pipeline."""
    spec = check_base(model, pipeline_class=pipeline_class, base_repo=base_repo, base_revision=base_revision)
    model_type, _, packed_linear = _bindings(spec)
    if not isinstance(model, model_type):
        raise ValueError("The transformer must match the reviewed Comfy component class.")
    _check_layers(spec, model, packed_linear)
    from utils.huggingface import exact_cached_snapshot_path

    base = exact_cached_snapshot_path(base_repo, base_revision)
    for filename in base_files(spec.repo):
        if exact_cached_snapshot_path(base_repo, base_revision, filename) != base:
            raise ValueError("Install the complete Comfy base selection in a single managed snapshot.")
    return model
