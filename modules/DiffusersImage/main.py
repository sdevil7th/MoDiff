import hashlib
import inspect
import logging
import math
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

from modiff.attention_observation import (
    HUB_PROCESSOR_BACKENDS, MPS_SLICE_4, SCOPED_ATTENTION_BACKENDS, SCOPED_ATTENTION_SIZES,
    record_attention_processor, sample_pipeline, scoped_attention_size_label,
)
from modiff.NodeBase import NodeBase
from modules.DiffusersImage.captions import caption_guide, scene_with_regions
from modules.DiffusersImage.call_inputs import (
    CALL_INPUT_ADDITIONS, CALL_INPUT_DEFAULTS, CALL_INPUT_PARAMS, PIPELINE_CALL_INPUTS, apply_call_inputs, normalize_call_inputs,
    direct_image_accounting_fields, record_image_call_inputs,
)
from modules.DiffusersImage.image_prompt_adapter import (
    attach_image_prompt_adapters, image_prompt_adapter_config,
    validate_image_prompt_adapters, validate_image_prompt_inputs, resolve_image_prompt_adapter_files,
)
from modules.DiffusersImage.control_components import (
    CONTROL_PIPELINES, control_component_config, load_control_components,
    normalize_control_inputs, validate_control_components,
)
from modiff.diffusers_offload import (
    DEFAULT_GROUP_COMPONENTS,
    OFFLOAD_MODE_GROUP_CPU,
    OFFLOAD_MODE_GROUP_DISK,
    OFFLOAD_MODE_MODEL_CPU,
    OFFLOAD_MODE_NONE,
    OFFLOAD_MODE_SEQUENTIAL_CPU,
    apply_pipeline_offload,
    normalize_offload_mode,
    offload_mode_param,
    reset_pipeline_device_map_for_runtime,
)
from modiff.diffusers_offload_modes import packed_transformer_disk_provider
from modiff.diffusers_packed_disk import fp8_config, prepare_packed_transformer, supports_packed_disk
from modiff.model_artifact_catalog import (
    IMMUTABLE_HUB_REVISION,
    pipeline_layout_issue,
    catalog_artifact_file,
    catalog_repository_pin,
    catalog_revision,
    require_catalog_revision,
)
from utils.huggingface import (
    cached_file_path,
    local_files_only,
    resolve_managed_hf_cache_file,
    validate_hf_repo_id,
)
from utils.torch_utils import DEFAULT_DEVICE, DEVICE_LIST, str_to_dtype

logger = logging.getLogger("modiff")

FLUX_SCHNELL_REPO = "black-forest-labs/FLUX.1-schnell"
FLUX_DEV_REPO = "black-forest-labs/FLUX.1-dev"
FLUX_DEV_FP8_REPO = "black-forest-labs/FLUX.1-dev-FP8"
FLUX_KREA_REPO = "black-forest-labs/FLUX.1-Krea-dev"
FLUX_KONTEXT_REPO = "black-forest-labs/FLUX.1-Kontext-dev"
FLUX_KONTEXT_NVFP4_REPO = "black-forest-labs/FLUX.1-Kontext-dev-NVFP4"
FLUX_FILL_REPO = "black-forest-labs/FLUX.1-Fill-dev"
FLUX_DEPTH_REPO = "black-forest-labs/FLUX.1-Depth-dev"
FLUX_CANNY_REPO = "black-forest-labs/FLUX.1-Canny-dev"
FLUX_CANNY_REPAIR_REPO = "fuliucansheng/FLUX.1-Canny-dev-diffusers"
FLUX_CONTROLNET_CANNY_REPO = "InstantX/FLUX.1-dev-Controlnet-Canny"
FLUX_REDUX_REPO = "black-forest-labs/FLUX.1-Redux-dev"
FLUX2_DEV_REPO = "black-forest-labs/FLUX.2-dev"
FLUX2_KLEIN_REPO = "black-forest-labs/FLUX.2-klein-4B"
FLUX2_KLEIN_KV_REPO = "black-forest-labs/FLUX.2-klein-9b-kv"
Z_IMAGE_REPO = "Tongyi-MAI/Z-Image-Turbo"
SDXL_BASE_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_TURBO_REPO = "stabilityai/sdxl-turbo"
SDXL_INSTRUCT_PIX2PIX_REPO = "diffusers/sdxl-instructpix2pix-768"
SDXL_CONTROLNET_CANNY_REPO = "diffusers/controlnet-canny-sdxl-1.0"
SDXL_T2I_ADAPTER_CANNY_REPO = "TencentARC/t2i-adapter-canny-sdxl-1.0"
HUNYUAN_DIT_DISTILLED_REPO = "Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers-Distilled"
HUNYUAN_DIT_CONTROLNET_CANNY_REPO = "Tencent-Hunyuan/HunyuanDiT-v1.2-ControlNet-Diffusers-Canny"
SD15_BASE_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD15_CONTROLNET_CANNY_REPO = "lllyasviel/control_v11p_sd15_canny"
SANA_REPO = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
SANA_SPRINT_REPO = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
PIXART_SIGMA_REPO = "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"
KANDINSKY3_REPO = "kandinsky-community/kandinsky-3"
LONGCAT_IMAGE_REPO = "meituan-longcat/LongCat-Image"
LONGCAT_IMAGE_EDIT_REPO = "meituan-longcat/LongCat-Image-Edit"
LUMINA_REPO = "Alpha-VLLM/Lumina-Next-SFT-diffusers"
LUMINA2_REPO = "Alpha-VLLM/Lumina-Image-2.0"
OMNIGEN_REPO = "Shitao/OmniGen-v1-diffusers"
OVIS_IMAGE_REPO = "ATH-MaaS/Ovis-Image-7B"
PRX_REPO = "Photoroom/prx-512-t2i-sft"
NUCLEUS_IMAGE_REPO = "NucleusAI/Nucleus-Image"
AURAFLOW_V03_REPO = "fal/AuraFlow-v0.3"
CHROMA1_HD_REPO = "lodestones/Chroma1-HD"
COGVIEW3_PLUS_REPO = "zai-org/CogView3-Plus-3B"
COGVIEW4_6B_REPO = "zai-org/CogView4-6B"
ERNIE_IMAGE_TURBO_REPO = "baidu/ERNIE-Image-Turbo"
GLM_IMAGE_REPO = "zai-org/GLM-Image"
JOYIMAGE_EDIT_REPO = "jdopensource/JoyAI-Image-Edit-Diffusers"
JOYIMAGE_EDIT_PLUS_REPO = "jdopensource/JoyAI-Image-Edit-Plus-Diffusers"
DREAMLITE_BASE_REPO = "carlofkl/DreamLite-base"
DREAMLITE_MOBILE_REPO = "carlofkl/DreamLite-mobile"
LCM_DREAMSHAPER_REPO = "SimianLuo/LCM_Dreamshaper_v7"
MARIGOLD_DEPTH_LCM_REPO = "prs-eth/marigold-depth-lcm-v1-0"
QWEN_IMAGE_2512_REPO = "Qwen/Qwen-Image-2512"
QWEN_IMAGE_2512_PREQUANTIZED_REPO = "unsloth/Qwen-Image-2512-unsloth-bnb-4bit"
QWEN_IMAGE_EDIT_REPO = "Qwen/Qwen-Image-Edit"
QWEN_IMAGE_EDIT_PLUS_REPO = "Qwen/Qwen-Image-Edit-2511"
QWEN_IMAGE_EDIT_PREQUANTIZED_REPO = "ovedrive/qwen-image-edit-4bit"
QWEN_IMAGE_LAYERED_REPO = "Qwen/Qwen-Image-Layered"
QWEN_IMAGE_CONTROLNET_REPO = "InstantX/Qwen-Image-ControlNet-Union"
DDPM_CIFAR10_REPO = "google/ddpm-cifar10-32"
CONSISTENCY_IMAGENET64_REPO = "openai/diffusers-cd_imagenet64_l2"
DEVICE_OPTIONS = list(DEVICE_LIST.keys())
_IMAGE_MODE_ORDER = (
    "unconditional_image",
    "depth_estimation",
    "text_to_image",
    "edit_image",
    "layer_decomposition",
    "control_edit_image",
    "multi_image_reference_edit",
    "inpaint",
    "control_inpaint",
    "outpaint",
    "control_image",
)
_IMAGE_MODEL_SOURCES = frozenset({"hub", "local"})
_MAX_IMAGE_INPUT_DIMENSION = 8192
_MAX_IMAGE_INPUT_PIXELS = 16 * 1024 * 1024
_MAX_IMAGE_OUTPUT_PIXELS = 2048 * 2048


@dataclass(frozen=True)
class ImagePipelineAdapter:
    pipeline_class: str
    modes: frozenset[str]
    default_repo: str
    compatible_repos: frozenset[str] = frozenset()
    artifact_pipeline_classes: tuple[str, ...] = ()
    runtime_pipeline_classes: tuple[str, ...] = ()
    upstream_pipeline_class: str | None = None
    safe_serialization_required: bool = False
    weight_variant: str | None = None
    legacy_cached_transformer_class: str | None = None
    component_dtype_overrides: tuple[tuple[str, str], ...] = ()
    prompt_embedding_dtype_component: str | None = None
    native_prompt_encoding: bool = False
    prompt_embedding_encoder_dtype: str | None = None
    prompt_embedding_mask_modes: frozenset[str] = frozenset()
    normalize_tiled_edit_latent_dtype: bool = False
    max_inference_steps: int = 100
    recommended_inference_steps: int | None = None
    evaluation_profile_id: str | None = None
    two_step_intermediate_timestep: bool = False
    min_output_side: int = 16
    max_output_side: int = 2048
    output_side_step: int = 16
    max_output_pixels: int = _MAX_IMAGE_OUTPUT_PIXELS
    max_output_aspect_ratio: int | None = None
    supports_structured_captions: bool = False
    supports_reference_snapback: bool = False
    packed_reference_attention: bool = False
    fixed_guidance_scale: float | None = None
    checkpoint_sample_sigmas: tuple[float, ...] = ()
    maximum_guidance_scale: float = 20.0
    minimum_image_guidance_scale: float = 0.0
    default_image_guidance_scale: float = 1.5
    guidance_parameter: str | None = "guidance_scale"
    secondary_guidance_parameter: str | None = None
    secondary_guidance_default: float = 3.5
    guidance_label: str = "Guidance"
    secondary_guidance_label: str = "Secondary Guidance"
    image_guidance_parameter: str | None = "image_guidance_scale"
    ignored_generation_parameters: frozenset[str] = frozenset()
    rejected_input_fields: tuple[str, ...] = ()
    multi_image_strategy: str = "list"
    image_parameter: str = "image"
    reference_prompt_placeholders: bool = False
    max_input_image_size: int | None = None
    resize_reference_to_output: bool = False
    preserve_explicit_outpaint_canvas: bool = False
    expand_feathered_outpaint_sampling_mask: bool = False
    returns_inpaint_crop: bool = False
    max_sequence_length: int = 512
    max_sequence_length_parameter: str = "max_sequence_length"
    max_reference_images: int = 1
    max_reference_pixels: int = _MAX_IMAGE_INPUT_PIXELS
    min_reference_aspect_ratio: float | None = None
    max_reference_aspect_ratio: float | None = None
    enable_prompt_rewrite: bool | None = None
    clean_caption: bool | None = None
    use_resolution_binning: bool | None = None
    cfg_trunc_ratio: float | None = None
    cfg_normalization: bool | None = None
    unconditional_optional_fields: tuple[str, ...] = ()
    conditioning_kind: str | None = None
    default_conditioning_repo: str | None = None
    conditioning_component_class: str | None = None
    conditioning_component_parameter: str | None = None
    conditioning_weight_variant: str | None = None
    control_image_parameter: str = "control_image"
    requires_rgb_control_image: bool = False
    conditioning_scale_parameter: str | None = None
    conditioning_config_requirements: tuple[tuple[str, int], ...] = ()
    pag_applied_layers: tuple[str, ...] = ()
    min_layers: int = 1
    max_layers: int = 1
    layer_resolutions: tuple[int, ...] = ()
    stage_adapter: str | None = None

    def __post_init__(self) -> None:
        if self.stage_adapter is not None and (type(self.stage_adapter) is not str or self.stage_adapter not in {
            'flux-redux-prior:v1', 'flux-fill-text:v1', 'flux-control-text-image:v1'
        }):
            raise ValueError('Image stages require a declared backend implementation.')
        if self.upstream_pipeline_class is not None and not self.upstream_pipeline_class:
            raise ValueError("An upstream image pipeline class cannot be blank.")
        if not 1 <= self.max_inference_steps <= 100:
            raise ValueError("Image adapters must bound inference steps between 1 and 100.")
        if self.recommended_inference_steps is not None and not 1 <= self.recommended_inference_steps <= self.max_inference_steps:
            raise ValueError("The recommended inference steps must fit the adapter's step range.")
        if self.checkpoint_sample_sigmas and len(self.checkpoint_sample_sigmas) != self.max_inference_steps:
            raise ValueError("The checkpoint sampling schedule must match the reviewed step count.")
        if type(self.two_step_intermediate_timestep) is not bool:
            raise ValueError("Intermediate-timestep policy must be an exact boolean.")
        if not 16 <= self.min_output_side <= self.max_output_side <= _MAX_IMAGE_INPUT_DIMENSION:
            raise ValueError("Image adapters must bound output sides between 16 and 8192.")
        if self.output_side_step not in {16, 32, 64}:
            raise ValueError("Image adapter output-side increments must be 16, 32, or 64 pixels.")
        if self.min_output_side % self.output_side_step or (
            self.max_output_side - self.min_output_side
        ) % self.output_side_step:
            raise ValueError("Image adapter output-side bounds must align to their declared increment.")
        if not self.min_output_side**2 <= self.max_output_pixels <= _MAX_IMAGE_INPUT_PIXELS:
            raise ValueError("Image adapters must declare a bounded output-pixel ceiling covering the minimum size.")
        if not 0.0 <= self.maximum_guidance_scale <= 50.0:
            raise ValueError("The maximum text guidance scale must be between 0 and 50.")
        if self.fixed_guidance_scale is not None and not 0.0 <= self.fixed_guidance_scale <= self.maximum_guidance_scale:
            raise ValueError("An exact text guidance scale must satisfy the reviewed adapter bounds.")
        if not 0.0 <= self.minimum_image_guidance_scale <= 20.0:
            raise ValueError("The minimum image guidance scale must be between 0 and 20.")
        if not self.minimum_image_guidance_scale <= self.default_image_guidance_scale <= 20.0:
            raise ValueError("The default image guidance scale must satisfy the reviewed adapter bounds.")
        if self.guidance_parameter is not None and not self.guidance_parameter:
            raise ValueError("A text guidance parameter cannot be blank.")
        if self.secondary_guidance_parameter is not None:
            if (self.secondary_guidance_parameter not in {"guidance_scale", "true_cfg_scale"}
                    or self.secondary_guidance_parameter == self.guidance_parameter):
                raise ValueError("Secondary guidance must declare a distinct reviewed upstream parameter.")
            if not 0.0 <= self.secondary_guidance_default <= 20.0:
                raise ValueError("Secondary guidance defaults must be bounded between zero and twenty.")
        if self.image_guidance_parameter is not None and not self.image_guidance_parameter:
            raise ValueError("An image guidance parameter cannot be blank.")
        if self.multi_image_strategy not in {
            "list",
            "always_list",
            "per_prompt_list",
            "stitch_horizontal",
            "upstream_weighted_sum",
        }:
            raise ValueError("An image adapter must use a reviewed multi-image strategy.")
        if not self.image_parameter:
            raise ValueError("An image adapter input-image parameter cannot be blank.")
        if type(self.reference_prompt_placeholders) is not bool:
            raise ValueError("Image reference prompt placeholders must be an exact boolean.")
        if self.max_input_image_size is not None and (
            not 16 <= self.max_input_image_size <= _MAX_IMAGE_INPUT_DIMENSION
            or self.max_input_image_size % 16
        ):
            raise ValueError("An image adapter maximum input side must be a 16-pixel multiple between 16 and 8192.")
        if not self.max_sequence_length_parameter:
            raise ValueError("An image adapter prompt-length parameter cannot be blank.")
        unsupported_ignored = self.ignored_generation_parameters - {"image_guidance_scale", "negative_prompt"}
        if unsupported_ignored:
            raise ValueError("Image adapters can ignore only reviewed no-op generation parameters.")
        if (
            len(self.rejected_input_fields) != len(set(self.rejected_input_fields))
            or any(not isinstance(field, str) or not field or field != field.strip() for field in self.rejected_input_fields)
        ):
            raise ValueError("Rejected image input fields must be unique nonblank strings.")
        if self.weight_variant is not None and self.weight_variant != "fp16":
            raise ValueError("Only the reviewed fp16 image weight variant is supported.")
        component_names = [name for name, _dtype in self.component_dtype_overrides]
        if len(component_names) != len(set(component_names)) or any(not name for name in component_names):
            raise ValueError("Image component dtype overrides must name unique non-empty components.")
        if any(dtype not in {"float32", "float16", "bfloat16"} for _name, dtype in self.component_dtype_overrides):
            raise ValueError("Image component dtype overrides must use a supported torch dtype.")
        if self.prompt_embedding_dtype_component is not None and (
            not self.prompt_embedding_dtype_component
            or self.prompt_embedding_dtype_component != self.prompt_embedding_dtype_component.strip()
        ):
            raise ValueError("An image prompt-embedding dtype component must be a nonblank component name.")
        if type(self.native_prompt_encoding) is not bool or (
            self.native_prompt_encoding and self.prompt_embedding_dtype_component is None
        ):
            raise ValueError("Native prompt encoding requires a reviewed embedding dtype component.")
        if (self.prompt_embedding_encoder_dtype is None) != (not self.prompt_embedding_mask_modes):
            raise ValueError(
                "Masked prompt-embedding modes and their encoder dtype must be declared together."
            )
        if self.prompt_embedding_encoder_dtype is not None:
            if self.prompt_embedding_encoder_dtype not in {"float32", "float16", "bfloat16"}:
                raise ValueError("A masked prompt encoder must use a supported torch dtype.")
            if self.prompt_embedding_dtype_component is None:
                raise ValueError("Masked prompt embeddings require a reviewed denoising-component dtype boundary.")
            unsupported_prompt_modes = self.prompt_embedding_mask_modes - self.modes
            if unsupported_prompt_modes:
                raise ValueError("Masked prompt-embedding modes must be supported by the image adapter.")
        if (self.min_reference_aspect_ratio is None) != (self.max_reference_aspect_ratio is None):
            raise ValueError("Image reference aspect-ratio bounds must be declared together.")
        if self.min_reference_aspect_ratio is not None and not (
            0 < self.min_reference_aspect_ratio <= self.max_reference_aspect_ratio
        ):
            raise ValueError("Image reference aspect-ratio bounds must be positive and ordered.")
        if self.enable_prompt_rewrite is not None and type(self.enable_prompt_rewrite) is not bool:
            raise ValueError("Image prompt rewriting must be an exact boolean when configured.")
        if self.use_resolution_binning is not None and type(self.use_resolution_binning) is not bool:
            raise ValueError("Image resolution binning must be an exact boolean when configured.")
        if type(self.resize_reference_to_output) is not bool:
            raise ValueError("Reference resize policy must be an exact boolean.")
        if self.clean_caption is not None and type(self.clean_caption) is not bool:
            raise ValueError("Image caption cleaning must be an exact boolean when configured.")
        if self.cfg_trunc_ratio is not None and not 0.0 <= self.cfg_trunc_ratio <= 1.0:
            raise ValueError("Image CFG truncation ratio must be between zero and one.")
        if self.cfg_normalization is not None and type(self.cfg_normalization) is not bool:
            raise ValueError("Image CFG normalization must be an exact boolean when configured.")
        conditioning_fields = (
            self.conditioning_kind,
            self.default_conditioning_repo,
            self.conditioning_component_class,
            self.conditioning_component_parameter,
        )
        if any(value is not None for value in conditioning_fields) and not all(
            isinstance(value, str) and value for value in conditioning_fields
        ):
            raise ValueError("Conditioned image adapters must declare one complete auxiliary component contract.")
        if self.conditioning_weight_variant is not None:
            if self.conditioning_kind is None:
                raise ValueError("A conditioning weight variant requires an auxiliary component contract.")
            if self.conditioning_weight_variant != "fp16":
                raise ValueError("Only the reviewed fp16 conditioning weight variant is supported.")
        conditioning_config_names = [name for name, _value in self.conditioning_config_requirements]
        if (
            len(conditioning_config_names) != len(set(conditioning_config_names))
            or any(not name for name in conditioning_config_names)
            or any(type(value) is not int for _name, value in self.conditioning_config_requirements)
        ):
            raise ValueError("Image conditioning config requirements must contain unique integer fields.")
        if self.conditioning_config_requirements and self.conditioning_kind is None:
            raise ValueError("Conditioning config requirements require an auxiliary component contract.")
        if (
            len(self.pag_applied_layers) != len(set(self.pag_applied_layers))
            or any(
                not isinstance(layer, str) or not layer.startswith("blocks.") or not layer.removeprefix("blocks.").isdigit()
                for layer in self.pag_applied_layers
            )
            or (self.pag_applied_layers and "PAG" not in self.pipeline_class)
        ):
            raise ValueError("PAG applied layers must be unique canonical block paths on a PAG pipeline adapter.")
        layered = "layer_decomposition" in self.modes
        if (
            type(self.min_layers) is not int
            or type(self.max_layers) is not int
            or not 1 <= self.min_layers <= self.max_layers <= 16
            or layered != bool(self.layer_resolutions)
            or (not layered and (self.min_layers, self.max_layers) != (1, 1))
            or any(
                type(resolution) is not int
                or resolution < 64
                or resolution > 2048
                or resolution % 16
                for resolution in self.layer_resolutions
            )
            or len(set(self.layer_resolutions)) != len(self.layer_resolutions)
        ):
            raise ValueError("Layer-decomposition adapters must declare exact bounded layer and resolution contracts.")

    @property
    def requires_exact_checkpoint(self) -> bool:
        return bool(self.checkpoint_sample_sigmas or self.evaluation_profile_id)

    @property
    def managed_repos(self) -> frozenset[str]:
        """Reviewed repositories that remain valid when this adapter is selected."""

        return frozenset((self.default_repo, *self.compatible_repos))

    @property
    def model_filter_classes(self) -> tuple[str, ...]:
        return self.artifact_pipeline_classes or (self.pipeline_class,)

    @property
    def load_pipeline_class(self) -> str:
        return self.upstream_pipeline_class or self.pipeline_class

    @property
    def allowed_runtime_classes(self) -> tuple[str, ...]:
        return self.runtime_pipeline_classes or (self.pipeline_class,)

    @property
    def mode_options(self) -> tuple[str, ...]:
        """Expose stable UI/default ordering while preserving the set-valued contract."""

        return tuple(mode for mode in _IMAGE_MODE_ORDER if mode in self.modes)

    def apply_generation_parameters(self, pipeline: Any, values: dict[str, Any], target: dict[str, Any]) -> None:
        if self.two_step_intermediate_timestep and values["num_inference_steps"] != 2:
            # SCM's upstream default is a specialized two-step schedule. Other
            # declared step counts use its native evenly spaced schedule; never
            # silently replace the user's requested number of inference steps.
            target["intermediate_timesteps"] = None
        aliases = {
            "negative_prompt": "negative_prompt",
            "width": "width",
            "height": "height",
            "max_sequence_length": self.max_sequence_length_parameter,
            "strength": "strength",
            "padding_mask_crop": "padding_mask_crop",
            "reference_strength": "reference_strength",
            "pag_scale": "pag_scale",
            "pag_adaptive_scale": "pag_adaptive_scale",
            "control_guidance_start": "control_guidance_start",
            "control_guidance_end": "control_guidance_end",
        }
        for source, destination in aliases.items():
            if self.supports_reference_snapback and values.get("edit_size") == "Match first image" and source in ("width", "height"):
                # Passing either dimension disables the native round trip to
                # the source's exact size, including non-grid-aligned images.
                continue
            if source in self.ignored_generation_parameters:
                continue
            value = values.get(source)
            # The graph uses zero to mean "no crop". Diffusers uses None for
            # that contract; passing 0 enters Qwen's overlay path and can make
            # its internally resized image conflict with the original-size
            # mask during wide outpaint finalization.
            if source == "padding_mask_crop" and (value is None or int(value) <= 0):
                continue
            if supports_arg(pipeline, destination) and value is not None:
                target[destination] = value
        if self.supports_reference_snapback and "snapback" in values:
            target["snapback"] = values["snapback"]
        if (
            self.guidance_parameter
            and supports_arg(pipeline, self.guidance_parameter)
            and values.get("guidance_scale") is not None
        ):
            target[self.guidance_parameter] = values.get("guidance_scale")
        if values.get("use_guidance_scale_2"):
            if not self.secondary_guidance_parameter or not supports_arg(pipeline, self.secondary_guidance_parameter):
                raise ValueError(f"{self.pipeline_class} does not support a secondary guidance override.")
            target[self.secondary_guidance_parameter] = values["guidance_scale_2"]
        if (
            self.image_guidance_parameter
            and "image_guidance_scale" not in self.ignored_generation_parameters
            and supports_arg(pipeline, self.image_guidance_parameter)
            and values.get("image_guidance_scale") is not None
        ):
            target[self.image_guidance_parameter] = values["image_guidance_scale"]
        if (
            self.conditioning_scale_parameter
            and supports_arg(pipeline, self.conditioning_scale_parameter)
            and values.get("conditioning_scale") is not None
        ):
            target[self.conditioning_scale_parameter] = values["conditioning_scale"]
        if self.enable_prompt_rewrite is not None and supports_arg(pipeline, "enable_prompt_rewrite"):
            target["enable_prompt_rewrite"] = self.enable_prompt_rewrite
        if self.use_resolution_binning is not None:
            if not supports_arg(pipeline, "use_resolution_binning"):
                raise ValueError(f"{self.pipeline_class} does not expose its reviewed resolution-binning control.")
            target["use_resolution_binning"] = self.use_resolution_binning
        if self.clean_caption is not None and supports_arg(pipeline, "clean_caption"):
            target["clean_caption"] = self.clean_caption
        if self.cfg_trunc_ratio is not None and supports_arg(pipeline, "cfg_trunc_ratio"):
            target["cfg_trunc_ratio"] = self.cfg_trunc_ratio
        if self.cfg_normalization is not None and supports_arg(pipeline, "cfg_normalization"):
            target["cfg_normalization"] = self.cfg_normalization
        if self.max_input_image_size is not None and supports_arg(pipeline, "max_input_image_size"):
            target["max_input_image_size"] = self.max_input_image_size
        if self.resize_reference_to_output and self.image_parameter in target:
            image = target[self.image_parameter]
            width, height = target.get("width"), target.get("height")
            if isinstance(image, Image.Image) and width is not None and height is not None and image.size != (width, height):
                # Reviewed Z-Image edit/inpaint preprocessing keeps source size
                # while noise and masks use the explicit output dimensions.
                # Align with its own processor, preserving the recipe.
                resize = getattr(getattr(pipeline, "image_processor", None), "resize", None)
                if not callable(resize):
                    raise RuntimeError(f"{self.pipeline_class} did not expose its reviewed image resize boundary.")
                target[self.image_parameter] = resize(image, height=height, width=width)
        if self.preserve_explicit_outpaint_canvas and getattr(pipeline, "_modiff_image_mode", None) == "outpaint":
            image, mask = target.get(self.image_parameter), target.get("mask_image")
            size = (target.get("width"), target.get("height"))
            if isinstance(image, Image.Image) and isinstance(mask, Image.Image) and image.size == mask.size == size:
                # Kontext otherwise snaps even a prepared canvas to its preferred
                # training resolutions, moving the original crop and its mask.
                if not supports_arg(pipeline, "_auto_resize"):
                    raise RuntimeError(f"{self.pipeline_class} did not expose its reviewed canvas resize control.")
                target["_auto_resize"] = False
        if self.expand_feathered_outpaint_sampling_mask and getattr(pipeline, "_modiff_image_mode", None) == "outpaint":
            mask = target.get("mask_image")
            if isinstance(mask, Image.Image):
                # The native sampler binarizes its mask and restores source latents
                # outside it. Sample through the feather so the sharp native
                # boundary falls outside the final composite's generated region.
                target["mask_image"] = mask.convert("L").point(lambda opacity: 255 if opacity else 0)

    @contextmanager
    def prompt_encoding_context(self, pipeline: Any):
        """Keep native validation/prior/encoding order while selecting embedding dtype."""
        if not self.native_prompt_encoding:
            yield
            return
        encode_prompt = getattr(pipeline, "encode_prompt", None)
        component = getattr(pipeline, self.prompt_embedding_dtype_component, None)
        component_dtype = getattr(component, "dtype", None)
        if component is not None and component_dtype is None:
            try:
                component_dtype = next(component.parameters()).dtype
            except (AttributeError, StopIteration):
                component_dtype = None
        if not callable(encode_prompt) or component_dtype is None:
            raise RuntimeError(f"{self.pipeline_class} did not expose its reviewed native prompt-encoding boundary.")
        signature = inspect.signature(encode_prompt)
        if "dtype" not in signature.parameters:
            raise RuntimeError(f"{self.pipeline_class} native prompt encoding does not expose dtype.")
        had_instance_method = "encode_prompt" in vars(pipeline)
        previous_instance_method = vars(pipeline).get("encode_prompt")

        @wraps(encode_prompt)
        def encode_at_component_dtype(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.arguments["dtype"] = component_dtype
            return encode_prompt(*bound.args, **bound.kwargs)

        pipeline.encode_prompt = encode_at_component_dtype
        try:
            yield
        finally:
            if had_instance_method:
                pipeline.encode_prompt = previous_instance_method
            else:
                del pipeline.encode_prompt

    @contextmanager
    def edit_latent_dtype_context(self, pipeline: Any):
        if (not self.normalize_tiled_edit_latent_dtype
                or getattr(pipeline, "_modiff_image_mode", None) != "edit_image"
                or not getattr(getattr(pipeline, "vae", None), "use_tiling", False)):
            yield
            return
        prepare = pipeline.prepare_image_latents
        previous = vars(pipeline).get("prepare_image_latents")

        @wraps(prepare)
        def prepare_in_requested_dtype(image, dtype, *args, **kwargs):
            # AutoencoderTiny 0.43 stitches BF16 tiles into a float32 buffer.
            # Convert the result before concatenation promotes the UNet input.
            return prepare(image, dtype, *args, **kwargs).to(dtype=dtype)

        pipeline.prepare_image_latents = prepare_in_requested_dtype
        try:
            yield
        finally:
            if previous is None:
                del pipeline.prepare_image_latents
            else:
                pipeline.prepare_image_latents = previous

    def prepare_prompt_embeddings(self, pipeline: Any, values: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
        """Bridge a reviewed mixed-dtype prompt encoder to its denoising component."""

        component_name = self.prompt_embedding_dtype_component
        if component_name is None or self.native_prompt_encoding:
            return {}
        loaded_mode = getattr(pipeline, "_modiff_image_mode", None)
        if self.prompt_embedding_mask_modes and loaded_mode not in self.prompt_embedding_mask_modes:
            return {}
        component = getattr(pipeline, component_name, None)
        component_dtype = getattr(component, "dtype", None)
        if component is not None and component_dtype is None:
            try:
                component_dtype = next(component.parameters()).dtype
            except (AttributeError, StopIteration):
                component_dtype = None
        if component is None or component_dtype is None:
            raise RuntimeError(
                f"{self.pipeline_class} did not expose its reviewed {component_name} prompt-embedding dtype boundary."
            )

        import torch

        raw_prompt = target.get("prompt") or ""
        if loaded_mode in self.prompt_embedding_mask_modes:
            encode_prompt_with_images = getattr(pipeline, "encode_prompt_multiple_images", None)
            image_processor = getattr(pipeline, "vae_image_processor", None)
            resize_center_crop = getattr(image_processor, "resize_center_crop", None)
            raw_image = target.get(self.image_parameter)
            if not callable(encode_prompt_with_images) or not callable(resize_center_crop) or raw_image is None:
                raise RuntimeError(
                    f"{self.pipeline_class} did not expose its reviewed masked prompt-embedding bridge."
                )
            processed_image = resize_center_crop(raw_image, (target["height"], target["width"]))
            common_kwargs = {
                "images": processed_image,
                "device": getattr(pipeline, "_execution_device", None),
                "num_images_per_prompt": 1,
                "max_sequence_length": values["max_sequence_length"],
            }
            with torch.no_grad():
                prompt_embeds, prompt_embeds_mask = encode_prompt_with_images(
                    prompt=raw_prompt,
                    **common_kwargs,
                )
                negative_prompt = target.get("negative_prompt")
                if negative_prompt is None:
                    negative_prompt = ""
                negative_prompt_embeds, negative_prompt_embeds_mask = encode_prompt_with_images(
                    prompt=negative_prompt,
                    **common_kwargs,
                )
            tensors = {
                "prompt_embeds": prompt_embeds.to(dtype=component_dtype),
                "negative_prompt_embeds": negative_prompt_embeds.to(dtype=component_dtype),
            }
            for name, tensor in tensors.items():
                if not bool(torch.isfinite(tensor).all()):
                    raise RuntimeError(f"{self.pipeline_class} produced non-finite {name} before denoising.")
            target.update(
                **tensors,
                prompt_embeds_mask=prompt_embeds_mask,
                negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            )
            target.pop("prompt", None)
            target.pop("negative_prompt", None)
            return {'prompt': raw_prompt, 'negative_prompt': negative_prompt,
                    'max_sequence_length': values['max_sequence_length']}

        encode_prompt = getattr(pipeline, "encode_prompt", None)
        if not callable(encode_prompt):
            raise RuntimeError(f"{self.pipeline_class} did not expose its reviewed prompt-embedding bridge.")
        guidance_scale = float(target.get(self.guidance_parameter or "guidance_scale", 0.0))
        with torch.no_grad():
            prompt_embeds, negative_prompt_embeds = encode_prompt(
                raw_prompt,
                do_classifier_free_guidance=guidance_scale > 1.0,
                num_images_per_prompt=1,
                device=getattr(pipeline, "_execution_device", None),
                dtype=component_dtype,
                max_sequence_length=values["max_sequence_length"],
            )
        target["prompt_embeds"] = prompt_embeds
        target["negative_prompt_embeds"] = negative_prompt_embeds
        # Upstream pipelines reject raw prompt text together with prepared embeddings.
        target.pop("prompt", None)
        return {'prompt': raw_prompt, 'max_sequence_length': values['max_sequence_length']}


IMAGE_PIPELINE_ADAPTERS = {
    "Ideogram46Pipeline": ImagePipelineAdapter(
        "Ideogram46Pipeline",
        frozenset({"text_to_image", "edit_image", "multi_image_reference_edit"}),
        "ideogram-ai/Ideogram-4.6-dev",
        evaluation_profile_id="ideogram-46-dev:direct",
        safe_serialization_required=True,
        recommended_inference_steps=12,
        guidance_parameter=None,
        image_guidance_parameter=None,
        ignored_generation_parameters=frozenset({"negative_prompt"}),
        image_parameter="reference_images",
        multi_image_strategy="per_prompt_list",
        max_reference_images=8,
        max_reference_aspect_ratio=6,
        min_reference_aspect_ratio=1 / 6,
        min_output_side=256,
        max_output_side=8192,
        max_output_pixels=4096**2,
        max_output_aspect_ratio=6,
        supports_structured_captions=True,
        supports_reference_snapback=True,
        packed_reference_attention=True,
    ),
    "DDPMPipeline": ImagePipelineAdapter(
        "DDPMPipeline",
        frozenset({"unconditional_image"}),
        DDPM_CIFAR10_REPO,
        safe_serialization_required=True,
    ),
    "DDIMPipeline": ImagePipelineAdapter(
        "DDIMPipeline",
        frozenset({"unconditional_image"}),
        DDPM_CIFAR10_REPO,
        unconditional_optional_fields=("eta",),
        safe_serialization_required=True,
    ),
    "ConsistencyModelPipeline": ImagePipelineAdapter(
        "ConsistencyModelPipeline",
        frozenset({"unconditional_image"}),
        CONSISTENCY_IMAGENET64_REPO,
        unconditional_optional_fields=("class_label",),
        safe_serialization_required=True,
    ),
    "QwenImage21Pipeline": ImagePipelineAdapter(
        "QwenImage21Pipeline",
        frozenset({"text_to_image", "edit_image", "multi_image_reference_edit"}),
        "Qwen/Qwen-Image-2.1",
        guidance_parameter="true_cfg_scale",
        image_guidance_parameter=None,
        safe_serialization_required=True,
        max_reference_images=10,
        min_output_side=32,
        output_side_step=32,
        # The publisher's 2K aspect presets include 2752x1536. Keep the
        # cumulative allocation bounded; existing adapters retain their limits.
        max_output_side=4096,
        max_output_pixels=5 * 1024 * 1024,
    ),
    "QwenImage21TurboPipeline": ImagePipelineAdapter(
        "QwenImage21TurboPipeline",
        frozenset({"text_to_image", "edit_image", "multi_image_reference_edit"}),
        "Qwen/Qwen-Image-2.1-Turbo",
        upstream_pipeline_class="QwenImage21Pipeline",
        artifact_pipeline_classes=("QwenImage21Pipeline",),
        runtime_pipeline_classes=("QwenImage21Pipeline",),
        guidance_parameter="true_cfg_scale",
        fixed_guidance_scale=1.0,
        image_guidance_parameter=None,
        max_inference_steps=8,
        checkpoint_sample_sigmas=(1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568),
        ignored_generation_parameters=frozenset({"negative_prompt"}),
        safe_serialization_required=True,
        max_reference_images=10,
        min_output_side=32,
        output_side_step=32,
        max_output_side=4096,
        max_output_pixels=5 * 1024 * 1024,
    ),
    "QwenImagePipeline": ImagePipelineAdapter(
        "QwenImagePipeline",
        frozenset({"text_to_image"}),
        QWEN_IMAGE_2512_REPO,
        compatible_repos=frozenset({QWEN_IMAGE_2512_PREQUANTIZED_REPO}),
        guidance_parameter="true_cfg_scale",
        safe_serialization_required=True,
    ),
    "QwenImageControlNetPipeline": ImagePipelineAdapter(
        "QwenImageControlNetPipeline",
        frozenset({"control_image"}),
        QWEN_IMAGE_2512_REPO,
        artifact_pipeline_classes=("QwenImagePipeline", "QwenImageControlNetPipeline"),
        guidance_parameter="true_cfg_scale",
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=QWEN_IMAGE_CONTROLNET_REPO,
        conditioning_component_class="QwenImageControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_scale_parameter="controlnet_conditioning_scale",
        conditioning_config_requirements=(
            ("in_channels", 64),
            ("out_channels", 16),
            ("extra_condition_channels", 0),
            ("num_layers", 5),
        ),
    ),
    "QwenImageLayeredPipeline": ImagePipelineAdapter(
        "QwenImageLayeredPipeline",
        frozenset({"layer_decomposition"}),
        QWEN_IMAGE_LAYERED_REPO,
        guidance_parameter="true_cfg_scale",
        safe_serialization_required=True,
        max_inference_steps=50,
        min_layers=1,
        max_layers=10,
        layer_resolutions=(640, 1024),
    ),
    "ZImagePipeline": ImagePipelineAdapter(
        "ZImagePipeline",
        frozenset({"text_to_image"}),
        Z_IMAGE_REPO,
        safe_serialization_required=True,
    ),
    "ZImageImg2ImgPipeline": ImagePipelineAdapter(
        "ZImageImg2ImgPipeline",
        frozenset({"edit_image"}),
        Z_IMAGE_REPO,
        artifact_pipeline_classes=("ZImagePipeline", "ZImageImg2ImgPipeline"),
        safe_serialization_required=True,
        resize_reference_to_output=True,
    ),
    "ZImageInpaintPipeline": ImagePipelineAdapter(
        "ZImageInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        Z_IMAGE_REPO,
        artifact_pipeline_classes=("ZImagePipeline", "ZImageInpaintPipeline"),
        safe_serialization_required=True,
        resize_reference_to_output=True,
    ),
    "StableDiffusionXLPipeline": ImagePipelineAdapter(
        "StableDiffusionXLPipeline",
        frozenset({"text_to_image"}),
        SDXL_BASE_REPO,
        safe_serialization_required=True,
        weight_variant="fp16",
    ),
    "StableDiffusionXLTurboPipeline": ImagePipelineAdapter(
        "StableDiffusionXLTurboPipeline",
        frozenset({"text_to_image"}),
        SDXL_TURBO_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline",),
        runtime_pipeline_classes=("StableDiffusionXLPipeline",),
        upstream_pipeline_class="StableDiffusionXLPipeline",
        safe_serialization_required=True,
        weight_variant="fp16",
        max_inference_steps=4,
        fixed_guidance_scale=0.0,
    ),
    "StableDiffusionXLInstructPix2PixPipeline": ImagePipelineAdapter(
        "StableDiffusionXLInstructPix2PixPipeline",
        frozenset({"edit_image"}),
        SDXL_INSTRUCT_PIX2PIX_REPO,
        safe_serialization_required=True,
        minimum_image_guidance_scale=1.0,
    ),
    "StableDiffusionXLControlNetPipeline": ImagePipelineAdapter(
        "StableDiffusionXLControlNetPipeline",
        frozenset({"control_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline",),
        safe_serialization_required=True,
        weight_variant="fp16",
        conditioning_kind="controlnet",
        default_conditioning_repo=SDXL_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_weight_variant="fp16",
        control_image_parameter="image",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionXLControlNetImg2ImgPipeline": ImagePipelineAdapter(
        "StableDiffusionXLControlNetImg2ImgPipeline",
        frozenset({"control_edit_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline", "StableDiffusionXLControlNetImg2ImgPipeline"),
        safe_serialization_required=True,
        weight_variant="fp16",
        conditioning_kind="controlnet",
        default_conditioning_repo=SDXL_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_weight_variant="fp16",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionXLControlNetInpaintPipeline": ImagePipelineAdapter(
        "StableDiffusionXLControlNetInpaintPipeline",
        frozenset({"control_inpaint"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline", "StableDiffusionXLControlNetInpaintPipeline"),
        safe_serialization_required=True,
        weight_variant="fp16",
        conditioning_kind="controlnet",
        default_conditioning_repo=SDXL_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_weight_variant="fp16",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "HunyuanDiTPipeline": ImagePipelineAdapter(
        "HunyuanDiTPipeline",
        frozenset({"text_to_image"}),
        HUNYUAN_DIT_DISTILLED_REPO,
        safe_serialization_required=True,
        max_inference_steps=25,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=1024 * 1024,
        # Honor explicit graph dimensions instead of upstream's nearest preset.
        use_resolution_binning=False,
        max_sequence_length=256,
    ),
    "HunyuanDiTPAGPipeline": ImagePipelineAdapter(
        "HunyuanDiTPAGPipeline",
        frozenset({"text_to_image"}),
        HUNYUAN_DIT_DISTILLED_REPO,
        artifact_pipeline_classes=("HunyuanDiTPipeline",),
        safe_serialization_required=True,
        max_inference_steps=25,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=1024 * 1024,
        # Honor explicit graph dimensions instead of upstream's nearest preset.
        use_resolution_binning=False,
        max_sequence_length=256,
        pag_applied_layers=("blocks.14",),
    ),
    "HunyuanDiTControlNetPipeline": ImagePipelineAdapter(
        "HunyuanDiTControlNetPipeline",
        frozenset({"control_image"}),
        HUNYUAN_DIT_DISTILLED_REPO,
        artifact_pipeline_classes=("HunyuanDiTPipeline",),
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=1024 * 1024,
        # Honor explicit graph dimensions instead of upstream's nearest preset.
        use_resolution_binning=False,
        max_sequence_length=256,
        conditioning_kind="controlnet",
        default_conditioning_repo=HUNYUAN_DIT_CONTROLNET_CANNY_REPO,
        conditioning_component_class="HunyuanDiT2DControlNetModel",
        conditioning_component_parameter="controlnet",
        requires_rgb_control_image=True,
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionXLAdapterPipeline": ImagePipelineAdapter(
        "StableDiffusionXLAdapterPipeline",
        frozenset({"control_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline",),
        safe_serialization_required=True,
        weight_variant="fp16",
        conditioning_kind="t2i_adapter",
        default_conditioning_repo=SDXL_T2I_ADAPTER_CANNY_REPO,
        conditioning_component_class="T2IAdapter",
        conditioning_component_parameter="adapter",
        conditioning_weight_variant="fp16",
        control_image_parameter="image",
        requires_rgb_control_image=True,
        conditioning_scale_parameter="adapter_conditioning_scale",
    ),
    "StableDiffusionXLPAGPipeline": ImagePipelineAdapter(
        "StableDiffusionXLPAGPipeline",
        frozenset({"text_to_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline",),
        safe_serialization_required=True,
        weight_variant="fp16",
    ),
    "StableDiffusionXLPAGImg2ImgPipeline": ImagePipelineAdapter(
        "StableDiffusionXLPAGImg2ImgPipeline",
        frozenset({"edit_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline",),
        safe_serialization_required=True,
        weight_variant="fp16",
    ),
    "StableDiffusionXLPAGInpaintPipeline": ImagePipelineAdapter(
        "StableDiffusionXLPAGInpaintPipeline",
        frozenset({"inpaint"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline",),
        safe_serialization_required=True,
        weight_variant="fp16",
    ),
    "StableDiffusionXLControlNetPAGPipeline": ImagePipelineAdapter(
        "StableDiffusionXLControlNetPAGPipeline",
        frozenset({"control_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline", "StableDiffusionXLControlNetPAGPipeline"),
        safe_serialization_required=True,
        weight_variant="fp16",
        conditioning_kind="controlnet",
        default_conditioning_repo=SDXL_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_weight_variant="fp16",
        control_image_parameter="image",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionXLControlNetPAGImg2ImgPipeline": ImagePipelineAdapter(
        "StableDiffusionXLControlNetPAGImg2ImgPipeline",
        frozenset({"control_edit_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline", "StableDiffusionXLControlNetPAGImg2ImgPipeline"),
        safe_serialization_required=True,
        weight_variant="fp16",
        conditioning_kind="controlnet",
        default_conditioning_repo=SDXL_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_weight_variant="fp16",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "SanaPipeline": ImagePipelineAdapter(
        "SanaPipeline",
        frozenset({"text_to_image"}),
        SANA_REPO,
        safe_serialization_required=True,
        weight_variant="fp16",
        component_dtype_overrides=(("text_encoder", "bfloat16"), ("vae", "bfloat16")),
        max_sequence_length=300,
    ),
    "SanaPAGPipeline": ImagePipelineAdapter(
        "SanaPAGPipeline",
        frozenset({"text_to_image"}),
        SANA_REPO,
        artifact_pipeline_classes=("SanaPipeline",),
        safe_serialization_required=True,
        weight_variant="fp16",
        component_dtype_overrides=(("text_encoder", "bfloat16"), ("vae", "bfloat16")),
        max_sequence_length=300,
    ),
    "SanaSprintPipeline": ImagePipelineAdapter(
        "SanaSprintPipeline",
        frozenset({"text_to_image"}),
        SANA_SPRINT_REPO,
        safe_serialization_required=True,
        max_inference_steps=4,
        two_step_intermediate_timestep=True,
        max_sequence_length=300,
    ),
    "SanaSprintImg2ImgPipeline": ImagePipelineAdapter(
        "SanaSprintImg2ImgPipeline",
        frozenset({"edit_image"}),
        SANA_SPRINT_REPO,
        artifact_pipeline_classes=("SanaSprintPipeline",),
        safe_serialization_required=True,
        max_inference_steps=4,
        two_step_intermediate_timestep=True,
        max_sequence_length=300,
    ),
    "PixArtSigmaPipeline": ImagePipelineAdapter(
        "PixArtSigmaPipeline",
        frozenset({"text_to_image"}),
        PIXART_SIGMA_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        max_sequence_length=300,
    ),
    "PixArtSigmaPAGPipeline": ImagePipelineAdapter(
        "PixArtSigmaPAGPipeline",
        frozenset({"text_to_image"}),
        PIXART_SIGMA_REPO,
        artifact_pipeline_classes=("PixArtSigmaPipeline",),
        safe_serialization_required=True,
        max_inference_steps=50,
        max_sequence_length=300,
        pag_applied_layers=("blocks.14",),
    ),
    "Kandinsky3Pipeline": ImagePipelineAdapter(
        "Kandinsky3Pipeline",
        frozenset({"text_to_image"}),
        KANDINSKY3_REPO,
        safe_serialization_required=True,
        weight_variant="fp16",
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=64,
        max_output_pixels=1024 * 1024,
        max_sequence_length=128,
    ),
    "Kandinsky3Img2ImgPipeline": ImagePipelineAdapter(
        "Kandinsky3Img2ImgPipeline",
        frozenset({"edit_image"}),
        KANDINSKY3_REPO,
        artifact_pipeline_classes=("Kandinsky3Pipeline",),
        safe_serialization_required=True,
        weight_variant="fp16",
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=64,
        max_output_pixels=1024 * 1024,
        max_sequence_length=128,
        max_reference_pixels=1024 * 1024,
    ),
    "LongCatImagePipeline": ImagePipelineAdapter(
        "LongCatImagePipeline",
        frozenset({"text_to_image"}),
        LONGCAT_IMAGE_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=16,
        max_output_pixels=1024 * 1024,
        max_sequence_length=512,
        enable_prompt_rewrite=False,
    ),
    "LongCatImageEditPipeline": ImagePipelineAdapter(
        "LongCatImageEditPipeline",
        frozenset({"edit_image"}),
        LONGCAT_IMAGE_EDIT_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=16,
        max_output_pixels=1088000,
        max_sequence_length=512,
        max_reference_pixels=1024 * 1024,
        min_reference_aspect_ratio=0.25,
        max_reference_aspect_ratio=4.0,
    ),
    "LuminaPipeline": ImagePipelineAdapter(
        "LuminaPipeline",
        frozenset({"text_to_image"}),
        LUMINA_REPO,
        artifact_pipeline_classes=("LuminaText2ImgPipeline",),
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=16,
        max_output_pixels=1024 * 1024,
        max_sequence_length=256,
        clean_caption=False,
    ),
    "Lumina2Pipeline": ImagePipelineAdapter(
        "Lumina2Pipeline",
        frozenset({"text_to_image"}),
        LUMINA2_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=16,
        max_output_pixels=1024 * 1024,
        max_sequence_length=256,
        cfg_trunc_ratio=0.25,
        cfg_normalization=True,
    ),
    "OmniGenPipeline": ImagePipelineAdapter(
        "OmniGenPipeline",
        frozenset({"text_to_image", "edit_image", "multi_image_reference_edit"}),
        OMNIGEN_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=16,
        max_output_pixels=1024 * 1024,
        default_image_guidance_scale=1.6,
        image_guidance_parameter="img_guidance_scale",
        multi_image_strategy="always_list",
        image_parameter="input_images",
        reference_prompt_placeholders=True,
        max_input_image_size=1024,
        max_reference_images=3,
        max_reference_pixels=3 * 1024 * 1024,
    ),
    "OvisImagePipeline": ImagePipelineAdapter(
        "OvisImagePipeline",
        frozenset({"text_to_image"}),
        OVIS_IMAGE_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=16,
        max_output_pixels=1024 * 1024,
        max_sequence_length=256,
    ),
    "PRXPipeline": ImagePipelineAdapter(
        "PRXPipeline",
        frozenset({"text_to_image"}),
        PRX_REPO,
        safe_serialization_required=True,
        max_inference_steps=28,
        min_output_side=352,
        max_output_side=704,
        output_side_step=32,
        max_output_pixels=512 * 512,
        max_sequence_length=256,
        max_sequence_length_parameter="tokenizer_max_length",
    ),
    "NucleusMoEImagePipeline": ImagePipelineAdapter(
        "NucleusMoEImagePipeline",
        frozenset({"text_to_image"}),
        NUCLEUS_IMAGE_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=768,
        max_output_side=1344,
        output_side_step=32,
        max_output_pixels=1184 * 896,
        max_sequence_length=1024,
    ),
    "AuraFlowPipeline": ImagePipelineAdapter(
        "AuraFlowPipeline",
        frozenset({"text_to_image"}),
        AURAFLOW_V03_REPO,
        safe_serialization_required=True,
        weight_variant="fp16",
        legacy_cached_transformer_class="AuraFlowTransformer2DModel",
        max_inference_steps=50,
        max_output_side=1536,
        max_sequence_length=256,
    ),
    "ChromaPipeline": ImagePipelineAdapter(
        "ChromaPipeline",
        frozenset({"text_to_image"}),
        CHROMA1_HD_REPO,
        safe_serialization_required=True,
        max_inference_steps=40,
        max_output_side=1024,
        max_sequence_length=512,
    ),
    "ChromaImg2ImgPipeline": ImagePipelineAdapter(
        "ChromaImg2ImgPipeline",
        frozenset({"edit_image"}),
        CHROMA1_HD_REPO,
        artifact_pipeline_classes=("ChromaPipeline", "ChromaImg2ImgPipeline"),
        safe_serialization_required=True,
        max_inference_steps=40,
        max_output_side=1024,
        max_sequence_length=512,
    ),
    "ChromaInpaintPipeline": ImagePipelineAdapter(
        "ChromaInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        CHROMA1_HD_REPO,
        artifact_pipeline_classes=("ChromaPipeline", "ChromaInpaintPipeline"),
        safe_serialization_required=True,
        max_inference_steps=40,
        max_output_side=1024,
        max_sequence_length=512,
        expand_feathered_outpaint_sampling_mask=True,
        returns_inpaint_crop=True,
        # The exact 90b4 source declares true_cfg_scale but never reads it.
        # Keep the generic, functioning guidance_scale contract and reject a
        # stale graph that tries to target the inert upstream parameter.
        rejected_input_fields=("true_cfg_scale",),
    ),
    "CogView3PlusPipeline": ImagePipelineAdapter(
        "CogView3PlusPipeline",
        frozenset({"text_to_image"}),
        COGVIEW3_PLUS_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_sequence_length=224,
    ),
    "CogView4Pipeline": ImagePipelineAdapter(
        "CogView4Pipeline",
        frozenset({"text_to_image"}),
        COGVIEW4_6B_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=2**21,
        max_sequence_length=1024,
    ),
    "ErnieImagePipeline": ImagePipelineAdapter(
        "ErnieImagePipeline",
        frozenset({"text_to_image"}),
        ERNIE_IMAGE_TURBO_REPO,
        safe_serialization_required=True,
        max_inference_steps=8,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=1024 * 1024,
        fixed_guidance_scale=1.0,
        max_sequence_length=2048,
    ),
    "GlmImagePipeline": ImagePipelineAdapter(
        "GlmImagePipeline",
        frozenset({"text_to_image"}),
        GLM_IMAGE_REPO,
        safe_serialization_required=True,
        # The reviewed GLM checkpoint keeps its Transformers text encoder in
        # float32. Its upstream pipeline derives ``self.dtype`` from that first
        # component even though the diffusion transformer is bfloat16, so the
        # adapter selects the transformer dtype during native prompt encoding.
        # Keeping the native order permits different positive/negative glyph
        # lengths without padding or the API's precomputed-shape restriction.
        component_dtype_overrides=(("text_encoder", "float32"),),
        prompt_embedding_dtype_component="transformer",
        native_prompt_encoding=True,
        max_inference_steps=50,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=1024 * 1024,
        max_sequence_length=2048,
    ),
    "JoyImageEditPipeline": ImagePipelineAdapter(
        "JoyImageEditPipeline",
        frozenset({"text_to_image", "edit_image"}),
        JOYIMAGE_EDIT_REPO,
        safe_serialization_required=True,
        max_inference_steps=40,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=1024 * 1024,
        # Qwen3-VL's image-conditioned BF16 prompt path is non-finite on the
        # qualified ROCm profile. Encode edit prompts in float32, then cross
        # the explicit transformer boundary in bfloat16. Text-only generation
        # keeps the upstream bfloat16 path that is already finite and qualified.
        prompt_embedding_dtype_component="transformer",
        prompt_embedding_encoder_dtype="float32",
        prompt_embedding_mask_modes=frozenset({"edit_image"}),
        # Diffusers 0.40 exposes 4096 as the reviewed generation-surface
        # default for both JoyImage text-only generation and image editing.
        max_sequence_length=4096,
    ),
    "JoyImageEditPlusPipeline": ImagePipelineAdapter(
        "JoyImageEditPlusPipeline",
        frozenset({"edit_image", "multi_image_reference_edit"}),
        JOYIMAGE_EDIT_PLUS_REPO,
        safe_serialization_required=True,
        max_inference_steps=30,
        min_output_side=512,
        max_output_side=2048,
        output_side_step=32,
        max_output_pixels=1024 * 1024,
        multi_image_strategy="always_list",
        image_parameter="images",
        # JoyImage Edit Plus uses the same 4096-token upstream call contract.
        max_sequence_length=4096,
        max_reference_images=5,
        max_reference_pixels=5 * 1024 * 1024,
    ),
    "DreamLitePipeline": ImagePipelineAdapter(
        "DreamLitePipeline",
        frozenset({"text_to_image", "edit_image"}),
        DREAMLITE_BASE_REPO,
        safe_serialization_required=True,
        max_inference_steps=50,
        minimum_image_guidance_scale=0.0,
        max_sequence_length=200,
        # Edit prepares latents from text_encoder.dtype; a float32 encoder vs bf16 UNet
        # fails in time_embedding (mat1 Float / mat2 BFloat16).
        component_dtype_overrides=(("text_encoder", "bfloat16"),),
        normalize_tiled_edit_latent_dtype=True,
    ),
    "DreamLiteMobilePipeline": ImagePipelineAdapter(
        "DreamLiteMobilePipeline",
        frozenset({"text_to_image", "edit_image"}),
        DREAMLITE_MOBILE_REPO,
        safe_serialization_required=True,
        max_inference_steps=8,
        fixed_guidance_scale=0.0,
        guidance_parameter=None,
        ignored_generation_parameters=frozenset({"image_guidance_scale"}),
        max_sequence_length=200,
        component_dtype_overrides=(("text_encoder", "bfloat16"),),
        normalize_tiled_edit_latent_dtype=True,
    ),
    "StableDiffusionXLImg2ImgPipeline": ImagePipelineAdapter(
        "StableDiffusionXLImg2ImgPipeline",
        frozenset({"edit_image"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline", "StableDiffusionXLImg2ImgPipeline"),
        safe_serialization_required=True,
        weight_variant="fp16",
    ),
    "StableDiffusionXLInpaintPipeline": ImagePipelineAdapter(
        "StableDiffusionXLInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        SDXL_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionXLPipeline", "StableDiffusionXLInpaintPipeline"),
        safe_serialization_required=True,
        weight_variant="fp16",
    ),
    "StableDiffusionPipeline": ImagePipelineAdapter(
        "StableDiffusionPipeline",
        frozenset({"text_to_image"}),
        SD15_BASE_REPO,
        safe_serialization_required=True,
    ),
    "StableDiffusionControlNetPipeline": ImagePipelineAdapter(
        "StableDiffusionControlNetPipeline",
        frozenset({"control_image"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline",),
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=SD15_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        control_image_parameter="image",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionControlNetImg2ImgPipeline": ImagePipelineAdapter(
        "StableDiffusionControlNetImg2ImgPipeline",
        frozenset({"control_edit_image"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline", "StableDiffusionControlNetImg2ImgPipeline"),
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=SD15_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionControlNetInpaintPipeline": ImagePipelineAdapter(
        "StableDiffusionControlNetInpaintPipeline",
        frozenset({"control_inpaint"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline", "StableDiffusionControlNetInpaintPipeline"),
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=SD15_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionImg2ImgPipeline": ImagePipelineAdapter(
        "StableDiffusionImg2ImgPipeline",
        frozenset({"edit_image"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline", "StableDiffusionImg2ImgPipeline"),
        safe_serialization_required=True,
    ),
    "StableDiffusionInpaintPipeline": ImagePipelineAdapter(
        "StableDiffusionInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline", "StableDiffusionInpaintPipeline"),
        safe_serialization_required=True,
    ),
    "LatentConsistencyModelPipeline": ImagePipelineAdapter(
        "LatentConsistencyModelPipeline",
        frozenset({"text_to_image"}),
        LCM_DREAMSHAPER_REPO,
        safe_serialization_required=True,
    ),
    "LatentConsistencyModelImg2ImgPipeline": ImagePipelineAdapter(
        "LatentConsistencyModelImg2ImgPipeline",
        frozenset({"edit_image"}),
        LCM_DREAMSHAPER_REPO,
        artifact_pipeline_classes=(
            "LatentConsistencyModelPipeline",
            "LatentConsistencyModelImg2ImgPipeline",
        ),
        safe_serialization_required=True,
        max_inference_steps=50,
        max_reference_pixels=_MAX_IMAGE_OUTPUT_PIXELS,
    ),
    "StableDiffusionPAGPipeline": ImagePipelineAdapter(
        "StableDiffusionPAGPipeline",
        frozenset({"text_to_image"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline", "StableDiffusionPAGPipeline"),
        safe_serialization_required=True,
    ),
    "StableDiffusionPAGImg2ImgPipeline": ImagePipelineAdapter(
        "StableDiffusionPAGImg2ImgPipeline",
        frozenset({"edit_image"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=(
            "StableDiffusionPipeline",
            "StableDiffusionPAGImg2ImgPipeline",
        ),
        safe_serialization_required=True,
    ),
    "StableDiffusionPAGInpaintPipeline": ImagePipelineAdapter(
        "StableDiffusionPAGInpaintPipeline",
        frozenset({"inpaint"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=(
            "StableDiffusionPipeline",
            "StableDiffusionPAGInpaintPipeline",
        ),
        safe_serialization_required=True,
    ),
    "StableDiffusionControlNetPAGPipeline": ImagePipelineAdapter(
        "StableDiffusionControlNetPAGPipeline",
        frozenset({"control_image"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline", "StableDiffusionControlNetPAGPipeline"),
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=SD15_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        control_image_parameter="image",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "StableDiffusionControlNetPAGInpaintPipeline": ImagePipelineAdapter(
        "StableDiffusionControlNetPAGInpaintPipeline",
        frozenset({"control_inpaint"}),
        SD15_BASE_REPO,
        artifact_pipeline_classes=("StableDiffusionPipeline", "StableDiffusionControlNetPAGInpaintPipeline"),
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=SD15_CONTROLNET_CANNY_REPO,
        conditioning_component_class="ControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_scale_parameter="controlnet_conditioning_scale",
    ),
    "MarigoldDepthPipeline": ImagePipelineAdapter(
        "MarigoldDepthPipeline",
        frozenset({"depth_estimation"}),
        MARIGOLD_DEPTH_LCM_REPO,
        safe_serialization_required=True,
    ),
    "FluxPipeline": ImagePipelineAdapter(
        "FluxPipeline",
        frozenset({"text_to_image"}),
        FLUX_SCHNELL_REPO,
        compatible_repos=frozenset({FLUX_DEV_REPO, FLUX_DEV_FP8_REPO, FLUX_KREA_REPO}),
        safe_serialization_required=True,
        guidance_parameter="true_cfg_scale",
        secondary_guidance_parameter="guidance_scale",
        guidance_label="True CFG",
        secondary_guidance_label="Distilled Guidance",
    ),
    "Flux2Pipeline": ImagePipelineAdapter(
        "Flux2Pipeline",
        frozenset({"text_to_image", "edit_image", "multi_image_reference_edit"}),
        FLUX2_DEV_REPO,
        safe_serialization_required=True,
        max_reference_images=8,
    ),
    "Flux2KleinPipeline": ImagePipelineAdapter(
        "Flux2KleinPipeline",
        frozenset({"text_to_image", "edit_image", "multi_image_reference_edit"}),
        FLUX2_KLEIN_REPO,
        safe_serialization_required=True,
        max_reference_images=8,
    ),
    "Flux2KleinInpaintPipeline": ImagePipelineAdapter(
        "Flux2KleinInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        FLUX2_KLEIN_REPO,
        artifact_pipeline_classes=("Flux2KleinPipeline", "Flux2KleinInpaintPipeline"),
        safe_serialization_required=True,
    ),
    "Flux2KleinKVPipeline": ImagePipelineAdapter(
        "Flux2KleinKVPipeline",
        frozenset({"text_to_image", "edit_image", "multi_image_reference_edit"}),
        FLUX2_KLEIN_KV_REPO,
        safe_serialization_required=True,
        guidance_parameter=None,
        image_guidance_parameter=None,
        max_reference_images=8,
        min_output_side=64,
    ),
    "FluxImg2ImgPipeline": ImagePipelineAdapter(
        "FluxImg2ImgPipeline",
        frozenset({"edit_image"}),
        FLUX_DEV_REPO,
        compatible_repos=frozenset({FLUX_DEV_FP8_REPO}),
        artifact_pipeline_classes=("FluxPipeline", "FluxImg2ImgPipeline"),
        safe_serialization_required=True,
        guidance_parameter="true_cfg_scale",
        secondary_guidance_parameter="guidance_scale",
        guidance_label="True CFG",
        secondary_guidance_label="Distilled Guidance",
    ),
    "FluxInpaintPipeline": ImagePipelineAdapter(
        "FluxInpaintPipeline",
        frozenset({"inpaint"}),
        FLUX_DEV_REPO,
        compatible_repos=frozenset({FLUX_DEV_FP8_REPO}),
        artifact_pipeline_classes=("FluxPipeline", "FluxInpaintPipeline"),
        safe_serialization_required=True,
        guidance_parameter="true_cfg_scale",
        secondary_guidance_parameter="guidance_scale",
        guidance_label="True CFG",
        secondary_guidance_label="Distilled Guidance",
    ),
    "FluxFillPipeline": ImagePipelineAdapter(
        "FluxFillPipeline",
        frozenset({"inpaint", "outpaint"}),
        FLUX_FILL_REPO,
        safe_serialization_required=True,
        maximum_guidance_scale=30.0,
        stage_adapter="flux-fill-text:v1",
    ),
    "FluxControlNetPipeline": ImagePipelineAdapter(
        "FluxControlNetPipeline",
        frozenset({"control_image"}),
        FLUX_DEV_REPO,
        artifact_pipeline_classes=("FluxPipeline", "FluxControlNetPipeline"),
        safe_serialization_required=True,
        secondary_guidance_parameter="true_cfg_scale",
        secondary_guidance_default=1.0,
        guidance_label="Distilled Guidance",
        secondary_guidance_label="True CFG",
        conditioning_kind="controlnet",
        default_conditioning_repo=FLUX_CONTROLNET_CANNY_REPO,
        conditioning_component_class="FluxControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_scale_parameter="controlnet_conditioning_scale",
        conditioning_config_requirements=(("in_channels", 64), ("joint_attention_dim", 4096),
                                         ("pooled_projection_dim", 768)),
    ),
    "FluxControlNetImg2ImgPipeline": ImagePipelineAdapter(
        "FluxControlNetImg2ImgPipeline",
        frozenset({"control_edit_image"}),
        FLUX_DEV_REPO,
        artifact_pipeline_classes=("FluxPipeline", "FluxControlNetImg2ImgPipeline"),
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=FLUX_CONTROLNET_CANNY_REPO,
        conditioning_component_class="FluxControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_scale_parameter="controlnet_conditioning_scale",
        conditioning_config_requirements=(("in_channels", 64), ("joint_attention_dim", 4096),
                                         ("pooled_projection_dim", 768)),
    ),
    "FluxControlNetInpaintPipeline": ImagePipelineAdapter(
        "FluxControlNetInpaintPipeline",
        frozenset({"control_inpaint"}),
        FLUX_DEV_REPO,
        artifact_pipeline_classes=("FluxPipeline", "FluxControlNetInpaintPipeline"),
        safe_serialization_required=True,
        conditioning_kind="controlnet",
        default_conditioning_repo=FLUX_CONTROLNET_CANNY_REPO,
        conditioning_component_class="FluxControlNetModel",
        conditioning_component_parameter="controlnet",
        conditioning_scale_parameter="controlnet_conditioning_scale",
        conditioning_config_requirements=(("in_channels", 64), ("joint_attention_dim", 4096),
                                         ("pooled_projection_dim", 768)),
    ),
    "FluxControlPipeline": ImagePipelineAdapter(
        "FluxControlPipeline",
        frozenset({"control_image"}),
        FLUX_DEPTH_REPO,
        compatible_repos=frozenset({FLUX_CANNY_REPO, FLUX_CANNY_REPAIR_REPO}),
        safe_serialization_required=True,
        maximum_guidance_scale=30.0,
        stage_adapter="flux-control-text-image:v1",
    ),
    "FluxControlImg2ImgPipeline": ImagePipelineAdapter(
        "FluxControlImg2ImgPipeline",
        frozenset({"control_edit_image"}),
        FLUX_DEPTH_REPO,
        compatible_repos=frozenset({FLUX_CANNY_REPO, FLUX_CANNY_REPAIR_REPO}),
        artifact_pipeline_classes=("FluxControlPipeline", "FluxControlImg2ImgPipeline"),
        safe_serialization_required=True,
        maximum_guidance_scale=30.0,
    ),
    "FluxControlInpaintPipeline": ImagePipelineAdapter(
        "FluxControlInpaintPipeline",
        frozenset({"control_inpaint"}),
        FLUX_DEPTH_REPO,
        compatible_repos=frozenset({FLUX_CANNY_REPO, FLUX_CANNY_REPAIR_REPO}),
        artifact_pipeline_classes=("FluxControlPipeline", "FluxControlInpaintPipeline"),
        safe_serialization_required=True,
        maximum_guidance_scale=30.0,
    ),
    "FluxKontextPipeline": ImagePipelineAdapter(
        "FluxKontextPipeline",
        frozenset({"edit_image", "multi_image_reference_edit"}),
        FLUX_KONTEXT_REPO,
        compatible_repos=frozenset({FLUX_KONTEXT_NVFP4_REPO}),
        safe_serialization_required=True,
        guidance_parameter="true_cfg_scale",
        secondary_guidance_parameter="guidance_scale",
        secondary_guidance_default=2.5,
        guidance_label="True CFG",
        secondary_guidance_label="Distilled Guidance",
        multi_image_strategy="stitch_horizontal",
        max_reference_images=8,
    ),
    "FluxKontextInpaintPipeline": ImagePipelineAdapter(
        "FluxKontextInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        FLUX_KONTEXT_REPO,
        compatible_repos=frozenset({FLUX_KONTEXT_NVFP4_REPO}),
        artifact_pipeline_classes=("FluxKontextPipeline", "FluxKontextInpaintPipeline"),
        safe_serialization_required=True,
        preserve_explicit_outpaint_canvas=True,
        returns_inpaint_crop=True,
        guidance_parameter="true_cfg_scale",
        secondary_guidance_parameter="guidance_scale",
        secondary_guidance_default=2.5,
        guidance_label="True CFG",
        secondary_guidance_label="Distilled Guidance",
    ),
    # Virtual adapter class: FLUX Redux is a prior that supplies embeddings to
    # a base FLUX pipeline, not a standalone img2img checkpoint.
    "FluxReduxPipeline": ImagePipelineAdapter(
        "FluxReduxPipeline",
        frozenset({"edit_image", "multi_image_reference_edit"}),
        FLUX_REDUX_REPO,
        artifact_pipeline_classes=("FluxPriorReduxPipeline",),
        runtime_pipeline_classes=("FluxReduxPipelineBundle",),
        safe_serialization_required=True,
        # Current Diffusers performs the documented per-reference scaling and
        # weighted sum inside FluxPriorReduxPipeline. Keep the references as a
        # list and delegate the conditioning math to the upstream pipeline.
        multi_image_strategy="upstream_weighted_sum",
        max_reference_images=8,
        stage_adapter="flux-redux-prior:v1",
    ),
    "QwenImageEditInpaintPipeline": ImagePipelineAdapter(
        "QwenImageEditInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        QWEN_IMAGE_EDIT_REPO,
        compatible_repos=frozenset({QWEN_IMAGE_EDIT_PREQUANTIZED_REPO}),
        artifact_pipeline_classes=("QwenImageEditPipeline", "QwenImageEditInpaintPipeline"),
        guidance_parameter="true_cfg_scale",
        safe_serialization_required=True,
    ),
    "QwenImageImg2ImgPipeline": ImagePipelineAdapter(
        "QwenImageImg2ImgPipeline",
        frozenset({"edit_image"}),
        QWEN_IMAGE_2512_REPO,
        compatible_repos=frozenset({QWEN_IMAGE_2512_PREQUANTIZED_REPO}),
        artifact_pipeline_classes=("QwenImagePipeline", "QwenImageImg2ImgPipeline"),
        guidance_parameter="true_cfg_scale",
        safe_serialization_required=True,
    ),
    "QwenImageInpaintPipeline": ImagePipelineAdapter(
        "QwenImageInpaintPipeline",
        frozenset({"inpaint", "outpaint"}),
        QWEN_IMAGE_2512_REPO,
        compatible_repos=frozenset({QWEN_IMAGE_2512_PREQUANTIZED_REPO}),
        artifact_pipeline_classes=("QwenImagePipeline", "QwenImageInpaintPipeline"),
        guidance_parameter="true_cfg_scale",
        safe_serialization_required=True,
    ),
    "QwenImageEditPipeline": ImagePipelineAdapter(
        "QwenImageEditPipeline",
        frozenset({"edit_image"}),
        QWEN_IMAGE_EDIT_REPO,
        compatible_repos=frozenset({QWEN_IMAGE_EDIT_PREQUANTIZED_REPO}),
        guidance_parameter="true_cfg_scale",
        safe_serialization_required=True,
    ),
    "QwenImageEditPlusPipeline": ImagePipelineAdapter(
        "QwenImageEditPlusPipeline",
        frozenset({"edit_image", "multi_image_reference_edit"}),
        QWEN_IMAGE_EDIT_PLUS_REPO,
        guidance_parameter="true_cfg_scale",
        max_reference_images=8,
        safe_serialization_required=True,
    ),
}
# The generic raw loader's historical options are part of registered Block
# identities. A checkpoint-specific profile supplies its own exact chooser.
IMAGE_PIPELINE_CLASSES = [
    name for name, adapter in IMAGE_PIPELINE_ADAPTERS.items()
    if not adapter.requires_exact_checkpoint
]
IMAGE_PIPELINE_MODES = {name: set(adapter.modes) for name, adapter in IMAGE_PIPELINE_ADAPTERS.items()}
IMAGE_PIPELINE_MODE_OPTIONS = [
    "unconditional_image",
    "depth_estimation",
    "text_to_image",
    "edit_image",
    "layer_decomposition",
    "control_edit_image",
    "multi_image_reference_edit",
    "inpaint",
    "control_inpaint",
    "outpaint",
    "control_image",
]
DIFFUSERS_IMAGE_OFFLOAD_MODES = [
    OFFLOAD_MODE_NONE,
    OFFLOAD_MODE_MODEL_CPU,
    OFFLOAD_MODE_SEQUENTIAL_CPU,
    OFFLOAD_MODE_GROUP_CPU,
    OFFLOAD_MODE_GROUP_DISK,
]
QUANT_COMPONENTS = ["transformer", "transformer_2", "text_encoder", "text_encoder_2", "vae"]

IMAGE_ACTION_MODES = {
    "UnconditionalGenerate": ("unconditional_image",),
    "PredictMap": ("depth_estimation",),
    "Generate": ("text_to_image",),
    "Edit": ("edit_image", "multi_image_reference_edit"),
    "LayerDecompose": ("layer_decomposition",),
    "ControlEdit": ("control_edit_image",),
    "Inpaint": ("inpaint", "outpaint"),
    "ControlInpaint": ("control_inpaint",),
    "ControlGenerate": ("control_image",),
}

_IMAGE_CONTRACT_VISIBILITY_FIELDS = (
    "negative_prompt",
    "width",
    "height",
    "guidance_scale",
    "strength",
    "padding_mask_crop",
    "max_sequence_length",
    "reference_strength",
    "image_guidance_scale",
    "pag_scale",
    "pag_adaptive_scale",
    "conditioning_scale",
    "control_guidance_start",
    "control_guidance_end",
    "layers",
    "resolution",
    "cfg_normalize",
    "use_en_prompt",
)


@dataclass(frozen=True)
class ImageModeFieldContract:
    visible_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.visible_fields)) != len(self.visible_fields) or any(
            field not in _IMAGE_CONTRACT_VISIBILITY_FIELDS for field in self.visible_fields
        ):
            raise ValueError("Image mode contracts must declare unique reviewed visibility fields.")

    def field_param_overlay(self) -> dict[str, dict[str, bool]]:
        return {field: {"hidden": field not in self.visible_fields} for field in _IMAGE_CONTRACT_VISIBILITY_FIELDS}


def _image_field_contract(*visible_fields: str) -> ImageModeFieldContract:
    return ImageModeFieldContract(visible_fields=visible_fields)


_NEGATIVE_SIZE_GUIDANCE_SEQUENCE = (
    "negative_prompt",
    "width",
    "height",
    "guidance_scale",
    "max_sequence_length",
)
_SIZE_GUIDANCE_SEQUENCE = ("width", "height", "guidance_scale", "max_sequence_length")
_NEGATIVE_SIZE_GUIDANCE_STRENGTH_SEQUENCE = (
    "negative_prompt",
    "width",
    "height",
    "guidance_scale",
    "strength",
    "max_sequence_length",
)
_SIZE_GUIDANCE_STRENGTH_SEQUENCE = (
    "width",
    "height",
    "guidance_scale",
    "strength",
    "max_sequence_length",
)
_NEGATIVE_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE = (
    "negative_prompt",
    "width",
    "height",
    "guidance_scale",
    "strength",
    "padding_mask_crop",
    "max_sequence_length",
)
_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE = (
    "width",
    "height",
    "guidance_scale",
    "strength",
    "padding_mask_crop",
    "max_sequence_length",
)

IMAGE_MODE_FIELD_CONTRACTS = {
    "Ideogram46Pipeline": {
        mode: _image_field_contract("width", "height")
        for mode in ("text_to_image", "edit_image", "multi_image_reference_edit")
    },
    "QwenImage21Pipeline": {
        mode: _image_field_contract("negative_prompt", "width", "height", "guidance_scale")
        for mode in ("text_to_image", "edit_image", "multi_image_reference_edit")
    },
    "QwenImage21TurboPipeline": {
        mode: _image_field_contract("width", "height")
        for mode in ("text_to_image", "edit_image", "multi_image_reference_edit")
    },
    "DDPMPipeline": {
        "unconditional_image": _image_field_contract(),
    },
    "DDIMPipeline": {
        "unconditional_image": _image_field_contract(),
    },
    "ConsistencyModelPipeline": {
        "unconditional_image": _image_field_contract(),
    },
    "QwenImagePipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "QwenImageControlNetPipeline": {
        "control_image": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "max_sequence_length",
            "conditioning_scale",
            "control_guidance_start",
            "control_guidance_end",
        ),
    },
    "QwenImageLayeredPipeline": {
        "layer_decomposition": _image_field_contract(
            "negative_prompt",
            "guidance_scale",
            "max_sequence_length",
            "layers",
            "resolution",
            "cfg_normalize",
            "use_en_prompt",
        ),
    },
    "ZImagePipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "ZImageImg2ImgPipeline": {
        "edit_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_SEQUENCE),
    },
    "ZImageInpaintPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_SEQUENCE) for mode in ("inpaint", "outpaint")
    },
    "StableDiffusionXLPipeline": {
        "text_to_image": _image_field_contract("negative_prompt", "width", "height", "guidance_scale"),
    },
    "StableDiffusionXLTurboPipeline": {
        "text_to_image": _image_field_contract("width", "height"),
    },
    "StableDiffusionXLInstructPix2PixPipeline": {
        "edit_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "image_guidance_scale"
        ),
    },
    "StableDiffusionXLControlNetPipeline": {
        "control_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "conditioning_scale"
        ),
    },
    "StableDiffusionXLControlNetImg2ImgPipeline": {
        "control_edit_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "strength", "conditioning_scale"
        ),
    },
    "StableDiffusionXLControlNetInpaintPipeline": {
        "control_inpaint": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "strength",
            "padding_mask_crop",
            "conditioning_scale",
        ),
    },
    "HunyuanDiTPipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "max_sequence_length"
        ),
    },
    "HunyuanDiTPAGPipeline": {
        # The reviewed PAG call fixes its two encoder lengths internally and
        # does not accept max_sequence_length on the generation surface.
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "pag_scale", "pag_adaptive_scale"
        ),
    },
    "HunyuanDiTControlNetPipeline": {
        "control_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "conditioning_scale"
        ),
    },
    "StableDiffusionXLAdapterPipeline": {
        "control_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "conditioning_scale"
        ),
    },
    "StableDiffusionXLPAGPipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "pag_scale", "pag_adaptive_scale"
        ),
    },
    "StableDiffusionXLPAGImg2ImgPipeline": {
        "edit_image": _image_field_contract(
            "negative_prompt", "guidance_scale", "strength", "pag_scale", "pag_adaptive_scale"
        ),
    },
    "StableDiffusionXLPAGInpaintPipeline": {
        "inpaint": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "strength",
            "padding_mask_crop",
            "pag_scale",
            "pag_adaptive_scale",
        ),
    },
    "StableDiffusionXLControlNetPAGPipeline": {
        "control_image": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "conditioning_scale",
            "pag_scale",
            "pag_adaptive_scale",
        ),
    },
    "StableDiffusionXLControlNetPAGImg2ImgPipeline": {
        "control_edit_image": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "strength",
            "conditioning_scale",
            "pag_scale",
            "pag_adaptive_scale",
        ),
    },
    "SanaPipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "SanaPAGPipeline": {
        "text_to_image": _image_field_contract(
            *_NEGATIVE_SIZE_GUIDANCE_SEQUENCE, "pag_scale", "pag_adaptive_scale"
        ),
    },
    "SanaSprintPipeline": {
        "text_to_image": _image_field_contract("width", "height", "guidance_scale", "max_sequence_length"),
    },
    "SanaSprintImg2ImgPipeline": {
        "edit_image": _image_field_contract("width", "height", "guidance_scale", "strength", "max_sequence_length"),
    },
    "PixArtSigmaPipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "PixArtSigmaPAGPipeline": {
        "text_to_image": _image_field_contract(
            *_NEGATIVE_SIZE_GUIDANCE_SEQUENCE, "pag_scale", "pag_adaptive_scale"
        ),
    },
    "Kandinsky3Pipeline": {
        "text_to_image": _image_field_contract("negative_prompt", "width", "height", "guidance_scale"),
    },
    "Kandinsky3Img2ImgPipeline": {
        "edit_image": _image_field_contract("negative_prompt", "guidance_scale", "strength"),
    },
    "LongCatImagePipeline": {
        "text_to_image": _image_field_contract("negative_prompt", "width", "height", "guidance_scale"),
    },
    "LongCatImageEditPipeline": {
        "edit_image": _image_field_contract("negative_prompt", "guidance_scale"),
    },
    "LuminaPipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "max_sequence_length"
        ),
    },
    "Lumina2Pipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "max_sequence_length"
        ),
    },
    "OmniGenPipeline": {
        "text_to_image": _image_field_contract("width", "height", "guidance_scale"),
        **{
            mode: _image_field_contract("width", "height", "guidance_scale", "image_guidance_scale")
            for mode in ("edit_image", "multi_image_reference_edit")
        },
    },
    "OvisImagePipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "max_sequence_length"
        ),
    },
    "PRXPipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "max_sequence_length"
        ),
    },
    "NucleusMoEImagePipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "max_sequence_length"
        ),
    },
    "AuraFlowPipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "ChromaPipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "ChromaImg2ImgPipeline": {
        "edit_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_SEQUENCE),
    },
    "ChromaInpaintPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE)
        for mode in ("inpaint", "outpaint")
    },
    "CogView3PlusPipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "CogView4Pipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "ErnieImagePipeline": {
        "text_to_image": _image_field_contract("width", "height"),
    },
    "GlmImagePipeline": {
        "text_to_image": _image_field_contract(*_SIZE_GUIDANCE_SEQUENCE),
    },
    "JoyImageEditPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE)
        for mode in ("text_to_image", "edit_image")
    },
    "JoyImageEditPlusPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE)
        for mode in ("edit_image", "multi_image_reference_edit")
    },
    "DreamLitePipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "max_sequence_length"
        ),
        "edit_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "image_guidance_scale"
        ),
    },
    "DreamLiteMobilePipeline": {
        "text_to_image": _image_field_contract("width", "height", "max_sequence_length"),
        "edit_image": _image_field_contract("width", "height"),
    },
    "StableDiffusionXLImg2ImgPipeline": {
        "edit_image": _image_field_contract("negative_prompt", "guidance_scale", "strength"),
    },
    "StableDiffusionXLInpaintPipeline": {
        mode: _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "strength", "padding_mask_crop"
        )
        for mode in ("inpaint", "outpaint")
    },
    "StableDiffusionPipeline": {
        "text_to_image": _image_field_contract("negative_prompt", "width", "height", "guidance_scale"),
    },
    "StableDiffusionControlNetPipeline": {
        "control_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "conditioning_scale"
        ),
    },
    "StableDiffusionControlNetImg2ImgPipeline": {
        "control_edit_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "strength", "conditioning_scale"
        ),
    },
    "StableDiffusionControlNetInpaintPipeline": {
        "control_inpaint": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "strength",
            "padding_mask_crop",
            "conditioning_scale",
        ),
    },
    "StableDiffusionImg2ImgPipeline": {
        "edit_image": _image_field_contract("negative_prompt", "guidance_scale", "strength"),
    },
    "StableDiffusionInpaintPipeline": {
        mode: _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "strength", "padding_mask_crop"
        )
        for mode in ("inpaint", "outpaint")
    },
    "LatentConsistencyModelPipeline": {
        "text_to_image": _image_field_contract("width", "height", "guidance_scale"),
    },
    "LatentConsistencyModelImg2ImgPipeline": {
        "edit_image": _image_field_contract("guidance_scale", "strength"),
    },
    "StableDiffusionPAGPipeline": {
        "text_to_image": _image_field_contract(
            "negative_prompt", "width", "height", "guidance_scale", "pag_scale", "pag_adaptive_scale"
        ),
    },
    "StableDiffusionPAGImg2ImgPipeline": {
        "edit_image": _image_field_contract(
            "negative_prompt", "guidance_scale", "strength", "pag_scale", "pag_adaptive_scale"
        ),
    },
    "StableDiffusionPAGInpaintPipeline": {
        "inpaint": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "strength",
            "padding_mask_crop",
            "pag_scale",
            "pag_adaptive_scale",
        ),
    },
    "StableDiffusionControlNetPAGPipeline": {
        "control_image": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "conditioning_scale",
            "pag_scale",
            "pag_adaptive_scale",
        ),
    },
    "StableDiffusionControlNetPAGInpaintPipeline": {
        "control_inpaint": _image_field_contract(
            "negative_prompt",
            "width",
            "height",
            "guidance_scale",
            "strength",
            "padding_mask_crop",
            "conditioning_scale",
            "pag_scale",
            "pag_adaptive_scale",
        ),
    },
    "MarigoldDepthPipeline": {
        "depth_estimation": _image_field_contract(),
    },
    "FluxPipeline": {
        "text_to_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "Flux2Pipeline": {
        mode: _image_field_contract(*_SIZE_GUIDANCE_SEQUENCE)
        for mode in ("text_to_image", "edit_image", "multi_image_reference_edit")
    },
    "Flux2KleinPipeline": {
        mode: _image_field_contract(*_SIZE_GUIDANCE_SEQUENCE)
        for mode in ("text_to_image", "edit_image", "multi_image_reference_edit")
    },
    "Flux2KleinInpaintPipeline": {
        mode: _image_field_contract(*_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE) for mode in ("inpaint", "outpaint")
    },
    "Flux2KleinKVPipeline": {
        mode: _image_field_contract("width", "height", "max_sequence_length")
        for mode in ("text_to_image", "edit_image", "multi_image_reference_edit")
    },
    "FluxImg2ImgPipeline": {
        "edit_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_SEQUENCE),
    },
    "FluxInpaintPipeline": {
        "inpaint": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE),
    },
    "FluxFillPipeline": {
        mode: _image_field_contract(*_SIZE_GUIDANCE_STRENGTH_SEQUENCE) for mode in ("inpaint", "outpaint")
    },
    "FluxControlNetPipeline": {
        "control_image": _image_field_contract("negative_prompt", "width", "height", "guidance_scale",
            "max_sequence_length", "conditioning_scale", "control_guidance_start", "control_guidance_end"),
    },
    "FluxControlNetImg2ImgPipeline": {
        "control_edit_image": _image_field_contract("width", "height", "guidance_scale", "strength",
            "max_sequence_length", "conditioning_scale", "control_guidance_start", "control_guidance_end"),
    },
    "FluxControlNetInpaintPipeline": {
        "control_inpaint": _image_field_contract("width", "height", "guidance_scale", "strength",
            "padding_mask_crop", "max_sequence_length", "conditioning_scale",
            "control_guidance_start", "control_guidance_end"),
    },
    "FluxControlPipeline": {
        "control_image": _image_field_contract(*_SIZE_GUIDANCE_SEQUENCE),
    },
    "FluxControlImg2ImgPipeline": {
        "control_edit_image": _image_field_contract(
            "width", "height", "guidance_scale", "strength", "max_sequence_length"
        ),
    },
    "FluxControlInpaintPipeline": {
        "control_inpaint": _image_field_contract(
            "width",
            "height",
            "guidance_scale",
            "strength",
            "padding_mask_crop",
            "max_sequence_length",
        ),
    },
    "FluxKontextPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE)
        for mode in ("edit_image", "multi_image_reference_edit")
    },
    "FluxKontextInpaintPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE)
        for mode in ("inpaint", "outpaint")
    },
    "FluxReduxPipeline": {
        "edit_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
        "multi_image_reference_edit": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE, "reference_strength"),
    },
    "QwenImageEditInpaintPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE)
        for mode in ("inpaint", "outpaint")
    },
    "QwenImageImg2ImgPipeline": {
        "edit_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_SEQUENCE),
    },
    "QwenImageInpaintPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_STRENGTH_CROP_SEQUENCE)
        for mode in ("inpaint", "outpaint")
    },
    "QwenImageEditPipeline": {
        "edit_image": _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE),
    },
    "QwenImageEditPlusPipeline": {
        mode: _image_field_contract(*_NEGATIVE_SIZE_GUIDANCE_SEQUENCE)
        for mode in ("edit_image", "multi_image_reference_edit")
    },
}


def get_image_mode_field_contract(adapter: ImagePipelineAdapter, mode: str) -> ImageModeFieldContract:
    contracts = IMAGE_MODE_FIELD_CONTRACTS.get(adapter.pipeline_class)
    if contracts is None or tuple(contracts) != adapter.mode_options:
        raise RuntimeError(f"Image adapter {adapter.pipeline_class} has an incomplete reviewed field contract.")
    contract = contracts.get(mode)
    if contract is None:
        raise ValueError(f"{adapter.pipeline_class} does not support image mode {mode}.")
    return contract


_REMOVED_IMAGE_PIPELINE_ERRORS = {
    "StableDiffusionAdapterPipeline": (
        "StableDiffusionAdapterPipeline requires a separately loaded T2IAdapter. The reviewed official SD1.5 "
        "Canny adapter currently publishes legacy PyTorch .bin weights only, so MoDiff cannot expose an exact "
        "runnable pair under its safetensors-only auxiliary policy."
    ),
}


def repo_value(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("value") or "")
    return str(value or "")


def get_image_pipeline_adapter(name: Any) -> ImagePipelineAdapter:
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("A registered Diffusers image pipeline class is required.")
    removed_reason = _REMOVED_IMAGE_PIPELINE_ERRORS.get(name)
    if removed_reason:
        raise ValueError(removed_reason)
    adapter = IMAGE_PIPELINE_ADAPTERS.get(name)
    if adapter is None:
        supported = ", ".join(IMAGE_PIPELINE_ADAPTERS)
        raise ValueError(f"Unsupported Diffusers image pipeline class {name!r}. Supported classes: {supported}.")
    return adapter


def _loader_image_pipeline_adapter(values: Any) -> ImagePipelineAdapter:
    if not isinstance(values, dict):
        raise ValueError("Diffusers image loader values must be an object.")
    return get_image_pipeline_adapter(values.get("pipeline_class"))


def _loader_image_mode(values: Any, adapter: ImagePipelineAdapter) -> str:
    mode = values.get("mode") if isinstance(values, dict) else None
    if not isinstance(mode, str) or not mode or mode != mode.strip():
        raise ValueError("A registered Diffusers image mode is required.")
    if mode not in adapter.modes:
        supported = ", ".join(adapter.mode_options)
        raise ValueError(f"{adapter.pipeline_class} does not support {mode}. Supported modes: {supported}.")
    return mode


def _canonical_image_model_source(source: Any, *, label: str = "Diffusers image model") -> str:
    if not isinstance(source, str) or not source or source != source.strip():
        raise ValueError(f"{label} source must be exactly hub or local.")
    normalized = source.casefold()
    if normalized not in _IMAGE_MODEL_SOURCES:
        raise ValueError(f"{label} source must be exactly hub or local.")
    return normalized


def _managed_image_repositories() -> dict[str, str]:
    return {
        repository.casefold(): repository
        for registered_adapter in IMAGE_PIPELINE_ADAPTERS.values()
        for repository in registered_adapter.managed_repos
    }


def _validated_image_hub_repository(value: str, *, label: str) -> str:
    if value.count("/") != 1:
        raise ValueError(f"{label} must use an exact Hugging Face namespace/repository ID.")
    try:
        validate_hf_repo_id(value)
    except ValueError as error:
        raise ValueError(f"{label} must use an exact Hugging Face namespace/repository ID.") from error
    try:
        resolves_locally = Path(value).expanduser().exists()
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{label} could not be validated as a Hugging Face repository ID.") from error
    if resolves_locally:
        raise ValueError(
            f"{label} resolves to an existing local filesystem target. Select source=local for local models."
        )
    return value


def resolve_image_model_selection(adapter: ImagePipelineAdapter, value: Any):
    """Return one canonical Hub/local selection for the chosen adapter."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return {"source": "hub", "value": adapter.default_repo}
    if isinstance(value, dict):
        source = _canonical_image_model_source(value.get("source"))
        raw_selected = value.get("value")
        if not isinstance(raw_selected, str):
            raise ValueError("Diffusers image model value must be a repository ID or local path string.")
        selected = raw_selected.strip()
        if not selected:
            if source == "hub":
                return {"source": "hub", "value": adapter.default_repo}
            raise ValueError("A local Diffusers image model path is required.")
    elif isinstance(value, str):
        source = "hub"
        selected = value.strip()
    else:
        raise ValueError("Diffusers image model selection must be a repository ID or a hub/local selection object.")

    if source == "local":
        if adapter.requires_exact_checkpoint:
            raise ValueError(f"{adapter.pipeline_class} requires the reviewed Hub checkpoint {adapter.default_repo}.")
        return {"source": "local", "value": selected}

    selected = _validated_image_hub_repository(selected, label="Diffusers image model repository")
    managed_repos = _managed_image_repositories()
    selected_key = selected.casefold()
    if adapter.evaluation_profile_id and selected_key != adapter.default_repo.casefold():
        raise ValueError(f"{adapter.pipeline_class} requires the reviewed Hub checkpoint {adapter.default_repo}.")
    compatible_repos = {repo.casefold() for repo in adapter.managed_repos}
    if selected_key in managed_repos and selected_key not in compatible_repos:
        return {"source": "hub", "value": adapter.default_repo}
    if adapter.checkpoint_sample_sigmas and selected_key != adapter.default_repo.casefold():
        raise ValueError(f"{adapter.pipeline_class} requires the reviewed Hub checkpoint {adapter.default_repo}.")
    return {"source": "hub", "value": managed_repos.get(selected_key, selected)}


def _normalize_image_revision(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or value != value.strip():
        raise ValueError("Diffusers image revision must be an exact trimmed string.")
    return value


def resolve_image_pipeline_revision(model_selection: Any, revision: Any) -> str:
    """Resolve one immutable Hub revision or reject unsupported local execution."""

    if not isinstance(model_selection, dict):
        raise ValueError("Diffusers image model selection must be normalized before revision resolution.")
    source = _canonical_image_model_source(model_selection.get("source"))
    model_id = model_selection.get("value")
    if not isinstance(model_id, str) or not model_id or model_id != model_id.strip():
        raise ValueError("Diffusers image model value must be a nonblank canonical string.")
    requested = _normalize_image_revision(revision)
    if source == "local":
        raise ValueError(
            "Local standard Diffusers pipeline loading is contract-only until MoDiff has a reviewed local "
            "pipeline-directory index. Install or select a pinned Hub pipeline through Model Manager."
        )

    pin = catalog_repository_pin(model_id)
    if pin is not None:
        expected = catalog_revision(model_id)
        if requested and requested != expected:
            raise ValueError(
                f"Cataloged Diffusers image repository {model_id!r} must use its reviewed commit {expected}; "
                f"received {requested!r}."
            )
        return str(expected)
    if not requested:
        raise ValueError(
            f"Custom Diffusers image repository {model_id!r} requires an explicit lowercase 40-character commit."
        )
    if requested != requested.lower() or not IMMUTABLE_HUB_REVISION.fullmatch(requested):
        raise ValueError("A custom Diffusers image repository revision must be a lowercase 40-character commit.")
    return requested


def resolve_image_conditioning_selection(
    adapter: ImagePipelineAdapter,
    kind: Any,
    model_selection: Any,
    revision: Any,
) -> tuple[dict[str, str] | None, str | None]:
    """Resolve one immutable, safetensors-only auxiliary image component."""

    if adapter.conditioning_kind is None:
        if kind not in (None, "", "none"):
            raise ValueError(f"{adapter.pipeline_class} does not accept an auxiliary conditioning component.")
        if revision not in (None, ""):
            raise ValueError(f"{adapter.pipeline_class} does not accept an auxiliary conditioning revision.")
        return None, None

    if kind in (None, ""):
        kind = adapter.conditioning_kind
    if kind != adapter.conditioning_kind:
        raise ValueError(
            f"{adapter.pipeline_class} requires conditioning_kind={adapter.conditioning_kind!r}."
        )
    if model_selection in (None, "", {}):
        model_selection = {"source": "hub", "value": adapter.default_conditioning_repo}
    if isinstance(model_selection, str):
        source = "hub"
        selected = model_selection
    elif isinstance(model_selection, dict):
        source = _canonical_image_model_source(
            model_selection.get("source"), label="Diffusers image conditioning model"
        )
        selected = model_selection.get("value")
    else:
        raise ValueError("Diffusers image conditioning model must be a Hub selection object.")
    if source != "hub":
        raise ValueError(
            "Local image conditioning components remain contract-only until a reviewed local safetensors index exists."
        )
    if not isinstance(selected, str) or not selected or selected != selected.strip():
        raise ValueError("Diffusers image conditioning model requires an exact repository ID.")
    repository = _validated_image_hub_repository(
        selected, label="Diffusers image conditioning model repository"
    )
    pin = catalog_repository_pin(repository)
    canonical_repository = str(pin.get("repo")) if pin is not None else repository
    requested_revision = _normalize_image_revision(revision)
    if pin is not None:
        expected_revision = catalog_revision(canonical_repository)
        if requested_revision and requested_revision != expected_revision:
            raise ValueError(
                f"Cataloged conditioning repository {canonical_repository!r} must use its reviewed commit "
                f"{expected_revision}; received {requested_revision!r}."
            )
        resolved_revision = str(expected_revision)
    else:
        if not requested_revision:
            raise ValueError(
                f"Custom conditioning repository {repository!r} requires an explicit lowercase 40-character commit."
            )
        if requested_revision != requested_revision.lower() or not IMMUTABLE_HUB_REVISION.fullmatch(
            requested_revision
        ):
            raise ValueError("A custom conditioning revision must be a lowercase 40-character commit.")
        resolved_revision = requested_revision
    return {"source": "hub", "value": canonical_repository}, resolved_revision


def _loader_conditioning_selection(adapter, values):
    configs = values.get('control_components')
    if configs is not None:
        validate_control_components(adapter.load_pipeline_class, configs)
        return {'source': 'hub', 'value': configs[0].repository}, configs[0].revision
    return resolve_image_conditioning_selection(adapter, values.get('conditioning_kind'),
        values.get('conditioning_model_id'), values.get('conditioning_revision'))


def image_model_field_options(adapter: ImagePipelineAdapter) -> dict[str, Any]:
    classes = list(adapter.model_filter_classes)
    return {
        "noValidation": True,
        "sources": ["hub"] if adapter.requires_exact_checkpoint else ["hub", "local"],
        "filter": {
            "hub": {"className": classes},
            "local": {"className": classes},
        },
    }


def image_operation_loader_defaults(adapter: ImagePipelineAdapter) -> dict[str, Any]:
    """Seed new canonical operations with the reviewed task's loading recipe.

    Some unconditional samplers lack execution-device-aware offload or
    convert tensors directly to NumPy. Their existing creator recipe is
    resident float32. Do not rewrite saved loaders or their generic schema.
    """
    if adapter.modes == frozenset({"unconditional_image"}):
        return {"dtype": "float32", "auto_offload": False, "offload_mode": OFFLOAD_MODE_NONE}
    return {}


def image_loader_field_params(adapter: ImagePipelineAdapter) -> dict[str, dict[str, Any]]:
    """Selected loader presentation shared by ordinary fields and compiled Blocks.

    This publishes schema only. Existing model/component/revision values are
    never reseeded by compiling or by an unrelated field update.
    """
    has_conditioning = adapter.conditioning_kind is not None
    profile_options = (
        {"pipeline_class": {"options": [adapter.pipeline_class]}} if adapter.requires_exact_checkpoint else {}
    )
    if adapter.evaluation_profile_id:
        profile_options.update({
            "quantization_mode": {"options": ["none"], "hidden": True},
            "quantized_components": {"hidden": True},
            "offload_mode": {"options": [OFFLOAD_MODE_NONE, OFFLOAD_MODE_MODEL_CPU]},
        })
        # No external component overrides have been reviewed for the
        # evaluation profile. Reference images go straight to Edit Image.
        for key in ("prequantized_transformer", "control_components", "image_prompt_adapter"):
            profile_options[key] = {"hidden": True}
    return {
        **profile_options,
        "mode": {"options": list(adapter.mode_options), "default": adapter.mode_options[0]},
        "model_id": {"fieldOptions": image_model_field_options(adapter)},
        "conditioning_kind": {"hidden": not has_conditioning,
                              "options": [adapter.conditioning_kind] if has_conditioning else ["none"]},
        "conditioning_model_id": {
            "hidden": not has_conditioning,
            "fieldOptions": {"noValidation": True, "sources": ["hub"],
                "filter": {"hub": {"className": [adapter.conditioning_component_class]
                                   if has_conditioning else []}}},
        },
        "conditioning_revision": {"hidden": not has_conditioning},
    }


# An optional call input does not establish a latent layout or a decoder.
# Admit exact producers only after their matching decode path is reviewed.
_LATENT_OUTPUT_PIPELINES = frozenset({
    'FluxPipeline', 'FluxImg2ImgPipeline', 'FluxInpaintPipeline', 'FluxKontextPipeline',
    'FluxKontextInpaintPipeline', 'FluxFillPipeline', 'FluxControlPipeline',
    'FluxControlImg2ImgPipeline', 'FluxControlInpaintPipeline', 'FluxControlNetPipeline',
    'FluxControlNetImg2ImgPipeline', 'FluxControlNetInpaintPipeline', 'Flux2Pipeline',
    'Flux2KleinPipeline', 'Flux2KleinInpaintPipeline', 'Flux2KleinKVPipeline', 'QwenImage21Pipeline',
})


def _image_output_options(adapter: ImagePipelineAdapter, action: str) -> list[str]:
    options = ['pil'] if action in {'Inpaint', 'ControlInpaint'} else (
        ['pil', 'np'] if action == 'LayerDecompose' else ['pil', 'np', 'pt'])
    if adapter.load_pipeline_class in _LATENT_OUTPUT_PIPELINES:
        options = ['pil', 'np', 'pt', 'latent']
    return options


def _image_or_latent_result(result: Any, values: dict[str, Any]) -> dict[str, Any]:
    output = getattr(result, 'images', result)
    if values['output_type'] == 'latent':
        import torch
        if not isinstance(output, torch.Tensor) or output.ndim < 3:
            raise ValueError('output_type=latent requires an upstream latent tensor with at least three dimensions.')
        # Packed sequence lengths are not pixel dimensions. Preserve the exact
        # upstream layout/storage; never feed these values to image consumers.
        return {'images': None, 'latents_out': output, 'width_out': None, 'height_out': None}
    width, height = output_image_dimensions(output, values['output_type'])
    return {'images': output, 'latents_out': None,
            'width_out': width if width is not None else values['width'],
            'height_out': height if height is not None else values['height']}


def image_pipeline_contract(adapter: ImagePipelineAdapter, mode: str) -> dict[str, Any]:
    field_contract = get_image_mode_field_contract(adapter, mode)
    field_params = field_contract.field_param_overlay()
    if adapter.supports_reference_snapback and mode in ("edit_image", "multi_image_reference_edit"):
        field_params.update(edit_size={"hidden": False}, snapback={"hidden": False})
    if adapter.recommended_inference_steps is not None:
        field_params["num_inference_steps"] = {"hidden": False, "default": adapter.recommended_inference_steps}
    for key in PIPELINE_CALL_INPUTS.get(adapter.load_pipeline_class, ()):
        field_params[key] = {"hidden": False}
        defaults = CALL_INPUT_DEFAULTS.get(adapter.load_pipeline_class, {})
        if key in defaults:
            field_params[key]["default"] = defaults[key]
    if adapter.checkpoint_sample_sigmas:
        field_params["sigmas"] = {"hidden": True}
        field_params["guidance_scale"]["default"] = adapter.fixed_guidance_scale
        field_params["num_inference_steps"] = {
            "hidden": True, "default": len(adapter.checkpoint_sample_sigmas),
        }
    if adapter.secondary_guidance_parameter is not None:
        field_params["guidance_scale"] = {**field_params["guidance_scale"], "label": adapter.guidance_label}
        field_params["use_guidance_scale_2"] = {
            "hidden": False, "label": f"Override {adapter.secondary_guidance_label}", "default": False,
        }
        field_params["guidance_scale_2"] = {
            "hidden": False, "label": adapter.secondary_guidance_label,
            "default": adapter.secondary_guidance_default,
            "description": "Used only when its override toggle is enabled; otherwise retain the upstream default.",
        }
    if adapter.maximum_guidance_scale != 20.0:
        field_params["guidance_scale"] = {
            **field_params["guidance_scale"],
            "max": adapter.maximum_guidance_scale,
        }
    if (
        adapter.min_output_side != 16
        or adapter.max_output_side != 2048
        or adapter.output_side_step != 16
    ):
        for field in ("width", "height"):
            field_params[field] = {
                **field_params[field],
                "min": adapter.min_output_side,
                "max": adapter.max_output_side,
                "step": adapter.output_side_step,
            }
    if adapter.max_sequence_length != 512:
        field_params["max_sequence_length"] = {
            **field_params["max_sequence_length"],
            "default": min(256, adapter.max_sequence_length),
            "max": adapter.max_sequence_length,
        }
    if adapter.layer_resolutions:
        field_params["layers"] = {
            **field_params["layers"],
            "default": min(4, adapter.max_layers),
            "min": adapter.min_layers,
            "max": adapter.max_layers,
        }
        field_params["resolution"] = {
            **field_params["resolution"],
            "options": list(adapter.layer_resolutions),
            "default": adapter.layer_resolutions[0],
        }
    actions = {
        action: [candidate for candidate in adapter.mode_options if candidate in accepted_modes]
        for action, accepted_modes in IMAGE_ACTION_MODES.items()
    }
    connection_actions = None
    if adapter.stage_adapter is not None:
        actions.update({key: [mode] for key in ('EncodeInputs', 'Denoise', 'DecodeLatents')})
        connection_actions = {key: values for key, values in actions.items() if values}
    if adapter.load_pipeline_class in _LATENT_OUTPUT_PIPELINES:
        action = next(action for action, modes in actions.items() if mode in modes)
        connection_actions = {
            **{candidate: modes for candidate, modes in actions.items() if modes},
            "DecodeLatents": [mode],
        }
        field_params['output_type'] = {'options': _image_output_options(adapter, action)}
        field_params['latents_out'] = {'hidden': False}
    contract = {
        "schemaVersion": 1,
        "library": "diffusers",
        "mediaKind": "image",
        "pipelineClass": adapter.pipeline_class,
        "mode": mode,
        "modes": list(adapter.mode_options),
        "actions": {action: modes for action, modes in actions.items() if modes},
        "fieldParams": field_params,
    }
    if connection_actions is not None:
        contract["connectionActions"] = connection_actions
    if adapter.max_output_pixels != _MAX_IMAGE_OUTPUT_PIXELS:
        contract["maxOutputPixels"] = adapter.max_output_pixels
    if mode == "unconditional_image":
        optional_fields = set(adapter.unconditional_optional_fields)
        contract["actionFieldParams"] = {
            "eta": {"hidden": "eta" not in optional_fields},
            "class_label": {"hidden": "class_label" not in optional_fields},
        }
    if mode == "depth_estimation":
        contract["predictionMap"] = {
            "schemaVersion": 1,
            "kinds": ["depth"],
            "semantics": "relative_depth",
            "layout": "NHWC",
            "dtype": "float32",
            "valueRange": [0.0, 1.0],
            "nearValue": 0.0,
            "farValue": 1.0,
        }
    return contract


def image_stage_encode_params(params: dict[str, Any], pipeline_class: str) -> dict[str, Any]:
    """Remove only unconsumed encoder scalar controls from selected new schemas.

    Whole-action and imported runtime parameters retain their old contract.
    Hidden descriptors would still be exported, so selected stage declarations
    omit absent scalar controls instead of presenting inert authoring values.
    """
    adapter = get_image_pipeline_adapter(pipeline_class)
    if adapter.stage_adapter is None:
        raise ValueError('Selected image encoder fields require a declared stage adapter.')
    from modules.DiffusersImage.stage_execution import strategy_for_key
    fields = strategy_for_key(adapter.stage_adapter).encode_fields
    scalar_controls = {'width', 'height', 'seed', 'max_sequence_length', 'num_images_per_prompt', 'sigmas'}
    result = {key: value for key, value in params.items() if key not in scalar_controls or key in fields}
    if 'num_images_per_prompt' in result:
        result['num_images_per_prompt'] = {**result['num_images_per_prompt'], 'default': 1}
    return result


_RESTORATION_PARAMS = {
    "restoration_advanced": {
        "label": "Advanced restoration", "type": "bool", "default": False,
        "description": "Tune how the original pixels return after editing. Use the first image size.",
    },
    "restoration_threshold": {
        "label": "Change threshold", "type": "float", "default": 15.0, "min": 0.0, "max": 255.0, "step": 0.5,
        "description": "Higher values bring back more of the original. Lower values keep smaller edits.",
    },
    "restoration_blur": {
        "label": "Detection blur (px)", "type": "float", "default": 8.0, "min": 0.0, "max": 64.0, "step": 0.5,
        "description": "Smooth the difference map before detecting changes. Zero keeps fine differences.",
    },
    "restoration_feather": {
        "label": "Edge feather (px)", "type": "float", "default": 60.0, "min": 0.0, "max": 512.0, "step": 1.0,
        "description": "Blend the edit back into the source across this distance. Zero gives a hard edge.",
    },
    "restoration_shading": {
        "label": "Match shading", "type": "bool", "default": True,
        "description": "Adjust the edit's colours to match nearby source pixels.",
    },
    "restoration_mask": {
        "label": "Keep edit mask", "type": "image", "display": "input", "required": False,
        "description": "White keeps the edit. Black uses automatic change detection. Applied after generation when restoration is on.",
    },
}


def image_action_params(params: dict, pipeline_class: str, action: str) -> dict:
    """Keep private caption fields out of unrelated operation and Block schemas."""
    if action == "EncodeInputs":
        return image_stage_encode_params(params, pipeline_class)
    # Inpaint and Control also inherit Edit.params. Exposing an unused
    # hidden field there would change existing Block definition hashes.
    if not {"layout_conditioning", "edit_size", "snapback", *_RESTORATION_PARAMS}.intersection(params):
        return params
    adapter = get_image_pipeline_adapter(pipeline_class)
    selected = dict(params)
    if action != "Generate" or not adapter.supports_structured_captions:
        selected.pop("layout_conditioning", None)
    if action != "Edit" or not adapter.supports_reference_snapback:
        for field in ("edit_size", "snapback", *_RESTORATION_PARAMS):
            selected.pop(field, None)
    return selected


def image_action_field_params(contract: dict[str, Any], action: str) -> dict:
    """The same task overlay for dynamic nodes and read-only operation discovery."""
    if action == "UnconditionalGenerate":
        return contract.get("actionFieldParams", {})
    if action == "PredictMap":
        return {}
    if action == 'DecodeLatents' and get_image_pipeline_adapter(contract['pipelineClass']).stage_adapter is not None:
        adapter = get_image_pipeline_adapter(contract['pipelineClass'])
        return {'latent_binding': {'required': adapter.load_pipeline_class not in _LATENT_OUTPUT_PIPELINES},
                'width': {'display': 'input'}, 'height': {'display': 'input'}}
    if action == 'Denoise':
        adapter = get_image_pipeline_adapter(contract['pipelineClass'])
        return {**{key: {'hidden': True} for key in CALL_INPUT_PARAMS},
                **contract['fieldParams'], 'latents_out': {'hidden': False},
                'num_inference_steps': {'min': 1, 'max': adapter.max_inference_steps}}
    if action == 'EncodeInputs':
        mode = contract['mode']
        return {
            **image_stage_encode_params(contract['fieldParams'], contract['pipelineClass']),
            **{field: {'required': needed, 'hidden': not needed}
               for field, needed in (
                  ('image', mode in {'edit_image', 'multi_image_reference_edit', 'inpaint', 'outpaint'}),
                  ('mask_image', mode in {'inpaint', 'outpaint'}), ('control_image', mode == 'control_image'))},
        }
    fields = {
        field: {"hidden": True}
        for field in ("use_guidance_scale_2", "guidance_scale_2", "latents_out", *CALL_INPUT_PARAMS)
    }
    adapter = get_image_pipeline_adapter(contract["pipelineClass"])
    if action == "Edit" and adapter.supports_reference_snapback:
        fields.update({key: {"hidden": False} for key in _RESTORATION_PARAMS})
    if action in {"Generate", "Edit"} and adapter.supports_structured_captions:
        fields["prompt"] = {"fieldOptions": {"captionGuide": caption_guide(contract["mode"])}}
        if action == "Generate":
            fields["layout_conditioning"] = {"hidden": False}
    return {
        **fields,
        **contract["fieldParams"],
        # Keep bounds out of the persisted signal identity.
        "num_inference_steps": {
            **contract["fieldParams"].get("num_inference_steps", {}),
            "min": len(adapter.checkpoint_sample_sigmas) or 1,
            "max": adapter.max_inference_steps,
        },
    }


def get_image_operation_contracts(modules) -> list[dict]:
    from modiff.operation_contracts import build_pipeline_operation_contract
    from modiff.diffusers_evaluation_runtime import selected_diffusers_evaluation_authoring_profile_ids

    result = []
    evaluation_profiles = selected_diffusers_evaluation_authoring_profile_ids()
    for pipeline_class, adapter in sorted(IMAGE_PIPELINE_ADAPTERS.items()):
        if adapter.evaluation_profile_id and adapter.evaluation_profile_id not in evaluation_profiles:
            continue
        for mode in adapter.mode_options:
            contract = image_pipeline_contract(adapter, mode)
            actions = [("LoadPipeline", "diffusion.load_models", image_loader_field_params(adapter))]
            for action, modes in contract["actions"].items():
                if mode in modes:
                    operation = {
                        "PredictMap": "diffusion.predict_map",
                        "LayerDecompose": "diffusion.decompose_layers",
                        "EncodeInputs": "diffusion.encode_image",
                        "Denoise": "diffusion.denoise",
                        "DecodeLatents": "diffusion.decode_latents",
                    }.get(action, "diffusion.generate_image")
                    actions.append((action, operation, image_action_field_params(contract, action)))
            for action, operation, fields in actions:
                selected_modules = modules
                if action != 'LoadPipeline':
                    declaration = modules.get('modules.DiffusersImage', {}).get(action)
                    if declaration is None:
                        continue
                    selected_modules = {**modules, 'modules.DiffusersImage': {
                        **modules['modules.DiffusersImage'], action: {**declaration,
                            'params': image_action_params(declaration['params'], pipeline_class, action)}}}
                record = build_pipeline_operation_contract(
                    selected_modules, pipeline_class=pipeline_class, task=mode, operation_id=operation,
                    node_key=f"modules.DiffusersImage.{action}", field_overrides=fields,
                    loader=action == "LoadPipeline",
                    stage_node_type={"EncodeInputs": "image_encoder", "Denoise": "denoise",
                        "DecodeLatents": "decoder"}.get(action),
                )
                if record is not None:
                    result.append(record)
    return result


_LEGACY_FIXED_IMAGE_SIZE_CONTRACTS = frozenset({
    ('ErnieImagePipeline', 'text_to_image'),
    ('GlmImagePipeline', 'text_to_image'),
    ('HunyuanDiTControlNetPipeline', 'control_image'),
    ('HunyuanDiTPAGPipeline', 'text_to_image'),
    ('HunyuanDiTPipeline', 'text_to_image'),
    ('Kandinsky3Img2ImgPipeline', 'edit_image'),
    ('Kandinsky3Pipeline', 'text_to_image'),
})
_LEGACY_IMAGE_SEQUENCE_LENGTH_CONTRACTS = frozenset({
    ('JoyImageEditPipeline', 'edit_image'),
    ('JoyImageEditPipeline', 'text_to_image'),
    ('JoyImageEditPlusPipeline', 'edit_image'),
    ('JoyImageEditPlusPipeline', 'multi_image_reference_edit'),
})


def _compatible_image_contract(signal: Any, expected: dict[str, Any]) -> bool:
    """Accept reviewed historical presentations without relaxing runtime constraints.

    These five existing pipelines keep their original guidance argument mapping.
    Missing opt-in controls are presentation-only and cannot enable an override.
    Other pipelines and all identity/action/port fields still require equality.
    """
    if signal == expected:
        return True
    pair = (expected['pipelineClass'], expected['mode'])
    if pair[0] == "Ideogram46Pipeline":
        # Only the original 2K presentation. Keep mode, fields and wiring exact.
        old = {key: value for key, value in expected.items() if key != "maxOutputPixels"}
        old["fieldParams"] = {
            key: {**params, "max": 2048} if key in ("width", "height") else params
            for key, params in expected["fieldParams"].items() if key not in ("edit_size", "snapback")
        }
        if signal == old:
            return True
    previous_bounds = {}
    if pair in _LEGACY_FIXED_IMAGE_SIZE_CONTRACTS:
        previous_bounds = {field: {'min': 1024, 'max': 1024} for field in ('width', 'height')}
    elif pair in _LEGACY_IMAGE_SEQUENCE_LENGTH_CONTRACTS:
        previous_bounds = {'max_sequence_length': {'max': 2048}}
    if previous_bounds:
        # Keep all other signal fields exact. The callback publishes the live
        # bounds and runtime preflight still validates against the live adapter.
        fields = expected['fieldParams']
        previous = {**expected, 'fieldParams': {**fields, **{
            field: {**fields[field], **bounds} for field, bounds in previous_bounds.items()
        }}}
        if signal == previous:
            return True
    if 'EncodeInputs' in expected['actions']:
        # Preserve only the exact pre-stage signal. The original whole action,
        # raw-decode eligibility, task, identity and fields remain unchanged.
        adapter = get_image_pipeline_adapter(expected['pipelineClass'])
        if adapter.stage_adapter is not None:
            previous = {**expected, 'actions': {key: value for key, value in expected['actions'].items()
                if key not in {'EncodeInputs', 'Denoise', 'DecodeLatents'}}}
            if adapter.load_pipeline_class in _LATENT_OUTPUT_PIPELINES:
                previous['connectionActions'] = {key: value for key, value in expected['connectionActions'].items()
                    if key not in {'EncodeInputs', 'Denoise'}}
            else:
                previous.pop('connectionActions', None)
            if _compatible_image_contract(signal, previous):
                return True
    if expected["pipelineClass"] in {"FluxControlImg2ImgPipeline", "FluxControlInpaintPipeline"} and expected["fieldParams"]["guidance_scale"].get("max") == 30.0:
        # Earlier saved contracts lacked the model-card guidance bound. Accept
        # that exact presentation (including older optional-field generations)
        # without rewriting saved controls or accepting identity/port drift.
        previous = {**expected, "fieldParams": {**expected["fieldParams"],
            "guidance_scale": {key: value for key, value in expected["fieldParams"]["guidance_scale"].items()
                               if key != "max"}}}
        if _compatible_image_contract(signal, previous):
            return True
    previous_fields = dict(expected["fieldParams"])
    # Redux acquired these prior inputs after its scale controls. Other FLUX
    # pipelines already exposed them: do not admit a partial contract there.
    if expected["pipelineClass"] == "FluxReduxPipeline":
        previous_fields = {key: value for key, value in previous_fields.items()
                           if key not in {"prompt_2", "prompt_embeds", "pooled_prompt_embeds"}}
        if signal == {**expected, "fieldParams": previous_fields}:
            return True
    for added_fields in reversed(CALL_INPUT_ADDITIONS):
        previous_fields = {key: value for key, value in previous_fields.items() if key not in added_fields}
        if signal == {**expected, "fieldParams": previous_fields}:
            return True
    # Optional sockets are absent on historical definitions. Accept only their
    # exact prior presentation, never unrelated identity/action/field drift.
    fields_without_optional = {key: value for key, value in previous_fields.items()
                               if key not in CALL_INPUT_PARAMS}
    previous = {**expected, "fieldParams": fields_without_optional}
    if signal == previous:
        return True
    if expected["pipelineClass"] not in {
        "FluxPipeline", "FluxImg2ImgPipeline", "FluxInpaintPipeline",
        "FluxKontextPipeline", "FluxKontextInpaintPipeline",
    }:
        return False
    legacy_fields = {key: dict(value) for key, value in fields_without_optional.items()
                     if key not in {"guidance_scale_2", "use_guidance_scale_2"}}
    legacy_fields["guidance_scale"].pop("label", None)
    return signal == {**expected, "fieldParams": legacy_fields}


DEFAULT_IMAGE_PIPELINE_CONTRACT = image_pipeline_contract(
    IMAGE_PIPELINE_ADAPTERS["FluxPipeline"],
    "text_to_image",
)
DEFAULT_UNCONDITIONAL_IMAGE_PIPELINE_CONTRACT = image_pipeline_contract(
    IMAGE_PIPELINE_ADAPTERS["DDPMPipeline"],
    "unconditional_image",
)
DEFAULT_PREDICTION_MAP_PIPELINE_CONTRACT = image_pipeline_contract(
    IMAGE_PIPELINE_ADAPTERS["MarigoldDepthPipeline"],
    "depth_estimation",
)


def _tag_image_pipeline(
    pipeline: Any,
    adapter: ImagePipelineAdapter,
    mode: str,
    repo: str,
    source: str,
    revision: str | None,
    *,
    conditioning_repo: str | None = None,
    conditioning_revision: str | None = None,
) -> None:
    setattr(pipeline, "_modiff_image_adapter", adapter)
    setattr(pipeline, "_modiff_image_pipeline_class", adapter.pipeline_class)
    setattr(pipeline, "_modiff_image_mode", mode)
    setattr(pipeline, "_modiff_image_repo", repo)
    setattr(pipeline, "_modiff_image_source", source)
    setattr(pipeline, "_modiff_image_revision", revision)
    if adapter.conditioning_kind is not None:
        configured_components = getattr(pipeline, '_modiff_control_components', None)
        if configured_components is not None:
            validate_control_components(adapter.load_pipeline_class, configured_components)
            conditioning_repo = configured_components[0].repository
            conditioning_revision = configured_components[0].revision
        setattr(pipeline, "_modiff_conditioning_kind", adapter.conditioning_kind)
        setattr(pipeline, "_modiff_conditioning_component_class", adapter.conditioning_component_class)
        setattr(pipeline, "_modiff_conditioning_repo", conditioning_repo)
        setattr(pipeline, "_modiff_conditioning_revision", conditioning_revision)


def _image_pipeline_adapter(pipeline: Any) -> ImagePipelineAdapter:
    tag_names = (
        "_modiff_image_pipeline_class",
        "_modiff_image_mode",
        "_modiff_image_repo",
        "_modiff_image_source",
        "_modiff_image_revision",
    )
    has_any_tag = any(hasattr(pipeline, name) for name in (*tag_names, "_modiff_image_adapter"))
    has_all_tags = all(hasattr(pipeline, name) for name in tag_names)
    runtime_name = type(pipeline).__name__
    adapter_hint = getattr(pipeline, "_modiff_image_adapter", None)
    if has_any_tag:
        if not has_all_tags:
            missing = ", ".join(
                name.removeprefix("_modiff_image_") for name in tag_names if not hasattr(pipeline, name)
            )
            raise ValueError(
                f"Diffusers image pipeline identity is incomplete; missing canonical tags: {missing}. "
                "Reconnect it through Load Diffusers Image Pipeline."
            )
        adapter = get_image_pipeline_adapter(getattr(pipeline, "_modiff_image_pipeline_class"))
        hinted_name = getattr(adapter_hint, "pipeline_class", None)
        if adapter_hint is not None and hinted_name != adapter.pipeline_class:
            raise ValueError(
                "Diffusers image pipeline identity is inconsistent: adapter hint and pipeline-class tag disagree."
            )
        if runtime_name not in adapter.allowed_runtime_classes:
            allowed = ", ".join(adapter.allowed_runtime_classes)
            raise ValueError(
                f"Diffusers image pipeline identity is inconsistent: runtime class {runtime_name!r} is tagged as "
                f"{adapter.pipeline_class}; allowed runtime classes: {allowed}."
            )

        mode = getattr(pipeline, "_modiff_image_mode")
        if not isinstance(mode, str) or not mode or mode != mode.strip() or mode not in adapter.modes:
            supported = ", ".join(adapter.mode_options)
            raise ValueError(
                f"{adapter.pipeline_class} carries invalid image mode {mode!r}. Supported modes: {supported}."
            )
        source = getattr(pipeline, "_modiff_image_source")
        if source not in _IMAGE_MODEL_SOURCES:
            raise ValueError("Diffusers image pipeline source tag must be canonical hub or local.")
        repository = getattr(pipeline, "_modiff_image_repo")
        if not isinstance(repository, str) or not repository or repository != repository.strip():
            raise ValueError("Diffusers image pipeline repository tag must be a nonblank canonical string.")
        revision = getattr(pipeline, "_modiff_image_revision")
        if adapter.requires_exact_checkpoint and (
            source != "hub" or repository != adapter.default_repo
        ):
            raise ValueError(f"{adapter.pipeline_class} requires the reviewed Hub checkpoint {adapter.default_repo}.")
        if source == "hub":
            if (
                not isinstance(revision, str)
                or revision != revision.lower()
                or not IMMUTABLE_HUB_REVISION.fullmatch(revision)
            ):
                raise ValueError("Diffusers image Hub pipeline revision tag must be a lowercase 40-character commit.")
            pin = catalog_repository_pin(repository)
            if pin is not None and revision != catalog_revision(repository):
                raise ValueError(
                    f"Diffusers image pipeline revision tag does not match the reviewed pin for {repository!r}."
                )
            managed = _managed_image_repositories()
            canonical_repository = managed.get(repository.casefold())
            if canonical_repository is not None:
                if repository != canonical_repository:
                    raise ValueError("Diffusers image pipeline repository tag is not canonically spelled.")
                if repository not in adapter.managed_repos:
                    raise ValueError(
                        f"Diffusers image pipeline repository {repository!r} is not compatible with "
                        f"{adapter.pipeline_class}."
                    )
        elif revision not in (None, ""):
            raise ValueError("A local Diffusers image pipeline must not carry a Hub revision tag.")
        if adapter.conditioning_kind is not None:
            conditioning_tags = {
                "kind": getattr(pipeline, "_modiff_conditioning_kind", None),
                "component class": getattr(pipeline, "_modiff_conditioning_component_class", None),
                "repository": getattr(pipeline, "_modiff_conditioning_repo", None),
                "revision": getattr(pipeline, "_modiff_conditioning_revision", None),
            }
            if conditioning_tags["kind"] != adapter.conditioning_kind:
                raise ValueError("Diffusers image conditioning kind does not match its reviewed adapter.")
            if conditioning_tags["component class"] != adapter.conditioning_component_class:
                raise ValueError("Diffusers image conditioning component class does not match its reviewed adapter.")
            conditioning_repo = conditioning_tags["repository"]
            conditioning_revision = conditioning_tags["revision"]
            if not isinstance(conditioning_repo, str) or not conditioning_repo:
                raise ValueError("Diffusers image conditioning repository tag is missing.")
            pin = catalog_repository_pin(conditioning_repo)
            if pin is not None:
                if conditioning_repo != pin.get("repo"):
                    raise ValueError("Diffusers image conditioning repository is not canonically spelled.")
                if conditioning_revision != catalog_revision(conditioning_repo):
                    raise ValueError("Diffusers image conditioning revision does not match its reviewed pin.")
            elif (
                not isinstance(conditioning_revision, str)
                or conditioning_revision != conditioning_revision.lower()
                or not IMMUTABLE_HUB_REVISION.fullmatch(conditioning_revision)
            ):
                raise ValueError("A custom image conditioning component requires an immutable commit tag.")
        return adapter

    # A checkpoint-specific alias requires the canonical loader tags. A shared
    # upstream class alone cannot establish the pinned checkpoint.
    candidates = [
        adapter for adapter in IMAGE_PIPELINE_ADAPTERS.values()
        if runtime_name in adapter.allowed_runtime_classes and not adapter.requires_exact_checkpoint
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(
            f"Cannot recover an exact Diffusers image adapter from untagged runtime class {runtime_name!r}. "
            "Reconnect the pipeline through Load Diffusers Image Pipeline."
        )
    candidate_names = ", ".join(sorted(adapter.pipeline_class for adapter in candidates))
    raise ValueError(
        f"Cannot recover one exact Diffusers image adapter from untagged runtime class {runtime_name!r}: "
        f"{candidate_names}. Reconnect it through Load Diffusers Image Pipeline."
    )


def validate_image_action(pipeline: Any, action: str) -> ImagePipelineAdapter:
    accepted_modes = IMAGE_ACTION_MODES[action]
    adapter = _image_pipeline_adapter(pipeline)
    raw_mode = getattr(pipeline, "_modiff_image_mode", None)
    mode = raw_mode if isinstance(raw_mode, str) else ""

    if not mode:
        # Pipelines resident before mode tagging can be recovered only when all
        # adapter modes map to this one task node. Flux2 spans Generate and Edit,
        # so allowing either without its exact loader mode would be ambiguous.
        if set(adapter.modes).issubset(accepted_modes):
            return adapter
        supported_actions = [
            candidate
            for candidate, candidate_modes in IMAGE_ACTION_MODES.items()
            if set(adapter.modes).issubset(candidate_modes)
        ]
        suffix = f" Safe legacy action: {supported_actions[0]}." if len(supported_actions) == 1 else ""
        raise ValueError(
            f"{adapter.pipeline_class} is missing its exact loaded image mode, so {action} cannot run safely. "
            f"Reconnect it through Load Diffusers Image Pipeline.{suffix}"
        )
    if mode not in adapter.modes:
        supported = ", ".join(adapter.mode_options)
        raise ValueError(
            f"{adapter.pipeline_class} carries invalid image mode {mode!r}. Supported modes: {supported}."
        )
    if mode not in accepted_modes:
        required = ", ".join(accepted_modes)
        raise ValueError(
            f"{adapter.pipeline_class} was loaded for image mode {mode!r}; {action} requires one of: {required}."
        )
    return adapter


def _bounded_image_int(
    value: Any,
    *,
    field: str,
    default: int,
    minimum: int,
    maximum: int,
    step: int | None = None,
) -> int:
    raw = default if value is None else value
    if isinstance(raw, bool):
        raise ValueError(f"Diffusers image {field} must be an integer.")
    if isinstance(raw, int):
        parsed = raw
    else:
        try:
            numeric = float(raw)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Diffusers image {field} must be an integer.") from error
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ValueError(f"Diffusers image {field} must be a finite integer.")
        parsed = int(numeric)
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"Diffusers image {field} must be between {minimum} and {maximum}; received {parsed}.")
    if step is not None and (parsed - minimum) % step:
        raise ValueError(f"Diffusers image {field} must use increments of {step} from {minimum}; received {parsed}.")
    return parsed


def _bounded_image_float(
    value: Any,
    *,
    field: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw = default if value is None else value
    if isinstance(raw, bool):
        raise ValueError(f"Diffusers image {field} must be a number.")
    try:
        parsed = float(raw)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Diffusers image {field} must be a number.") from error
    if not math.isfinite(parsed) or parsed < minimum or parsed > maximum:
        raise ValueError(
            f"Diffusers image {field} must be finite and between {minimum} and {maximum}; received {raw!r}."
        )
    return parsed


def _exact_image_bool(value: Any, *, field: str, default: bool) -> bool:
    raw = default if value is None else value
    if type(raw) is not bool:
        raise ValueError(f"Diffusers image {field} must be a boolean.")
    return raw


def _normalized_image_prompt(value: Any, *, field: str) -> str | list[str]:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        prompts = list(value)
        if not prompts or len(prompts) > 64 or any(not isinstance(item, str) for item in prompts):
            raise ValueError(f"Diffusers image {field} must be a string or a list of 1 to 64 strings.")
        return prompts
    raise ValueError(f"Diffusers image {field} must be a string or a list of 1 to 64 strings.")


def _image_media_extent(value: Any, *, field: str, require_pil: bool) -> tuple[int, int, int, int]:
    if isinstance(value, Image.Image):
        width, height = value.size
        sample_count = 1
    else:
        if require_pil:
            raise ValueError(f"Diffusers image {field} must be a PIL image loaded by an Image node.")
        torch_module = sys.modules.get("torch")
        tensor_type = getattr(torch_module, "Tensor", ()) if torch_module is not None else ()
        if not isinstance(value, np.ndarray) and not (tensor_type and isinstance(value, tensor_type)):
            raise ValueError(f"Diffusers image {field} must be a PIL image, NumPy array, or Torch tensor.")
        shape_value = getattr(value, "shape", None)
        try:
            shape = tuple(int(dimension) for dimension in shape_value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Diffusers image {field} must be a PIL image, NumPy array, or Torch tensor.") from error
        if not shape or any(dimension <= 0 for dimension in shape):
            raise ValueError(f"Diffusers image {field} dimensions must be positive and nonempty.")
        sample_count = shape[0] if len(shape) == 4 else 1
        image_shape = shape[1:] if len(shape) == 4 else shape
        if len(image_shape) == 2:
            height, width = image_shape
        elif len(image_shape) == 3 and image_shape[0] in {1, 3, 4}:
            _channels, height, width = image_shape
        elif len(image_shape) == 3 and image_shape[-1] in {1, 3, 4}:
            height, width, _channels = image_shape
        else:
            raise ValueError(f"Diffusers image {field} must have HW, CHW, HWC, NCHW, or NHWC image dimensions.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Diffusers image {field} dimensions must be positive and nonempty.")
    if width > _MAX_IMAGE_INPUT_DIMENSION or height > _MAX_IMAGE_INPUT_DIMENSION:
        raise ValueError(
            f"Diffusers image {field} dimensions cannot exceed {_MAX_IMAGE_INPUT_DIMENSION} pixels per edge."
        )
    return sample_count, sample_count * width * height, width, height


def _validate_image_media(
    value: Any,
    *,
    field: str,
    max_items: int,
    max_pixels: int,
    require_pil: bool = False,
    require_single_value: bool = False,
    min_aspect_ratio: float | None = None,
    max_aspect_ratio: float | None = None,
) -> None:
    if value is None:
        raise ValueError(f"Diffusers image {field} is required.")
    if isinstance(value, (list, tuple)):
        if require_single_value:
            raise ValueError(f"Diffusers image {field} requires one PIL image, not a list.")
        items = list(value)
        if not items:
            raise ValueError(f"Diffusers image {field} cannot be an empty image list.")
    else:
        items = [value]

    total_items = 0
    total_pixels = 0
    for index, item in enumerate(items):
        sample_count, pixels, width, height = _image_media_extent(
            item,
            field=f"{field}[{index}]" if len(items) > 1 else field,
            require_pil=require_pil,
        )
        aspect_ratio = width / height
        if min_aspect_ratio is not None and aspect_ratio < min_aspect_ratio:
            raise ValueError(
                f"Diffusers image {field} aspect ratio must be at least {min_aspect_ratio:g}; "
                f"received {width}x{height}."
            )
        if max_aspect_ratio is not None and aspect_ratio > max_aspect_ratio:
            raise ValueError(
                f"Diffusers image {field} aspect ratio must be at most {max_aspect_ratio:g}; "
                f"received {width}x{height}."
            )
        total_items += sample_count
        total_pixels += pixels
    if total_items > max_items:
        raise ValueError(f"Diffusers image {field} accepts at most {max_items} image(s); received {total_items}.")
    if total_pixels > max_pixels:
        raise ValueError(f"Diffusers image {field} exceeds the {max_pixels}-pixel cumulative input limit.")


def preflight_image_action(
    pipeline: Any,
    action: str,
    kwargs: dict[str, Any],
) -> tuple[ImagePipelineAdapter, dict[str, Any]]:
    """Validate the generic image contract before importing Torch or calling Diffusers."""

    if pipeline is None:
        raise ValueError("Diffusers image pipeline is required.")
    adapter = validate_image_action(pipeline, action)
    rejected_fields = [field for field in adapter.rejected_input_fields if field in kwargs]
    if rejected_fields:
        names = ", ".join(rejected_fields)
        raise ValueError(
            f"{adapter.pipeline_class} rejects stale or inert upstream input field(s): {names}. "
            "Use only the backend-owned generic image contract."
        )
    values = dict(kwargs)
    optional_inputs = normalize_call_inputs(adapter.load_pipeline_class, values)
    values.update(optional_inputs)
    validate_image_prompt_inputs(pipeline, optional_inputs)
    for field in ('ip_adapter_image', 'negative_ip_adapter_image'):
        if field in optional_inputs:
            images = optional_inputs[field]
            # An outer list selects adapters; an inner list is an image batch.
            flat = [image for group in images for image in (group if isinstance(group, list) else [group])] if isinstance(images, list) else images
            _validate_image_media(flat, field=field, max_items=8, max_pixels=16 * 1024 * 1024)
    if "image_reference" in optional_inputs:
        _validate_image_media(optional_inputs["image_reference"], field="image_reference",
                              max_items=adapter.max_reference_images,
                              max_pixels=adapter.max_reference_pixels)
    use_secondary = values.get("use_guidance_scale_2", False)
    if type(use_secondary) is not bool:
        raise ValueError("use_guidance_scale_2 must be a boolean.")
    if use_secondary and adapter.secondary_guidance_parameter is None:
        raise ValueError(f"{adapter.pipeline_class} does not support a secondary guidance override.")
    values["use_guidance_scale_2"] = use_secondary
    if use_secondary:
        values["guidance_scale_2"] = _bounded_image_float(values.get("guidance_scale_2"),
            field="guidance_scale_2", default=adapter.secondary_guidance_default, minimum=0.0, maximum=20.0)
    values["pipeline"] = pipeline
    values["prompt"] = _normalized_image_prompt(values.get("prompt"), field="prompt")
    if adapter.supports_reference_snapback and action == "Edit":
        values["edit_size"] = values.get("edit_size", "Custom")
        if values["edit_size"] not in ("Custom", "Match first image"):
            raise ValueError("Edit size must be Custom or Match first image.")
        values["snapback"] = _exact_image_bool(values.get("snapback"), field="snapback", default=True)
        if values["edit_size"] == "Match first image":
            # The custom canvas remains in the saved graph. Its inactive
            # fields do not decide the output or invalidate this run.
            values.pop("width", None)
            values.pop("height", None)
    else:
        values.pop("edit_size", None)
        values.pop("snapback", None)
    values["negative_prompt"] = _normalized_image_prompt(
        values.get("negative_prompt"),
        field="negative_prompt",
    )
    values["width"] = _bounded_image_int(
        values.get("width"),
        field="width",
        default=1024,
        minimum=adapter.min_output_side,
        maximum=adapter.max_output_side,
        step=adapter.output_side_step,
    )
    values["height"] = _bounded_image_int(
        values.get("height"),
        field="height",
        default=1024,
        minimum=adapter.min_output_side,
        maximum=adapter.max_output_side,
        step=adapter.output_side_step,
    )
    output_pixels = values["width"] * values["height"]
    if adapter.max_output_aspect_ratio and max(values["width"], values["height"]) > (
        adapter.max_output_aspect_ratio * min(values["width"], values["height"])
    ):
        raise ValueError(f"Output aspect ratio cannot exceed {adapter.max_output_aspect_ratio}:1.")
    if output_pixels > adapter.max_output_pixels:
        raise ValueError(
            f"{adapter.pipeline_class} output cannot exceed {adapter.max_output_pixels} pixels; "
            f"received {values['width']}x{values['height']} ({output_pixels} pixels)."
        )
    if (adapter.supports_structured_captions or "num_images_per_prompt" in optional_inputs
            or "prompt_embeds" in optional_inputs):
        prompt_batch = len(values["prompt"]) if isinstance(values["prompt"], list) else 1
        if "prompt_embeds" in optional_inputs:
            prompt_batch = optional_inputs["prompt_embeds"].shape[0]
        image_count = prompt_batch * optional_inputs.get("num_images_per_prompt", 1)
        if image_count > 8 or image_count * output_pixels > 16 * 1024 * 1024:
            raise ValueError("num_images_per_prompt and prompt batch must produce at most 8 images and 16 megapixels in total.")
    values["seed"] = _bounded_image_int(values.get("seed"), field="seed", default=0, minimum=0, maximum=4294967295)
    checkpoint_steps = len(adapter.checkpoint_sample_sigmas)
    if checkpoint_steps and (values["negative_prompt"] or "sigmas" in optional_inputs):
        raise ValueError("The checkpoint sampling schedule does not accept a custom schedule or negative prompt.")
    values["num_inference_steps"] = _bounded_image_int(
        values.get("num_inference_steps"),
        field="num_inference_steps",
        default=checkpoint_steps or adapter.recommended_inference_steps or 4,
        minimum=checkpoint_steps or 1,
        maximum=adapter.max_inference_steps,
    )
    values["guidance_scale"] = _bounded_image_float(
        values.get("guidance_scale"),
        field="guidance_scale",
        default=adapter.fixed_guidance_scale if checkpoint_steps else 0.0,
        minimum=0.0,
        maximum=adapter.maximum_guidance_scale,
    )
    if adapter.fixed_guidance_scale is not None and values["guidance_scale"] != adapter.fixed_guidance_scale:
        raise ValueError(
            f"{adapter.pipeline_class} requires guidance_scale={adapter.fixed_guidance_scale:g}."
        )
    values["image_guidance_scale"] = _bounded_image_float(
        values.get("image_guidance_scale"),
        field="image_guidance_scale",
        default=adapter.default_image_guidance_scale,
        minimum=adapter.minimum_image_guidance_scale,
        maximum=20.0,
    )
    values["pag_scale"] = _bounded_image_float(
        values.get("pag_scale"), field="pag_scale", default=3.0, minimum=0.0, maximum=20.0
    )
    values["pag_adaptive_scale"] = _bounded_image_float(
        values.get("pag_adaptive_scale"),
        field="pag_adaptive_scale",
        default=0.0,
        minimum=0.0,
        maximum=20.0,
    )
    values["strength"] = _bounded_image_float(
        values.get("strength"), field="strength", default=0.8, minimum=0.0, maximum=1.0
    )
    values["padding_mask_crop"] = _bounded_image_int(
        values.get("padding_mask_crop"),
        field="padding_mask_crop",
        default=0,
        minimum=0,
        maximum=512,
        step=8,
    )
    values["max_sequence_length"] = _bounded_image_int(
        values.get("max_sequence_length"),
        field="max_sequence_length",
        default=min(256, adapter.max_sequence_length),
        minimum=1,
        maximum=adapter.max_sequence_length,
    )
    values["reference_strength"] = _bounded_image_float(
        values.get("reference_strength"),
        field="reference_strength",
        default=1.0,
        minimum=0.0,
        maximum=1.0,
    )
    control_media = values.get('control_image')
    control_max_items = 1
    if adapter.load_pipeline_class in CONTROL_PIPELINES:
        control_media, control_max_items = normalize_control_inputs(pipeline, values)
    else:
        for field, default, maximum in [('conditioning_scale', 1., 2.),
                ('control_guidance_start', 0., 1.), ('control_guidance_end', 1., 1.)]:
            values[field] = _bounded_image_float(values.get(field), field=field,
                default=default, minimum=0., maximum=maximum)
        if values["control_guidance_start"] > values["control_guidance_end"]:
            raise ValueError("Diffusers image control guidance start cannot exceed its end.")
    if adapter.layer_resolutions:
        values["layers"] = _bounded_image_int(
            values.get("layers"),
            field="layers",
            default=min(4, adapter.max_layers),
            minimum=adapter.min_layers,
            maximum=adapter.max_layers,
        )
        values["resolution"] = _bounded_image_int(
            values.get("resolution"),
            field="resolution",
            default=adapter.layer_resolutions[0],
            minimum=min(adapter.layer_resolutions),
            maximum=max(adapter.layer_resolutions),
        )
        if values["resolution"] not in adapter.layer_resolutions:
            allowed = ", ".join(str(item) for item in adapter.layer_resolutions)
            raise ValueError(f"Diffusers image resolution must be exactly one of: {allowed}.")
        values["cfg_normalize"] = _exact_image_bool(
            values.get("cfg_normalize"), field="cfg_normalize", default=False
        )
        values["use_en_prompt"] = _exact_image_bool(
            values.get("use_en_prompt"), field="use_en_prompt", default=False
        )
    else:
        values["layers"] = 1
        values["resolution"] = 640
        values["cfg_normalize"] = False
        values["use_en_prompt"] = False

    output_type = (
        "pil" if "output_type" not in values or values.get("output_type") is None else values.get("output_type")
    )
    allowed_output_types = _image_output_options(adapter, action)
    if not isinstance(output_type, str) or output_type not in allowed_output_types:
        allowed = ", ".join(sorted(allowed_output_types))
        raise ValueError(f"Diffusers image {action} output_type must be exactly one of: {allowed}.")
    values["output_type"] = output_type
    if output_type != 'pil' and values['padding_mask_crop']:
        raise ValueError('padding_mask_crop requires PIL image output. Set it to 0 for a tensor, array or latent output.')

    if action == "LayerDecompose":
        if not isinstance(values["prompt"], str) or not isinstance(values["negative_prompt"], str):
            raise ValueError("Diffusers layer decomposition accepts one prompt and one negative prompt string.")
        _validate_image_media(
            values.get("image"),
            field="Layer decomposition source",
            max_items=1,
            max_pixels=adapter.max_reference_pixels,
            require_pil=True,
            require_single_value=True,
        )
    elif action == "Edit":
        mode = getattr(pipeline, "_modiff_image_mode", None)
        if adapter.multi_image_strategy == "per_prompt_list" and not isinstance(values["prompt"], str):
            raise ValueError("A reference edit takes one prompt for the ordered group of source images.")
        max_references = adapter.max_reference_images if mode in (None, "multi_image_reference_edit") else 1
        _validate_image_media(
            values.get("image"),
            field="Edit image",
            max_items=max_references,
            require_pil=adapter.multi_image_strategy == "per_prompt_list",
            max_pixels=adapter.max_reference_pixels,
            min_aspect_ratio=adapter.min_reference_aspect_ratio,
            max_aspect_ratio=adapter.max_reference_aspect_ratio,
        )
        if adapter.supports_reference_snapback:
            images = values["image"]
            sources = images if isinstance(images, (tuple, list)) else [images]
            for source in sources:
                # The reference encoder rounds both sides down to a 32-pixel grid.
                short, long = sorted(side // 32 * 32 for side in source.size)
                if short < adapter.min_output_side or long > short * adapter.max_reference_aspect_ratio:
                    raise ValueError("Each reference needs sides of at least 256 pixels and aspect ratio up to 6:1 after alignment.")
            if values["edit_size"] == "Match first image":
                values["width"], values["height"] = sources[0].size
            _validate_restoration(values, sources[0], adapter)
    elif action == "ControlEdit":
        _validate_image_media(
            values.get("image"),
            field="Control edit source",
            max_items=1,
            max_pixels=adapter.max_reference_pixels,
        )
        _validate_image_media(
            control_media,
            field="Control edit control image",
            max_items=control_max_items,
            max_pixels=adapter.max_reference_pixels,
        )
    elif action in {"Inpaint", "ControlInpaint"}:
        _validate_image_media(
            values.get("image"),
            field="Control inpaint source" if action == "ControlInpaint" else "Inpaint source",
            max_items=1,
            max_pixels=adapter.max_reference_pixels,
            require_pil=True,
            require_single_value=True,
        )
        _validate_image_media(
            values.get("mask_image"),
            field="Control inpaint mask" if action == "ControlInpaint" else "Inpaint mask",
            max_items=1,
            max_pixels=adapter.max_reference_pixels,
            require_pil=True,
            require_single_value=True,
        )
        if action == "ControlInpaint":
            _validate_image_media(
                control_media,
                field="Control inpaint control image",
                max_items=control_max_items,
                max_pixels=adapter.max_reference_pixels,
            )
    elif action == "ControlGenerate":
        _validate_image_media(
            control_media,
            field="Control image",
            max_items=control_max_items,
            max_pixels=adapter.max_reference_pixels,
        )
    return adapter, values


def preflight_unconditional_action(
    pipeline: Any,
    kwargs: dict[str, Any],
) -> tuple[ImagePipelineAdapter, dict[str, Any]]:
    """Validate model-neutral unconditional sampling inputs before Torch execution."""

    if pipeline is None:
        raise ValueError("Diffusers image pipeline is required.")
    adapter = validate_image_action(pipeline, "UnconditionalGenerate")
    values = dict(kwargs)
    values["pipeline"] = pipeline
    values["batch_size"] = _bounded_image_int(
        values.get("batch_size"), field="batch_size", default=1, minimum=1, maximum=16
    )
    values["seed"] = _bounded_image_int(
        values.get("seed"), field="seed", default=0, minimum=0, maximum=4294967295
    )
    values["num_inference_steps"] = _bounded_image_int(
        values.get("num_inference_steps"),
        field="num_inference_steps",
        default=50,
        minimum=1,
        maximum=1000,
    )
    values["eta"] = _bounded_image_float(
        values.get("eta"), field="eta", default=0.0, minimum=0.0, maximum=1.0
    )
    values["class_label"] = _bounded_image_int(
        values.get("class_label"), field="class_label", default=-1, minimum=-1, maximum=999
    )
    output_type = "pil" if values.get("output_type") is None else values.get("output_type")
    if output_type not in {"pil", "np"}:
        raise ValueError("Diffusers image UnconditionalGenerate output_type must be exactly one of: np, pil.")
    values["output_type"] = output_type
    return adapter, values


def preflight_prediction_map_action(
    pipeline: Any,
    kwargs: dict[str, Any],
) -> tuple[ImagePipelineAdapter, dict[str, Any]]:
    """Validate one generic perception request before importing Torch or calling Diffusers."""

    if pipeline is None:
        raise ValueError("Diffusers image pipeline is required.")
    adapter = validate_image_action(pipeline, "PredictMap")
    values = dict(kwargs)
    values["pipeline"] = pipeline
    _validate_image_media(
        values.get("image"),
        field="prediction source",
        max_items=1,
        max_pixels=adapter.max_reference_pixels,
    )
    image = values.get("image")
    if isinstance(image, (list, tuple)):
        if len(image) != 1:
            raise ValueError("Diffusers image prediction source requires exactly one image.")
        image = image[0]
    values["image"] = image
    values["seed"] = _bounded_image_int(
        values.get("seed"), field="seed", default=0, minimum=0, maximum=4294967295
    )
    values["num_inference_steps"] = _bounded_image_int(
        values.get("num_inference_steps"),
        field="num_inference_steps",
        default=1,
        minimum=1,
        maximum=50,
    )
    values["processing_resolution"] = _bounded_image_int(
        values.get("processing_resolution"),
        field="processing_resolution",
        default=768,
        minimum=64,
        maximum=2048,
        step=8,
    )
    match_input_resolution = values.get("match_input_resolution", True)
    if type(match_input_resolution) is not bool:
        raise ValueError("Diffusers image match_input_resolution must be a boolean.")
    values["match_input_resolution"] = match_input_resolution
    prediction_kind = values.get("prediction_kind", "depth")
    if prediction_kind != "depth":
        raise ValueError("Diffusers image prediction_kind must be exactly depth for this pipeline mode.")
    values["prediction_kind"] = prediction_kind
    return adapter, values


def normalize_prediction_map(prediction: Any, *, kind: str) -> tuple[dict[str, Any], list[Image.Image]]:
    """Normalize one perception result into the versioned MoDiff prediction-map contract."""

    if hasattr(prediction, "detach"):
        prediction = prediction.detach()
    if hasattr(prediction, "float"):
        prediction = prediction.float()
    if hasattr(prediction, "cpu"):
        prediction = prediction.cpu()
    if hasattr(prediction, "numpy"):
        prediction = prediction.numpy()
    try:
        array = np.asarray(prediction, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Diffusers prediction output must be a numeric array.") from error

    if array.ndim == 2:
        array = array[np.newaxis, ..., np.newaxis]
    elif array.ndim == 3:
        array = array[np.newaxis, ...] if array.shape[-1] == 1 else array[..., np.newaxis]
    elif array.ndim == 4 and array.shape[-1] != 1 and array.shape[1] == 1:
        array = np.transpose(array, (0, 2, 3, 1))
    if array.ndim != 4 or array.shape[0] != 1 or array.shape[-1] != 1:
        raise ValueError("Diffusers prediction output must contain exactly one single-channel map.")

    _batch, height, width, _channels = array.shape
    if height <= 0 or width <= 0:
        raise ValueError("Diffusers prediction output dimensions must be positive and nonempty.")
    if width > _MAX_IMAGE_INPUT_DIMENSION or height > _MAX_IMAGE_INPUT_DIMENSION:
        raise ValueError(
            f"Diffusers prediction output dimensions cannot exceed {_MAX_IMAGE_INPUT_DIMENSION} pixels per edge."
        )
    if width * height > _MAX_IMAGE_INPUT_PIXELS:
        raise ValueError(f"Diffusers prediction output exceeds the {_MAX_IMAGE_INPUT_PIXELS}-pixel limit.")
    if not np.isfinite(array).all():
        raise ValueError("Diffusers prediction output must contain only finite values.")
    tolerance = 1e-5
    if float(array.min()) < -tolerance or float(array.max()) > 1.0 + tolerance:
        raise ValueError("Diffusers prediction output must stay inside the normalized [0, 1] value range.")
    array = np.ascontiguousarray(np.clip(array, 0.0, 1.0), dtype=np.float32)
    preview = Image.fromarray(np.rint(array[0, ..., 0] * 255.0).astype(np.uint8), mode="L").convert("RGB")
    prediction_map = {
        "schemaVersion": 1,
        "kind": kind,
        "semantics": "relative_depth",
        "layout": "NHWC",
        "dtype": "float32",
        "shape": [1, height, width, 1],
        "valueRange": [0.0, 1.0],
        "nearValue": 0.0,
        "farValue": 1.0,
        "width": width,
        "height": height,
        "prediction": array,
    }
    return prediction_map, [preview]


def output_image_dimensions(images: Any, output_type: str = "pil") -> tuple[int | None, int | None]:
    """Return width/height for Diffusers PIL, NumPy, or Torch outputs."""

    first = images[0] if isinstance(images, (list, tuple)) and images else images
    size = getattr(first, "size", None)
    if isinstance(size, (tuple, list)) and len(size) >= 2:
        return int(size[0]), int(size[1])

    shape_value = getattr(first, "shape", None)
    if shape_value is None:
        shape_value = getattr(images, "shape", None)
    try:
        shape = tuple(int(value) for value in shape_value)
    except (TypeError, ValueError):
        return None, None
    if len(shape) < 2:
        return None, None
    if str(output_type).lower() == "pt":
        height, width = shape[-2], shape[-1]
    elif len(shape) >= 4:
        height, width = shape[-3], shape[-2]
    else:
        height, width = shape[0], shape[1]
    return width, height


def ensure_single_image(value: Any, field_name: str) -> Image.Image:
    if value in (None, ""):
        raise ValueError(f"Outpaint Canvas requires a {field_name}.")
    if isinstance(value, list):
        images = [item for item in value if item not in (None, "")]
        if len(images) != 1:
            raise ValueError(f"Outpaint Canvas requires exactly one {field_name}; received {len(images)}.")
        value = images[0]
    if not isinstance(value, Image.Image):
        raise ValueError(f"Outpaint Canvas {field_name} must be a PIL image loaded by the Image Load node.")
    return value


def _int_in_range(value: Any, fallback: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = fallback
    return max(minimum, min(maximum, parsed))


def _float_in_range(value: Any, fallback: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = fallback
    return max(minimum, min(maximum, parsed))


def _placement_offset(available: int, start_margin: int, end_margin: int) -> int:
    if available <= 0:
        return 0
    requested = start_margin + end_margin
    if requested <= 0:
        return available // 2
    if requested > available:
        return int(round((start_margin / requested) * available))
    return min(start_margin, available)


def _outpaint_source_size(
    source_size: tuple[int, int],
    target_size: tuple[int, int],
    margins: tuple[int, int, int, int],
) -> tuple[int, int]:
    source_width, source_height = source_size
    target_width, target_height = target_size
    left, right, top, bottom = margins
    available_width = max(1, target_width - left - right)
    available_height = max(1, target_height - top - bottom)
    scale = min(
        target_width / source_width,
        target_height / source_height,
        available_width / source_width,
        available_height / source_height,
        1.0,
    )
    return (
        max(1, int(round(source_width * scale))),
        max(1, int(round(source_height * scale))),
    )


class OutpaintCanvas(NodeBase):
    """Prepare a model-neutral expanded canvas and white-generate boundary mask."""

    label = "Outpaint Canvas"
    category = "Diffusers Image"
    resizable = True
    params = {
        "image": {"label": "Source image", "display": "input", "type": "image"},
        "width": {"label": "Canvas width", "type": "int", "default": 1344, "min": 64, "max": 2048, "step": 16},
        "height": {"label": "Canvas height", "type": "int", "default": 768, "min": 64, "max": 2048, "step": 16},
        "left": {"label": "Left margin", "type": "int", "default": 256, "min": 0, "max": 2048, "step": 16},
        "right": {"label": "Right margin", "type": "int", "default": 256, "min": 0, "max": 2048, "step": 16},
        "top": {"label": "Top margin", "type": "int", "default": 0, "min": 0, "max": 2048, "step": 16},
        "bottom": {"label": "Bottom margin", "type": "int", "default": 0, "min": 0, "max": 2048, "step": 16},
        "overlap": {"label": "Seam overlap", "type": "int", "default": 24, "min": 0, "max": 256, "step": 4},
        "feather": {"label": "Mask feather", "type": "float", "default": 8.0, "min": 0, "max": 128, "step": 1},
        "fill_color": {"label": "Fill color", "type": "string", "default": "#000000"},
        "canvas": {"label": "Canvas", "display": "output", "type": "image"},
        "mask_image": {"label": "Mask image", "display": "output", "type": "image"},
        "width_out": {"label": "Width", "display": "output", "type": "int"},
        "height_out": {"label": "Height", "display": "output", "type": "int"},
    }

    def execute(self, **kwargs):
        source = ensure_single_image(kwargs.get("image"), "source image")
        target_width = _int_in_range(kwargs.get("width"), 1344, 64, 2048)
        target_height = _int_in_range(kwargs.get("height"), 768, 64, 2048)
        left = _int_in_range(kwargs.get("left"), 256, 0, target_width)
        right = _int_in_range(kwargs.get("right"), 256, 0, target_width)
        top = _int_in_range(kwargs.get("top"), 0, 0, target_height)
        bottom = _int_in_range(kwargs.get("bottom"), 0, 0, target_height)
        overlap = _int_in_range(kwargs.get("overlap"), 24, 0, 256)
        feather = _float_in_range(kwargs.get("feather"), 8.0, 0.0, 128.0)
        try:
            fill_color = ImageColor.getrgb(str(kwargs.get("fill_color") or "#000000"))[:3]
        except ValueError as exc:
            raise ValueError("Outpaint Canvas fill color must be a CSS color name or hex color.") from exc

        source_rgba = source.convert("RGBA")
        pasted_width, pasted_height = _outpaint_source_size(
            source_rgba.size,
            (target_width, target_height),
            (left, right, top, bottom),
        )
        if (pasted_width, pasted_height) != source_rgba.size:
            source_rgba = source_rgba.resize((pasted_width, pasted_height), Image.Resampling.LANCZOS)

        offset_x = _placement_offset(target_width - pasted_width, left, right)
        offset_y = _placement_offset(target_height - pasted_height, top, bottom)
        canvas = Image.new("RGB", (target_width, target_height), fill_color)
        canvas.paste(source_rgba, (offset_x, offset_y), source_rgba)
        mask = Image.new("L", (target_width, target_height), 255)
        source_right = offset_x + pasted_width
        source_bottom = offset_y + pasted_height
        keep_left = offset_x + (overlap if offset_x > 0 else 0)
        keep_top = offset_y + (overlap if offset_y > 0 else 0)
        keep_right = source_right - (overlap if source_right < target_width else 0)
        keep_bottom = source_bottom - (overlap if source_bottom < target_height else 0)
        if keep_right > keep_left and keep_bottom > keep_top:
            ImageDraw.Draw(mask).rectangle((keep_left, keep_top, keep_right - 1, keep_bottom - 1), fill=0)
        if feather > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
        return {
            "canvas": canvas,
            "mask_image": mask,
            "width_out": target_width,
            "height_out": target_height,
        }


def composite_masked_pil_outputs(
    outputs: Any, source: Any, mask: Any, *, crop_padding: int = 0
) -> list[Image.Image]:
    """Keep generic inpaint outputs byte-stable outside a white-generate mask."""
    source_image = source if isinstance(source, Image.Image) else None
    mask_image = mask if isinstance(mask, Image.Image) else None
    generated = (
        [outputs]
        if isinstance(outputs, Image.Image)
        else list(outputs or [])
        if isinstance(outputs, (list, tuple))
        else []
    )
    if (
        source_image is None
        or mask_image is None
        or not generated
        or any(not isinstance(item, Image.Image) for item in generated)
    ):
        raise ValueError(
            "Diffusers image inpaint requires PIL source, mask, and output images for mask-safe compositing."
        )

    crop_processor = None
    if crop_padding > 0:
        from diffusers.image_processor import VaeImageProcessor

        crop_processor = VaeImageProcessor()
    composited = []
    for image in generated:
        if crop_processor is not None:
            # These pipelines return only the scaled crop. Mirror Diffusers'
            # overlay geometry using the actual render size (Kontext may resize),
            # leaving the soft mask for the single composite below.
            x, y, right, bottom = crop_processor.get_crop_region(
                mask_image, *image.size, pad=crop_padding
            )
            patch = crop_processor.resize(
                image, height=bottom - y, width=right - x, resize_mode="crop"
            )
            image = source_image.convert("RGB")
            image.paste(patch, (x, y))
        target_size = image.size
        normalized_source = source_image.convert("RGB")
        if normalized_source.size != target_size:
            normalized_source = normalized_source.resize(target_size, Image.Resampling.LANCZOS)
        normalized_mask = mask_image.convert("L")
        if normalized_mask.size != target_size:
            normalized_mask = normalized_mask.resize(target_size, Image.Resampling.LANCZOS)
        composited.append(Image.composite(image.convert("RGB"), normalized_source, normalized_mask))
    return composited


def normalize_component_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        raw_items = [item.strip() for item in value.split(",")]
    elif isinstance(value, list):
        raw_items = [str(item).strip() for item in value]
    else:
        raw_items = [str(value).strip()]
    return [item for item in raw_items if item in QUANT_COMPONENTS]


def supports_arg(pipeline: Any, arg_name: str) -> bool:
    try:
        return arg_name in inspect.signature(pipeline.__call__).parameters
    except (TypeError, ValueError):
        return False


def pipeline_class_from_name(name: str):
    import diffusers

    if name in ("QwenImageEditPipeline", "QwenImageEditPlusPipeline", "QwenImageEditInpaintPipeline"):
        from .qwen_vl import QWEN_EDIT_PIPELINE_CLASSES

        return QWEN_EDIT_PIPELINE_CLASSES[name]
    if name in ("LongCatImagePipeline", "LongCatImageEditPipeline"):
        from . import longcat

        return getattr(longcat, name)
    pipeline_class = getattr(diffusers, name, None)
    if pipeline_class is None:
        raise ValueError(f"Diffusers does not expose pipeline class {name}. Update diffusers or choose another class.")
    return pipeline_class


def quant_config_for(method: str, dtype: Any, modules_to_not_convert: list[str] | None = None,
                     *, component: str | None = None):
    """Build a fresh configuration in the library that owns the component."""
    excluded = list(dict.fromkeys(modules_to_not_convert or [])) or None
    encoder = component in {"text_encoder", "text_encoder_2", "text_encoder_3"}
    if method in {"bnb_4bit", "bnb_8bit"}:
        if encoder:
            from transformers import BitsAndBytesConfig
        else:
            from diffusers import BitsAndBytesConfig
        if method == "bnb_8bit":
            return BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=excluded)
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=excluded,
        )
    if encoder and method in {"quanto_float8", "quanto_int8"}:
        from transformers import QuantoConfig
        return QuantoConfig(weights=method.removeprefix("quanto_"), modules_to_not_convert=excluded)
    if encoder and method.startswith("torchao_"):
        from transformers import TorchAoConfig
        config = quant_config_for(method, dtype, excluded)
        if config is None:
            return None
        return TorchAoConfig(quant_type=config.quant_type, modules_to_not_convert=excluded)
    if method in {"quanto_float8", "torchao_float8"}:
        return fp8_config(method, excluded)
    if method == "quanto_int8":
        from diffusers import QuantoConfig

        return QuantoConfig(weights_dtype="int8", modules_to_not_convert=excluded)
    if method == "torchao_int8_weight_only":
        from diffusers import TorchAoConfig

        try:
            from torchao.quantization import Int8WeightOnlyConfig
        except ImportError as exc:
            raise RuntimeError(
                "TorchAO INT8 weight-only quantization requires the optional torchao package. "
                "Install MoDiff's quantization dependencies and retry."
            ) from exc

        return TorchAoConfig(
            quant_type=Int8WeightOnlyConfig(),
            modules_to_not_convert=excluded,
        )
    if method in {"torchao_mxfp8", "torchao_nvfp4"}:
        if method == "torchao_nvfp4":
            from modiff.runtime_compilation import require_compilation

            require_compilation(device="cuda:0")
        from diffusers import TorchAoConfig

        try:
            if method == "torchao_mxfp8":
                from torchao.prototype.mx_formats.inference_workflow import MXDynamicActivationMXWeightConfig
                from torchao.quantization.quantize_.common import KernelPreference
                import torch

                config = MXDynamicActivationMXWeightConfig(
                    activation_dtype=torch.float8_e4m3fn,
                    weight_dtype=torch.float8_e4m3fn,
                    kernel_preference=KernelPreference.AUTO,
                )
            else:
                from torchao.prototype.mx_formats.inference_workflow import (
                    NVFP4DynamicActivationNVFP4WeightConfig,
                )

                config = NVFP4DynamicActivationNVFP4WeightConfig(
                    use_dynamic_per_tensor_scale=True,
                    use_triton_kernel=True,
                )
        except ImportError as exc:
            raise RuntimeError(
                f"{method.removeprefix('torchao_').upper()} artifact creation requires a compatible "
                "Blackwell PyTorch, TorchAO, and kernel environment."
            ) from exc
        return TorchAoConfig(quant_type=config, modules_to_not_convert=excluded)
    return None


def reviewed_flux_schnell_gguf_component(component: Any) -> Any:
    """Require the one reviewed FLUX Q4_0 component identity before assembly."""

    artifact_repo = "city96/FLUX.1-schnell-gguf"
    filename = "flux1-schnell-Q4_0.gguf"
    artifact = catalog_repository_pin(artifact_repo)
    file_contract = catalog_artifact_file(artifact_repo, filename)
    observed = getattr(component, "_modiff_prequantized_component_contract", None)
    expected = {
        "schemaVersion": 1,
        "artifactRepo": artifact_repo,
        "artifactRevision": artifact["revision"] if artifact is not None else None,
        "filename": filename,
        "sha256": file_contract["sha256"] if file_contract is not None else None,
        "byteSize": file_contract["byteSize"] if file_contract is not None else None,
        "componentClass": "FluxTransformer2DModel",
        "baseConfigRepo": FLUX_SCHNELL_REPO,
        "baseConfigRevision": require_catalog_revision(FLUX_SCHNELL_REPO),
        "subfolder": "transformer",
        "computeDtype": "bfloat16",
    }
    if artifact is None or file_contract is None or observed != expected:
        raise ValueError("The pre-quantized transformer is not the reviewed FLUX.1-schnell Q4_0 component.")
    return component


def build_pipeline_quantization_config(method: str, components: list[str], dtype: Any):
    if method == "none" or not components:
        return None
    mapping = {name: quant_config_for(method, dtype, component=name) for name in components}
    if any(config is None for config in mapping.values()):
        return None
    from diffusers.quantizers import PipelineQuantizationConfig

    return PipelineQuantizationConfig(quant_mapping=mapping)


def coerce_pipeline_quantization_config(quant_config: Any):
    """Normalize graph-provided component mappings to Diffusers' public config."""

    if not quant_config:
        return None
    if isinstance(quant_config, str):
        if not quant_config.strip():
            return None
        raise ValueError("Quantization config must be connected to a Quantization Config node output.")
    from diffusers.quantizers import PipelineQuantizationConfig

    if isinstance(quant_config, PipelineQuantizationConfig):
        return quant_config
    if isinstance(quant_config, dict):
        return PipelineQuantizationConfig(quant_mapping=quant_config)
    raise ValueError("Quantization config must be a Diffusers PipelineQuantizationConfig or component mapping.")


def build_qwen_pipeline_quantization_config(
    *,
    components: list[str],
    quantization_mode: str,
    compute_dtype: Any,
    quant_type: str = "nf4",
    double_quant: bool = True,
):
    """Build component-correct BnB configs for Qwen's Diffusers and Transformers parts."""

    if quantization_mode != "bnb_4bit" or not components:
        return None
    from importlib.util import find_spec

    if find_spec("bitsandbytes") is None:
        raise RuntimeError(
            "BitsAndBytes 4-bit quantization is not installed. Install the CUDA quantization extra or choose another mode."
        )
    from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
    from diffusers.quantizers import PipelineQuantizationConfig

    if "text_encoder" in components and find_spec("transformers") is None:
        raise RuntimeError(
            "Text encoder quantization requires Transformers, which is missing from the required base installation. "
            "Repair the base installation using the uv command for your accelerator in docs/developer-setup.md, "
            "then restart MoDiff."
        )

    quant_mapping = {}
    if "transformer" in components:
        quant_mapping["transformer"] = DiffusersBitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(double_quant),
        )
    if "text_encoder" in components:
        from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig

        quant_mapping["text_encoder"] = TransformersBitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(double_quant),
        )
    return PipelineQuantizationConfig(quant_mapping=quant_mapping) if quant_mapping else None


def add_progress_callback(node: NodeBase, pipeline: Any, call_kwargs: dict[str, Any], steps: int):
    if not supports_arg(pipeline, "callback_on_step_end"):
        # Some upstream pipelines expose only a console progress bar. Use the
        # existing indeterminate convention, never a fabricated step or ETA.
        node.progress(-1, phase="denoising", message="Generating image")
        return
    node.progress(
        0,
        phase="denoising",
        message=f"Denoising 0/{steps}",
        current_step=0,
        total_steps=steps,
        elapsed_seconds=0.0,
    )
    # ErnieImage and similar pipelines invoke callback_on_step_end before they
    # assign this Diffusers progress field. NodeBase.pipe_callback reads it.
    pipeline._num_timesteps = steps

    def callback(pipe, step_index, timestep, callback_kwargs):
        # NodeBase owns the common cancellation contract. Propagating it here
        # makes /stop interrupt generic Diffusers pipelines at the next step,
        # just like the established video/audio nodes.
        return node.pipe_callback(pipe, step_index, timestep, callback_kwargs) or callback_kwargs

    call_kwargs["callback_on_step_end"] = callback
    if supports_arg(pipeline, "callback_on_step_end_tensor_inputs"):
        call_kwargs["callback_on_step_end_tensor_inputs"] = []


def prepare_reference_images(image: Any, adapter: ImagePipelineAdapter) -> Any:
    """Translate the generic multi-reference contract for a pipeline adapter."""
    if adapter.multi_image_strategy == "per_prompt_list":
        return [list(image) if isinstance(image, (list, tuple)) else [image]]
    if adapter.multi_image_strategy == "always_list":
        return list(image) if isinstance(image, (list, tuple)) else [image]
    if not isinstance(image, (list, tuple)) or len(image) <= 1:
        return image[0] if isinstance(image, (list, tuple)) and image else image
    if adapter.multi_image_strategy != "stitch_horizontal":
        return image if isinstance(image, list) else list(image)
    from modules.ImageOperations.main import stitch_reference_images

    return stitch_reference_images(image)


def prepare_reference_prompt(prompt: Any, image: Any, adapter: ImagePipelineAdapter) -> Any:
    """Add package-owned positional image tags without exposing reserved syntax in Studio."""
    if not adapter.reference_prompt_placeholders:
        return prompt
    if not isinstance(prompt, str):
        raise ValueError(f"{adapter.pipeline_class} requires one string prompt for reference-image generation.")
    reserved_tokens = ("<img>", "</img>", "<|image_")
    if any(token in prompt for token in reserved_tokens):
        raise ValueError(
            f"{adapter.pipeline_class} prompt contains reserved image-placeholder syntax; "
            "attach references through the image input instead."
        )
    references = image if isinstance(image, (list, tuple)) else [image]
    placeholders = " ".join(f"<img><|image_{index}|></img>" for index in range(1, len(references) + 1))
    return f"{placeholders} {prompt}".rstrip()


class FluxReduxPipelineBundle:
    """Callable adapter combining the official Redux prior with FLUX.1-dev."""

    def __init__(self, prior: Any, base: Any):
        self.prior = prior
        self.base = base

    @property
    def device(self):
        return getattr(self.base, "device", "cpu")

    @property
    def _execution_device(self):
        return getattr(self.base, "_execution_device", self.device)

    def _prepare_lora_weights(self, source, **kwargs):
        from modules.DiffusersImage.stage_execution import prepare_split_lora
        return prepare_split_lora(self, source, **kwargs)

    def load_lora_weights(self, source, *, adapter_name='default', **kwargs):
        from modules.DiffusersImage.stage_execution import prepare_split_lora, load_split_lora
        state = prepare_split_lora(self, source, **({} if type(source) is dict else kwargs))
        load_split_lora(self, state, adapter_name=adapter_name)

    def set_adapters(self, adapter_names, adapter_weights):
        from modules.DiffusersImage.stage_execution import set_split_adapters
        set_split_adapters(self, adapter_names, adapter_weights)

    def unload_lora_weights(self):
        from modules.DiffusersImage.stage_execution import unload_split_lora
        unload_split_lora(self)

    def __call__(
        self,
        *,
        image,
        prompt="",
        negative_prompt=None,
        width=None,
        height=None,
        num_inference_steps=28,
        guidance_scale=3.5,
        strength=None,
        padding_mask_crop=None,
        max_sequence_length=512,
        generator=None,
        output_type="pil",
        return_dict=True,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=None,
        reference_strength=1.0,
        prompt_embeds_scale=None,
        pooled_prompt_embeds_scale=None,
        prompt_2=None,
        prompt_embeds=None,
        pooled_prompt_embeds=None,
    ):
        # FluxPriorReduxPipeline produces the exact reference/text embeddings
        # consumed by FluxPipeline. For multiple images, current Diffusers
        # applies the per-image scales and returns one upstream weighted sum.
        prior_kwargs = {"image": image, "prompt": prompt or None, "return_dict": True}
        if isinstance(image, (list, tuple)) and len(image) > 1:
            secondary_strength = float(reference_strength)
            if not 0.0 <= secondary_strength <= 1.0:
                raise ValueError("reference_strength must be between 0 and 1.")
            reference_scales = [1.0, *([secondary_strength] * (len(image) - 1))]
            prior_kwargs["prompt_embeds_scale"] = reference_scales
            prior_kwargs["pooled_prompt_embeds_scale"] = reference_scales
        prior_inputs = normalize_call_inputs("FluxReduxPipeline", {
            "prompt_embeds_scale": prompt_embeds_scale,
            "pooled_prompt_embeds_scale": pooled_prompt_embeds_scale,
            "prompt_2": prompt_2,
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
        })
        image_count = len(image) if isinstance(image, (list, tuple)) else (
            int(image.shape[0]) if hasattr(image, "shape") and len(image.shape) == 4 else 1
        )
        for key in ("prompt_embeds_scale", "pooled_prompt_embeds_scale"):
            scale = prior_inputs.get(key)
            if isinstance(scale, list) and len(scale) != image_count:
                raise ValueError(f"{key} requires one scale per reference: {image_count} images, {len(scale)} scales.")
        apply_call_inputs(prior_inputs, prior_kwargs)
        prior_output = self.prior(**prior_kwargs)
        prompt_embeds = prior_output.prompt_embeds
        pooled_prompt_embeds = prior_output.pooled_prompt_embeds
        base_kwargs = {
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
            "output_type": output_type,
            "return_dict": return_dict,
            "max_sequence_length": max_sequence_length,
        }
        for key, value in (("width", width), ("height", height)):
            if value is not None:
                base_kwargs[key] = value
        if callback_on_step_end is not None:
            base_kwargs["callback_on_step_end"] = callback_on_step_end
        if callback_on_step_end_tensor_inputs is not None:
            base_kwargs["callback_on_step_end_tensor_inputs"] = callback_on_step_end_tensor_inputs
        return sample_pipeline(self.base, **base_kwargs)


class ImagePromptAdapter(NodeBase):
    """Configure pinned IP-Adapter files for a separately owned image pipeline."""

    label = "Image Prompt Adapter"
    category = "Diffusers Image"
    resizable = True
    params = {
        "previous": {"label": "Previous adapters", "display": "input", "type": "diffusers_image_prompt_adapter"},
        "adapter_model": {"label": "Adapter Model", "display": "modelselect", "type": "string",
            "value": {"source": "hub", "value": "XLabs-AI/flux-ip-adapter"},
            "fieldOptions": {"noValidation": True, "sources": ["hub"]}},
        "revision": {"label": "Adapter Revision", "type": "string", "default": "18f6940238ab5dc3744df7a8e30315892279d5f9"},
        "weight_name": {"label": "Adapter Weight File", "type": "string", "default": "ip_adapter.safetensors"},
        "expected_sha256": {"label": "Adapter SHA-256", "type": "string", "default": "750f912149b84bbb0c2a6ce90ffa7e78afd1795821407718724ebcd36372dc2d"},
        "image_encoder_model": {"label": "Vision Encoder", "display": "modelselect", "type": "string",
            "value": {"source": "hub", "value": "openai/clip-vit-large-patch14"},
            "fieldOptions": {"noValidation": True, "sources": ["hub"]}},
        "image_encoder_revision": {"label": "Encoder Revision", "type": "string", "default": "32bd64288804d66eefd0ccbe215aa642df71cc41"},
        "image_encoder_sha256": {"label": "Encoder SHA-256", "type": "string", "default": "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"},
        "scale": {"label": "Scale", "type": "float", "default": 0.6, "min": -100, "max": 100, "step": 0.05},
        "layer_scales": {"label": "Per-layer Scales", "display": "input", "type": "float",
            "description": "Optional list, one scale per transformer block. Overrides this adapter's scalar only."},
        "adapters": {"label": "Image Prompt Adapter", "display": "output", "type": "diffusers_image_prompt_adapter"},
    }

    def __call__(self, **kwargs):
        # NodeBase's instance params hold previous values after construction;
        # defaults always belong to the immutable class declaration.
        values = {key: field.get('default', field.get('value')) for key, field in type(self).params.items()
                  if field.get('display') != 'output'}
        values.update(kwargs)
        image_prompt_adapter_config(values)
        return super().__call__(**values)

    def execute(self, **kwargs):
        return {'adapters': image_prompt_adapter_config(kwargs)}


class ControlComponent(NodeBase):
    """Configure one pinned ControlNet; chain configurations for a shared loader."""
    label = "Control Component"
    category = "Diffusers Image"
    resizable = True
    params = {
        'previous': {'label': 'Previous components', 'display': 'input', 'type': 'diffusers_control_components'},
        'model_id': {'label': 'Control Model', 'display': 'modelselect', 'type': 'string',
            'value': {'source': 'hub', 'value': FLUX_CONTROLNET_CANNY_REPO},
            'fieldOptions': {'noValidation': True, 'sources': ['hub']}},
        'revision': {'label': 'Revision', 'type': 'string', 'default': '',
            'description': 'Catalog pin, or an explicit immutable commit for a custom compatible ControlNet.'},
        'shared_conditions': {'label': 'Shared Union Conditions', 'type': 'bool', 'default': False,
            'description': 'Use one Union model for multiple control images and mode IDs.'},
        'components': {'label': 'Control Components', 'display': 'output', 'type': 'diffusers_control_components'},
    }

    @staticmethod
    def _configuration(values):
        adapter = IMAGE_PIPELINE_ADAPTERS['FluxControlNetPipeline']
        return control_component_config(values, lambda model, revision:
            resolve_image_conditioning_selection(adapter, 'controlnet', model, revision))

    def __call__(self, **kwargs):
        values = {key: field.get('default', field.get('value')) for key, field in type(self).params.items()
                  if field.get('display') != 'output'}
        values.update(kwargs)
        configuration = self._configuration(values)[-1]
        values['model_id'] = {'source': 'hub', 'value': configuration.repository}
        values['revision'] = configuration.revision
        return super().__call__(**values)

    def execute(self, **kwargs):
        configs = self._configuration(kwargs)
        return {'components': configs}


def load_legacy_cached_image_transformer(adapter, model_id, load_kwargs):
    """Keep the published legacy shard index relative to its exact Hub repository."""
    from utils.huggingface import exact_cached_snapshot_path

    snapshot = exact_cached_snapshot_path(model_id, load_kwargs["revision"])
    factory = pipeline_class_from_name(adapter.legacy_cached_transformer_class)
    component_kwargs = {
        key: load_kwargs[key]
        for key in ("torch_dtype", "revision", "low_cpu_mem_usage", "local_files_only",
                    "use_safetensors", "variant", "device_map", "max_memory")
        if key in load_kwargs
    }
    return load_cached_image_component(
        factory, model_id, subfolder="transformer", cache_dir=str(snapshot.parents[2]), **component_kwargs,
    )


def configure_nucleus_expert_matmul(pipeline):
    """Use Diffusers' unfused experts when PyTorch lacks the configured fused operator."""
    from torch.nn import functional

    transformer = pipeline.transformer
    if not transformer.config.use_grouped_mm or callable(getattr(functional, "grouped_mm", None)):
        return

    from diffusers.models.transformers.transformer_nucleusmoe_image import SwiGLUExperts

    for module in transformer.modules():
        if isinstance(module, SwiGLUExperts):
            module.use_grouped_mm = False
    transformer.register_to_config(use_grouped_mm=False)
    logger.info("Nucleus uses Diffusers' unfused experts because torch.nn.functional.grouped_mm is unavailable.")


def configure_joyimage_hip_projection(pipeline, device):
    """Keep the reviewed BF16 JoyImage patch projection ordered on gfx1151."""
    import torch

    selected_device = torch.device(device)
    if (
        sys.platform != "linux"
        or selected_device.type != "cuda"
        or torch.__version__ != "2.9.1+rocm7.2.0.git7e1940d4"
        or not torch.version.hip
    ):
        return
    properties = torch.cuda.get_device_properties(selected_device)
    if getattr(properties, "gcnArchName", "").split(":", 1)[0] != "gfx1151":
        return

    def synchronize_projection_input(_module, args):
        image_patches = args[0]
        if image_patches.device.type == "cuda" and image_patches.dtype == torch.bfloat16:
            torch.cuda.synchronize(image_patches.device)

    pipeline.transformer.img_in.register_forward_pre_hook(synchronize_projection_input)
    logger.info("JoyImage Edit Plus uses a BF16 input projection barrier on gfx1151 ROCm.")


def load_cached_image_component(factory, model_id: str, **load_kwargs):
    """Keep missing-cache recovery actionable without enabling inference downloads."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    target = model_id
    if (
        load_kwargs.get("local_files_only") is True
        and load_kwargs.get("revision")
        and getattr(factory, "config_name", None) == "model_index.json"
    ):
        from utils.huggingface import exact_cached_snapshot_path

        # Model Manager installs the pipeline's runtime files, not unrelated
        # weight folders. Preserve its exact commit and managed-cache boundary.
        target = exact_cached_snapshot_path(model_id, load_kwargs["revision"])
    try:
        return factory.from_pretrained(target, **load_kwargs)
    except LocalEntryNotFoundError as error:
        revision = load_kwargs.get("revision")
        selected = f"{model_id}@{revision}" if revision else model_id
        raise FileNotFoundError(
            f"The pinned model snapshot {selected} is not available in the local Hub cache. "
            "Open Model Manager, install or repair this model at the selected revision, "
            "then run again. Model downloads happen through Model Manager, not during inference."
        ) from error


def _scoped_attention_error(provider):
    platform = "ROCm" if provider == "aiter_flash_hub" else "Apple Metal"
    return ValueError(
        f"This {platform} attention option requires the pinned SD 1.5 FP16 text-to-image model at "
        f"{scoped_attention_size_label(provider)}, fully resident, with its original UNet and no adapters. "
        "Choose Automatic for other settings."
    )


def _pinned_sd15(pipeline_class, mode, source, repo, revision, dtype):
    return (
        pipeline_class == "StableDiffusionPipeline" and mode == "text_to_image"
        and source == "hub" and repo == SD15_BASE_REPO
        and revision == require_catalog_revision(SD15_BASE_REPO, model_type="StableDiffusionPipeline")
        and str(dtype) == "torch.float16"
    )


class LoadPipeline(NodeBase):
    """Load a generic Diffusers image pipeline."""

    label = "Load Diffusers Image Pipeline"
    category = "Diffusers Image"
    resizable = True
    # Flux2KleinPipeline uses one resident pipeline for generation and edit
    # calls. Mode validates the requested operation but does not participate in
    # from_pretrained(), so changing it must not force another 13-minute load.
    cache_ignored_params = frozenset({"mode", "execution_profile_id"})
    params = {
        "pipeline": {
            "label": "Pipeline",
            "display": "output",
            "type": "image_diffusion_pipeline",
            "signal": {
                "direction": "output",
                "origin": "pipeline_class",
                "value": DEFAULT_IMAGE_PIPELINE_CONTRACT,
            },
        },
        "model_id": {
            "label": "Model",
            "display": "modelselect",
            "type": "string",
            "value": {"source": "hub", "value": FLUX_SCHNELL_REPO},
            "fieldOptions": {
                "noValidation": True,
                "sources": ["hub", "local"],
                "filter": {
                    "hub": {"className": ["FluxPipeline"]},
                    "local": {"className": ["FluxPipeline"]},
                },
            },
            "onChange": "update_pipeline_contract",
        },
        "pipeline_class": {
            "label": "Pipeline Class",
            "type": "string",
            "options": IMAGE_PIPELINE_CLASSES,
            "default": "FluxPipeline",
            "fieldOptions": {"noValidation": True},
            "onChange": "update_pipeline_contract",
        },
        "mode": {
            "label": "Mode",
            "type": "string",
            "options": IMAGE_PIPELINE_MODE_OPTIONS,
            "default": "text_to_image",
            "fieldOptions": {"noValidation": True},
            "onChange": "update_pipeline_contract",
        },
        "execution_profile_id": {
            "label": "Execution Profile",
            "type": "string",
            "default": "",
            "hidden": True,
            "fieldOptions": {"noValidation": True},
        },
        "revision": {"label": "Revision", "type": "string", "default": ""},
        "conditioning_kind": {
            "label": "Conditioning Kind",
            "type": "string",
            "options": ["none", "controlnet", "t2i_adapter"],
            "default": "none",
            "fieldOptions": {"noValidation": True},
        },
        "conditioning_model_id": {
            "label": "Conditioning Model",
            "display": "modelselect",
            "type": "string",
            "value": {"source": "hub", "value": SD15_CONTROLNET_CANNY_REPO},
            "fieldOptions": {
                "noValidation": True,
                "modelReferenceInactiveWhenHidden": True,
                "sources": ["hub"],
                "filter": {"hub": {"className": ["ControlNetModel"]}},
            },
        },
        "conditioning_revision": {
            "label": "Conditioning Revision",
            "type": "string",
            "default": "",
        },
        "dtype": {
            "label": "DType",
            "type": "string",
            "options": ["float32", "float16", "bfloat16"],
            "default": "bfloat16",
        },
        "device": {"label": "Device", "type": "string", "options": DEVICE_OPTIONS, "default": DEFAULT_DEVICE},
        "quantization_mode": {
            "label": "Quantization",
            "type": "string",
            "options": [
                "none",
                "bnb_4bit",
                "bnb_8bit",
                "quanto_float8",
                "quanto_int8",
                "torchao_float8",
                "torchao_int8_weight_only",
            ],
            "default": "none",
        },
        "quantized_components": {
            "label": "Quantized Components",
            "type": "string",
            "display": "select",
            "options": QUANT_COMPONENTS,
            "fieldOptions": {"multiple": True},
            "default": [],
        },
        "execution_recipe": {
            "label": "Execution Recipe",
            "display": "input",
            "type": "diffusers_execution_recipe",
        },
        "prequantized_transformer": {
            "label": "Pre-quantized Transformer",
            "display": "input",
            "type": "any",
            "required": False,
            "description": "Optional reviewed single-file transformer component for exact base-pipeline assembly.",
        },
        "image_prompt_adapter": {"label": "Image Prompt Adapter", "display": "input",
            "type": "diffusers_image_prompt_adapter",
            "description": "Optional pinned configuration. Attach to this loader before offload; supported FLUX.1 pipelines only."},
        "control_components": {"label": "Control Components", "display": "input",
            "type": "diffusers_control_components",
            "description": "Optional exact configurations replace the single conditioning-model selection. Loaded as independently owned upstream ControlNet components."},
        "device_map": {
            "label": "Device Map",
            "type": "string",
            "options": ["none", "cuda", "auto", "balanced", "balanced_low_0", "cpu"],
            "default": "none",
        },
        "auto_offload": {"label": "Auto offload", "type": "bool", "default": True},
        "offload_mode": offload_mode_param(modes=DIFFUSERS_IMAGE_OFFLOAD_MODES),
        "enable_vae_slicing": {"label": "VAE slicing", "type": "bool", "default": True},
        "enable_vae_tiling": {"label": "VAE tiling", "type": "bool", "default": True},
        "low_cpu_mem_usage": {"label": "Low CPU memory", "type": "bool", "default": True},
        "resolved_artifact": {"label": "Resolved Artifact", "display": "output", "type": "string"},
    }

    @staticmethod
    def _validate_mode(pipeline_class_name: str, requested_mode: Any):
        adapter = get_image_pipeline_adapter(pipeline_class_name)
        mode = _loader_image_mode({"mode": requested_mode}, adapter)
        return adapter, mode

    def __call__(self, **kwargs):
        adapter = _loader_image_pipeline_adapter(kwargs)
        recipe = kwargs.get("execution_recipe")
        if isinstance(recipe, dict) and recipe.get("attention_backend"):
            from modules.DiffusersRuntime.main import require_attention_backend
            device = recipe.get("device") or kwargs.get("device") or DEFAULT_DEVICE
            require_attention_backend(recipe["attention_backend"], device=device, model_type=adapter.pipeline_class)
        validate_image_prompt_adapters(adapter.load_pipeline_class, kwargs.get('image_prompt_adapter'))
        validate_control_components(adapter.load_pipeline_class, kwargs.get('control_components'))
        requested_mode = _loader_image_mode(kwargs, adapter)
        values = dict(kwargs)
        values["pipeline_class"] = adapter.pipeline_class
        values["mode"] = requested_mode
        values["model_id"] = resolve_image_model_selection(adapter, values.get("model_id"))
        values["revision"] = resolve_image_pipeline_revision(values["model_id"], values.get("revision"))
        if kwargs.get("prequantized_transformer") is not None and adapter.pipeline_class in (
            "ZImagePipeline", "QwenImagePipeline",
        ):
            from modiff.comfy_quantization import check_base

            check_base(
                kwargs["prequantized_transformer"], pipeline_class=adapter.pipeline_class,
                base_repo=repo_value(kwargs.get("model_id")) or values["model_id"]["value"],
                base_revision=values["revision"],
            )
        conditioning_selection, conditioning_revision = _loader_conditioning_selection(adapter, values)
        if adapter.conditioning_kind is not None:
            values["conditioning_kind"] = adapter.conditioning_kind
            values["conditioning_model_id"] = conditioning_selection
            values["conditioning_revision"] = conditioning_revision
        else:
            values["conditioning_kind"] = "none"
            values["conditioning_model_id"] = ""
            values["conditioning_revision"] = ""
        # The profile has already been resolved against the exact adapter
        # registry and checkpoint. NodeBase validates the selected instance.
        options = [adapter.pipeline_class] if adapter.requires_exact_checkpoint else IMAGE_PIPELINE_CLASSES
        if self.default_params["pipeline_class"]["options"] != options:
            self.default_params = {
                **self.default_params,
                "pipeline_class": {**self.default_params["pipeline_class"], "options": options},
            }
        result = super().__call__(**values)
        pipeline = result.get("pipeline") if isinstance(result, dict) else None
        if pipeline is not None:
            _tag_image_pipeline(
                pipeline,
                adapter,
                requested_mode,
                repo_value(values["model_id"]),
                values["model_id"]["source"],
                values["revision"],
                conditioning_repo=(
                    repo_value(values["conditioning_model_id"])
                    if conditioning_selection is not None
                    else None
                ),
                conditioning_revision=conditioning_revision,
            )
            _bind_loaded_image_stage(pipeline, adapter, values)
        return result

    def update_pipeline_contract(self, values, ref):
        if not isinstance(values, dict):
            raise ValueError("Diffusers image loader values must be an object.")
        adapter = _loader_image_pipeline_adapter(values)
        requested_mode = values.get("mode")
        if not isinstance(requested_mode, str) or not requested_mode or requested_mode != requested_mode.strip():
            raise ValueError("A registered Diffusers image mode is required.")
        signal_origin = ref.get("key") if isinstance(ref, dict) else ref
        if requested_mode in adapter.modes:
            selected_mode = requested_mode
        elif signal_origin == "pipeline_class" and requested_mode in IMAGE_PIPELINE_MODE_OPTIONS:
            selected_mode = adapter.mode_options[0]
        else:
            _loader_image_mode(values, adapter)
            raise AssertionError("unreachable")
        current_selection = values.get("model_id")
        candidate = None if signal_origin == "pipeline_class" and adapter.requires_exact_checkpoint else current_selection
        resolved_selection = resolve_image_model_selection(adapter, candidate)
        raw_revision = _normalize_image_revision(values.get("revision"))
        if resolved_selection.get("source") == "local":
            resolved_revision = ""
        else:
            selected_repo = resolved_selection["value"]
            reviewed_revision = catalog_revision(selected_repo)
            if reviewed_revision is not None:
                # A managed repository always owns its catalog pin. This also
                # replaces a stale custom pin when a class change selects the
                # class's reviewed default repository.
                resolved_revision = reviewed_revision
            elif signal_origin == "model_id":
                # A field action has no trustworthy previous-repository value,
                # so a custom repository selection cannot inherit the visible
                # pin from whichever repository was selected before it.
                resolved_revision = ""
            else:
                selection_was_replaced = False
                if isinstance(current_selection, dict):
                    raw_source = current_selection.get("source")
                    raw_repo = current_selection.get("value")
                    selection_was_replaced = not (
                        isinstance(raw_source, str)
                        and raw_source.strip().casefold() == resolved_selection["source"]
                        and isinstance(raw_repo, str)
                        and raw_repo.strip().casefold() == selected_repo.casefold()
                    )
                elif isinstance(current_selection, str):
                    selection_was_replaced = current_selection.strip().casefold() != selected_repo.casefold()
                else:
                    selection_was_replaced = True
                resolved_revision = (
                    "" if selection_was_replaced else resolve_image_pipeline_revision(resolved_selection, raw_revision)
                )

        for field, overlay in image_loader_field_params(adapter).items():
            self.set_field_params(field, overlay)
        if signal_origin == "pipeline_class" and not adapter.evaluation_profile_id:
            for key in ("prequantized_transformer", "control_components", "image_prompt_adapter"):
                self.set_field_params(key, {"hidden": False})
        has_conditioning = adapter.conditioning_kind is not None
        # Only an explicit class selection may seed a different auxiliary. A
        # prompt/size/mode change must not reset the user's component or pin.
        if signal_origin == "pipeline_class":
            if not has_conditioning:
                if values.get("conditioning_kind") not in (None, "", "none"):
                    self.set_field_value({"conditioning_kind": "none", "conditioning_revision": ""})
            else:
                self.set_field_value({"conditioning_kind": adapter.conditioning_kind})
                current_aux = values.get("conditioning_model_id")
                current_repo = repo_value(current_aux) if current_aux else ""
                known_aux = [item for item in IMAGE_PIPELINE_ADAPTERS.values()
                             if item.default_conditioning_repo == current_repo]
                if not current_repo or (known_aux and not any(
                    item.conditioning_component_class == adapter.conditioning_component_class for item in known_aux
                )):
                    self.set_field_value({
                        "conditioning_model_id": {"source": "hub", "value": adapter.default_conditioning_repo},
                        "conditioning_revision": require_catalog_revision(adapter.default_conditioning_repo),
                    })
        if selected_mode != requested_mode:
            self.set_field_value({"mode": selected_mode})
        if resolved_selection != current_selection:
            self.set_field_value({"model_id": resolved_selection})
        if resolved_revision != raw_revision:
            self.set_field_value({"revision": resolved_revision})
        self.set_field_params(
            "pipeline",
            {
                "signal": {
                    "direction": "output",
                    "origin": str(signal_origin or "pipeline_class"),
                    "value": image_pipeline_contract(adapter, selected_mode),
                }
            },
        )

    def prepare_for_workflow_reuse(self):
        """Restore a resident image pipeline before another graph adopts it."""
        pipeline = self.output.get("pipeline")
        unload_lora_weights = getattr(pipeline, "unload_lora_weights", None)
        if callable(unload_lora_weights):
            if (vars(pipeline).get('_modiff_image_stage_owner') is not None
                    or vars(pipeline).get('_modiff_stage_mutation_failed') is True):
                from modules.DiffusersImage import stage_execution as stage_core
                stage_core.reset_adapter_owner(pipeline, unload_lora_weights)
            else:
                unload_lora_weights()

    def execute(self, **kwargs):
        from modules.DiffusersRuntime.main import (
            apply_execution_recipe_to_pipeline,
            assert_runtime_quantization_full_residency,
            enable_parallel_weight_loading,
            require_attention_backend,
            validate_denoiser_cache,
        )

        execution_recipe = kwargs.get("execution_recipe")
        if execution_recipe is None:
            execution_recipe = {}
        if not isinstance(execution_recipe, dict):
            raise TypeError("Execution Recipe must come from a Diffusers Execution Recipe node.")
        adapter = _loader_image_pipeline_adapter(kwargs)
        pipeline_class_name = adapter.pipeline_class
        if adapter.evaluation_profile_id:
            from modiff.diffusers_evaluation_runtime import selected_diffusers_evaluation_authoring_profile_ids
            if adapter.evaluation_profile_id not in selected_diffusers_evaluation_authoring_profile_ids():
                raise ValueError(
                    f"{pipeline_class_name} requires the reviewed Diffusers evaluation runtime. "
                    "Activate its optional Diffusers provider and restart MoDiff."
                )
        device = execution_recipe.get("device") or kwargs.get("device") or DEFAULT_DEVICE
        require_attention_backend(execution_recipe.get("attention_backend"), device=device, model_type=pipeline_class_name)
        validate_denoiser_cache(execution_recipe.get("denoiser_cache"), adapter.load_pipeline_class)
        validate_image_prompt_adapters(adapter.load_pipeline_class, kwargs.get('image_prompt_adapter'))
        validate_control_components(adapter.load_pipeline_class, kwargs.get('control_components'))
        if kwargs.get('image_prompt_adapter') is not None:
            # Missing/corrupt auxiliary files must fail before allocating the
            # base transformer. Attachment re-verifies immediately before use.
            resolve_image_prompt_adapter_files(kwargs['image_prompt_adapter'])
        requested_mode = _loader_image_mode(kwargs, adapter)
        model_selection = resolve_image_model_selection(adapter, kwargs.get("model_id"))
        model_id = repo_value(model_selection)
        model_source = model_selection["source"]
        if model_source == "hub" and (issue := pipeline_layout_issue(model_id)):
            raise ValueError(issue)
        dtype = str_to_dtype(kwargs.get("dtype") or "bfloat16")
        revision = resolve_image_pipeline_revision(model_selection, kwargs.get("revision"))
        conditioning_selection, conditioning_revision = _loader_conditioning_selection(adapter, kwargs)
        auto_offload = bool(kwargs.get("auto_offload", True))
        recipe_offload = execution_recipe.get("offload_mode")
        if recipe_offload is not None:
            auto_offload = str(recipe_offload) != "none"
        offload_mode = normalize_offload_mode(
            recipe_offload if recipe_offload is not None else kwargs.get("offload_mode") or OFFLOAD_MODE_MODEL_CPU,
            auto_offload=auto_offload,
            device=device,
        )
        quantization_mode = str(kwargs.get("quantization_mode") or "none")
        quantized_components = normalize_component_list(kwargs.get("quantized_components"))
        if adapter.evaluation_profile_id and (
            quantization_mode != "none" or quantized_components or execution_recipe.get("quantization_config") is not None
            or offload_mode not in (OFFLOAD_MODE_NONE, OFFLOAD_MODE_MODEL_CPU)
        ):
            raise ValueError(f"{pipeline_class_name} evaluation supports unquantized weights with resident or model CPU offload.")
        prequantized_transformer = kwargs.get("prequantized_transformer")
        if prequantized_transformer is not None:
            unsupported_component_settings = (
                requested_mode != "text_to_image"
                or model_source != "hub"
                or conditioning_selection is not None
                or quantization_mode != "none"
                or quantized_components
                or execution_recipe.get("quantization_config") is not None
                or str(kwargs.get("dtype") or "bfloat16") != "bfloat16"
            )
            if pipeline_class_name in ("ZImagePipeline", "QwenImagePipeline"):
                from modiff.comfy_quantization import reviewed_component

                if (unsupported_component_settings or repo_value(kwargs.get("model_id")) not in ("", model_id)
                        or offload_mode not in (OFFLOAD_MODE_NONE, OFFLOAD_MODE_MODEL_CPU)
                        or recipe_offload not in (None, OFFLOAD_MODE_NONE, OFFLOAD_MODE_MODEL_CPU)
                        or any(execution_recipe.get(key) for key in ("layerwise_casting", "regional_compile"))
                        or any(values.get("device_map") not in (None, "", "none") for values in (kwargs, execution_recipe))):
                    raise ValueError(
                        "Comfy components require the pinned BF16 text-to-image base, resident or model CPU offload, "
                        "and no additional quantizer, compilation, casting or placement override."
                    )
                prequantized_transformer = reviewed_component(
                    prequantized_transformer, pipeline_class=pipeline_class_name, base_repo=model_id, base_revision=revision,
                )
            else:
                if (unsupported_component_settings or pipeline_class_name != "FluxPipeline"
                        or model_id != FLUX_SCHNELL_REPO or revision != require_catalog_revision(FLUX_SCHNELL_REPO)):
                    raise ValueError(
                        "The reviewed GGUF assembly supports only the pinned bfloat16 FLUX.1-schnell text-to-image base with no second quantizer."
                    )
                prequantized_transformer = reviewed_flux_schnell_gguf_component(prequantized_transformer)
        if model_id == QWEN_IMAGE_2512_PREQUANTIZED_REPO:
            quantization_mode = "none"
            quantized_components = []
        quant_config = coerce_pipeline_quantization_config(execution_recipe.get("quantization_config"))
        if quant_config is None:
            if pipeline_class_name.startswith("QwenImage") and quantization_mode == "bnb_4bit":
                quant_config = build_qwen_pipeline_quantization_config(
                    components=quantized_components,
                    quantization_mode=quantization_mode,
                    compute_dtype=dtype,
                )
            else:
                quant_config = build_pipeline_quantization_config(quantization_mode, quantized_components, dtype)
        disk_provider = packed_transformer_disk_provider(offload_mode, quant_config)
        packed_disk = bool(disk_provider) and supports_packed_disk(
            disk_provider, model_id, pipeline_class_name, model_source, revision, dtype, device, kwargs.get("device_map"),
        )
        if quant_config is not None:
            assert_runtime_quantization_full_residency(
                model_id=model_id,
                revision=revision,
                quantization_config=quant_config,
                device=str(device),
                offload_mode=offload_mode,
                device_map=execution_recipe.get("device_map") or "none",
                packed_disk=packed_disk,
            )

        load_kwargs = {
            "torch_dtype": dtype,
            "revision": revision,
            "low_cpu_mem_usage": bool(kwargs.get("low_cpu_mem_usage", True)),
            "local_files_only": local_files_only(model_id),
        }
        if adapter.safe_serialization_required:
            load_kwargs["use_safetensors"] = True
        if adapter.weight_variant is not None:
            load_kwargs["variant"] = adapter.weight_variant
        if adapter.pag_applied_layers:
            load_kwargs["pag_applied_layers"] = list(adapter.pag_applied_layers)
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config
        if prequantized_transformer is not None:
            load_kwargs["transformer"] = prequantized_transformer
        recipe_device_map = execution_recipe.get("device_map")
        direct_device_map = kwargs.get("device_map")
        device_map = (
            direct_device_map
            if direct_device_map not in (None, "", "none")
            else recipe_device_map or direct_device_map or "none"
        )
        provider = execution_recipe.get("attention_backend")
        if provider in SCOPED_ATTENTION_BACKENDS and (
            not _pinned_sd15(pipeline_class_name, requested_mode, model_source, model_id, revision, dtype)
            or offload_mode != OFFLOAD_MODE_NONE or recipe_offload not in (None, OFFLOAD_MODE_NONE)
            or (device_map != "none" and not (provider == "aiter_flash_hub" and device_map == "cuda"))
            or quant_config is not None or prequantized_transformer is not None
            or conditioning_selection is not None or kwargs.get("image_prompt_adapter") or kwargs.get("control_components")
            or execution_recipe.get("attention_components") not in (None, "", [], ["unet"])
            or any(execution_recipe.get(k) for k in ("layerwise_casting", "regional_compile", "channels_last"))
            or execution_recipe.get("denoiser_cache", "none") != "none"
        ):
            raise _scoped_attention_error(provider)
        if device_map == "none" and offload_mode == "none" and str(device) in {"cuda", "cuda:0"}:
            # A no-offload complete pipeline is meant to be fully resident.
            # Stream its shards directly to the target accelerator instead of
            # materializing a second full CPU copy before pipeline.to(device).
            device_map = "cuda"
        if device_map == "cuda" and offload_mode == "none" and str(device) in {"cuda", "cuda:0"}:
            enable_parallel_weight_loading()
        if device_map != "none":
            load_kwargs["device_map"] = device_map
        elif quant_config is not None and str(device).startswith("cuda"):
            load_kwargs["device_map"] = "cuda"
        max_memory = execution_recipe.get("max_memory")
        if isinstance(max_memory, dict) and max_memory:
            load_kwargs["max_memory"] = max_memory

        # Snapshot only reviewed plain controls before library loading can
        # mutate runtime objects. This does not change the older v1 summary.
        from modiff.execution_input_provenance import execution_recipe_projection
        input_recipe_projection = execution_recipe_projection(execution_recipe)
        effective_load_inputs = {
            'model_id': model_id, 'revision': revision, 'pipeline_class': pipeline_class_name,
            'mode': requested_mode, 'dtype': str(dtype).removeprefix('torch.'),
            'low_cpu_mem_usage': load_kwargs['low_cpu_mem_usage'], 'device': device,
            'device_map': load_kwargs.get('device_map', 'none'), 'auto_offload': auto_offload,
            'offload_mode': offload_mode, 'quantization_mode': quantization_mode,
            'quantized_components': quantized_components, 'conditioning_kind': adapter.conditioning_kind or 'none',
        }

        self.progress(-1, phase="loading", message=f"Loading {pipeline_class_name}")
        conditioning_component = None
        if pipeline_class_name == "FluxReduxPipeline":
            from diffusers import FluxPipeline, FluxPriorReduxPipeline

            base_kwargs = dict(load_kwargs)
            # The graph revision belongs to the Redux prior. Its fixed FLUX.1
            # base is a separate Hub snapshot and must carry its own pin.
            base_kwargs["revision"] = require_catalog_revision(FLUX_DEV_REPO, model_type="FluxDevPipeline")
            with self.diffusers_loading_progress():
                base = load_cached_image_component(FluxPipeline, FLUX_DEV_REPO, **base_kwargs)

                prior_kwargs = dict(load_kwargs)
                prior_kwargs.pop("quantization_config", None)
                prior_kwargs.pop("device_map", None)
                # Redux exposes optional text components. Share the base FLUX
                # encoders/tokenizers so its documented prompt input is real rather
                # than silently ignored, then leave the base pipeline embedding-only.
                for component in ("text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"):
                    prior_kwargs[component] = getattr(base, component, None)
                prior = load_cached_image_component(FluxPriorReduxPipeline, model_id, **prior_kwargs)
            if hasattr(base, "register_modules"):
                base.register_modules(
                    text_encoder=None,
                    text_encoder_2=None,
                    tokenizer=None,
                    tokenizer_2=None,
                )
            pipeline = FluxReduxPipelineBundle(prior, base)
            pipeline._modiff_loaded_stage_artifacts = ((model_id, revision),
                (FLUX_DEV_REPO, base_kwargs["revision"]))
        elif kwargs.get('control_components') is not None:
            pipeline_class = pipeline_class_from_name(adapter.load_pipeline_class)
            with self.diffusers_loading_progress():
                conditioning_component = load_control_components(kwargs['control_components'], adapter,
                    dtype, bool(kwargs.get('low_cpu_mem_usage', True)))
                pipeline = load_cached_image_component(pipeline_class, model_id,
                    **{**load_kwargs, 'use_safetensors': True, 'controlnet': conditioning_component})
            pipeline._modiff_control_components = kwargs['control_components']
        elif adapter.conditioning_kind is not None:
            conditioning_model_id = repo_value(conditioning_selection)
            component_class = pipeline_class_from_name(str(adapter.conditioning_component_class))
            pipeline_class = pipeline_class_from_name(adapter.load_pipeline_class)
            component_kwargs = {
                "torch_dtype": dtype,
                "revision": conditioning_revision,
                "low_cpu_mem_usage": bool(kwargs.get("low_cpu_mem_usage", True)),
                "local_files_only": local_files_only(conditioning_model_id),
                "use_safetensors": True,
            }
            if adapter.conditioning_weight_variant is not None:
                component_kwargs["variant"] = adapter.conditioning_weight_variant
            base_load_kwargs = {
                **load_kwargs,
                "use_safetensors": True,
                str(adapter.conditioning_component_parameter): None,
            }
            with self.diffusers_loading_progress():
                conditioning_component = load_cached_image_component(component_class,
                    conditioning_model_id,
                    **component_kwargs,
                )
                component_config = getattr(conditioning_component, "config", None)
                for field_name, expected_value in adapter.conditioning_config_requirements:
                    actual_value = getattr(component_config, field_name, None)
                    if type(actual_value) is not int or actual_value != expected_value:
                        raise RuntimeError(
                            f"{adapter.conditioning_component_class} config field {field_name!r} must be "
                            f"{expected_value!r}; received {actual_value!r}."
                        )
                base_load_kwargs[str(adapter.conditioning_component_parameter)] = conditioning_component
                pipeline = load_cached_image_component(pipeline_class, model_id, **base_load_kwargs)
        else:
            pipeline_class = pipeline_class_from_name(adapter.load_pipeline_class)
            with self.diffusers_loading_progress():
                if (adapter.legacy_cached_transformer_class and model_source == "hub"
                        and load_kwargs["local_files_only"] and quant_config is None
                        and "transformer" not in load_kwargs):
                    load_kwargs["transformer"] = load_legacy_cached_image_transformer(adapter, model_id, load_kwargs)
                pipeline = load_cached_image_component(pipeline_class, model_id, **load_kwargs)
        if adapter.pipeline_class == "NucleusMoEImagePipeline":
            configure_nucleus_expert_matmul(pipeline)
        if (
            pipeline_class_name == "JoyImageEditPlusPipeline"
            and model_source == "hub"
            and model_id == JOYIMAGE_EDIT_PLUS_REPO
            and revision == "c2686460c7b64d8aa11bc4d0da423fb316b33f9e"
        ):
            configure_joyimage_hip_projection(pipeline, device)
        if adapter.checkpoint_sample_sigmas:
            actual_sigmas = getattr(getattr(pipeline, "config", None), "sample_sigmas", None)
            if not isinstance(actual_sigmas, (list, tuple)) or tuple(actual_sigmas) != adapter.checkpoint_sample_sigmas:
                raise RuntimeError(f"{pipeline_class_name} does not expose the reviewed checkpoint sampling schedule.")
        attach_image_prompt_adapters(pipeline, adapter.load_pipeline_class,
                                     kwargs.get('image_prompt_adapter'), dtype=dtype)
        component_dtype_overrides = list(adapter.component_dtype_overrides)
        if requested_mode in adapter.prompt_embedding_mask_modes:
            component_dtype_overrides.append(("text_encoder", str(adapter.prompt_embedding_encoder_dtype)))
        for component_name, component_dtype in component_dtype_overrides:
            component = getattr(pipeline, component_name, None)
            if component is None or not callable(getattr(component, "to", None)):
                raise RuntimeError(
                    f"{pipeline_class_name} did not expose its reviewed {component_name} component for dtype placement."
                )
            component.to(str_to_dtype(component_dtype))
        _tag_image_pipeline(
            pipeline,
            adapter,
            requested_mode,
            model_id,
            model_source,
            revision,
            conditioning_repo=(repo_value(conditioning_selection) if conditioning_selection is not None else None),
            conditioning_revision=conditioning_revision,
        )
        runtime_recipe = {
            **execution_recipe,
            "vae_slicing": bool(execution_recipe.get("vae_slicing", kwargs.get("enable_vae_slicing", True))),
            "vae_tiling": bool(execution_recipe.get("vae_tiling", kwargs.get("enable_vae_tiling", True))),
        }
        runtime_owner = pipeline.base if isinstance(pipeline, FluxReduxPipelineBundle) else pipeline
        if provider in SCOPED_ATTENTION_BACKENDS:
            # These are sampler-local processors, never Diffusers registry keys.
            # Leave the cached UNet on the ordinary processors between forwards.
            runtime_recipe["attention_backend"] = "auto"
        pipeline._modiff_runtime_config = apply_execution_recipe_to_pipeline(runtime_owner, runtime_recipe)
        if provider in SCOPED_ATTENTION_BACKENDS:
            pipeline._modiff_runtime_config["attention"].update(
                requested=provider, default_selection=False, deferred=["unet"],
            )

        self.progress(99, phase="component_placement", message=f"Applying {offload_mode} offload")
        offload_targets = (
            [pipeline.prior, pipeline.base] if isinstance(pipeline, FluxReduxPipelineBundle) else [pipeline]
        )
        for index, target in enumerate(offload_targets):
            if packed_disk:
                reset_pipeline_device_map_for_runtime(target)
                prepare_packed_transformer(target.transformer, disk_provider)
            adapter_offload = ({'component_names': (*DEFAULT_GROUP_COMPONENTS, 'image_encoder', 'controlnet')}
                               if kwargs.get('image_prompt_adapter') is not None else {})
            offload_result = apply_pipeline_offload(
                target,
                mode=offload_mode,
                device=device,
                node_id=self.node_id,
                scope=f"diffusers-image-{index}" if len(offload_targets) > 1 else "diffusers-image",
                **adapter_offload,
            )
            if getattr(offload_result, "method", None) == "preserve_device_map":
                # The direct map covers only weights streamed by Diffusers.
                # Move supplied components without resetting the resident pipeline.
                for supplied in (conditioning_component, prequantized_transformer):
                    if supplied is not None:
                        supplied.to(device)
            self.progress(
                -1,
                phase="component_placement",
                message=f"Registering pipeline memory ({getattr(offload_result, 'method', 'configured')})",
            )
            self.mm_add(target, priority=2)
        if adapter.stage_adapter is not None:
            if not isinstance(pipeline, FluxReduxPipelineBundle):
                pipeline._modiff_loaded_stage_artifacts = ((model_id, revision),)
            pipeline._modiff_loaded_stage_offload_mode = offload_mode
            pipeline._modiff_stage_loading_contract = (offload_mode, device_map, quant_config is not None)
            _bind_loaded_image_stage(pipeline, adapter, kwargs)
        accounting_inactive = {}
        if 'execution_profile_id' in kwargs:
            if adapter.stage_adapter is not None and kwargs['execution_profile_id'] not in (None, ''):
                # _bind_loaded_image_stage validated and bound this exact route.
                effective_load_inputs['execution_profile_id'] = kwargs['execution_profile_id']
            else:
                accounting_inactive['execution_profile_id'] = 'adapter-inactive'
        if conditioning_selection is None:
            accounting_inactive.update(conditioning_model_id='adapter-inactive', conditioning_revision='adapter-inactive')
        else:
            effective_load_inputs.update(conditioning_model_id=repo_value(conditioning_selection),
                                         conditioning_revision=conditioning_revision)
        superseded = {}
        for field, recipe_key in (('device', 'device'), ('offload_mode', 'offload_mode'),
                                   ('auto_offload', 'offload_mode')):
            if execution_recipe.get(recipe_key) is not None:
                superseded[field] = (effective_load_inputs.pop(field), 'connected-recipe')
        if effective_load_inputs['device_map'] != kwargs.get('device_map'):
            superseded['device_map'] = (effective_load_inputs.pop('device_map'), 'loader-normalization')
        for field, recipe_key in (('enable_vae_slicing', 'vae_slicing'), ('enable_vae_tiling', 'vae_tiling')):
            if recipe_key in execution_recipe:
                superseded[field] = (runtime_recipe[recipe_key], 'connected-recipe')
            else:
                effective_load_inputs[field] = runtime_recipe[recipe_key]
        self.record_field_accounting(kwargs, consumed=effective_load_inputs, inactive=accounting_inactive,
            superseded=superseded, input_projections={'execution_recipe': input_recipe_projection})
        return {"pipeline": pipeline, "resolved_artifact": model_id}


def _bind_loaded_image_stage(pipeline, adapter, loader_values):
    if adapter.stage_adapter is None:
        return
    from modules.DiffusersImage import stage_execution as core
    requested_profile = loader_values.get('execution_profile_id')
    if requested_profile in (None, ''):
        # Old whole-pipeline graphs remain valid; no new stage grant is inferred.
        pipeline._modiff_image_stage_owner = None
        pipeline._modiff_stage_loader_values = None
        return
    strategy = core.strategy_for_key(adapter.stage_adapter)
    values = {key: loader_values.get(key) for key in (
        'execution_profile_id', 'mode', 'pipeline_class', 'model_id', 'revision')}
    values = core._plain(values)
    primary = (vars(pipeline).get('_modiff_image_repo'), vars(pipeline).get('_modiff_image_revision'))
    try:
        profile = core.require_selected_stage_profile(strategy, values, primary)
    except ValueError:
        # Separate-stage permission is additive. A valid old whole-pipeline
        # local/compatible or advisory selection does not acquire a grant, and
        # retains its ordinary loader/runtime validation and execution path.
        pipeline._modiff_image_stage_owner = None
        pipeline._modiff_stage_loader_values = None
        return
    artifacts = vars(pipeline).get('_modiff_loaded_stage_artifacts')
    selection = core.OwnerSelection(profile.id, values['mode'], profile.pipeline_class,
        primary[0], primary[1], artifacts)
    pipeline._modiff_stage_loader_values = values
    previous = vars(pipeline).get('_modiff_image_stage_owner')
    if previous is not None and previous.selection == selection:
        core.require_owner(pipeline, strategy, previous)
    else:
        core.install_owner(pipeline, selection, strategy)


class UnconditionalGenerate(NodeBase):
    """Generate images without prompts through a generic unconditional Diffusers pipeline."""

    label = "Diffusers Unconditional Image Generate"
    category = "Diffusers Image"
    resizable = True
    params = {
        "pipeline": {
            "label": "Pipeline",
            "display": "input",
            "type": "image_diffusion_pipeline",
            "required": True,
            "onSignal": [
                {"action": "value", "target": "image_contract"},
                {"action": "exec", "data": "update_image_contract"},
            ],
            "signalCompatibility": {"required": True, "action": "$node"},
        },
        "image_contract": {
            "label": "Image Contract",
            "type": "object",
            "default": DEFAULT_UNCONDITIONAL_IMAGE_PIPELINE_CONTRACT,
            "hidden": True,
        },
        "batch_size": {"label": "Batch size", "type": "int", "default": 1, "min": 1, "max": 16},
        "seed": {"label": "Seed", "type": "int", "display": "random", "default": 0, "min": 0, "max": 4294967295},
        "num_inference_steps": {
            "label": "Steps",
            "display": "slider",
            "type": "int",
            "default": 50,
            "min": 1,
            "max": 1000,
        },
        "eta": {
            "label": "DDIM eta",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
            "hidden": True,
        },
        "class_label": {
            "label": "Optional class label",
            "type": "int",
            "default": -1,
            "min": -1,
            "max": 999,
            "hidden": True,
            "description": "Use -1 for unconditional sampling.",
        },
        "output_type": {"label": "Output type", "type": "string", "options": ["pil", "np"], "default": "pil"},
        "images": {"label": "Images", "display": "output", "type": "image"},
        "width_out": {"label": "Width", "display": "output", "type": "int"},
        "height_out": {"label": "Height", "display": "output", "type": "int"},
    }

    def __call__(self, **kwargs):
        _adapter, values = preflight_unconditional_action(kwargs.get("pipeline"), kwargs)
        return super().__call__(**values)

    def update_image_contract(self, values, ref):
        values = values if isinstance(values, dict) else {}
        signal_value = values.get("image_contract")
        if not isinstance(signal_value, dict):
            raise ValueError("The connected image pipeline did not publish a valid task contract.")
        adapter = get_image_pipeline_adapter(signal_value.get("pipelineClass"))
        mode = str(signal_value.get("mode") or "")
        expected_signal = image_pipeline_contract(adapter, mode)
        if not _compatible_image_contract(signal_value, expected_signal):
            raise ValueError("The connected image pipeline published a stale or mismatched task contract.")
        if mode not in expected_signal["actions"].get(self.class_name, ()):
            raise ValueError("The connected image pipeline does not support unconditional image generation.")
        for field, params in image_action_field_params(expected_signal, self.class_name).items():
            if field in self.__class__.params:
                self.set_field_params(field, params)

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_unconditional_action(pipeline, kwargs)

        import torch

        device = getattr(pipeline, "_execution_device", None) or getattr(pipeline, "device", None) or "cpu"
        # Diffusers DDPM builds its initial noise on the CPU for Metal before
        # moving the tensor to the model. The generator must match that draw.
        generator_device = device
        if adapter.pipeline_class == "DDPMPipeline" and str(device).partition(":")[0] == "mps":
            generator_device = "cpu"
        try:
            generator = torch.Generator(device=generator_device).manual_seed(values["seed"])
        except Exception:
            generator = torch.Generator(device="cpu").manual_seed(values["seed"])
        steps = values["num_inference_steps"]
        call_kwargs = {
            "batch_size": values["batch_size"],
            "num_inference_steps": steps,
            "generator": generator,
            "output_type": values["output_type"],
            "return_dict": True,
        }
        if "eta" in adapter.unconditional_optional_fields and supports_arg(pipeline, "eta"):
            call_kwargs["eta"] = values["eta"]
        if (
            "class_label" in adapter.unconditional_optional_fields
            and values["class_label"] >= 0
            and supports_arg(pipeline, "class_labels")
        ):
            call_kwargs["class_labels"] = values["class_label"]
        add_progress_callback(self, pipeline, call_kwargs, steps)
        if supports_arg(pipeline, "callback") and "callback_on_step_end" not in call_kwargs:
            pipeline._num_timesteps = steps

            def callback(step_index, timestep, latents):
                self.pipe_callback(pipeline, step_index, timestep, {})

            call_kwargs["callback"] = callback
            if supports_arg(pipeline, "callback_steps"):
                call_kwargs["callback_steps"] = 1
        self._active_pipeline = pipeline
        try:
            record_image_call_inputs(self, values, call_kwargs, adapter)
            result = sample_pipeline(pipeline, **call_kwargs)
        finally:
            self._active_pipeline = None
        images = getattr(result, "images", result)
        width, height = output_image_dimensions(images, values["output_type"])
        return {"images": images, "width_out": width, "height_out": height}


class PredictMap(NodeBase):
    """Predict a normalized semantic map with a compatible Diffusers perception pipeline."""

    label = "Diffusers Predict Map"
    category = "Diffusers Image"
    resizable = True
    params = {
        "pipeline": {
            "label": "Pipeline",
            "display": "input",
            "type": "image_diffusion_pipeline",
            "required": True,
            "onSignal": [
                {"action": "value", "target": "image_contract"},
                {"action": "exec", "data": "update_image_contract"},
            ],
            "signalCompatibility": {"required": True, "action": "$node"},
        },
        "image_contract": {
            "label": "Image Contract",
            "type": "object",
            "default": DEFAULT_PREDICTION_MAP_PIPELINE_CONTRACT,
            "hidden": True,
        },
        "image": {"label": "Source image", "display": "input", "type": "image", "required": True},
        "prediction_kind": {
            "label": "Map kind",
            "type": "string",
            "options": ["depth"],
            "default": "depth",
        },
        "seed": {
            "label": "Seed",
            "type": "int",
            "display": "random",
            "default": 0,
            "min": 0,
            "max": 4294967295,
        },
        "num_inference_steps": {
            "label": "Steps",
            "display": "slider",
            "type": "int",
            "default": 1,
            "min": 1,
            "max": 50,
        },
        "processing_resolution": {
            "label": "Processing resolution",
            "type": "int",
            "default": 768,
            "min": 64,
            "max": 2048,
            "step": 8,
            "description": "Longest edge used internally by the perception model.",
        },
        "match_input_resolution": {
            "label": "Match input resolution",
            "type": "bool",
            "default": True,
        },
        "prediction_map": {"label": "Prediction map", "display": "output", "type": "prediction_map"},
        "preview_images": {"label": "Preview", "display": "output", "type": "image"},
        "width_out": {"label": "Width", "display": "output", "type": "int"},
        "height_out": {"label": "Height", "display": "output", "type": "int"},
    }

    def __call__(self, **kwargs):
        _adapter, values = preflight_prediction_map_action(kwargs.get("pipeline"), kwargs)
        return super().__call__(**values)

    def update_image_contract(self, values, ref):
        values = values if isinstance(values, dict) else {}
        signal_value = values.get("image_contract")
        if not isinstance(signal_value, dict):
            raise ValueError("The connected image pipeline did not publish a valid task contract.")
        adapter = get_image_pipeline_adapter(signal_value.get("pipelineClass"))
        mode = str(signal_value.get("mode") or "")
        expected_signal = image_pipeline_contract(adapter, mode)
        if not _compatible_image_contract(signal_value, expected_signal):
            raise ValueError("The connected image pipeline published a stale or mismatched task contract.")
        if mode not in expected_signal["actions"].get(self.class_name, ()):
            raise ValueError("The connected image pipeline does not support generic prediction maps.")

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_prediction_map_action(pipeline, kwargs)

        import torch

        device = getattr(pipeline, "_execution_device", None) or getattr(pipeline, "device", None) or "cpu"
        try:
            generator = torch.Generator(device=device).manual_seed(values["seed"])
        except Exception:
            generator = torch.Generator(device="cpu").manual_seed(values["seed"])
        # Marigold accepts one or three channels. Editor revisions use RGBA,
        # and palette indices are not luminance. Keep the source and its mask
        # intact for other consumers and preserve high precision grayscale.
        image = values["image"]
        if isinstance(image, Image.Image) and (len(image.getbands()) > 1 or image.mode == "P") and image.mode != "RGB":
            image = image.convert("RGB")
        call_kwargs = {
            "image": image,
            "num_inference_steps": values["num_inference_steps"],
            "ensemble_size": 1,
            "processing_resolution": values["processing_resolution"],
            "match_input_resolution": values["match_input_resolution"],
            "generator": generator,
            "output_type": "np",
            "output_uncertainty": False,
            "output_latent": False,
            "return_dict": True,
        }
        self._active_pipeline = pipeline
        try:
            record_image_call_inputs(self, values, call_kwargs, adapter)
            result = sample_pipeline(pipeline, **call_kwargs)
        finally:
            self._active_pipeline = None
        prediction = result.get("prediction") if isinstance(result, dict) else getattr(result, "prediction", None)
        if prediction is None:
            raise ValueError("Diffusers perception pipeline did not return a prediction map.")
        prediction_map, preview_images = normalize_prediction_map(
            prediction,
            kind=values["prediction_kind"],
        )
        return {
            "prediction_map": prediction_map,
            "preview_images": preview_images,
            "width_out": prediction_map["width"],
            "height_out": prediction_map["height"],
        }


@contextmanager
def _observe_sliced_attention(unet, layer):
    """Require a real layer call inside the first completed UNet forward."""
    from diffusers.models.attention_processor import SlicedAttnProcessor

    started = completed = sliced = False

    def start(module, args):
        nonlocal started
        started = True

    def observe(module, args, output):
        nonlocal sliced
        if started and not completed and output is not None:
            sliced = type(module.processor) is SlicedAttnProcessor and module.processor.slice_size == 4

    def finish(module, args, output):
        nonlocal completed
        completed = True
        hooks.close()

    with ExitStack() as hooks:
        hooks.callback(unet.register_forward_pre_hook(start).remove)
        hooks.callback(layer.register_forward_hook(observe).remove)
        hooks.callback(unet.register_forward_hook(finish).remove)
        yield
    if completed and sliced:
        record_attention_processor(MPS_SLICE_4)


@contextmanager
def bounded_mps_unet_attention(pipeline, device, width, height):
    """Apply one explicit SD 1.5 processor or the automatic high-resolution MPS guard."""
    unet = getattr(pipeline, "unet", None)
    scale = getattr(pipeline, "vae_scale_factor", None)
    runtime = getattr(pipeline, "_modiff_runtime_config", None) or {}
    requested = (runtime.get("attention") or {}).get("requested")
    explicit = requested in SCOPED_ATTENTION_BACKENDS
    blocks = getattr(getattr(unet, "config", None), "down_block_types", ())
    standard_unet = bool(blocks) and blocks[0] == "CrossAttnDownBlock2D"
    if explicit:
        devices = ("cuda", "cuda:0") if requested == "aiter_flash_hub" else ("mps", "mps:0")
        if (str(device) not in devices or str(getattr(unet, "device", None)) not in devices
                or not standard_unet or scale != 8 or (width, height) not in SCOPED_ATTENTION_SIZES[requested]
                or not _pinned_sd15(
                    getattr(pipeline, "_modiff_image_pipeline_class", None), getattr(pipeline, "_modiff_image_mode", None),
                    getattr(pipeline, "_modiff_image_source", None), getattr(pipeline, "_modiff_image_repo", None),
                    getattr(pipeline, "_modiff_image_revision", None), getattr(unet, "dtype", None),
                )
                or getattr(pipeline, "_modiff_adapter_scales", None) or getattr(unet, "peft_config", None)):
            raise _scoped_attention_error(requested)
    # SD 1.x attends over the full latent plane. At 128 x 128 tokens the
    # native MPS graph can abort the process trying to allocate a 16 GiB buffer.
    elif (str(device).split(":")[0] != "mps" or type(scale) is not int or scale <= 0
          or width * height < (128 * scale) ** 2 or not standard_unet or requested != "auto"):
        yield
        return

    import torch
    from diffusers.models.attention_processor import Attention, AttnProcessor, AttnProcessor2_0, SlicedAttnProcessor

    processors = unet.attn_processors
    if not processors or any(type(proc) not in (AttnProcessor, AttnProcessor2_0) for proc in processors.values()):
        if explicit:
            raise _scoped_attention_error(requested)
        yield
        return
    if requested in HUB_PROCESSOR_BACKENDS:
        from modiff.hub_attention import hub_attention

        with hub_attention(unet, requested) as evidence:
            yield
        if evidence.get("firstForwardObserved") is True:
            record_attention_processor(requested)
        return
    upcast_layers = []
    try:
        unet.set_attention_slice(4 if explicit else 1)
        # The sliced processor computes scores explicitly. FP16 dot products
        # can overflow before softmax, even with finite queries and keys.
        # Diffusers casts the probabilities back to the original dtype.
        if getattr(unet, "dtype", None) == torch.float16:
            for layer in unet.modules():
                if isinstance(layer, Attention) and layer.upcast_attention is False:
                    upcast_layers.append(layer)
                    layer.upcast_attention = True
        logger.info("Using sliced UNet attention for %sx%s sampling on MPS (upcast scores in %d layers)",
                    width, height, len(upcast_layers))
        if explicit:
            layer = next((m for m in unet.modules() if isinstance(m, Attention)), None)
            active = unet.attn_processors
            if layer is None or active.keys() != processors.keys() or any(
                type(proc) is not SlicedAttnProcessor or proc.slice_size != 4 for proc in active.values()
            ):
                raise _scoped_attention_error(requested)
            with _observe_sliced_attention(unet, layer):
                yield
        else:
            yield
    finally:
        for layer in upcast_layers:
            layer.upcast_attention = False
        # Restore these exact objects, including after cancellation. The upstream
        # setter consumes its dictionary, so give it a private copy.
        unet.set_attn_processor(dict(processors))


class Generate(NodeBase):
    """Generate images from text with a Diffusers image pipeline."""

    label = "Diffusers Image Generate"
    category = "Diffusers Image"
    resizable = True
    params = {
        **CALL_INPUT_PARAMS,
        "pipeline": {
            "label": "Pipeline",
            "display": "input",
            "type": "image_diffusion_pipeline",
            "required": True,
            "onSignal": [
                {"action": "value", "target": "image_contract"},
                {"action": "exec", "data": "update_image_contract"},
            ],
            "signalCompatibility": {"required": True, "action": "$node"},
        },
        "image_contract": {
            "label": "Image Contract",
            "type": "object",
            "default": DEFAULT_IMAGE_PIPELINE_CONTRACT,
            "hidden": True,
        },
        "prompt": {"label": "Prompt", "display": "textarea", "type": "text", "default": ""},
        "layout_conditioning": {
            "label": "Additional region boxes", "type": "layout_conditioning", "display": "layout",
            "default": None, "hidden": True,
            "description": "Place subjects using boxes from Media Input or draw them here. These guide composition without masking pixels.",
            "fieldOptions": {"layoutConditioning": {"schemaVersion": 1, "sourceRegions": False}},
        },
        "negative_prompt": {"label": "Negative Prompt", "display": "textarea", "type": "text", "default": ""},
        "width": {"label": "Width", "type": "int", "default": 1024, "min": 16, "max": 2048, "step": 16},
        "height": {"label": "Height", "type": "int", "default": 1024, "min": 16, "max": 2048, "step": 16},
        "seed": {"label": "Seed", "type": "int", "display": "random", "default": 0, "min": 0, "max": 4294967295},
        "num_inference_steps": {
            "label": "Steps",
            "display": "slider",
            "type": "int",
            "default": 4,
            "min": 1,
            "max": 100,
        },
        "guidance_scale": {
            "label": "Guidance",
            "display": "slider",
            "type": "float",
            "default": 0.0,
            "min": 0,
            "max": 20,
            "step": 0.1,
        },
        "image_guidance_scale": {
            "label": "Image Guidance",
            "display": "slider",
            "type": "float",
            "default": 1.5,
            "min": 1,
            "max": 20,
            "step": 0.1,
            "hidden": True,
        },
        "use_guidance_scale_2": {
            "label": "Override Secondary Guidance", "type": "bool", "default": False, "hidden": True,
        },
        "guidance_scale_2": {
            "label": "Secondary Guidance", "type": "float", "display": "slider",
            "default": 3.5, "min": 0.0, "max": 20.0, "step": 0.1, "hidden": True,
            "description": "Used only when its override toggle is enabled.",
        },
        "pag_scale": {
            "label": "PAG Scale",
            "display": "slider",
            "type": "float",
            "default": 3.0,
            "min": 0,
            "max": 20,
            "step": 0.1,
            "hidden": True,
        },
        "pag_adaptive_scale": {
            "label": "PAG Adaptive Scale",
            "display": "slider",
            "type": "float",
            "default": 0.0,
            "min": 0,
            "max": 20,
            "step": 0.1,
            "hidden": True,
        },
        "control_guidance_start": {
            "label": "Control Guidance Start",
            "display": "slider",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
            "hidden": True,
        },
        "control_guidance_end": {
            "label": "Control Guidance End",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
            "hidden": True,
        },
        "layers": {
            "label": "Layers",
            "type": "int",
            "default": 4,
            "min": 1,
            "max": 10,
            "hidden": True,
        },
        "resolution": {
            "label": "Resolution",
            "type": "int",
            "options": [640, 1024],
            "default": 640,
            "hidden": True,
        },
        "cfg_normalize": {
            "label": "Normalize CFG",
            "type": "bool",
            "default": False,
            "hidden": True,
        },
        "use_en_prompt": {
            "label": "Use English Auto-caption",
            "type": "bool",
            "default": False,
            "hidden": True,
        },
        "strength": {
            "label": "Strength",
            "display": "slider",
            "type": "float",
            "default": 0.8,
            "min": 0,
            "max": 1,
            "step": 0.01,
            "hidden": True,
        },
        "padding_mask_crop": {
            "label": "Padding Mask Crop",
            "type": "int",
            "default": 0,
            "min": 0,
            "max": 512,
            "step": 8,
            "hidden": True,
        },
        "max_sequence_length": {"label": "Max Sequence Length", "type": "int", "default": 256, "min": 1, "max": 512},
        "output_type": {"label": "Output type", "type": "string", "options": ["pil", "np", "pt"], "default": "pil"},
        "images": {"label": "Images", "display": "output", "type": "image"},
        "latents_out": {
            "label": "Latents", "display": "output", "type": "tensor", "hidden": True,
            "description": "Exact upstream latent tensor when Output type is latent. Connect a compatible tensor consumer; Images/Width/Height are empty. Layout is pipeline-specific.",
        },
        "width_out": {"label": "Width", "display": "output", "type": "int"},
        "height_out": {"label": "Height", "display": "output", "type": "int"},
    }

    def __call__(self, **kwargs):
        # Validate the raw graph payload before NodeBase can coerce booleans,
        # blank strings, or container values into apparently valid numbers.
        # The concrete registered class owns the action/mode check, so this
        # remains one generic facade for all prompt-conditioned image actions.
        action = self.class_name
        if action not in {
            "Generate",
            "Edit",
            "LayerDecompose",
            "ControlEdit",
            "Inpaint",
            "ControlInpaint",
            "ControlGenerate",
        }:
            raise ValueError(f"Unsupported Diffusers image action {action!r}.")
        adapter, values = preflight_image_action(kwargs.get("pipeline"), action, kwargs)
        # NodeBase checks its static options after the concrete preflight. Use
        # this instance's actual pipeline options, without editing shared defaults.
        self.default_params = {**self.default_params, 'output_type': {
            **self.default_params['output_type'], 'options': _image_output_options(adapter, action),
        }}
        fields = direct_image_accounting_fields(action, adapter, values['pipeline'])
        if not fields:
            return super().__call__(**values)

        # Preflight can replace inactive controls or normalize active values.
        # Preserve their authored values only for the current dispatch.
        self._requested_generation_inputs = {key: kwargs[key] for key in fields & kwargs.keys()}
        try:
            return super().__call__(**values)
        finally:
            del self._requested_generation_inputs

    def update_image_contract(self, values, ref):
        """Apply the loader's backend-owned contract to this generic image form."""

        values = values if isinstance(values, dict) else {}
        signal_value = values.get("image_contract")
        if not isinstance(signal_value, dict):
            raise ValueError("The connected image pipeline did not publish a valid task contract.")
        adapter = get_image_pipeline_adapter(signal_value.get("pipelineClass"))
        mode = str(signal_value.get("mode") or "")
        expected_signal = image_pipeline_contract(adapter, mode)
        if not _compatible_image_contract(signal_value, expected_signal):
            raise ValueError("The connected image pipeline published a stale or mismatched task contract.")
        if mode not in expected_signal["actions"].get(self.class_name, ()):
            raise ValueError("The connected image pipeline does not support this generic image action.")

        if 'output_type' not in expected_signal['fieldParams']:
            self.set_field_params('output_type', {'options': _image_output_options(adapter, self.class_name)})
        if not adapter.supports_structured_captions:
            if "layout_conditioning" in self.__class__.params:
                self.set_field_params("layout_conditioning", {"hidden": True})
            self.set_field_params("prompt", {"fieldOptions": {"captionGuide": None}})
        if not adapter.supports_reference_snapback:
            for key in ("edit_size", "snapback", *_RESTORATION_PARAMS):
                if key in self.__class__.params:
                    self.set_field_params(key, {"hidden": True})
        for field, params in image_action_field_params(expected_signal, self.class_name).items():
            if field in self.__class__.params:
                if field == "num_inference_steps":
                    # Restore the ordinary control after a live model change.
                    # Keep its registered schema byte-identical for saved Blocks.
                    params = {"hidden": False, **params}
                self.set_field_params(field, params)

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_image_action(pipeline, "Generate", kwargs)
        if values.get("layout_conditioning") is not None:
            if not adapter.supports_structured_captions:
                raise ValueError("This model does not support scene regions. Disconnect the layout or choose a compatible model.")
            # Only this invocation may supply evidence of an applied layout.
            applied = {}
            values["prompt"] = scene_with_regions(values["prompt"], values["layout_conditioning"], applied=applied)
            values["_applied_layout"] = applied.get("layout_sha256")

        import torch

        device = getattr(pipeline, "_execution_device", None) or getattr(pipeline, "device", None) or "cpu"
        if adapter.packed_reference_attention:
            _check_packed_attention(pipeline, values, device, torch)
        try:
            generator = torch.Generator(device=device).manual_seed(values["seed"])
        except Exception:
            generator = torch.Generator(device="cpu").manual_seed(values["seed"])
        steps = values["num_inference_steps"]
        call_kwargs = {
            "prompt": values.get("prompt") or "",
            "width": values["width"],
            "height": values["height"],
            "num_inference_steps": steps,
            "generator": generator,
            "output_type": values["output_type"],
            "return_dict": True,
        }
        adapter.apply_generation_parameters(pipeline, values, call_kwargs)
        encoded_inputs = adapter.prepare_prompt_embeddings(pipeline, values, call_kwargs)
        apply_call_inputs(normalize_call_inputs(adapter.load_pipeline_class, values), call_kwargs)
        add_progress_callback(self, pipeline, call_kwargs, len(values["sigmas"]) if values.get("sigmas") is not None else steps)
        record_image_call_inputs(self, values, call_kwargs, adapter, encoded_inputs,
                                 requested_inputs=getattr(self, '_requested_generation_inputs', kwargs))
        self._active_pipeline = pipeline
        try:
            with adapter.prompt_encoding_context(pipeline), bounded_mps_unet_attention(
                pipeline, device, call_kwargs["width"], call_kwargs["height"],
            ):
                result = sample_pipeline(pipeline, **call_kwargs)
        finally:
            self._active_pipeline = None
        return _image_or_latent_result(result, {**values, 'width': call_kwargs['width'], 'height': call_kwargs['height']})


def _check_packed_attention(pipeline, values, device, torch):
    """Catch a known ROCm math fallback before allocating a full score matrix.

    Ideogram packs output and reference patches together. The native segmented
    mask rules out unmasked flash. Probe a small mask on this actual device
    without opting the user into experimental kernels or allocating the canvas.
    """
    if not getattr(torch.version, "hip", None) or not str(device).startswith("cuda"):
        return
    config = pipeline.transformer.config
    images = values.get("image")
    refs = images if isinstance(images, (list, tuple)) else [images] if images is not None else []
    grid = pipeline.vae_scale_factor * pipeline.patch_size
    ref_grid = pipeline.vae_scale_factor * pipeline.reference_patch_size
    patches = (values["width"] // grid) * (values["height"] // grid)
    patches += sum((im.width // ref_grid) * (im.height // ref_grid) for im in refs)
    if isinstance(values["prompt"], list):
        patches *= len(values["prompt"])
    # Math SDPA uses fp32 logits and softmax buffers for bf16 inputs. This
    # excludes text tokens, model weights, and other concurrent allocations.
    needed = 2 * 4 * config.num_attention_heads * patches**2
    if needed < torch.cuda.mem_get_info(device)[0]:
        return
    sdp = torch.backends.cuda
    q = torch.empty((1, 1, 128, config.attention_head_dim), device=device, dtype=pipeline.transformer.dtype)
    mask = torch.empty((1, 1, 128, 128), device=device, dtype=torch.bool)
    params = sdp.SDPAParams(q, q, q, mask, 0.0, False, False)
    if not (sdp.can_use_efficient_attention(params) or sdp.can_use_flash_attention(params)):
        raise ValueError(
            f"Masked attention at this size would need about {needed / 2**30:.1f} GiB for scores alone "
            "on this ROCm runtime. Reduce the canvas or references, or use a runtime with "
            "memory-efficient masked attention. Weight offload does not shrink the attention scores."
        )


def _vae_source_pixels(pipeline, image):
    """Match PIL sources to the encoder's pixel channels, independently of its latent width."""
    processor = getattr(getattr(pipeline, "image_processor", None), "config", None)
    encoder = getattr(pipeline, "vae", None)
    if encoder is None:
        encoder = getattr(pipeline, "movq", None)
    config = getattr(encoder, "config", None)
    # AutoencoderKLQwenImage calls the encoder's input channel count input_channels.
    channels = getattr(config, "in_channels", getattr(config, "input_channels", None))
    if (channels == 3
            and getattr(processor, "do_convert_rgb", None) is False
            and not getattr(processor, "do_convert_grayscale", False)):
        return _convert_pil_to_rgb(image)
    return image


def _validate_restoration(values, source, adapter):
    if not values["snapback"]:
        return
    advanced = _exact_image_bool(values.get("restoration_advanced"), field="restoration_advanced", default=False)
    mask = values.get("restoration_mask")
    if not advanced and mask is None:
        return
    if (values["width"], values["height"]) != source.size:
        raise ValueError("For advanced restoration or a Keep edit mask, choose Match first image or use the source size.")
    if mask is not None:
        _validate_image_media(mask, field="Keep edit mask", max_items=1, max_pixels=adapter.max_reference_pixels,
                              require_pil=True, require_single_value=True)
    for name in ("restoration_threshold", "restoration_blur", "restoration_feather"):
        field = _RESTORATION_PARAMS[name]
        values[name] = _bounded_image_float(
            values.get(name) if advanced else None, field=name, default=field["default"],
            minimum=field["min"], maximum=field["max"],
        )
    values["restoration_shading"] = _exact_image_bool(
        values.get("restoration_shading") if advanced else None, field="restoration_shading", default=True,
    )


def _restore_edit(result, pipeline, values):
    """Apply the pinned Diffusers helper exactly once, before converting to the requested output type."""
    from diffusers.pipelines.ideogram4_6.snapback import diff_snapback

    source = values["image"]
    if isinstance(source, (tuple, list)):
        source = source[0]
    images = [
        diff_snapback(image, source, mask=values.get("restoration_mask"),
                      change_thr=values["restoration_threshold"], blur=values["restoration_blur"],
                      feather=values["restoration_feather"], shade_match=values["restoration_shading"])
        for image in result.images
    ]
    if values["output_type"] == "pil":
        return images
    array = pipeline.image_processor.pil_to_numpy(images)
    return array if values["output_type"] == "np" else pipeline.image_processor.numpy_to_pt(array)


class Edit(Generate):
    """Edit an image with a Diffusers image pipeline."""

    label = "Diffusers Image Edit"
    category = "Diffusers Image"
    params = {
        **Generate.params,
        "edit_size": {
            "label": "Output size", "type": "string", "display": "select", "hidden": True,
            "options": ["Custom", "Match first image"], "default": "Custom",
            "description": "Match the first reference exactly or set a new width and height.",
        },
        "snapback": {
            "label": "Restore unchanged areas", "type": "bool", "default": True, "hidden": True,
            "description": "Copy unchanged pixels from the first reference when it matches the output size. Turn off for a full restyle.",
        },
        **{key: {**field, "hidden": True} for key, field in _RESTORATION_PARAMS.items()},
        "image": {
            "label": "Image or references",
            "display": "input",
            "type": "image",
            "required": True,
            "description": "A single source image or a list of references for pipelines that support multi-reference editing.",
        },
        "reference_strength": {
            "label": "Secondary reference strength",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 1.0,
            "step": 0.05,
            "hidden": True,
            "description": "Relative influence of every reference after the first composition anchor, when supported by the selected adapter.",
        },
    }

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_image_action(pipeline, "Edit", kwargs)
        image = prepare_reference_images(values.get("image"), adapter)
        values["prompt"] = prepare_reference_prompt(values.get("prompt") or "", image, adapter)
        return self._execute_conditioned(values, {adapter.image_parameter: _vae_source_pixels(pipeline, image)}, adapter=adapter)

    def _execute_conditioned(self, values, extra_kwargs, *, adapter):
        pipeline = values["pipeline"]

        import torch

        device = getattr(pipeline, "_execution_device", None) or getattr(pipeline, "device", None) or "cpu"
        if adapter.packed_reference_attention:
            _check_packed_attention(pipeline, values, device, torch)
        try:
            generator = torch.Generator(device=device).manual_seed(values["seed"])
        except Exception:
            generator = torch.Generator(device="cpu").manual_seed(values["seed"])
        steps = values["num_inference_steps"]
        call_kwargs = {
            "prompt": values.get("prompt") or "",
            "num_inference_steps": steps,
            "generator": generator,
            "output_type": values["output_type"],
            "return_dict": True,
            **extra_kwargs,
        }
        adapter.apply_generation_parameters(pipeline, values, call_kwargs)
        encoded_inputs = adapter.prepare_prompt_embeddings(pipeline, values, call_kwargs)
        apply_call_inputs(normalize_call_inputs(adapter.load_pipeline_class, values), call_kwargs)
        # The pipeline only accepts an on/off flag. For a custom restoration
        # request, keep the unmodified decode and call its own helper below.
        restore = adapter.supports_reference_snapback and values.get("snapback") and (
            values.get("restoration_advanced") or values.get("restoration_mask") is not None
        )
        if restore:
            call_kwargs.update(snapback=False, output_type="pil")
        add_progress_callback(self, pipeline, call_kwargs, len(values["sigmas"]) if values.get("sigmas") is not None else steps)
        record_image_call_inputs(self, values, call_kwargs, adapter, encoded_inputs,
                                 requested_inputs=getattr(self, '_requested_generation_inputs', None))
        self._active_pipeline = pipeline
        try:
            with adapter.prompt_encoding_context(pipeline), adapter.edit_latent_dtype_context(pipeline):
                result = sample_pipeline(pipeline, **call_kwargs)
        finally:
            self._active_pipeline = None
        if restore:
            result = _restore_edit(result, pipeline, values)
        return _image_or_latent_result(result, values)


def normalize_layer_decomposition_images(images: Any, *, layers: int, output_type: str) -> Any:
    """Flatten the exact one-batch layered Diffusers result without losing layer order."""

    if not isinstance(images, (list, tuple)) or len(images) != 1:
        raise ValueError("Diffusers layer decomposition must return exactly one output batch.")
    batch = images[0]
    if output_type == "pil":
        if not isinstance(batch, (list, tuple)) or len(batch) != layers:
            raise ValueError(f"Diffusers layer decomposition must return exactly {layers} PIL layers.")
        if not all(isinstance(item, Image.Image) for item in batch):
            raise ValueError("Diffusers layer decomposition returned a non-PIL layer.")
        if len({item.size for item in batch}) != 1:
            raise ValueError("Diffusers layer decomposition returned mismatched PIL layer dimensions.")
        return list(batch)
    if not isinstance(batch, np.ndarray):
        raise ValueError("Diffusers layer decomposition returned a non-NumPy layer batch.")
    shape_value = getattr(batch, "shape", None)
    try:
        shape = tuple(int(value) for value in shape_value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Diffusers layer decomposition returned an invalid NumPy layer batch.") from error
    if len(shape) != 4 or shape[0] != layers or any(value <= 0 for value in shape) or shape[-1] not in {1, 3, 4}:
        raise ValueError(f"Diffusers layer decomposition must return exactly {layers} NumPy layers.")
    return batch


class LayerDecompose(Edit):
    """Decompose one image into an exact bounded stack of generic image layers."""

    label = "Diffusers Layer Decompose"
    category = "Diffusers Image"
    params = {
        **Edit.params,
        "image": {
            "label": "Source Image",
            "display": "input",
            "type": "image",
            "required": True,
        },
        "output_type": {"label": "Output type", "type": "string", "options": ["pil", "np"], "default": "pil"},
    }

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_image_action(pipeline, "LayerDecompose", kwargs)
        from modiff.builtin_media_evidence import begin_media_capture

        layer_inputs = {
            adapter.image_parameter: values["image"],
            "layers": values["layers"],
            "resolution": values["resolution"],
            "cfg_normalize": values["cfg_normalize"],
            "use_en_prompt": values["use_en_prompt"],
        }
        capture = begin_media_capture(self, layer_inputs, inputs={"image": layer_inputs[adapter.image_parameter]})
        result = self._execute_conditioned(values, layer_inputs, adapter=adapter)
        images = normalize_layer_decomposition_images(
            result.get("images"),
            layers=values["layers"],
            output_type=values["output_type"],
        )
        result["images"] = images
        capture.finish({"images": images})
        width, height = output_image_dimensions(images, values["output_type"])
        result["width_out"] = width
        result["height_out"] = height
        return result


class Inpaint(Edit):
    """Inpaint or fill with a Diffusers image pipeline."""

    label = "Diffusers Image Inpaint"
    category = "Diffusers Image"
    params = {
        **Edit.params,
        "mask_image": {"label": "Mask", "display": "input", "type": "image", "required": True},
        "output_type": {"label": "Output type", "type": "string", "options": ["pil"], "default": "pil"},
    }

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_image_action(pipeline, "Inpaint", kwargs)
        result = self._execute_conditioned(
            values,
            {"image": _vae_source_pixels(pipeline, values["image"]), "mask_image": values["mask_image"]},
            adapter=adapter,
        )
        if values['output_type'] != 'pil':
            return result
        result["images"] = composite_masked_pil_outputs(
            result.get("images"),
            values["image"],
            values["mask_image"],
            crop_padding=values["padding_mask_crop"] if adapter.returns_inpaint_crop else 0,
        )
        return result


class ControlGenerate(Edit):
    """Generate from a control image with a Diffusers image pipeline."""

    label = "Diffusers Control Generate"
    category = "Diffusers Image"
    params = {
        **Generate.params,
        "control_image": {"label": "Control Image", "display": "input", "type": "image", "required": True},
        "conditioning_scale": {
            "label": "Conditioning Scale",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 2.0,
            "step": 0.05,
            "hidden": True,
        },
    }

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_image_action(pipeline, "ControlGenerate", kwargs)
        control_image = values["control_image"]
        if adapter.requires_rgb_control_image:
            # These preprocessors preserve the input channel count, including
            # for legacy grayscale Canny guides.
            control_image = _convert_pil_to_rgb(control_image)
        return self._execute_conditioned(
            values,
            {adapter.control_image_parameter: control_image},
            adapter=adapter,
        )


def _convert_pil_to_rgb(image):
    if isinstance(image, (list, tuple)):
        return [_convert_pil_to_rgb(item) for item in image]
    if isinstance(image, Image.Image) and image.mode != "RGB":
        return image.convert("RGB")
    return image


class ControlEdit(Edit):
    """Edit one source image under a second control image."""

    label = "Diffusers Control Edit"
    category = "Diffusers Image"
    params = {
        **Edit.params,
        "control_image": {"label": "Control Image", "display": "input", "type": "image", "required": True},
        "conditioning_scale": {
            "label": "Conditioning Scale",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 2.0,
            "step": 0.05,
            "hidden": True,
        },
    }

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_image_action(pipeline, "ControlEdit", kwargs)
        image = prepare_reference_images(values.get("image"), adapter)
        return self._execute_conditioned(
            values,
            {
                adapter.image_parameter: _vae_source_pixels(pipeline, image),
                adapter.control_image_parameter: values["control_image"],
            },
            adapter=adapter,
        )


class ControlInpaint(Inpaint):
    """Inpaint one source image under a separate control image."""

    label = "Diffusers Control Inpaint"
    category = "Diffusers Image"
    params = {
        **Inpaint.params,
        "control_image": {"label": "Control Image", "display": "input", "type": "image", "required": True},
        "conditioning_scale": {
            "label": "Conditioning Scale",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 2.0,
            "step": 0.05,
            "hidden": True,
        },
    }

    def execute(self, **kwargs):
        pipeline = kwargs.get("pipeline")
        adapter, values = preflight_image_action(pipeline, "ControlInpaint", kwargs)
        from modiff.builtin_media_evidence import begin_media_capture

        capture = begin_media_capture(self, {}, inputs={
            "image": values["image"], "mask_image": values["mask_image"],
            "control_image": values["control_image"],
        }) if values["output_type"] == "pil" else None
        result = self._execute_conditioned(
            values,
            {
                adapter.image_parameter: _vae_source_pixels(pipeline, values["image"]),
                "mask_image": values["mask_image"],
                adapter.control_image_parameter: values["control_image"],
            },
            adapter=adapter,
        )
        if values['output_type'] != 'pil':
            return result
        result["images"] = composite_masked_pil_outputs(
            result.get("images"),
            values["image"],
            values["mask_image"],
        )
        capture.finish({"images": result["images"]})
        return result




def _selected_image_stage(pipeline):
    from modules.DiffusersImage import stage_execution as core
    adapter = _image_pipeline_adapter(pipeline)
    strategy = core.strategy_for_key(adapter.stage_adapter)
    core.require_owner(pipeline, strategy)
    return adapter, core, strategy


def selected_image_stage_starter_spec(pipeline_class, task, values):
    """An exact metadata selection can select only its already declared stages."""
    adapter = get_image_pipeline_adapter(pipeline_class)
    if adapter.stage_adapter is None or not values.get('execution_profile_id'):
        return None
    from modules.DiffusersImage import stage_execution as core
    strategy = core.strategy_for_key(adapter.stage_adapter)
    selection = values.get('model_id')
    primary = (selection.get('value'), values.get('revision')) if type(selection) is dict else (None, None)
    try:
        profile = core.require_selected_stage_profile(strategy, values, primary)
    except ValueError:
        # Legacy compatible/local/advisory whole routes acquire no stage grant.
        return None
    from modiff.studio_execution_specs import studio_execution_spec_for_pair
    spec = studio_execution_spec_for_pair(profile.model_type, task)
    if (spec is None or spec['executionProfileId'] != profile.id
            or spec['pipelineClass'] != pipeline_class or spec['mode'] != task):
        raise ValueError('The selected stage starter has no exact declared execution specification.')
    return spec


def _current_image_stage_action(pipeline):
    mode = vars(pipeline).get('_modiff_image_mode')
    choices = [action for action, modes in IMAGE_ACTION_MODES.items()
               if mode in modes and action not in {'EncodeInputs', 'Denoise', 'DecodeLatents'}]
    if len(choices) != 1:
        raise ValueError('One existing actual image task action is required for input validation.')
    return choices[0]


def _stage_encoder_values(kwargs):
    owner = kwargs.get('pipeline')
    adapter, core, strategy = _selected_image_stage(owner)
    _checked_adapter, values = preflight_image_action(owner, _current_image_stage_action(owner), kwargs)
    if values.get('sigmas') is not None:
        raise ValueError('EncodeInputs does not consume sigmas. Connect the noise schedule to Denoise instead.')
    if values.get('generator') is not None or values.get('latents') is not None or values.get('masked_image_latents') is not None:
        raise ValueError('Separate image stages require the reviewed seed and source encoding path.')
    return adapter, core, strategy, values


def _stage_denoiser_values(kwargs):
    owner = kwargs.get('pipeline')
    adapter, core, strategy = _selected_image_stage(owner)
    values = dict(kwargs)
    for field in ('width', 'height'):
        values[field] = _bounded_image_int(values.get(field), field=field, default=1024,
            minimum=adapter.min_output_side, maximum=adapter.max_output_side, step=adapter.output_side_step)
    if values['width'] * values['height'] > adapter.max_output_pixels:
        raise ValueError('Image stages exceed the reviewed output pixel bound.')
    values['seed'] = _bounded_image_int(values.get('seed'), field='seed', default=0, minimum=0, maximum=4294967295)
    values['num_inference_steps'] = _bounded_image_int(values.get('num_inference_steps'),
        field='num_inference_steps', default=4, minimum=1, maximum=adapter.max_inference_steps)
    values['guidance_scale'] = _bounded_image_float(values.get('guidance_scale'),
        field='guidance_scale', default=0., minimum=0., maximum=adapter.maximum_guidance_scale)
    if adapter.fixed_guidance_scale is not None and values['guidance_scale'] != adapter.fixed_guidance_scale:
        raise ValueError('Image stage guidance differs from its reviewed fixed value.')
    values['strength'] = _bounded_image_float(values.get('strength'), field='strength', default=.8, minimum=0., maximum=1.)
    values['max_sequence_length'] = _bounded_image_int(values.get('max_sequence_length'),
        field='max_sequence_length', default=min(256, adapter.max_sequence_length), minimum=1, maximum=adapter.max_sequence_length)
    values.update(normalize_call_inputs(adapter.load_pipeline_class, values))
    if values.get('generator') is not None or values.get('latents') is not None or values.get('masked_image_latents') is not None:
        raise ValueError('Separate image stages do not silently replace external RNG or latent inputs.')
    core.require_encoding(owner, strategy, values.get('encoded_inputs'), values)
    return adapter, core, strategy, values


def _record_image_stage_inputs(node, owner, values, consumed, omitted=None):
    # Each stage records only its actual consumed scalar/text fields. Supplied
    # material replaces text; no Tensor, model or saved graph hint is traversed.
    from modiff.execution_input_provenance import FIELD_NAMES
    effective = {key: None for key in values.keys() & FIELD_NAMES.keys()}
    for key in omitted or {}:
        effective.pop(key, None)
    effective.update(dict(consumed))
    effective['executed_task'] = vars(owner).get('_modiff_image_mode')
    node.record_generation_inputs(effective)
    node._execution_input_record['omittedFields'].update(dict(omitted or {}))


ENCODE_IMAGE_STAGE_PARAMS = {key: ({**value, 'required': False} if key in {'image', 'mask_image', 'control_image'} else value) for key, value in {**Edit.params, **Inpaint.params, **ControlGenerate.params}.items()
           if key in {'pipeline', 'image_contract', 'image', 'mask_image', 'control_image',
              'prompt', 'negative_prompt', 'width', 'height', 'seed', 'max_sequence_length',
              'reference_strength'} or key in CALL_INPUT_PARAMS}


class EncodeInputs(NodeBase):
    """Execute the selected owner's actual input encoder once."""
    label = 'Encode Image Inputs'
    category = 'Diffusers Image'
    resizable = True
    params = {
        **ENCODE_IMAGE_STAGE_PARAMS,
        'encoded_inputs': {'label': 'Encoded inputs', 'display': 'output', 'type': 'image_conditioning'},
    }
    update_image_contract = Generate.update_image_contract

    def __call__(self, **kwargs):
        _adapter, core, strategy, values = _stage_encoder_values(kwargs)
        previous = self.output.get('encoded_inputs')
        if previous is not None:
            try:
                core.require_encoding(values['pipeline'], strategy, previous)
            except ValueError:
                self.invalidate_cache()
        return super().__call__(**values)

    def execute(self, **kwargs):
        adapter, core, strategy, values = _stage_encoder_values(kwargs)
        owner = values['pipeline']
        if _current_image_stage_action(owner) == 'Edit':
            values['image'] = prepare_reference_images(values['image'], adapter)
        self.progress(-1, phase='encoding', message='Encoding image inputs and text')
        if self._interrupt:
            raise InterruptedError('Execution interrupted before image encoding.')
        self._active_pipeline = strategy.targets(owner)['encoder']
        try:
            encoded = core.encode(owner, strategy, values)
        finally:
            self._active_pipeline = None
        if self._interrupt:
            raise InterruptedError('Execution interrupted after image encoding.')
        _record_image_stage_inputs(self, owner, values, encoded.consumed, encoded.omitted)
        return {'encoded_inputs': encoded}


DENOISE_IMAGE_STAGE_PARAMS = {key: value for key, value in {**Generate.params, **Inpaint.params}.items()
           if key in {'pipeline', 'image_contract', 'width', 'height', 'seed',
              'num_inference_steps', 'guidance_scale', 'max_sequence_length', 'strength'}
              or key in {'sigmas', 'joint_attention_kwargs', 'generator', 'latents', 'masked_image_latents'}}


class Denoise(NodeBase):
    """Execute the selected owner's official denoising call with owned inputs."""
    label = 'Denoise Image'
    category = 'Diffusers Image'
    resizable = True
    params = {
        **DENOISE_IMAGE_STAGE_PARAMS,
        'encoded_inputs': {'label': 'Encoded inputs', 'display': 'input', 'type': 'image_conditioning', 'required': True},
        'latents_out': {'label': 'Latents', 'display': 'output', 'type': 'tensor'},
        'latent_binding': {'label': 'Latent binding', 'display': 'output', 'type': 'image_latent_binding'},
        'width_out': {'label': 'Width', 'display': 'output', 'type': 'int'},
        'height_out': {'label': 'Height', 'display': 'output', 'type': 'int'},
    }
    update_image_contract = Generate.update_image_contract

    def __call__(self, **kwargs):
        _adapter, _core, _strategy, values = _stage_denoiser_values(kwargs)
        return super().__call__(**values)

    def execute(self, **kwargs):
        _adapter, core, strategy, values = _stage_denoiser_values(kwargs)
        owner = values['pipeline']
        callback_kwargs = {}
        steps = len(values['sigmas']) if values.get('sigmas') is not None else values['num_inference_steps']
        target = strategy.targets(owner)['denoiser']
        add_progress_callback(self, target, callback_kwargs, steps)
        if self._interrupt:
            raise InterruptedError('Execution interrupted before image denoising.')
        self._active_pipeline = target
        try:
            latent, binding = core.denoise(owner, strategy, values['encoded_inputs'], values, callback_kwargs)
        finally:
            self._active_pipeline = None
        if self._interrupt:
            raise InterruptedError('Execution interrupted after image denoising.')
        _record_image_stage_inputs(self, owner, values, {
            **{key: values[key] for key in ('width', 'height', 'seed', 'guidance_scale', 'max_sequence_length')},
            'num_inference_steps': None if values.get('sigmas') is not None else values['num_inference_steps'],
            'num_images_per_prompt': 1, 'prompt': None, 'negative_prompt': None,
            'output_type': 'latent',
            **({'strength': values['strength']} if 'source' in values['encoded_inputs'].output_context else {}),
        })
        return {'latents_out': latent, 'latent_binding': binding,
                'width_out': values['width'], 'height_out': values['height']}

class DecodeLatents(NodeBase):
    """Decode the selected pipeline's explicit latent output, not starting noise."""

    label = 'Decode Image Latents'
    category = 'Diffusers Image'
    params = {
        'pipeline': {
            'label': 'Pipeline',
            'type': 'image_diffusion_pipeline',
            'display': 'input',
            'required': True,
            'signalCompatibility': {'required': True, 'action': '$node'},
        },
        'latents': {'label': 'Latents', 'type': 'tensor', 'display': 'input', 'required': True},
        'latent_binding': {'label': 'Latent binding', 'type': 'image_latent_binding', 'display': 'input'},
        'width': {'label': 'Width', 'type': 'int', 'default': 1024, 'min': 64, 'max': 4096},
        'height': {'label': 'Height', 'type': 'int', 'default': 1024, 'min': 64, 'max': 4096},
        'output_type': {'label': 'Output type', 'type': 'string', 'options': ['pil', 'np', 'pt'], 'default': 'pil'},
        'images': {'label': 'Images', 'type': 'image', 'display': 'output'},
        'width_out': {'label': 'Width', 'type': 'int', 'display': 'output'},
        'height_out': {'label': 'Height', 'type': 'int', 'display': 'output'},
    }

    def __call__(self, **kwargs):
        binding = kwargs.get('latent_binding')
        if binding is not None:
            adapter, core, strategy = _selected_image_stage(kwargs.get('pipeline'))
            width = _bounded_image_int(kwargs.get('width'), field='width', default=1024,
                minimum=adapter.min_output_side, maximum=adapter.max_output_side, step=adapter.output_side_step)
            height = _bounded_image_int(kwargs.get('height'), field='height', default=1024,
                minimum=adapter.min_output_side, maximum=adapter.max_output_side, step=adapter.output_side_step)
            core.require_latent(kwargs['pipeline'], strategy, kwargs.get('latents'), binding, width, height)
        elif getattr(kwargs.get('latents'), '_modiff_image_stage_latent_binding', None) is not None:
            raise ValueError('This executed image-stage latent requires its matching latent binding.')
        return super().__call__(**kwargs)

    def execute(self, pipeline, latents, width=1024, height=1024, output_type='pil', latent_binding=None):
        stage_owner, stage_encoding = pipeline, None
        if latent_binding is not None:
            _adapter, core, strategy = _selected_image_stage(pipeline)
            pipeline, stage_encoding = core.decoder_context(pipeline, strategy, latents, latent_binding, width, height)
        import torch
        adapter = _image_pipeline_adapter(pipeline)
        if adapter.load_pipeline_class not in _LATENT_OUTPUT_PIPELINES:
            raise ValueError('Decode Image Latents requires a reviewed pipeline with a matching explicit latent output.')
        width = _bounded_image_int(width, field='width', default=1024, minimum=adapter.min_output_side,
                                   maximum=adapter.max_output_side, step=adapter.output_side_step)
        height = _bounded_image_int(height, field='height', default=1024, minimum=adapter.min_output_side,
                                    maximum=adapter.max_output_side, step=adapter.output_side_step)
        if output_type not in ('pil', 'np', 'pt'):
            raise ValueError('Decode Image Latents output_type must be pil, np, or pt.')
        if not isinstance(latents, torch.Tensor) or not latents.is_floating_point() or latents.device.type == 'meta':
            raise ValueError('Latents must be a materialized floating-point Tensor from the matching pipeline.')
        vae = pipeline.vae
        qwen21 = adapter.load_pipeline_class == 'QwenImage21Pipeline'
        channels = vae.config.z_dim if qwen21 else vae.config.latent_channels
        # FLUX.1 returns packed normalized tokens. FLUX.2 returns already
        # unpatchified, denormalized VAE latents. Neither conversion is implicit
        # at an arbitrary tensor connection; this explicit consumer owns decode.
        flux2 = adapter.load_pipeline_class.startswith('Flux2')
        scale = pipeline.vae_scale_factor if qwen21 else 2 ** (len(vae.config.block_out_channels) - 1)
        latent_h, latent_w = height // scale, width // scale
        expected = ((latent_h * latent_w, channels) if qwen21 else
                    (channels, latent_h, latent_w) if flux2 else ((latent_h // 2) * (latent_w // 2), channels * 4))
        if (tuple(latents.shape[1:]) != expected or not 1 <= latents.shape[0] <= 8
                or width % (scale * 2) or height % (scale * 2)
                or latents.shape[0] * width * height > 16 * 1024 * 1024):
            raise ValueError(f'Latents have incompatible layout for {adapter.pipeline_class}: expected batch × {expected}. '
                'Use its matching latent output and set Width/Height to the original generation dimensions.')
        with torch.inference_mode():
            value = latents.to(device=pipeline._execution_device, dtype=vae.dtype)
            if qwen21:
                value = pipeline._unpack_latents(value, height, width, pipeline.vae_scale_factor)
                mean = torch.as_tensor(vae.config.latents_mean, device=value.device, dtype=value.dtype).view(1, channels, 1, 1, 1)
                std = torch.as_tensor(vae.config.latents_std, device=value.device, dtype=value.dtype).view(1, channels, 1, 1, 1)
                value = value * std + mean
            elif not flux2:
                value = pipeline._unpack_latents(value, height, width, pipeline.vae_scale_factor)
                value = value / vae.config.scaling_factor + (getattr(vae.config, 'shift_factor', 0) or 0)
            decoded = vae.decode(value, return_dict=False)[0]
            if qwen21:
                decoded = decoded[:, :, 0]
            images = pipeline.image_processor.postprocess(decoded, output_type=output_type)
        pipeline.maybe_free_model_hooks()
        if stage_encoding is not None:
            images = core.postprocess(stage_owner, strategy, stage_encoding, images, output_type)
        actual_width, actual_height = output_image_dimensions(images, output_type)
        if stage_encoding is not None:
            _record_image_stage_inputs(self, stage_owner,
                {'width': width, 'height': height, 'output_type': output_type},
                {'width': width, 'height': height, 'output_type': output_type})
        return {'images': images, 'width_out': actual_width, 'height_out': actual_height}


class LoadAdapter(NodeBase):
    """Load a LoRA or adapter into a Diffusers image pipeline."""

    label = "Load Diffusers Image Adapter"
    category = "Diffusers Image"
    resizable = True
    params = {
        "pipeline": {
            "label": "Pipeline",
            "display": "input",
            "type": "image_diffusion_pipeline",
            "required": True,
            "onSignal": {"action": "signal", "target": "output"},
        },
        "adapter_path": {
            "label": "Adapter",
            "display": "modelselect",
            "type": "string",
            "fieldOptions": {"noValidation": True, "sources": ["hub", "local"]},
        },
        "weight_name": {"label": "Weight name", "type": "string", "default": ""},
        "revision": {
            "label": "Revision",
            "type": "string",
            "default": "",
            "description": "Required immutable Hub commit for the selected adapter repository.",
        },
        "expected_sha256": {
            "label": "Expected SHA-256",
            "type": "string",
            "default": "",
            "description": "Required SHA-256 for Hub adapter weights; optional for local weights.",
        },
        "adapter_name": {"label": "Adapter name", "type": "string", "default": "default"},
        "replace_existing": {
            "label": "Replace existing adapters",
            "type": "boolean",
            "default": True,
            "description": "Unload adapters already attached to this pipeline before loading this graph's adapter.",
        },
        "scale": {
            "label": "Scale",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": -2,
            "max": 2,
            "step": 0.01,
        },
        "output": {
            "label": "Pipeline",
            "display": "output",
            "type": "image_diffusion_pipeline",
            "signal": {"direction": "output", "origin": "pipeline", "value": ""},
        },
    }

    @staticmethod
    def _normalized_request(kwargs: dict[str, Any]) -> dict[str, Any]:
        """Normalize the raw adapter contract without touching a pipeline."""

        if not isinstance(kwargs, dict):
            raise ValueError("Diffusers image adapter values must be an object.")
        pipeline = kwargs.get("pipeline")
        if pipeline is None:
            raise ValueError("LoadAdapter needs a pipeline input.")
        if not callable(getattr(pipeline, "load_lora_weights", None)):
            raise ValueError("This pipeline does not expose load_lora_weights().")

        selection = kwargs.get("adapter_path")
        if selection is None or (isinstance(selection, str) and not selection.strip()):
            source = None
            adapter_path = ""
            normalized_selection: str | dict[str, str] = ""
        elif isinstance(selection, dict):
            source = _canonical_image_model_source(selection.get("source"), label="Diffusers image adapter")
            raw_adapter_path = selection.get("value")
            if not isinstance(raw_adapter_path, str):
                raise ValueError("Diffusers image adapter value must be a repository ID or local path string.")
            adapter_path = raw_adapter_path.strip()
            if not adapter_path:
                source = None
                normalized_selection = ""
            else:
                normalized_selection = {"source": source, "value": adapter_path}
        elif isinstance(selection, str):
            source = "hub"
            adapter_path = selection.strip()
            normalized_selection = {"source": source, "value": adapter_path}
        else:
            raise ValueError(
                "Diffusers image adapter selection must be a repository ID or a hub/local selection object."
            )

        raw_weight_name = kwargs.get("weight_name")
        if raw_weight_name is not None and not isinstance(raw_weight_name, str):
            raise ValueError("Diffusers image adapter weight_name must be a string.")
        weight_name = str(raw_weight_name or "").strip()

        raw_revision = kwargs.get("revision")
        if raw_revision is not None and not isinstance(raw_revision, str):
            raise ValueError("Diffusers image adapter revision must be a string.")
        revision = str(raw_revision or "").strip()
        if isinstance(raw_revision, str) and raw_revision != revision:
            raise ValueError("Diffusers image adapter revision must be an exact trimmed string.")

        raw_expected_sha256 = kwargs.get("expected_sha256")
        if raw_expected_sha256 is not None and not isinstance(raw_expected_sha256, str):
            raise ValueError("Diffusers image adapter expected_sha256 must be a string.")
        expected_sha256 = str(raw_expected_sha256 or "").strip().lower().removeprefix("sha256:")
        if expected_sha256 and (
            len(expected_sha256) != 64 or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            raise ValueError("Diffusers image adapter expected_sha256 must contain exactly 64 hexadecimal digits.")

        raw_adapter_name = kwargs.get("adapter_name")
        if raw_adapter_name is not None and not isinstance(raw_adapter_name, str):
            raise ValueError("Diffusers image adapter name must be a string.")
        adapter_name = str(raw_adapter_name or "default").strip()
        if not adapter_name:
            raise ValueError("Diffusers image adapter name cannot be blank.")
        scale = _bounded_image_float(
            kwargs.get("scale"), field="adapter scale", default=1.0, minimum=-2.0, maximum=2.0
        )
        raw_replace_existing = kwargs.get("replace_existing")
        if raw_replace_existing is None:
            replace_existing = True
        elif type(raw_replace_existing) is not bool:
            raise ValueError("Diffusers image adapter replace_existing must be a boolean.")
        else:
            replace_existing = raw_replace_existing

        if source == "hub":
            adapter_path = _validated_image_hub_repository(adapter_path, label="Diffusers image adapter repository")
            normalized_selection = {"source": "hub", "value": adapter_path}
            if not weight_name:
                raise ValueError("A Hub adapter requires an exact safetensors weight_name.")
            weight_parts = weight_name.split("/")
            if (
                "\\" in weight_name
                or weight_name.startswith("/")
                or any(part in {"", ".", ".."} for part in weight_parts)
                or not weight_name.endswith(".safetensors")
            ):
                raise ValueError("A Hub adapter weight_name must be a contained .safetensors repository file.")
            if revision != revision.lower() or not revision or not IMMUTABLE_HUB_REVISION.fullmatch(revision):
                raise ValueError("A Hub Diffusers image adapter requires a lowercase 40-character commit revision.")
            if not expected_sha256:
                raise ValueError("A Hub Diffusers image adapter requires an expected SHA-256 hash.")
        elif source == "local":
            if revision:
                raise ValueError("A local Diffusers image adapter cannot carry a Hub revision.")
        elif revision or expected_sha256 or weight_name:
            raise ValueError("Adapter weight, revision, and hash values require a selected adapter.")

        values = dict(kwargs)
        values.update(
            {
                "pipeline": pipeline,
                "adapter_path": normalized_selection,
                "weight_name": weight_name,
                "revision": revision,
                "expected_sha256": expected_sha256,
                "adapter_name": adapter_name,
                "replace_existing": replace_existing,
                "scale": scale,
            }
        )
        return values

    def __call__(self, **kwargs):
        # This facade-local pass prevents NodeBase's permissive primitive casts
        # from turning malformed security fields into another request.
        return super().__call__(**self._normalized_request(kwargs))

    def execute(self, **kwargs):
        values = self._normalized_request(kwargs)
        pipeline = values["pipeline"]
        selection = values["adapter_path"]
        if not selection:
            return {"output": pipeline}
        source = selection["source"]
        adapter_path = selection["value"]
        weight_name = values["weight_name"] or None
        resolved_weight: Path
        load_adapter_path: Path
        load_weight_name: str
        if source == "hub":
            repo_id = adapter_path
            cached = cached_file_path(repo_id, weight_name, revision=values["revision"])
            if not cached:
                raise FileNotFoundError(
                    f"Adapter {repo_id}/{weight_name} is not installed. Install the pinned file through Model Manager first."
                )
            cached_alias = Path(cached).expanduser()
            if not cached_alias.name.endswith(".safetensors"):
                raise ValueError(
                    "The installed Hub adapter snapshot entry must have a lowercase .safetensors filename."
                )
            try:
                resolved_weight = resolve_managed_hf_cache_file(cached)
            except (FileNotFoundError, ValueError) as error:
                raise FileNotFoundError(
                    f"Installed adapter cache entry does not exist: {repo_id}/{weight_name}. "
                    "Repair it through Model Manager."
                ) from error
            # Hugging Face snapshot entries normally symlink to extensionless
            # blob files. Hash the resolved blob, but retain the validated
            # snapshot alias so Diffusers selects its safetensors-only branch.
            load_adapter_path = cached_alias.parent
            load_weight_name = cached_alias.name
        else:
            try:
                local_target = Path(adapter_path).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise FileNotFoundError(f"Diffusers image adapter path does not exist: {adapter_path}") from error
            if local_target.is_file():
                if weight_name is not None and Path(weight_name).name != local_target.name:
                    raise ValueError("Local adapter file selection and weight_name refer to different files.")
                resolved_weight = local_target
            elif local_target.is_dir():
                if weight_name is None:
                    raise ValueError("A local Diffusers image adapter directory requires an exact weight_name.")
                requested_weight = Path(weight_name)
                if requested_weight.is_absolute():
                    raise ValueError("Local Diffusers image adapter weight_name must stay inside its selected folder.")
                try:
                    resolved_weight = (local_target / requested_weight).resolve(strict=True)
                    resolved_weight.relative_to(local_target)
                except (OSError, RuntimeError, ValueError) as error:
                    raise FileNotFoundError(
                        f"Local Diffusers image adapter weight does not exist inside the selected folder: {weight_name}"
                    ) from error
                if not resolved_weight.is_file():
                    raise FileNotFoundError("The selected local Diffusers image adapter weight is not a file.")
            else:
                raise FileNotFoundError(f"Diffusers image adapter target is not a file or folder: {local_target}")

            if not resolved_weight.name.endswith(".safetensors"):
                raise ValueError("A local Diffusers image adapter must select a lowercase .safetensors file.")
            load_adapter_path = resolved_weight.parent
            load_weight_name = resolved_weight.name

        expected_sha256 = values["expected_sha256"]
        if expected_sha256:
            digest = hashlib.sha256()
            with resolved_weight.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected_sha256:
                raise ValueError(
                    "The Diffusers image adapter failed its pinned SHA-256 verification. "
                    "Repair or reselect it before running this graph."
                )

        adapter_name = values["adapter_name"]
        scale = values["scale"]
        load_kwargs = {
            "adapter_name": adapter_name,
            "weight_name": load_weight_name,
            "use_safetensors": True,
        }
        adapter_path = str(load_adapter_path)
        replace_existing = values["replace_existing"]
        adapter_scales = dict(getattr(pipeline, "_modiff_adapter_scales", {}) or {})
        prepare_lora = getattr(pipeline, "_prepare_lora_weights", None)
        if callable(prepare_lora):
            adapter_path = prepare_lora(adapter_path, **load_kwargs)
        stage_transaction = None
        if (vars(pipeline).get('_modiff_image_stage_owner') is not None
                or vars(pipeline).get('_modiff_stage_mutation_failed') is True):
            from modules.DiffusersImage import stage_execution as stage_core
            stage_transaction = stage_core.begin_adapter_transaction(pipeline)
        unload_lora_weights = getattr(pipeline, "unload_lora_weights", None)
        if replace_existing and callable(unload_lora_weights):
            unload_lora_weights()
            adapter_scales.clear()
        pipeline.load_lora_weights(adapter_path, **load_kwargs)
        adapter_scales[adapter_name] = scale
        if callable(getattr(pipeline, "set_adapters", None)):
            pipeline.set_adapters(list(adapter_scales), list(adapter_scales.values()))
        pipeline._modiff_adapter_scales = adapter_scales
        if stage_transaction is not None:
            stage_core.finish_adapter_transaction(pipeline, stage_transaction)
        return {"output": pipeline}
