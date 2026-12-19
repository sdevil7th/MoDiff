from __future__ import annotations

from modiff.native_component_lora import ComponentLoraDeclaration
from dataclasses import asdict, dataclass, replace
import re

from modiff.diffusers_offload_modes import (
    OFFLOAD_MODE_GROUP_CPU,
    OFFLOAD_MODE_GROUP_DISK,
    OFFLOAD_MODE_MODEL_CPU,
    OFFLOAD_MODE_NONE,
    OFFLOAD_MODE_SEQUENTIAL_CPU,
)
from modiff.modular_contract_only_registry import CURRENT_PIN_CONTRACT_ONLY_MODULAR_PIPELINES
from modiff.modular_workflow_discovery import reviewed_modular_workflow_contract
from modiff.model_artifact_catalog import require_catalog_revision
from modiff.cosmos_safety_contract import COSMOS_SAFETY_RUNTIME_PROFILE_ID
from modiff.optional_runtimes import (
    TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
    TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,
    TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
    TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID,
    optional_runtime_target,
    public_optional_runtime_profiles,
)
from modiff.studio_execution_specs import (
    FLUX_CANNY_REPO as FLUX_CANNY_REPO,
    FLUX_CANNY_VERIFIED_REPAIR_REPO as FLUX_CANNY_VERIFIED_REPAIR_REPO,
    FLUX_DEPTH_REPO as FLUX_DEPTH_REPO,
    FLUX_DEV_FP8_REPO as FLUX_DEV_FP8_REPO,
    FLUX_KREA_REPO as FLUX_KREA_REPO,
    FLUX_KONTEXT_NVFP4_REPO as FLUX_KONTEXT_NVFP4_REPO,
    FLUX_KONTEXT_REPO as FLUX_KONTEXT_REPO,
    FLUX_FILL_REPO as FLUX_FILL_REPO,
    FLUX2_KLEIN_REPO as FLUX2_KLEIN_REPO,
    FLUX_REDUX_REPO as FLUX_REDUX_REPO,
    FLUX_SCHNELL_REPO as FLUX_SCHNELL_REPO,
    ACE_STEP_LORA_BASE_REPO as ACE_STEP_LORA_BASE_REPO,
    ACE_STEP_REPO as ACE_STEP_REPO,
    LTX_VIDEO_FALLBACK_REPO as LTX_VIDEO_FALLBACK_REPO,
    LTX_VIDEO_REPO as LTX_VIDEO_REPO,
    WAN_22_I2V_A14B_REPO as WAN_22_I2V_A14B_REPO,
    WAN_22_TI2V_5B_REPO as WAN_22_TI2V_5B_REPO,
    WAN_T2V_1_3B_REPO as WAN_T2V_1_3B_REPO,
    studio_execution_profile_definitions,
)


QWEN_IMAGE_2512_REPO = "Qwen/Qwen-Image-2512"
QWEN_IMAGE_2512_PREQUANTIZED_REPO = "unsloth/Qwen-Image-2512-unsloth-bnb-4bit"

VERIFIED_REPAIR_SOURCES = {
    FLUX_CANNY_REPO: FLUX_CANNY_VERIFIED_REPAIR_REPO,
}

OPTIONAL_RUNTIME_REQUIREMENT_SCHEMA_VERSION = 1
OPTIONAL_RUNTIME_DELIVERY_BASE = "base"
OPTIONAL_RUNTIME_DELIVERY_OVERLAY = "optional_overlay"
OPTIONAL_RUNTIME_DELIVERIES = frozenset({OPTIONAL_RUNTIME_DELIVERY_BASE, OPTIONAL_RUNTIME_DELIVERY_OVERLAY})
OPTIONAL_RUNTIME_PLATFORM_CONTRACTS = (
    (
        "linux",
        "x86_64",
        OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
        (TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,),
    ),
    (
        "linux",
        "arm64",
        OPTIONAL_RUNTIME_DELIVERY_BASE,
        (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,),
    ),
    (
        "macos",
        "x86_64",
        OPTIONAL_RUNTIME_DELIVERY_BASE,
        (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,),
    ),
    (
        "macos",
        "arm64",
        OPTIONAL_RUNTIME_DELIVERY_BASE,
        (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,),
    ),
    (
        "windows",
        "x86_64",
        OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
        (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,),
    ),
    (
        "windows",
        "arm64",
        OPTIONAL_RUNTIME_DELIVERY_BASE,
        (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,),
    ),
)
OPTIONAL_RUNTIME_PLATFORM_DELIVERIES = tuple(
    (platform_name, machine, delivery)
    for platform_name, machine, delivery, _profile_ids in OPTIONAL_RUNTIME_PLATFORM_CONTRACTS
)
_OPTIONAL_RUNTIME_PROFILE_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_EXECUTION_PROFILE_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._:-]{0,127}")
_GIB = 1024**3


@dataclass(frozen=True)
class ExpertCudaPolicy:
    schema_version: int
    blocked_dtypes: tuple[str, ...]
    recommended_dtype: str
    offloaded_vram_bytes: int
    resident_vram_bytes: int
    quantized_resident_vram_bytes: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        dtypes = {"float32", "float16", "bfloat16"}
        quantization_modes = {"bnb_4bit", "bnb_8bit", "quanto_float8", "torchao_float8"}
        quantized_modes = tuple(mode for mode, _ in self.quantized_resident_vram_bytes)
        byte_values = (
            self.offloaded_vram_bytes,
            self.resident_vram_bytes,
            *(value for _, value in self.quantized_resident_vram_bytes),
        )
        if (
            self.schema_version != 1
            or not self.blocked_dtypes
            or len(set(self.blocked_dtypes)) != len(self.blocked_dtypes)
            or not set(self.blocked_dtypes).issubset(dtypes)
            or self.recommended_dtype not in dtypes
            or self.recommended_dtype in self.blocked_dtypes
            or len(set(quantized_modes)) != len(quantized_modes)
            or not set(quantized_modes).issubset(quantization_modes)
            or any(not isinstance(value, int) or value <= 0 or value > 1024 * _GIB for value in byte_values)
        ):
            raise ValueError("Invalid reviewed Expert CUDA policy.")


QWEN_EXPERT_CUDA_POLICY = ExpertCudaPolicy(
    schema_version=1,
    blocked_dtypes=("float32",),
    recommended_dtype="bfloat16",
    offloaded_vram_bytes=10 * _GIB,
    resident_vram_bytes=80 * _GIB,
    quantized_resident_vram_bytes=(("bnb_4bit", 24 * _GIB),),
)


@dataclass(frozen=True)
class ExpertQuantizationPolicy:
    schema_version: int
    quantization_mode: str
    offload_mode: str
    modular_node: str
    subfolder: str
    component: str
    four_bit_quant_type: str
    compute_dtype: str
    double_quant: bool
    preserve_modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        token = re.compile(r"[a-z][a-z0-9_]{0,63}")
        if (
            self.schema_version != 1
            or self.quantization_mode != "bnb_4bit"
            or self.offload_mode
            not in {
                OFFLOAD_MODE_MODEL_CPU,
                OFFLOAD_MODE_SEQUENTIAL_CPU,
                OFFLOAD_MODE_GROUP_CPU,
                OFFLOAD_MODE_GROUP_DISK,
            }
            or re.fullmatch(r"modules\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+", self.modular_node) is None
            or token.fullmatch(self.subfolder) is None
            or token.fullmatch(self.component) is None
            or self.four_bit_quant_type not in {"nf4", "fp4"}
            or self.compute_dtype not in {"float32", "float16", "bfloat16"}
            or not isinstance(self.double_quant, bool)
            or not isinstance(self.preserve_modules, tuple)
            or len(self.preserve_modules) > 32
            or any(
                not isinstance(name, str) or len(name) > 128
                or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*(?:\.(?:[a-zA-Z][a-zA-Z0-9_]*|[0-9]+))*", name)
                for name in self.preserve_modules
            )
            or len(set(self.preserve_modules)) != len(self.preserve_modules)
        ):
            raise ValueError("Invalid reviewed Expert quantization policy.")


@dataclass(frozen=True)
class PackedDiskQuantizationPolicy:
    quantization_mode: str
    schema_version: int = 1
    offload_mode: str = OFFLOAD_MODE_GROUP_DISK
    modular_node: str = "modules.ModularDiffusers.QuantizationConfigNode"
    subfolder: str = "transformer"
    component: str = "transformer"
    preserve_modules: tuple[str, ...] = ()

    def __post_init__(self):
        if self.quantization_mode not in {"quanto_float8", "torchao_float8"}:
            raise ValueError("Unsupported disk-backed FP8 provider.")


QWEN_EXPERT_QUANTIZATION_POLICY = ExpertQuantizationPolicy(
    schema_version=1,
    quantization_mode="bnb_4bit",
    offload_mode=OFFLOAD_MODE_MODEL_CPU,
    modular_node="modules.ModularDiffusers.QuantizationConfigNode",
    subfolder="transformer",
    component="qwen_low_vram",
    four_bit_quant_type="nf4",
    compute_dtype="bfloat16",
    double_quant=True,
)

# Keep the first image-conditioning projection and the input, time and output
# projections in the compute dtype. Quantizing all of them destroys separation.
QWEN_LAYERED_EXPERT_QUANTIZATION_POLICY = replace(
    QWEN_EXPERT_QUANTIZATION_POLICY,
    double_quant=False,
    preserve_modules=(
        "time_text_embed", "img_in", "txt_in", "norm_out", "proj_out", "transformer_blocks.0.img_mod",
    ),
)


@dataclass(frozen=True)
class ExpertMpsPolicy:
    schema_version: int
    qualification: str
    fallback_action: str

    def __post_init__(self) -> None:
        if (
            self.schema_version != 1
            or self.qualification not in {"unqualified", "experimental"}
            or self.fallback_action not in {"open_setup", "switch_to_z_image"}
        ):
            raise ValueError("Invalid reviewed Expert MPS policy.")


MPS_UNQUALIFIED_POLICY = ExpertMpsPolicy(1, "unqualified", "open_setup")
MPS_UNQUALIFIED_WITH_Z_IMAGE_FALLBACK_POLICY = ExpertMpsPolicy(1, "unqualified", "switch_to_z_image")
MPS_EXPERIMENTAL_POLICY = ExpertMpsPolicy(1, "experimental", "open_setup")


@dataclass(frozen=True)
class AdapterAuthoringPolicy:
    """Reviewed graph-edit permission, separate from model/runtime qualification."""

    schema_version: int
    media_kind: str
    adapter_node_key: str
    tasks: tuple[str, ...]
    max_owned_adapters: int
    repository_revisions: tuple[tuple[str, str], ...]
    required_controls: tuple[tuple[str, bool | str | None], ...] = ()

    def __post_init__(self) -> None:
        repository = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}")
        task = re.compile(r"[a-z][a-z0-9_]{0,63}")
        if (
            type(self.schema_version) is not int or self.schema_version != 1
            or type(self.media_kind) is not str or type(self.adapter_node_key) is not str
            or (self.media_kind, self.adapter_node_key) not in {
                ("image", "modules.ModularDiffusers.Lora"),
                ("image", "modules.DiffusersImage.LoadAdapter"),
                ("audio", "modules.DiffusersAudio.LoadAdapter"),
            }
            or not isinstance(self.tasks, tuple) or not 1 <= len(self.tasks) <= 32
            or any(not isinstance(value, str) or task.fullmatch(value) is None for value in self.tasks)
            or len(set(self.tasks)) != len(self.tasks)
            or type(self.max_owned_adapters) is not int or not 1 <= self.max_owned_adapters <= 32
            or (self.media_kind == "audio" and self.max_owned_adapters != 1)
            or not isinstance(self.repository_revisions, tuple) or not 1 <= len(self.repository_revisions) <= 32
            or any(
                not isinstance(pair, tuple) or len(pair) != 2
                or not isinstance(pair[0], str) or repository.fullmatch(pair[0]) is None
                or not isinstance(pair[1], str) or re.fullmatch(r"[0-9a-f]{40}", pair[1]) is None
                for pair in self.repository_revisions
            )
            or len({pair[0].lower() for pair in self.repository_revisions}) != len(self.repository_revisions)
        ):
            raise ValueError("Invalid reviewed adapter authoring policy.")
        if (
            type(self.required_controls) is not tuple or len(self.required_controls) > 32
            or any(
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not str or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", pair[0]) is None
                or pair[0] in {"constructor", "prototype", "__proto__"}
                or not (
                    pair[1] is None or type(pair[1]) is bool
                    or (type(pair[1]) is str and 1 <= len(pair[1].encode("utf-16-le", errors="surrogatepass")) // 2 <= 128
                        and pair[1] == pair[1].strip()
                        and not any(ord(char) < 32 or 127 <= ord(char) <= 159 or ord(char) in (0x2028, 0x2029) for char in pair[1]))
                )
                for pair in self.required_controls
            )
            or len({pair[0] for pair in self.required_controls}) != len(self.required_controls)
        ):
            raise ValueError("Invalid reviewed adapter authoring controls.")

    def validate_required_controls(self, params) -> None:
        """Validate declarations against registered metadata without construction."""
        if not self.required_controls:
            return
        if not isinstance(params, dict):
            raise ValueError("Adapter authoring requires current registered loader controls.")
        for name, expected in self.required_controls:
            definition = params.get(name)
            if not isinstance(definition, dict) or definition.get("display") == "output":
                raise ValueError("Adapter authoring control is not a registered loader input: " + name)
            declared = definition.get("type")
            types = declared if isinstance(declared, list) else [declared]
            if (not 1 <= len(types) <= 16 or any(
                    type(value) is not str or not 1 <= len(value) <= 128 or value != value.strip()
                    or any(ord(char) < 32 or 127 <= ord(char) <= 159 or ord(char) in (0x2028, 0x2029) for char in value)
                    for value in types)):
                raise ValueError("Adapter authoring control has malformed declared types: " + name)
            if expected is None:
                valid = (definition.get("display") == "input"
                         and definition.get("required", False) is False
                         and definition.get("value") is None and definition.get("default") is None
                         and all(isinstance(value, str) and value for value in types))
            elif type(expected) is bool:
                valid = any(value in {"bool", "boolean"} for value in types)
            else:
                valid = any(value in {"str", "string", "text"} for value in types)
                options = definition.get("options")
                if options is not None:
                    valid = valid and isinstance(options, (list, dict)) and expected in options
            if not valid:
                raise ValueError("Adapter authoring control is incompatible with registered metadata: " + name)

    def to_public_dict(self) -> dict:
        public = {
            "schemaVersion": self.schema_version,
            "mediaKind": self.media_kind,
            "adapterNodeKey": self.adapter_node_key,
            "tasks": list(self.tasks),
            "maxOwnedAdapters": self.max_owned_adapters,
            "repositoryRevisions": [{"repo": repo, "revision": revision} for repo, revision in self.repository_revisions],
        }
        if self.required_controls:
            public["requiredControls"] = dict(self.required_controls)
        return public


@dataclass(frozen=True)
class DiffusersExecutionProfile:
    id: str
    model_type: str
    modes: tuple[str, ...]
    loader_module: str
    loader_action: str
    execution_path: str
    pipeline_class: str
    default_repo: str
    fallback_repo: str | None
    quantizable_components: tuple[str, ...]
    default_quantized_components: tuple[str, ...]
    supported_offload_modes: tuple[str, ...]
    retry_offload_modes: tuple[str, ...]
    max_low_memory_side: int | None
    max_low_memory_steps: int | None
    live_proof: bool
    # Standard Transformers and PEFT components belong to the base runtime.
    # A specialized profile declares only its additional optional contract.
    optional_runtime_profiles: tuple[str, ...] = ()
    # Keep optional-runtime discovery metadata separate from executable
    # delivery. Explicit optimization overlays retain their qualified targets.
    optional_runtime_delivery: str = OPTIONAL_RUNTIME_DELIVERY_BASE
    optional_runtime_platform_deliveries: tuple[tuple[str, str, str], ...] = ()
    compatible_repos: tuple[str, ...] = ()
    expert_quantization_modes: tuple[str, ...] = ()
    expert_cuda_policy: ExpertCudaPolicy | None = None
    expert_quantization_policy: ExpertQuantizationPolicy | PackedDiskQuantizationPolicy | None = None
    expert_mps_policy: ExpertMpsPolicy | None = None
    public: bool = True
    # Private reviewed loading targets; discovery never imports model classes.
    lora_loadable_components: tuple[str, ...] = ()
    # Explicit authoring scope; upstream loading targets alone do not grant edits.
    adapter_authoring: AdapterAuthoringPolicy | None = None
    component_lora_declaration: ComponentLoraDeclaration | None = None
    required_diffusers_provider: str | None = None
    replaces_private_authoring_profile: str | None = None

    def __post_init__(self) -> None:
        if self.required_diffusers_provider is not None:
            from modiff.optional_runtimes import OPTIONAL_RUNTIME_PROFILES
            selected = (OPTIONAL_RUNTIME_PROFILES.get(self.required_diffusers_provider)
                        if type(self.required_diffusers_provider) is str else None)
            if (selected is None or not selected.provides_diffusers
                    or self.required_diffusers_provider not in self.optional_runtime_profiles
                    or self.optional_runtime_delivery != OPTIONAL_RUNTIME_DELIVERY_OVERLAY
                    or any(delivery != OPTIONAL_RUNTIME_DELIVERY_OVERLAY
                           for _platform, _machine, delivery in self.optional_runtime_platform_deliveries)):
                raise ValueError('A required Diffusers provider must be an exact declared overlay dependency.')
        if self.replaces_private_authoring_profile is not None and (
                type(self.replaces_private_authoring_profile) is not str
                or self.replaces_private_authoring_profile == self.id
                or not self.public or self.required_diffusers_provider is None):
            raise ValueError('A public authoring replacement requires an exact provider-bound profile.')
        declaration = self.component_lora_declaration
        if declaration is not None and (type(declaration) is not ComponentLoraDeclaration
                or declaration.profile_id != self.id or declaration.pipeline_class != self.pipeline_class
                or declaration.repository != self.default_repo or declaration.task not in self.modes
                or self.backend_path != 'modules.ModularDiffusers.ModelsLoader'):
            raise ValueError('Invalid selected component LoRA profile contract.')
        if (not isinstance(self.lora_loadable_components, tuple) or len(self.lora_loadable_components) > 32
                or any(not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}', name)
                       for name in self.lora_loadable_components)
                or len(set(self.lora_loadable_components)) != len(self.lora_loadable_components)):
            raise ValueError('Invalid reviewed LoRA loading components.')
        expected_loader = {
            "modular-diffusers": ("modules.ModularDiffusers", "ModelsLoader"),
            "dynamic-modular": ("modules.ModularDiffusers", "DynamicBlockNode"),
            "direct-diffusers-image": ("modules.DiffusersImage", "LoadPipeline"),
            "direct-diffusers-video": ("modules.DiffusersVideo", "LoadPipeline"),
            "direct-wan-vace": ("modules.DiffusersVideo", "LoadPipeline"),
            "direct-diffusers-audio": ("modules.DiffusersAudio", "LoadPipeline"),
            "direct-diffusers-three-d": ("modules.DiffusersThreeD", "LoadPipeline"),
            "direct-huggingface-speech": (
                "modules.HuggingFaceSpeech",
                "LoadSpeechRecognitionModel",
            ),
            "direct-huggingface-speech-ctc": (
                "modules.HuggingFaceSpeech",
                "LoadCTCSpeechRecognitionModel",
            ),
            "direct-huggingface-transformers-depth": (
                "modules.HuggingFaceTransformers",
                "LoadDepthEstimationModel",
            ),
            "direct-huggingface-transformers-text": (
                "modules.HuggingFaceTransformers",
                "LoadTextGenerationModel",
            ),
            "direct-huggingface-transformers-image-text": (
                "modules.HuggingFaceTransformers",
                "LoadImageTextToTextModel",
            ),
            "direct-huggingface-transformers-any-to-any": (
                "modules.HuggingFaceTransformers",
                "LoadAnyToAnyModel",
            ),
            "builtin-image-operation": (
                "modules.ImageOperations",
                "ProcessImage",
            ),
            "builtin-audio-operation": (
                "modules.Audio",
                "ProcessAudio",
            ),
            "builtin-data-operation": (
                "modules.Text",
                "ProcessText",
            ),
            "builtin-video-operation": (
                "modules.Video",
                "ProcessVideo",
            ),
            "spandrel-video-upscale": (
                "modules.Video",
                "UpscaleVideo",
            ),
            "spandrel-image-upscale": (
                "modules.Spandrel",
                "Upscaler",
            ),
        }.get(self.execution_path)
        if expected_loader is None:
            raise ValueError(
                f"Diffusers execution profile {self.id!r} has unsupported execution path {self.execution_path!r}."
            )
        if (self.loader_module, self.loader_action) != expected_loader:
            raise ValueError(
                f"Diffusers execution profile {self.id!r} loader "
                f"{self.loader_module}.{self.loader_action} does not match execution path "
                f"{self.execution_path!r}."
            )
        if self.adapter_authoring is not None:
            policy = self.adapter_authoring
            if (
                type(policy) is not AdapterAuthoringPolicy
                or (self.execution_path, self.loader_module, self.loader_action) != {
                    "modules.ModularDiffusers.Lora": ("modular-diffusers", "modules.ModularDiffusers", "ModelsLoader"),
                    "modules.DiffusersImage.LoadAdapter": ("direct-diffusers-image", "modules.DiffusersImage", "LoadPipeline"),
                    "modules.DiffusersAudio.LoadAdapter": ("direct-diffusers-audio", "modules.DiffusersAudio", "LoadPipeline"),
                }.get(policy.adapter_node_key)
                or not set(policy.tasks).issubset(self.modes)
                or not set(repo for repo, _revision in policy.repository_revisions).issubset(
                    {self.default_repo, self.fallback_repo, *self.compatible_repos}
                )
            ):
                raise ValueError(f"Execution profile {self.id!r} has an incompatible adapter authoring policy.")
        reviewed_quantization_modes = {
            "bnb_4bit",
            "bnb_8bit",
            "quanto_float8",
            "torchao_float8",
        }
        if len(set(self.expert_quantization_modes)) != len(self.expert_quantization_modes) or not set(
            self.expert_quantization_modes
        ).issubset(reviewed_quantization_modes):
            raise ValueError(f"Diffusers execution profile {self.id!r} has invalid Expert quantization modes.")
        targets = tuple(
            (platform_name, machine)
            for platform_name, machine, delivery in self.optional_runtime_platform_deliveries
            if delivery in OPTIONAL_RUNTIME_DELIVERIES
        )
        if (
            self.optional_runtime_delivery not in OPTIONAL_RUNTIME_DELIVERIES
            or len(targets) != len(self.optional_runtime_platform_deliveries)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError(f"Diffusers execution profile {self.id!r} has invalid optional-runtime delivery targets.")

    @property
    def operation_recipe(self) -> bool:
        """Exact operation selection, not a second legacy model/Auto owner."""
        return self.execution_path == "modular-diffusers" and self.model_type != self.pipeline_class

    @property
    def backend_path(self) -> str:
        """Return the legacy combined loader key from the explicit target."""

        return f"{self.loader_module}.{self.loader_action}"

    def optional_runtime_delivery_for_target(
        self,
        *,
        platform_name: str | None = None,
        machine: str | None = None,
    ) -> str:
        """Resolve reviewed delivery for one explicit OS/architecture target."""

        if not self.optional_runtime_platform_deliveries:
            return self.optional_runtime_delivery
        selected_platform, selected_machine = optional_runtime_target(
            platform_name=platform_name,
            machine=machine,
        )
        matches = tuple(
            delivery
            for target_platform, target_machine, delivery in self.optional_runtime_platform_deliveries
            if target_platform == selected_platform and target_machine == selected_machine
        )
        return matches[0] if len(matches) == 1 else "invalid"

    def optional_runtime_profile_ids_for_target(
        self,
        *,
        platform_name: str | None = None,
        machine: str | None = None,
    ) -> tuple[str, ...]:
        """Resolve exact profile IDs from the reviewed target delivery table."""

        if not self.optional_runtime_profiles:
            return ()
        if not self.optional_runtime_platform_deliveries:
            return self.optional_runtime_profiles
        if self.optional_runtime_profiles != (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,):
            return self.optional_runtime_profiles
        selected_platform, selected_machine = optional_runtime_target(
            platform_name=platform_name,
            machine=machine,
        )
        matches = tuple(
            profile_ids
            for target_platform, target_machine, _delivery, profile_ids in OPTIONAL_RUNTIME_PLATFORM_CONTRACTS
            if target_platform == selected_platform and target_machine == selected_machine
        )
        return matches[0] if len(matches) == 1 else ()

    def to_public_dict(
        self,
        *,
        observe_optional_runtime: bool = False,
        optional_runtime_catalog_resolver=None,
        platform_name: str | None = None,
        machine: str | None = None,
    ) -> dict:
        # Static inventories may select a reference target. Installed-runtime
        # observations describe this process only, never another platform.
        if observe_optional_runtime and (platform_name is not None or machine is not None):
            raise ValueError("Runtime observations cannot use an explicit target")
        data = asdict(self)
        data.pop('lora_loadable_components')
        data.pop("adapter_authoring")
        data.pop("component_lora_declaration")
        if self.required_diffusers_provider is None:
            data.pop("required_diffusers_provider")
        if self.replaces_private_authoring_profile is None:
            data.pop('replaces_private_authoring_profile')
        public = {key: list(value) if isinstance(value, tuple) else value for key, value in data.items()}
        if self.required_diffusers_provider is not None:
            from modiff.studio_execution_specs import studio_operation_authoring_selections
            recipes = studio_operation_authoring_selections([public])
            if recipes:
                public['authoringRecipes'] = recipes
        if self.adapter_authoring is not None:
            public["adapterAuthoring"] = self.adapter_authoring.to_public_dict()
        public["optional_runtime_delivery"] = self.optional_runtime_delivery_for_target(
            platform_name=platform_name, machine=machine,
        )
        public["optional_runtime_profiles"] = list(self.optional_runtime_profile_ids_for_target(
            platform_name=platform_name, machine=machine,
        ))
        public["optional_runtime_platform_deliveries"] = [
            {"platform": platform_name, "machine": machine, "delivery": delivery}
            for platform_name, machine, delivery in self.optional_runtime_platform_deliveries
        ]
        if self.expert_cuda_policy:
            public["expert_cuda_policy"] = {
                **public["expert_cuda_policy"],
                "blocked_dtypes": list(self.expert_cuda_policy.blocked_dtypes),
                "quantized_resident_vram_bytes": [
                    list(item) for item in self.expert_cuda_policy.quantized_resident_vram_bytes
                ],
            }
        else:
            public.pop("expert_cuda_policy")
        if not self.expert_quantization_policy:
            public.pop("expert_quantization_policy")
        elif self.expert_quantization_policy.preserve_modules:
            public["expert_quantization_policy"]["preserve_modules"] = list(self.expert_quantization_policy.preserve_modules)
        else:
            public["expert_quantization_policy"].pop("preserve_modules")
        if not self.expert_quantization_modes:
            public.pop("expert_quantization_modes")
        if not self.expert_mps_policy:
            public.pop("expert_mps_policy")
        public["backend_path"] = self.backend_path
        if self.operation_recipe:
            public["operation_recipe"] = True
        if observe_optional_runtime:
            # Lazy to keep the declarative profile module independent of
            # overlay storage during registry import.
            from modiff.optional_runtime_execution import (
                optional_runtime_requirement_for_profiles as observed_requirement,
            )

            requirement = observed_requirement(
                (self,),
                catalog_resolver=optional_runtime_catalog_resolver,
            )
        else:
            requirement = optional_runtime_requirement_for_profiles(
                (self,), platform_name=platform_name, machine=machine,
            )
        public["optionalRuntimeRequirement"] = requirement
        if requirement["reason"] == "reviewed_base_diffusers":
            # The source identity covered by saved workflow hashes stays
            # unchanged. Delivery reflects the reviewed running distribution.
            public["optional_runtime_delivery"] = requirement["delivery"]
        return public


DIFFUSERS_EXECUTION_PROFILES: dict[str, DiffusersExecutionProfile] = {
    "custom-modular:reviewed-loader": DiffusersExecutionProfile(
        id="custom-modular:reviewed-loader",
        model_type="DummyCustomPipeline",
        modes=("reviewed_repository",),
        loader_module="modules.ModularDiffusers",
        loader_action="ModelsLoader",
        execution_path="modular-diffusers",
        pipeline_class="DummyCustomPipeline",
        default_repo="",
        fallback_repo=None,
        quantizable_components=(),
        default_quantized_components=(),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_GROUP_DISK,),
        max_low_memory_side=None,
        max_low_memory_steps=None,
        live_proof=False,
        public=False,
    ),
    "custom-modular:reviewed-block": DiffusersExecutionProfile(
        id="custom-modular:reviewed-block",
        model_type="DummyCustomPipeline",
        modes=("reviewed_repository",),
        loader_module="modules.ModularDiffusers",
        loader_action="DynamicBlockNode",
        execution_path="dynamic-modular",
        pipeline_class="DummyCustomPipeline",
        default_repo="",
        fallback_repo=None,
        quantizable_components=(),
        default_quantized_components=(),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_GROUP_DISK,),
        max_low_memory_side=None,
        max_low_memory_steps=None,
        live_proof=False,
        public=False,
    ),
    "z-image:auto": DiffusersExecutionProfile(
        id="z-image:auto",
        model_type="ZImageModularPipeline",
        modes=("text_to_image",),
        loader_module="modules.DiffusersImage",
        loader_action="LoadPipeline",
        execution_path="direct-diffusers-image",
        pipeline_class="ZImagePipeline",
        default_repo="Tongyi-MAI/Z-Image-Turbo",
        fallback_repo=None,
        quantizable_components=(),
        default_quantized_components=(),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_MODEL_CPU, OFFLOAD_MODE_GROUP_DISK),
        max_low_memory_side=1024,
        max_low_memory_steps=8,
        live_proof=False,
    ),
    "qwen-image:t2i-direct": DiffusersExecutionProfile(
        id="qwen-image:t2i-direct",
        model_type="QwenImageModularPipeline",
        modes=("text_to_image",),
        loader_module="modules.DiffusersImage",
        loader_action="LoadPipeline",
        execution_path="direct-diffusers-image",
        pipeline_class="QwenImagePipeline",
        default_repo=QWEN_IMAGE_2512_REPO,
        fallback_repo=QWEN_IMAGE_2512_PREQUANTIZED_REPO,
        quantizable_components=("transformer", "text_encoder"),
        default_quantized_components=(),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_SEQUENTIAL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_MODEL_CPU, OFFLOAD_MODE_SEQUENTIAL_CPU, OFFLOAD_MODE_GROUP_DISK),
        max_low_memory_side=1328,
        max_low_memory_steps=50,
        live_proof=False,
    ),
    "qwen-image:modular": DiffusersExecutionProfile(
        id="qwen-image:modular",
        model_type="QwenImageModularPipeline",
        modes=("control_image",),
        loader_module="modules.ModularDiffusers",
        loader_action="ModelsLoader",
        execution_path="modular-diffusers",
        pipeline_class="QwenImageModularPipeline",
        lora_loadable_components=("transformer",),
        default_repo=QWEN_IMAGE_2512_REPO,
        fallback_repo=None,
        quantizable_components=("transformer", "text_encoder"),
        default_quantized_components=("transformer", "text_encoder"),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_GROUP_DISK,),
        max_low_memory_side=768,
        max_low_memory_steps=28,
        live_proof=False,
    ),
    "qwen-edit:direct-inpaint": DiffusersExecutionProfile(
        id="qwen-edit:direct-inpaint",
        model_type="QwenImageEditModularPipeline",
        modes=("inpaint", "outpaint"),
        loader_module="modules.DiffusersImage",
        loader_action="LoadPipeline",
        execution_path="direct-diffusers-image",
        pipeline_class="QwenImageEditInpaintPipeline",
        default_repo="Qwen/Qwen-Image-Edit",
        fallback_repo=None,
        quantizable_components=("transformer", "text_encoder"),
        default_quantized_components=("transformer", "text_encoder"),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_SEQUENTIAL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_MODEL_CPU, OFFLOAD_MODE_SEQUENTIAL_CPU, OFFLOAD_MODE_GROUP_DISK),
        max_low_memory_side=768,
        max_low_memory_steps=24,
        live_proof=False,
    ),
    "qwen-edit:modular": DiffusersExecutionProfile(
        id="qwen-edit:modular",
        model_type="QwenImageEditModularPipeline",
        modes=("edit_image",),
        loader_module="modules.ModularDiffusers",
        loader_action="ModelsLoader",
        execution_path="modular-diffusers",
        pipeline_class="QwenImageEditModularPipeline",
        lora_loadable_components=("transformer",),
        default_repo="Qwen/Qwen-Image-Edit",
        fallback_repo=None,
        quantizable_components=("transformer", "text_encoder"),
        default_quantized_components=("transformer", "text_encoder"),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_GROUP_DISK,),
        max_low_memory_side=768,
        max_low_memory_steps=24,
        live_proof=False,
    ),
    "qwen-edit-plus:modular": DiffusersExecutionProfile(
        id="qwen-edit-plus:modular",
        model_type="QwenImageEditPlusModularPipeline",
        modes=("edit_image", "multi_image_reference_edit"),
        loader_module="modules.ModularDiffusers",
        loader_action="ModelsLoader",
        execution_path="modular-diffusers",
        pipeline_class="QwenImageEditPlusModularPipeline",
        lora_loadable_components=("transformer",),
        default_repo="Qwen/Qwen-Image-Edit-2511",
        fallback_repo=None,
        quantizable_components=("transformer", "text_encoder"),
        default_quantized_components=("transformer", "text_encoder"),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_GROUP_DISK,),
        max_low_memory_side=768,
        max_low_memory_steps=24,
        live_proof=False,
    ),
    "qwen-layered:modular": DiffusersExecutionProfile(
        id="qwen-layered:modular",
        model_type="QwenImageLayeredModularPipeline",
        modes=("layer_decomposition",),
        loader_module="modules.ModularDiffusers",
        loader_action="ModelsLoader",
        execution_path="modular-diffusers",
        pipeline_class="QwenImageLayeredModularPipeline",
        lora_loadable_components=("transformer",),
        default_repo="Qwen/Qwen-Image-Layered",
        fallback_repo=None,
        quantizable_components=("transformer", "text_encoder"),
        default_quantized_components=("transformer", "text_encoder"),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_GROUP_DISK,),
        max_low_memory_side=768,
        max_low_memory_steps=30,
        live_proof=False,
    ),
    "wan-vace:direct": DiffusersExecutionProfile(
        id="wan-vace:direct",
        model_type="WanVACEPipeline",
        modes=(
            "text_to_video",
            "video_inpaint",
            "video_outpaint",
            "control_to_video",
        ),
        loader_module="modules.DiffusersVideo",
        loader_action="LoadPipeline",
        execution_path="direct-wan-vace",
        pipeline_class="WanVACEPipeline",
        default_repo="Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        fallback_repo=None,
        quantizable_components=(),
        default_quantized_components=(),
        supported_offload_modes=(
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_SEQUENTIAL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ),
        retry_offload_modes=(OFFLOAD_MODE_GROUP_CPU, OFFLOAD_MODE_GROUP_DISK),
        max_low_memory_side=832,
        max_low_memory_steps=24,
        live_proof=False,
    ),
}

def _execution_profile_from_definition(definition: dict) -> DiffusersExecutionProfile:
    values = dict(definition)
    if "adapter_authoring" in values:
        declaration = values["adapter_authoring"]
        if not isinstance(declaration, dict):
            raise ValueError("Adapter authoring declarations must be explicit policy records.")
        try:
            values["adapter_authoring"] = AdapterAuthoringPolicy(**declaration)
        except TypeError as exc:
            raise ValueError("Invalid reviewed adapter authoring policy fields.") from exc
    return DiffusersExecutionProfile(**values)


DIFFUSERS_EXECUTION_PROFILES.update(
    {
        profile_id: _execution_profile_from_definition(definition)
        for profile_id, definition in studio_execution_profile_definitions().items()
    }
)

for profile_id, fp8_mode in (("flux-dev:modular", "quanto_float8"), ("flux-kontext:modular", "torchao_float8")):
    DIFFUSERS_EXECUTION_PROFILES[profile_id] = replace(
        DIFFUSERS_EXECUTION_PROFILES[profile_id],
        expert_quantization_policy=PackedDiskQuantizationPolicy(fp8_mode),
    )

for profile_id in (
    "qwen-image:t2i-direct",
    "qwen-image:img2img-direct",
    "qwen-image:inpaint-direct",
    "qwen-image:modular",
    "qwen-edit:direct-inpaint",
    "qwen-edit:modular",
    "qwen-edit-plus:modular",
    "qwen-layered:modular",
    "qwen-image-controlnet:direct",
    "qwen-image-layered:direct",
    "qwen-image-edit:direct",
    "qwen-image-edit-plus:direct",
):
    DIFFUSERS_EXECUTION_PROFILES[profile_id] = replace(
        DIFFUSERS_EXECUTION_PROFILES[profile_id],
        expert_cuda_policy=QWEN_EXPERT_CUDA_POLICY,
        expert_quantization_policy=(
            QWEN_LAYERED_EXPERT_QUANTIZATION_POLICY if profile_id == "qwen-layered:modular"
            else QWEN_EXPERT_QUANTIZATION_POLICY
        ),
        expert_quantization_modes=("bnb_4bit",),
        expert_mps_policy=(
            MPS_UNQUALIFIED_WITH_Z_IMAGE_FALLBACK_POLICY
            if profile_id == "qwen-image:t2i-direct"
            else MPS_UNQUALIFIED_POLICY
        ),
    )

for profile_id in (
    "janus-pro-1b:direct",
    "wan-vace:direct",
    "wan-22-image-to-video:direct",
    "wan-22-ti2v-5b:direct",
    "wan-22-ti2v-5b:image-direct:v1",
    "wan-text-to-video:direct",
    "wan-video-to-video:direct",
    "ltx-video:direct",
):
    DIFFUSERS_EXECUTION_PROFILES[profile_id] = replace(
        DIFFUSERS_EXECUTION_PROFILES[profile_id],
        expert_mps_policy=MPS_UNQUALIFIED_POLICY,
    )

DIFFUSERS_EXECUTION_PROFILES["z-image:auto"] = replace(
    DIFFUSERS_EXECUTION_PROFILES["z-image:auto"],
    expert_mps_policy=MPS_EXPERIMENTAL_POLICY,
)

# Historical execution IDs remain valid, but ordinary model libraries now ship
# with the application. Only profiles with additional optional packages retain
# an overlay requirement; old saved workflow identities need no rewrite.
BASE_MODEL_RUNTIME_PROFILE_IDS = frozenset({
    TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
    TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
    TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID,
})
for profile_id, profile in tuple(DIFFUSERS_EXECUTION_PROFILES.items()):
    if profile.optional_runtime_profiles and set(profile.optional_runtime_profiles).issubset(BASE_MODEL_RUNTIME_PROFILE_IDS):
        DIFFUSERS_EXECUTION_PROFILES[profile_id] = replace(
            profile,
            optional_runtime_profiles=(),
            optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_BASE,
            optional_runtime_platform_deliveries=(),
        )
    elif (profile.required_diffusers_provider is not None
          or profile.optional_runtime_profiles == (COSMOS_SAFETY_RUNTIME_PROFILE_ID,)):
        # Mandatory providers and safety are never supplied by the native base.
        # Unsupported targets remain blocked by their overlay qualification.
        DIFFUSERS_EXECUTION_PROFILES[profile_id] = replace(
            profile,
            optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
            optional_runtime_platform_deliveries=tuple(
                (platform_name, machine, OPTIONAL_RUNTIME_DELIVERY_OVERLAY)
                for platform_name, machine, _delivery in OPTIONAL_RUNTIME_PLATFORM_DELIVERIES
            ),
        )
    elif profile.optional_runtime_profiles:
        DIFFUSERS_EXECUTION_PROFILES[profile_id] = replace(
            profile,
            optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
            optional_runtime_platform_deliveries=OPTIONAL_RUNTIME_PLATFORM_DELIVERIES,
        )

SDXL_BASE_REPO = "stabilityai/stable-diffusion-xl-base-1.0"

EXPERIMENTAL_DIFFUSERS_PIPELINES = []


# These adapters have a reviewed generic loader/action contract, but no Auto
# execution profile or public template.  Keep that distinction explicit: a
# contract-only capability lets Expert clients discover the exact backend
# class, modes, repository, and input shape without making the pair eligible
# for Auto selection or presenting static/mock evidence as live qualification.
#
# The registry tests compare this table with the task-module adapter maps and
# the immutable artifact catalog.  A new class therefore cannot be published
# here by copying a Diffusers name alone.
CONTRACT_ONLY_DIFFUSERS_PIPELINES = ()


_CONTRACT_ONLY_BACKEND_PATHS = {
    "image": "modules.DiffusersImage.LoadPipeline",
    "video": "modules.DiffusersVideo.LoadPipeline",
    "audio": "modules.DiffusersAudio.LoadPipeline",
}

_CONTRACT_ONLY_INPUT_CONTRACTS = {
    "edit_image": {"requiredImages": ["referenceImages"]},
    "multi_image_reference_edit": {"requiredImages": ["referenceImages"]},
    "inpaint": {"requiredImages": ["referenceImages", "maskImage"]},
    "outpaint": {"requiredImages": ["referenceImages"]},
    "image_to_video": {"requiredImages": ["referenceImages"]},
    "video_to_video": {"requiredVideos": ["sourceVideo"]},
    "reference_to_video": {"requiredImages": ["referenceImages"]},
    "character_animate": {
        "requiredImages": ["referenceImages"],
        "requiredVideos": ["poseVideo", "faceVideo"],
    },
    "character_replace": {
        "requiredImages": ["referenceImages"],
        "requiredVideos": ["poseVideo", "faceVideo", "backgroundVideo", "maskVideo"],
    },
}


def _contract_only_pipeline_capability(
    pipeline_class: str,
    media_kind: str,
    default_repo: str,
    modes: tuple[str, ...],
) -> dict:
    revision = require_catalog_revision(default_repo)
    return {
        "modelType": pipeline_class,
        "label": pipeline_class,
        "mediaKind": media_kind,
        "defaultRepo": default_repo,
        "pipelineClasses": [pipeline_class],
        "backendPath": _CONTRACT_ONLY_BACKEND_PATHS[media_kind],
        "executionKind": "standard",
        "runnableModes": list(modes),
        "inputContracts": {
            mode: dict(_CONTRACT_ONLY_INPUT_CONTRACTS[mode])
            for mode in modes
            if mode in _CONTRACT_ONLY_INPUT_CONTRACTS
        },
        "qualificationStatus": "contract_only",
        "revisionCandidates": [revision],
        "autoEligible": False,
        "templateEligible": False,
        "galleryEligible": False,
    }


EXPERIMENTAL_DIFFUSERS_PIPELINES.extend(
    _contract_only_pipeline_capability(*contract) for contract in CONTRACT_ONLY_DIFFUSERS_PIPELINES
)


def _contract_only_modular_capability(specification) -> dict:
    workflow_contract = reviewed_modular_workflow_contract(specification.class_name)
    return {
        "modelType": specification.class_name,
        "label": specification.label,
        "mediaKind": specification.batch,
        "pipelineClasses": [specification.class_name],
        "backendPath": "modules.ModularDiffusers.ModelsLoader",
        "executionKind": "modular",
        "runnableModes": [],
        "upstreamWorkflows": [workflow["taskId"] for workflow in workflow_contract["workflows"]],
        "workflowContractSchemaVersion": workflow_contract["schemaVersion"],
        "contractBatch": specification.batch,
        "qualificationStatus": "contract_only",
        "expertVisible": True,
        "autoEligible": False,
        "templateEligible": False,
        "galleryEligible": False,
        "optionalRuntimeProfileIds": [],
    }


EXPERIMENTAL_DIFFUSERS_PIPELINES.extend(
    _contract_only_modular_capability(specification) for specification in CURRENT_PIN_CONTRACT_ONLY_MODULAR_PIPELINES
)


def optional_runtime_requirement_for_profiles(
    profiles: tuple[DiffusersExecutionProfile, ...] | list[DiffusersExecutionProfile],
    *,
    platform_name: str | None = None,
    machine: str | None = None,
) -> dict:
    """Describe whether selected execution profiles require an overlay now.

    This helper is declarative and deliberately does not inspect installed
    distributions or managed overlay state.  Runtime observations are added by
    :mod:`modiff.optional_runtime_execution` only for ``optional_overlay``
    delivery.
    """

    selected = tuple(profiles)
    profile_ids: list[str] = []
    invalid_profile_ids = False
    deliveries: set[str] = set()
    execution_profile_ids: list[str] = []
    base_profile_with_optional_ids = False
    for profile in selected:
        if isinstance(profile.id, str) and _EXECUTION_PROFILE_ID_PATTERN.fullmatch(profile.id):
            if profile.id in execution_profile_ids:
                invalid_profile_ids = True
            else:
                execution_profile_ids.append(profile.id)
        else:
            invalid_profile_ids = True
        delivery = profile.optional_runtime_delivery_for_target(
            platform_name=platform_name,
            machine=machine,
        )
        if delivery not in OPTIONAL_RUNTIME_DELIVERIES:
            deliveries.add("invalid")
        else:
            deliveries.add(delivery)
        valid_ids_for_profile = 0
        profile_seen_ids: set[str] = set()
        for raw_profile_id in profile.optional_runtime_profile_ids_for_target(
            platform_name=platform_name,
            machine=machine,
        ):
            if (
                not isinstance(raw_profile_id, str)
                or not _OPTIONAL_RUNTIME_PROFILE_ID_PATTERN.fullmatch(raw_profile_id)
                or raw_profile_id in profile_seen_ids
            ):
                invalid_profile_ids = True
                continue
            profile_id = raw_profile_id
            profile_seen_ids.add(profile_id)
            valid_ids_for_profile += 1
            if profile_id not in profile_ids:
                profile_ids.append(profile_id)
        if delivery == OPTIONAL_RUNTIME_DELIVERY_BASE and valid_ids_for_profile:
            base_profile_with_optional_ids = True

    requires_overlay = OPTIONAL_RUNTIME_DELIVERY_OVERLAY in deliveries
    contract_invalid = bool(
        invalid_profile_ids
        or len(profile_ids) > 32
        or len(execution_profile_ids) > 32
        or "invalid" in deliveries
        or (requires_overlay and base_profile_with_optional_ids)
        or (requires_overlay and not profile_ids)
    )
    if contract_invalid:
        delivery = OPTIONAL_RUNTIME_DELIVERY_OVERLAY
        required_now = True
        state = "unavailable"
        reason = "execution_profile_contract_invalid"
    elif requires_overlay:
        delivery = OPTIONAL_RUNTIME_DELIVERY_OVERLAY
        required_now = True
        state = "unavailable"
        reason = "optional_runtime_status_required"
    else:
        delivery = OPTIONAL_RUNTIME_DELIVERY_BASE
        required_now = False
        state = "base_satisfied"
        reason = "base_runtime_contract" if profile_ids else "no_optional_runtime_required"

    return {
        "schemaVersion": OPTIONAL_RUNTIME_REQUIREMENT_SCHEMA_VERSION,
        "delivery": delivery,
        "requiredNow": required_now,
        "profileIds": profile_ids[:32],
        "executionProfileIds": execution_profile_ids[:32],
        "state": state,
        "reason": reason,
    }


def execution_profiles_for_execution(
    model_type: str,
    mode: str | None = None,
) -> tuple[DiffusersExecutionProfile, ...]:
    """Resolve declared profiles for one backend-owned model/mode pair."""

    normalized_model_type = str(model_type or "").strip()
    normalized_mode = str(mode or "").strip()
    from modiff.studio_execution_specs import studio_public_authoring_replacements
    replaced = studio_public_authoring_replacements()
    return tuple(
        profile
        for profile in DIFFUSERS_EXECUTION_PROFILES.values()
        if profile.id not in replaced and not profile.operation_recipe
        and profile.model_type == normalized_model_type and (not normalized_mode or normalized_mode in profile.modes)
    )


def optional_runtime_requirement_for_execution(
    model_type: str,
    mode: str | None = None,
) -> dict:
    """Return declarative optional-runtime delivery for one exact pair."""

    return optional_runtime_requirement_for_profiles(execution_profiles_for_execution(model_type, mode))


def resolve_execution_profiles_for_loader(
    module: str,
    action: str,
    values: dict,
) -> tuple[tuple[DiffusersExecutionProfile, ...], str | None]:
    """Resolve an executable loader from authoritative node parameters.

    The returned reason is non-``None`` when the loader belongs to a declared
    Diffusers backend path but its exact execution profile cannot be proven.
    Base delivery intentionally tolerates that legacy/Expert ambiguity.  Once a
    relevant profile selects ``optional_overlay``, the execution guard treats
    the same reason as a fail-closed contract blocker.
    """

    backend_path = f"{str(module or '').strip()}.{str(action or '').strip()}"
    backend_profiles = tuple(
        profile for profile in DIFFUSERS_EXECUTION_PROFILES.values() if profile.backend_path == backend_path
    )
    if not backend_profiles:
        return (), None
    if not isinstance(values, dict):
        return backend_profiles, "loader_parameters_invalid"

    def selected_optional_runtime(profiles: tuple[DiffusersExecutionProfile, ...]):
        quantization_mode = values.get("quantization_mode")
        if quantization_mode != "quanto_float8":
            return profiles
        return tuple(
            replace(
                profile,
                optional_runtime_profiles=(TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,),
                optional_runtime_delivery=OPTIONAL_RUNTIME_DELIVERY_OVERLAY,
                optional_runtime_platform_deliveries=(),
            )
            if quantization_mode in profile.expert_quantization_modes
            else profile
            for profile in profiles
        )

    raw_execution_profile_id = values.get("execution_profile_id")
    if raw_execution_profile_id not in (None, ""):
        if (
            not isinstance(raw_execution_profile_id, str)
            or raw_execution_profile_id != raw_execution_profile_id.strip()
        ):
            return selected_optional_runtime(backend_profiles), "loader_execution_profile_invalid"
        exact_profile = next(
            (profile for profile in backend_profiles if profile.id == raw_execution_profile_id),
            None,
        )
        if exact_profile is None:
            return selected_optional_runtime(backend_profiles), "loader_execution_profile_unregistered"

        identity_key = "model_type" if action == "ModelsLoader" else "pipeline_class"
        raw_identity = "DummyCustomPipeline" if action == "DynamicBlockNode" else values.get(identity_key)
        identity = raw_identity.strip() if isinstance(raw_identity, str) else ""
        expected_identity = exact_profile.pipeline_class
        if not identity:
            return selected_optional_runtime((exact_profile,)), "loader_identity_missing"
        if identity != expected_identity:
            return selected_optional_runtime((exact_profile,)), "loader_execution_profile_mismatch"

        raw_mode = values.get("mode")
        if raw_mode is not None:
            if not isinstance(raw_mode, str) or not raw_mode.strip():
                return selected_optional_runtime((exact_profile,)), "loader_mode_invalid"
            if raw_mode.strip() not in exact_profile.modes:
                return selected_optional_runtime((exact_profile,)), "loader_execution_profile_mismatch"

        raw_repository = values.get("model_id") or values.get("repo_id")
        if isinstance(raw_repository, str):
            repository = raw_repository.strip()
            repository_source = "hub"
        elif (
            isinstance(raw_repository, dict)
            and set(raw_repository).issubset({"source", "value"})
            and raw_repository.get("source") in {"hub", "local"}
            and isinstance(raw_repository.get("value"), str)
        ):
            repository = raw_repository["value"].strip()
            repository_source = raw_repository["source"]
        else:
            repository = ""
            repository_source = ""
        workflow_repositories = ()
        if exact_profile.execution_path == "modular-diffusers":
            from modiff.modular_workflow_contracts import PINNED_MODULAR_WORKFLOW_REPOSITORY_VARIANTS

            workflow_repositories = PINNED_MODULAR_WORKFLOW_REPOSITORY_VARIANTS.get(
                (exact_profile.pipeline_class, values.get("workflow_id")), (),
            )
        if repository and repository_source == "hub" and repository not in {
            exact_profile.default_repo,
            exact_profile.fallback_repo,
            *exact_profile.compatible_repos,
            *workflow_repositories,
        }:
            return selected_optional_runtime((exact_profile,)), "loader_execution_profile_mismatch"
        return selected_optional_runtime((exact_profile,)), None

    identity_key = "model_type" if action == "ModelsLoader" else "pipeline_class"
    raw_identity = "DummyCustomPipeline" if action == "DynamicBlockNode" else values.get(identity_key)
    identity = raw_identity.strip() if isinstance(raw_identity, str) else ""
    if not identity:
        return selected_optional_runtime(backend_profiles), "loader_identity_missing"

    matching = tuple(
        profile
        for profile in backend_profiles
        if profile.pipeline_class == identity
        # PAG is a guidance recipe over the same SDXL model owner, selected by
        # its ordinary Guider/Layers nodes, not a second copy of the weights.
        and not (action == "ModelsLoader" and profile.id == "sdxl-pag:modular")
    )
    if not matching:
        return selected_optional_runtime(backend_profiles), "loader_selection_unregistered"
    if len(matching) == 1:
        return selected_optional_runtime(matching), None

    # A retained private compatibility alias must not make a current public
    # loader ambiguous. Explicit IDs above still select that exact old route.
    # Keep sole private/custom loaders: visibility is not execution permission.
    public_matching = tuple(profile for profile in matching if profile.public)
    if public_matching:
        matching = public_matching
        if len(matching) == 1:
            return selected_optional_runtime(matching), None

    raw_mode = values.get("mode")
    if raw_mode is not None:
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return selected_optional_runtime(matching), "loader_mode_invalid"
        mode = raw_mode.strip()
        mode_matches = tuple(profile for profile in matching if mode in profile.modes)
        if not mode_matches:
            return selected_optional_runtime(matching), "loader_mode_unregistered"
        matching = mode_matches
        if len(matching) == 1:
            return selected_optional_runtime(matching), None

    raw_repository = values.get("model_id") or values.get("repo_id")
    if isinstance(raw_repository, str):
        repository = raw_repository.strip()
        repository_source = "hub"
    elif (
        isinstance(raw_repository, dict)
        and set(raw_repository).issubset({"source", "value"})
        and raw_repository.get("source") in {"hub", "local"}
        and isinstance(raw_repository.get("value"), str)
    ):
        repository = raw_repository["value"].strip()
        repository_source = raw_repository["source"]
    else:
        repository = ""
        repository_source = ""
    if repository and repository_source == "hub":
        repository_matches = tuple(
            profile
            for profile in matching
            if repository in {profile.default_repo, profile.fallback_repo, *profile.compatible_repos}
        )
        if len(repository_matches) == 1:
            return selected_optional_runtime(repository_matches), None

    return selected_optional_runtime(matching), "loader_profile_ambiguous"


def public_experimental_pipelines(
    *,
    observe_optional_runtime: bool = False,
    optional_runtime_catalog_resolver=None,
) -> list[dict]:
    parameter_aliases = {
        "modelRepository": ["model_id", "model", "repo"],
        "guidanceScale": ["guidance_scale", "true_cfg_scale", "guidance"],
        "steps": ["num_inference_steps", "steps"],
        "sourceImage": ["image", "reference_images"],
        "maskImage": ["mask_image", "mask"],
        "controlImage": ["control_image", "conditioning_image"],
    }
    public_pipelines = []
    for pipeline in EXPERIMENTAL_DIFFUSERS_PIPELINES:
        profile_ids = pipeline.get("executionProfileIds", [])
        execution_profiles = [
            DIFFUSERS_EXECUTION_PROFILES[profile_id].to_public_dict(
                observe_optional_runtime=observe_optional_runtime,
                optional_runtime_catalog_resolver=optional_runtime_catalog_resolver,
            )
            for profile_id in profile_ids
            if profile_id in DIFFUSERS_EXECUTION_PROFILES
        ]
        if len(execution_profiles) != len(profile_ids):
            # A dangling profile reference must never leave a mode looking
            # runnable. Tests make this branch a permanent registry invariant.
            execution_profiles = []
            runnable_modes = []
            pipeline_classes = []
            backend_path = None
            qualification_status = "invalid_contract"
        elif execution_profiles:
            runnable_modes = list(dict.fromkeys(mode for profile in execution_profiles for mode in profile["modes"]))
            pipeline_classes = list(dict.fromkeys(profile["pipeline_class"] for profile in execution_profiles))
            backend_paths = {profile["backend_path"] for profile in execution_profiles}
            backend_path = next(iter(backend_paths)) if len(backend_paths) == 1 else None
            qualification_status = pipeline.get("qualificationStatus", "unqualified")
        else:
            runnable_modes = list(pipeline["runnableModes"])
            pipeline_classes = list(pipeline["pipelineClasses"])
            backend_path = pipeline.get("backendPath")
            qualification_status = pipeline.get("qualificationStatus", "unqualified")

        optional_runtime_profile_ids = list(
            dict.fromkeys(
                profile_id
                for profile in execution_profiles
                for profile_id in profile.get("optional_runtime_profiles", [])
            )
        )
        if not optional_runtime_profile_ids and not execution_profiles:
            optional_runtime_profile_ids = list(
                pipeline["optionalRuntimeProfileIds"]
                if "optionalRuntimeProfileIds" in pipeline
                else (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,)
            )
        selected_profile_contracts = tuple(
            DIFFUSERS_EXECUTION_PROFILES[profile_id]
            for profile_id in profile_ids
            if profile_id in DIFFUSERS_EXECUTION_PROFILES
        )
        if observe_optional_runtime and selected_profile_contracts:
            from modiff.optional_runtime_execution import (
                optional_runtime_requirement_for_profiles as observed_requirement,
            )

            optional_runtime_requirement = observed_requirement(
                selected_profile_contracts,
                catalog_resolver=optional_runtime_catalog_resolver,
            )
        else:
            optional_runtime_requirement = optional_runtime_requirement_for_profiles(selected_profile_contracts)

        public_pipelines.append(
            {
                **pipeline,
                "pipelineClasses": pipeline_classes,
                "backendPath": backend_path,
                "runnableModes": runnable_modes,
                "schemaVersion": 2,
                "supportTier": "experimental",
                "executionProfiles": execution_profiles,
                "inputContracts": dict(pipeline.get("inputContracts", {})),
                "unsupportedModes": {
                    mode: dict(contract) for mode, contract in pipeline.get("unsupportedModes", {}).items()
                },
                "parameterAliases": parameter_aliases,
                "defaults": dict(pipeline.get("defaults", {})),
                "artifactCandidates": [pipeline["defaultRepo"]] if pipeline.get("defaultRepo") else [],
                "revisionCandidates": list(pipeline.get("revisionCandidates", [])),
                "quantizationSupport": dict(
                    pipeline.get(
                        "quantizationSupport",
                        {"defaultMode": "none", "components": [], "offloadModes": []},
                    )
                ),
                "qualificationStatus": qualification_status,
                "optionalRuntimeProfileIds": optional_runtime_profile_ids,
                "optionalRuntimeProfiles": public_optional_runtime_profiles(optional_runtime_profile_ids),
                **({"optionalRuntimeRequirement": optional_runtime_requirement} if execution_profiles else {}),
            }
        )
    return public_pipelines


def public_execution_profiles(
    *,
    observe_optional_runtime: bool = False,
    optional_runtime_catalog_resolver=None,
    platform_name: str | None = None,
    machine: str | None = None,
) -> list[dict]:
    return [
        profile.to_public_dict(
            observe_optional_runtime=observe_optional_runtime,
            optional_runtime_catalog_resolver=optional_runtime_catalog_resolver,
            platform_name=platform_name,
            machine=machine,
        )
        for profile in DIFFUSERS_EXECUTION_PROFILES.values()
        if profile.public
    ]


def optional_runtime_profile_ids_for_execution(
    model_type: str,
    mode: str | None = None,
    *,
    platform_name: str | None = None,
    machine: str | None = None,
) -> tuple[str, ...]:
    """Resolve optional runtime IDs for one declared model/mode pair."""

    profile_ids: list[str] = []
    for profile in execution_profiles_for_execution(model_type, mode):
        for profile_id in profile.optional_runtime_profile_ids_for_target(
            platform_name=platform_name,
            machine=machine,
        ):
            if profile_id not in profile_ids:
                profile_ids.append(profile_id)
    return tuple(profile_ids)
