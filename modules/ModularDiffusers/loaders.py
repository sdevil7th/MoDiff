# Derived from cubiq/Mellon@5fd242921d13bff9fb03f4de405fdd39c2335e1f; modified by MoDiff.
import logging
import hashlib
import json
import importlib
import re
import threading
import traceback
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import ComponentSpec, ModularPipeline
from diffusers.utils import logging as diffusers_logging
from huggingface_hub import _CACHED_NO_EXIST, get_hf_file_metadata, hf_hub_download, hf_hub_url, try_to_load_from_cache
from huggingface_hub import constants as hub_constants
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError

from modiff.NodeBase import NodeBase
from modiff.diffusers_offload_modes import packed_transformer_disk_provider, validate_disk_quantizers
from modiff.diffusers_packed_disk import fp8_config, prepare_packed_transformer, supports_packed_disk
from modiff.auxiliary_lora import (
    ResolvedLoraDescriptor,
    reviewed_scheduler_effective_config,
    resolve_lora_descriptors,
    scheduler_override_contract,
)
from modiff.diffusers_offload import (
    DEFAULT_GROUP_COMPONENTS,
    OFFLOAD_MODE_GROUP_CPU,
    OFFLOAD_MODE_GROUP_DISK,
    OFFLOAD_MODE_MODEL_CPU,
    OFFLOAD_MODE_NONE,
    apply_component_group_offload,
    apply_model_offload,
    assert_components_manager_offload_ownership,
    configure_components_manager_offload,
    normalize_offload_mode,
    offload_mode_param,
)
from modiff.model_artifact_catalog import catalog_repository_pin, pipeline_layout_issue, require_catalog_revision, resolve_model_revision
from modiff.modular_workflow_discovery import reviewed_modular_workflow_contract
from modiff.modular_workflow_contracts import (
    HELIOS_MID_REPOSITORY,
    PINNED_MODULAR_REPOSITORY_ADDITIONAL_MODULAR_COMPONENT_TYPES,
    PINNED_MODULAR_REPOSITORY_IGNORED_STANDARD_COMPONENT_TYPES,
    PINNED_MODULAR_REPOSITORY_COMPONENT_TYPES,
    PINNED_MODULAR_REPOSITORY_COMPONENT_SOURCES,
    PINNED_MODULAR_REPOSITORY_COMPONENT_SUBFOLDERS,
    PINNED_MODULAR_REPOSITORY_VARIANTS,
    effective_reviewed_modular_selector,
    reviewed_modular_workflow_variants,
    reviewed_modular_weight_variant,
    reviewed_modular_component_load_types,
    reviewed_modular_component_index_overrides,
)
from utils.torch_utils import DEFAULT_DEVICE, DEVICE_LIST, str_to_dtype
from utils.huggingface import exact_cached_snapshot_path, _containing_hf_cache_root
from modiff.hf_cache_layout import resolve_snapshot_cache_file

from . import MESSAGE_DURATION, MODULAR_MODEL_TYPE_OPTIONS, components
from .custom_pipeline import (
    CUSTOM_PIPELINE_IDENTITY_FIELD,
    CUSTOM_PIPELINE_MODEL_TYPE,
    CustomPipelineExecutionIdentity,
    resolve_custom_pipeline_binding,
)
from .modular_utils import (
    REVIEWED_WHOLE_WORKFLOW_MODEL_TYPES,
    get_all_model_types,
    get_model_type_metadata,
    pin_modular_component_revisions,
    pipeline_class_from_model_type,
    require_immutable_hub_revision,
)
from .route_state import (
    bind_loader_outputs,
    bind_standalone_component_output,
    issue_pipeline_instance_token,
    issue_standalone_component_issuer,
    reset_owned_sdxl_ip_adapter_for_loader,
    require_standalone_component_binding,
    standalone_component_reuse_is_bound,
)


logger = logging.getLogger("modiff")
logger.setLevel(logging.DEBUG)


def _loader_text_encoder_component_names(loader):
    """Resolve only the selected text stage, including flattened workflow leaves."""
    from .workflow_blocks import _official_stage_block

    block = _official_stage_block(loader.blocks, "text_encoder")
    return list(block.init_pipeline().pretrained_component_names) if block is not None else []


QWEN_LOW_VRAM_COMPONENT = "qwen_low_vram"
GROUP_OFFLOAD_COMPONENTS = set(DEFAULT_GROUP_COMPONENTS)
REQUIRED_REGIONAL_COMPILE_MODEL_TYPES = frozenset(
    {
        "WanAnimate2ModularPipeline",
        "WanAnimate2DistilledModularPipeline",
    }
)
REVIEWED_BUILTIN_WORKFLOWS = {
    # Exact expanded Qwen Blocks load only the component inventory required by
    # the selected upstream workflow. The unpruned repository index also
    # advertises optional families (for example ControlNet) that are not part
    # of an ordinary text-to-image run and must not become false loader
    # requirements.
    "QwenImageModularPipeline": frozenset(
        {
            "text2image",
            "image2image",
            "inpainting",
            "controlnet_text2image",
            "controlnet_image2image",
            "controlnet_inpainting",
        }
    ),
    # These reviewed Qwen families use a different upstream workflow shape
    # from the base text-to-image pipeline. Keep the loader scope exact so it
    # cannot silently fall back to the repository's unpruned component graph.
    "QwenImageEditModularPipeline": frozenset(
        {
            "image_conditioned",
            "image_conditioned_inpainting",
        }
    ),
    "QwenImageEditPlusModularPipeline": frozenset({"default"}),
    "QwenImageLayeredModularPipeline": frozenset({"default"}),
    # MiniMax H3 publishes two 61.7 GB transformer partitions in one root.
    # Passing the reviewed workflow is therefore part of the immutable loader
    # identity: t2va/fl2va select ``transformer`` and ref2va selects
    # ``transformer_ref``. An unscoped load would pull both partitions.
    "MiniMaxH3ModularPipeline": frozenset({"t2va", "fl2va", "ref2va"}),
    "PikaH3FlexModularPipeline": frozenset({"t2va", "fl2va", "ref2va"}),
    'MiniMaxH3ImageModularPipeline': frozenset({'text2image', 'image_conditioned'}),
}
REVIEWED_EXPANDED_WORKFLOW_MODEL_TYPES = frozenset(
    {
        "QwenImageModularPipeline",
        "QwenImageEditModularPipeline",
        "QwenImageEditPlusModularPipeline",
        "QwenImageLayeredModularPipeline",
    }
)
MODELS_LOADER_IDENTITY_OUTPUTS = (
    "text_encoders",
    "unet_out",
    "vae_out",
    "scheduler",
    "image_encoder",
    "pipeline_components",
)
MODELS_LOADER_COMPONENT_OUTPUTS = frozenset({"image_encoder"})
MAX_REVIEWED_PIPELINE_INDEX_BYTES = 1024 * 1024
_REVIEWED_PIPELINE_INDEX_FILENAMES = ("modular_model_index.json", "model_index.json")
# Diffusers' private AutoPipeline module eagerly imports every optional image
# family. A failure in an unrelated family must not prevent validation of an
# already-reviewed Modular repository. Keep this standard-to-Modular model key
# join explicit and fail closed when a new reviewed class is introduced.
_REVIEWED_STANDARD_PIPELINE_MODEL_NAMES = {
    "StableDiffusionXLPipeline": "stable-diffusion-xl",
    "QwenImagePipeline": "qwenimage",
    "QwenImageEditPipeline": "qwenimage-edit",
    "QwenImageEditPlusPipeline": "qwenimage-edit-plus",
    "QwenImageLayeredPipeline": "qwenimage-layered",
    "FluxPipeline": "flux",
    "FluxKontextPipeline": "flux-kontext",
    "Flux2Pipeline": "flux2",
    "Flux2KleinPipeline": "flux2-klein",
    "ErnieImagePipeline": "ernie-image",
    "ZImagePipeline": "z-image",
    "HunyuanVideo15Pipeline": "hunyuan-video-1.5",
    "HunyuanVideo15ImageToVideoPipeline": "hunyuan-video-1.5",
    "WanPipeline": "wan",
    "WanImageToVideoPipeline": "wan-i2v",
}
MAX_REVIEWED_COMPONENT_CONFIG_BYTES = 1024 * 1024
MAX_REVIEWED_JSON_DEPTH = 64
MAX_REVIEWED_JSON_ITEMS = 100_000
_EXACT_HUB_REVISION = re.compile(r"^[0-9a-f]{40}$")
_COMPONENT_CONFIG_CLASS_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DIFFUSERS_COMPONENT_CATEGORY_MODULES = {
    "unet": "unets.",
    "transformer": "transformers.",
    "vae": "autoencoders.",
    "controlnet": "controlnets.",
}
# This pinned Diffusers export inherits torch.nn.Module directly rather than
# ModelMixin, so it does not implement the reviewed standalone loading contract.
_DIFFUSERS_COMPONENT_EXPORT_EXCLUSIONS = frozenset({"DualTransformer2DModel"})


def _reviewed_loader_component_outputs(model_type):
    metadata = get_model_type_metadata(model_type)
    outputs = metadata.get("loader_component_outputs") if isinstance(metadata, Mapping) else None
    if not isinstance(outputs, list) or any(name not in MODELS_LOADER_COMPONENT_OUTPUTS for name in outputs):
        raise RuntimeError("The registered Modular pipeline has an invalid loader component output contract.")
    return tuple(outputs)


def _reviewed_builtin_workflow_id(model_type, workflow_id):
    """Validate loader-level workflow pruning for exact reviewed artifacts."""

    if workflow_id is not None and not isinstance(workflow_id, str):
        raise TypeError("A reviewed Modular Diffusers workflow ID must be a string.")
    selected = str(workflow_id or "").strip()
    supported = REVIEWED_BUILTIN_WORKFLOWS.get(model_type)
    if supported is None:
        if not selected:
            return None
        # Explicit V2 workflow selection is governed by the same immutable
        # upstream snapshot as the catalog, not a second Qwen-only allowlist.
        # This validates structure only; artifact/runtime/license admission
        # remains mandatory at the existing execution boundaries.
        contract = reviewed_modular_workflow_contract(model_type)
        supported = {workflow["id"] for workflow in contract["workflows"]}
    if selected not in supported:
        raise ValueError(
            f"Registered Modular pipeline {model_type!r} requires one exact reviewed workflow: "
            + ", ".join(sorted(supported))
            + "."
        )
    return selected


def configure_required_regional_compile(pipeline, *, model_type):
    """Apply model-mandated regional compilation once per shared component.

    Wan Animate 2's in-context attention is implemented with a Flex Attention
    block mask. The pinned Diffusers documentation requires compiling the
    repeated transformer blocks; eager fallback materializes an attention
    matrix that does not fit at video resolutions. ComponentsManager can share
    the transformer between loader instances, so the marker lives on the
    component rather than on one ModularPipeline wrapper.
    """
    if model_type not in REQUIRED_REGIONAL_COMPILE_MODEL_TYPES:
        return {"required": False, "applied": False, "reused": False, "components": []}

    transformer = getattr(pipeline, "transformer", None)
    compile_repeated_blocks = getattr(transformer, "compile_repeated_blocks", None)
    if not callable(compile_repeated_blocks):
        raise RuntimeError(
            f"{model_type} requires Diffusers regional compilation, but its transformer does not expose "
            "compile_repeated_blocks()."
        )

    marker = getattr(transformer, "_modiff_required_regional_compile", None)
    expected = {"fullgraph": False}
    if marker == expected:
        return {"required": True, "applied": False, "reused": True, "components": ["transformer"]}

    try:
        compile_repeated_blocks(fullgraph=False)
    except Exception as exc:
        raise RuntimeError(f"Could not regionally compile the required {model_type} transformer blocks: {exc}") from exc
    transformer._modiff_required_regional_compile = expected
    return {"required": True, "applied": True, "reused": False, "components": ["transformer"]}


def _reject_duplicate_pipeline_index_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key {key!r} is not allowed")
        value[key] = item
    return value


def _reject_nonfinite_pipeline_index_number(value):
    raise ValueError(f"Non-finite JSON number {value!r} is not allowed")


def _validate_reviewed_json_shape(document, *, description):
    """Bound nesting and aggregate values after the finite-size JSON parse."""

    pending = [(document, 0)]
    item_count = 0
    while pending:
        value, depth = pending.pop()
        item_count += 1
        if item_count > MAX_REVIEWED_JSON_ITEMS:
            raise EnvironmentError(f"{description} exceeds the {MAX_REVIEWED_JSON_ITEMS}-item JSON limit.")
        if depth > MAX_REVIEWED_JSON_DEPTH:
            raise EnvironmentError(f"{description} exceeds the {MAX_REVIEWED_JSON_DEPTH}-level JSON depth limit.")
        if isinstance(value, dict):
            pending.extend((item, depth + 1) for item in value.values())
        elif isinstance(value, list):
            pending.extend((item, depth + 1) for item in value)


def _reviewed_json_fingerprint(document):
    canonical = json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _read_bounded_reviewed_json(read_path, *, byte_limit, description):
    try:
        file_size = read_path.stat().st_size
        if file_size > byte_limit:
            raise EnvironmentError(f"{description} exceeds the {byte_limit}-byte limit.")
        with read_path.open("rb") as reader:
            raw_bytes = reader.read(byte_limit + 1)
    except OSError as error:
        raise EnvironmentError(f"Could not read {description}: {error}") from error
    if len(raw_bytes) > byte_limit:
        raise EnvironmentError(f"{description} exceeds the {byte_limit}-byte limit.")
    try:
        document = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pipeline_index_keys,
            parse_constant=_reject_nonfinite_pipeline_index_number,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise EnvironmentError(f"{description} is not unambiguous UTF-8 JSON: {error}") from error
    if not isinstance(document, dict):
        raise EnvironmentError(f"{description} must be a JSON object.")
    _validate_reviewed_json_shape(document, description=description)
    return document


def _path_is_link(path):
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


@lru_cache(maxsize=1)
def _reviewed_diffusers_component_exports():
    """Return the pinned Diffusers model export map without importing model classes."""

    from diffusers import models as diffusers_models

    import_structure = getattr(diffusers_models, "_import_structure", None)
    if not isinstance(import_structure, dict):
        raise RuntimeError("The pinned Diffusers models export contract is unavailable.")
    categories = {}
    for category, module_prefix in _DIFFUSERS_COMPONENT_CATEGORY_MODULES.items():
        exports = {}
        for relative_module, names in import_structure.items():
            if not isinstance(relative_module, str) or not relative_module.startswith(module_prefix):
                continue
            if not isinstance(names, (list, tuple)):
                raise RuntimeError(f"The pinned Diffusers export contract for {relative_module!r} is malformed.")
            for name in names:
                if not isinstance(name, str) or not _COMPONENT_CONFIG_CLASS_NAME.fullmatch(name):
                    raise RuntimeError(
                        f"The pinned Diffusers export contract for {relative_module!r} has an invalid class name."
                    )
                if name in _DIFFUSERS_COMPONENT_EXPORT_EXCLUSIONS:
                    continue
                previous = exports.setdefault(name, relative_module)
                if previous != relative_module:
                    raise RuntimeError(
                        f"The pinned Diffusers component {name!r} is exported by multiple model modules."
                    )
        categories[category] = tuple(sorted(exports.items()))
    return tuple(sorted(categories.items()))


def reviewed_diffusers_component_class_names(category):
    """Expose generic Hub filters from the same backend category allowlist."""

    exports = dict(_reviewed_diffusers_component_exports())
    if not isinstance(category, str) or category not in exports:
        return []
    return [name for name, _module in exports[category]]


def _resolve_reviewed_diffusers_component_class(category, class_name):
    """Resolve one prevalidated class only from its pinned Diffusers models module."""

    category_exports = dict(dict(_reviewed_diffusers_component_exports()).get(category, ()))
    relative_module = category_exports.get(class_name)
    if relative_module is None:
        raise ValueError(
            f"Diffusers class {class_name!r} is not an approved {category!r} component in the pinned runtime."
        )

    # The repository selects only an allowlisted export name. The installed,
    # pinned Diffusers package supplies the module path and class object.
    module = importlib.import_module(f"diffusers.models.{relative_module}")
    component_class = getattr(module, class_name, None)
    from diffusers import ModelMixin

    expected_prefix = f"diffusers.models.{_DIFFUSERS_COMPONENT_CATEGORY_MODULES[category]}"
    if (
        not isinstance(component_class, type)
        or not issubclass(component_class, ModelMixin)
        or not component_class.__module__.startswith(expected_prefix)
        or not callable(getattr(component_class, "from_pretrained", None))
    ):
        raise ValueError(
            f"Installed Diffusers class {class_name!r} does not satisfy the reviewed {category!r} "
            "ModelMixin loading contract."
        )
    return component_class


def _normalize_reviewed_component_subfolder(subfolder):
    if subfolder is None or subfolder == "":
        return None
    if not isinstance(subfolder, str):
        raise TypeError("AutoModelLoader subfolder must be a string.")
    if len(subfolder) > 512 or "\\" in subfolder or "\x00" in subfolder:
        raise ValueError("AutoModelLoader subfolder must be a short relative POSIX path.")
    parts = subfolder.split("/")
    if subfolder.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise ValueError("AutoModelLoader subfolder must be a traversal-free relative path.")
    if any(":" in part for part in parts):
        raise ValueError("AutoModelLoader subfolder must not contain a drive or URI scheme.")
    return "/".join(parts)


def _reviewed_local_component_config(repository, subfolder):
    raw_root = Path(repository).expanduser().absolute()
    if not raw_root.exists() or not raw_root.is_dir() or _path_is_link(raw_root):
        raise ValueError("AutoModelLoader local source must be an existing non-linked directory.")
    try:
        root = raw_root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("AutoModelLoader could not resolve the selected local directory.") from error

    current = root
    for part in subfolder.split("/") if subfolder else ():
        current = current / part
        if not current.exists() or not current.is_dir() or _path_is_link(current):
            raise ValueError("AutoModelLoader local subfolder must stay inside non-linked directories.")
    config_path = current / "config.json"
    if not config_path.exists() or not config_path.is_file() or _path_is_link(config_path):
        raise ValueError("AutoModelLoader requires a non-linked config.json in the selected component directory.")
    try:
        config_path.resolve(strict=True).relative_to(root)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError("AutoModelLoader component config escapes the selected local directory.") from error
    return config_path


def _reviewed_hub_component_config_path(path, *, repository, revision):
    config_path = Path(path).absolute()
    snapshot_path = None
    for parent in config_path.parents:
        if parent.name == revision and parent.parent.name == "snapshots":
            snapshot_path = parent
            break
    if snapshot_path is None:
        raise EnvironmentError(
            f"The cached component config for {repository}@{revision} is not in its exact Hub snapshot."
        )
    try:
        relative_path = config_path.relative_to(snapshot_path)
    except ValueError as error:
        raise EnvironmentError(
            f"The cached component config for {repository}@{revision} escapes its exact Hub snapshot."
        ) from error

    repo_cache_path = snapshot_path.parent.parent
    for directory in (repo_cache_path, snapshot_path.parent, snapshot_path):
        if _path_is_link(directory):
            raise EnvironmentError(f"The cached component snapshot boundary must not be linked: '{directory}'.")
    current = snapshot_path
    for part in relative_path.parts[:-1]:
        current = current / part
        if _path_is_link(current):
            raise EnvironmentError(f"The cached component config parent must not be linked: '{current}'.")

    read_path = config_path
    if config_path.is_symlink():
        try:
            blob_path = repo_cache_path / "blobs"
            if _path_is_link(blob_path):
                raise ValueError("the repository blobs directory is linked")
            read_path = config_path.resolve(strict=True)
            read_path.relative_to(blob_path.resolve(strict=True))
        except (OSError, RuntimeError, ValueError) as error:
            raise EnvironmentError(
                f"The cached component config for {repository}@{revision} does not resolve inside its repository cache."
            ) from error
    if not read_path.is_file():
        raise EnvironmentError(f"The cached component config for {repository}@{revision} is not a regular file.")
    return read_path


def _load_reviewed_component_config(source, repository, subfolder, revision):
    """Load only a bounded component config; Hub downloads use an exact commit."""

    if source == "local":
        config_path = _reviewed_local_component_config(repository, subfolder)
        description = f"AutoModelLoader component config '{config_path}'"
        return _read_bounded_reviewed_json(
            config_path,
            byte_limit=MAX_REVIEWED_COMPONENT_CONFIG_BYTES,
            description=description,
        )

    download_kwargs = {
        "repo_id": repository,
        "filename": "config.json",
        "revision": revision,
        "subfolder": subfolder,
    }
    try:
        config_path = hf_hub_download(**download_kwargs, local_files_only=True)
    except (EntryNotFoundError, LocalEntryNotFoundError):
        url = hf_hub_url(
            repository,
            filename="config.json",
            subfolder=subfolder,
            revision=revision,
        )
        try:
            metadata = get_hf_file_metadata(url)
        except (HfHubHTTPError, ValueError) as error:
            raise EnvironmentError(
                f"Could not inspect the exact component config for {repository}@{revision}: {error}"
            ) from error
        if metadata.commit_hash and metadata.commit_hash.lower() != revision:
            raise EnvironmentError(
                f"The Hub resolved {repository}@{revision} to a different commit; refusing the component config."
            )
        if metadata.size is None or metadata.size > MAX_REVIEWED_COMPONENT_CONFIG_BYTES:
            raise EnvironmentError(
                f"The component config for {repository}@{revision} has no bounded size or exceeds the "
                f"{MAX_REVIEWED_COMPONENT_CONFIG_BYTES}-byte limit."
            )
        try:
            config_path = hf_hub_download(**download_kwargs)
        except (EntryNotFoundError, HfHubHTTPError, ValueError) as error:
            raise EnvironmentError(
                f"Could not download the exact component config for {repository}@{revision}: {error}"
            ) from error

    read_path = _reviewed_hub_component_config_path(
        config_path,
        repository=repository,
        revision=revision,
    )
    return _read_bounded_reviewed_json(
        read_path,
        byte_limit=MAX_REVIEWED_COMPONENT_CONFIG_BYTES,
        description=f"cached component config for {repository}@{revision}",
    )


def _reviewed_component_load_class(model_type, source, repository, revision, config_class, requested_class):
    """Resolve an exact catalog-authorized class override for exceptional Hub configs."""

    requested = str(requested_class or "").strip()
    if not requested:
        return config_class
    if source != "hub":
        raise ValueError("AutoModelLoader component_class overrides are available only to reviewed Hub artifacts.")
    pin = catalog_repository_pin(repository)
    if (
        not isinstance(pin, Mapping)
        or pin.get("revision") != revision
        or pin.get("componentKind") != model_type
        or pin.get("configClass") != config_class
        or pin.get("loadClass") != requested
    ):
        raise ValueError(
            "AutoModelLoader component_class does not match an exact reviewed repository loading contract."
        )
    return requested


def _preflight_reviewed_diffusers_component(model_type, model_id, subfolder, revision, component_class=None):
    """Bind an untrusted selection to one installed Diffusers component export."""

    if not isinstance(model_type, str) or model_type not in _DIFFUSERS_COMPONENT_CATEGORY_MODULES:
        raise ValueError(
            "AutoModelLoader requires a component type of unet, transformer, vae, or controlnet; "
            f"received {model_type!r}. Rebuild or repair the managed graph before loading model weights."
        )
    if not isinstance(model_id, Mapping):
        raise TypeError("AutoModelLoader model_id must be a model-selector JSON object.")
    source = model_id.get("source")
    repository = model_id.get("value")
    if not isinstance(source, str) or source not in {"hub", "local"}:
        raise ValueError("AutoModelLoader model source must be exactly 'hub' or 'local'.")
    if not isinstance(repository, str) or not repository.strip():
        raise ValueError("AutoModelLoader requires a non-empty repository or local directory.")
    repository = repository.strip()
    if len(repository) > 4096 or "\x00" in repository:
        raise ValueError("AutoModelLoader repository selection is too long or contains a null byte.")
    subfolder = _normalize_reviewed_component_subfolder(subfolder)

    if revision is not None and not isinstance(revision, str):
        raise TypeError("AutoModelLoader revision must be a string when provided.")
    explicit_revision = str(revision or "").strip() or None
    if source == "hub":
        resolved_revision = resolve_model_revision(repository, explicit_revision, source="hub")
        resolved_revision = require_immutable_hub_revision(repository, resolved_revision, required=True)
        if not isinstance(resolved_revision, str) or not _EXACT_HUB_REVISION.fullmatch(resolved_revision):
            raise ValueError("AutoModelLoader Hub components require an exact lowercase 40-character commit revision.")
    else:
        if explicit_revision is not None:
            raise ValueError("AutoModelLoader local components must not carry a Hub revision.")
        resolved_revision = None
        raw_root = Path(repository).expanduser().absolute()
        if _path_is_link(raw_root):
            raise ValueError("AutoModelLoader local source must be an existing non-linked directory.")
        try:
            repository = str(raw_root.resolve(strict=True))
        except (OSError, RuntimeError) as error:
            raise ValueError("AutoModelLoader could not resolve the selected local directory.") from error

    document = _load_reviewed_component_config(
        source,
        repository,
        subfolder,
        resolved_revision,
    )
    if "auto_map" in document:
        raise ValueError("AutoModelLoader component configs must not declare remote-code auto_map entries.")
    class_name = document.get("_class_name")
    if not isinstance(class_name, str) or not _COMPONENT_CONFIG_CLASS_NAME.fullmatch(class_name):
        if "model_type" in document:
            raise ValueError(
                "AutoModelLoader does not accept Transformers model_type-only configs; select a Diffusers component."
            )
        raise ValueError("AutoModelLoader component config requires a simple Diffusers _class_name.")
    load_class = _reviewed_component_load_class(
        model_type, source, repository, resolved_revision, class_name, component_class
    )
    category_exports = dict(dict(_reviewed_diffusers_component_exports())[model_type])
    if load_class not in category_exports:
        raise ValueError(
            f"Diffusers class {load_class!r} is not an approved {model_type!r} component in the pinned runtime."
        )
    return source, repository, resolved_revision, subfolder, load_class, _reviewed_json_fingerprint(document)


def _read_reviewed_pipeline_index(path, *, repository, revision):
    """Read one exact cached Hub index through a finite, duplicate-free boundary."""

    index_path = Path(path).absolute()
    snapshot_path = index_path.parent
    if snapshot_path.name != revision or snapshot_path.parent.name != "snapshots":
        raise EnvironmentError(
            f"The cached pipeline index for {repository}@{revision} is not in its exact Hub snapshot."
        )
    repo_cache_path = snapshot_path.parent.parent
    for directory in (repo_cache_path, snapshot_path.parent, snapshot_path):
        is_junction = bool(getattr(directory, "is_junction", lambda: False)())
        if directory.is_symlink() or is_junction:
            raise EnvironmentError(f"The cached pipeline snapshot boundary must not be linked: '{directory}'.")

    try:
        read_path = resolve_snapshot_cache_file(
            index_path, snapshot=snapshot_path,
            cache_root=_containing_hf_cache_root(snapshot_path), repository=repository,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise EnvironmentError(
            f"The cached pipeline index for {repository}@{revision} does not resolve inside its allowed blob cache."
        ) from error
    if not read_path.is_file():
        raise EnvironmentError(f"The cached pipeline index for {repository}@{revision} is not a regular file.")

    try:
        file_size = read_path.stat().st_size
        if file_size > MAX_REVIEWED_PIPELINE_INDEX_BYTES:
            raise EnvironmentError(
                f"The cached pipeline index for {repository}@{revision} exceeds the "
                f"{MAX_REVIEWED_PIPELINE_INDEX_BYTES}-byte limit."
            )
        with read_path.open("rb") as reader:
            raw_bytes = reader.read(MAX_REVIEWED_PIPELINE_INDEX_BYTES + 1)
    except OSError as error:
        raise EnvironmentError(
            f"Could not read the cached pipeline index for {repository}@{revision}: {error}"
        ) from error
    if len(raw_bytes) > MAX_REVIEWED_PIPELINE_INDEX_BYTES:
        raise EnvironmentError(
            f"The cached pipeline index for {repository}@{revision} exceeds the "
            f"{MAX_REVIEWED_PIPELINE_INDEX_BYTES}-byte limit."
        )
    try:
        document = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pipeline_index_keys,
            parse_constant=_reject_nonfinite_pipeline_index_number,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise EnvironmentError(
            f"The cached pipeline index for {repository}@{revision} is not unambiguous UTF-8 JSON: {error}"
        ) from error
    if not isinstance(document, dict):
        raise EnvironmentError(f"The cached pipeline index for {repository}@{revision} must be a JSON object.")
    _validate_reviewed_json_shape(
        document,
        description=f"cached pipeline index for {repository}@{revision}",
    )
    return document


def _load_reviewed_pipeline_index(repository, revision):
    """Resolve only an immutable cached Hub index; this function never downloads."""

    failures = []
    for filename in _REVIEWED_PIPELINE_INDEX_FILENAMES:
        try:
            index_path = exact_cached_snapshot_path(repository, revision, filename) / filename
        except (FileNotFoundError, ValueError) as error:
            failures.append(error)
            continue
        return filename, _read_reviewed_pipeline_index(
            index_path,
            repository=repository,
            revision=revision,
        )
    raise EnvironmentError(
        f"No cached modular_model_index.json or model_index.json was found for {repository}@{revision}. "
        "Install that exact reviewed revision through Model Manager before running the pipeline."
    ) from (failures[-1] if failures else None)


def _primary_component_cache_dirs(pipeline, repository, revision, index_filename):
    """Keep primary component loads in the same managed cache as the reviewed index."""

    snapshot = exact_cached_snapshot_path(repository, revision, index_filename)
    cache_root = str(snapshot.parent.parent.parent)
    return {
        name: cache_root
        for name, spec in pipeline._component_specs.items()
        if str(getattr(spec, "pretrained_model_name_or_path", "")).lower() == repository.lower()
    }


def _validate_reviewed_pipeline_index(model_type, repository, revision):
    """Bind repo metadata to the installed registered pipeline component contract."""

    from diffusers.modular_pipelines.modular_pipeline import MODULAR_PIPELINE_MAPPING, _create_default_map_fn
    from diffusers.pipelines.pipeline_loading_utils import _fetch_class_library_tuple, _get_pipeline_class

    pipeline_class = pipeline_class_from_model_type(model_type)
    filename, document = _load_reviewed_pipeline_index(repository, revision)
    if filename == ModularPipeline.config_name:
        resolved_pipeline_class = _get_pipeline_class(ModularPipeline, config=document)
    else:
        standard_pipeline_class = _get_pipeline_class(ModularPipeline, config=document)
        model_name = _REVIEWED_STANDARD_PIPELINE_MODEL_NAMES.get(standard_pipeline_class.__name__)
        if model_name is None:
            raise ValueError(
                f"The cached standard index for reviewed Modular pipeline {model_type!r} declares unsupported "
                f"standard pipeline class {standard_pipeline_class.__name__!r}. Add an exact reviewed mapping "
                "before admitting this repository."
            )
        map_fn = MODULAR_PIPELINE_MAPPING.get(model_name, _create_default_map_fn("ModularPipeline"))
        resolved_pipeline_class = getattr(__import__("diffusers"), map_fn(document))
    if resolved_pipeline_class is not pipeline_class:
        raise ValueError(
            f"The cached index for reviewed Modular pipeline {model_type!r} declares incompatible pipeline class "
            f"{resolved_pipeline_class.__name__!r}. Repair the exact reviewed model revision before running."
        )

    installed_pipeline = pipeline_class()
    expected_blocks_class_name = installed_pipeline.config.get("_blocks_class_name")
    observed_blocks_class_name = document.get("_blocks_class_name")
    if filename == ModularPipeline.config_name and observed_blocks_class_name != expected_blocks_class_name:
        raise ValueError(
            f"The cached index for reviewed Modular pipeline {model_type!r} declares blocks class "
            f"{observed_blocks_class_name!r}, but the installed pipeline requires "
            f"{expected_blocks_class_name!r}. Repair the exact reviewed model revision before running."
        )
    if filename != ModularPipeline.config_name and observed_blocks_class_name not in {
        None,
        expected_blocks_class_name,
    }:
        raise ValueError(
            f"The cached standard index for reviewed Modular pipeline {model_type!r} declares incompatible "
            f"blocks class {observed_blocks_class_name!r}."
        )

    pinned_component_sources = PINNED_MODULAR_REPOSITORY_COMPONENT_SOURCES.get(repository)
    if pinned_component_sources is not None:
        if (
            filename != ModularPipeline.config_name
            or revision != require_catalog_revision(repository, model_type=model_type)
            or {name for name in document if not name.startswith("_")} != set(pinned_component_sources)
        ):
            raise ValueError("The exact reviewed Modular artifact has an incompatible component inventory/revision.")
        loading_keys = {"pretrained_model_name_or_path", "revision", "subfolder", "type_hint", "variant"}
        for name, component_type in pinned_component_sources.items():
            raw = document.get(name)
            if not isinstance(raw, list) or len(raw) != 3 or not isinstance(raw[2], dict):
                raise ValueError(f"The exact reviewed Modular artifact has a malformed {name!r} loading descriptor.")
            fields = raw[2]
            if (
                tuple(raw[:2]) != component_type
                or fields.get("type_hint") != list(component_type)
                or set(fields) != loading_keys
                or fields["pretrained_model_name_or_path"] != repository
                or fields["subfolder"] != PINNED_MODULAR_REPOSITORY_COMPONENT_SUBFOLDERS.get(
                    repository, {}).get(name, name)
                or fields["revision"] not in (None, revision)
                or fields["variant"] is not None
            ):
                raise ValueError(f"The exact reviewed Modular artifact has an incompatible {name!r} loading descriptor.")

    expected_component_names = set(installed_pipeline._component_specs)
    expected_config_names = set(getattr(installed_pipeline, '_config_specs', {}))
    for name, raw_value in document.items():
        if name in expected_component_names or name in expected_config_names or not isinstance(raw_value, list):
            continue
        if filename == ModularPipeline.config_name:
            if len(raw_value) != 3 or not isinstance(raw_value[2], dict):
                raise ValueError(
                    f"The cached reviewed pipeline index declares malformed unexpected component {name!r}."
                )
            observed_type_hint = raw_value[2].get("type_hint")
            if observed_type_hint not in (None, [None, None]):
                reviewed_additional_type = (
                    PINNED_MODULAR_REPOSITORY_ADDITIONAL_MODULAR_COMPONENT_TYPES.get(repository, {}).get(name)
                )
                if (
                    reviewed_additional_type is None
                    or not isinstance(observed_type_hint, list)
                    or len(observed_type_hint) != 2
                    or tuple(raw_value[:2]) != reviewed_additional_type
                    or tuple(observed_type_hint) != reviewed_additional_type
                ):
                    raise ValueError(
                        f"The cached reviewed pipeline index declares unexpected executable component {name!r}."
                    )
        elif filename != ModularPipeline.config_name and len(raw_value) == 2:
            reviewed_ignored_type = PINNED_MODULAR_REPOSITORY_IGNORED_STANDARD_COMPONENT_TYPES.get(repository, {}).get(
                name
            )
            if raw_value != [None, None] and tuple(raw_value) != reviewed_ignored_type:
                raise ValueError(
                    f"The cached reviewed pipeline index declares unexpected executable component {name!r}."
                )

    for component_name, component_spec in installed_pipeline._component_specs.items():
        raw_component = document.get(component_name)
        if raw_component is None:
            continue
        if (
            filename == ModularPipeline.config_name
            and component_spec.default_creation_method == "from_config"
            and isinstance(raw_component, list)
            and len(raw_component) == 2
        ):
            # Weightless components are created from installed block defaults.
            # Pinned indexes may retain their two-field class declaration; only
            # the exact installed class is admitted below. Weight-bearing specs
            # still require the complete three-field loading contract.
            observed_type_hint = raw_component
        elif filename == ModularPipeline.config_name:
            if (
                not isinstance(raw_component, list)
                or len(raw_component) != 3
                or not isinstance(raw_component[2], dict)
            ):
                raise ValueError(
                    f"The cached reviewed pipeline index has a malformed {component_name!r} component contract."
                )
            outer_library, outer_class_name = raw_component[:2]
            if any(item is not None and not isinstance(item, str) for item in (outer_library, outer_class_name)):
                raise ValueError(
                    f"The cached reviewed pipeline index has malformed outer metadata for {component_name!r}."
                )
            observed_type_hint = raw_component[2].get("type_hint")
        else:
            if not isinstance(raw_component, list) or len(raw_component) != 2:
                raise ValueError(
                    f"The cached reviewed pipeline index has a malformed {component_name!r} component contract."
                )
            observed_type_hint = raw_component
        reviewed_concrete_type = PINNED_MODULAR_REPOSITORY_COMPONENT_TYPES.get(repository, {}).get(component_name)
        if (
            filename != ModularPipeline.config_name
            and observed_type_hint == [None, None]
            and reviewed_concrete_type == (None, None)
        ):
            # Only a reviewed absent optional component in an exact standard
            # checkpoint may use this sentinel. Required/null or malformed
            # declarations elsewhere still fail validation below.
            continue
        if (
            not isinstance(observed_type_hint, list)
            or len(observed_type_hint) != 2
            or any(not isinstance(item, str) or not item for item in observed_type_hint)
        ):
            raise ValueError(
                f"The cached reviewed pipeline index has an invalid {component_name!r} component type hint."
            )
        index_override = reviewed_modular_component_index_overrides(repository).get(component_name)
        expected_type_hint = list(index_override or _fetch_class_library_tuple(component_spec.type_hint))
        if (index_override is not None and filename == ModularPipeline.config_name
                and tuple(raw_component[:2]) != index_override):
            raise ValueError(f'The exact reviewed pipeline index has incompatible outer metadata for {component_name!r}.')
        if observed_type_hint != expected_type_hint and tuple(observed_type_hint) != reviewed_concrete_type:
            raise ValueError(
                f"The cached reviewed pipeline index maps component {component_name!r} to "
                f"{observed_type_hint!r}, but registered pipeline {model_type!r} requires {expected_type_hint!r}. "
                "Repair the exact reviewed model revision before running."
            )
    return filename, deepcopy(document)


def _instantiate_reviewed_builtin_pipeline(
    model_type,
    repository,
    *,
    index_filename,
    index_document,
    components_manager,
    collection,
    workflow_id=None,
):
    """Construct installed registered blocks from one already-validated index."""

    pipeline_class = pipeline_class_from_model_type(model_type)
    installed_pipeline = pipeline_class()
    from .native_blocks import prepare_native_pipeline_blocks
    installed_blocks = prepare_native_pipeline_blocks(pipeline_class, installed_pipeline.blocks)
    load_document = deepcopy(index_document)
    for component_name, type_hint in reviewed_modular_component_load_types(repository).items():
        declaration = load_document.get(component_name)
        if (index_filename == ModularPipeline.config_name
                and isinstance(declaration, (list, tuple)) and len(declaration) == 3):
            # A Modular index's third field carries the pretrained origin.
            # Replacing it with a flat pair makes upstream ignore the entry,
            # so a declared tokenizer can disappear from loading/registration.
            fields = deepcopy(declaration[2])
            fields['type_hint'] = list(type_hint)
            load_document[component_name] = [*type_hint, fields]
        else:
            load_document[component_name] = list(type_hint)
    config_kwargs = (
        {"modular_config_dict": load_document}
        if index_filename == ModularPipeline.config_name
        else {"config_dict": load_document}
    )
    # ``workflow`` is an upstream selection API, not a generic identity field.
    # Diffusers only accepts it for block trees that publish ``_workflow_map``.
    # Fixed SequentialPipelineBlocks such as Qwen Edit Plus and Qwen Layered use
    # MoDiff's reviewed ``default`` as an internal route identity; their blocks
    # are already the exact executable sequence and must be constructed without
    # forwarding that synthetic name upstream.
    workflow_kwargs = {"workflow": workflow_id} if workflow_id and workflow_id != "default" else {}
    pipeline = pipeline_class(
        blocks=installed_blocks,
        pretrained_model_name_or_path=repository,
        components_manager=components_manager,
        collection=collection,
        **workflow_kwargs,
        **config_kwargs,
    )
    if model_type == "HeliosPyramidModularPipeline" and repository == HELIOS_MID_REPOSITORY:
        # The pinned AutoBlocks aggregate retains the ordinary CFG spec from
        # another block, and upstream ignores two-field modular config entries.
        # Restore Mid's actual denoiser specification through the official
        # component API, including its native zero-init configuration.
        from diffusers.modular_pipelines.helios.denoise import HeliosPyramidChunkDenoiseInner

        guider_spec = next(
            spec for spec in HeliosPyramidChunkDenoiseInner().expected_components if spec.name == "guider"
        )
        pipeline.update_components(guider=guider_spec.create())
    return pipeline


def _register_default_created_scheduler(pipeline, manager, node_id):
    """Publish an upstream-created scheduler without pretrained acquisition."""
    spec = pipeline._component_specs.get('scheduler')
    if spec is None or spec.default_creation_method != 'from_config':
        return False
    from diffusers import SchedulerMixin
    scheduler = getattr(pipeline, 'scheduler', None)
    if (not isinstance(spec.type_hint, type) or not issubclass(spec.type_hint, SchedulerMixin)
            or type(scheduler) is not spec.type_hint):
        raise ValueError('The declared default scheduler was not constructed with its exact reviewed class.')
    manager.add('scheduler', scheduler, collection=node_id)
    return True


def node_get_component_info(node_id=None, manager=None, name=None):
    comp_ids = manager._lookup_ids(name=name, collection=node_id)
    if len(comp_ids) != 1:
        raise ValueError(f"Expected 1 component for {name} for node {node_id}, got {len(comp_ids)}")
    return manager.get_model_info(list(comp_ids)[0])


def quant_config_to_info(config):
    if hasattr(config, "to_diff_dict"):
        return config.to_diff_dict()
    if hasattr(config, "to_dict"):
        return config.to_dict()
    return str(config)


def component_quant_config_summary(config):
    if not config:
        return {}
    return {name: quant_config_to_info(value) for name, value in config.items()}


def annotate_modular_loader_outputs(
    loaded_components,
    *,
    repo_id,
    repo_source,
    model_type,
    revision,
    trust_remote_code,
    custom_identity=None,
    pipeline_instance_token=None,
):
    """Attach enough verified identity metadata for runtime-only recovery."""

    for value in loaded_components.values():
        if not isinstance(value, dict):
            continue
        value["repo_id"] = repo_id
        value["repo_source"] = repo_source
        value["model_type"] = model_type
        value["revision"] = revision
        value["trust_remote_code"] = trust_remote_code
        if custom_identity is not None:
            value[CUSTOM_PIPELINE_IDENTITY_FIELD] = deepcopy(custom_identity)
        else:
            value.pop(CUSTOM_PIPELINE_IDENTITY_FIELD, None)
    if pipeline_instance_token is not None:
        bind_loader_outputs(loaded_components, pipeline_instance_token)
    return loaded_components


def should_incrementally_group_offload(*, use_group_offload, quant_config):
    """Offload each supported component before loading the next one.

    A missing override does not imply unquantized weights: checkpoints can
    carry their own quantization configuration. Delaying offload until every
    component is resident defeats the selected memory policy during loading.
    ``quant_config`` is retained for compatibility with existing callers.
    """
    return bool(use_group_offload)


def safe_diagnostic_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [safe_diagnostic_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): safe_diagnostic_value(item) for key, item in value.items()}
    return str(value)


class RequiredComponentLoadError(RuntimeError):
    def __init__(self, component_name, model_id, dtype, offload_mode, quantization, original_error, traceback_text):
        self.component_name = component_name
        self.model_id = model_id
        self.dtype = str(dtype)
        self.offload_mode = str(offload_mode)
        self.quantization = safe_diagnostic_value(quantization)
        self.original_error = original_error
        self.traceback_text = traceback_text
        quantized_components = (
            ", ".join(sorted(self.quantization.keys()))
            if isinstance(self.quantization, dict)
            else str(self.quantization)
        )
        super().__init__(
            f"Required Diffusers component '{component_name}' failed to load for {model_id} "
            f"(dtype={self.dtype}, offload={self.offload_mode}, quantized={quantized_components or 'none'}): "
            f"{original_error}"
        )


def reviewed_component_dtypes(model_type, dtype):
    """Resolve only the selected built-in schema's explicit precision map."""
    metadata = get_model_type_metadata(model_type)
    overrides = metadata.get("component_dtype_overrides", {}) if isinstance(metadata, dict) else {}
    if not overrides:
        return dtype
    from .pipeline_schema import normalize_component_dtype_overrides

    if type(overrides) is not dict:
        raise ValueError("Registered component dtype overrides are malformed.")
    normalized = normalize_component_dtype_overrides(list(overrides.items()))
    return {"default": dtype, **{name: str_to_dtype(value) for name, value in normalized}}


def component_load_kwargs_for(name, kwargs):
    component_load_kwargs = {}
    for key, value in kwargs.items():
        if not isinstance(value, dict):
            component_load_kwargs[key] = value
        elif name in value:
            component_load_kwargs[key] = value[name]
        elif "default" in value:
            component_load_kwargs[key] = value["default"]
    # Diffusers' sharded loader queries model_info unless this flag is explicit,
    # even when every pinned shard is cached and Hub offline mode is enabled.
    if hub_constants.HF_HUB_OFFLINE:
        component_load_kwargs["local_files_only"] = True
    return component_load_kwargs


def place_pipeline_components(pipeline, device, progress_callback=None):
    """Place resident model components one at a time with truthful progress.

    Diffusers' pipeline-level ``to`` call iterates these same modules but gives
    callers no indication which multi-gigabyte component is being copied. On
    unified-memory accelerators an individual copy can take minutes, so retain
    the normal module placement semantics while exposing the component name.
    """

    resident_components = [
        (name, component) for name, component in pipeline.components.items() if isinstance(component, torch.nn.Module)
    ]
    total = len(resident_components)
    for index, (name, component) in enumerate(resident_components, start=1):
        if progress_callback:
            progress_callback(name, index, total)
        component.to(device)
    return [name for name, _component in resident_components]


def modular_runtime_policy(attention_backend='inherit', vae_slicing=None, vae_tiling=None, inpaint_compatibility='native',
                           weight_loading_mode='cpu'):
    """Normalize explicit native policies; missing controls preserve old nodes."""
    from modiff.modular_runtime_policy import normalize_modular_runtime_policy

    return normalize_modular_runtime_policy(attention_backend, vae_slicing, vae_tiling, inpaint_compatibility,
                                            weight_loading_mode)


def _component_runtime_policy(name, policy):
    policy = policy or {}
    result = {}
    if name in {'unet', 'transformer', 'transformer_2', 'controlnet', 'prior'}:
        backend = policy.get('attention_backend', 'inherit')
        result = {'attention_backend': backend} if backend != 'inherit' else {}
    elif name == 'vae':
        result = {field: policy[field] for field in ('vae_slicing', 'vae_tiling', 'inpaint_compatibility')
                  if policy.get(field) is not None}
    elif name in {'text_encoder', 'text_encoder_2', 'text_encoder_3'} and policy.get('inpaint_compatibility') == 'whole_v1':
        result = {'inpaint_compatibility': 'whole_v1'}
    from modiff.native_weight_loading import CUDA_WEIGHT_LOADING_COMPONENTS

    if policy.get('weight_loading_mode') == 'cuda' and name in CUDA_WEIGHT_LOADING_COMPONENTS:
        result['weight_loading_mode'] = 'cuda'
    if policy.get('weight_loading_mode') == 'ssd_stream' or name in policy.get('streamed_components', ()):
        result['weight_loading_mode'] = 'ssd_stream'
    if name == 'transformer' and 'weight_format_identity' in policy:
        result['weight_format_identity'] = policy['weight_format_identity']
    if name == 'transformer' and policy.get('weight_format_execution_mode') is not None:
        result['weight_format_execution_mode'] = policy['weight_format_execution_mode']
    if name == 'text_encoder' and policy.get('text_encoder_quantization') is not None:
        result['text_encoder_quantization'] = deepcopy(policy['text_encoder_quantization'])
        result['weight_loading_device'] = 'cuda:0'
    if name in {'transformer', 'transformer_ref'} and policy.get('required_model_adapter') is not None:
        result['required_model_adapter'] = deepcopy(policy['required_model_adapter'])
    if name in policy.get('component_group_offload_types', {}):
        result['group_offload_type'] = policy['component_group_offload_types'][name]
    if name in policy.get('component_offload_modes', {}):
        result['offload_mode'] = policy['component_offload_modes'][name]
    if name in policy.get('component_vision_attention', {}):
        result['vision_attention'] = policy['component_vision_attention'][name]
    return result


def assert_explicit_component_runtime_policy(name, component, policy):
    """Connected models remain owned by their source and cannot be reconfigured."""
    from modules.DiffusersRuntime.main import rocm_vision_attention_requires_configuration

    if rocm_vision_attention_requires_configuration(component, torch_module=torch):
        raise ValueError(
            f'The connected {name} needs stable ROCm vision attention; configure its source model owner before sharing it.'
        )
    expected = _component_runtime_policy(name, policy)
    if getattr(component, '_modiff_modular_runtime_policy', {}) != expected:
        raise ValueError(f'The connected {name} has a different attention/VAE policy; configure its model owner before sharing it.')


def assert_explicit_component_placement_policy(name, component, *, offload_mode, device, node_id):
    if not component_placement_matches(component, offload_mode=offload_mode, device=device, node_id=node_id):
        raise ValueError(
            f'The connected {name} has a different source-owned placement policy. '
            'Use matching device and offload settings, or configure its source model owner before sharing it. '
            'Disk-offloaded components cannot transfer hook/file ownership to another loader.'
        )


def apply_modular_runtime_policy(pipeline, policy, *, owned_component_names=()):
    """Configure fresh owned vision components and explicitly selected settings.

    Default ownership is empty. A shared component must already satisfy the
    same vision boundary; a downstream model owner cannot change it in place.
    """
    from modules.DiffusersRuntime.main import (
        apply_attention_backend, configure_vae_memory, configure_rocm_vision_attention,
        rocm_vision_attention_requires_configuration,
    )

    owned_names = set(owned_component_names)
    unowned_ids = {id(component) for name, component in pipeline.components.items() if name not in owned_names}
    fresh_components = {name: component for name, component in pipeline.components.items() if name in owned_names}
    vision_candidates = {
        name: component for name, component in fresh_components.items()
        if (rocm_vision_attention_requires_configuration(component, torch_module=torch)
            or name in policy.get('component_vision_attention', {}))
    }
    if any(id(component) in unowned_ids for component in vision_candidates.values()):
        raise ValueError('A fresh vision component aliases a source-owned model; configure its source model owner before sharing it.')

    result = {'requested': dict(policy), 'attention': None, 'vae': None, 'rocmVisionAttention': []}
    vision_configuration_complete = False
    try:
        # Use the same generic ROCm helper as whole pipelines, only on the
        # components this owner actually loaded. Existing inpaint compatibility
        # retains its separate VAE/mask semantics and component policy identity.
        vision_policies = {name: value for name, value in policy.get('component_vision_attention', {}).items()
                           if name in fresh_components}
        result['rocmVisionAttention'] = configure_rocm_vision_attention(
            SimpleNamespace(components=fresh_components),
            **({'component_policies': vision_policies} if vision_policies else {}),
        )
        vision_configuration_complete = True
        if policy['attention_backend'] != 'inherit':
            result['attention'] = apply_attention_backend(pipeline, policy['attention_backend'])
        explicit = {field for field in ('vae_slicing', 'vae_tiling') if policy[field] is not None}
        if explicit:
            # An unset feature must not invoke its enable/disable hooks. The
            # existing helper gets only the concrete explicitly selected hooks.
            owner = getattr(pipeline, 'vae', None) or pipeline
            hooks = {}
            for field, names in (
                ('vae_slicing', ('enable_slicing', 'enable_vae_slicing', 'disable_slicing', 'disable_vae_slicing')),
                ('vae_tiling', ('enable_tiling', 'enable_vae_tiling', 'disable_tiling', 'disable_vae_tiling')),
            ):
                if field in explicit:
                    hooks.update({name: getattr(owner, name) for name in names if callable(getattr(owner, name, None))})
            result['vae'] = configure_vae_memory(
                SimpleNamespace(vae=SimpleNamespace(**hooks)),
                slicing=bool(policy['vae_slicing']), tiling=bool(policy['vae_tiling']),
            )
            result['vae']['unsupported'] = [feature for feature in result['vae']['unsupported'] if f'vae_{feature}' in explicit]
    except Exception:
        # Partially applied policies must never look like untouched legacy
        # components to another owner after a failed configuration attempt.
        for name, component in pipeline.components.items():
            if isinstance(component, torch.nn.Module) and (
                name in vision_candidates or (vision_configuration_complete and _component_runtime_policy(name, policy))
            ):
                component._modiff_modular_runtime_policy = {'configuration_failed': True}
        raise
    return result


def component_reuse_compatible(
    component,
    *,
    dtype,
    requested_quantization,
    offload_mode,
    device,
    node_id=None,
    runtime_policy=None,
):
    """Return whether a shared component matches the complete runtime policy."""

    from modiff.native_component_lora import is_component_policy
    if is_component_policy(getattr(component, '_modiff_disk_lora_policy', None)):
        return False  # Selected/partial mutable targets never become ordinary vanilla sources.
    if not isinstance(component, torch.nn.Module):
        return True
    from modules.DiffusersRuntime.main import rocm_vision_attention_requires_configuration

    # Inspection only: a default-SDPA ROCm vision model from another source
    # needs a fresh owner load, never an in-place downstream reconfiguration.
    if rocm_vision_attention_requires_configuration(component, torch_module=torch):
        return False
    if getattr(component, '_modiff_modular_runtime_policy', {}) != (runtime_policy or {}):
        return False

    component_dtype = getattr(component, "dtype", None)
    if component_dtype is None:
        try:
            component_dtype = next(component.parameters()).dtype
        except StopIteration:
            component_dtype = None
    if component_dtype != dtype:
        return False

    existing_quantizer = getattr(component, "hf_quantizer", None)
    if requested_quantization is None:
        if existing_quantizer is not None:
            return False
    elif existing_quantizer is None:
        return False
    else:
        existing_config = getattr(existing_quantizer, "quantization_config", None)
        existing_info = quant_config_to_info(existing_config) if existing_config is not None else None
        if existing_info != quant_config_to_info(requested_quantization):
            return False

    return component_placement_matches(component, offload_mode=offload_mode, device=device, node_id=node_id)


def component_placement_matches(component, *, offload_mode, device, node_id=None):
    """Share a model without changing its source owner's placement or files."""
    if not isinstance(component, torch.nn.Module):
        return True
    from modiff.diffusers_offload import normalize_execution_device, _is_group_offloaded

    target_device = normalize_execution_device(device)
    recorded_mode = getattr(component, "_modiff_offload_mode", None)
    recorded_device = getattr(component, "_modiff_execution_device", None)
    if recorded_mode is not None or recorded_device is not None:
        if recorded_mode != offload_mode or recorded_device is None or normalize_execution_device(recorded_device) != target_device:
            return False
        if offload_mode == OFFLOAD_MODE_NONE and (hasattr(component, '_hf_hook') or _is_group_offloaded(component)):
            return False
        if offload_mode == OFFLOAD_MODE_GROUP_DISK:
            recorded_node_id = getattr(component, "_modiff_offload_node_id", None)
            if node_id is None or recorded_node_id != str(node_id):
                return False
        return True

    # Legacy resident components have no explicit policy metadata. Their
    # current device is enough to prove compatibility only for a hook-free
    # resident run; never infer compatibility for an offloaded component.
    if offload_mode != OFFLOAD_MODE_NONE or hasattr(component, '_hf_hook') or _is_group_offloaded(component):
        return False
    try:
        component_device = torch.device(component.device)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        try:
            component_device = next(component.parameters()).device
        except StopIteration:
            return False
    return normalize_execution_device(component_device) == target_device


def reusable_component_ids(
    manager,
    *,
    name,
    load_id,
    dtype,
    requested_quantization,
    offload_mode,
    device,
    node_id=None,
    runtime_policy=None,
):
    """Find deterministic, name-scoped shared components safe for this run."""

    if not load_id or load_id == "null":
        return []
    compatible_ids = []
    for component_id in sorted(manager._lookup_ids(name=name, load_id=load_id)):
        component = manager.get_one(component_id=component_id)
        if component_reuse_compatible(
            component,
            dtype=component_load_kwargs_for(name, {"torch_dtype": dtype})["torch_dtype"],
            requested_quantization=requested_quantization,
            offload_mode=(runtime_policy or {}).get('component_offload_modes', {}).get(name, offload_mode),
            device=device,
            node_id=node_id,
            runtime_policy=_component_runtime_policy(name, runtime_policy),
        ):
            compatible_ids.append(component_id)
    return compatible_ids


def record_pipeline_component_runtime_policy(
    pipeline, *, offload_mode, device, node_id=None, runtime_policy=None, applied_runtime_policy=None,
    excluded_component_names=(),
):
    """Annotate model components after their placement/hooks have been applied."""

    try:
        pipeline_components = pipeline.components
    except (AttributeError, RuntimeError):
        pipeline_components = {}
    for name, component in pipeline_components.items():
        if name in excluded_component_names or not isinstance(component, torch.nn.Module):
            continue
        effective_mode = (runtime_policy or {}).get('component_offload_modes', {}).get(name, offload_mode)
        component._modiff_offload_mode = effective_mode
        component._modiff_execution_device = str(torch.device(device))
        component._modiff_offload_node_id = str(node_id) if effective_mode == OFFLOAD_MODE_GROUP_DISK else None
        component._modiff_modular_runtime_policy = _component_runtime_policy(name, runtime_policy)
        if applied_runtime_policy is not None:
            component._modiff_modular_runtime_applied_policy = _component_runtime_policy(name, applied_runtime_policy)


def reusable_standalone_component(
    manager,
    *,
    name,
    load_id,
    dtype,
    offload_mode,
    device,
    node_id=None,
    weight_loading_mode='cpu',
):
    """Return a compatible resident standalone model, if one already exists."""

    if not load_id or load_id == "null":
        return None
    for component_id in sorted(manager._lookup_ids(name=name, load_id=load_id)):
        component = manager.get_one(component_id=component_id)
        if not isinstance(component, torch.nn.Module):
            continue
        if bool(getattr(component, '_modiff_ssd_streamed', False)) != (weight_loading_mode == 'ssd_stream'):
            continue
        if component_reuse_compatible(
            component,
            dtype=dtype,
            requested_quantization=None,
            offload_mode=offload_mode,
            device=device,
            node_id=node_id,
        ):
            return component_id, component

    return None


def _processor_model_config_cache_state(spec, *, model_id, load_kwargs):
    """Read only the exact processor config's local cache knowledge."""
    processor_type = getattr(spec, "type_hint", None)
    if not isinstance(processor_type, type):
        return None
    from transformers import ProcessorMixin

    if not issubclass(processor_type, ProcessorMixin) or "tokenizer" not in processor_type.get_attributes():
        return None
    repository = getattr(spec, "pretrained_model_name_or_path", None)
    revision = getattr(spec, "revision", None)
    if repository != model_id or not (isinstance(revision, str) and re.fullmatch(r"[0-9a-fA-F]{40}", revision)):
        return None
    # A real local directory uses the factory's local config resolution, not
    # the Hub's cache knowledge. Leave that independent loading path unchanged.
    if Path(repository).is_dir():
        return None
    # ComponentSpec.load permits explicit loading-field overrides. A peer config
    # must never authorize a different effective artifact, subfolder or variant.
    if any(field in load_kwargs and load_kwargs[field] != getattr(spec, field) for field in spec.loading_fields()):
        return None
    subfolder = getattr(spec, "subfolder", None) or ""
    config_file = f"{subfolder.rstrip('/')}/config.json" if subfolder else "config.json"
    # An existing processor-specific model config remains authoritative,
    # including its normal parse/permission diagnostics. This read never
    # downloads a file or changes the selected snapshot.
    own_config = try_to_load_from_cache(
        repository, config_file, cache_dir=load_kwargs.get("cache_dir"), revision=revision,
    )
    if isinstance(own_config, str):
        return "present"
    return "absent" if own_config is _CACHED_NO_EXIST else "unknown"


def _processor_model_config_binding(spec, component_specs, loaded_components, *, load_kwargs, cache_state):
    """Copy an exact selected model config only for an unavailable processor config.

    Transformers 5 resolves a model config before reading tokenizer_config.json.
    Legacy processor subfolders may contain a complete tokenizer but no model
    config. Preserve online unknown/config-present loads; use only established
    absence or an explicitly offline load, and never search ambient models.
    """
    if cache_state != "absent" and not (cache_state == "unknown" and load_kwargs.get("local_files_only") is True):
        return None
    from transformers import PreTrainedConfig, PreTrainedModel

    repository = spec.pretrained_model_name_or_path
    revision = spec.revision
    candidates = []
    for name, component in loaded_components.items():
        source_spec = component_specs.get(name)
        source_type = getattr(source_spec, "type_hint", None)
        config_type = getattr(source_type, "config_class", None)
        if (
            not isinstance(source_type, type)
            or not issubclass(source_type, PreTrainedModel)
            or not isinstance(config_type, type)
            or not issubclass(config_type, PreTrainedConfig)
            or not isinstance(component, source_type)
            or not isinstance(getattr(component, "config", None), config_type)
            or getattr(source_spec, "pretrained_model_name_or_path", None) != repository
            or getattr(source_spec, "revision", None) != revision
            or getattr(component, "_diffusers_load_id", None) != source_spec.load_id
        ):
            continue
        candidates.append((name, component.config))
    return (candidates[0][0], deepcopy(candidates[0][1])) if len(candidates) == 1 else None


def _cuda_weight_loading_controls(*, model_type, offload_mode, device, dtype, lora_list, quant_config,
                                  unet, vae, controlnet, weight_variant):
    """Reject unsupported staging before manager mutation or component allocation."""
    if (model_type == CUSTOM_PIPELINE_MODEL_TYPE or offload_mode != OFFLOAD_MODE_GROUP_DISK
            or str(device) not in {'cuda', 'cuda:0'} or str(dtype).removeprefix('torch.') != 'bfloat16'
            or any(value is not None for value in (lora_list, quant_config, unet, vae, controlnet, weight_variant))):
        raise ValueError('CUDA weight loading requires built-in dense BF16 group_disk on cuda:0, without adapters, quantization, variants or component overrides.')


def _reviewed_weight_loading_census(snapshot, repository, revision, *, policy):
    from modiff.auto_resource import artifact_revision_cache_status
    from modiff.artifact_weight_memory import artifact_parameter_conversion_reserve, artifact_parameter_lower_bound
    from utils.huggingface import get_local_models

    # Use the ordinary installed-artifact validator, constrained to the SAME
    # managed cache as the reviewed pipeline index. Another complete cache
    # cannot bless an incomplete primary snapshot.
    cache_root = str(snapshot.parent.parent.parent)
    records = [dict(record, cache_dir=cache_root, cache_dirs=[cache_root]) for record in get_local_models(models_only=True)
               if record.get('id', '').casefold() == repository.casefold()]
    status = artifact_revision_cache_status(repository, revision, records)
    if not status.get('exactRevisionComplete') or not any(
        record.get('complete') is True and Path(record.get('path', '')).absolute() == snapshot
        for record in status.get('snapshots', ())
    ):
        raise ValueError(f'{policy} weight loading requires the complete exact cached primary snapshot.')
    bound = artifact_parameter_lower_bound(status, revision, 'bfloat16')
    reserve = artifact_parameter_conversion_reserve(status, revision, 'bfloat16')
    return bound, reserve


def _cuda_weight_loading_census(snapshot, repository, revision):
    from modiff.native_weight_loading import declared_cuda_weight_loaders

    bound, reserve = _reviewed_weight_loading_census(snapshot, repository, revision, policy='CUDA')
    if not declared_cuda_weight_loaders(reserve, bound):
        raise ValueError('CUDA weight loading requires reviewed uniform component classes and validated Safetensors headers.')
    return bound, reserve


def _prepare_ssd_weight_loading(model_type, repository, revision, index_filename, workflow_id, controls):
    from modiff.safetensors_streaming import (
        METAL_QUALIFICATION, STREAMABLE_CLASSES, require_streaming_capacity, streaming_cache_limit, streaming_weight_budget,
        supports_streaming_profile,
    )

    device = controls.get('device')
    dtype = str(controls.get('dtype')).removeprefix('torch.')
    if METAL_QUALIFICATION and str(device) == 'mps:0':
        from modiff.flux3_metal_qualification import prepare
        return prepare(model_type, repository, revision, index_filename, workflow_id, controls)
    if (not supports_streaming_profile(model_type, repository, workflow_id, dtype)
            or controls.get('offload_mode') != OFFLOAD_MODE_GROUP_DISK
            or controls.get('auto_offload', True) is not True
            or controls.get('weight_format', 'native') != 'native'
            or controls.get('lora_list') not in (None, [])
            or any(controls.get(key) is not None for key in ('quant_config', 'unet', 'vae', 'controlnet'))):
        raise ValueError('SSD streaming requires a reviewed native BF16 checkpoint, SSD group offload, and no component overrides or adapters.')
    snapshot = exact_cached_snapshot_path(repository, revision, index_filename).absolute()
    _, census = _reviewed_weight_loading_census(snapshot, repository, revision, policy='SSD-streamed')
    budget = streaming_weight_budget(census)
    if budget is None:
        raise ValueError('SSD streaming requires complete, supported safetensors component metadata.')
    weighted = census['components']
    limit = streaming_cache_limit(weighted.get('transformer', {}).get('requestedPayloadBytes'))
    cache_bytes = require_streaming_capacity(budget, device, cache_limit=limit)
    streamed = {name for name, item in weighted.items()
                if (item['loaderLibrary'], item['loaderClass']) in STREAMABLE_CLASSES}
    return {'snapshot': snapshot, 'repository': repository, 'revision': revision, 'device': device,
            'cache_limit': limit, 'cache_bytes': cache_bytes,
            'weighted': weighted, 'streamed': streamed, 'resident': set(weighted) - streamed, 'budget': budget}


def _validate_ssd_weight_loading_specs(pipeline, context):
    if getattr(pipeline._components_manager, '_auto_offload_enabled', False):
        raise ValueError('Release the active global CPU offload owner before loading streamed components.')
    actual = {name for name, spec in pipeline._component_specs.items()
              if isinstance(getattr(spec, 'type_hint', None), type) and issubclass(spec.type_hint, torch.nn.Module)}
    if context.get('windows_qualification'):
        if actual != {'text_encoder', 'transformer', 'vae'} or context['streamed'] != {'text_encoder'}:
            raise ValueError('Windows qualification requires the three original Klein neural components.')
        # The existing packed-weight owner validates the denoiser. The VAE
        # retains its normal Group CPU hooks. Only the encoder is streamed.
        actual = {'text_encoder'}
    if actual != set(context['weighted']):
        raise ValueError('SSD-streaming component inventory differs from the installed checkpoint.')
    for name, item in context['weighted'].items():
        spec = pipeline._component_specs[name]
        official = getattr(importlib.import_module(item['loaderLibrary']), item['loaderClass'])
        if (spec.type_hint is not official or spec.pretrained_model_name_or_path != context['repository']
                or spec.revision != context['revision'] or spec.subfolder != name
                or spec.default_creation_method != 'from_pretrained' or spec.variant is not None
                or spec.config is not None):
            raise ValueError(f'SSD streaming cannot preserve the native component declaration for {name}.')


def _prepare_cuda_weight_loading(*, model_type, repository, revision, index_filename):
    from modiff.diffusers_profiles import resolve_execution_profiles_for_loader
    from modiff.native_image_auto_placement import declared_image_owner
    from modiff.runtime_environment import diffusers_parallel_loading_enabled

    profiles, reason = resolve_execution_profiles_for_loader('modules.ModularDiffusers', 'ModelsLoader',
                                                            {'model_type': model_type, 'repo_id': repository})
    if (reason or len(profiles) != 1 or profiles[0].execution_path != 'modular-diffusers'
            or OFFLOAD_MODE_GROUP_DISK not in profiles[0].supported_offload_modes
            or not profiles[0].modes
            or not all(declared_image_owner(profiles[0], repository, mode) for mode in profiles[0].modes)):
        raise ValueError('CUDA weight loading requires an exact declared built-in native image profile.')
    snapshot = exact_cached_snapshot_path(repository, revision, index_filename).absolute()
    bound, reserve = _cuda_weight_loading_census(snapshot, repository, revision)
    context = {'repository': repository, 'revision': revision, 'snapshot': snapshot,
               'bound': bound, 'reserve': reserve, 'parallel': diffusers_parallel_loading_enabled(), 'configs': {}}
    _assert_cuda_weight_loading_capacity(context)
    return context


def _cuda_weight_loading_config(context, name):
    path = resolve_snapshot_cache_file(context['snapshot'] / name / 'config.json', snapshot=context['snapshot'],
                                       cache_root=_containing_hf_cache_root(context['snapshot']),
                                       repository=context['repository'])
    with path.open('rb') as reader:
        raw = reader.read(MAX_REVIEWED_PIPELINE_INDEX_BYTES + 1)
    if len(raw) > MAX_REVIEWED_PIPELINE_INDEX_BYTES:
        raise ValueError('CUDA weight loading component config exceeds its bounded JSON limit.')
    document = json.loads(raw.decode('utf-8'), object_pairs_hook=_reject_duplicate_pipeline_index_keys,
                          parse_constant=_reject_nonfinite_pipeline_index_number)
    if not isinstance(document, dict):
        raise ValueError('CUDA weight loading requires an object component config.')
    _validate_reviewed_json_shape(document, description='CUDA weight loading component config')
    # These initial reviewed classes have uniform checkpoint parameters. Remote
    # mappings, checkpoint quantizers and dtype overrides need a separate
    # declaration; the requested-BF16 census cannot price them.
    forbidden = {'quantization_config', 'auto_map', 'dtype_plan', '_dtype_plan', 'keep_in_fp32_modules',
                 '_keep_in_fp32_modules', '_keep_in_fp32_modules_strict'}
    def has_override(value):
        if isinstance(value, dict):
            return any(key in forbidden and item not in (None, {}, [], ()) or has_override(item)
                       for key, item in value.items())
        return isinstance(value, list) and any(has_override(item) for item in value)
    if has_override(document):
        raise ValueError('CUDA weight loading does not admit component quantizers, remote mappings or dtype overrides.')
    declaration = context['reserve']['components'][name]
    if declaration['loaderLibrary'] == 'transformers':
        if document.get('model_type') != 'qwen3':
            raise ValueError('CUDA weight loading component config does not match its reviewed class.')
    elif document.get('_class_name') != declaration['loaderClass']:
        raise ValueError('CUDA weight loading component config does not match its reviewed class.')
    return hashlib.sha256(raw).hexdigest()


def _validate_cuda_weight_loading_specs(pipeline, context):
    """Check ALL weighted specs before the first official weight load."""
    weighted = set(context['bound']['components'])
    actual = {name for name, spec in pipeline._component_specs.items()
              if isinstance(getattr(spec, 'type_hint', None), type) and issubclass(spec.type_hint, torch.nn.Module)}
    if actual != weighted:
        raise ValueError('CUDA weight loading component inventory differs from its validated header census.')
    for name in sorted(weighted):
        spec = pipeline._component_specs[name]
        declaration = context['reserve']['components'][name]
        official_class = getattr(importlib.import_module(declaration['loaderLibrary']), declaration['loaderClass'])
        if (spec.type_hint is not official_class or spec.name != name
                or spec.default_creation_method != 'from_pretrained'
                or spec.pretrained_model_name_or_path != context['repository']
                or spec.revision != context['revision'] or spec.subfolder != name
                or spec.variant is not None or spec.config is not None
                or any(getattr(official_class, field, None) for field in
                       ('_keep_in_fp32_modules', '_keep_in_fp32_modules_strict', '_dtype_plan'))):
            raise ValueError(f'CUDA weight loading has an unreviewed class or loading contract for {name}.')
        context['configs'][name] = _cuda_weight_loading_config(context, name)


def _assert_cuda_weight_loading_capacity(context, name=None):
    """Actual free capacity is authoritative, including zero; no allocator credit."""
    from modiff.artifact_weight_memory import native_parameter_conversion_reserve
    from modiff.hardware import get_hardware_snapshot
    from modiff.runtime_environment import diffusers_parallel_loading_enabled

    if diffusers_parallel_loading_enabled() is not context['parallel']:
        raise ValueError('The captured library loading policy changed; retry CUDA weight loading.')
    bound, reserve = context['bound'], context['reserve']
    if name is not None:
        current_bound, current_reserve = _cuda_weight_loading_census(
            context['snapshot'], context['repository'], context['revision'],
        )
        if current_bound != bound or current_reserve != reserve:
            raise ValueError('The reviewed Safetensors header census changed before CUDA weight loading.')
        size = bound['components'][name]
        bound = {**bound, 'components': {name: size}, 'totalBytes': size, 'largestComponentBytes': size}
        reserve = {**reserve, 'components': {name: reserve['components'][name]}}
        if _cuda_weight_loading_config(context, name) != context['configs'][name]:
            raise ValueError('The reviewed component config changed before CUDA weight loading.')
    minimum = native_parameter_conversion_reserve(
        reserve, lower_bound=bound, execution_path='modular-diffusers', offload_mode='group_disk',
        device='cuda:0', dtype='bfloat16', weight_loading_mode='cuda', parallel_loading=context['parallel'],
    )
    hardware = get_hardware_snapshot(refresh=True, torch_module=torch)
    devices = [device for device in hardware.get('devices', ()) if device.get('device') == 'cuda:0'
               and device.get('backend') == 'cuda' and device.get('memory_kind') == 'dedicated']
    system = hardware.get('system', {})
    device = devices[0] if len(devices) == 1 else {}
    capacities = (system.get('ram_total'), system.get('ram_available'),
                  device.get('planning_memory_total'), device.get('planning_memory_free'))
    if (not minimum or not all(type(value) is int and value >= 0 for value in capacities)
            or not capacities[0] or not capacities[2]):
        raise ValueError('CUDA weight loading requires fresh dedicated primary CUDA and RAM capacity observations.')
    ram_total, ram_free, gpu_total, gpu_free = capacities
    if ram_free > ram_total or gpu_free > gpu_total:
        raise ValueError('CUDA weight loading capacity observations exceed their physical totals.')
    ram_required = minimum['systemRamBytes'] + max(4 * 1024**3, ram_total // 10)
    gpu_required = bound['largestComponentBytes'] + max(2 * 1024**3, gpu_total // 10)
    if ram_free < ram_required or gpu_free < gpu_required:
        raise ValueError(f'CUDA weight loading capacity refused: RAM needs {ram_required} bytes, {ram_free} available; '
                         f'VRAM needs {gpu_required} bytes, {gpu_free} available.')


def _clear_nf4_failure_tracebacks(error):
    """Keep diagnostic text, not failed official-loader tensor-owning frames."""
    pending, seen = [error], set()
    while pending and len(seen) < 64:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        pending.extend((current.__cause__, current.__context__, getattr(current, 'original_error', None)))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
            current.__traceback__ = None


def _discard_fresh_nf4_components(pipeline, created):
    """Dispose only failed fresh owners, without retrying a CPU allocation.

    A failed manager.add can have published the component before its CPU hook
    raises. Empty its doomed tensor owners first; official unload can then
    remove that partial registration without another device copy.
    """
    from accelerate.hooks import remove_hook_from_module
    for component in created.values():
        if isinstance(component, torch.nn.Module):
            remove_hook_from_module(component, recurse=True)
            for module in component.modules():
                for parameter in module._parameters.values():
                    if parameter is not None and hasattr(parameter, 'quant_state'):
                        parameter.quant_state = None
                        if hasattr(parameter, 'module'):
                            parameter.module = None
                if hasattr(module, 'quant_state'):
                    module.quant_state = None
                module._parameters.clear()
                module._buffers.clear()
    # Include a name even if register_components raised midway through add().
    pipeline.unload_components(names=[name for name, component in created.items()
                                     if getattr(pipeline, name, None) is component])
    manager = pipeline._components_manager
    if manager._auto_offload_enabled is not True:
        # The exact entry contract excluded other neural owners. A failed hook
        # rebuild can leave the official manager disabled; restore its policy
        # only after the now-empty owned registrations have been removed.
        manager.enable_auto_cpu_offload(manager._auto_offload_device)


def load_components_strict(
    pipeline,
    names,
    *,
    required_names,
    model_id,
    dtype,
    offload_mode,
    quant_config,
    diagnostics,
    component_load_kwargs,
    incremental_group_offload=None,
    selected_components=None,
    deferred_group_offload_components=(),
    cuda_weight_loading=None,
    weight_format_binding=None,
    ssd_weight_loading=None,
    packed_disk_provider=None,
):
    if names is None:
        names = [
            name
            for name in pipeline._component_specs.keys()
            if pipeline._component_specs[name].default_creation_method == "from_pretrained"
            and pipeline._component_specs[name].pretrained_model_name_or_path is not None
            and getattr(pipeline, name, None) is None
        ]
    elif isinstance(names, str):
        names = [names]
    elif not isinstance(names, list):
        raise ValueError(f"Invalid type for names: {type(names)}")

    required_names = set(required_names or [])
    if incremental_group_offload:
        group_names = incremental_group_offload.get('component_names', GROUP_OFFLOAD_COMPONENTS)
        resident = set(incremental_group_offload.get('resident_components', ()))
        for name in names:
            if (name in group_names and name in pipeline._component_specs and name not in resident
                    and name not in (ssd_weight_loading or {}).get('streamed', ())):
                declared_type = getattr(pipeline._component_specs[name], 'type_hint', None)
                if getattr(declared_type, '_supports_group_offloading', True) is False:
                    raise RuntimeError(f'{name} does not support group offloading in its official library. '
                                       'Choose a reviewed component placement before loading weights.')
    # These are the caller's explicitly selected reuse/override inputs, never a
    # manager-wide or ambient lookup. The binding helper still proves the exact
    # declared model type and complete artifact load id before copying a config.
    loaded_components = dict(selected_components or {})
    components_to_load = [name for name in names if name in pipeline._component_specs]
    deferred = set(deferred_group_offload_components)
    if packed_disk_provider and (not incremental_group_offload or 'transformer' not in components_to_load
            or 'transformer' in deferred or getattr(pipeline, 'transformer', None) is not None):
        raise ValueError("FP8 disk loading requires a fresh denoiser and immediate SSD group offload.")
    text_nf4 = getattr(weight_format_binding, 'text_encoder_quantization', None)
    if text_nf4 is not None:
        from modiff.flux3_text_encoder_quantization import validate_text_encoder_nf4_descriptor
        validate_text_encoder_nf4_descriptor(text_nf4)
        fresh_names = {'text_encoder', 'tokenizer', 'transformer', 'vae'}
        manager = pipeline._components_manager
        if (set(names) != fresh_names or len(names) != len(fresh_names)
                or set(components_to_load) != fresh_names or not fresh_names <= required_names
                or selected_components or deferred or incremental_group_offload or cuda_weight_loading is not None
                or offload_mode != OFFLOAD_MODE_MODEL_CPU or manager._auto_offload_enabled is not True
                or any(getattr(pipeline, name, None) is not None for name in fresh_names)
                or any(not pipeline._component_specs[name].pretrained_model_name_or_path for name in fresh_names)
                or any(isinstance(value, torch.nn.Module) for value in manager.components.values())
                or manager.model_hooks):
            raise ValueError('Deferred parent NF4 loading requires all four fresh components, no reuse or overrides, and an empty neural Model CPU manager.')
        components_to_load = ['text_encoder', 'tokenizer', 'transformer', 'vae']
    if cuda_weight_loading is not None:
        if (not incremental_group_offload or incremental_group_offload['mode'] != OFFLOAD_MODE_GROUP_DISK or deferred
                or quant_config is not None
                or set(selected_components or {}) & set(cuda_weight_loading['bound']['components'])
                or not set(cuda_weight_loading['bound']['components']) <= set(components_to_load)):
            raise ValueError('CUDA weight loading requires fresh unmodified components and immediate disk hooks.')
        _validate_cuda_weight_loading_specs(pipeline, cuda_weight_loading)
    if ssd_weight_loading is not None:
        _validate_ssd_weight_loading_specs(pipeline, ssd_weight_loading)
    components_to_load = ([name for name in components_to_load if name not in deferred]
                          + [name for name in components_to_load if name in deferred])
    unknown_names = [name for name in names if name not in pipeline._component_specs]
    if unknown_names:
        diagnostics.setdefault("components_unknown", []).extend(unknown_names)
        if required_names.intersection(unknown_names):
            missing = sorted(required_names.intersection(unknown_names))
            raise RuntimeError(f"Required Diffusers component specs are missing: {', '.join(missing)}")
        logger.warning("Unknown components will be ignored: %s", unknown_names)

    # Keep an explicit outer component bar around individually loaded modular
    # components. Nested Diffusers/Transformers shard and weight bars then
    # inherit the component rank, while a component with a silent placement
    # phase still leaves a truthful "which component" status in the queue.
    created, pending_text, component = {}, None, None
    succeeded = False
    try:
        text_nf4_capacity = None
        for name in diffusers_logging.tqdm(
            components_to_load,
            desc="Loading model components",
            disable=True,
        ):
            spec = pipeline._component_specs[name]
            load_kwargs = component_load_kwargs_for(name, component_load_kwargs)
            pack = name == 'transformer' and packed_disk_provider
            if pack:
                load_kwargs['device_map'] = {'': str(incremental_group_offload['device'])}
            if text_nf4 is not None:
                from modiff.flux3_text_encoder_quantization import assert_text_encoder_nf4_loading_capacity
                text_nf4_capacity = assert_text_encoder_nf4_loading_capacity(
                    weight_format_binding, name, context=text_nf4_capacity)
                diagnostics['text_encoder_loading_capacity'] = text_nf4_capacity['checks']
            if text_nf4 is not None and name == 'text_encoder':
                from transformers import Qwen3VLForConditionalGeneration
                if (spec.type_hint is not Qwen3VLForConditionalGeneration
                        or spec.pretrained_model_name_or_path != weight_format_binding.recipe['repository']
                        or spec.revision != weight_format_binding.recipe['revision'] or spec.subfolder != 'text_encoder'
                        or spec.variant is not None or load_kwargs.get('device_map') != {'': 'cuda:0'}
                        or getattr(pipeline._components_manager, '_auto_offload_enabled', False) is not True):
                    raise ValueError('Parent text encoder NF4 requires its exact native source and explicit CUDA load followed by manager CPU hooks.')
            staged = cuda_weight_loading is not None and name in cuda_weight_loading['bound']['components']
            if staged:
                _assert_cuda_weight_loading_capacity(cuda_weight_loading, name)
                load_kwargs.update(device_map='cuda:0', low_cpu_mem_usage=True, local_files_only=True, use_safetensors=True,
                                   cache_dir=str(cuda_weight_loading['snapshot'].parent.parent.parent))
            if (
                "trust_remote_code" in load_kwargs
                and getattr(pipeline, "_pretrained_model_name_or_path", None) is not None
                and spec.pretrained_model_name_or_path != pipeline._pretrained_model_name_or_path
            ):
                load_kwargs.pop("trust_remote_code", None)

            if not spec.pretrained_model_name_or_path:
                diagnostics.setdefault("components_skipped", []).append(
                    {"name": name, "reason": "no pretrained model path"}
                )
                continue

            handoff_device = None
            try:
                if weight_format_binding is not None and name == "transformer":
                    weight_format_binding.assert_current()
                config_cache_state = None
                if "config" not in load_kwargs:
                    config_cache_state = _processor_model_config_cache_state(spec, model_id=model_id, load_kwargs=load_kwargs)
                    binding = _processor_model_config_binding(
                        spec, pipeline._component_specs, loaded_components, load_kwargs=load_kwargs,
                        cache_state=config_cache_state,
                    )
                    if binding is not None:
                        source_name, config = binding
                        load_kwargs["config"] = config
                        diagnostics.setdefault("processor_config_bindings", {})[name] = {
                            "component": source_name,
                            "load_id": pipeline._component_specs[source_name].load_id,
                        }
                try:
                    if name in (ssd_weight_loading or {}).get('streamed', ()):
                        from modiff.safetensors_streaming import load_streamed_component

                        item = ssd_weight_loading['weighted'][name]
                        component = load_streamed_component(
                            ssd_weight_loading['snapshot'], name, spec.type_hint, item['loaderLibrary'],
                            load_kwargs['torch_dtype'], ssd_weight_loading['device'],
                            cpu_cache_bytes=ssd_weight_loading['cache_bytes'] if name == 'transformer' else 0,
                            **({'metal_qualification': True} if ssd_weight_loading.get('metal_qualification') else {}),
                            **({'windows_qualification': True} if ssd_weight_loading.get('windows_qualification') else {}),
                        )
                        component._diffusers_load_id = spec.load_id
                    else:
                        component = spec.load(**load_kwargs)
                except Exception as initial_error:
                    # An ordinary online load gets the first opportunity to fetch
                    # its own config. Retry once only when that attempt establishes
                    # a NEW exact-pin Hub negative marker; transport/access/parse
                    # failures with unknown or present config retain normal errors.
                    if staged or ssd_weight_loading is not None or "config" in load_kwargs or config_cache_state != "unknown":
                        raise
                    cache_state_after = _processor_model_config_cache_state(spec, model_id=model_id, load_kwargs=load_kwargs)
                    if cache_state_after != "absent":
                        raise
                    binding = _processor_model_config_binding(
                        spec, pipeline._component_specs, loaded_components, load_kwargs=load_kwargs,
                        cache_state=cache_state_after,
                    )
                    if binding is None:
                        raise
                    source_name, config = binding
                    load_kwargs["config"] = config
                    diagnostics.setdefault("processor_config_bindings", {})[name] = {
                        "component": source_name,
                        "load_id": pipeline._component_specs[source_name].load_id,
                    }
                    diagnostics.setdefault("processor_config_retries", {})[name] = {
                        "error": str(initial_error) or type(initial_error).__name__,
                        "traceback": traceback.format_exc(),
                    }
                    component = spec.load(**load_kwargs)
                if text_nf4 is not None or ssd_weight_loading is not None:
                    created[name] = component
                if weight_format_binding is not None and name == "transformer":
                    weight_format_binding.assert_current()
                    execution = weight_format_binding.apply_execution(pipeline, component)
                    if execution is not None:
                        diagnostics['weight_format_execution'] = execution
                if text_nf4 is not None and name == 'text_encoder':
                    from modiff.flux3_text_encoder_quantization import validate_text_encoder_nf4_model
                    validate_text_encoder_nf4_model(component, text_nf4, device='cuda:0')
                if staged:
                    if (type(component) is not spec.type_hint or getattr(component, 'hf_quantizer', None) is not None
                            or any(getattr(module, '_hf_hook', None) is not None for module in component.modules())
                            or any(parameter.dtype != dtype or str(parameter.device) != 'cuda:0'
                                   for parameter in component.parameters())):
                        raise ValueError(f'Official CUDA loading did not materialize uniform BF16 primary-GPU parameters for {name}.')
                if pack:
                    diagnostics['packed_transformer'] = {
                        'provider': pack, 'layers': prepare_packed_transformer(component, pack),
                    }
                if (load_kwargs.get("quantization_config") is not None and name not in loaded_components
                        and getattr(pipeline, name, None) is None
                        and not load_kwargs.get("trust_remote_code") and weight_format_binding is None
                        and not staged and ssd_weight_loading is None and incremental_group_offload is None):
                    from modiff.quantized_cpu_handoff import prepare_quantized_cpu_handoff

                    try:
                        handoff_device = prepare_quantized_cpu_handoff(
                            component, quantization_config=load_kwargs["quantization_config"],
                            offload_mode=offload_mode, manager=getattr(pipeline, "_components_manager", None),
                        )
                    except Exception as error:
                        # A retained diagnostic must not keep gigabytes of the
                        # unregistered owner alive through completed move frames.
                        component = None
                        traceback.clear_frames(error.__traceback__)
                        raise
            except Exception as exc:
                traceback_text = traceback.format_exc()
                failure = {
                    "name": name,
                    "required": name in required_names,
                    "error": str(exc) or type(exc).__name__,
                    "traceback": traceback_text,
                    "load_kwargs": safe_diagnostic_value(load_kwargs),
                }
                diagnostics.setdefault("components_failed", []).append(failure)
                if staged or name in required_names:
                    raise RequiredComponentLoadError(
                        name,
                        model_id,
                        load_kwargs.get("torch_dtype", dtype),
                        offload_mode,
                        component_quant_config_summary(quant_config),
                        exc,
                        traceback_text,
                    ) from exc
                logger.warning("Optional Diffusers component %s failed to load: %s", name, exc)
                continue

            if text_nf4 is not None:
                if name == 'text_encoder':
                    # Keep the packed owner on CUDA until both CPU loaders return.
                    pending_text = component
                    loaded_components[name] = component
                    component = None
                    continue
            if handoff_device is not None:
                from modiff.quantized_cpu_handoff import discard_failed_cpu_handoff, finish_quantized_cpu_handoff

                strategy = getattr(pipeline._components_manager, "_offload_strategy", None)
                try:
                    pipeline.register_components(**{name: component})
                    finish_quantized_cpu_handoff(handoff_device)
                except BaseException as error:
                    diagnostics.setdefault("packed_handoff_failures", {})[name] = traceback.format_exc()
                    _clear_nf4_failure_tracebacks(error)
                    try:
                        discard_failed_cpu_handoff(pipeline, name, component, handoff_device, strategy)
                    except Exception as cleanup_error:
                        diagnostics.setdefault("packed_handoff_cleanup_failures", {})[name] = str(cleanup_error)
                        _clear_nf4_failure_tracebacks(cleanup_error)
                    component = None
                    raise
                diagnostics.setdefault("bounded_packed_cpu_handoff", []).append(name)
            else:
                pipeline.register_components(**{name: component})
            if staged:
                # A failed hook installation cannot leave a component eligible for
                # default-policy reuse. Successful publication replaces this marker.
                component._modiff_modular_runtime_policy = {'configuration_failed': True}
            loaded_components[name] = component
            diagnostics.setdefault("components_loaded", []).append(name)

            if (incremental_group_offload and name in group_names and name not in deferred
                    and name not in (ssd_weight_loading or {}).get('streamed', ())):
                result = apply_component_group_offload(
                    pipeline,
                    component_names=[name],
                    device=incremental_group_offload["device"],
                    mode=incremental_group_offload["mode"],
                    node_id=incremental_group_offload["node_id"],
                    scope=incremental_group_offload["scope"],
                    **({"synchronous_components": incremental_group_offload["synchronous_components"]}
                       if "synchronous_components" in incremental_group_offload else {}),
                    **({"offload_root": incremental_group_offload["offload_root"]}
                       if incremental_group_offload.get("offload_root") is not None else {}),
                    **({"leaf_level_components": incremental_group_offload["leaf_level_components"]}
                       if "leaf_level_components" in incremental_group_offload else {}),
                    **({"resident_components": incremental_group_offload["resident_components"]}
                       if "resident_components" in incremental_group_offload else {}),
                )
                if result.applied:
                    offload_diag = diagnostics.setdefault("offload", {})
                    offload_diag["incremental"] = True
                    offload_diag["method"] = result.method
                    offload_diag["mode"] = result.mode
                    offload_diag["components"] = sorted(set(offload_diag.get("components", []) + result.components))
                    if result.disk_path:
                        offload_diag["disk_path"] = result.disk_path
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                elif staged or pack:
                    raise RuntimeError(f'CUDA weight loading requires immediate official disk hooks for {name}.')

        if text_nf4 is not None:
            assert_text_encoder_nf4_loading_capacity(
                weight_format_binding, 'text_encoder', context=text_nf4_capacity, registering=True)
            validate_text_encoder_nf4_model(pending_text, text_nf4, device='cuda:0')
            pipeline.register_components(text_encoder=pending_text)
            diagnostics['text_encoder_quantization'] = validate_text_encoder_nf4_model(
                pending_text, text_nf4, device='cpu')
            diagnostics.setdefault('components_loaded', []).append('text_encoder')
            diagnostics['text_encoder_loading_schedule'] = text_nf4['loadingSchedule']
        succeeded = True
    except BaseException as error:
        if text_nf4 is not None:
            diagnostics['text_encoder_loading_failure'] = traceback.format_exc()
            _clear_nf4_failure_tracebacks(error)
            try:
                _discard_fresh_nf4_components(pipeline, created)
            except Exception as cleanup_error:
                diagnostics['text_encoder_cleanup_failure'] = str(cleanup_error)
                _clear_nf4_failure_tracebacks(cleanup_error)
                logger.exception('Failed fresh parent NF4 owner cleanup')
        if ssd_weight_loading is not None and created:
            diagnostics['ssd_streaming_loading_failure'] = traceback.format_exc()
            try:
                pipeline.unload_components(names=[name for name, model in created.items()
                                                 if getattr(pipeline, name, None) is model])
            except Exception:
                logger.exception('Failed to release a partial SSD streaming owner')
        raise
    finally:
        if ssd_weight_loading is not None and not succeeded:
            component = None
            loaded_components.clear()
            created.clear()
        if text_nf4 is not None:
            # Even a caller retaining RequiredComponentLoadError must not keep
            # the pending CUDA owner through this still-visible frame.
            pending_text = component = None
            loaded_components.clear()
            created.clear()
            if not succeeded:
                diagnostics['text_encoder_loading_aborted'] = True
                import gc
                gc.collect()


def normalize_quant_config_input(config):
    if config is None:
        return None
    if isinstance(config, str):
        if config.strip() == "":
            return None
        raise TypeError(
            "Quant Config must be connected to a Quantization Config node output. "
            f"Received unresolved string value {config!r}."
        )
    if hasattr(config, "quant_mapping"):
        config = config.quant_mapping
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(
        "Quant Config must be a component-to-config mapping from Quantization Config node. "
        f"Received {type(config).__name__}."
    )


@dataclass(frozen=True)
class _PreparedLoraAdapters:
    pipeline: object
    resolved: tuple[ResolvedLoraDescriptor, ...]
    scheduler: object | None


def update_lora_adapters(lora_node, lora_list, *, component_adapter=None):
    """Replace Modular LoRAs only after every identity and file header is revalidated.

    Diffusers still owns model/component key compatibility. A later upstream
    compatibility failure cannot be made transactional by this lifecycle API.
    """

    from modiff.flux3_lora_contract import require_selected_flux3_lifecycle
    require_selected_flux3_lifecycle(lora_node, component_adapter)
    resolved = resolve_lora_descriptors(lora_list)
    if component_adapter is not None:
        from modiff.native_component_lora import SelectedComponentLifecycle
        if type(component_adapter) is not SelectedComponentLifecycle:
            raise ValueError('Unreviewed selected component lifecycle adapter.')
        if component_adapter.assert_runtime_binding()[1] is not lora_node:
            raise ValueError('Selected lifecycle belongs to a different actual pipeline.')
        component_adapter.preflight(resolved)
        scheduler = _prepare_lora_scheduler_override(lora_node, resolved)
        for item in resolved:
            if resolve_lora_descriptors(lora_list) != resolved:
                raise ValueError('Component adapter artifacts changed before injection.')
            component_adapter.load(item)
        component_adapter.activate([item.adapter_name for item in resolved], [item.scale for item in resolved])
        if resolve_lora_descriptors(lora_list) != resolved:
            raise ValueError('Component adapter artifacts changed during injection.')
        lora_node._modiff_lora_identities = {item.adapter_name: item.descriptor_sha256 for item in resolved}
        return _PreparedLoraAdapters(lora_node, tuple(resolved), scheduler)
    get_adapters = getattr(lora_node, "get_list_adapters", None)
    load = getattr(lora_node, "load_lora_weights", None)
    activate = getattr(lora_node, "set_adapters", None)
    if not callable(get_adapters) or not callable(load) or not callable(activate):
        raise ValueError("This Modular pipeline does not expose the reviewed Diffusers LoRA lifecycle API.")

    listed = get_adapters() or {}
    if not isinstance(listed, Mapping):
        raise ValueError("The Modular pipeline returned an invalid loaded-adapter inventory.")
    loaded_adapters = {str(adapter) for adapters in listed.values() for adapter in (adapters or [])}
    unload = getattr(lora_node, "unload_lora_weights", None)
    delete = getattr(lora_node, "delete_adapters", None)
    if loaded_adapters and not callable(unload) and not callable(delete):
        raise ValueError("The Modular pipeline cannot safely replace its existing LoRA adapters.")

    # Scheduler construction is also a preflight: an invalid/incompatible
    # override must not unload a currently working adapter set.
    scheduler = _prepare_lora_scheduler_override(lora_node, resolved)

    if loaded_adapters:
        if callable(unload):
            unload()
        else:
            for adapter_name in sorted(loaded_adapters):
                delete(adapter_name)

    for item in resolved:
        load(
            str(item.load_directory),
            weight_name=item.weight_name,
            adapter_name=item.adapter_name,
            use_safetensors=True,
        )
    activate(
        [item.adapter_name for item in resolved],
        [item.scale for item in resolved],
    )
    lora_node._modiff_lora_identities = {item.adapter_name: item.descriptor_sha256 for item in resolved}
    return _PreparedLoraAdapters(
        pipeline=lora_node,
        resolved=tuple(resolved),
        scheduler=scheduler,
    )


def _prepare_lora_scheduler_override(
    pipeline,
    resolved: list[ResolvedLoraDescriptor],
):
    override = scheduler_override_contract(resolved)
    if override is None:
        return None
    scheduler_class, scheduler_config = override
    current_scheduler = getattr(pipeline, "scheduler", None)
    if current_scheduler is None:
        raise ValueError("The selected LoRA requires a scheduler, but the pipeline does not expose one.")
    if not callable(getattr(pipeline, "update_components", None)):
        raise ValueError("The selected LoRA requires a pipeline that can update its scheduler component.")
    effective_config = reviewed_scheduler_effective_config(
        scheduler_class,
        current_scheduler.config,
        scheduler_config,
    )
    scheduler = scheduler_class.from_config(effective_config)
    if type(scheduler) is not scheduler_class:
        raise ValueError(
            f"Diffusers scheduler {scheduler_class.__name__!r} did not construct an exact scheduler instance."
        )
    return scheduler


def apply_lora_scheduler_override(pipeline, lora_list=None, *, prepared=None):
    """Apply one explicit scheduler contract supplied by distilled LoRAs."""
    if prepared is not None:
        if lora_list is not None or not isinstance(prepared, _PreparedLoraAdapters):
            raise TypeError("Prepared LoRA scheduler state must come directly from update_lora_adapters().")
        if prepared.pipeline is not pipeline:
            raise ValueError("Prepared LoRA scheduler state belongs to a different pipeline.")
        scheduler = prepared.scheduler
    else:
        resolved = resolve_lora_descriptors(lora_list)
        scheduler = _prepare_lora_scheduler_override(pipeline, resolved)
    if scheduler is None:
        return None
    pipeline.update_components(scheduler=scheduler)
    return scheduler


class QuantizationConfigNode(NodeBase):
    label = "Quantization Config"
    category = "loader"
    resizable = True
    skipParamsCheck = True

    params = {
        "model_id": {
            "label": "Model ID",
            "display": "modelselect",
            "type": "string",
            "value": {"source": "hub", "value": ""},
            "fieldOptions": {
                "noValidation": True,
                "sources": ["hub", "local"],
            },
        },
        "subfolder": {
            "label": "Subfolder",
            "type": "string",
            "value": "transformer",
        },
        "load_layers_button": {
            "label": "Load Model Layers",
            "display": "ui_button",
            "value": False,
            "onChange": "update_skip_modules",
        },
        "component": {
            "label": "Component",
            "type": "string",
            "options": ["transformer", "text_encoder", "qwen_low_vram"],
            "value": "transformer",
        },
        "quant_type": {
            "label": "Quant Type",
            "type": "string",
            "options": ["bnb_4bit", "bnb_8bit", "quanto_float8", "torchao_float8"],
            "value": "bnb_4bit",
            "onChange": {
                "bnb_4bit": ["bnb_4bit_quant_type", "bnb_4bit_compute_dtype", "bnb_4bit_use_double_quant"],
                "bnb_8bit": ["llm_int8_threshold", "llm_int8_has_fp16_weight"],
            },
        },
        "bnb_4bit_quant_type": {
            "label": "4-bit Quant Type",
            "type": "string",
            "options": ["nf4", "fp4"],
            "value": "nf4",
        },
        "bnb_4bit_compute_dtype": {
            "label": "Compute Dtype",
            "type": "string",
            "options": ["", "float32", "float16", "bfloat16"],
            "value": "",
        },
        "bnb_4bit_use_double_quant": {
            "label": "Double Quant",
            "type": "boolean",
            "value": False,
        },
        "llm_int8_threshold": {
            "label": "Int8 Threshold",
            "type": "float",
            "display": "slider",
            "default": 6.0,
            "min": 0.0,
            "max": 10.0,
            "step": 0.5,
        },
        "llm_int8_has_fp16_weight": {
            "label": "Has FP16 Weight",
            "type": "boolean",
            "value": False,
        },
        "llm_int8_skip_modules": {
            "label": "Skip Modules",
            "type": "string",
            "display": "select",
            "options": [],
            "fieldOptions": {"multiple": True},
            "value": [],
        },
        "skip_module_names": {
            "label": "Skip Module Names",
            "type": "string",
            "value": "",
            "description": "Comma-separated module paths. Leave layer selections empty when using explicit names.",
        },
        "quantization_config": {
            "label": "Quantization Config",
            "type": "quant_config",
            "display": "output",
        },
        "config_info": {
            "label": "Quantization Config Info",
            "type": "string",
            "display": "output",
        },
    }

    def __init__(self, node_id=None):
        super().__init__(node_id)
        self._cached_layers = {}

    def _get_model_layers(self, model_id, subfolder):
        """Load model with empty weights and extract block-level layer groups."""
        cache_key = f"{model_id}|{subfolder}"
        if cache_key in self._cached_layers:
            return self._cached_layers[cache_key]

        try:
            import torch.nn as nn
            from accelerate import init_empty_weights
            from diffusers import AutoModel

            config = AutoModel.load_config(model_id, subfolder=subfolder)

            if "_class_name" not in config:
                raise ValueError(f"Config at {model_id}/{subfolder} doesn't contain '_class_name'")

            with init_empty_weights():
                # AutoModel is the public model boundary. Reaching into the
                # standard-pipeline loader internals from a Modular adapter
                # couples the two pipeline systems and breaks the upstream
                # separation contract.
                model = AutoModel.from_config(config)

            # Get all Linear layer names
            linear_layers = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]

            # Group by first two parts: e.g. "transformer_blocks.0.attn.to_q" -> "transformer_blocks.0"
            blocks = {}
            for layer_name in linear_layers:
                parts = layer_name.split(".")
                block_prefix = ".".join(parts[:2]) if len(parts) > 2 else layer_name

                if block_prefix not in blocks:
                    blocks[block_prefix] = []
                blocks[block_prefix].append(layer_name)

            del model
            self._cached_layers[cache_key] = blocks
            return blocks

        except Exception as e:
            logger.warning(f"Failed to load model layers from {model_id}/{subfolder}: {e}")
            return {}

    def update_skip_modules(self, values, ref):
        """Called when 'Load Model Layers' button is clicked."""
        model_id = values.get("model_id", {})
        if isinstance(model_id, dict):
            model_id = model_id.get("value", "")

        subfolder = values.get("subfolder", "")

        if not model_id:
            self.notify(
                "Please enter a Model ID first.",
                variant="warning",
                persist=False,
                autoHideDuration=3000,
            )
            return

        self.notify(
            f"Loading layers from {model_id}...",
            variant="info",
            persist=False,
            autoHideDuration=2000,
        )

        blocks = self._get_model_layers(model_id, subfolder)

        if blocks:
            self.set_field_params(
                "llm_int8_skip_modules",
                {
                    "options": list(blocks.keys()),
                    "value": [],
                },
            )
            self.notify(
                f"Loaded {len(blocks)} blocks/layers.",
                variant="success",
                persist=False,
                autoHideDuration=3000,
            )
        else:
            self.notify(
                "No layers found or failed to load model.",
                variant="error",
                persist=False,
                autoHideDuration=3000,
            )

    def execute(
        self,
        model_id,
        subfolder,
        component,
        quant_type,
        bnb_4bit_quant_type,
        bnb_4bit_compute_dtype,
        bnb_4bit_use_double_quant,
        llm_int8_threshold,
        llm_int8_has_fp16_weight,
        llm_int8_skip_modules,
        skip_module_names="",
        **kwargs,
    ):
        import torch
        from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
        from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig

        def str_to_dtype(dtype_str):
            dtype_map = {
                "": None,
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }
            return dtype_map.get(dtype_str, None)

        def create_quant_config(config_cls, skip=None):
            if quant_type == "bnb_4bit":
                return config_cls(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=bnb_4bit_quant_type,
                    bnb_4bit_compute_dtype=str_to_dtype(bnb_4bit_compute_dtype),
                    bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
                    llm_int8_skip_modules=skip,
                )
            if quant_type == "bnb_8bit":
                return config_cls(
                    load_in_8bit=True,
                    llm_int8_threshold=float(llm_int8_threshold),
                    llm_int8_has_fp16_weight=llm_int8_has_fp16_weight,
                    llm_int8_skip_modules=skip,
                )
            raise ValueError(f"Unsupported quantization type: {quant_type}")

        from modiff.flux3_text_encoder_quantization import parse_module_skip_names
        explicit_skips = parse_module_skip_names(skip_module_names)
        if explicit_skips and llm_int8_skip_modules:
            raise ValueError("Use explicit skip module names or layer selections, not both.")
        skip_modules = explicit_skips or (llm_int8_skip_modules if llm_int8_skip_modules else None)

        if skip_modules and not explicit_skips:
            if isinstance(model_id, dict):
                model_id = model_id.get("value", "")
            cache_key = f"{model_id}|{subfolder}"
            blocks = self._cached_layers.get(cache_key, {})
            if blocks:
                block_keys = list(blocks.keys())
                # Resolve indices to block names, then expand to all linear layers in those blocks
                resolved = []
                for i in skip_modules:
                    idx = int(i)
                    if idx < len(block_keys):
                        resolved.extend(blocks[block_keys[idx]])
                skip_modules = resolved

        if quant_type in {"quanto_float8", "torchao_float8"}:
            if component != "transformer" or subfolder != "transformer" or skip_modules:
                raise ValueError("This FP8 recipe requires the full transformer.")
            quantization_config = {"transformer": fp8_config(quant_type)}
        elif component == QWEN_LOW_VRAM_COMPONENT:
            if quant_type != "bnb_4bit":
                raise ValueError("Qwen low-VRAM bundle currently supports only bnb_4bit quantization.")
            quantization_config = {
                "transformer": create_quant_config(DiffusersBitsAndBytesConfig, skip_modules),
                "text_encoder": create_quant_config(TransformersBitsAndBytesConfig),
            }
        else:
            config_cls = TransformersBitsAndBytesConfig if component == "text_encoder" else DiffusersBitsAndBytesConfig
            quantization_config = {component: create_quant_config(config_cls, skip_modules)}

        config_info = {name: quant_config_to_info(config) for name, config in quantization_config.items()}

        return {
            "quantization_config": quantization_config,
            "config_info": config_info,
        }


class AutoModelLoader(NodeBase):
    label = "Load Model"
    category = "loader"
    resizable = True
    skipParamsCheck = True
    params = {
        "model_type": {
            "label": "Model Type",
            "type": "string",
            "options": {
                "": "",
                "unet": "UNet",
                "transformer": "Transformer",
                "vae": "VAE",
                "controlnet": "ControlNet",
            },
            "onChange": [
                "set_filters",
                {"action": "signal", "target": "model"},
            ],
        },
        "model_id": {
            "label": "Model ID",
            "display": "modelselect",
            "type": "string",
            "value": {"source": "hub", "value": ""},
            "fieldOptions": {
                "noValidation": True,
                "sources": ["hub", "local"],
                "filter": {
                    "hub": {"className": [""]},
                    "local": {"className": [""]},
                },
            },
        },
        "dtype": {
            "label": "dtype",
            "options": ["float32", "float16", "bfloat16"],
            "value": "float16",
            "postProcess": str_to_dtype,
        },
        "subfolder": {"label": "Subfolder", "type": "string", "value": ""},
        "variant": {"type": "string", "value": "", "options": ["", "fp16", "bf16"]},
        "trust_remote_code": {
            "label": "Trust Remote Code",
            "type": "boolean",
            "value": False,
            "description": "Repository code execution is disabled for standalone components.",
        },
        "revision": {
            "label": "Revision",
            "type": "string",
            "value": "",
            "description": "Required exact lowercase 40-character commit hash for every Hub component.",
        },
        "component_class": {
            "label": "Component Class",
            "type": "string",
            "value": "",
            "description": "Reserved for exact repository-scoped loading contracts reviewed by MoDiff.",
        },
        "device": {"label": "Device", "type": "string", "value": DEFAULT_DEVICE, "options": DEVICE_LIST},
        "auto_offload": {"label": "Enable Auto Offload", "type": "boolean", "value": True},
        "offload_mode": offload_mode_param(),
        "weight_loading_mode": {
            "label": "Weight Loading", "type": "string", "default": "cpu",
            "options": ["cpu", "ssd_stream"], "fieldOptions": {"controlTier": "advanced"},
            "description": "Stream a reviewed dense BF16 denoiser with SSD group offload.",
        },
        "model": {
            "label": "Model",
            "display": "output",
            "type": "diffusers_auto_model",
            "connectionRoleSelector": {
                "field": "model_type",
                "values": {"controlnet": "controlnet_component"},
            },
        },
    }

    def __init__(self, node_id=None):
        super().__init__(node_id)
        self._standalone_component_issuer = issue_standalone_component_issuer()

    def _cache_params_equal(self, previous, current):
        if not super()._cache_params_equal(previous, current):
            return False
        cached_model = self.output.get("model") if isinstance(self.output, dict) else None
        if cached_model is None:
            return True
        require_standalone_component_binding(
            cached_model,
            label="cached model",
            expected_kind=current.get("model_type"),
            expected_issuer=self._standalone_component_issuer,
            expected_reviewed_identity=current.get("_reviewed_component_identity"),
        )
        if current.get('weight_loading_mode') == 'ssd_stream':
            from modiff.safetensors_streaming import prepare_standalone_streaming

            _, repository, revision, subfolder, class_name, _ = current['_reviewed_component_identity']
            prepare_standalone_streaming(repository, revision, subfolder, 'diffusers', class_name, current['device'])
        return True

    def __call__(self, **kwargs):
        """Validate the exact Diffusers component before cache reuse."""

        trust_remote_code = kwargs.get("trust_remote_code", False)
        if type(trust_remote_code) is not bool:
            raise TypeError("AutoModelLoader trust_remote_code must be a JSON boolean.")
        if trust_remote_code:
            raise ValueError(
                "AutoModelLoader repository code is disabled until MoDiff provides a reviewed, task-scoped "
                "authorization and isolated content-addressed execution path."
            )
        reviewed_identity = _preflight_reviewed_diffusers_component(
            kwargs.get("model_type"),
            kwargs.get("model_id"),
            kwargs.get("subfolder"),
            kwargs.get("revision"),
            kwargs.get("component_class"),
        )
        # NodeBase includes this backend-derived, content-addressed value in
        # its cache comparison. Graph input cannot spoof it because we replace
        # any supplied value after local verification.
        kwargs["_reviewed_component_identity"] = reviewed_identity
        return super().__call__(**kwargs)

    def __del__(self):
        node_comp_ids = components._lookup_ids(collection=self.node_id)
        for comp_id in node_comp_ids:
            components.remove_from_collection(comp_id, self.node_id)
        super().__del__()

    def set_filters(self, values, ref):
        model_type = values.get("model_type", "")
        filters = reviewed_diffusers_component_class_names(model_type)
        default_subfolders = {
            "unet": "unet",
            "transformer": "transformer",
            "vae": "vae",
            "controlnet": "",
        }
        if model_type in default_subfolders:
            self.set_field_params("subfolder", {"value": default_subfolders[model_type]})

        self.set_field_params(
            "model_id",
            {
                "fieldOptions": {
                    "filter": {
                        "hub": {"className": filters},
                        "local": {"className": filters},
                    },
                },
            },
        )

    def execute(
        self,
        model_type,
        model_id,
        dtype,
        trust_remote_code,
        device=DEFAULT_DEVICE,
        auto_offload=True,
        offload_mode=OFFLOAD_MODE_MODEL_CPU,
        variant=None,
        subfolder=None,
        revision=None,
        component_class=None,
        _reviewed_component_identity=None,
        weight_loading_mode='cpu',
    ):
        logger.debug(f"AutoModelLoader ({self.node_id}) received parameters:")
        logger.debug(f"  model_type: '{model_type}'")
        logger.debug(f"  model_id: '{model_id}'")
        logger.debug(f"  subfolder: '{subfolder}'")
        logger.debug(f"  variant: '{variant}'")
        logger.debug(f"  trust_remote_code: '{trust_remote_code}'")
        logger.debug(f"  dtype: '{dtype}'")
        logger.debug(f"  device: '{device}'")
        logger.debug(f"  auto_offload: '{auto_offload}'")
        logger.debug(f"  offload_mode: '{offload_mode}'")

        if type(trust_remote_code) is not bool:
            raise TypeError("AutoModelLoader trust_remote_code must be a JSON boolean.")
        if trust_remote_code:
            raise ValueError(
                "AutoModelLoader repository code is disabled until MoDiff provides a reviewed, task-scoped "
                "authorization and isolated content-addressed execution path."
            )

        reviewed_identity = _preflight_reviewed_diffusers_component(
            model_type,
            model_id,
            subfolder,
            revision,
            component_class,
        )
        if _reviewed_component_identity is not None and tuple(_reviewed_component_identity) != reviewed_identity:
            raise ValueError("AutoModelLoader component config changed after cache validation; retry the run.")
        _source, real_model_id, revision, subfolder, class_name, _config_fingerprint = reviewed_identity
        component_class = _resolve_reviewed_diffusers_component_class(model_type, class_name)

        # Normalize parameters
        variant = None if variant == "" else variant
        if variant is not None and (
            not isinstance(variant, str) or len(variant) > 128 or not re.fullmatch(r"[A-Za-z0-9_.-]+", variant)
        ):
            raise ValueError("AutoModelLoader variant must be a short filename-safe identifier.")

        normalized_offload_mode = normalize_offload_mode(
            offload_mode,
            auto_offload=bool(auto_offload),
            device=device,
        )
        from modiff.native_weight_loading import normalize_weight_loading_mode
        from modiff.safetensors_streaming import STREAMABLE_CLASSES, STREAMABLE_PROFILES

        weight_loading_mode = normalize_weight_loading_mode(weight_loading_mode)
        streaming_snapshot = None
        if weight_loading_mode == 'ssd_stream':
            from modiff.safetensors_streaming import prepare_standalone_streaming

            if (model_type != 'transformer' or subfolder != 'transformer'
                    or ('diffusers', class_name) not in STREAMABLE_CLASSES
                    or _source != 'hub'
                    or not any(real_model_id in repos for repos in STREAMABLE_PROFILES.values())
                    or revision != require_catalog_revision(real_model_id)
                    or dtype != torch.bfloat16 or variant is not None
                    or normalized_offload_mode != OFFLOAD_MODE_GROUP_DISK
                    or getattr(components, '_auto_offload_enabled', False)):
                raise ValueError('Standalone SSD streaming needs a reviewed BF16 denoiser with SSD group offload and no global CPU hooks.')
            streaming_snapshot = prepare_standalone_streaming(
                real_model_id, revision, subfolder, 'diffusers', class_name, device,
            )
        elif weight_loading_mode != 'cpu':
            raise ValueError('This component supports ordinary or SSD-streamed weight loading.')
        assert_components_manager_offload_ownership(
            components, mode=normalized_offload_mode, device=device, node_id=self.node_id, configure_global=False,
        )
        spec = ComponentSpec(
            name=model_type,
            type_hint=component_class,
            pretrained_model_name_or_path=real_model_id,
            subfolder=subfolder,
            variant=variant,
            revision=revision,
        )
        reusable = reusable_standalone_component(
            components,
            name=model_type,
            load_id=spec.load_id,
            dtype=dtype,
            offload_mode=normalized_offload_mode,
            device=device,
            node_id=self.node_id,
            weight_loading_mode=weight_loading_mode,
        )
        if reusable and not standalone_component_reuse_is_bound(
            manager_model_id=reusable[0],
            component_kind=model_type,
            reviewed_identity=reviewed_identity,
        ):
            reusable = None
        if reusable:
            _existing_id, model = reusable
            self.progress(
                99,
                phase="loading",
                message=f"Reusing resident {model_type} from {real_model_id}",
            )
            offload_result = None
        else:
            self.progress(
                0,
                phase="loading",
                message=f"Loading {model_type} weights from {real_model_id}",
            )
            with self.diffusers_loading_progress():
                if streaming_snapshot is not None:
                    from modiff.safetensors_streaming import load_streamed_component

                    model = load_streamed_component(
                        streaming_snapshot, subfolder, component_class, 'diffusers', dtype, device,
                    )
                    model._diffusers_load_id = spec.load_id
                else:
                    model = spec.load(**component_load_kwargs_for(model_type, {"torch_dtype": dtype}))
            # This spec.load branch owns the new component. Stabilize its
            # default ROCm vision attention before placement or publication;
            # resident components above remain owned by their source loader.
            apply_modular_runtime_policy(
                SimpleNamespace(components={model_type: model}),
                modular_runtime_policy(),
                owned_component_names=(model_type,),
            )
            self.progress(
                99,
                phase="component_placement",
                message=f"Placing {model_type} on {device}; this one-time accelerator copy can take several minutes",
            )
            offload_result = apply_model_offload(
                model,
                component_name=model_type,
                mode=normalized_offload_mode,
                device=device,
                node_id=self.node_id,
                scope="modular-auto-model",
            ) if streaming_snapshot is None else None
            model._modiff_offload_mode = normalized_offload_mode
            model._modiff_execution_device = str(torch.device(device))
            model._modiff_offload_node_id = (
                str(self.node_id) if normalized_offload_mode == OFFLOAD_MODE_GROUP_DISK else None
            )
        logger.debug(
            " AutoModelLoader: applied %s via %s to %s",
            offload_result.mode if offload_result else normalized_offload_mode,
            offload_result.method if offload_result else "resident_reuse",
            offload_result.components if offload_result else [model_type],
        )
        comp_id = components.add(model_type, model, collection=self.node_id)
        logger.debug(f" AutoModelLoader: comp_id added: {comp_id}")
        logger.debug(f" AutoModelLoader: component manager: {components}")

        model = components.get_model_info(comp_id)
        model["repo_id"] = real_model_id
        model["repo_source"] = _source
        model["revision"] = revision
        model["trust_remote_code"] = False
        bind_standalone_component_output(
            model,
            issuer=self._standalone_component_issuer,
            component_kind=model_type,
            reviewed_identity=reviewed_identity,
        )

        return {"model": model}


class ModelsLoader(NodeBase):
    label = "Load Models"
    category = "loader"
    resizable = True
    skipParamsCheck = True
    params = {
        "model_type": {
            "label": "Pipeline Type",
            "type": "string",
            "options": MODULAR_MODEL_TYPE_OPTIONS,
            "onChange": "set_filters",
            "description": (
                "Selects the Modular Diffusers pipeline class. This filters compatible checkpoints and publishes "
                "the component contract used by connected nodes; it is not the model checkpoint itself."
            ),
        },
        "repo_id": {
            "label": "Repository ID",
            "display": "modelselect",
            "type": "string",
            "value": {"source": "hub", "value": ""},
            "fieldOptions": {
                "noValidation": True,
                "sources": ["hub", "local"],
                "filter": {
                    "hub": {"className": [""]},
                    "local": {"className": [""]},
                },
            },
            "onChange": "refresh_pipeline_identity",
        },
        "reviewed_variant": {
            "label": "Model",
            "type": "string",
            "value": "",
            "options": [],
            "hidden": True,
            "fieldOptions": {"controlTier": "essential"},
            "description": (
                "Select an immutable, reviewed checkpoint for this exact Modular Diffusers pipeline family. "
                "Changing it does not replace the workflow graph or reset its parameters."
            ),
        },
        "dtype": {
            "label": "dtype",
            "options": ["float32", "float16", "bfloat16"],
            "value": "float16",
            "postProcess": str_to_dtype,
        },
        "device": {"label": "Device", "type": "string", "value": DEFAULT_DEVICE, "options": DEVICE_LIST},
        "attention_backend": {
            "label": "Attention Backend", "type": "string", "default": "inherit",
            "options": ["inherit", "auto", "native", "_native_math", "_native_flash", "_native_cudnn"],
            "description": "Inherit preserves existing native component defaults; explicit choices use the ordinary Diffusers attention API.",
        },
        "vae_slicing": {
            "label": "VAE Slicing", "type": "boolean", "default": None, "hidden": True,
            "description": "An unset policy preserves the native VAE configuration; templates may bind an explicit boolean.",
        },
        "vae_tiling": {
            "label": "VAE Tiling", "type": "boolean", "default": None, "hidden": True,
            "description": "An unset policy preserves the native VAE configuration; templates may bind an explicit boolean.",
        },
        "inpaint_compatibility": {
            "label": "Inpaint Compatibility", "type": "string", "default": "native", "hidden": True,
            "options": ["native", "whole_v1"],
            "description": "Technical compatibility selection for the reviewed Qwen Edit inpainting candidate; existing nodes retain native policy.",
        },
        "trust_remote_code": {
            "label": "Trust Remote Code",
            "type": "boolean",
            "value": False,
            "description": "Repository code execution is disabled; keep this off for contract preview.",
            "onChange": "refresh_pipeline_identity",
        },
        "revision": {
            "label": "Revision",
            "type": "string",
            "value": "",
            "description": "Required exact 40-character commit hash for Hub custom contracts.",
            "onChange": "refresh_pipeline_identity",
        },
        "workflow_id": {
            "label": "Reviewed Workflow",
            "type": "string",
            "value": "",
            "hidden": True,
            "description": "Exact reviewed component partition selected by a first-party Cluster Node.",
        },
        "modiff_pipeline_identity": {
            "label": "Custom Pipeline Identity",
            "type": "object",
            "value": None,
            "hidden": True,
        },
        "refresh_pipeline_identity_button": {
            "label": "Review and Refresh Custom Contract",
            "display": "ui_button",
            "value": False,
            "hidden": True,
            "onChange": "refresh_pipeline_identity",
        },
        "auto_offload": {"label": "Enable Auto Offload", "type": "boolean", "value": True},
        "offload_mode": offload_mode_param(
            modes=[OFFLOAD_MODE_NONE, OFFLOAD_MODE_MODEL_CPU, OFFLOAD_MODE_GROUP_CPU, OFFLOAD_MODE_GROUP_DISK]
        ),
        "weight_loading_mode": {
            "label": "Weight Loading", "type": "string", "default": "cpu", "options": ["cpu", "cuda", "ssd_stream"],
            "fieldOptions": {"controlTier": "advanced"},
            "description": "Load weights on CPU or CUDA before disk offload. CUDA loading needs room for a complete component and is available only for supported models.",
        },
        "weight_format": {
            "label": "Weight Format", "type": "string", "default": "native", "options": ["native"],
            "hidden": True, "fieldOptions": {"controlTier": "advanced"},
            "description": "Select a backend-declared immutable component format. Missing reviewed files must be installed through Model Manager.",
        },
        "unet": {"label": "Denoise Model", "display": "input", "type": "diffusers_auto_model"},
        "vae": {"label": "VAE", "display": "input", "type": "diffusers_auto_model"},
        "controlnet": {"label": "ControlNet", "display": "input", "type": "diffusers_auto_model"},
        "lora_list": {"label": "Lora", "display": "input", "type": "custom_lora"},
        "text_encoders": {
            "label": "Text Encoders",
            "display": "output",
            "type": "diffusers_auto_models",
            "signal": {"direction": "output", "origin": "model_type", "value": ""},
            "connectionRole": "text_encoders",
        },
        "unet_out": {
            "label": "Denoise Model",
            "display": "output",
            "type": "diffusers_auto_model",
            "signal": {"direction": "output", "origin": "model_type", "value": ""},
            "connectionRole": "denoiser",
        },
        "vae_out": {
            "label": "VAE",
            "display": "output",
            "type": "diffusers_auto_model",
            "signal": {"direction": "output", "origin": "model_type", "value": ""},
            "connectionRole": "vae",
        },
        "scheduler": {
            "label": "Scheduler",
            "display": "output",
            "type": "diffusers_auto_model",
            "signal": {"direction": "output", "origin": "model_type", "value": ""},
            "connectionRole": "scheduler",
        },
        "image_encoder": {
            "label": "Image Encoder",
            "display": "output",
            "type": "diffusers_auto_model",
            "signal": {"direction": "output", "origin": "model_type", "value": ""},
            "connectionRole": "image_encoder",
        },
        "pipeline_components": {
            "label": "Pipeline Components",
            "display": "output",
            "type": "diffusers_modular_pipeline_components",
            "signal": {"direction": "output", "origin": "model_type", "value": ""},
            "connectionRole": "pipeline_components",
        },
        "quant_config": {"label": "Quant Config", "display": "input", "type": "quant_config"},
    }

    def __init__(self, node_id=None):
        super().__init__(node_id)
        self.loader = None
        self.model_types_loaded = False
        self._pipeline_identity_generation = 0
        self._pipeline_identity_lock = threading.Lock()

    def __call__(self, **kwargs):
        from modiff.applied_adapter_provenance import begin_adapter_observation, abort_adapter_observation

        self._applied_adapter_builtin = kwargs.get('model_type') != CUSTOM_PIPELINE_MODEL_TYPE
        begin_adapter_observation(self, components)
        try:
            result = self._call_checked(**kwargs)
        except BaseException:
            abort_adapter_observation(self)
            raise
        self._applied_adapter_call_complete = True
        return result

    def _call_checked(self, **kwargs):
        """Enforce custom identity and remote-code policy before cache reuse."""

        from modiff.native_weight_loading import normalize_weight_loading_mode
        from modiff.attention_probe import preflight_required_attention

        normalize_weight_loading_mode(kwargs.get('weight_loading_mode', 'cpu'))
        model_type = kwargs.get("model_type")
        preflight_required_attention(kwargs.get('attention_backend'), kwargs.get('device'), model_type)
        from modiff.cosmos_safety_contract import COSMOS_SAFETY_MODEL_TYPES
        if model_type in COSMOS_SAFETY_MODEL_TYPES:
            from .cosmos_safety import require_cosmos_safety_runtime
            require_cosmos_safety_runtime()
        from .qwen_inpaint_compatibility import validate_owner_compatibility

        validate_owner_compatibility(kwargs.get('inpaint_compatibility', 'native'),
                                     model_type=model_type, workflow_id=kwargs.get('workflow_id', ''))
        trust_remote_code = kwargs.get("trust_remote_code", False)
        if type(trust_remote_code) is not bool:
            raise TypeError("ModelsLoader trust_remote_code must be a JSON boolean.")
        if trust_remote_code:
            scope = "custom" if model_type == CUSTOM_PIPELINE_MODEL_TYPE else "built-in"
            raise ValueError(
                f"Repository code is disabled for {scope} Modular Diffusers loaders until MoDiff provides a "
                "reviewed, task-scoped authorization and isolated content-addressed execution path."
            )
        if model_type == CUSTOM_PIPELINE_MODEL_TYPE:
            if kwargs.get('weight_loading_mode') == 'ssd_stream':
                raise ValueError('SSD streaming requires a reviewed built-in pipeline.')
            if kwargs.get('weight_format', 'native') != 'native':
                raise ValueError('Custom pipelines have no reviewed single-file weight format.')
            identity_value = kwargs.get(CUSTOM_PIPELINE_IDENTITY_FIELD)
            if not isinstance(identity_value, Mapping):
                raise ValueError(
                    "Custom Modular Diffusers execution requires a complete backend-issued identity. "
                    "Use Review and Refresh Custom Contract before running this loader."
                )
            identity = CustomPipelineExecutionIdentity.from_value(identity_value)
            if identity.trust_remote_code:
                raise ValueError(
                    "Custom Modular Diffusers repository code is disabled; refresh the contract with Trust Remote "
                    "Code off."
                )
            binding = resolve_custom_pipeline_binding(
                source=identity.source,
                repo_id=identity.repo_id,
                revision=identity.revision,
                trust_remote_code=False,
                expected_identity=identity,
            )
            kwargs["_reviewed_custom_identity"] = binding.identity.execution_id
            return super().__call__(**kwargs)
        kwargs["repo_id"], kwargs["revision"] = self._effective_builtin_selector(
            model_type=model_type,
            repo_id=kwargs.get("repo_id"),
            revision=kwargs.get("revision"),
            workflow_id=kwargs.get("workflow_id"),
            reviewed_variant=kwargs.get("reviewed_variant"),
        )
        kwargs["workflow_id"] = _reviewed_builtin_workflow_id(
            model_type,
            kwargs.get("workflow_id"),
        ) or ""
        reviewed_selection = self._preflight_reviewed_builtin_selection(
            model_type=model_type,
            repo_id=kwargs.get("repo_id"),
            revision=kwargs.get("revision"),
        )
        source, repository, reviewed_revision, index_filename, index_document = reviewed_selection
        if kwargs.get('weight_loading_mode') == 'ssd_stream':
            if source != 'hub' or getattr(self, '_selected_component_lora_context', None) is not None:
                raise ValueError('SSD streaming requires a reviewed Hub checkpoint without mutable component bindings.')
            streaming = _prepare_ssd_weight_loading(
                model_type, repository, reviewed_revision, index_filename, kwargs['workflow_id'], kwargs,
            )
            kwargs['_reviewed_stream_identity'] = (
                str(streaming['snapshot']),
                tuple(sorted((name, item['layoutSha256']) for name, item in streaming['weighted'].items())),
                streaming['cache_limit'],
            )
        elif kwargs.get('_reviewed_stream_identity') is not None:
            raise ValueError('SSD-streaming identity requires the corresponding weight-loading mode.')
        from modiff.joint_av_model_adapters import (
            required_joint_av_adapter, prepare_required_model_adapter, require_applied_model_adapter,
            require_owned_model_components,
        )
        required_adapter = required_joint_av_adapter(model_type, repository, reviewed_revision, kwargs['workflow_id'])
        if required_adapter is not None:
            if source != 'hub' or kwargs.get('lora_list') not in (None, []):
                raise ValueError('Pika requires its pinned model adapter and does not admit extra style adapters.')
            require_owned_model_components(*(kwargs.get(name) for name in ('unet', 'vae', 'controlnet')))
            _descriptor, resolved_adapter = prepare_required_model_adapter(required_adapter)
            kwargs['_required_model_adapter_identity'] = resolved_adapter.descriptor_sha256
        elif kwargs.get('_required_model_adapter_identity') is not None:
            raise ValueError('Private required-adapter identity has no selected model authority.')
        kwargs["_reviewed_builtin_identity"] = (
            source,
            repository,
            reviewed_revision,
            index_filename,
            _reviewed_json_fingerprint(index_document),
        )
        from modiff.modular_weight_formats import resolve_weight_format
        from modiff.artifact_verification import artifact_verification_for_loader
        verification = artifact_verification_for_loader(self, kwargs.get('weight_format', 'native'))
        if verification is not None:
            verification.check()
        weight_binding = resolve_weight_format(
            model_type=model_type, metadata=get_model_type_metadata(model_type), repository=repository,
            revision=reviewed_revision, weight_format=kwargs.get('weight_format', 'native'),
            **{field: kwargs.get(field, default) for field, default in (
                ('offload_mode', OFFLOAD_MODE_MODEL_CPU), ('auto_offload', True), ('weight_loading_mode', 'cpu'),
                ('quant_config', None), ('lora_list', None), ('unet', None), ('vae', None), ('controlnet', None))},
            component_lora_context=getattr(self, '_selected_component_lora_context', None),
            execution_device=kwargs.get('device'),
            _verification_callback=verification)
        from modiff.safetensors_streaming import WINDOWS_QUALIFICATION
        if WINDOWS_QUALIFICATION and model_type == 'Flux3DistilledModularPipeline':
            from modiff.flux3_windows_qualification import prepare
            prepare(model_type, source, repository, reviewed_revision, kwargs['workflow_id'], weight_binding,
                    kwargs, loading=False)
        if weight_binding is not None:
            kwargs['_reviewed_weight_format_identity'] = weight_binding.signature
            descriptor = weight_binding.text_encoder_quantization
            retained_pipeline = getattr(self, 'loader', None)
            if descriptor is not None and getattr(retained_pipeline, '_modiff_text_encoder_quantization', None) == descriptor:
                from modiff.flux3_text_encoder_quantization import validate_text_encoder_nf4_model
                encoder = getattr(retained_pipeline, 'text_encoder', None)
                if encoder is not None:
                    retained_device = next(encoder.parameters()).device
                    if str(retained_device) not in {'cpu', 'cuda:0'}:
                        raise ValueError('Cached parent NF4 owner left its source-selected devices.')
                    validate_text_encoder_nf4_model(encoder, descriptor, device=str(retained_device))
        elif kwargs.get('_reviewed_weight_format_identity') is not None:
            raise ValueError('Private weight-format identity has no selected artifact authority.')
        context = getattr(self, '_selected_component_lora_context', None)
        identity = kwargs.get('_reviewed_component_lora_identity')
        if context is not None:
            from modiff.native_component_lora import ComponentLoraContext
            if type(context) is not ComponentLoraContext or identity != context.signature:
                raise ValueError('Selected component source authority is missing or stale.')
            context.validate_resolved(kwargs)
        elif identity is not None:
            raise ValueError('Private component tuple has no current source authority.')
        if verification is None:
            result = super().__call__(**kwargs)
            if required_adapter is not None:
                require_applied_model_adapter(getattr(self.loader, required_adapter.component, None), required_adapter)
            return result
        self._active_artifact_verification = verification
        try:
            verification.check()
            result = super().__call__(**kwargs)
            verification.check()
            if required_adapter is not None:
                require_applied_model_adapter(getattr(self.loader, required_adapter.component, None), required_adapter)
            return result
        finally:
            self._active_artifact_verification = None

    def prepare_for_workflow_reuse(self):
        """Invalidate stale in-flight field-action publications on node reuse."""

        with self._pipeline_identity_lock:
            self._pipeline_identity_generation += 1

    def rebind_cache_owner(self, node_id):
        """Transfer live ownership without removing hooks, weights or load files."""
        if node_id == self.node_id:
            return
        if components.collections.get(node_id):
            raise ValueError("Cannot adopt a loader into an occupied component collection.")
        owned = components.collections.get(self.node_id, ())
        disk_ids = {key for key in owned
                    if getattr(components.components[key], "_modiff_offload_node_id", None) == str(self.node_id)}
        if any(disk_ids.intersection(ids) for owner, ids in components.collections.items() if owner != self.node_id):
            raise ValueError("Cannot transfer a disk-offload owner with shared component ownership.")
        from .cosmos_safety import reassign_cosmos_safety_owner
        reassign_cosmos_safety_owner(self.output.get("pipeline_components"), self.node_id, node_id)
        for key in disk_ids:
            components.components[key]._modiff_offload_node_id = str(node_id)
        owned = components.collections.pop(self.node_id, None)
        if owned is not None:
            components.collections[node_id] = owned
        if self.loader is not None:
            self.loader._collection = node_id
        self.node_id = node_id

    def __del__(self):
        node_comp_ids = components._lookup_ids(collection=self.node_id)
        for comp_id in node_comp_ids:
            components.remove_from_collection(comp_id, self.node_id)
        self.loader = None
        super().__del__()

    def _begin_pipeline_identity_refresh(self):
        with self._pipeline_identity_lock:
            self._pipeline_identity_generation += 1
            return self._pipeline_identity_generation

    def _publish_pipeline_identity(
        self,
        generation,
        *,
        persisted_identity,
        signal_value,
        signal_origin,
        show_refresh,
        dtype=None,
        update_persisted_identity=True,
        clear_revision=False,
    ):
        """Publish one coherent loader contract if this refresh is still current."""

        with self._pipeline_identity_lock:
            if generation != self._pipeline_identity_generation:
                return False
            field_values = {}
            if update_persisted_identity:
                field_values[CUSTOM_PIPELINE_IDENTITY_FIELD] = deepcopy(persisted_identity)
            if clear_revision:
                field_values["revision"] = ""
            if field_values:
                self.set_field_value(field_values)
            self.set_field_visibility({"refresh_pipeline_identity_button": bool(show_refresh)})
            if dtype:
                self.set_field_params("dtype", {"value": dtype})
            for output_name in MODELS_LOADER_IDENTITY_OUTPUTS:
                self.set_field_params(
                    output_name,
                    {
                        "signal": {
                            "direction": "output",
                            "origin": signal_origin,
                            "value": deepcopy(signal_value),
                        }
                    },
                )
            return True

    @staticmethod
    def _selected_repository(repo_id, *, custom):
        if not isinstance(repo_id, Mapping):
            if custom:
                raise ValueError(
                    "Custom Modular Diffusers repositories require an explicit Hub or Local source selection."
                )
            return "hub", str(repo_id or "").strip()
        source = repo_id.get("source")
        repository = repo_id.get("value")
        if not isinstance(source, str) or source not in {"hub", "local"}:
            raise ValueError("The repository source must be exactly 'hub' or 'local'.")
        if not isinstance(repository, str):
            raise ValueError("The selected Modular Diffusers repository must be a string.")
        return source, repository.strip()

    @classmethod
    def _reviewed_workflow_variants(cls, *, model_type, workflow_id, default_repository):
        """Return repositories safe to switch without changing workflow shape."""

        return reviewed_modular_workflow_variants(
            model_type=model_type, workflow_id=workflow_id, default_repository=default_repository,
        )

    @classmethod
    def _effective_builtin_selector(
        cls,
        *,
        model_type,
        repo_id,
        revision,
        workflow_id="",
        reviewed_variant=None,
    ):
        """Resolve one same-pipeline model variant without mutating graph identity.

        ``repo_id`` and ``revision`` remain the registered definition's sealed
        baseline. ``reviewed_variant`` is an ordinary instance value, but it is
        allowed to override that baseline only when the repository is in the
        exact pipeline's reviewed variant set and has an immutable catalog pin.
        """

        metadata = (get_model_type_metadata(model_type)
                    if isinstance(reviewed_variant, str) and reviewed_variant.strip() else None)
        default_repository = metadata.get("default_repo") if isinstance(metadata, Mapping) else None
        return effective_reviewed_modular_selector(
            model_type=model_type, repo_id=repo_id, revision=revision, workflow_id=workflow_id,
            reviewed_variant=reviewed_variant, default_repository=default_repository,
        )

    @classmethod
    def _reviewed_builtin_selection(cls, *, model_type, repo_id, revision):
        metadata = get_model_type_metadata(model_type)
        if not isinstance(metadata, Mapping) or model_type == CUSTOM_PIPELINE_MODEL_TYPE:
            raise ValueError(
                "ModelsLoader execution requires a registered built-in Modular Diffusers pipeline type. "
                "Use the contract-preview flow for custom pipelines."
            )
        if metadata.get("execution_status") == "contract_only":
            raise ValueError(
                f"Modular pipeline {model_type!r} is registered for Expert contract discovery only. "
                "It has no reviewed artifact or executable generic action contract and cannot load model weights."
            )
        default_repository = metadata.get("default_repo")
        if not isinstance(default_repository, str) or not default_repository:
            raise ValueError(f"Registered Modular pipeline {model_type!r} has no reviewed default repository.")
        source, selected_repository = cls._selected_repository(repo_id, custom=False)
        if source != "hub":
            raise ValueError(
                "Registered built-in Modular Diffusers pipelines execute only from their reviewed immutable Hub "
                "artifact; local or alternate repository selections are contract-preview only."
            )
        reviewed_repositories = PINNED_MODULAR_REPOSITORY_VARIANTS.get(model_type, (default_repository,))
        if selected_repository not in reviewed_repositories:
            raise ValueError(f"Registered Modular pipeline {model_type!r} requires reviewed repository selection.")
        reviewed_revision = require_catalog_revision(selected_repository, model_type=model_type)
        if issue := pipeline_layout_issue(selected_repository):
            raise ValueError(issue)
        if revision is not None and not isinstance(revision, str):
            raise ValueError("A built-in Modular Diffusers revision must be a string when provided.")
        selected_revision = str(revision or "").strip()
        if selected_revision and selected_revision != reviewed_revision:
            raise ValueError(f"Registered Modular pipeline {model_type!r} requires reviewed revision selection.")
        return source, selected_repository, reviewed_revision

    @classmethod
    def _preflight_reviewed_builtin_selection(cls, *, model_type, repo_id, revision):
        selection = cls._reviewed_builtin_selection(
            model_type=model_type,
            repo_id=repo_id,
            revision=revision,
        )
        _source, repository, reviewed_revision = selection
        index_filename, index_document = _validate_reviewed_pipeline_index(
            model_type,
            repository,
            reviewed_revision,
        )
        return *selection, index_filename, index_document

    def refresh_pipeline_identity(self, values, ref):
        """Verify and publish a backend-owned pipeline identity without loading model code."""

        generation = self._begin_pipeline_identity_refresh()
        values = values if isinstance(values, Mapping) else {}
        model_type = str(values.get("model_type") or "").strip()
        if not model_type:
            self._publish_pipeline_identity(
                generation,
                persisted_identity=None,
                signal_value="",
                signal_origin="model_type",
                show_refresh=False,
            )
            return None

        if model_type != CUSTOM_PIPELINE_MODEL_TYPE:
            metadata = get_model_type_metadata(model_type)
            contract_only = isinstance(metadata, Mapping) and metadata.get("execution_status") == "contract_only"
            if not contract_only and not (isinstance(metadata, Mapping) and metadata.get('required_diffusers_provider')):
                # Ordinary classes must exist; declared optional schemas are
                # authorable before their separate execution provider is active.
                pipeline_class_from_model_type(model_type)
            trust_remote_code = values.get("trust_remote_code", False)
            selected_repo = values.get("repo_id")
            clear_revision = (
                isinstance(selected_repo, Mapping)
                and selected_repo.get("source") == "local"
                and bool(str(values.get("revision") or "").strip())
            )
            if type(trust_remote_code) is not bool:
                self._publish_pipeline_identity(
                    generation,
                    persisted_identity=None,
                    signal_value="",
                    signal_origin="model_type",
                    show_refresh=False,
                    clear_revision=clear_revision,
                )
                raise TypeError("ModelsLoader trust_remote_code must be a JSON boolean.")
            self._publish_pipeline_identity(
                generation,
                persisted_identity=None,
                signal_value="" if trust_remote_code or contract_only else model_type,
                signal_origin="model_type",
                show_refresh=False,
                clear_revision=clear_revision,
            )
            if trust_remote_code:
                raise ValueError(
                    "Built-in Modular Diffusers repository code is disabled. Disable Trust Remote Code; official "
                    "registered pipeline types do not require it."
                )
            return None

        clear_revision = False
        try:
            source, repository = self._selected_repository(values.get("repo_id"), custom=True)
            selected_revision = str(values.get("revision") or "").strip() or None
            clear_revision = source == "local" and selected_revision is not None
            revision = None if source == "local" else selected_revision
            trust_remote_code = values.get("trust_remote_code", False)
            if type(trust_remote_code) is not bool:
                raise TypeError("Custom Modular Diffusers trust_remote_code must be a JSON boolean.")
            explicit_refresh = isinstance(ref, Mapping) and ref.get("key") == "refresh_pipeline_identity_button"

            # Empty selectors are an incomplete form, not an executable custom
            # identity.  A malformed non-empty selector remains an error.
            if not repository or (source == "hub" and revision is None):
                self._publish_pipeline_identity(
                    generation,
                    persisted_identity=None,
                    signal_value="",
                    signal_origin=CUSTOM_PIPELINE_IDENTITY_FIELD,
                    show_refresh=True,
                    clear_revision=clear_revision,
                )
                return None

            if trust_remote_code:
                raise ValueError(
                    "Custom Modular Diffusers repository code is disabled until MoDiff provides a reviewed, "
                    "task-scoped authorization and isolated content-addressed execution path. Disable Trust Remote "
                    "Code to review this declarative contract."
                )

            previous_identity = values.get(CUSTOM_PIPELINE_IDENTITY_FIELD)
            if previous_identity in (None, ""):
                previous_identity = None
            elif not isinstance(previous_identity, Mapping):
                raise ValueError("The persisted custom Modular Diffusers contract identity is malformed.")

            binding = resolve_custom_pipeline_binding(
                source=source,
                repo_id=repository,
                revision=revision,
                trust_remote_code=trust_remote_code,
                expected_identity=None if explicit_refresh else previous_identity,
                allow_selector_change=not explicit_refresh,
            )
            identity_value = binding.identity.to_dict()
            config = binding.pipeline_config()
            self._publish_pipeline_identity(
                generation,
                persisted_identity=identity_value,
                signal_value=identity_value,
                signal_origin=CUSTOM_PIPELINE_IDENTITY_FIELD,
                show_refresh=True,
                dtype=config.default_dtype,
                clear_revision=clear_revision,
            )
        except Exception:
            # Never leave a stale contract advertised to connected dynamic
            # nodes. Preserve a trust-false identity so same-selector drift
            # still needs explicit review; clear it when remote code was set.
            published = self._publish_pipeline_identity(
                generation,
                persisted_identity=None,
                signal_value="",
                signal_origin=CUSTOM_PIPELINE_IDENTITY_FIELD,
                show_refresh=True,
                update_persisted_identity=type(values.get("trust_remote_code", False)) is not bool
                or values.get("trust_remote_code") is True,
                clear_revision=clear_revision,
            )
            if not published:
                # A newer field action owns the visible state and its response;
                # an obsolete background failure must not surface over it.
                return None
            raise
        return None

    def set_filters(self, values, ref):
        # first time dynamically load the model_type options
        if not self.model_types_loaded:
            self.set_field_params("model_type", {"options": get_all_model_types(include_contract_only=True)})
            self.model_types_loaded = True

        model_type = values.get("model_type", "")
        metadata = get_model_type_metadata(model_type)

        if metadata:
            default_dtype = metadata["default_dtype"]
        else:
            # Fallback for empty or unknown model types
            default_dtype = "float16"
        filters = [model_type]  # Model types map one-to-one to modular pipeline classes.

        default_repository = metadata.get("default_repo") if isinstance(metadata, Mapping) else None
        reviewed_variants = self._reviewed_workflow_variants(
            model_type=model_type,
            workflow_id=values.get("workflow_id"),
            default_repository=default_repository,
        )
        current_variant = values.get("reviewed_variant")
        if current_variant not in reviewed_variants:
            current_variant = default_repository if default_repository in reviewed_variants else ""
        self.set_field_params(
            "reviewed_variant",
            {
                "options": list(reviewed_variants),
                "value": current_variant,
            },
        )
        self.set_field_visibility({"reviewed_variant": len(reviewed_variants) > 1})

        self.set_field_params(
            "repo_id",
            {
                "fieldOptions": {
                    "filter": {"hub": {"className": filters}},
                },
            },
        )
        self.set_field_params("dtype", {"value": default_dtype})
        if 'weight_format' in values:
            from modiff.modular_weight_formats import declared_weight_formats
            formats = declared_weight_formats(model_type, metadata)
            selected_format = values.get('weight_format', 'native')
            unsupported = type(selected_format) is str and selected_format not in formats
            unresolved = selected_format is not None and type(selected_format) is not str
            description = ModelsLoader.params['weight_format']['description']
            if metadata is None:
                description = 'Weight format support is pending model metadata; the stored selection is unchanged.'
            elif unsupported:
                description = 'The saved weight format is unsupported by this model. Choose a supported format explicitly; execution refuses it before loading or mutation.'
            elif unresolved:
                description = 'The connected weight format is validated before loading; its connection is unchanged.'
            self.set_field_params('weight_format', {'options': list(formats), 'description': description})
            self.set_field_visibility({'weight_format': len(formats) > 1 or unsupported or unresolved})
        return self.refresh_pipeline_identity(values, ref)

    def execute(
        self,
        model_type,
        repo_id,
        device,
        dtype,
        unet=None,
        vae=None,
        controlnet=None,
        lora_list=None,
        trust_remote_code=False,
        auto_offload=True,
        offload_mode=OFFLOAD_MODE_MODEL_CPU,
        quant_config=None,
        reviewed_variant=None,
        revision=None,
        workflow_id="",
        modiff_pipeline_identity=None,
        refresh_pipeline_identity_button=False,
        _reviewed_builtin_identity=None,
        _reviewed_custom_identity=None,
        attention_backend='inherit',
        vae_slicing=None,
        vae_tiling=None,
        inpaint_compatibility='native',
        weight_loading_mode='cpu',
        _reviewed_component_lora_identity=None,
        weight_format='native',
        _reviewed_weight_format_identity=None,
        _required_model_adapter_identity=None,
        _reviewed_stream_identity=None,
    ):
        from modiff.attention_probe import preflight_required_attention
        preflight_required_attention(attention_backend, device, model_type)
        from modiff.artifact_verification import artifact_verification_for_loader
        verification = getattr(self, '_active_artifact_verification', None)
        if verification is None:
            verification = artifact_verification_for_loader(self, weight_format)
        if verification is not None:
            verification.check()
        from .qwen_inpaint_compatibility import validate_owner_compatibility

        validate_owner_compatibility(inpaint_compatibility, model_type=model_type, workflow_id=workflow_id)
        from modiff.cosmos_safety_contract import COSMOS_SAFETY_MODEL_TYPES
        from .cosmos_safety import require_cosmos_safety_runtime
        if model_type in COSMOS_SAFETY_MODEL_TYPES:
            require_cosmos_safety_runtime()
        runtime_policy = modular_runtime_policy(attention_backend, vae_slicing, vae_tiling, inpaint_compatibility,
                                                weight_loading_mode)
        if type(trust_remote_code) is not bool:
            raise TypeError("ModelsLoader trust_remote_code must be a JSON boolean.")
        if trust_remote_code:
            raise ValueError(
                "Modular Diffusers repository code is disabled until MoDiff provides a reviewed, task-scoped "
                "authorization and isolated content-addressed execution path."
            )
        if model_type in REQUIRED_REGIONAL_COMPILE_MODEL_TYPES:
            from modiff.runtime_compilation import require_compilation

            # Check the actual compiler/Flex kernel before repository resolution
            # and weight allocation. These models cannot use eager fallback.
            require_compilation(device=str(device), require_flex=True)
        is_custom_pipeline = model_type == CUSTOM_PIPELINE_MODEL_TYPE
        if is_custom_pipeline:
            if str(workflow_id or "").strip():
                raise ValueError("Custom Modular pipeline workflow pruning has no reviewed built-in contract.")
            reviewed_workflow_id = None
            _source, real_repo_id = self._selected_repository(repo_id, custom=True)
            reviewed_index_filename = None
            reviewed_index_document = None
            loader_component_outputs = ()
            weight_variant = None
        else:
            repo_id, revision = self._effective_builtin_selector(
                model_type=model_type,
                repo_id=repo_id,
                revision=revision,
                workflow_id=workflow_id,
                reviewed_variant=reviewed_variant,
            )
            reviewed_workflow_id = _reviewed_builtin_workflow_id(model_type, workflow_id)
            (
                _source,
                real_repo_id,
                revision,
                reviewed_index_filename,
                reviewed_index_document,
            ) = self._preflight_reviewed_builtin_selection(
                model_type=model_type,
                repo_id=repo_id,
                revision=revision,
            )
            current_reviewed_identity = (
                _source,
                real_repo_id,
                revision,
                reviewed_index_filename,
                _reviewed_json_fingerprint(reviewed_index_document),
            )
            if (
                _reviewed_builtin_identity is not None
                and tuple(_reviewed_builtin_identity) != current_reviewed_identity
            ):
                raise ValueError("The reviewed Modular pipeline index changed after cache validation; retry the run.")
            loader_component_outputs = _reviewed_loader_component_outputs(model_type)
            weight_variant = reviewed_modular_weight_variant(model_type, real_repo_id)

        from modiff.modular_weight_formats import resolve_weight_format
        weight_binding = resolve_weight_format(
            model_type=model_type, metadata=get_model_type_metadata(model_type), repository=real_repo_id,
            revision=revision, weight_format=weight_format, offload_mode=offload_mode, auto_offload=auto_offload,
            weight_loading_mode=weight_loading_mode, quant_config=quant_config, lora_list=lora_list,
            unet=unet, vae=vae, controlnet=controlnet,
            component_lora_context=getattr(self, '_selected_component_lora_context', None),
            execution_device=device, _verification_callback=verification)
        if verification is not None:
            verification.check()
        if _reviewed_weight_format_identity is not None and (
            weight_binding is None or _reviewed_weight_format_identity != weight_binding.signature
        ):
            raise ValueError('Selected weight-format bytes changed after cache validation; repair and retry.')
        if weight_binding is not None:
            runtime_policy['weight_format_identity'] = weight_binding.receipt['sha256']
            if weight_binding.text_encoder_quantization is not None:
                runtime_policy['text_encoder_quantization_identity'] = weight_binding.text_encoder_quantization['signature']
                runtime_policy['text_encoder_quantization'] = deepcopy(weight_binding.text_encoder_quantization)
            if weight_binding.execution_mode is not None:
                runtime_policy['weight_format_execution_mode'] = weight_binding.execution_mode
        requested_offload_mode = offload_mode
        offload_mode = normalize_offload_mode(
            offload_mode,
            auto_offload=auto_offload,
            device=device,
        )
        from .modular_utils import component_group_offload_types, component_offload_modes
        from modiff.modular_runtime_policy import reviewed_reference_component_attention
        from modiff.diffusers_offload import LEAF_LEVEL_GROUP_COMPONENTS
        vision_policies = reviewed_reference_component_attention(
            model_type, reviewed_workflow_id,
            rocm=bool(getattr(torch.version, 'hip', None)) and str(device).startswith('cuda'),
            bfloat16=dtype == torch.bfloat16,
        )
        if vision_policies:
            runtime_policy['component_vision_attention'] = vision_policies
        group_types = component_group_offload_types(model_type) if offload_mode in {
            OFFLOAD_MODE_GROUP_CPU, OFFLOAD_MODE_GROUP_DISK} else {}
        group_entrypoint_kwargs = {}
        if group_types:
            runtime_policy['component_group_offload_types'] = group_types
            group_entrypoint_kwargs['leaf_level_components'] = tuple(sorted(
                (LEAF_LEVEL_GROUP_COMPONENTS - group_types.keys())
                | {name for name, kind in group_types.items() if kind == 'leaf_level'}))
        component_modes = component_offload_modes(model_type) if offload_mode in {
            OFFLOAD_MODE_GROUP_CPU, OFFLOAD_MODE_GROUP_DISK} else {}
        if component_modes:
            runtime_policy['component_offload_modes'] = component_modes
            group_entrypoint_kwargs['resident_components'] = tuple(sorted(
                name for name, mode in component_modes.items() if mode == OFFLOAD_MODE_NONE))
        group_names = tuple(dict.fromkeys((*DEFAULT_GROUP_COMPONENTS, *group_types, *component_modes)))
        if model_type == 'MiniMaxMusic3ModularPipeline' and group_types:
            # Its autoregressive loop enters individual heads and embeddings in a
            # different order from the component's outer forward. Prefetch cannot
            # predict that order from a warmup pass on the outer component.
            group_entrypoint_kwargs['synchronous_components'] = ('language_model', 'rvq_depth_decoder')
        if weight_loading_mode == 'cuda':
            _cuda_weight_loading_controls(model_type=model_type, offload_mode=offload_mode, device=device, dtype=dtype,
                                          lora_list=lora_list, quant_config=quant_config, unet=unet, vae=vae,
                                          controlnet=controlnet, weight_variant=weight_variant)
        from modiff.joint_av_model_adapters import (
            required_joint_av_adapter, prepare_required_model_adapter, apply_required_model_adapter,
            require_owned_model_components,
        )
        required_adapter = required_joint_av_adapter(model_type, real_repo_id, revision, reviewed_workflow_id)
        prepared_model_adapter = None
        if required_adapter is not None:
            if _source != 'hub' or lora_list not in (None, []):
                raise ValueError('Pika requires its pinned model adapter and does not admit extra style adapters.')
            require_owned_model_components(unet, vae, controlnet)
            prepared_model_adapter = prepare_required_model_adapter(required_adapter)
            if _required_model_adapter_identity not in (None, prepared_model_adapter[1].descriptor_sha256):
                raise ValueError('The required model adapter changed after cache validation.')
            runtime_policy['required_model_adapter'] = {
                'repository': real_repo_id, 'revision': revision,
                'weight_name': required_adapter.weight_name, 'sha256': required_adapter.sha256,
                'component': required_adapter.component, 'scale': 1.0,
            }
        elif _required_model_adapter_identity is not None:
            raise ValueError('Private required-adapter identity has no selected model authority.')
        component_dtypes = reviewed_component_dtypes(model_type, dtype)
        generation_inputs = {
            "model_type": model_type, "repo_id": real_repo_id, "revision": revision,
            "dtype": dtype, "device": device, "auto_offload": auto_offload,
            "offload_mode": offload_mode, "quant_config": quant_config,
            "weight_loading_mode": weight_loading_mode,
            **runtime_policy,
        }
        if (get_model_type_metadata(model_type) or {}).get('weight_formats'):
            generation_inputs['weight_format'] = weight_format
        from modiff.native_disk_lora import (
            publish_disk_lora_binding, requested_disk_lora_policy, validate_disk_lora_targets,
        )
        component_context = getattr(self, '_selected_component_lora_context', None)
        if component_context is not None and _reviewed_component_lora_identity != component_context.signature:
            raise ValueError('Selected component callback authority is stale.')
        disk_lora_policy = requested_disk_lora_policy({**generation_inputs, 'lora_list': lora_list},
            component_context=component_context)
        # Failed/partial construction or mutation must never retain a successful
        # marker from an earlier incarnation of this loader.
        self._weight_format_binding = weight_binding
        self._native_disk_lora_state = None
        self._loader_diagnostics = {
            "node_id": self.node_id,
            "loader": "ModelsLoader",
            "model_type": model_type,
            "repo_id": None,
            "workflow_id": reviewed_workflow_id,
            "dtype": str(dtype),
            "weight_variant": weight_variant,
            "graph_offload_mode": safe_diagnostic_value(requested_offload_mode),
            "normalized_offload_mode": offload_mode,
            "auto_offload": bool(auto_offload),
            "trust_remote_code": bool(trust_remote_code),
            "quantized_components": [],
            "runtime_policy": {"requested": runtime_policy, "attention": None, "vae": None},
            "components_to_load": [],
            "components_reused": [],
            "components_loaded": [],
            "components_failed": [],
            "components_skipped": [],
            "components_unknown": [],
            "offload": {
                "mode": offload_mode,
                "incremental": False,
                "components": [],
            },
        }
        if weight_binding is not None:
            self._loader_diagnostics['weight_format'] = weight_binding.receipt
        if offload_mode not in [
            OFFLOAD_MODE_NONE,
            OFFLOAD_MODE_MODEL_CPU,
            OFFLOAD_MODE_GROUP_CPU,
            OFFLOAD_MODE_GROUP_DISK,
        ]:
            self.notify(
                f"Modular Diffusers ModelsLoader does not support {offload_mode} offload.",
                variant="error",
                persist=False,
                autoHideDuration=MESSAGE_DURATION,
            )
            return None

        try:
            quant_config = normalize_quant_config_input(quant_config)
        except TypeError as exc:
            self.notify(str(exc), variant="error", persist=False, autoHideDuration=MESSAGE_DURATION)
            raise exc
        self._loader_diagnostics["quantized_components"] = sorted(list(quant_config.keys())) if quant_config else []
        packed_provider = packed_transformer_disk_provider(offload_mode, quant_config)
        if quant_config and offload_mode == OFFLOAD_MODE_GROUP_DISK:
            disk_components = set(group_names).difference(group_entrypoint_kwargs.get("resident_components", ()))
            if packed_provider and supports_packed_disk(
                packed_provider, real_repo_id, model_type, _source, revision, dtype, device, None,
            ):
                if ('transformer' not in disk_components or weight_binding or weight_variant
                        or weight_loading_mode != 'cpu' or lora_list or any(x is not None for x in (unet, vae, controlnet))):
                    raise ValueError("FP8 disk loading requires the unmodified model and its SSD-backed denoiser.")
                from modules.DiffusersRuntime.main import assert_runtime_quantization_full_residency
                assert_runtime_quantization_full_residency(
                    model_id=real_repo_id, revision=revision, quantization_config=quant_config,
                    device=str(device), offload_mode=offload_mode, device_map=None, packed_disk=True,
                )
            else:
                packed_provider = None
                validate_disk_quantizers(offload_mode, quant_config, components=disk_components)
        self._loader_diagnostics["quantization"] = safe_diagnostic_value(component_quant_config_summary(quant_config))

        logger.debug(f"""
            ModelsLoader ({self.node_id}) received parameters:
            - repo_id: {repo_id}
            - reviewed_variant: {reviewed_variant}
            - dtype: {dtype}
            - device: {device}
            - unet: {unet}
            - vae: {vae}
            - controlnet: {controlnet}
            - quant_config: {quant_config}
            - auto_offload: {auto_offload}
            - offload_mode: {offload_mode}
            - trust_remote_code: {trust_remote_code}
            - lora_list: {lora_list}
            - model_type: {model_type}
            - workflow_id: {reviewed_workflow_id}
        """)

        components_to_update = {}

        if unet:
            components_to_update.update(
                components.get_components_by_ids(ids=[unet["model_id"]], return_dict_with_names=True)
            )
        if vae:
            components_to_update.update(
                components.get_components_by_ids(ids=[vae["model_id"]], return_dict_with_names=True)
            )
        if controlnet:
            components_to_update.update(
                components.get_components_by_ids(ids=[controlnet["model_id"]], return_dict_with_names=True)
            )

        # Explicit component inputs remain owned by their source node. Validate
        # before global offload setup, pipeline creation, or any policy hook.
        for name, component in components_to_update.items():
            assert_explicit_component_runtime_policy(name, component, runtime_policy)
            if isinstance(component_dtypes, dict) and name in component_dtypes:
                if getattr(component, "dtype", None) != component_dtypes[name]:
                    raise ValueError(f"Connected component {name!r} violates the selected precision contract.")
            component_mode = runtime_policy.get('component_offload_modes', {}).get(name, offload_mode)
            if offload_mode in {OFFLOAD_MODE_GROUP_CPU, OFFLOAD_MODE_GROUP_DISK} and name not in group_names:
                # Group hooks leave auxiliary components such as ControlNet
                # under their source owner's placement. Do not require or
                # later stamp the pipeline's different policy onto them.
                component_mode = getattr(component, '_modiff_offload_mode', None) or OFFLOAD_MODE_NONE
            assert_explicit_component_placement_policy(
                name, component, offload_mode=component_mode, device=device, node_id=self.node_id,
            )

        if real_repo_id == "":
            self.notify(
                "Please provide a valid Repository ID.",
                variant="error",
                persist=False,
                autoHideDuration=MESSAGE_DURATION,
            )
            return None
        self._loader_diagnostics["repo_id"] = real_repo_id
        custom_identity = None
        custom_binding = None
        pipeline_load_path = real_repo_id
        if is_custom_pipeline:
            expected_identity = modiff_pipeline_identity
            if not isinstance(expected_identity, Mapping):
                raise ValueError(
                    "Custom Modular Diffusers execution requires a complete backend-issued identity. "
                    "Use Review and Refresh Custom Contract before running this loader."
                )
            parsed_identity = CustomPipelineExecutionIdentity.from_value(expected_identity)
            if parsed_identity.trust_remote_code != trust_remote_code:
                raise ValueError(
                    "The selected custom pipeline trust setting does not match its backend-issued identity."
                )
            custom_binding = resolve_custom_pipeline_binding(
                source=_source,
                repo_id=real_repo_id,
                revision=str(revision or "").strip() or None,
                trust_remote_code=trust_remote_code,
                expected_identity=expected_identity,
            )
            custom_identity = custom_binding.identity.to_dict()
            real_repo_id = custom_binding.identity.repo_id
            revision = custom_binding.identity.revision
            pipeline_load_path = custom_binding.repository_path
            if _reviewed_custom_identity not in (None, custom_binding.identity.execution_id):
                raise ValueError(
                    "The reviewed custom pipeline metadata changed after cache validation; retry the run."
                )
            loader_component_outputs = tuple(custom_binding.pipeline_config().loader_component_outputs)
        self._loader_diagnostics["revision"] = revision

        use_group_offload = offload_mode in [OFFLOAD_MODE_GROUP_CPU, OFFLOAD_MODE_GROUP_DISK]

        cuda_weight_loading = _prepare_cuda_weight_loading(
            model_type=model_type, repository=real_repo_id, revision=revision, index_filename=reviewed_index_filename,
        ) if weight_loading_mode == 'cuda' else None
        ssd_weight_loading = None
        from modiff.safetensors_streaming import WINDOWS_QUALIFICATION
        if WINDOWS_QUALIFICATION and model_type == 'Flux3DistilledModularPipeline':
            from modiff.flux3_windows_qualification import prepare
            ssd_weight_loading = prepare(
                model_type, _source, real_repo_id, revision, reviewed_workflow_id, weight_binding,
                {**generation_inputs, 'lora_list': lora_list, 'unet': unet, 'vae': vae, 'controlnet': controlnet,
                 'vae_slicing': vae_slicing, 'vae_tiling': vae_tiling}, loading=True,
            )
            runtime_policy['streamed_components'] = ('text_encoder',)
            self._loader_diagnostics['weight_loading'] = {
                'mode': 'mixed', 'budget': ssd_weight_loading['budget'], 'streamed_components': ['text_encoder'],
            }
        elif weight_loading_mode == 'ssd_stream':
            if _source != 'hub' or weight_variant is not None or component_context is not None or required_adapter is not None:
                raise ValueError('SSD streaming cannot remap mutable components or alternate weight files.')
            ssd_weight_loading = _prepare_ssd_weight_loading(
                model_type, real_repo_id, revision, reviewed_index_filename, reviewed_workflow_id,
                {**generation_inputs, 'weight_format': weight_format, 'lora_list': lora_list,
                 'unet': unet, 'vae': vae, 'controlnet': controlnet},
            )
            witness = (str(ssd_weight_loading['snapshot']), tuple(sorted(
                (name, item['layoutSha256']) for name, item in ssd_weight_loading['weighted'].items()
            )), ssd_weight_loading['cache_limit'])
            if _reviewed_stream_identity not in (None, witness):
                raise ValueError('SSD-streaming checkpoint changed after cache validation.')
            component_modes = {**component_modes, **dict.fromkeys(ssd_weight_loading['resident'], 'none')}
            runtime_policy['component_offload_modes'] = component_modes
            group_entrypoint_kwargs['resident_components'] = tuple(sorted(ssd_weight_loading['resident']))
            self._loader_diagnostics['weight_loading'] = {
                'mode': weight_loading_mode, 'budget': ssd_weight_loading['budget'],
                'streamed_components': sorted(ssd_weight_loading['streamed']),
            }
        if cuda_weight_loading is not None:
            self._loader_diagnostics['weight_loading'] = {
                'mode': 'cuda', 'parallel_loading': cuda_weight_loading['parallel'],
                'parameter_conversion_reserve': cuda_weight_loading['reserve'],
            }
        if component_context is not None and getattr(component_context.placement, 'mode', None) == 'model_cpu':
            from modiff.flux3_lora_placement import assert_manager_placement_scope
            assert_manager_placement_scope(components, self.node_id)
        if ssd_weight_loading is not None and getattr(components, '_auto_offload_enabled', False):
            # The manager's global hook would replace Accelerate's layer hooks.
            # An exclusively owned previous policy can be retired on a switch.
            configure_components_manager_offload(components, mode=OFFLOAD_MODE_NONE,
                                                 device=device, node_id=self.node_id)
        if offload_mode == OFFLOAD_MODE_MODEL_CPU and self.loader is not None:
            prior_streams = [component_id for component_id in components.collections.get(self.node_id, ())
                             if getattr(components.components[component_id], '_modiff_ssd_streamed', False)]
            if prior_streams:
                assert_components_manager_offload_ownership(
                    components, mode=offload_mode, device=device, node_id=self.node_id,
                )
                for component_id in prior_streams:
                    components.remove_from_collection(component_id, self.node_id)
        configure_components_manager_offload(components, mode=offload_mode, device=device, node_id=self.node_id)

        if custom_binding is not None:
            self.loader = custom_binding.instantiate(
                components_manager=components,
                collection=self.node_id,
            )
        else:
            self.loader = _instantiate_reviewed_builtin_pipeline(
                model_type,
                pipeline_load_path,
                index_filename=reviewed_index_filename,
                index_document=reviewed_index_document,
                components_manager=components,
                collection=self.node_id,
                workflow_id=reviewed_workflow_id,
            )
        self._loader_diagnostics["component_revision_pins"] = pin_modular_component_revisions(
            self.loader,
            real_repo_id,
            revision,
        )

        # Apply the reviewed filename variant before resident-component lookup.
        # ComponentSpec.load() records the effective variant in its load id, so
        # setting it only at load time could otherwise reuse default-variant
        # weights for an fp16-variant graph.
        if weight_variant is not None:
            for component_spec in self.loader._component_specs.values():
                if component_spec.default_creation_method != "from_config":
                    component_spec.variant = weight_variant

        weight_load_kwargs = {}
        if weight_binding is not None:
            quant_config, weight_load_kwargs = weight_binding.configure(self.loader, dtype, quant_config)
            generation_inputs['quant_config'] = quant_config
            self._loader_diagnostics['quantized_components'] = sorted(quant_config)
            self._loader_diagnostics['quantization'] = safe_diagnostic_value(component_quant_config_summary(quant_config))
            if weight_binding.text_encoder_quantization is not None:
                self._loader_diagnostics['weight_loading'] = {'mode': 'mixed',
                    'component_devices': {'text_encoder': 'cuda:0', 'transformer': 'cpu', 'vae': 'cpu'},
                    'text_encoder_recipe': weight_binding.text_encoder_quantization['recipeId']}
        ALL_COMPONENTS = self.loader.pretrained_component_names
        disk_lora_targets = validate_disk_lora_targets(
            self.loader, disk_lora_policy, components_to_update, components, self.node_id,
        )
        selected_group_placement = (component_context is not None
                                    and getattr(component_context.placement, 'mode', None) in {'group_cpu', 'group_disk'})
        deferred_disk_targets = disk_lora_targets if selected_group_placement or (
            component_context is None and disk_lora_policy and disk_lora_policy[1]
        ) else ()
        if required_adapter is not None and use_group_offload:
            # Required model weights must be injected before hooks persist the
            # component's parameters to disk or establish the group placement.
            deferred_disk_targets = tuple(dict.fromkeys((*deferred_disk_targets, required_adapter.component)))

        # The already-reviewed installed block contract is authoritative. Passing
        # the repository here would make upstream parse its index a second time.
        # Whole-workflow contracts such as MiniMax Music do not necessarily have
        # a top-level block named ``text_encoder``. Their execution adapter uses
        # the exact full component inventory instead.
        # Exact expanded workflows execute their reviewed upstream block
        # placements individually and therefore require one complete,
        # identity-bound component bundle just like package-owned top-level
        # workflow adapters.
        whole_workflow_components = (
            model_type in REVIEWED_WHOLE_WORKFLOW_MODEL_TYPES
            or model_type in REVIEWED_EXPANDED_WORKFLOW_MODEL_TYPES
            or reviewed_workflow_id is not None
        )
        text_encoder_names = _loader_text_encoder_component_names(self.loader)

        components_to_load = [c for c in ALL_COMPONENTS if c not in components_to_update]
        components_to_reload = []

        denoiser_options = ["unet", "transformer"]
        denoiser_name = next((option for option in denoiser_options if option in ALL_COMPONENTS), None)

        for comp_name in components_to_load:
            comp_spec = self.loader.get_component_spec(comp_name)
            if (packed_provider and comp_name == 'transformer') or (component_context is not None and comp_name in disk_lora_targets):
                components_to_reload.append(comp_name)
                continue
            if comp_spec.load_id != "null":
                # Reuse requires the same model identity, dtype, quantization,
                # execution device, and offload policy. In particular, never
                # carry a group-offload hook into a differently configured run.
                comp_ids_to_reuse = reusable_component_ids(
                    components,
                    name=comp_name,
                    load_id=comp_spec.load_id,
                    dtype=component_dtypes,
                    requested_quantization=quant_config.get(comp_name) if quant_config else None,
                    offload_mode=offload_mode,
                    device=device,
                    node_id=self.node_id,
                    runtime_policy=runtime_policy,
                )
                if ssd_weight_loading and comp_name == 'transformer' and comp_name in ssd_weight_loading['streamed']:
                    # The operator can lower the ceiling or request pure SSD.
                    # Retained memory is already reflected in the live free
                    # counters, so a warm owner need not pay its cold cost twice.
                    comp_ids_to_reuse = [
                        key for key in comp_ids_to_reuse
                        if (placement := getattr(components.get_one(component_id=key), '_modiff_stream_placement', None))
                        and placement['ramBytes'] <= ssd_weight_loading['cache_limit']
                    ]

                if not comp_ids_to_reuse:
                    components_to_reload.append(comp_name)
                else:
                    # Reuse existing component
                    self._loader_diagnostics.setdefault("components_reused", []).append(comp_name)
                    components_to_update.update(
                        components.get_components_by_ids(ids=comp_ids_to_reuse, return_dict_with_names=True)
                    )
        validate_disk_lora_targets(self.loader, disk_lora_policy, components_to_update, components, self.node_id)
        if deferred_disk_targets and any(name in components_to_update for name in deferred_disk_targets):
            raise ValueError('Retained disk LoRA targets must be recreated before native loader execution.')

        required_components = (
            set(ALL_COMPONENTS)
            if whole_workflow_components
            else {denoiser_name, "vae", "scheduler", *text_encoder_names}
        )
        required_components.update(loader_component_outputs)
        required_components = {name for name in required_components if name}
        self._loader_diagnostics["required_components"] = sorted(required_components)
        self._loader_diagnostics["components_to_load"] = list(components_to_reload)

        incremental_group_offload = should_incrementally_group_offload(
            use_group_offload=use_group_offload,
            quant_config=quant_config,
        )
        # Mandatory moderation artifacts and checker construction must succeed
        # before loading the much larger generation components. Publication
        # below uses the same ordinary managed owner and sealed bundle.
        cosmos_safety_checker = None
        if model_type in COSMOS_SAFETY_MODEL_TYPES:
            from .cosmos_safety import build_cosmos_safety_checker
            cosmos_safety_checker = build_cosmos_safety_checker(
                owner_node_id=self.node_id, model_type=model_type,
            )
        if verification is not None:
            verification.check()
        with self.diffusers_loading_progress():
            load_components_strict(
                self.loader,
                names=components_to_reload,
                required_names=required_components,
                model_id=real_repo_id,
                dtype=dtype,
                offload_mode=offload_mode,
                quant_config=quant_config,
                diagnostics=self._loader_diagnostics,
                component_load_kwargs={
                    "torch_dtype": component_dtypes,
                    **({
                        "cache_dir": _primary_component_cache_dirs(
                            self.loader, real_repo_id, revision, reviewed_index_filename,
                        ),
                        # The exact built-in artifact is installed by Model Manager.
                        # Optional SDK probes must not contact the Hub during Run.
                        "local_files_only": True,
                    } if custom_binding is None else {}),
                    **({"variant": weight_variant} if weight_variant is not None else {}),
                    "trust_remote_code": trust_remote_code,
                    "quantization_config": quant_config,
                    **weight_load_kwargs,
                },
                incremental_group_offload={
                    "component_names": group_names,
                    "device": device,
                    "mode": offload_mode,
                    "node_id": self.node_id,
                    "scope": "modular-diffusers",
                    **group_entrypoint_kwargs,
                    **({"offload_root": component_context.placement.disk_root}
                       if selected_group_placement and component_context.placement.disk_root is not None else {}),
                }
                if incremental_group_offload
                else None,
                selected_components=components_to_update,
                deferred_group_offload_components=deferred_disk_targets,
                cuda_weight_loading=cuda_weight_loading,
                weight_format_binding=weight_binding,
                ssd_weight_loading=ssd_weight_loading,
                **({'packed_disk_provider': packed_provider} if packed_provider else {}),
            )
        self.loader.update_components(**components_to_update)

        if ssd_weight_loading:
            streamed = self.loader.text_encoder if ssd_weight_loading.get('windows_qualification') else self.loader.transformer
            self._loader_diagnostics['weight_loading']['placement'] = dict(streamed._modiff_stream_placement)
        self._loader_diagnostics['runtime_policy'] = apply_modular_runtime_policy(
            self.loader, runtime_policy,
            owned_component_names=self._loader_diagnostics.get('components_loaded', ()),
        )
        applied_policy = dict(runtime_policy)
        applied_attention = self._loader_diagnostics['runtime_policy']['attention']
        if runtime_policy['attention_backend'] != 'inherit' and not (
            applied_attention and (applied_attention['applied'] or applied_attention['reset'])
        ):
            applied_policy['attention_backend'] = None
        applied_vae = self._loader_diagnostics['runtime_policy']['vae'] or {}
        for field in ('vae_slicing', 'vae_tiling'):
            applied_policy[field] = next((item['enabled'] for item in applied_vae.get('applied', [])
                                          if item['feature'] == field.removeprefix('vae_')), None)
        self._loader_diagnostics['runtime_policy']['applied_controls'] = applied_policy

        if model_type == "StableDiffusionXLModularPipeline":
            reset_owned_sdxl_ip_adapter_for_loader(self.loader)

        if use_group_offload:
            try:
                offload_result = apply_component_group_offload(
                    self.loader,
                    component_names=[name for name in group_names if name not in deferred_disk_targets
                                     and name not in (ssd_weight_loading or {}).get('streamed', ())],
                    device=device,
                    mode=offload_mode,
                    node_id=self.node_id,
                    scope="modular-diffusers",
                    **group_entrypoint_kwargs,
                    **({"offload_root": component_context.placement.disk_root}
                       if selected_group_placement and component_context.placement.disk_root is not None else {}),
                )
                if not offload_result.applied and not deferred_disk_targets and ssd_weight_loading is None:
                    raise RuntimeError("No compatible Modular Diffusers component was available to offload.")
                self._loader_diagnostics["offload"].update(
                    {
                        "mode": offload_result.mode,
                        "method": "safetensors_stream" if ssd_weight_loading is not None else offload_result.method,
                        "components": sorted(
                            set(self._loader_diagnostics["offload"].get("components", []) + offload_result.components)
                            | (ssd_weight_loading or {}).get('streamed', set())
                        ),
                        "disk_path": offload_result.disk_path,
                        "detail": offload_result.detail,
                    }
                )
                logger.debug(f" ModelsLoader: applied {offload_mode} to {offload_result.components}")
            except RuntimeError as exc:
                self.notify(str(exc), variant="error", persist=False, autoHideDuration=MESSAGE_DURATION)
                raise
        elif ssd_weight_loading and ssd_weight_loading.get('metal_qualification'):
            # Never call .to() on a meta skeleton. The VAE alone is resident.
            self.loader.vae.to(device)
            self._loader_diagnostics['offload'].update({
                'mode': offload_mode, 'method': 'mps_mapped_qualification',
                'components': sorted(ssd_weight_loading['streamed']),
            })
        elif offload_mode == "none":
            resident_modules = place_pipeline_components(
                self.loader,
                device,
                progress_callback=lambda name, index, total: self.progress(
                    99,
                    phase="component_placement",
                    message=(
                        f"Placing {name} on {device} ({index}/{total}); "
                        "this one-time accelerator copy can take several minutes"
                    ),
                    current_step=index,
                    total_steps=total,
                ),
            )
            self._loader_diagnostics["offload"].update(
                {
                    "mode": offload_mode,
                    "method": "to_device",
                    "components": resident_modules,
                }
            )
        elif offload_mode == OFFLOAD_MODE_MODEL_CPU:
            self._loader_diagnostics["offload"].update(
                {
                    "mode": offload_mode,
                    "method": "components_manager_auto_cpu_offload",
                    "components": [],
                }
            )

        self._loader_diagnostics["regional_compile"] = configure_required_regional_compile(
            self.loader,
            model_type=model_type,
        )

        self.record_generation_inputs({**generation_inputs, **applied_policy})

        record_pipeline_component_runtime_policy(
            self.loader,
            offload_mode=offload_mode,
            device=device,
            node_id=self.node_id,
            runtime_policy=runtime_policy,
            applied_runtime_policy=applied_policy,
            excluded_component_names=components_to_update,
        )

        print(f" ModelsLoader: reloaded components: {components_to_reload}")
        print(f" ModelsLoader: updated components: {components_to_update.keys()}")

        if component_context is not None:
            from modiff.native_component_lora import begin_component_mutation
            begin_component_mutation(self, disk_lora_policy, components, component_context)
        applied_loras = None
        if required_adapter is not None:
            applied_loras = apply_required_model_adapter(self.loader, required_adapter, prepared_model_adapter)
        elif lora_list not in (None, []) and (
            weight_binding is None or component_context is not None
        ):
            from modiff.native_component_lora import SelectedComponentLifecycle
            adapter = SelectedComponentLifecycle(self, component_context, components) if component_context is not None else None
            prepared_loras = update_lora_adapters(self.loader, lora_list, component_adapter=adapter)
            apply_lora_scheduler_override(self.loader, prepared=prepared_loras)
            applied_loras = prepared_loras.resolved
        elif hasattr(self.loader, "unload_lora_weights"):
            self.loader.unload_lora_weights()
            applied_loras = ()

        if deferred_disk_targets:
            result = apply_component_group_offload(
                self.loader, component_names=deferred_disk_targets, device=device,
                mode=offload_mode, node_id=self.node_id, scope='modular-diffusers',
                **group_entrypoint_kwargs,
                allow_streaming=not selected_group_placement,
                offload_root=component_context.placement.disk_root if selected_group_placement else None,
            )
            if not result.applied:
                raise RuntimeError('Selected LoRA target components could not install their final offload hooks.')
            self._loader_diagnostics['offload']['components'] = sorted(set(
                self._loader_diagnostics['offload'].get('components', []) + result.components,
            ))

        # Construct loaded_components at the end after all modifications
        try:
            loaded_components = {}
            if denoiser_name is not None:
                loaded_components["unet_out"] = node_get_component_info(
                    node_id=self.node_id,
                    manager=components,
                    name=denoiser_name,
                )
            if "vae" in ALL_COMPONENTS:
                loaded_components["vae_out"] = node_get_component_info(
                    node_id=self.node_id,
                    manager=components,
                    name="vae",
                )
            if text_encoder_names:
                loaded_components["text_encoders"] = {
                    name: node_get_component_info(node_id=self.node_id, manager=components, name=name)
                    for name in text_encoder_names
                }
            if "scheduler" in ALL_COMPONENTS or _register_default_created_scheduler(
                self.loader, components, self.node_id,
            ):
                loaded_components["scheduler"] = node_get_component_info(
                    node_id=self.node_id,
                    manager=components,
                    name="scheduler",
                )
            # Every selected pipeline can supply an approved custom block.
            # Publish the models already loaded by the existing policy; this
            # must neither require inactive optional components nor load them.
            loaded_components["pipeline_components"] = {
                name: node_get_component_info(node_id=self.node_id, manager=components, name=name)
                for name in ALL_COMPONENTS
                if getattr(self.loader, name, None) is not None
            }

            loaded_components.update(
                {
                    name: node_get_component_info(node_id=self.node_id, manager=components, name=name)
                    for name in loader_component_outputs
                }
            )
        except ValueError as e:
            self.notify(
                f" ModelsLoader: Error retrieving component info: {e}",
                variant="error",
                persist=False,
                autoHideDuration=MESSAGE_DURATION,
            )
            self._loader_diagnostics.setdefault("components_failed", []).append(
                {
                    "name": "component_info",
                    "required": True,
                    "error": str(e),
                }
            )
            raise RuntimeError(f"ModelsLoader could not retrieve required component info: {e}") from e

        # Mint only after every loading and component-info step succeeded. A
        # cache hit keeps these dictionaries (and this identity token), while
        # each successful re-execution receives a new token.
        checker_model_id = None
        try:
            if cosmos_safety_checker is not None:
                from modiff.cosmos_safety_contract import COSMOS_SAFETY_BUNDLE_MEMBER
                checker_model_id = self.mm_add(cosmos_safety_checker)
                loaded_components["pipeline_components"][COSMOS_SAFETY_BUNDLE_MEMBER] = {
                    "model_id": checker_model_id, "owner_node_id": self.node_id,
                }
                self._loader_diagnostics["cosmos_safety"] = {
                    "owner_node_id": self.node_id,
                    "model_id": checker_model_id,
                    "artifacts": list(cosmos_safety_checker._modiff_cosmos_artifacts),
                    "package_version": "0.3.1",
                }
            pipeline_instance_token = issue_pipeline_instance_token(
                model_type=model_type,
                repo_id=real_repo_id,
                repo_source=_source,
                revision=revision,
                model_index=reviewed_index_document,
            )

            # Make every connected output self-describing. Runtime cleanup may
            # recreate downstream nodes without replaying their dynamic UI signal.
            annotate_modular_loader_outputs(
                loaded_components,
                repo_id=real_repo_id,
                repo_source=_source,
                model_type=model_type,
                revision=revision,
                trust_remote_code=bool(trust_remote_code),
                custom_identity=custom_identity,
                pipeline_instance_token=pipeline_instance_token,
            )
        except Exception:
            if checker_model_id is not None:
                self.mm_remove(checker_model_id)
            raise

        staged_names = self._loader_diagnostics.get("bounded_packed_cpu_handoff", [])
        if offload_mode == OFFLOAD_MODE_MODEL_CPU and (staged_names or getattr(components, "_modiff_nf4_switch_owners", None)):
            from modiff.quantized_cpu_handoff import install_quantized_switch_handoff

            eligible = [getattr(self.loader, name) for name in staged_names]
            bounded_switch = install_quantized_switch_handoff(components, eligible)
            self._loader_diagnostics["bounded_packed_runtime_handoff"] = bounded_switch
            logger.debug("NF4 model CPU handoff prepared %s; bounded runtime switches: %s", staged_names, bounded_switch)
        logger.debug(f" ModelsLoader: Final component_manager state: {components}")

        if requested_disk_lora_policy({**generation_inputs, 'lora_list': lora_list}, component_context=component_context) != disk_lora_policy:
            raise ValueError('Native disk LoRA inputs changed during loading; the partial owner cannot be reused.')
        if weight_binding is not None and weight_binding.text_encoder_quantization is not None:
            from modiff.flux3_text_encoder_quantization import text_encoder_nf4_consumed_quantization
            consumed_quantization = text_encoder_nf4_consumed_quantization(self.loader, weight_binding, quant_config)
            self.record_generation_inputs({**generation_inputs, **applied_policy, 'quant_config': consumed_quantization})
        publish_disk_lora_binding(self, disk_lora_policy, components)
        if applied_loras is not None:
            from modiff.applied_adapter_provenance import stage_adapter_observation
            stage_adapter_observation(self, applied_loras)

        from modiff.builtin_media_evidence import enabled as capture_enabled
        if (capture_enabled() and custom_binding is None and (use_group_offload or offload_mode == 'none')
                and isinstance(self._execution_input_record, dict)):
            from modiff.diffusers_offload import observe_component_placement
            placement = observe_component_placement(self.loader, device)
            if placement:
                if packed_provider:
                    placement['packedTransformer'] = self._loader_diagnostics['packed_transformer']
                self._execution_input_record['inferencePlacement'] = placement
        if (capture_enabled() and custom_binding is None and quant_config
                and isinstance(self._execution_input_record, dict)):
            from modiff.modular_runtime_diagnostics import observed_bnb4_components
            observed = observed_bnb4_components(self.loader, quant_config)
            if observed:
                placement = self._execution_input_record.setdefault('inferencePlacement', {
                    'schemaVersion': 1, 'source': 'modular-bnb4-loader', 'device': str(device),
                })
                placement['quantizedComponents'] = observed
        return loaded_components
