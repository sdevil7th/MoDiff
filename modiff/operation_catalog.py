"""Canonical authoring operations over existing executors and dependency gates.

A resolved binding is a node schema, never a graph recipe or execution receipt.
Runtime validation still checks the connected pipeline, state and resource owner.
"""

from collections import defaultdict
from copy import deepcopy
import json

from modiff.operation_contracts import _identifier, operation_owns_model, with_operation_semantics
from modiff.operation_inventory import load_operation_inventory

_STANDARD_DEFAULT_MODULES = {
    "modules.DiffusersImage", "modules.DiffusersAudio", "modules.DiffusersVideo", "modules.DiffusersThreeD",
}

# Older inpainting profiles predate the capability records on execution specs.
# Use the reviewed Qwen creator settings and the ordinary FLUX Fill recipe
# (embedded guidance), never the generic four-step sampler's defaults.
_INPAINT_RECIPE_DEFAULTS = {
    "qwen-image:inpaint-direct": (50, 4.5),
    "qwen-edit:direct-inpaint": (40, 4.0),
    "flux-fill:direct": (50, 30.0),
}


def _video_adapter_defaults(pipeline, task):
    """Bind the reviewed hidden dependency when creating a new video loader."""
    from modiff.studio_execution_specs import (
        LTX2_IC_LORA_CANNY_WEIGHT_NAME, studio_model_dependencies_for_pair,
    )

    # The direct and equivalent in-context profiles use the same reviewed
    # Canny artifact, registered under the modular capability.
    owner = "LTX2ModularPipeline" if pipeline == "LTX2InContextPipeline" else pipeline
    values = {}
    for item in studio_model_dependencies_for_pair(owner, task):
        if item["id"] in {"animatediff-motion-adapter-v1-5-2", "animatelcm-motion-adapter-and-lora"}:
            key = "motion_adapter"
        elif item["id"] == "ltx2-ic-lora-canny-control":
            key = "ic_lora"
            values["ic_lora_weight_name"] = LTX2_IC_LORA_CANNY_WEIGHT_NAME
        else:
            continue
        values[key + "_id"] = {"source": "hub", "value": item["repo"]}
        values[key + "_revision"] = item["revision"]
    return values


def fresh_library_defaults(module, action, params):
    """Seed only newly inserted cards, before asynchronous field actions run."""
    defaults = fresh_device_offload_defaults(module, params)
    if module not in _STANDARD_DEFAULT_MODULES or action != "LoadPipeline":
        return defaults
    model = params.get("model_id", {}).get("value")
    revision = params.get("revision")
    if (isinstance(model, dict) and model.get("source") == "hub"
            and isinstance(model.get("value"), str) and model["value"]
            and isinstance(revision, dict) and not revision.get("value") and not revision.get("default")):
        # Match the loader field action. Never infer a pin for a different
        # repository, a local source, or a user-authored model selection.
        from modiff.model_artifact_catalog import catalog_revision
        pin = catalog_revision(model["value"])
        if pin is not None:
            defaults["revision"] = pin
    return defaults


def fresh_device_offload_defaults(module, params, binding=None):
    """Choose resident placement for newly authored Metal cards that allow it."""
    if (module not in _STANDARD_DEFAULT_MODULES | {"modules.ModularDiffusers", "modules.DiffusersRuntime"}
            or {"auto_offload", "offload_mode"} & (binding or {}).keys()):
        return {}
    device = params.get("device", {})
    mode = params.get("offload_mode", {})
    selected = device.get("value") or device.get("default")
    if (selected not in ("mps", "mps:0")
            or "none" not in mode.get("options", ())):
        return {}
    defaults = {"offload_mode": "none"}
    if "auto_offload" in params:
        defaults["auto_offload"] = False
    return defaults


def seed_standard_operation_defaults(node, profile):
    """Initialize a new ordinary operation from its reviewed model profile.

    This is authoring only: never call it on saved nodes or dynamic field updates.
    Shared pipeline classes (for example Flux dev/schnell/Krea) must use the
    selected profile, not whichever repository is the adapter's default.
    """
    from modiff.authoring_examples import seed_operation_example

    seed_operation_example(node, profile.default_repo)
    if node["module"] not in _STANDARD_DEFAULT_MODULES | {"modules.ModularDiffusers", "modules.HuggingFaceTransformers"} or profile.loader_module != node["module"]:
        return
    from modiff.studio_execution_specs import studio_capability_definition

    capability = studio_capability_definition(profile.model_type, repository=profile.default_repo)
    if node["action"] == profile.loader_action:
        defaults = {"dtype": capability.get("defaultDtype")}
        placement = capability.get('offloadSupport', {}).get('default')
        current = node['values'].get('offload_mode', node['params'].get('offload_mode', {}).get('default'))
        if placement in profile.supported_offload_modes and current not in profile.supported_offload_modes:
            defaults.update(offload_mode=placement, auto_offload=placement != 'none')
        if 'defaultWeightFormat' in capability:
            from modiff.modular_weight_formats import capability_default_weight_format
            defaults['weight_format'] = capability_default_weight_format(capability)
        if profile.id == "cosmos3-super-text-to-image:official-modular-workflow":
            defaults.update(auto_offload=False, offload_mode="none")
        if "none" in profile.supported_offload_modes:
            defaults.update(fresh_device_offload_defaults(
                node["module"], node["params"], node["operation"]["binding"]["values"],
            ))
    elif node["module"] == "modules.DiffusersAudio":
        # The owner overlay identifies the controls used by this task. Seed only
        # visible fields below; the ordinary generator also holds inactive
        # controls for other adapters, which must keep their historical defaults.
        defaults = {
            "audio_duration": capability.get("recommendedDuration"),
            "sample_rate": capability.get("recommendedSampleRate"),
            "num_inference_steps": capability.get("recommendedSteps"),
            "stable_audio_steps": capability.get("recommendedSteps"),
            "guidance_scale": capability.get("recommendedGuidance"),
            "stable_audio_guidance": capability.get("recommendedGuidance"),
        }
    else:
        size = capability.get("defaultSize", {})
        task = node.get("operation", {}).get("task")
        if task == "outpaint":
            size = capability.get("outpaintDefaults", size)
        defaults = {
            "num_inference_steps": capability.get("recommendedSteps"),
            "guidance_scale": capability.get("recommendedGuidance"),
            "width": size.get("width"),
            "height": size.get("height"),
            "seed": capability.get("recommendedSeed"),
        }
        if (profile.model_type in {"Cosmos3OmniModularPipeline", "Cosmos3DistilledModularPipeline"}
                and task == "text_to_image"):
            # The shared video capability recommends 189 frames, but both
            # still-image encoders and decoders require exactly one.
            defaults["num_frames"] = 1
        if profile.model_type == "HeliosPyramidDistilledModularPipeline":
            # This denoiser consumes three stage counts, not the scalar step count.
            for stage in (1, 2, 3):
                defaults[f"pyramid_stage_{stage}_steps"] = capability["recommendedSteps"]
        if profile.id == "cosmos3-super-text-to-image:official-modular-workflow" and "prompt" in node["params"]:
            from pathlib import Path
            caption = (Path(__file__).resolve().parents[1] / "data/cosmos3-super-t2i-publisher-caption.v1.json").read_text(encoding="utf-8")
            json.loads(caption)  # Validate the artifact without changing its tokenizer input bytes.
            defaults.update(prompt=caption, negative_prompt="")
        if node["module"] == "modules.DiffusersVideo":
            defaults.update(
                num_frames=capability.get("recommendedFrames"),
                frame_rate=capability.get("recommendedFps"),
                strength=capability.get("recommendedStrength"),
                max_sequence_length=capability.get("recommendedMaxSequenceLength"),
            )
        elif node["module"] == "modules.DiffusersThreeD":
            defaults["frame_size"] = size.get("width")
    if node["module"] == "modules.DiffusersImage" and node["action"] != "LoadPipeline":
        from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS

        adapter = IMAGE_PIPELINE_ADAPTERS[profile.pipeline_class]
        if not capability and profile.id in _INPAINT_RECIPE_DEFAULTS:
            steps, guidance = _INPAINT_RECIPE_DEFAULTS[profile.id]
            defaults.update(num_inference_steps=steps, guidance_scale=guidance)
        if adapter.secondary_guidance_parameter == "guidance_scale":
            # Historical fields route primary guidance to true CFG. The
            # reviewed model recommendation is distilled guidance; opt new
            # drafts into its separate control without reinterpreting saved
            # values or changing the adapter's legacy invocation contract.
            defaults.update(
                guidance_scale=1.0,
                guidance_scale_2=capability.get("recommendedGuidance", adapter.secondary_guidance_default),
                use_guidance_scale_2=True,
            )
    if (node["module"] == "modules.ModularDiffusers" and node["action"] == "Guider"
            and profile.pipeline_class in {"FluxModularPipeline", "FluxKontextModularPipeline"}):
        # Ordinary native FLUX uses transformer embedded guidance. A connected
        # true-CFG owner is an explicit opt-in, separate from that control.
        defaults.update(enabled=False, guidance_scale=1.0)
        node["params"]["guidance_scale"]["min"] = 0.0
    if profile.model_type == 'HunyuanVideo15ModularPipeline':
        from modiff.hunyuan_video15_artifacts import stage_authoring_defaults
        defaults = stage_authoring_defaults(
            node['action'], node['values'].get('workflow_id'), defaults, capability,
        )
    for key, value in defaults.items():
        field = node["params"].get(key)
        if value is None or field is None or field.get("hidden") or field.get("display") == "output":
            continue
        node["params"][key]["value"] = deepcopy(value)
        node["values"][key] = deepcopy(value)


def _standard_sources():
    from modules.DiffusersImage.main import get_image_operation_contracts
    from modules.DiffusersVideo.main import get_video_operation_contracts
    from modules.DiffusersAudio.main import get_audio_operation_contracts
    from modules.DiffusersThreeD.main import get_three_d_operation_contracts
    from modules.HuggingFaceTransformers.main import get_depth_operation_contracts, get_image_text_operation_contracts
    from modiff.integrated_operation_contracts import get_integrated_operation_contracts

    return (
        get_image_operation_contracts,
        get_video_operation_contracts,
        get_audio_operation_contracts,
        get_three_d_operation_contracts,
        get_depth_operation_contracts,
        get_image_text_operation_contracts,
        get_integrated_operation_contracts,
    )


def _standard_schema(contract, modules):
    """Reuse the same owner overlays/signals as dynamic field callbacks."""
    module, action = contract["nodeKey"].rsplit(".", 1)
    pipeline = contract.get("binding", {}).get("pipelineClass", contract["pipelineClass"])
    task = contract["task"]
    fields, values, signal = {}, deepcopy(contract.get("binding", {}).get("values", {})), None
    if contract["decomposition"] == "integrated":
        from modiff.integrated_operation_contracts import integrated_operation_values, integrated_operation_fields

        values = integrated_operation_values(contract)
        fields = integrated_operation_fields(contract, modules)
    elif module == "modules.DiffusersImage":
        from modules.DiffusersImage.main import (
            IMAGE_PIPELINE_ADAPTERS,
            image_pipeline_contract,
            image_loader_field_params,
            image_operation_loader_defaults,
            image_action_field_params,
            _image_output_options,
        )

        adapter = IMAGE_PIPELINE_ADAPTERS[pipeline]
        signal = image_pipeline_contract(adapter, task)
        fields = (
            image_loader_field_params(adapter)
            if action == "LoadPipeline"
            else image_action_field_params(signal, action)
        )
        if action != "LoadPipeline" and "output_type" not in fields:
            fields["output_type"] = {"options": _image_output_options(adapter, action)}
        values = {"pipeline_class": pipeline, "mode": task} if action == "LoadPipeline" else {"image_contract": signal}
        if action == "LoadPipeline":
            values.update(image_operation_loader_defaults(adapter))
    elif module == "modules.DiffusersVideo":
        from modules.DiffusersVideo.main import VIDEO_PIPELINE_ADAPTERS, video_operation_field_params, _adapter_signal

        adapter = VIDEO_PIPELINE_ADAPTERS[pipeline]
        signal = _adapter_signal(adapter)
        if action == "LoadPipeline":
            values = {"pipeline_class": pipeline, **_video_adapter_defaults(pipeline, task)}
        else:
            fields = video_operation_field_params(adapter, task, contract['operationId'])
            values = {"video_contract": _adapter_signal(adapter), "mode": task}
    elif module == "modules.DiffusersAudio":
        from modules.DiffusersAudio.main import AUDIO_PIPELINE_ADAPTERS

        adapter = AUDIO_PIPELINE_ADAPTERS[pipeline]
        mode = adapter.contract_for_mode(task)
        signal = mode.signal_value(pipeline, adapter.default_repo)
        if action == "LoadPipeline":
            values = {"pipeline_class": pipeline, "mode": task}
        else:
            fields = mode.field_param_overlay()
            values = {"audio_contract": mode.signal_value(pipeline, adapter.default_repo), "task_type": mode.task_type}
    elif module == "modules.DiffusersThreeD":
        from modules.DiffusersThreeD.main import THREE_D_PIPELINE_ADAPTERS

        adapter = THREE_D_PIPELINE_ADAPTERS[pipeline]
        signal = adapter.signal_value()
        if action == "LoadPipeline":
            values = {"pipeline_class": pipeline, "mode": task}
        else:
            fields = adapter.signal_value()["fieldParams"]
            values = {"three_d_contract": adapter.signal_value()}
    elif module == "modules.HuggingFaceTransformers":
        if action in {"LoadDepthEstimationModel", "PredictDepth"}:
            values = {"pipeline_class": pipeline} if action == "LoadDepthEstimationModel" else {}
        else:
            from modules.HuggingFaceTransformers.main import image_text_operation_schema

            fields, values = image_text_operation_schema(pipeline, task, action)
    params = deepcopy(modules[module][action]["params"])
    if module == 'modules.DiffusersImage':
        from modules.DiffusersImage.main import image_action_params
        params = image_action_params(params, pipeline, action)
    if action == "LoadPipeline":
        from modiff.model_artifact_catalog import catalog_revision

        if "execution_recipe" in params:
            # These loaders use their own resource fields when no override is
            # connected. New stage drafts must not propose a spurious repair.
            params["execution_recipe"]["required"] = False
        values.update(
            model_id={"source": "hub", "value": adapter.default_repo},
            revision=getattr(adapter, "revision", None) or catalog_revision(adapter.default_repo) or "",
        )
        if "execution_profile_id" in params:
            from modiff.diffusers_profiles import (
                execution_profiles_for_execution,
                resolve_execution_profiles_for_loader,
            )

            _, reason = resolve_execution_profiles_for_loader(module, action, values)
            if reason == "loader_profile_ambiguous":
                # Direct and reviewed equivalent identities can share a loader.
                # Bind only the unique public route the user actually selected.
                # Keep this runtime value out of identifier-only discovery hints.
                selected = [
                    profile for profile in execution_profiles_for_execution(contract["pipelineClass"], task)
                    if profile.public and profile.pipeline_class == pipeline
                    and profile.loader_module == module and profile.loader_action == action
                ]
                if len(selected) == 1:
                    values["execution_profile_id"] = selected[0].id
        params["pipeline"]["signal"]["value"] = deepcopy(signal)
        if "audio_contract" in params:
            values["audio_contract"] = signal
        if "three_d_contract" in params:
            values["three_d_contract"] = signal
        if module == "modules.DiffusersImage":
            values["conditioning_kind"] = adapter.conditioning_kind or "none"
            if adapter.default_conditioning_repo:
                values["conditioning_model_id"] = {"source": "hub", "value": adapter.default_conditioning_repo}
                values["conditioning_revision"] = catalog_revision(adapter.default_conditioning_repo) or ""
            else:
                # A new unconditioned operation must not inherit the generic
                # loader's hidden ControlNet model and demand its installation.
                values["conditioning_model_id"] = ""
                values["conditioning_revision"] = ""
        if "mode" in params:
            params["mode"]["options"] = [adapter.mode] if module == "modules.DiffusersThreeD" else list(adapter.modes)
    # Selector defaults must agree with the resolved operation before any field
    # callback fires. This also prevents connecting a stale default signal.

    for name, overlay in fields.items():
        if name in params:
            params[name].update(deepcopy(overlay))
    return params, {key: value for key, value in values.items() if key in params}


def build_operation_catalog(modules, profiles, *, catalog_resolver=None):
    from modules.ModularDiffusers.modular_utils import get_modular_operation_contracts
    from modules.ModularDiffusers.operation_contracts import get_modular_task_operation_contracts
    from modiff.modular_workflow_contracts import PINNED_MODULAR_REPOSITORY_WORKFLOW_LIMITS
    from modiff.optional_runtime_execution import (
        loader_optional_runtime_requirement,
        optional_runtime_requirement_blocks_execution,
    )

    inventory = load_operation_inventory()
    contracts = [with_operation_semantics(c) for c in get_modular_operation_contracts(modules)]
    standard = [with_operation_semantics(c) for source in _standard_sources() for c in source(modules)]
    for contract in standard:
        # Only lightweight selector values belong in discovery. Full dynamic
        # signals and field overlays are resolved on demand from their owner.
        module, action = contract["nodeKey"].rsplit(".", 1)
        params = modules[module][action]["params"]
        contract["binding"]["values"] = {
            key: value
            for key, value in {"pipeline_class": contract["pipelineClass"], "mode": contract["task"]}.items()
            if key in params
        }
    contracts.extend(standard)
    contracts.extend(get_modular_task_operation_contracts(modules))
    for contract in contracts:
        contract["binding"]["pipelineClass"] = contract["pipelineClass"]

    # Existing reviewed equivalence decisions select whole standard calls.
    # Never expose their upstream hierarchy as an executable stage sequence.
    identities = {(c["pipelineClass"], c["task"], c["operationId"]) for c in contracts}
    stage_tasks = {(c["pipelineClass"], c["task"]) for c in contracts if c["decomposition"] in {"block", "bundle"}}
    for pipeline in inventory["pipelines"]:
        if not pipeline["equivalentTo"]:
            continue
        # Exact public profiles retain task-scoped equivalence and reviewed local
        # aliases (for example Wan22Pipeline). A class-level review decision alone
        # must not promote extra modes of the destination implementation.
        routes = [
            p
            for p in profiles
            if p["model_type"] == pipeline["pipelineClass"] and p["pipeline_class"] != pipeline["pipelineClass"]
        ]
        for candidate in standard:
            if (pipeline["pipelineClass"], candidate["task"]) in stage_tasks:
                continue  # Keep one coherent loader/stage path for this task.
            identity = (pipeline["pipelineClass"], candidate["task"], candidate["operationId"])
            if identity in identities or not any(
                p["pipeline_class"] == candidate["pipelineClass"]
                and candidate["task"] in p["modes"]
                and candidate["nodeKey"].startswith(p["loader_module"] + ".")
                for p in routes
            ):
                continue
            contract = deepcopy(candidate)
            contract["pipelineClass"] = pipeline["pipelineClass"]
            contracts.append(contract)
            identities.add(identity)
    contracts.sort(key=lambda c: (c["pipelineClass"], c["task"] or "", c["operationId"]))
    if len(contracts) != len(identities):
        raise ValueError("Operation identities must be unique.")

    by_pipeline = defaultdict(lambda: defaultdict(list))
    for contract in contracts:
        if contract["task"] is not None:
            by_pipeline[contract["pipelineClass"]][contract["task"]].append(contract)
    reviewed = {p["pipelineClass"]: p for p in inventory["pipelines"]}
    support = []
    for pipeline in sorted(set(reviewed) | {c["pipelineClass"] for c in contracts}):
        entry = deepcopy(
            reviewed.get(
                pipeline,
                {
                    "pipelineClass": pipeline,
                    "coverage": "local-adapter",
                    "reason": "Existing MoDiff adapter alias.",
                    "equivalentTo": [],
                    "upstreamTasks": [],
                },
            )
        )
        tasks = []
        task_records = by_pipeline[pipeline]
        for task in sorted(set(task_records) | {t["task"] for t in entry["upstreamTasks"]}):
            records = task_records.get(task, [])
            loaders = [c for c in records if operation_owns_model(c)]
            selected_profiles = [
                p
                for p in profiles
                if any(
                    p["pipeline_class"] == c["binding"]["pipelineClass"]
                    and c["nodeKey"] == p["loader_module"] + "." + p["loader_action"]
                    # Modular workflow owners establish stage task support. Studio's
                    # curated modes do not replace that allowlist, but an exact
                    # artifact's declared workflow limits still restrict its profile.
                    and (task in p["modes"] or (
                        p["execution_path"] == "modular-diffusers" and p["model_type"] == p["pipeline_class"]
                        and not p.get("required_diffusers_provider")
                    ))
                    and (
                        p["execution_path"] != "modular-diffusers"
                        or (p["pipeline_class"], p["default_repo"]) not in PINNED_MODULAR_REPOSITORY_WORKFLOW_LIMITS
                        or c.get("workflowId") in PINNED_MODULAR_REPOSITORY_WORKFLOW_LIMITS[
                            (p["pipeline_class"], p["default_repo"])
                        ]
                    )
                    for c in loaders
                )
            ]
            complete = bool(loaders and any(c["decomposition"] != "loader" for c in records))
            runtime_requirements = [p["optionalRuntimeRequirement"] for p in selected_profiles]
            for contract in records:
                if operation_owns_model(contract):
                    continue  # Its exact profiles are already accounted for above.
                module, action = contract["nodeKey"].rsplit(".", 1)
                requirement = loader_optional_runtime_requirement(
                    module, action, contract["binding"]["values"], catalog_resolver=catalog_resolver
                )
                if requirement["requiredNow"]:
                    runtime_requirements.append(requirement)
            runtime_requirements = list({json.dumps(r, sort_keys=True): r for r in runtime_requirements}.values())
            deps = (
                "unknown"
                if not selected_profiles
                else (
                    "blocked"
                    if any(optional_runtime_requirement_blocks_execution(r) for r in runtime_requirements)
                    else "ready"
                )
            )
            tasks.append(
                {
                    "task": task,
                    "execution": "adapter"
                    if selected_profiles and complete
                    else ("declared" if records else "unavailable"),
                    "decomposition": "stages"
                    if any(c["decomposition"] in {"block", "bundle"} for c in records)
                    else ("pipeline" if any(c["decomposition"] in {"pipeline", "integrated"} for c in records) else "none"),
                    "operationIds": sorted(c["operationId"] for c in records),
                    "executionProfileIds": sorted(p["id"] for p in selected_profiles),
                    "dependencies": deps,
                    "runtimeRequirements": deepcopy(runtime_requirements),
                }
            )
        entry["tasks"] = tasks
        support.append(entry)
    return contracts, support


def build_evaluation_authoring_catalog(modules, *, catalog_resolver=None):
    """Project exact operator-selected private profiles for Expert authoring.

    The existing artifact observer verifies the whole installed wheel before
    returning any identities. Keep this projection separate from public
    profiles, Studio specifications and qualification/Auto admission.
    """
    from modiff.diffusers_evaluation_runtime import selected_diffusers_evaluation_authoring_profile_ids
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES
    from modiff.model_artifact_catalog import catalog_profile_repository_revisions

    from modiff.studio_execution_specs import studio_public_authoring_replacements
    replaced = studio_public_authoring_replacements()
    identities = tuple(identity for identity in selected_diffusers_evaluation_authoring_profile_ids()
                       if identity not in replaced)
    if not identities:
        return None
    profiles = []
    for identity in identities:
        profile = DIFFUSERS_EXECUTION_PROFILES.get(identity)
        if (profile is None or profile.id != identity or profile.public is not False
                or profile.live_proof is not False):
            raise ValueError("Evaluation authoring requires an exact private unqualified execution profile.")
        profiles.append(profile.to_public_dict(
            observe_optional_runtime=True, optional_runtime_catalog_resolver=catalog_resolver,
        ))
    revisions = catalog_profile_repository_revisions(profiles)
    for profile in profiles:
        if profile["id"] in revisions:
            profile["repository_revisions"] = deepcopy(revisions[profile["id"]])
        policy = DIFFUSERS_EXECUTION_PROFILES[profile["id"]].adapter_authoring
        if policy is not None:
            owner = modules.get(profile["loader_module"], {}).get(profile["loader_action"])
            if type(owner) is not dict:
                raise ValueError("Adapter authoring requires current registered loader metadata.")
            policy.validate_required_controls(owner.get("params"))
            if (profile.get("adapterAuthoring") != policy.to_public_dict()
                    or not set(policy.tasks).issubset(profile["modes"])
                    or any({"repo": repo, "revision": revision} not in revisions.get(profile["id"], [])
                           for repo, revision in policy.repository_revisions)):
                raise ValueError("Evaluation adapter authoring does not match its reviewed task and catalog.")
    _, support = build_operation_catalog(modules, profiles, catalog_resolver=catalog_resolver)
    exact_support = []
    covered = set()
    for row in support:
        tasks = []
        for task in row["tasks"]:
            exact_ids = sorted(profile["id"] for profile in profiles
                if profile["pipeline_class"] == row["pipelineClass"] and task["task"] in profile["modes"]
                and profile["id"] in task["executionProfileIds"])
            if exact_ids and task["execution"] == "adapter":
                tasks.append({**task, "executionProfileIds": exact_ids})
                covered.update((identity, task["task"]) for identity in exact_ids)
        if tasks:
            exact_support.append({**row, "tasks": tasks})
    if any((profile["id"], task) not in covered for profile in profiles for task in profile["modes"]):
        raise ValueError("Evaluation authoring requires exact reviewed pipeline/task support.")
    from modiff.studio_execution_specs import studio_operation_authoring_selections
    authoring = studio_operation_authoring_selections(profiles)
    return {
        "schemaVersion": 1, "scope": "expert-authoring",
        "autoEligible": False, "templateEligible": False, "galleryEligible": False,
        "executionProfiles": profiles, "pipelineSupport": exact_support,
        **({"authoringRecipes": authoring} if authoring else {}),
    }


def resolve_operation(modules, contracts, selection):
    """Resolve one canonical operation into an existing ordinary node definition."""
    if not isinstance(selection, dict) or set(selection) != {"pipelineClass", "task", "operationId"}:
        raise ValueError("Select an exact pipeline, task and operation.")
    _identifier(selection["pipelineClass"])
    if selection["task"] is not None:
        _identifier(selection["task"])
    operation = selection["operationId"]
    if not isinstance(operation, str) or len(operation.split(".")) != 2:
        raise ValueError("Invalid operation identity.")
    for part in operation.split("."):
        _identifier(part)
    matches = [c for c in contracts if all(c[key] == value for key, value in selection.items())]
    if len(matches) != 1:
        raise ValueError("The selected pipeline/task has no unique operation binding.")
    contract = matches[0]
    module, action = contract["nodeKey"].rsplit(".", 1)
    definition = deepcopy(modules[module][action])
    definition["label"] = contract["operationId"].split(".")[1].replace("_", " ").title()
    values = dict(contract["binding"]["values"])
    if module == "modules.ModularDiffusers":
        if contract["nodeType"] == "loader":
            from modules.ModularDiffusers.modular_utils import get_all_model_types, get_model_type_metadata
            from modules.ModularDiffusers.loaders import (
                ModelsLoader,
                MODELS_LOADER_IDENTITY_OUTPUTS,
                CUSTOM_PIPELINE_IDENTITY_FIELD,
            )
            from modiff.model_artifact_catalog import require_catalog_revision
            from modiff.modular_weight_formats import declared_weight_formats

            metadata = get_model_type_metadata(contract["binding"]["pipelineClass"])
            definition["params"]["model_type"]["options"] = get_all_model_types(include_contract_only=True)
            formats = declared_weight_formats(contract["binding"]["pipelineClass"], metadata)
            definition["params"]["weight_format"].update(options=list(formats), hidden=len(formats) < 2)
            repository = metadata["default_repo"]
            values["dtype"] = metadata["default_dtype"]
            if repository:
                values["repo_id"] = {"source": "hub", "value": repository}
                values["revision"] = require_catalog_revision(
                    repository, model_type=contract["binding"]["pipelineClass"]
                )
            variants = ModelsLoader._reviewed_workflow_variants(
                model_type=contract["binding"]["pipelineClass"],
                workflow_id=contract["workflowId"],
                default_repository=repository,
            )
            definition["params"]["reviewed_variant"].update(options=list(variants), hidden=len(variants) < 2)
            values["reviewed_variant"] = repository if repository in variants else ""
            definition["params"]["repo_id"]["fieldOptions"]["filter"] = {
                "hub": {"className": [contract["binding"]["pipelineClass"]]},
            }
            signal_value = (
                "" if metadata.get("execution_status") == "contract_only" else contract["binding"]["pipelineClass"]
            )
            for name in MODELS_LOADER_IDENTITY_OUTPUTS:
                definition["params"][name]["signal"] = {
                    "direction": "output",
                    "origin": CUSTOM_PIPELINE_IDENTITY_FIELD,
                    "value": signal_value,
                }
            for port in contract["ports"]:
                if "component" in port["roles"]:
                    definition["params"][port["name"]]["hidden"] = port["hidden"]
        elif action in {"Guider", "Layers"}:
            from modules.ModularDiffusers.modular_utils import get_model_type_metadata

            metadata = get_model_type_metadata(contract["binding"]["pipelineClass"])
            if action == "Guider":
                definition["params"]["guider"]["options"] = list(metadata["guider_options"])
                # Match the pinned upstream encoder's ClassifierFreeGuidance
                # configuration; Z-Image Turbo must keep CFG disabled.
                if contract["pipelineClass"] in {
                    "QwenImageModularPipeline", "QwenImageEditModularPipeline",
                    "QwenImageEditPlusModularPipeline", "QwenImageLayeredModularPipeline",
                    "ZImageModularPipeline",
                }:
                    values.update(
                        guider="ClassifierFreeGuidance",
                        guidance_scale=5.0 if contract["pipelineClass"] == "ZImageModularPipeline" else 4.0,
                        enabled=contract["pipelineClass"] != "ZImageModularPipeline",
                        guidance_rescale=0.0, use_original_formulation=False, start=0.0, stop=1.0,
                    )
                    definition["params"]["guidance_scale"]["min"] = 0.0
                elif contract["pipelineClass"] in {"FluxModularPipeline", "FluxKontextModularPipeline"}:
                    values.update(
                        guider="ClassifierFreeGuidance", guidance_scale=1.0, enabled=False,
                        guidance_rescale=0.0, use_original_formulation=False, start=0.0, stop=1.0,
                    )
                    definition["params"]["guidance_scale"]["min"] = 0.0
            else:
                definition["params"]["blocks_select"]["options"] = list(metadata["layer_block_options"])
                values["blocks_select"] = []
        elif action.startswith('Workflow'):
            # Fresh operations project selected task visibility (including
            # sampler controls and mutually exclusive conditioning inputs).
            # Saved node schemas are never passed through this authoring path.
            for port in contract['ports']:
                if port['direction'] == 'input' and port['name'] in definition['params']:
                    definition['params'][port['name']]['hidden'] = port['hidden']
            if contract['pipelineClass'] == 'MiniMaxH3ImageModularPipeline':
                from modiff.h3_image_studio_specs import image_stage_field_overrides, image_stage_excluded_fields
                from modiff.modular_action_bindings import MODULAR_ACTION_BINDINGS
                action_key = next(key for key, (_, node_key) in MODULAR_ACTION_BINDINGS.items()
                                  if node_key == contract['nodeKey'])
                for name, overlay in image_stage_field_overrides(action_key, contract['workflowId']).items():
                    definition['params'][name].update(deepcopy(overlay))
                    if 'default' in overlay:
                        values[name] = overlay['default']
                for name in image_stage_excluded_fields(action_key):
                    definition['params'].pop(name, None)
        else:
            from modules.ModularDiffusers.modular_utils import get_model_type_metadata

            metadata = get_model_type_metadata(contract["binding"]["pipelineClass"])
            config = metadata["node_params"][contract["nodeType"]]
            for name, overlay in config["params"].items():
                definition["params"].setdefault(name, {}).update(deepcopy(overlay))
            if action in {"EncodePrompt", "Denoise", "DecodeLatents"} and not any(
                port["direction"] == "input" and port["name"] == "pipeline_components"
                for port in contract["ports"]
            ):
                definition["params"].pop("pipeline_components", None)
            if action == "Controlnet":
                # A standalone ControlNet has no ModelsLoader payload from
                # which to recover this identity after instance recreation.
                # Persist the same explicit choice normally set by its reverse
                # canvas signal. Component ownership is still checked at run.
                values["model_type"] = contract["binding"]["pipelineClass"]
    else:
        definition["params"], values = _standard_schema(contract, modules)
    for key, value in values.items():
        if key not in definition["params"]:
            raise ValueError("Operation binding targets an undeclared field.")
        definition["params"][key]["value"] = deepcopy(value)
    result = {**definition, "module": module, "action": action, "values": values, "operation": deepcopy(contract)}
    for name, value in fresh_device_offload_defaults(module, result["params"], contract["binding"]["values"]).items():
        result["params"][name]["value"] = value
        result["values"][name] = value
    if module == 'modules.ModularDiffusers' and action == 'ModelsLoader':
        from modiff.diffusers_profiles import execution_profiles_for_execution
        profiles = [profile for profile in execution_profiles_for_execution(contract['pipelineClass']) if profile.public]
        if len(profiles) == 1:
            seed_standard_operation_defaults(result, profiles[0])
    if module in _STANDARD_DEFAULT_MODULES:
        from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS
        from modules.DiffusersAudio.main import AUDIO_PIPELINE_ADAPTERS
        from modules.DiffusersVideo.main import VIDEO_PIPELINE_ADAPTERS
        from modules.DiffusersThreeD.main import THREE_D_PIPELINE_ADAPTERS
        from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

        adapters = {
            "modules.DiffusersImage": IMAGE_PIPELINE_ADAPTERS,
            "modules.DiffusersAudio": AUDIO_PIPELINE_ADAPTERS,
            "modules.DiffusersVideo": VIDEO_PIPELINE_ADAPTERS,
            "modules.DiffusersThreeD": THREE_D_PIPELINE_ADAPTERS,
        }[module]
        adapter = adapters[contract["binding"]["pipelineClass"]]
        profiles = [
            p for p in DIFFUSERS_EXECUTION_PROFILES.values()
            if p.public and p.loader_module == module and p.pipeline_class == adapter.pipeline_class
            and p.default_repo == adapter.default_repo and contract["task"] in p.modes
        ]
        if len(profiles) == 1:
            seed_standard_operation_defaults(result, profiles[0])
    from modiff.authoring_examples import seed_operation_example

    seed_operation_example(result)
    return result


def operation_port_compatibility(output, input_):
    """Advisory only; model-owned objects always require runtime validation."""
    from modiff.block_definition_v2 import _block_value_types_are_compatible_v2

    if output["direction"] != "output" or input_["direction"] != "input":
        return "incompatible"
    if not _block_value_types_are_compatible_v2(output["types"], input_["types"]):
        return "incompatible"
    left, right = output["semantics"], input_["semantics"]
    if left["scope"] != right["scope"] or left["kind"] != right["kind"]:
        return "incompatible"
    if right["state"] is not None and left["state"] != right["state"]:
        return "incompatible"
    if left["kind"] == "component" and left["members"] and right["members"]:
        available = {m["name"]: m["type"] for m in left["members"]}
        if any(
            m["name"] not in available
            or (m["type"] != available[m["name"]] and "opaque" not in {m["type"], available[m["name"]]})
            for m in right["members"]
        ):
            return "incompatible"
    if left["owner"] == "same_loader" or right["owner"] == "same_loader" or left["kind"] == "opaque":
        return "runtime_validation"
    return "compatible"
