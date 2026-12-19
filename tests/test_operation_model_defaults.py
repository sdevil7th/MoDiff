"""New generic workflows must retain the selected model's reviewed defaults."""
from copy import deepcopy
from unittest.mock import patch

import pytest

from modules import MODULE_MAP
from modiff.operation_catalog import build_operation_catalog, resolve_operation
from modiff.operation_starters import resolve_operation_starter


@pytest.fixture(scope="module")
def contracts():
    return build_operation_catalog(MODULE_MAP, [], catalog_resolver=lambda: {})[0]


@pytest.mark.parametrize("profile,task", [
    ("cosmos3-nano", "text_to_image"),
    ("cosmos3-super-text-to-image", "text_to_image"),
    ("cosmos3-distilled-text-to-image", "text_to_image"),
    ("cosmos3-nano", "text_to_video"),
    ("cosmos3-nano", "image_to_video"),
    ("cosmos3-distilled-image-to-video", "image_to_video"),
])
def test_fresh_cosmos_frame_count_follows_selected_task(contracts, profile, task):
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    spec = DIFFUSERS_EXECUTION_PROFILES[profile + ":official-modular-workflow"]
    draft = resolve_operation_starter(MODULE_MAP, contracts, {
        "pipelineClass": spec.pipeline_class, "task": task, "executionProfileId": spec.id,
    })
    encoder = next(n for n in draft["nodes"] if n["action"].endswith("TextEncode"))
    frames = encoder["params"]["num_frames"]
    if task == "text_to_image":
        assert encoder["values"].get("num_frames") == frames.get("value") == 1
    else:
        assert "num_frames" not in encoder["values"] and "value" not in frames
    assert frames["default"] == 189


@pytest.mark.parametrize("profile,steps", [
    ("helios-base", 50), ("helios-pyramid", 10), ("helios-pyramid-distilled", 2),
])
@pytest.mark.parametrize("task", ["text_to_video", "image_to_video", "video_to_video"])
def test_fresh_helios_steps_reach_the_consumed_stage_fields(contracts, profile, steps, task):
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    spec = DIFFUSERS_EXECUTION_PROFILES[profile + ":official-modular-workflow"]
    draft = resolve_operation_starter(MODULE_MAP, contracts, {
        "pipelineClass": spec.pipeline_class, "task": task, "executionProfileId": spec.id,
    })
    denoise = next(n for n in draft["nodes"] if n["action"] == "WorkflowVideoDenoise")
    assert denoise["values"]["num_inference_steps"] == steps
    for stage in (1, 2, 3):
        name = f"pyramid_stage_{stage}_steps"
        field = denoise["params"][name]
        assert field["default"] == 10
        if profile == "helios-pyramid-distilled":
            assert denoise["values"].get(name) == field.get("value") == steps
        else:
            assert name not in denoise["values"] and "value" not in field


@pytest.mark.parametrize("profile", [
    "animatediff-sd15-v2:direct", "animatediff-sd15-v2-pag:direct",
    "animatediff-sd15-v2-video-to-video:direct", "animatediff-sd15-v2-controlnet:direct",
    "animatediff-sd15-v2-controlnet-video-to-video:direct", "animatelcm-sd15:direct",
    "ltx2-in-context:direct", "ltx2-modular:equivalent-in-context",
])
def test_fresh_video_profile_includes_its_required_hidden_adapter(contracts, profile):
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES
    from modiff.model_artifact_catalog import require_catalog_revision
    from modiff.studio_execution_specs import (
        ANIMATEDIFF_MOTION_REPO, ANIMATELCM_MOTION_REPO,
        LTX2_IC_LORA_CANNY_REPO, LTX2_IC_LORA_CANNY_WEIGHT_NAME,
    )

    spec = DIFFUSERS_EXECUTION_PROFILES[profile]
    selection = {"pipelineClass": spec.pipeline_class, "task": spec.modes[0], "executionProfileId": profile}
    draft = resolve_operation_starter(MODULE_MAP, contracts, selection)
    loader = next(n for n in draft["nodes"] if n["action"] == "LoadPipeline")
    if profile.startswith("ltx2"):
        key, repo = "ic_lora", LTX2_IC_LORA_CANNY_REPO
        assert loader["values"].get("ic_lora_weight_name") == LTX2_IC_LORA_CANNY_WEIGHT_NAME
        assert not loader["values"].get("motion_adapter_id")
    else:
        key = "motion_adapter"
        repo = ANIMATELCM_MOTION_REPO if "animatelcm" in profile else ANIMATEDIFF_MOTION_REPO
        assert not loader["values"].get("ic_lora_id")
    expected = {
        key + "_id": {"source": "hub", "value": repo},
        key + "_revision": require_catalog_revision(repo),
    }
    for name, value in expected.items():
        assert loader["params"][name].get("value") == value
        assert loader["values"][name] == value
    assert loader["values"]["model_id"]["value"] == spec.default_repo
    standalone = resolve_operation(MODULE_MAP, contracts, {
        "pipelineClass": spec.pipeline_class, "task": spec.modes[0],
        "operationId": loader["operation"]["operationId"],
    })
    for name, value in expected.items():
        assert standalone["params"][name].get("value") == value
        assert standalone["values"][name] == value


@pytest.mark.parametrize("profile", [
    "animatediff-sd15-v2-video-to-video:direct", "animatediff-sd15-v2-controlnet-video-to-video:direct",
    "cogvideox-2b-video-to-video:direct",
])
def test_video_edit_starter_uses_reviewed_source_strength(contracts, profile):
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    spec = DIFFUSERS_EXECUTION_PROFILES[profile]
    draft = resolve_operation_starter(MODULE_MAP, contracts, {
        "pipelineClass": spec.pipeline_class, "task": spec.modes[0], "executionProfileId": profile,
    })
    sampler = next(node for node in draft["nodes"] if node["action"] == "Generate")
    assert sampler["params"]["strength"].get("value") == 0.8
    assert sampler["values"]["strength"] == 0.8


@pytest.mark.parametrize("profile,pipeline,steps,guidance", [
    ("qwen-image:inpaint-direct", "QwenImageInpaintPipeline", 50, 4.5),
    ("qwen-edit:direct-inpaint", "QwenImageEditInpaintPipeline", 40, 4.0),
    ("flux-fill:direct", "FluxFillPipeline", 50, 30.0),
])
def test_selection_inpainting_uses_the_selected_checkpoint_recipe(
    contracts, profile, pipeline, steps, guidance,
):
    selection = {"pipelineClass": pipeline, "task": "inpaint", "executionProfileId": profile}
    draft = resolve_operation_starter(MODULE_MAP, contracts, selection)
    sampler = next(node for node in draft["nodes"] if node["action"] in ("Inpaint", "Denoise"))
    for key, expected in (("num_inference_steps", steps), ("guidance_scale", guidance)):
        field = sampler["params"][key]
        assert field.get("value", field.get("default")) == expected
        assert sampler["values"][key] == expected
        assert field.get("min", expected) <= expected <= field.get("max", expected)

    sampler["params"]["num_inference_steps"]["value"] = 13
    sampler["values"]["num_inference_steps"] = 13
    saved = deepcopy(draft)
    resolve_operation_starter(MODULE_MAP, contracts, selection)
    assert draft == saved


@pytest.mark.parametrize("profile,pipeline,steps,guidance,size,dtype", [
    ("lcm-dreamshaper-v7:direct", "LatentConsistencyModelPipeline", 4, 8.5, 512, "float32"),
    ("flux-schnell:direct", "FluxPipeline", 4, 1.0, 1024, "bfloat16"),
    ("flux-krea:direct", "FluxPipeline", 28, 1.0, 1024, "bfloat16"),
    ("pixart-sigma-1024:direct", "PixArtSigmaPipeline", 20, 4.5, 1024, "float32"),
])
def test_profile_starter_uses_reviewed_values_without_constructing_models(
    contracts, profile, pipeline, steps, guidance, size, dtype,
):
    original = deepcopy(MODULE_MAP["modules.DiffusersImage"])
    with patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("constructed model node")):
        starter = resolve_operation_starter(MODULE_MAP, contracts, {
            "pipelineClass": pipeline, "task": "text_to_image", "executionProfileId": profile,
        })
    loader = next(n for n in starter["nodes"] if n["action"] == "LoadPipeline")
    generate = next(n for n in starter["nodes"] if n["action"] == "Generate")
    expected = {"num_inference_steps": steps, "guidance_scale": guidance, "width": size, "height": size}
    for key, value in expected.items():
        assert generate["params"][key]["value"] == value, key
        assert generate["values"][key] == value, key
    assert loader["params"]["dtype"]["value"] == dtype
    assert loader["values"]["dtype"] == dtype
    assert MODULE_MAP["modules.DiffusersImage"] == original


@pytest.mark.parametrize("task,height", [("inpaint", 1024), ("outpaint", 768)])
def test_chroma_starter_seeds_geometry_for_the_selected_task(contracts, task, height):
    starter = resolve_operation_starter(MODULE_MAP, contracts, {
        "pipelineClass": "ChromaInpaintPipeline",
        "task": task,
        "executionProfileId": "chroma1-hd-inpaint:direct",
    })
    edit = next(node for node in starter["nodes"] if node["action"] == "Inpaint")
    assert (edit["values"]["width"], edit["values"]["height"]) == (1024, height)
    assert (edit["params"]["width"]["value"], edit["params"]["height"]["value"]) == (1024, height)


def test_individually_resolved_lcm_node_uses_same_reviewed_defaults(contracts):
    result = resolve_operation(MODULE_MAP, contracts, {
        "pipelineClass": "LatentConsistencyModelPipeline", "task": "text_to_image",
        "operationId": "diffusion.generate_image",
    })
    assert result["params"]["guidance_scale"]["value"] == 8.5
    assert result["params"]["width"]["value"] == 512


@pytest.mark.parametrize("pipeline,profile,duration,steps,guidance,dtype", [
    ("AudioLDM2Pipeline", "audioldm2-base:direct", 10, 200, 3.5, "float16"),
    ("LongCatAudioDiTPipeline", "longcat-audio-dit-1b:direct", 5, 16, 4, "bfloat16"),
    ("StableAudioPipeline", "stable-audio:direct", 30, 100, 7, "bfloat16"),
    ("AceStepPipeline", "ace-step-audio:direct", 30, 8, 1, "bfloat16"),
])
def test_new_audio_operations_use_reviewed_defaults_and_pass_runtime_preflight(
    contracts, pipeline, profile, duration, steps, guidance, dtype,
):
    from types import SimpleNamespace
    from modules.DiffusersAudio.main import _preflight_audio_invocation

    registry_before = deepcopy(MODULE_MAP["modules.DiffusersAudio"])
    with patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("constructed model node")):
        starter = resolve_operation_starter(MODULE_MAP, contracts, {
            "pipelineClass": pipeline, "task": "text_to_audio", "executionProfileId": profile,
        })
    loader = next(n for n in starter["nodes"] if n["action"] == "LoadPipeline")
    generate = next(n for n in starter["nodes"] if n["action"] == "Generate")
    def effective(node, key):
        field = node["params"][key]
        return field.get("value", field.get("default"))

    assert effective(loader, "dtype") == dtype
    assert effective(generate, "audio_duration") == duration
    values = {key: field.get("value", field.get("default")) for key, field in generate["params"].items()}
    runtime = SimpleNamespace(_modiff_audio_pipeline_class=pipeline, _modiff_audio_mode="text_to_audio")
    invocation = _preflight_audio_invocation(runtime, values)
    assert invocation.duration_seconds == duration
    step_key = "num_inference_steps" if pipeline == "AceStepPipeline" else "stable_audio_steps"
    guidance_key = "guidance_scale" if pipeline == "AceStepPipeline" else "stable_audio_guidance"
    assert effective(generate, step_key) == steps
    assert effective(generate, guidance_key) == guidance
    assert MODULE_MAP["modules.DiffusersAudio"] == registry_before
    individual = resolve_operation(MODULE_MAP, contracts, {
        "pipelineClass": pipeline, "task": "text_to_audio",
        "operationId": generate["operation"]["operationId"],
    })
    for key in ("audio_duration", step_key, guidance_key):
        assert effective(individual, key) == effective(generate, key)


def test_new_audio_defaults_do_not_rewrite_edited_drafts_or_dynamic_callbacks(contracts):
    from modules.DiffusersAudio.main import Generate

    selected = {"pipelineClass": "AudioLDM2Pipeline", "task": "text_to_audio"}
    draft = resolve_operation_starter(MODULE_MAP, contracts, selected)
    generate = next(n for n in draft["nodes"] if n["action"] == "Generate")
    generate["params"]["audio_duration"]["value"] = 8.5
    generate["params"]["stable_audio_steps"]["value"] = 150
    before = deepcopy(draft)
    resolve_operation_starter(MODULE_MAP, contracts, selected)
    assert draft == before
    updates = []
    node = object.__new__(Generate)
    node.set_field_params = lambda field, params: updates.append((field, params))
    node.set_field_value = lambda *args: pytest.fail("Dynamic callback overwrote saved values")
    Generate.update_audio_contract(node, generate["values"], None)
    assert updates
    assert all("value" not in params for field, params in updates if field != "task_type")


def test_creating_another_model_does_not_rewrite_prior_draft(contracts):
    selected = {"pipelineClass": "FluxPipeline", "task": "text_to_image", "executionProfileId": "flux-schnell:direct"}
    draft = resolve_operation_starter(MODULE_MAP, contracts, selected)
    generate = next(n for n in draft["nodes"] if n["action"] == "Generate")
    generate["params"]["guidance_scale"]["value"] = 1.25
    snapshot = deepcopy(draft)
    resolve_operation_starter(MODULE_MAP, contracts, {**selected, "executionProfileId": "flux-krea:direct"})
    assert draft == snapshot


def test_all_public_image_starter_defaults_fit_their_declared_fields(contracts):
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    checked = 0
    for profile in DIFFUSERS_EXECUTION_PROFILES.values():
        if not profile.public or profile.loader_module != "modules.DiffusersImage":
            continue
        for task in profile.modes:
            starter = resolve_operation_starter(MODULE_MAP, contracts, {
                "pipelineClass": profile.pipeline_class, "task": task, "executionProfileId": profile.id,
            })
            for node in starter["nodes"]:
                for key in ("dtype", "width", "height", "num_inference_steps", "guidance_scale"):
                    field = node["params"].get(key)
                    if not field or field.get("hidden") or key not in node["values"]:
                        continue
                    value = node["values"][key]
                    identity = (profile.id, task, node["action"], key, value)
                    if isinstance(value, (int, float)):
                        if "min" in field:
                            assert value >= field["min"], identity
                        if "max" in field:
                            assert value <= field["max"], identity
                    if "options" in field:
                        assert value in field["options"], identity
                    checked += 1
    assert checked > 300


def test_selected_defaults_do_not_copy_unrelated_model_capabilities(contracts):
    class UnrelatedCapability(dict):
        def __deepcopy__(self, memo):
            raise AssertionError("copied unrelated model defaults")

    target = {"defaultDtype": "float32", "recommendedSteps": 4, "recommendedGuidance": 8.5,
              "defaultSize": {"width": 512, "height": 512}}
    definitions = {
        "old": {"profile": {"id": "old"}, "modelType": "LatentConsistencyModelPipeline", "capability": {"recommendedSteps": 1}},
        "other": {"profile": {"id": "other"}, "modelType": "UnrelatedModel", "capability": UnrelatedCapability()},
        "selected": {"profile": {"id": "selected"}, "modelType": "LatentConsistencyModelPipeline", "capability": target},
    }
    with patch("modiff.studio_execution_specs.STUDIO_EXECUTION_SPEC_DEFINITIONS", definitions):
        node = resolve_operation(MODULE_MAP, contracts, {
            "pipelineClass": "LatentConsistencyModelPipeline", "task": "text_to_image",
            "operationId": "diffusion.generate_image",
        })
    assert node["values"]["num_inference_steps"] == 4
    node["values"]["width"] = 640
    assert target["defaultSize"]["width"] == 512


@pytest.mark.parametrize("profile,pipeline,task,guidance", [
    ("flux-krea:direct", "FluxPipeline", "text_to_image", 3.5),
    ("flux-schnell:direct", "FluxPipeline", "text_to_image", 0.0),
    ("flux-dev:direct", "FluxPipeline", "text_to_image", 3.5),
    ("flux-dev:img2img-direct", "FluxImg2ImgPipeline", "edit_image", 3.5),
    ("flux-dev:inpaint-direct", "FluxInpaintPipeline", "inpaint", 3.5),
    ("flux-kontext:direct", "FluxKontextPipeline", "edit_image", 2.5),
    ("flux-kontext:direct", "FluxKontextPipeline", "multi_image_reference_edit", 2.5),
    ("flux-kontext-inpaint:direct", "FluxKontextInpaintPipeline", "inpaint", 3.5),
    ("flux-kontext-inpaint:direct", "FluxKontextInpaintPipeline", "outpaint", 3.5),
])
def test_new_flux_starter_routes_recommendation_to_distilled_guidance(
    contracts, profile, pipeline, task, guidance,
):
    from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS

    starter = resolve_operation_starter(MODULE_MAP, contracts, {
        "pipelineClass": pipeline, "task": task, "executionProfileId": profile,
    })
    node = next(n for n in starter["nodes"] if n["module"] == "modules.DiffusersImage" and n["action"] != "LoadPipeline")
    values = node["values"]
    assert values["guidance_scale"] == 1.0
    assert values["use_guidance_scale_2"] is True
    assert values["guidance_scale_2"] == guidance
    for key in ("guidance_scale", "guidance_scale_2", "use_guidance_scale_2"):
        assert node["params"][key]["value"] == values[key]

    class Pipeline:
        def __call__(self, true_cfg_scale=1.0, guidance_scale=3.5):
            pass

    consumed = {}
    IMAGE_PIPELINE_ADAPTERS[pipeline].apply_generation_parameters(Pipeline(), values, consumed)
    assert consumed["guidance_scale"] == guidance
    assert consumed["true_cfg_scale"] == 1.0


def test_legacy_guidance_invocation_and_omitted_override_are_unchanged():
    from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS

    class Pipeline:
        def __call__(self, true_cfg_scale=1.0, guidance_scale=3.5):
            pass

    adapter = IMAGE_PIPELINE_ADAPTERS["FluxPipeline"]
    for values in ({"guidance_scale": 4.25}, {
        "guidance_scale": 4.25, "guidance_scale_2": 9.0, "use_guidance_scale_2": False,
    }):
        original = deepcopy(values)
        consumed = {}
        adapter.apply_generation_parameters(Pipeline(), values, consumed)
        assert consumed == {"true_cfg_scale": 4.25}
        assert values == original


def test_new_single_operation_enables_distilled_guidance(contracts):
    node = resolve_operation(MODULE_MAP, contracts, {
        "pipelineClass": "FluxPipeline", "task": "text_to_image",
        "operationId": "diffusion.generate_image",
    })
    assert node["values"]["guidance_scale"] == 1.0
    assert node["values"]["guidance_scale_2"] == 0.0
    assert node["values"]["use_guidance_scale_2"] is True


def test_distilled_authoring_default_preserves_pinned_true_cfg_default():
    import ast
    import importlib.util
    from pathlib import Path
    from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS

    root = Path(importlib.util.find_spec("diffusers").origin).parent / "pipelines"
    reviewed = {
        name for name, adapter in IMAGE_PIPELINE_ADAPTERS.items()
        if adapter.secondary_guidance_parameter == "guidance_scale"
    }
    checked = set()
    for path in root.glob("flux/pipeline_flux*.py"):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef) or node.name not in reviewed:
                continue
            call = next(m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "__call__")
            args = call.args.args[-len(call.args.defaults):]
            defaults = {a.arg: d for a, d in zip(args, call.args.defaults)}
            assert ast.literal_eval(defaults["true_cfg_scale"]) == 1.0, node.name
            assert "guidance_scale" in defaults, node.name
            checked.add(node.name)
    assert checked == reviewed


@pytest.mark.parametrize("pipeline,profile,dtype,values", [
    ("CogVideoXPipeline", "cogvideox-2b:direct", "float16",
     {"width": 720, "height": 480, "num_frames": 25, "num_inference_steps": 25, "guidance_scale": 6}),
    ("SanaVideoPipeline", "sana-video-480p:direct", "bfloat16",
     {"width": 832, "height": 480, "num_frames": 81, "num_inference_steps": 50, "guidance_scale": 6}),
    ("WanTI2VPipeline", "wan-22-ti2v-5b:direct", "bfloat16",
     {"width": 1280, "height": 704, "num_frames": 121, "num_inference_steps": 50, "guidance_scale": 5}),
    ("ShapEPipeline", "shap-e:direct", "float16",
     {"frame_size": 256, "num_inference_steps": 64, "guidance_scale": 15}),
])
def test_video_and_three_d_operations_initialize_from_reviewed_defaults(contracts, pipeline, profile, dtype, values):
    task = "text_to_3d" if pipeline == "ShapEPipeline" else "text_to_video"
    before = deepcopy(MODULE_MAP)
    with patch("modiff.NodeBase.NodeBase.__init__", side_effect=AssertionError("constructed model node")):
        starter = resolve_operation_starter(MODULE_MAP, contracts, {
            "pipelineClass": pipeline, "task": task, "executionProfileId": profile,
        })
    loader = next(n for n in starter["nodes"] if n["action"] == "LoadPipeline")
    generate = next(n for n in starter["nodes"] if n["action"] in ("Generate", "Denoise", "GenerateRenderedArtifact"))
    assert loader["params"]["dtype"]["value"] == dtype
    for key, value in values.items():
        assert generate["params"][key]["value"] == value
    individual = resolve_operation(MODULE_MAP, contracts, {
        "pipelineClass": pipeline, "task": task, "operationId": generate["operation"]["operationId"],
    })
    for key, value in values.items():
        assert individual["params"][key]["value"] == value
    generate["params"]["num_inference_steps"]["value"] = 17
    resolve_operation_starter(MODULE_MAP, contracts, {"pipelineClass": pipeline, "task": task})
    assert generate["params"]["num_inference_steps"]["value"] == 17
    assert MODULE_MAP == before


@pytest.mark.parametrize("repository,task", [
    ("black-forest-labs/FLUX.2-klein-4B", "text_to_image"),
    ("Qwen/Qwen-Image", "text_to_image"),
    ("stabilityai/stable-audio-open-1.0", "text_to_audio"),
    ("cvssp/audioldm2", "text_to_audio"),
])
def test_additional_creator_examples_are_attributed_and_do_not_overwrite_authored_prompts(repository, task):
    from modiff.authoring_examples import seed_operation_example

    node = {"operation": {"task": task}, "params": {"prompt": {"type": "string", "value": ""}}}
    seed_operation_example(node, repository)
    field = node["params"]["prompt"]
    assert field["value"]
    assert field["fieldOptions"]["exampleSource"] == f"https://huggingface.co/{repository}"
    assert field["fieldOptions"]["exampleAttribution"] == "Adapted from creator guidance"
    authored = {"operation": {"task": task}, "params": {"prompt": {"type": "string", "value": "My own prompt"}}}
    seed_operation_example(authored, repository)
    assert authored["params"]["prompt"]["value"] == "My own prompt"
