"""Private image authoring and opt-in execution on small randomly initialized components."""
import json
from pathlib import Path

import pytest
from PIL import Image

from modules.DiffusersImage.main import (
    IMAGE_PIPELINE_ADAPTERS, IMAGE_PIPELINE_CLASSES, Edit, Generate, LoadPipeline,
    preflight_image_action, image_action_params, _check_packed_attention,
    image_loader_field_params, image_pipeline_contract, prepare_reference_images, resolve_image_model_selection,
)
from modiff.model_artifact_catalog import require_catalog_revision
from modules.DiffusersImage.captions import caption_guide, scene_with_regions


PIPELINE = "Ideogram46Pipeline"
REPO = "ideogram-ai/Ideogram-4.6-dev"
PROFILE = "ideogram-46-dev:direct"
ADAPTER = IMAGE_PIPELINE_ADAPTERS[PIPELINE]


def test_caption_coordinates_keep_existing_content_and_reference_order():
    region = dict(id="boat", description="Red boat", targetBox=[0.1, 0.6, 0.36, 0.85])
    boxes = dict(schemaVersion=1, coordinateSpace="normalized_xyxy", regions=[region])
    prompt = '{"compositional_deconstruction":{"background":"Dawn","elements":[{"type":"text","text":"LAKE","desc":"Blue"}]}}'
    for text in ("Dawn", prompt):
        scene = json.loads(scene_with_regions(text, boxes))["compositional_deconstruction"]
        assert scene["background"] == "Dawn"
        assert len(scene["elements"]) == (2 if text == prompt else 1)
        assert scene["elements"][-1] == dict(type="obj", bbox=[600, 100, 850, 360], desc="Red boat")
    applied = {}
    scene_with_regions(prompt, boxes, applied=applied)
    assert list(applied) == ["layout_sha256"] and len(applied["layout_sha256"]) == 64
    changed = {}
    scene_with_regions(prompt, dict(boxes, regions=[dict(region, description="Blue boat")]), applied=changed)
    assert changed != applied and "boat" not in str(applied)
    assert scene_with_regions(prompt, None) == prompt
    for text in ("{}", '{"compositional_deconstruction":{"elements":1}}', "{", ""):
        with pytest.raises(ValueError):
            scene_with_regions(text, boxes)
    for item in [dict(region, source=dict(referenceIndex=1, box=region["targetBox"])),
                 dict(region, targetBox=[0, 0, 0.0001, 1])]:
        with pytest.raises(ValueError):
            scene_with_regions("Dawn", dict(boxes, regions=[item]))
    for mode in ("edit_image", "multi_image_reference_edit"):
        changes = caption_guide(mode)["fields"][0]["fields"][1]["fields"][0]["choices"]
        assert ("object_remove" in changes) == (mode == "edit_image")
        assert "text_reference:text_modify" in changes


def test_native_image_canvas_limits_and_edit_controls(monkeypatch):
    monkeypatch.setattr("modules.DiffusersImage.main.validate_image_action", lambda *_: ADAPTER)
    for mode in ADAPTER.modes:
        contract = image_pipeline_contract(ADAPTER, mode)
        assert contract["maxOutputPixels"] == 4096**2
        assert contract["fieldParams"]["width"]["max"] == 8192
        for key in ("edit_size", "snapback"):
            assert (key in contract["fieldParams"]) == (mode != "text_to_image")
    for width, height in ((3840, 2160), (4096, 4096), (8192, 2048)):
        _, values = preflight_image_action(object(), "Generate", dict(prompt="Dusk", width=width, height=height))
        assert (values["width"], values["height"]) == (width, height)
    for width, height in ((4096, 4112), (8192, 256), (2048, 513)):
        with pytest.raises(ValueError):
            preflight_image_action(object(), "Generate", dict(prompt="Dusk", width=width, height=height))


def test_edit_preservation_and_matching_non_aligned_first_reference(monkeypatch):
    monkeypatch.setattr("modules.DiffusersImage.main.validate_image_action", lambda *_: ADAPTER)
    class Sampler:
        def __call__(self, width=None, height=None, snapback=True):
            pass
    pipeline = Sampler()
    refs = [Image.new("RGB", (323, 259)), Image.new("RGB", (256, 256))]
    inputs = dict(prompt="Recolour", image=refs, width=512, height=512)
    for size in ("Custom", "Match first image"):
        _, values = preflight_image_action(pipeline, "Edit", dict(inputs, edit_size=size, snapback=False))
        call = {}
        ADAPTER.apply_generation_parameters(pipeline, values, call)
        assert call["snapback"] is False
        assert ("width" in call, "height" in call) == (size == "Custom",) * 2
    _, matched = preflight_image_action(pipeline, "Edit", dict(inputs, width=53, edit_size="Match first image"))
    assert (matched["width"], matched["height"]) == refs[0].size
    for change in (dict(edit_size="bad"), dict(snapback="False"), dict(image=Image.new("RGB", (230, 260)))):
        with pytest.raises(ValueError):
            preflight_image_action(pipeline, "Edit", {**inputs, **change})


def test_inherited_controls_do_not_change_other_image_contracts():
    params = {"layout_conditioning": {}, "snapback": {}, "edit_size": {}, "prompt": {}}
    for action in ("Generate", "Edit", "Inpaint", "ControlGenerate", "ControlEdit", "ControlInpaint"):
        assert image_action_params(params, "StableDiffusionXLPipeline", action) == {"prompt": {}}
    assert set(image_action_params(params, PIPELINE, "Generate")) == {"layout_conditioning", "prompt"}
    assert set(image_action_params(params, PIPELINE, "Edit")) == {"edit_size", "snapback", "prompt"}
    assert len(params) == 4
    for pipeline, action in (("StableDiffusionXLPipeline", "Edit"), (PIPELINE, "Inpaint")):
        assert not any(k.startswith("restoration_") for k in image_action_params(Edit.params, pipeline, action))


def test_restoration_validates_active_controls_and_preserves_disabled_fallbacks(monkeypatch):
    monkeypatch.setattr("modules.DiffusersImage.main.validate_image_action", lambda *_: ADAPTER)
    source = Image.new("RGB", (256, 256))
    mask = Image.new("L", source.size)
    inputs = dict(image=source, prompt="Edit", edit_size="Match first image", restoration_advanced=True)
    def check(**opts):
        return preflight_image_action(object(), "Edit", {**inputs, **opts})[1]

    for opts in (dict(restoration_threshold=-1), dict(restoration_blur=65), dict(restoration_feather=float("inf")),
                 dict(restoration_shading=1), dict(restoration_advanced="False"), dict(restoration_mask=[mask]),
                 dict(edit_size="Custom", width=512, height=512)):
        with pytest.raises(ValueError):
            check(**opts)
    assert check(snapback=False, restoration_threshold=-1)["snapback"] is False
    inactive = check(restoration_advanced=False, restoration_mask=mask, restoration_feather=-3)
    assert inactive["restoration_feather"] == 60 and inactive["restoration_mask"] is mask
    tuned = check(restoration_threshold=0, restoration_shading=False)
    assert tuned["restoration_threshold"] == 0 and tuned["restoration_shading"] is False

    from modules.DiffusersImage.call_inputs import restoration_inputs
    from modiff.execution_input_provenance import capture_generation_inputs, bind_generation_input_origins

    disabled = restoration_inputs(check(snapback=False, restoration_mask=mask))
    assert disabled == {"edit_size": "Match first image", "snapback": False}
    assert restoration_inputs(tuned)["restoration_threshold"] == 0
    values = restoration_inputs(inactive)
    assert values["restoration_feather"] == 60 and values["restoration_advanced"] is False
    assert "restoration_mask" not in values
    mask.putpixel((1, 2), 255)
    assert restoration_inputs(inactive)["restoration_mask_sha256"] != values["restoration_mask_sha256"]
    node = {"module": "modules.DiffusersImage", "action": "Edit",
            "params": {"restoration_mask": {"sourceId": "source", "sourceKey": "edit_mask"}}}
    receipt = capture_generation_inputs("edit", node, values)
    bound = bind_generation_input_origins("edit", node, receipt,
                                          source_fields={"restoration_mask_sha256": "restoration_mask"})
    assert bound["fields"]["restoration_mask_sha256"]["sourcePortId"] == "edit_mask"
    assert set(bound["fields"]) == set(values)


def test_packed_rocm_checks_masked_attention_without_allocating_full_canvas():
    from types import SimpleNamespace as NS

    config = NS(num_attention_heads=18, attention_head_dim=256)
    pipeline = NS(transformer=NS(config=config, dtype="bf16"), vae_scale_factor=8,
                  patch_size=2, reference_patch_size=4)
    values = dict(prompt="An alpine lake", width=3840, height=2160)
    sizes = []
    sdp = NS(SDPAParams=lambda *args: args, can_use_efficient_attention=lambda p: False,
             can_use_flash_attention=lambda p: False)
    torch = NS(version=NS(hip="7"), cuda=NS(mem_get_info=lambda device: (98 * 2**30,)),
               empty=lambda shape, **kw: sizes.append(shape), bool=bool, backends=NS(cuda=sdp))
    _check_packed_attention(pipeline, values, "cpu", torch)
    _check_packed_attention(pipeline, dict(values, width=1024, height=1024), "cuda:0", torch)
    assert not sizes
    with pytest.raises(ValueError, match="Masked attention"):
        _check_packed_attention(pipeline, values, "cuda:0", torch)
    assert sizes == [(1, 1, 128, 256), (1, 1, 128, 128)]
    sdp.can_use_efficient_attention = lambda p: True
    _check_packed_attention(pipeline, dict(values, image=Image.new("RGB", (512, 512))), "cuda:0", torch)


def test_stable_runtime_does_not_offer_or_load_a_development_pipeline(monkeypatch):
    monkeypatch.delenv("MODIFF_DIFFUSERS_EVALUATION_PROFILE", raising=False)
    monkeypatch.delenv("MODIFF_DIFFUSERS_EVALUATION_WHEEL", raising=False)
    assert PIPELINE not in IMAGE_PIPELINE_CLASSES
    with pytest.raises(ValueError, match="reviewed Diffusers evaluation runtime"):
        LoadPipeline("ideogram-loader").execute(pipeline_class=PIPELINE)


@pytest.mark.parametrize("selection", [
    "Qwen/Qwen-Image-2.1",
    "other/repository",
    {"source": "local", "value": "./model"},
])
def test_private_profile_rejects_substitute_checkpoints(selection):
    with pytest.raises(ValueError, match="reviewed Hub checkpoint"):
        resolve_image_model_selection(ADAPTER, selection)


def test_reference_order_control_contract_and_exact_download():
    first, second = Image.new("RGB", (256, 256)), Image.new("RGB", (320, 256))
    assert prepare_reference_images(first, ADAPTER) == [[first]]
    assert prepare_reference_images([first, second], ADAPTER) == [[first, second]]
    loader = image_loader_field_params(ADAPTER)
    assert loader["pipeline_class"]["options"] == [PIPELINE]
    assert loader["model_id"]["fieldOptions"]["sources"] == ["hub"]
    assert loader["quantization_mode"]["options"] == ["none"]
    for field in ("prequantized_transformer", "control_components", "image_prompt_adapter"):
        assert loader[field]["hidden"] is True
    for mode in ADAPTER.modes:
        fields = image_pipeline_contract(ADAPTER, mode)["fieldParams"]
        assert fields["num_inference_steps"]["default"] == 12
        assert all(fields[key]["hidden"] for key in ("strength", "negative_prompt", "guidance_scale"))
    catalog = json.loads((Path(__file__).resolve().parents[1] / "data/model-artifact-catalog.json").read_text())
    entry, = [item for item in catalog["downloadInventories"] if item["repo"] == REPO]
    assert require_catalog_revision(REPO) == entry["revision"] == "3293483fef40536b15b2edbb9696ecb870432493"
    assert entry["gated"] is True
    assert sum(file["byteSize"] for file in entry["files"]) == 35032708689
    assert not any(file["path"].startswith(("assets/", "magic_prompt_lora/")) for file in entry["files"])


@pytest.mark.parametrize(("name", "mode", "action"), [
    ("letterpress-at-dawn", "text_to_image", "Generate"),
    ("porcelain-in-cobalt", "edit_image", "Edit"),
    ("two-references-one-still-life", "multi_image_reference_edit", "Edit"),
    ("first-light-on-the-lake-4k", "text_to_image", "Generate"),
    ("golden-hull-4k", "edit_image", "Edit"),
])
def test_shipped_recipe_wires_the_pinned_loader_sources_and_preview(name, mode, action):
    directory = Path(__file__).resolve().parents[1] / "examples/image/ideogram-4.6"
    graph = json.loads((directory / f"{name}.workflow.json").read_bytes())
    nodes = {node["data"]["action"]: node for node in graph["nodes"]}
    stage = nodes["BlockV2"]["data"]["blockInstanceV2"]
    loader, = stage["effectiveGraph"]["nodes"]
    assert loader["data"]["action"] == "LoadPipeline"
    params = loader["data"]["params"]
    assert params["pipeline_class"]["value"] == PIPELINE
    assert params["model_id"]["value"] == {"source": "hub", "value": REPO}
    assert params["revision"]["value"] == require_catalog_revision(REPO)
    assert params["mode"]["value"] == mode
    assert params["device"].get("value") is None
    generator = nodes[action]
    assert generator["data"]["params"]["num_inference_steps"]["value"] == 12
    assert generator["data"]["params"]["prompt"]["value"].strip()
    if name.endswith("-4k"):
        fields = generator["data"]["params"]
        assert (fields["width"]["value"], fields["height"]["value"]) == (3840, 2160)
        assert fields["prompt"]["fieldOptions"]["captionGuide"] == caption_guide(mode)
        if action == "Edit":
            assert fields["snapback"]["value"] and fields["edit_size"]["value"] == "Match first image"
    edges = {(e["source"], e["sourceHandle"], e["target"], e["targetHandle"]) for e in graph["edges"]}
    expected = {
        (nodes["BlockV2"]["id"], loader["nodeId"] + ":pipeline", generator["id"], "pipeline"),
        (generator["id"], "images", nodes["Preview"]["id"], "image"),
    }
    if action == "Edit":
        source = nodes["Load"]
        assert source["data"]["params"]["file"].get("value") is None
        expected.add((source["id"], "image", generator["id"], "image"))
    assert edges == expected


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "mps"])
def test_real_evaluation_pipeline_generates_and_edits_ordered_references(tmp_path, monkeypatch, device):
    from modiff.diffusers_evaluation_runtime import selected_diffusers_evaluation_authoring_profile_ids
    if PROFILE not in selected_diffusers_evaluation_authoring_profile_ids():
        pytest.skip("requires the explicitly selected, verified Ideogram evaluation wheel")
    import numpy as np
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires an available CUDA or ROCm accelerator")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires an available Apple Metal accelerator")
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Ideogram46Pipeline, Ideogram46Transformer2DModel
    from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import QWEN3_VL_ACTIVATION_LAYERS
    from transformers import Qwen2Tokenizer, Qwen3VLConfig, Qwen3VLModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        transformer = Ideogram46Transformer2DModel(
            in_channels=16, ref_in_channels=64, num_layers=1, attention_head_dim=8,
            num_attention_heads=4, intermediate_size=32, adaln_dim=16,
            llm_features_dim=len(QWEN3_VL_ACTIVATION_LAYERS) * 8, mrope_section=(2, 1, 1),
        )
        vae = AutoencoderKLFlux2(
            down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(8,) * 4, layers_per_block=1, latent_channels=4, norm_num_groups=1,
            patch_size=(2, 2), use_quant_conv=False, use_post_quant_conv=False,
        )
        encoder = Qwen3VLModel(Qwen3VLConfig(
            text_config=dict(hidden_size=8, num_hidden_layers=max(QWEN3_VL_ACTIVATION_LAYERS) + 1,
                             num_attention_heads=4, num_key_value_heads=2, intermediate_size=16,
                             head_dim=8, vocab_size=151936, max_position_embeddings=512),
            vision_config=dict(hidden_size=8, depth=2, num_heads=2, intermediate_size=16,
                               out_hidden_size=8, patch_size=14),
        ))
        pipeline = Ideogram46Pipeline(transformer=transformer, vae=vae, text_encoder=encoder,
            tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1, "b": 2}, merges=[]),
            scheduler=FlowMatchEulerDiscreteScheduler())
    pipeline.save_pretrained(tmp_path, safe_serialization=True)
    revision = require_catalog_revision(REPO)

    def fixture_snapshot(repository, selected_revision):
        assert (repository, selected_revision) == (REPO, revision)
        return str(tmp_path)

    # Replace only the managed cache location. The ordinary loader must
    # deserialize the fixture and bind the mode before the task can sample.
    monkeypatch.setattr("utils.huggingface.exact_cached_snapshot_path", fixture_snapshot)
    inputs = dict(prompt="ab", width=256, height=256, seed=47, num_inference_steps=1)
    refs = [Image.new("RGB", (256, 256), color) for color in ("navy", "gold")]
    results = []
    for mode, node, sources in (
        ("text_to_image", Generate, {}), ("edit_image", Edit, {"image": refs[0]}),
        ("multi_image_reference_edit", Edit, {"image": refs}),
    ):
        loaded = LoadPipeline("ideogram-fixture").execute(
            pipeline_class=PIPELINE, model_id=REPO, revision=revision, mode=mode, device=device,
            dtype="float32", auto_offload=False, offload_mode="none",
        )["pipeline"]
        output = node("ideogram-test").execute(pipeline=loaded, **inputs, **sources)["images"][0]
        assert output.size == (256, 256)
        assert np.asarray(output).std() > 0
        results.append(output.tobytes())
        if mode == "edit_image":
            original = Image.new("RGB", (289, 261), "turquoise")
            for restore in (True, False):
                edited = node("edit-size").execute(
                    pipeline=loaded, image=original, edit_size="Match first image", snapback=restore, **inputs,
                )
                assert edited["images"][0].size == (289, 261)
                assert (edited["width_out"], edited["height_out"]) == (289, 261)
        if mode != "text_to_image":
            # Restore every unchanged pixel except the white half of the
            # mask. Compare against a decode without any restoration.
            mask = Image.new("L", refs[0].size)
            mask.paste(255, (0, 0, 128, 256))
            raw = node("raw").execute(pipeline=loaded, **inputs, **sources, snapback=False)["images"][0]
            tuned = node("masked").execute(
                pipeline=loaded, **inputs, **sources, snapback=True, restoration_mask=mask,
                restoration_advanced=True, restoration_threshold=255, restoration_blur=0,
                restoration_feather=0, restoration_shading=False,
            )["images"][0]
            assert np.array_equal(np.asarray(tuned)[:, :128], np.asarray(raw)[:, :128])
            assert np.array_equal(np.asarray(tuned)[:, 128:], np.asarray(refs[0])[:, 128:])
            assert not np.array_equal(np.asarray(tuned), np.asarray(raw))
        if mode == "text_to_image":
            guided = node("scene").execute(pipeline=loaded, **inputs, layout_conditioning={
                "schemaVersion": 1, "coordinateSpace": "normalized_xyxy",
                "regions": [{"id": "r", "description": "boat", "targetBox": [.25, .5, .5, .75]}],
            })
            assert guided["images"][0].size == (256, 256)
            assert guided["images"][0].tobytes() != results[0]
    assert len(set(results)) == 3
