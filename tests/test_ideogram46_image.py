"""Private image authoring and opt-in execution on small randomly initialized components."""
import json
from pathlib import Path

import pytest
from PIL import Image

from modules.DiffusersImage.main import (
    IMAGE_PIPELINE_ADAPTERS, IMAGE_PIPELINE_CLASSES, Edit, Generate, LoadPipeline,
    image_loader_field_params, image_pipeline_contract, prepare_reference_images, resolve_image_model_selection,
)
from modiff.model_artifact_catalog import require_catalog_revision


PIPELINE = "Ideogram46Pipeline"
REPO = "ideogram-ai/Ideogram-4.6-dev"
PROFILE = "ideogram-46-dev:direct"
ADAPTER = IMAGE_PIPELINE_ADAPTERS[PIPELINE]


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
    assert len(set(results)) == 3
