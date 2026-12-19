"""CPU-only H3 Image stage parity using random tiny official components.

The bundle is issued in-process. This checks real stage dispatch, shared state,
sampling and pixels, without qualifying trained weights, loading, or hardware.
"""

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from modiff.h3_image_studio_specs import PIPELINE, REPOSITORY
from optional_provider_fixtures import h3_api_runtime


@pytest.fixture
def tiny_components(tmp_path, monkeypatch):
    h3_api_runtime(image=True)
    from diffusers import (
        AutoencoderKLMiniMaxH3Image,
        ComponentsManager,
        MiniMaxH3ImageTransformer2DModel,
        MiniMaxH3Scheduler,
    )
    from transformers import (
        Qwen2TokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    from modiff.config import CONFIG
    from modules.ModularDiffusers import workflow_blocks
    from modules.ModularDiffusers.route_state import bind_loader_outputs, issue_pipeline_instance_token

    for key in ("work_dir", "data", "images", "videos", "audio", "models", "upscalers", "temp"):
        monkeypatch.setitem(CONFIG.paths, key, str(tmp_path / key))
    manager = ComponentsManager()
    monkeypatch.setattr(workflow_blocks, "components", manager)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: pytest.fail("No download allowed"))

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(71)
            symbols = ["<|endoftext|>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
            tokenizer = Qwen2TokenizerFast(vocab={char: i for i, char in enumerate(symbols + list("Picture12:oaĠ"))})
            processor = Qwen3VLProcessor(
                tokenizer=tokenizer,
                image_processor=Qwen2VLImageProcessor(patch_size=8, temporal_patch_size=1, do_resize=False),
                video_processor=Qwen3VLVideoProcessor(),
            )
            # Layer 50 must be an intermediate state, not the post-norm output.
            encoder = Qwen3VLForConditionalGeneration(
                Qwen3VLConfig(
                    text_config={
                        "vocab_size": 32,
                        "hidden_size": 8,
                        "intermediate_size": 16,
                        "num_hidden_layers": 51,
                        "num_attention_heads": 1,
                        "num_key_value_heads": 1,
                        "head_dim": 8,
                        "use_cache": False,
                        "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2]},
                    },
                    vision_config={
                        "depth": 1,
                        "hidden_size": 8,
                        "intermediate_size": 16,
                        "num_heads": 1,
                        "out_hidden_size": 8,
                        "patch_size": 8,
                        "spatial_merge_size": 2,
                        "temporal_patch_size": 1,
                        "deepstack_visual_indexes": [],
                    },
                    image_token_id=1,
                    video_token_id=2,
                    vision_start_token_id=3,
                    vision_end_token_id=4,
                )
            ).eval()
            vae = AutoencoderKLMiniMaxH3Image(
                latent_channels=2,
                block_out_channels=(4,) * 6,
                layers_per_block=1,
                norm_num_groups=1,
                decoder_num_layers=1,
                decoder_num_attention_heads=1,
                decoder_attention_head_dim=16,
                latents_mean=(0.0, 0.0),
                latents_std=(1.0, 1.0),
            ).eval()
            transformer = MiniMaxH3ImageTransformer2DModel(
                num_attention_heads=1,
                attention_head_dim=16,
                hidden_size=16,
                num_layers=1,
                num_refiner_layers=1,
                ffn_dim=32,
                in_channels=2,
                text_dim=8,
                freq_dim=8,
                time_embed_hidden_dim=16,
                time_embed_dim=8,
                rope_freq_dim=2,
            ).eval()
            parts = dict(
                tokenizer=tokenizer,
                processor=processor,
                text_encoder=encoder,
                transformer=transformer,
                vae=vae,
                scheduler=MiniMaxH3Scheduler(),
            )
            index = json.loads(
                (Path(__file__).parent / "fixtures/minimax_h3_image_modular_index.v1.json").read_bytes()
            )
            # Bound both resize policies to a tiny canvas even on the edit path.
            sizes = {f"{kind}_{key}_short_edge": 32 for kind in ("reference", "vision") for key in ("min", "max")}
            identity = dict(
                model_type=PIPELINE,
                repo_id=REPOSITORY,
                repo_source="hub",
                revision="492fd8c4eca666f1085f57e30738c1e0d86b3439",
            )
            token = issue_pipeline_instance_token(**identity, model_index={**index, **sizes})
            bundle = {
                **identity,
                **{
                    name: {"model_id": manager.add(name, value, collection="tiny-h3")} for name, value in parts.items()
                },
            }
            bind_loader_outputs({"pipeline_components": bundle}, token)
            yield bundle, parts, sizes, index["sample_sigmas"]
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("count", [0, 1, 2], ids=["text", "edit", "multi-reference"])
def test_h3_image_split_stages_match_the_official_pipeline(tiny_components, count):
    from diffusers import MiniMaxH3ImageModularPipeline, MiniMaxH3Scheduler
    from modules.ModularDiffusers.workflow_blocks import (
        WorkflowDecodeImage,
        WorkflowImageDenoise,
        WorkflowImageEncode,
        WorkflowPrepareImages,
        WorkflowTextEncode,
    )

    bundle, parts, sizes, sigmas = tiny_components
    images = [Image.new("RGB", (32, 32), c) for c in ["red", "blue"][:count]]
    prompt, seed = "a cat", 11426
    args = {"width": 37, "height": 32, "min_generation_area": 1024}
    common = dict(
        pipeline_components=bundle,
        pipeline_class=PIPELINE,
        workflow_id="image_conditioned" if images else "text2image",
    )
    prior = {}
    if images:
        prepared = WorkflowPrepareImages("prepare")(**common, block_path="before_encode", image=images)
        prior["state_in"] = prepared["state_out"]
    state = WorkflowTextEncode("text")(**common, block_path="text_encoder", prompt=prompt, **prior)["state_out"]
    if images:
        state = WorkflowImageEncode("encode")(**common, block_path="vae_encoder", state_in=state, seed=seed)[
            "state_out"
        ]
    heads = []
    for i, head in enumerate(parts["transformer"].pdd_proj_out):
        head.register_forward_hook(lambda _module, _args, _output, index=i: heads.append(index))
    sampled = WorkflowImageDenoise("denoise")(**common, block_path="denoise", state_in=state, seed=seed, **args)
    decoded = WorkflowDecodeImage("decode")(**common, block_path="decode", state_in=sampled["state_out"])
    assert heads == list(range(6))
    # 0.43 uses the distilled schedule verbatim, allowing float32 round trips.
    # Detect any later scheduler default shifting an already-finished grid.
    torch.testing.assert_close(parts["scheduler"].sigmas, torch.tensor(sigmas), rtol=0, atol=1e-7)
    (actual,) = decoded["images"]
    assert actual.size == (37, 32) and actual.mode == "RGB"
    assert len(set(actual.tobytes())) > 1

    upstream = MiniMaxH3ImageModularPipeline()
    upstream.update_components(**{**parts, "scheduler": MiniMaxH3Scheduler()}, **sizes, sample_sigmas=sigmas)
    result = upstream(
        prompt=prompt,
        generator=torch.Generator().manual_seed(seed),
        output_type="pil",
        **args,
        **({"image": images} if images else {}),
    )
    (expected,) = result.get("images")
    assert expected.tobytes() == actual.tobytes()
