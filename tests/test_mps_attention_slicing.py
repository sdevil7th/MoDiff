"""Opt-in SD 1.5 slicing uses real Diffusers processors on CPU test tensors."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from diffusers.models.attention_processor import Attention, SlicedAttnProcessor

from modiff.attention_observation import HUB_PROCESSOR_BACKENDS, observe_node, sample_pipeline
from modiff.model_artifact_catalog import require_catalog_revision
from modules import MODULE_MAP
from modules.DiffusersImage import main as image
from modules.DiffusersRuntime import main as runtime


OPTION = "mps_slice_4"


def test_explicit_option_belongs_to_recipe_and_requires_metal():
    options = runtime.DiffusersExecutionRecipe.params["attention_backend"]
    assert options["default"] == "auto" and OPTION in options["options"]
    discovered = MODULE_MAP["modules.DiffusersRuntime"]["DiffusersExecutionRecipe"]["params"]["attention_backend"]
    assert discovered["options"] == options["options"]
    assert HUB_PROCESSOR_BACKENDS <= set(options["options"])
    assert OPTION not in runtime.ApplyPipelineRuntimeConfig.params["attention_backend"]["options"]
    assert runtime.build_execution_recipe(device="mps:0", attention_backend=OPTION)["attention_backend"] == OPTION
    for device in ("cpu", "cuda:0", "mps:1"):
        with pytest.raises(ValueError, match="Metal"):
            runtime.build_execution_recipe(device=device, attention_backend=OPTION)
    for device in ("cpu", "mps"):
        caps = runtime.build_runtime_capabilities(
            {"devices": [{"type": device, "device": f"{device}:0"}]},
            torch_module=SimpleNamespace(), package_available=lambda _: False,
        )
        assert caps["attention_backends"][OPTION]["available"] is (device == "mps")
    with pytest.raises(runtime.AttentionProviderUnavailable):
        runtime.require_attention_backend(OPTION, device="mps", model_type="StableDiffusionXLPipeline")


class TinyUNet(torch.nn.Module):
    config = SimpleNamespace(down_block_types=("CrossAttnDownBlock2D",))
    dtype = torch.float16
    device = "mps:0"

    def __init__(self):
        super().__init__()
        self.layer = Attention(query_dim=32, heads=8, dim_head=4).half()

    @property
    def attn_processors(self):
        return {"layer.processor": self.layer.processor}

    def set_attention_slice(self, size):
        self.layer.set_attention_slice(size)

    def set_attn_processor(self, processors):
        self.layer.set_processor(processors.pop("layer.processor"))

    def forward(self, *args):
        return self.layer(torch.ones((1, 4, 32), dtype=self.dtype))


class Pipeline:
    vae_scale_factor = 8
    _modiff_image_pipeline_class = "StableDiffusionPipeline"
    _modiff_image_repo = image.SD15_BASE_REPO
    _modiff_image_mode = "text_to_image"
    _modiff_image_source = "hub"
    _modiff_image_revision = require_catalog_revision(image.SD15_BASE_REPO, model_type="StableDiffusionPipeline")

    def __init__(self):
        self.unet = TinyUNet()
        self._modiff_runtime_config = {"attention": {"requested": OPTION}}

    def __call__(self):
        return self.unet()


@pytest.mark.parametrize("change", [
    {"attention_components": "transformer"}, {"device_map": "balanced"},
    {"offload_mode": "model_cpu"}, {"regional_compile": True}, {"layerwise_casting": True},
    {"channels_last": True}, {"dtype": "float32"},
])
def test_incompatible_recipe_stops_before_weight_load(monkeypatch, change):
    node = image.LoadPipeline("metal-incompatible")
    monkeypatch.setattr(image, "load_cached_image_component", lambda *a, **kw: pytest.fail("loaded weights"))
    recipe = runtime.build_execution_recipe(
        device="mps:0", attention_backend=OPTION, **{k: v for k, v in change.items() if k != "dtype"}
    )
    with pytest.raises(ValueError, match="Metal"):
        node.execute(
            pipeline_class="StableDiffusionPipeline", mode="text_to_image", dtype=change.get("dtype", "float16"),
            model_id={"source": "hub", "value": image.SD15_BASE_REPO}, revision=Pipeline._modiff_image_revision,
            execution_recipe=recipe,
        )


def test_scoped_pipeline_not_overwritten_by_second_control():
    with pytest.raises(ValueError, match="connected execution recipe"):
        runtime.ApplyPipelineRuntimeConfig("override").execute(pipeline=Pipeline())


@pytest.mark.parametrize("observed", [True, False])
@pytest.mark.parametrize(("provider", "size"), [
    ("metal_flash_hub", (512, 512)), ("metal_flash_hub", (512, 384)),
    ("metal_flash_hub", (384, 512)), ("aiter_flash_hub", (512, 512)),
])
def test_hub_selection_requires_real_adapter_confirmation(monkeypatch, provider, observed, size):
    from modiff import hub_attention

    pipe, task = Pipeline(), {"task_id": "adapter"}
    pipe.unet.device = "cuda:0" if provider == "aiter_flash_hub" else "mps:0"
    pipe._modiff_runtime_config["attention"]["requested"] = provider

    @contextmanager
    def fake_adapter(unet, selection):
        assert selection == provider and unet is pipe.unet
        state = {"firstForwardObserved": False}
        yield state
        state["firstForwardObserved"] = observed

    monkeypatch.setattr(hub_attention, "hub_attention", fake_adapter)
    with observe_node(task, "hub", SimpleNamespace(), "modules.DiffusersImage"):
        with image.bounded_mps_unet_attention(pipe, pipe.unet.device, *size):
            sample_pipeline(pipe)
    if observed:
        assert task["attentionObservations"][0]["providers"] == [provider]
    else:
        assert "attentionObservations" not in task


def test_sampling_without_the_attention_layer_is_not_reported():
    pipe, task = Pipeline(), {"task_id": "no-attention"}
    pipe.unet.forward = lambda: torch.ones(1)
    with observe_node(task, "noop", SimpleNamespace(), "modules.DiffusersImage"):
        with image.bounded_mps_unet_attention(pipe, pipe.unet.device, 512, 512):
            sample_pipeline(pipe)
    assert "attentionObservations" not in task
    assert not pipe.unet._forward_pre_hooks and not pipe.unet._forward_hooks and not pipe.unet.layer._forward_hooks


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("size", [(512, 512), (384, 512)])
def test_explicit_slices_restored_and_observed_only_after_successful_forward(failure, size):
    pipe, task, node = Pipeline(), {"task_id": "fresh"}, SimpleNamespace()
    original = pipe.unet.layer.processor
    with observe_node(task, "sample", node, "modules.DiffusersImage"):
        try:
            with image.bounded_mps_unet_attention(pipe, "mps:0", *size):
                assert type(pipe.unet.layer.processor) is SlicedAttnProcessor
                assert pipe.unet.layer.processor.slice_size == 4
                assert pipe.unet.layer.upcast_attention
                if failure:
                    raise InterruptedError()
                assert torch.isfinite(sample_pipeline(pipe)).all()
        except InterruptedError:
            assert failure
    assert pipe.unet.layer.processor is original
    assert not pipe.unet.layer.upcast_attention and not pipe.unet._forward_hooks
    if failure:
        assert "attentionObservations" not in task
    else:
        assert task["attentionObservations"] == [dict(
            nodeId="sample", component="unet", stage="denoiser", requested=OPTION,
            providers=[OPTION], status="observed", coverage="first_forward",
        )]
    pipe._modiff_runtime_config["attention"]["requested"] = "auto"
    with image.bounded_mps_unet_attention(pipe, "mps:0", *size):
        assert pipe.unet.layer.processor is original


@pytest.mark.parametrize("size", [(512, 384), (384, 512)])
def test_metal_shapes_do_not_expand_aiter_support(size):
    pipe = Pipeline()
    pipe.unet.device = "cuda:0"
    pipe._modiff_runtime_config["attention"]["requested"] = "aiter_flash_hub"
    with pytest.raises(ValueError, match="512 × 512") as exc:
        with image.bounded_mps_unet_attention(pipe, "cuda:0", *size):
            pytest.fail("An unreviewed AITER size reached sampling")
    assert "384" not in str(exc.value)


def test_four_head_landscape_refused_even_when_portrait_has_same_token_count():
    pipe = Pipeline()
    with pytest.raises(ValueError, match="384 × 512") as exc:
        with image.bounded_mps_unet_attention(pipe, "mps", 512, 384):
            pytest.fail("Distorted four-head landscape mode reached sampling")
    assert "512 × 384" not in str(exc.value)


@pytest.mark.parametrize("provider", [OPTION, "metal_flash_hub"])
@pytest.mark.parametrize("size", [(384, 384), (448, 512), (512, 768)])
def test_unreviewed_metal_size_refuses_before_sampling(provider, size):
    pipe = Pipeline()
    pipe._modiff_runtime_config["attention"]["requested"] = provider
    with pytest.raises(ValueError, match="384 × 512"):
        with image.bounded_mps_unet_attention(pipe, "mps", *size):
            pytest.fail("An unreviewed size reached sampling")


@pytest.mark.parametrize("incompatible", [
    "cpu", "wide", "1024", "float32", "mixed", "processor", "revision", "lora", "wrong_slice",
])
def test_explicit_choice_cannot_silently_run_another_route(incompatible):
    pipe = Pipeline()
    if incompatible == "processor":
        pipe.unet.layer.set_processor(object())
    if incompatible == "revision":
        pipe._modiff_image_revision = "0" * 40
    if incompatible == "lora":
        pipe._modiff_adapter_scales = {"active": 0.6}
    if incompatible == "float32":
        pipe.unet.dtype = torch.float32
    if incompatible == "mixed":
        pipe.unet.device = "cpu"
    if incompatible == "wrong_slice":
        pipe.unet.set_attention_slice = Mock()
    original = pipe.unet.layer.processor
    width = {"wide": 768, "1024": 1024}.get(incompatible, 512)
    with pytest.raises(ValueError, match="Metal"):
        with image.bounded_mps_unet_attention(
            pipe, "cpu" if incompatible == "cpu" else "mps", width, 1024 if width == 1024 else 512,
        ):
            pytest.fail("An invalid explicit selection reached sampling")
    assert pipe.unet.layer.processor is original and not pipe.unet.layer.upcast_attention
