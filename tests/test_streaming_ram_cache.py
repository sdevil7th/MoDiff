"""Automatic, bounded RAM backing for a subset of streamed denoiser weights."""

from collections import Counter

import pytest
import torch
from accelerate.utils.offload import OffloadedWeightsLoader
from diffusers import Flux2Transformer2DModel, QwenImageTransformer2DModel

from modiff import safetensors_streaming as stream


@pytest.mark.parametrize("cls", [Flux2Transformer2DModel, QwenImageTransformer2DModel])
@pytest.mark.usefixtures("portable_cpu_bfloat16_math")
def test_real_transformer_reuses_ram_tensors_and_reads_only_remaining_weights(tmp_path, cls, monkeypatch):
    snapshot = tmp_path / "models--fixture--image" / "snapshots" / ("1" * 40)
    flux = cls is Flux2Transformer2DModel
    config = (
        dict(in_channels=8, out_channels=8, num_single_layers=1, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False)
        if flux else dict(axes_dims_rope=(4, 6, 6))
    )
    reference = cls(num_layers=2, attention_head_dim=16, num_attention_heads=2,
                    joint_attention_dim=32, **config).to(dtype=torch.bfloat16).eval()
    reference.save_pretrained(snapshot / "transformer", max_shard_size="10KB")
    total = sum(p.nbytes for p in reference.parameters())
    model = stream.load_streamed_component(
        snapshot, "transformer", cls, "diffusers", torch.bfloat16, "cpu", cpu_cache_bytes=total // 3,
    )
    observed = model._modiff_stream_placement
    assert 0 < observed["ramBytes"] <= total // 3
    assert observed["ramBytes"] + observed["diskBytes"] == total
    assert observed["ramTensorCount"] + observed["diskTensorCount"] == len(reference.state_dict())
    calls = Counter()
    original = OffloadedWeightsLoader.__getitem__

    def count(self, key):
        assert (key in self.state_dict) != (key in self.index)
        calls["ram" if key in self.state_dict else "disk"] += 1
        return original(self, key)

    monkeypatch.setattr(OffloadedWeightsLoader, "__getitem__", count)
    generator = torch.Generator().manual_seed(345)
    fields = dict(img_ids=torch.zeros((4, 4)), txt_ids=torch.zeros((3, 4))) if flux else dict(img_shapes=[[(1, 2, 2)]])
    args = dict(
        hidden_states=torch.randn((1, 4, 8 if flux else 64), generator=generator, dtype=torch.bfloat16),
        encoder_hidden_states=torch.randn((1, 3, 32), generator=generator, dtype=torch.bfloat16),
        timestep=torch.tensor([0.5], dtype=torch.bfloat16), **fields,
    )
    with torch.inference_mode():
        expected = reference(**args).sample
        for _ in range(2):
            calls.clear()
            torch.testing.assert_close(model(**args).sample, expected, rtol=0, atol=0)
            assert calls["ram"] and calls["disk"]
            assert all(p.is_meta for p in model.parameters())
    stream.dispose_streamed_component(model)
    assert not any(hasattr(module, "_hf_hook") for module in model.modules())


def test_budget_keeps_a_reserve_and_limits_windows_commit_and_shared_memory(monkeypatch):
    gib = stream.GIB
    monkeypatch.delenv("MODIFF_SSD_STREAM_RAM_CACHE_MIB", raising=False)
    budget = dict(systemRamBytes=10 * gib, vramBytes=6 * gib, systemCommitBytes=14 * gib)
    free = dict(systemRamBytes=18 * gib, vramBytes=10 * gib, systemCommitBytes=32 * gib)
    limit = stream.streaming_cache_limit(24 * gib)
    assert stream.spare_cache_bytes(budget, free, limit, shared=False) == 4 * gib
    assert stream.spare_cache_bytes(budget, free, limit, shared=True) == gib
    assert stream.spare_cache_bytes(budget, {**free, "systemCommitBytes": 15 * gib}, limit) == gib // 2
    for k in budget:
        for value in (None, budget[k] - 1, budget[k]):
            assert stream.spare_cache_bytes(budget, {**free, k: value}, limit) == 0
    monkeypatch.setenv("MODIFF_SSD_STREAM_RAM_CACHE_MIB", "256")
    assert stream.streaming_cache_limit(24 * gib) == gib // 4
    monkeypatch.setenv("MODIFF_SSD_STREAM_RAM_CACHE_MIB", "0")
    assert stream.streaming_cache_limit(24 * gib) == 0
    monkeypatch.setenv("MODIFF_SSD_STREAM_RAM_CACHE_MIB", "bad")
    with pytest.raises(ValueError, match="MODIFF_SSD_STREAM_RAM_CACHE_MIB"):
        stream.streaming_cache_limit(24 * gib)


def test_auto_limit_applies_only_to_selected_loader_and_cannot_leak():
    plan = {"canAutoRun": True, "loaders": [{"nodeId": "a", "ssdRamCacheBytes": 1024}]}
    assert stream.planned_cache_bytes() is None
    with stream.streaming_cache_scope(plan, "a"):
        assert stream.planned_cache_bytes() == 1024
        for other in ({"loaders": []}, plan):
            with stream.streaming_cache_scope(other, "b"):
                assert stream.planned_cache_bytes() == 0
        assert stream.planned_cache_bytes() == 1024
    assert stream.planned_cache_bytes() is None


def test_loader_caps_auto_grant_to_live_commit_and_rechecks_even_without_cache(tmp_path, monkeypatch):
    from modiff import hardware
    from modules.ModularDiffusers import loaders

    gib = stream.GIB
    census = dict(dtype="bfloat16", components={"transformer": dict(
        loaderLibrary="diffusers", loaderClass="QwenImageTransformer2DModel",
        requestedPayloadBytes=28 * gib, convertedTargetBytes=0, largestSourceShardBytes=2 * gib,
    )})
    memory = {"source": "GlobalMemoryStatusEx", "available_bytes": 12 * gib, "page_file_available_bytes": 16 * gib}
    monkeypatch.delenv("MODIFF_SSD_STREAM_RAM_CACHE_MIB", raising=False)
    monkeypatch.setattr(hardware, "system_memory_snapshot", lambda: memory)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (12 * gib, 16 * gib))
    monkeypatch.setattr(loaders, "exact_cached_snapshot_path", lambda *_: tmp_path)
    monkeypatch.setattr(loaders, "_reviewed_weight_loading_census", lambda *_, **kw: (None, census))

    def prepare(**overrides):
        return loaders._prepare_ssd_weight_loading(
            "QwenImageModularPipeline", "Qwen/Qwen-Image", "a" * 40, "model_index.json", "text2image",
            dict(device="cuda:0", dtype="bfloat16", offload_mode="group_disk", **overrides),
        )

    # Expert gets the live allowance. Auto can decrease it further.
    assert prepare()["cache_bytes"] == 3 * gib
    plan = {"canAutoRun": True, "loaders": [{"nodeId": "owner", "ssdRamCacheBytes": gib}]}
    with stream.streaming_cache_scope(plan, "owner"):
        assert prepare()["cache_bytes"] == gib
        memory["page_file_available_bytes"] = 9 * gib
        assert prepare()["cache_bytes"] == gib // 2
        memory["page_file_available_bytes"] = 8 * gib
        assert prepare()["cache_bytes"] == 0
    with pytest.raises(ValueError, match="overrides or adapters"):
        prepare(lora_list=[{"model": "test"}])
    memory["page_file_available_bytes"] -= 1
    monkeypatch.setenv("MODIFF_SSD_STREAM_RAM_CACHE_MIB", "0")
    with pytest.raises(ValueError, match="systemCommitBytes"):
        prepare()


@pytest.mark.parametrize("limit", [-1, True, 1.5, 1024])
def test_streaming_never_uses_a_ram_budget_for_ineligible_targets(tmp_path, limit):
    with pytest.raises(ValueError, match="RAM caching"):
        stream.load_streamed_component(
            tmp_path, "text_encoder" if limit == 1024 else "transformer",
            QwenImageTransformer2DModel, "diffusers", torch.bfloat16, "cpu", cpu_cache_bytes=limit,
        )
