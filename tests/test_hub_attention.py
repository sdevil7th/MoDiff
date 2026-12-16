"""Verify the local attention adapter independently of the optional binaries."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from modiff import hub_attention as hub


@pytest.mark.parametrize("provider", ["metal_flash_hub", "aiter_flash_hub"])
@pytest.mark.parametrize("width", [40, 80, 160])
def test_flash_uses_original_scaling_and_strides(provider, width):
    q, k, v = [torch.randn(1, size, 2, width).transpose(1, 2) for size in (12, 7, 7)]

    def operation(query, key, value, *, softmax_scale, causal, dropout_p):
        assert softmax_scale == width ** -0.5
        assert not causal and dropout_p == 0
        assert query.shape[:3] == (1, 12, 2) and query.stride(-1) == 1
        return F.scaled_dot_product_attention(
            *(t.transpose(1, 2) for t in (query, key, value)), scale=softmax_scale,
        ).transpose(1, 2)

    actual = hub._flash_attention(operation, provider, q, k, v)
    torch.testing.assert_close(actual, F.scaled_dot_product_attention(q, k, v), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("options", [
    {"dropout_p": 0.1}, {"is_causal": True}, {"attn_mask": torch.ones(1, 1, 2, 2)},
    {"enable_gqa": True}, {"scale": .5}, {"future_argument": True},
])
def test_unreviewed_calls_never_invoke_external_kernel(options):
    x = torch.zeros(1, 1, 2, 40)
    with pytest.raises(ValueError):
        hub._flash_attention(None, "metal_flash_hub", x, x, x, **options)


def test_no_hub_access_during_discovery_or_wrong_device(monkeypatch):
    from modiff import hub_kernel_artifacts
    monkeypatch.setattr(hub_kernel_artifacts, "load_kernel", lambda provider: pytest.fail("imported a kernel"))
    monkeypatch.setattr(hub_kernel_artifacts, "kernel_ready", lambda provider: False)
    assert not hub.availability("metal_flash_hub", "mps:0")["available"]
    assert not hub.availability("aiter_flash_hub", "cuda:0")["available"]
    with pytest.raises(ValueError):
        hub.validate_device("metal_flash_hub", "cpu")
    with pytest.raises(ValueError):
        hub.validate_device("flash_hub", "cuda")


@pytest.mark.parametrize("fails", [False, True])
def test_attn_processor_is_scoped_and_only_observed_on_success(monkeypatch, fails):
    from diffusers.models.attention_processor import Attention
    from modiff import hub_kernel_artifacts

    class TinyUNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = Attention(query_dim=80, heads=2, dim_head=40)

        @property
        def attn_processors(self):
            return {"layer.processor": self.layer.processor}

        def set_attn_processor(self, mapping):
            self.layer.set_processor(mapping.pop("layer.processor"))

        def forward(self, x):
            return self.layer(x)

    def op(q, k, v, **kwargs):
        if fails:
            raise RuntimeError("kernel failure")
        return F.scaled_dot_product_attention(
            *(t.transpose(1, 2) for t in (q, k, v)), scale=kwargs['softmax_scale'],
        ).transpose(1, 2)

    monkeypatch.setattr(hub_kernel_artifacts, "load_kernel", lambda provider: SimpleNamespace(flash_attn_func=op))
    monkeypatch.setattr(hub, "_check_device", lambda *args: None)
    model = TinyUNet().eval().half()
    original = model.layer.processor
    x = torch.randn(1, 12, 80).half()
    reference = model(x)
    with torch.no_grad():
        if fails:
            with pytest.raises(RuntimeError, match="kernel failure"):
                with hub.hub_attention(model, "metal_flash_hub") as state:
                    model(x)
        else:
            with hub.hub_attention(model, "metal_flash_hub") as state:
                assert not state["firstForwardObserved"]
                torch.testing.assert_close(model(x), reference, rtol=0.01, atol=.001)
        assert state["firstForwardObserved"] is (not fails)
    assert model.layer.processor is original
    assert not model._forward_hooks and not model._forward_pre_hooks
