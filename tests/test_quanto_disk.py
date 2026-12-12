from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from modiff.diffusers_offload_modes import packed_transformer_disk_provider
from modiff.model_artifact_catalog import require_catalog_revision
from modiff.diffusers_packed_disk import supports_packed_disk
from modules.DiffusersImage.main import FLUX_DEV_REPO, FLUX_FILL_REPO
from modules.ModularDiffusers.loaders import QuantizationConfigNode


@pytest.mark.parametrize("profile_id, mode", [("flux-dev:modular", "quanto_float8"),
                                             ("flux-kontext:modular", "torchao_float8")])
def test_modular_fp8_policy_and_typed_supplier_match(profile_id, mode):
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    policy = DIFFUSERS_EXECUTION_PROFILES[profile_id].expert_quantization_policy
    node = QuantizationConfigNode()
    assert mode == policy.quantization_mode
    assert mode in QuantizationConfigNode.params["quant_type"]["options"]
    assert policy.offload_mode == "group_disk"
    controls = dict(model_id={}, subfolder=policy.subfolder, component=policy.component, quant_type=mode,
                    bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype="", bnb_4bit_use_double_quant=False,
                    llm_int8_threshold=6.0, llm_int8_has_fp16_weight=False, llm_int8_skip_modules=[])
    with patch("modules.ModularDiffusers.loaders.fp8_config", return_value=SimpleNamespace(quant_method=mode)) as config:
        result = node.execute(**controls)
        assert result["quantization_config"] == {"transformer": config.return_value}
        for override in ({"component": "text_encoder"}, {"subfolder": "vae"}, {"skip_module_names": "proj_out"}):
            with pytest.raises(ValueError, match="full transformer"):
                node.execute(**{**controls, **override})
        config.assert_called_once_with(mode)


@pytest.mark.parametrize("repo, pipeline", [(FLUX_DEV_REPO, "FluxPipeline"), (FLUX_FILL_REPO, "FluxFillPipeline"),
                                          (FLUX_DEV_REPO, "FluxModularPipeline")])
def test_frozen_quanto_disk_requires_exact_model_and_placement(repo, pipeline):
    placement = (repo, pipeline, "hub", require_catalog_revision(repo), torch.bfloat16, "cuda:0", "none")
    with (patch("sys.platform", "linux"), patch.object(torch.version, "hip", "7.2"),
          patch.object(torch.cuda, "is_available", return_value=True),
          patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(gcnArchName="gfx1151")) as props):
        assert supports_packed_disk("quanto", *placement)
        assert not supports_packed_disk("torchao", *placement)
        for position, other in enumerate(("other/model", "OtherPipeline", "local", "main", torch.float16, "cpu", "balanced")):
            args = list(placement)
            args[position] = other
            assert not supports_packed_disk("quanto", *args)
        with patch.object(torch.version, "hip", None):
            assert not supports_packed_disk("quanto", *placement)
        props.return_value.gcnArchName = "gfx942"
        assert not supports_packed_disk("quanto", *placement)


def test_packed_offload_is_limited_to_one_frozen_transformer_quantizer():
    from diffusers import QuantoConfig

    fp8 = QuantoConfig(weights_dtype="float8")
    assert packed_transformer_disk_provider("group_disk", {"transformer": fp8}) == "quanto"
    for components in ({"transformer": fp8, "text_encoder": fp8}, {"text_encoder": fp8},
                       {"transformer": QuantoConfig(weights_dtype="int8")}, {}):
        assert packed_transformer_disk_provider("group_disk", components) is None
    assert packed_transformer_disk_provider("group_cpu", {"transformer": fp8}) is None


def test_quanto_checkpoint_and_repeated_disk_forwards(tmp_path):
    quanto = pytest.importorskip("optimum.quanto")
    from diffusers.hooks import apply_group_offloading
    from safetensors import safe_open
    from modiff.quanto_disk import prepare_quanto_disk_transformer

    def frozen_pair():
        pair = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.Linear(64, 32)).to(torch.bfloat16).eval()
        quanto.quantize(pair, weights=quanto.qfloat8)
        quanto.freeze(pair)
        pair.requires_grad_(False)
        return pair

    model = frozen_pair()
    x = torch.linspace(-1, 1, 64, dtype=torch.bfloat16).reshape(2, 32)
    expected = model(x)
    state = model.state_dict()
    assert prepare_quanto_disk_transformer(model) == 2
    actual = model.state_dict()
    assert actual.keys() == state.keys()
    for key in state:
        assert torch.equal(actual[key].reshape(-1).view(torch.uint8), state[key].reshape(-1).view(torch.uint8))
    restored = frozen_pair()
    restored.load_state_dict(actual)
    torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)
    device = torch.device("cpu")
    apply_group_offloading(model, onload_device=device, offload_device=device, offload_type="leaf_level",
                           offload_to_disk_path=str(tmp_path), use_stream=False)
    dtypes = []
    for path in tmp_path.glob("*.safetensors"):
        with safe_open(path, framework="pt") as handle:
            dtypes.extend(handle.get_slice(key).get_dtype() for key in handle.keys())
    assert dtypes.count("F8_E4M3") == 2
    for _ in range(2):
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
