from pathlib import Path

import pytest
import torch

from modiff.diffusers_offload_modes import packed_transformer_disk_provider
from modiff.optional_runtimes import OPTIONAL_RUNTIME_PROFILES, TORCHAO_RUNTIME_PROFILE_ID


def test_torchao_installation_is_locked_to_the_tested_linux_wheel():
    profile = OPTIONAL_RUNTIME_PROFILES[TORCHAO_RUNTIME_PROFILE_ID]
    assert [(p.distribution, p.version) for p in profile.packages] == [("torchao", "0.17.0")]
    (lock,) = profile.artifact_locks
    assert lock["sha256"] == "87a418ce0ec064a821ceab83c921b501acef0ce9a6ccd1be358fcd16c3ae8c58"
    assert lock["byteSize"] == 3_206_172
    assert profile.contract_for_target(platform_name="linux", machine="x86_64").install_action_available
    assert not profile.contract_for_target(platform_name="windows", machine="x86_64").install_action_available


def test_torchao_native_checkpoint_and_disk_forwards(tmp_path):
    pytest.importorskip("torchao")
    from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig, quantize_
    from diffusers import TorchAoConfig
    from diffusers.hooks import apply_group_offloading
    from safetensors import safe_open
    from modiff.torchao_disk import prepare_torchao_disk_transformer

    config = Float8WeightOnlyConfig()
    assert packed_transformer_disk_provider("group_disk", {"transformer": TorchAoConfig(config)}) == "torchao"
    assert packed_transformer_disk_provider("group_disk", {"transformer": TorchAoConfig(Int8WeightOnlyConfig())}) is None
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.Linear(64, 32)).to(torch.bfloat16).eval()
    model.requires_grad_(False)
    quantize_(model, config)
    x = torch.linspace(-1, 1, 64, dtype=torch.bfloat16).reshape(2, 32)
    baseline = model(x)
    before = model.state_dict()
    assert prepare_torchao_disk_transformer(model) == 2
    after = model.state_dict()
    assert before.keys() == after.keys()
    for key in ("0.weight", "1.weight"):
        assert type(after[key]) is type(before[key])
        assert torch.equal(after[key].qdata.view(torch.uint8), before[key].qdata.view(torch.uint8))
        assert torch.equal(after[key].scale, before[key].scale)
    device = torch.device("cpu")
    apply_group_offloading(model, onload_device=device, offload_device=device, offload_type="leaf_level",
                           offload_to_disk_path=str(tmp_path), use_stream=False)
    dtypes = []
    for file in Path(tmp_path).glob("*.safetensors"):
        with safe_open(file, framework="pt") as reader:
            dtypes.extend(reader.get_slice(key).get_dtype() for key in reader.keys())
    assert dtypes.count("F8_E4M3") == 2
    for _ in range(2):
        torch.testing.assert_close(model(x), baseline, rtol=0, atol=0)
