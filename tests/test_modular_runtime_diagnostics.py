import sys
from types import SimpleNamespace

import pytest

from modiff.modular_runtime_diagnostics import modular_execution_diagnostics, observed_bnb4_components


def test_bnb_observations_do_not_treat_a_requested_config_as_loaded(monkeypatch):
    policy = SimpleNamespace(quant_method='bitsandbytes', load_in_4bit=True)
    monkeypatch.delitem(sys.modules, 'bitsandbytes', raising=False)
    assert observed_bnb4_components(None, {'transformer': object()}) == {}
    assert observed_bnb4_components(None, {'transformer': policy}) == {
        'transformer': {'status': 'provider_not_loaded'},
    }
    assert 'bitsandbytes' not in sys.modules


@pytest.mark.parametrize("hook_source", ["accelerate", "modular_diffusers"])
def test_bnb_observations_count_materialized_nf4_and_real_model_offload_separately(monkeypatch, hook_source):
    import torch
    from accelerate.hooks import CpuOffload, SequentialHook
    from diffusers.modular_pipelines.components_manager import custom_offload_with_hook

    class QuantState:
        def __init__(self):
            self.shape = (8, 16)
            self.quant_type = 'nf4'
            self.nested = False
            self.state2 = None

    class Params4bit(torch.nn.Parameter):
        pass

    class Linear4bit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = 16, 8
            self.compute_dtype = torch.bfloat16
            self.weight = Params4bit(torch.zeros(64, 1, dtype=torch.uint8), requires_grad=False)
            self.weight.bnb_quantized = True
            self.weight.compress_statistics = True
            self.weight.quant_type = 'nf4'
            self.weight.quant_state = QuantState()

    provider = SimpleNamespace(nn=SimpleNamespace(Linear4bit=Linear4bit, Params4bit=Params4bit),
                               functional=SimpleNamespace(QuantState=QuantState))
    monkeypatch.setitem(sys.modules, 'bitsandbytes', provider)
    model = torch.nn.Sequential(Linear4bit(), Linear4bit(), Linear4bit(), Linear4bit())
    model[0].weight.quant_state.nested = True
    model[0].weight.quant_state.state2 = QuantState()
    model[2].weight.bnb_quantized = False
    model[3].weight.quant_state.shape = (16, 8)
    if hook_source == 'modular_diffusers':
        custom_offload_with_hook('transformer', model, torch.device('cuda:0'))
    else:
        model._hf_hook = SequentialHook(CpuOffload(execution_device=torch.device('cuda:0')))
    model.is_loaded_in_4bit = True
    model.hf_quantizer = SimpleNamespace()
    config = SimpleNamespace(quant_method='bitsandbytes', load_in_4bit=True)
    pipeline = SimpleNamespace(transformer=model)
    observations = observed_bnb4_components(pipeline, {'transformer': config, 'text_encoder': config})
    assert observations['transformer'] == {
        'quantizerClass': 'SimpleNamespace', 'isLoadedIn4bit': True, 'linear4bitLayers': 4, 'packedNf4Layers': 2,
        'doubleQuantizedLayers': 1, 'computeDtypes': ['torch.bfloat16'], 'packedDevices': ['cpu'],
        'modelCpuOffloadTargets': ['cuda:0'],
    }
    assert observations['text_encoder']['packedNf4Layers'] == 0
    assert observations['text_encoder']['modelCpuOffloadTargets'] == []


def test_quantization_observations_follow_only_the_loader_that_produced_the_output():
    from modiff.execution_input_provenance import bind_generation_input_origins, build_resolved_execution_inputs

    loader = {'module': 'modules.ModularDiffusers', 'action': 'ModelsLoader', 'params': {}}
    output = {'module': 'modules.Image', 'action': 'Preview',
              'params': {'image': {'sourceId': 'loader', 'sourceKey': 'vae_out'}}}
    receipt = {'fields': {}, 'omittedFields': {}, 'inferencePlacement': {
        'schemaVersion': 1, 'source': 'modular-bnb4-loader', 'device': 'cuda:0',
        'quantizedComponents': {'transformer': {'packedNf4Layers': 846}},
    }}
    records = {key: bind_generation_input_origins(key, node, receipt) for key, node in
               [('loader', loader), ('preview', output), ('unrelatedLoader', loader)]}
    result = build_resolved_execution_inputs({'nodes': {'loader': loader, 'preview': output, 'unrelatedLoader': loader}},
                                             records, task_id='t', attempt_index=0, node_id='preview')
    assert [node['nodeId'] for node in result['nodes']] == ['loader', 'preview']
    assert result['nodes'][0]['inferencePlacement'] == receipt['inferencePlacement']
    assert 'inferencePlacement' not in result['nodes'][1]


def test_shape_failure_names_block_and_actual_shapes_without_dumping_values():
    block = SimpleNamespace(inputs=[SimpleNamespace(name="latents"), SimpleNamespace(name="prompt")])
    state = {"latents": SimpleNamespace(shape=(1, 32, 16)), "prompt": "PRIVATE PROMPT"}
    with pytest.raises(ValueError, match=r"denoise/transformer.*mat1 and mat2.*latents=\(1, 32, 16\)") as result:
        with modular_execution_diagnostics(block, state, path=["denoise", "transformer"]):
            raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")
    assert "PRIVATE PROMPT" not in str(result.value)
    assert isinstance(result.value.__cause__, RuntimeError)


def test_resource_failure_keeps_original_category_and_success_keeps_state_unchanged():
    block = SimpleNamespace(inputs=[])
    state = {"value": 42}
    with modular_execution_diagnostics(block, state, path=["decode"]):
        pass
    assert state == {"value": 42}
    original = MemoryError("allocation failed")
    with pytest.raises(MemoryError) as result:
        with modular_execution_diagnostics(block, state, path=["decode"]):
            raise original
    assert result.value is original
    assert "decode" in original.__notes__[0]
