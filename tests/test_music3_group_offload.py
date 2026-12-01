from types import SimpleNamespace

import pytest
import torch

from modiff import diffusers_offload as offload
from modules.ModularDiffusers import modular_utils


def test_music3_declares_placement_for_all_five_tensor_owners():
    groups = modular_utils.component_group_offload_types('MiniMaxMusic3ModularPipeline')
    assert groups == {'language_model': 'leaf_level', 'rvq_depth_decoder': 'leaf_level',
                      'condition_encoder': 'block_level', 'transformer': 'block_level'}
    assert modular_utils.component_offload_modes('MiniMaxMusic3ModularPipeline') == {'vocoder': 'none'}
    assert 'language_model' not in modular_utils.component_group_offload_types('FluxModularPipeline')


def test_loader_observation_requires_consistent_tensor_devices_and_no_other_offload_hooks():
    component = torch.nn.Linear(2, 2)
    pipeline = SimpleNamespace(components={'transformer': component, 'tokenizer': object()})
    assert offload.observe_component_placement(pipeline, 'cpu')['components'] == {'transformer': 'resident'}
    assert offload.observe_component_placement(pipeline, 'cuda:0') is None
    component._hf_hook = object()
    assert offload.observe_component_placement(pipeline, 'cpu') is None


def test_successful_modular_loader_observation_survives_receipt_budgets(monkeypatch):
    from modiff import execution_input_provenance as provenance

    owner = {'module': 'modules.ModularDiffusers', 'action': 'ModelsLoader', 'params': {}}
    placement = {'schemaVersion': 1, 'source': 'modular-loader', 'device': 'cuda:0',
                 'components': {'transformer': 'group_cpu_block', 'vocoder': 'resident'}}
    record = {'fields': {}, 'omittedFields': {}, 'inferencePlacement': placement}
    bound = provenance.bind_generation_input_origins('m', owner, record)
    def output():
        return provenance.build_resolved_execution_inputs({'nodes': {'m': owner}}, {'m': bound},
                                                         task_id='task', attempt_index=0, node_id='m')['nodes'][0]
    assert output()['inferencePlacement'] == placement
    wrong_owner = provenance.bind_generation_input_origins('m', {**owner, 'module': 'custom'}, record)
    assert 'inferencePlacement' not in wrong_owner
    monkeypatch.setattr(provenance, 'MAX_RECORD_BYTES', 16)
    assert 'inferencePlacement' not in output()


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires a physical accelerator'))])
def test_semantic_denoise_and_decode_entrypoints_preserve_outputs(device, monkeypatch):
    from diffusers.models import (MiniMaxMusic3ConditionEncoder, MiniMaxMusic3RVQDepthDecoder,
                                  MiniMaxMusic3Transformer1DModel, MiniMaxMusic3Vocoder)
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # CPU-to-CPU exercises the same upstream hook and tensor paths on CPU CI.
    monkeypatch.setattr(offload, 'supports_accelerator_cpu_offload', lambda target: True)
    models = dict(
        language_model=Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=4)),
        rvq_depth_decoder=MiniMaxMusic3RVQDepthDecoder(hidden_size=8, num_layers=1, num_attention_heads=2,
            intermediate_size=16, audio_vocab_size=16, num_codebooks=2),
        condition_encoder=MiniMaxMusic3ConditionEncoder(condition_hidden_dim=8, num_condition_layers=2, out_dim=8),
        transformer=MiniMaxMusic3Transformer1DModel(in_channels=4, condition_dim=8, num_layers=2,
            num_attention_heads=2, attention_head_dim=4, ff_inner_dim=16, rotary_dim=4, fourier_embedding_dim=8),
        vocoder=MiniMaxMusic3Vocoder(latent_channels=4, decoder_input_dim=8, decoder_hidden_dim=8, upsampling_ratios=(2,)),
    )
    pipeline = SimpleNamespace(components=models, **models)
    for model in models.values():
        model.eval()
    def check_transfer_schedule(device, mode, module=None):
        assert module is not pipeline.language_model
        assert module is not pipeline.rvq_depth_decoder
        return False

    monkeypatch.setattr(offload, '_streaming_offload_allowed', check_transfer_schedule)

    def sample(target):
        ids = torch.tensor([[1, 2]], device=target)
        lm = pipeline.language_model
        rvq = pipeline.rvq_depth_decoder
        hidden = lm.model(inputs_embeds=lm.model.embed_tokens(ids), use_cache=False).last_hidden_state
        depth = rvq(rvq.projection(hidden) + rvq.audio_embeddings(ids))
        condition = pipeline.condition_encoder(torch.cat((hidden, depth), dim=-1))
        noise = torch.ones((1, 4, condition.shape[1]), device=target)
        latents = pipeline.transformer(noise, torch.ones(1, device=target), condition).sample
        return [lm.lm_head(hidden), rvq.audio_heads[0](depth), pipeline.vocoder(latents)]

    with torch.inference_mode():
        expected = sample('cpu')
        groups = modular_utils.component_group_offload_types('MiniMaxMusic3ModularPipeline')
        residents = modular_utils.component_offload_modes('MiniMaxMusic3ModularPipeline')
        result = offload.apply_component_group_offload(pipeline, component_names=[*groups, *residents],
            leaf_level_components=[name for name, kind in groups.items() if kind == 'leaf_level'],
            resident_components=residents, device=device, mode='group_cpu', node_id='music3',
            synchronous_components=('language_model', 'rvq_depth_decoder'))
        assert set(result.components) == set(models) - {'vocoder'}
        observed = offload.observe_component_placement(pipeline, device)
        assert observed == {'schemaVersion': 1, 'source': 'modular-loader', 'device': device,
            'components': {'language_model': 'group_cpu_leaf', 'rvq_depth_decoder': 'group_cpu_leaf',
                           'condition_encoder': 'group_cpu_block', 'transformer': 'group_cpu_block', 'vocoder': 'resident'}}
        assert all(p.device.type == torch.device(device).type for p in pipeline.vocoder.parameters())
        for _ in range(2):
            for output, reference in zip(sample(device), expected, strict=True):
                torch.testing.assert_close(output.cpu(), reference, rtol=1e-4, atol=1e-5)
