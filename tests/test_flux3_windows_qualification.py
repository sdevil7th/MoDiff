"""Offline coverage for the private Windows Klein FP8r text-encoder placement."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

import test_flux3_bfl_stage_dispatch as joined
from test_flux3_mmap_dispatch import _graph as _tiny_graph

from modiff import flux3_windows_qualification as windows
from modiff import safetensors_streaming as streaming


stage_runtime = joined.stage_runtime


def _graph():
    graph = _tiny_graph()
    graph['nodes']['text']['params']['max_sequence_length']['value'] = 8192
    for key in ('width', 'height'):
        graph['nodes']['sample']['params'][key]['value'] = 512
    return graph


@pytest.mark.parametrize('node,field,value', [
    ('text', 'max_sequence_length', 128), ('text', 'prompt', 'é' * 353),
    ('text', 'guider', 'external'), ('sample', 'width', 1024), ('sample', 'height', 128),
    ('sample', 'num_images_per_prompt', 2), ('sample', 'num_inference_steps', 17),
    ('sample', 'seed', '4294967296'), ('sample', 'seed', -1), ('sample', 'seed', True),
])
def test_windows_graph_limits(node, field, value):
    graph = _graph()
    graph['nodes']['sample']['params']['seed']['value'] = '4294967295'
    windows._require_graph(graph)
    graph['nodes'][node]['params'][field] = {'value': value}
    with pytest.raises(ValueError, match='Windows qualification'):
        windows._require_graph(graph)


@pytest.mark.parametrize('platform', ['Windows', 'Metal'])
def test_graph_qualifies_only_the_values_and_wires_dispatch_will_use(platform):
    from modiff import flux3_metal_qualification as metal

    graph, check = (_graph(), windows._require_graph) if platform == 'Windows' else (_tiny_graph(), metal._require_graph)
    nodes = graph['nodes']
    nodes['load']['params']['refresh_pipeline_identity_button'] = {'display': 'ui_button', 'value': False}
    nodes['preview']['params']['preview'] = {'display': 'ui_image', 'sourceKey': 'output'}
    nodes['sample']['params']['num_inference_steps']['display'] = 'slider'
    check(graph)
    for node, key, replacement in (
        ('sample', 'width', {'default': nodes['sample']['params']['width']['value']}),
        ('text', 'prompt', {'default': 'abc'}),
        ('sample', 'height', {'value': nodes['sample']['params']['height']['value'], 'display': 'ui_text'}),
        ('text', 'text_encoders', {**nodes['text']['params']['text_encoders'], 'spawn': True}),
        ('decode', 'latents', {**nodes['decode']['params']['latents'], 'display': 'ui_image'}),
        ('preview', 'preview', {'display': 'ui_image', 'sourceKey': 'other'}),
    ):
        params = nodes[node]['params']
        previous, params[key] = params[key], replacement
        with pytest.raises(ValueError, match=f'{platform} qualification'):
            check(graph)
        params[key] = previous


def test_startup_flag_and_exact_loader_identity(monkeypatch):
    from transformers import Qwen3VLForConditionalGeneration

    args = (None, 'text_encoder', Qwen3VLForConditionalGeneration, 'transformers', torch.bfloat16, 'cuda:0')
    monkeypatch.setenv('MODIFF_FLUX3_WINDOWS_QUALIFICATION', '1')
    monkeypatch.setattr(streaming, 'WINDOWS_QUALIFICATION', False)
    with pytest.raises(ValueError, match='Unsupported Windows'):
        streaming.load_streamed_component(*args, windows_qualification=True)
    monkeypatch.setattr(streaming, 'WINDOWS_QUALIFICATION', True)
    for controls in ({'metal_qualification': True}, {'cpu_cache_bytes': 128}):
        with pytest.raises(ValueError, match='Unsupported Windows'):
            streaming.load_streamed_component(*args, windows_qualification=True, **controls)
    with pytest.raises(ValueError, match='Unsupported Windows'):
        streaming.load_streamed_component(*args[:-1], 'cpu', windows_qualification=True)


def test_live_headroom_refusal_stays_a_run_error(monkeypatch):
    def refuse(budget, device):
        assert budget == windows._LIVE and device == 'cuda:0'
        raise ValueError('Insufficient Windows commit')

    monkeypatch.setattr(windows, 'require_streaming_capacity', refuse)
    with pytest.raises(RuntimeError, match='Windows commit'):
        windows._before_large_leaf(None, None)


def test_fp8r_streams_only_the_verified_tied_encoder(stage_runtime, monkeypatch):
    """Use an actual tiny FP8r owner, Qwen3VL encoder and official FLUX.3 prompt step.

    The approved digest and hardware observations here describe synthetic files
    and CPU execution. The test exercises no pretrained weights or CUDA kernels.
    """
    from diffusers.modular_pipelines.flux3.encoders import Flux3DistilledTextEncoderStep
    from modiff.native_component_lora import native_component_graph_scope
    from modules.ModularDiffusers import loaders

    loaded = stage_runtime(joined.PAIRS[1], 'fp8r', 0, sharded_native=True)
    snapshot = loaded.snapshot
    files = {p.relative_to(snapshot).as_posix(): [p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()]
             for p in snapshot.rglob('*') if p.is_file()}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    monkeypatch.setattr(windows, '_MANIFEST', digest)
    monkeypatch.setattr(windows, '_require_device', lambda: None)
    monkeypatch.setattr(streaming, 'WINDOWS_QUALIFICATION', True)
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    checks = []
    monkeypatch.setattr(windows, 'require_streaming_capacity', lambda budget, device: checks.append((budget, device)))
    model, repo, revision = joined.PAIRS[1]
    controls = {**loaded.values, 'device': 'cuda:0', 'offload_mode': 'group_cpu', 'auto_offload': True}
    binding = SimpleNamespace(snapshot=snapshot, recipe={'downloadFiles': list(files)},
                              contract=(model, repo, revision, 'fp8r', digest), text_encoder_quantization=None)
    args = model, 'hub', repo, revision, 'text2image', binding
    graph = _graph()
    with native_component_graph_scope(graph, 'test'):
        for change in ({'device': 'cuda:1'}, {'offload_mode': 'model_cpu'}, {'weight_format': 'native'},
                       {'lora_list': [{}]}, {'quant_config': {}}, {'weight_loading_mode': 'ssd_stream'}):
            with pytest.raises(ValueError, match='Windows qualification'):
                windows.prepare(*args, {**controls, **change}, loading=False)
        context = windows.prepare(*args, controls, loading=True)
        assert checks == [(windows._COLD, 'cuda:0')]
        assert context['streamed'] == {'text_encoder'}
        loaders._validate_ssd_weight_loading_specs(loaded.owner, context)
        graph['runtimeHints']['resourceMode'] = 'auto'
        with pytest.raises(ValueError, match='Expert'):
            windows.prepare(*args, controls, loading=False)
        graph['runtimeHints']['resourceMode'] = 'expert'
        original_attach = windows.attach
        monkeypatch.setattr(windows, 'attach', lambda model, weights, paths, device:
                            original_attach(model, weights, paths, 'cpu'))
        encoder = streaming.load_streamed_component(
            snapshot, 'text_encoder', type(loaded.owner.text_encoder), 'transformers', torch.bfloat16,
            'cuda:0', windows_qualification=True,
        )
        try:
            def prompt(component):
                return Flux3DistilledTextEncoderStep._get_qwen3_vl_prompt_embeds(
                    component, loaded.owner.tokenizer, 'abc', device=torch.device('cpu'), pad_multiple=3,
                )

            expected = prompt(loaded.owner.text_encoder)
            assert encoder._modiff_stream_placement['ramBytes'] == 0
            for _ in range(2):
                torch.testing.assert_close(prompt(encoder), expected, atol=0, rtol=0)
                assert all(p.is_meta for p in encoder.parameters())
            config = snapshot / 'transformer/config.json'
            config.write_bytes(config.read_bytes() + b' ')
            with pytest.raises(ValueError, match='exact reviewed Klein FP8r files'):
                windows.prepare(*args, controls, loading=False)
        finally:
            streaming.dispose_streamed_component(encoder)
