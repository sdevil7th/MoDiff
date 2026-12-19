"""Offline probe of mapped Native weights with Accelerate's sequential hooks.

Tiny weights only. The synthetic inventory is injected at admission. The
real native loader, meta skeletons, mapped checkpoint hooks and nodes run.
"""
import hashlib
import json
import os
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_flux3_bfl_stage_dispatch as joined


stage_runtime = joined.stage_runtime


def _graph():
    def node(action, **params):
        return {'module': 'modules.Image' if action == 'Preview' else 'modules.ModularDiffusers',
                'action': action, 'params': {key: value if isinstance(value, dict) else {'value': value}
                                             for key, value in params.items()}}

    def wire(owner, port):
        return {'sourceId': owner, 'sourceKey': port}

    nodes = {
        'load': node('ModelsLoader'),
        'text': node('EncodePrompt', prompt='abc', text_encoders=wire('load', 'text_encoders'),
                     max_sequence_length=128, text_encoder_out_layers=list(range(4, 33, 4))),
        'sample': node('Denoise', unet=wire('load', 'unet_out'), scheduler=wire('load', 'scheduler'),
                       embeddings=wire('text', 'embeddings'), seed=91, width=256, height=256,
                       num_inference_steps=16, num_images_per_prompt=1),
        'decode': node('DecodeLatents', vae=wire('load', 'vae_out'), latents=wire('sample', 'latents')),
        'preview': node('Preview', image=wire('decode', 'images')),
    }
    return {'nodes': nodes, 'paths': [list(nodes)], 'runtimeHints': {'resourceMode': 'expert'}}


@pytest.mark.parametrize('node,field,value', [
    ('text', 'max_sequence_length', 8192), ('text', 'prompt', ['one', 'two']),
    ('text', 'prompt', 'a' * 221), ('text', 'text_encoder_out_layers', [1, 2]),
    ('text', 'layout_conditioning', 'custom'), ('text', 'use_prompt_upsampler', True),
    ('sample', 'width', 1024), ('sample', 'height', 128),
    ('sample', 'num_images_per_prompt', True), ('sample', 'num_images_per_prompt', 2),
    ('sample', 'num_inference_steps', 17), ('sample', 'reference_binding', ['ref']),
    ('sample', 'latents', []), ('decode', 'latents', 'disconnected'),
])
def test_reject_unbounded_graph(node, field, value):
    from modiff.flux3_metal_qualification import _require_graph

    graph = _graph()
    _require_graph(graph)
    graph['nodes'][node]['params'][field] = {'value': value}
    with pytest.raises(ValueError, match='Metal qualification'):
        _require_graph(graph)


def test_reject_auto_and_changed_graph():
    from modiff.flux3_metal_qualification import _require_graph

    for hints in ({'resourceMode': 'auto'}, {'resourceMode': 'expert', 'workflowAutoPlan': {}}, {}):
        with pytest.raises(ValueError, match='Expert'):
            _require_graph({**_graph(), 'runtimeHints': hints})
    graph = _graph()
    graph['nodes']['sample']['params']['unet']['sourceKey'] = 'other'
    with pytest.raises(ValueError, match='redirected'):
        _require_graph(graph)
    with pytest.raises(ValueError, match='Expert'):
        _require_graph({**_graph(), 'loops': [{}]})


@pytest.mark.parametrize('loading', [True, False])
def test_unified_memory_and_driver_headroom_are_independent(monkeypatch, loading):
    from modiff import hardware
    from modiff.flux3_metal_qualification import _check_capacity

    counters = {'available_bytes': 16 * 1024**3, 'recommended': 12 * 1024**3, 'used': 0}
    monkeypatch.setattr(hardware, 'system_memory_snapshot', lambda: counters)
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: counters['recommended'])
    monkeypatch.setattr(torch.mps, 'driver_allocated_memory', lambda: counters['used'])
    budget = _check_capacity(loading=loading)
    assert budget['systemRamBytes'] > budget['vramBytes'] > 777_912_320
    counters['available_bytes'] = budget['systemRamBytes']
    counters['used'] = counters['recommended'] - budget['vramBytes']
    assert _check_capacity(loading=loading) == budget
    counters['used'] += 1
    with pytest.raises(ValueError, match='recommended MPS working set'):
        _check_capacity(loading=loading)
    counters['used'] = 0
    for available in (budget['systemRamBytes'] - 1, None, True):
        counters['available_bytes'] = available
        with pytest.raises(ValueError, match='available unified memory'):
            _check_capacity(loading=loading)


def test_leaf_capacity_refusal_is_a_run_error(monkeypatch):
    from modiff import hardware
    from modiff.flux3_metal_qualification import _before_large_leaf

    monkeypatch.setattr(torch.mps, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 12 * 1024**3)
    monkeypatch.setattr(torch.mps, 'driver_allocated_memory', lambda: 0)
    monkeypatch.setattr(hardware, 'system_memory_snapshot', lambda: {'available_bytes': 3500000000})
    with pytest.raises(RuntimeError, match='Current availability is 3500000000'):
        _before_large_leaf(None, None)


def test_pread_leaf_is_transient_and_rejects_a_replaced_shard(tmp_path, monkeypatch):
    import weakref
    import safetensors
    from safetensors.torch import save_file
    from modiff.safetensors_leaf_map import SafetensorsLeafMap

    path = tmp_path / 'test.safetensors'
    weights = {'embed': path.name}
    paths = {path.name: path}
    tensors = {'embed': torch.ones(2, 5, dtype=torch.bfloat16)}
    save_file(tensors, path)
    params = dict.fromkeys(['embed', 'head'], torch.empty(2, 5, device='meta', dtype=torch.bfloat16))
    aliases = {'head': 'embed'}
    opened = []
    original = safetensors.safe_open

    def observe(*args, **kwargs):
        opened.append(kwargs['backend'])
        return original(*args, **kwargs)

    monkeypatch.setattr(safetensors, 'safe_open', observe)
    leaf = SafetensorsLeafMap(weights, paths, params, aliases=aliases)
    assert set(leaf) == params.keys() and leaf.disk_bytes == 20 and 'head' in leaf
    assert opened == ['pread']
    value = leaf['embed']
    reference = weakref.ref(value)
    assert leaf['head'] is value
    torch.testing.assert_close(value, tensors['embed'])
    assert opened == ['pread', 'pread']
    del value
    assert reference() is None
    substitute = tmp_path / 'replacement.safetensors'
    save_file({'embed': torch.zeros_like(tensors['embed'])}, substitute)
    substitute.replace(path)
    with pytest.raises(RuntimeError, match='checkpoint changed'):
        leaf['head']


@pytest.mark.parametrize('key,shape,dtype', [('other', (2,), torch.bfloat16), ('x', (3,), torch.bfloat16),
                                              ('x', (2,), torch.float32)])
def test_pread_rejects_wrong_keys_shape_and_precision(tmp_path, key, shape, dtype):
    from safetensors.torch import save_file
    from modiff.safetensors_leaf_map import SafetensorsLeafMap

    path = tmp_path / 'test.safetensors'
    save_file({key: torch.zeros(shape, dtype=dtype)}, path)
    with pytest.raises(ValueError, match='tensors in a streamed checkpoint|shape or precision'):
        SafetensorsLeafMap({'x': path.name}, {path.name: path}, {'x': torch.empty(2, device='meta')})


def test_metal_qualification_is_neither_auto_nor_enabled_by_runtime_graph(monkeypatch):
    from modiff import safetensors_streaming as streaming
    from modules.ModularDiffusers.loaders import _prepare_ssd_weight_loading

    model, repo, revision = joined.PAIRS[1]
    assert not streaming.supports_streaming_profile(model, repo, 'text2image', 'bfloat16')
    monkeypatch.setattr(streaming, 'METAL_QUALIFICATION', False)
    monkeypatch.setenv('MODIFF_FLUX3_METAL_QUALIFICATION', '1')
    with pytest.raises(ValueError, match='SSD streaming requires'):
        _prepare_ssd_weight_loading(model, repo, revision, 'modular_model_index.json', 'text2image',
                                    {'device': 'mps:0', 'dtype': 'bfloat16', 'weight_loading_mode': 'ssd_stream',
                                     'auto_offload': False, 'offload_mode': 'none', 'weight_format': 'native'})


def test_only_unadapted_mapped_metal_graph_uses_its_own_placement(monkeypatch):
    from modiff import safetensors_streaming as streaming
    from modiff.native_component_lora import current_component_lora_context, native_component_graph_scope
    from test_flux3_native_lora import source_graph

    graph = source_graph(joined.PAIRS[1])
    params = graph['nodes']['models']['params']
    params.update(device={'value': 'mps:0'}, weight_loading_mode={'value': 'ssd_stream'},
                  weight_format={'value': 'native'}, dtype={'value': 'bfloat16'})
    with native_component_graph_scope(graph, 'test'):
        monkeypatch.setattr(streaming, 'METAL_QUALIFICATION', False)
        with pytest.raises(ValueError, match='requires CPU loading'):
            current_component_lora_context('models')
        monkeypatch.setattr(streaming, 'METAL_QUALIFICATION', True)
        assert current_component_lora_context('models') is None
        for field in ({'sourceId': 'adapter', 'sourceKey': 'value'}, {'value': [{}]}, {'default': [{}]}):
            params['lora_list'] = field
            with pytest.raises(ValueError, match='requires CPU loading'):
                current_component_lora_context('models')


def _synthetic_admission(loaded, graph, monkeypatch):
    from modiff import flux3_auto_resource, flux3_metal_qualification as metal
    from modiff import safetensors_streaming as streaming, studio_execution_specs
    from modiff.native_component_lora import native_component_graph_scope
    from modules.ModularDiffusers import loaders

    manifest = {path.relative_to(loaded.snapshot).as_posix(): [path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
                for path in loaded.snapshot.rglob('*') if path.is_file()}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    monkeypatch.setattr(metal, '_MANIFEST', digest)
    monkeypatch.setattr(studio_execution_specs, '_FLUX3_DIFFUSERS_FILES', tuple(manifest))
    monkeypatch.setattr(flux3_auto_resource, 'selected_artifacts', lambda *args: {
        'complete': True, 'snapshots': [{'path': str(loaded.snapshot), 'complete': True}]})
    monkeypatch.setattr(streaming, 'METAL_QUALIFICATION', True)
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setattr(metal, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(metal, '_check_capacity', lambda **kwargs: {})
    original_prepare = loaders._prepare_ssd_weight_loading

    def probe(*args):
        context = native_component_graph_scope(graph, 'test') if graph is not None else nullcontext()
        with monkeypatch.context() as runtime, context:
            runtime.setattr(torch.backends.mps, 'is_available', lambda: True)
            return original_prepare(*args[:-1], {**args[-1], 'device': 'mps:0'})

    monkeypatch.setattr(loaders, '_prepare_ssd_weight_loading', probe)
    if loaded.values['device'] == 'cpu':
        original_attach = metal.attach_mapped_weights
        monkeypatch.setattr(metal, 'attach_mapped_weights',
                            lambda model, name, weights, paths, _: original_attach(model, name, weights, paths, 'cpu'))


def _run(payload, device):
    from modules.ModularDiffusers.embeddings import EncodePrompt
    from modules.ModularDiffusers.denoise import Denoise
    from modules.ModularDiffusers.latents import DecodeLatents

    encoded = EncodePrompt('probe-prompt')(
        text_encoders=payload['text_encoders'], prompt='abc', max_sequence_length=128,
        text_encoder_out_layers=(4, 8, 12, 16, 20, 24, 28, 32),
    )['embeddings']
    latents = Denoise('probe-denoise')(
        unet=payload['unet_out'], scheduler=payload['scheduler'], embeddings=encoded,
        seed=91, width=256, height=256, num_inference_steps=16, num_images_per_prompt=1,
    )['latents']
    assert encoded['prompt_embeds'].device == latents.device == torch.device(device)
    assert torch.isfinite(latents).all()
    image = DecodeLatents('probe-decode')(vae=payload['vae_out'], latents=latents)['images']
    return encoded['prompt_embeds'], latents, np.asarray(image[0] if isinstance(image, list) else image)


@pytest.mark.parametrize('device', ['cpu', pytest.param('mps:0', marks=pytest.mark.skipif(
    os.environ.get('MODIFF_RUN_FLUX3_TINY_MPS') != '1', reason='Explicit Apple Metal run only.'))])
def test_mapped_native_joins_text_to_image(stage_runtime, device, monkeypatch):
    from modiff.safetensors_streaming import dispose_streamed_component
    from modules.ModularDiffusers import loaders

    if device == 'mps:0':
        assert torch.backends.mps.is_available() and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') == '0'
    loaded = stage_runtime(joined.PAIRS[1], 'native', 0, device=device, sharded_native=True)
    expected = _run(loaded.payload, device)
    graph = _graph()
    _synthetic_admission(loaded, graph, monkeypatch)
    loader = loaders.ModelsLoader('probe-mapped')
    values = {**loaded.values, 'weight_loading_mode': 'ssd_stream', 'auto_offload': False}
    loader(**values)
    assert loader._loader_diagnostics['offload']['method'] == 'mps_mapped_qualification'
    assert loader.loader.vae.dtype == torch.float32 and loader.loader.vae.device == torch.device(device)
    streamed = {}
    try:
        for name in ('text_encoder', 'transformer'):
            resident = getattr(loaded.owner, name)
            mapped = getattr(loader.loader, name)
            streamed[name] = mapped
            assert mapped is not resident and mapped._modiff_ssd_streamed
            params = dict(mapped.named_parameters(remove_duplicate=False))
            assert all(p.is_meta and p.dtype == resident.get_parameter(k).dtype for k, p in params.items())
            if name == 'text_encoder':
                embeddings = mapped.model.language_model.embed_tokens._hf_hook.weights_map['weight']
                assert embeddings.data_ptr() == mapped.lm_head._hf_hook.weights_map['weight'].data_ptr()
        observed = set()

        def trace_forward(model, path, dtype):
            module = model.get_submodule(path)
            original = module._old_forward

            def observe(*args, **kwargs):
                assert module.weight.device == torch.device(device) and module.weight.dtype == dtype
                observed.add(path)
                return original(*args, **kwargs)

            monkeypatch.setattr(module, '_old_forward', observe)

        embedding = 'model.language_model.embed_tokens'
        norm = 'mode_blocks.image.0.attn.norm_q'
        trace_forward(streamed['text_encoder'], embedding, torch.bfloat16)
        trace_forward(streamed['transformer'], norm, torch.float32)
        for _ in range(2):
            observed.clear()
            loader(**values)
            assert loader._cache_reason == 'unchanged_inputs'
            embeddings, latents, image = _run(loader.output, device)
            assert observed == {embedding, norm}
            torch.testing.assert_close(embeddings, expected[0], rtol=0, atol=0)
            torch.testing.assert_close(latents, expected[1], rtol=0, atol=0)
            np.testing.assert_array_equal(image, expected[2])
            for model in streamed.values():
                assert all(parameter.is_meta for parameter in model.parameters())
        graph['nodes']['sample']['params']['height']['value'] = 512
        with pytest.raises(ValueError, match='Metal qualification'):
            loader(**values)
        graph['nodes']['sample']['params']['height']['value'] = 256
        config = loaded.snapshot / 'transformer/config.json'
        config.write_bytes(config.read_bytes() + b' ')
        with pytest.raises(ValueError, match='exact reviewed Klein Native files'):
            loader(**values)
    finally:
        for model in streamed.values():
            dispose_streamed_component(model)
            assert not list(model.parameters()) and not any(hasattr(child, '_hf_hook') for child in model.modules())


@pytest.mark.parametrize('device', ['cpu', pytest.param('mps:0', marks=pytest.mark.skipif(
    os.environ.get('MODIFF_RUN_FLUX3_TINY_MPS') != '1', reason='Explicit Apple Metal run only.'))])
def test_actual_expert_dispatch_and_final_owner_cleanup(stage_runtime, monkeypatch, tmp_path, device):
    import modules
    import modules.ModularDiffusers as modular
    from modules.ModularDiffusers import denoise, embeddings, latents, loaders
    from modiff.server import WebServer, memory_manager

    loaded = stage_runtime(joined.PAIRS[1], 'native', 0, device=device, sharded_native=True)
    if device == 'cpu':
        # Exercise the MPS graph checks on CPU CI. Only materialization
        # substitutes CPU after the actual graph preflight has succeeded.
        execute = loaders.ModelsLoader.execute

        def dispatch_cpu(self, **inputs):
            return execute(self, **{**inputs, 'device': 'cpu'})

        monkeypatch.setattr(loaders.ModelsLoader, 'execute', dispatch_cpu)
    _synthetic_admission(loaded, None, monkeypatch)
    manager = modular._MoDiffComponentsManager()
    for module in (modular, denoise, embeddings, latents, loaders):
        monkeypatch.setattr(module, 'components', manager)
    monkeypatch.setattr(memory_manager, 'cache', {})
    monkeypatch.delenv('MODIFF_SUPERVISOR_QUEUE_STATE', raising=False)
    server = WebServer(modules=modules.MODULE_MAP, work_dir=str(tmp_path), data_dir=str(tmp_path / 'data'))
    monkeypatch.setattr(server, 'queue_message', lambda _value: None)
    monkeypatch.setattr(server, '_runtime_fingerprint', lambda **_kwargs: {'fingerprint': 'tiny-dispatch-test'})
    monkeypatch.setattr(server, '_gpu_process_snapshot', lambda: {'observation': 'no-GPU-unit'})
    monkeypatch.setattr(server, '_record_optimization_observations', lambda *_args, **_kwargs: [])
    graph = {**_graph(), 'sid': 'test-metal-dispatch'}
    controls = {**loaded.values, 'weight_loading_mode': 'ssd_stream', 'auto_offload': False,
                'reviewed_variant': joined.PAIRS[1][1], 'attention_backend': 'inherit'}
    graph['nodes']['load']['params'] = {key: {'value': value} for key, value in controls.items()}
    graph['nodes']['load']['params']['device']['value'] = 'mps:0'
    graph['nodes']['preview']['params'].update({'device': {'value': 'cpu'}, 'export': {'value': '0'}})
    try:
        for seed in (91, 92):
            graph['nodes']['sample']['params']['seed']['value'] = seed
            server.current_task = {'task_id': f'unit-{seed}', 'sid': graph['sid'], 'status': 'running', 'progress': 0}
            server._execute_graph(deepcopy(graph))
            loader = server.node_cache['load']
            assert loader._loader_diagnostics['offload']['method'] == 'mps_mapped_qualification'
            assert 'preview' in server.node_cache
            assert server.node_cache['sample']._has_changed
            if seed == 92:
                assert loader._cache_reason == 'unchanged_inputs'
        streamed = [loader.loader.text_encoder, loader.loader.transformer]
        loader.loader.unload_components(names=['text_encoder', 'transformer'])
        for model in streamed:
            assert not list(model.parameters()) and not any(hasattr(child, '_hf_hook') for child in model.modules())
    finally:
        server.node_cache.clear()
        memory_manager.cache.clear()
