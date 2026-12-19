"""Explicit CUDA/ROCm parity runs using synthetic weights on the real accelerator."""
import os

import pytest
import torch

import test_flux3_bfl_stage_dispatch as joined


stage_runtime = joined.stage_runtime


@pytest.mark.skipif(os.environ.get("MODIFF_RUN_FLUX3_TINY_CUDA") != "1",
                    reason="Requires an explicit CUDA or ROCm test run.")
@pytest.mark.parametrize("pair", joined.PAIRS, ids=lambda row: row[0])
@pytest.mark.parametrize("reference_count", [0, 1, 2])
@pytest.mark.parametrize("scheme", ["native", "fp8r"])
def test_joined_stages_on_accelerator(stage_runtime, pair, reference_count, scheme):
    from modiff.diffusers_base_routes import reviewed_base_diffusers_available

    assert reviewed_base_diffusers_available()
    assert torch.cuda.is_available(), "Requires a real CUDA or ROCm device."
    joined.assert_joined_stages(stage_runtime, pair, scheme, reference_count, device="cuda:0")


@pytest.mark.skipif(os.environ.get("MODIFF_RUN_FLUX3_TINY_CUDA") != "1" or torch.version.cuda is None,
                    reason="Explicit NVIDIA CUDA test for the Windows FP8r offload placement.")
def test_klein_fp8r_cpu_offload_repeated_dispatch(stage_runtime, monkeypatch, tmp_path):
    from copy import deepcopy

    import numpy as np
    import modules
    import modules.ModularDiffusers as modular
    from modules.ModularDiffusers import denoise, embeddings, latents, loaders
    from modiff.server import WebServer, memory_manager
    from test_flux3_mmap_dispatch import _graph

    loaded = stage_runtime(joined.PAIRS[1], 'fp8r', 0)
    manager = modular._MoDiffComponentsManager()
    for module in (modular, denoise, embeddings, latents, loaders):
        monkeypatch.setattr(module, 'components', manager)
    monkeypatch.setattr(memory_manager, 'cache', {})
    monkeypatch.delenv('MODIFF_SUPERVISOR_QUEUE_STATE', raising=False)
    server = WebServer(modules=modules.MODULE_MAP, work_dir=str(tmp_path), data_dir=str(tmp_path / 'data'))
    monkeypatch.setattr(server, 'queue_message', lambda _value: None)
    monkeypatch.setattr(server, '_record_optimization_observations', lambda *_args, **_kwargs: [])
    graph = {**_graph(), 'sid': 'test-cuda-dispatch'}
    controls = {**loaded.values, 'device': 'cuda:0', 'offload_mode': 'model_cpu', 'auto_offload': True,
                'reviewed_variant': joined.PAIRS[1][1], 'attention_backend': 'inherit'}
    graph['nodes']['load']['params'] = {key: {'value': value} for key, value in controls.items()}
    graph['nodes']['sample']['params'].update(width={'value': 512}, height={'value': 512})
    graph['nodes']['preview']['params'].update(device={'value': 'cuda:0'}, export={'value': '0'})
    images = []
    try:
        for seed in (91, 92):
            graph['nodes']['sample']['params']['seed']['value'] = seed
            server.current_task = {'task_id': f'unit-{seed}', 'sid': graph['sid'], 'status': 'running', 'progress': 0}
            server._execute_graph(deepcopy(graph))
            loader = server.node_cache['load']
            assert loader._loader_diagnostics['offload']['mode'] == 'model_cpu'
            assert 'preview' in server.node_cache
            result = server.node_cache['decode'].output['images']
            image = np.asarray(result[0] if isinstance(result, list) else result)
            assert image.shape == (512, 512, 3) and image.std() > 0
            images.append(image)
            if seed == 92:
                assert loader._cache_reason == 'unchanged_inputs'
        assert not np.array_equal(*images)
    finally:
        server.node_cache.clear()
        memory_manager.cache.clear()
