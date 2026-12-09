"""Run-scoped SDPA evidence, including a no-download Diffusers graph."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from modiff.attention_observation import observe_denoiser, observe_node


class Attention(torch.nn.Module):
    def forward(self, value):
        return F.scaled_dot_product_attention(value, value, value)


def test_only_first_denoiser_forward_is_observed():
    denoiser = Attention()
    pipe = SimpleNamespace(transformer=denoiser)
    node = SimpleNamespace()
    task = {'task_id': 'origin', 'runtimeHints': {'verifyAttention': True}}
    query = torch.randn(1, 2, 8, 16)
    with observe_node(task, 'sample', node, 'modules.DiffusersVideo'), observe_denoiser(pipe):
        # An encoder call and the second sampling forward must stay outside
        # the recorded scope.
        Attention()(query)
        with sdpa_kernel(SDPBackend.MATH):
            traced = denoiser(query)
        denoiser(query)
    with sdpa_kernel(SDPBackend.MATH):
        assert torch.equal(traced, denoiser(query))
    assert task['attentionObservations'] == [{
        'nodeId': 'sample', 'stage': 'denoiser', 'component': 'transformer', 'requested': 'inherit',
        'providers': ['_native_math'], 'coverage': 'first_forward', 'status': 'observed',
    }]
    assert not denoiser._forward_hooks and not denoiser._forward_pre_hooks


def test_failed_or_opaque_forward_and_nested_profiler_never_claim_provider():
    task = {'task_id': 'opaque', 'runtimeHints': {'verifyAttention': True}}
    pipe = SimpleNamespace(transformer=torch.nn.Identity())
    with observe_node(task, 'sample', SimpleNamespace(), 'modules.ModularDiffusers'), observe_denoiser(pipe):
        pipe.transformer(torch.ones(1))
    row, = task['attentionObservations']
    assert (row['status'], row['coverage'], row['providers']) == ('unverified', 'first_forward', [])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as outer:
        with observe_node(task, 'nested', SimpleNamespace(), 'modules.ModularDiffusers'), observe_denoiser(pipe):
            pipe.transformer(torch.ones(1))
    assert outer.key_averages()
    assert task['attentionObservations'][1]['coverage'] == 'none'
    with pytest.raises(InterruptedError):
        with observe_node(task, 'failure', SimpleNamespace(), 'modules.ModularDiffusers'), observe_denoiser(pipe):
            pipe.transformer(torch.ones(1))
            raise InterruptedError()
    assert len(task['attentionObservations']) == 2
    assert not pipe.transformer._forward_hooks and not pipe.transformer._forward_pre_hooks


def test_shape_specific_strict_failure_preserves_the_upstream_reason():
    pipe = SimpleNamespace(transformer=Attention())
    pipe.transformer._modiff_requested_attention = '_native_flash'
    with pytest.raises(ValueError, match='attn_mask') as error:
        with observe_denoiser(pipe):
            raise ValueError('`attn_mask` is not supported for native flash attention')
    assert error.value.modiff_error_code == 'attention_provider_unavailable'
    with pytest.raises(RuntimeError) as error:
        with observe_denoiser(pipe):
            raise RuntimeError('CUDA out of memory')
    assert not hasattr(error.value, 'modiff_error_code')


def test_exact_reuse_of_real_local_diffusers_result_links_to_original_task():
    from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel
    import modules as module_registry
    from modiff.server import WebServer
    from modules.DiffusersImage.main import UnconditionalGenerate

    model = UNet2DModel(sample_size=8, in_channels=3, out_channels=3, down_block_types=('DownBlock2D',),
                        up_block_types=('UpBlock2D',), block_out_channels=(8,), layers_per_block=1,
                        norm_num_groups=2, attention_head_dim=4)
    pipeline = DDPMPipeline(unet=model.eval(), scheduler=DDPMScheduler(num_train_timesteps=4))
    pipeline.set_progress_bar_config(disable=True)
    server = object.__new__(WebServer)
    server.modules = module_registry.MODULE_MAP
    server.node_cache = {'owner': SimpleNamespace(output={'pipeline': pipeline}, _has_changed=False),
                         'sample': UnconditionalGenerate('sample')}
    server.queue_message = lambda *_: None
    server.recent_tasks, server.queued_tasks, server.task_graphs = [], {}, {}
    server._studio_outputs_for_run = lambda *_: []
    graph_node = {'module': 'modules.DiffusersImage', 'action': 'UnconditionalGenerate', 'params': {
        'pipeline': {'sourceId': 'owner', 'sourceKey': 'pipeline'}, 'seed': {'value': 7},
        'num_inference_steps': {'value': 1},
    }}

    def run(task_id, verify):
        server.current_task = {'task_id': task_id, 'runtimeHints': {'verifyAttention': verify}}
        server.execute_node('sample', graph_node, 'test', quiet=True)
        server._record_terminal_task('completed')
        server.current_task = None
        response = asyncio.run(server.get_run(SimpleNamespace(match_info={'task_id': task_id})))
        return json.loads(response.body)['task']

    ordinary = run('ordinary', False)
    assert 'attentionObservations' not in ordinary
    cached, = run('reuse', True)['attentionObservations']
    assert (cached['status'], cached['sourceTaskId'], cached['providers']) == ('cached', 'ordinary', [])
    graph_node['params']['seed']['value'] = 8
    fresh, = run('fresh', True)['attentionObservations']
    assert fresh['status'] == 'observed' and fresh['component'] == 'unet'
    assert fresh['providers'] and fresh['coverage'] == 'first_forward'
    newer, = run('reuse-again', False)['attentionObservations']
    assert newer['status'] == 'cached' and newer['sourceTaskId'] == 'fresh'


@pytest.mark.parametrize('model', ['StableDiffusionPipeline', 'StableDiffusionXLModularPipeline',
                                   'SanaSprintPipeline', 'SanaSprintImg2ImgPipeline'])
def test_known_legacy_model_refuses_before_weight_resolution(model, monkeypatch):
    from modules.DiffusersRuntime import main as runtime
    monkeypatch.setattr(runtime, 'native_flash_attention_available', lambda _: True)
    with pytest.raises(runtime.AttentionProviderUnavailable, match='without a Diffusers backend selector'):
        runtime.require_attention_backend('_native_flash', device='cuda:0', model_type=model)
    runtime.require_attention_backend('auto', device='cpu', model_type=model)


def test_unavailable_flash_precedes_qwen_disk_budget_and_owner_eviction(monkeypatch):
    from modiff.server import WebServer
    from modules.DiffusersRuntime import main as runtime
    from modules.ModularDiffusers import loaders

    monkeypatch.setattr(runtime, 'native_flash_attention_available', lambda _: False)
    def unexpected(*args, **kwargs):
        pytest.fail('An impossible required provider reached an artifact or capacity check.')

    node = loaders.ModelsLoader('owner')
    node._active_artifact_verification = SimpleNamespace(check=unexpected)
    monkeypatch.setattr(node, '_effective_builtin_selector', unexpected)
    monkeypatch.setattr(loaders, '_prepare_ssd_weight_loading', unexpected)
    settings = dict(model_type='QwenImageModularPipeline', repo_id={'source': 'hub', 'value': 'Qwen/Qwen-Image'},
                    device='cuda:0', dtype=torch.bfloat16, attention_backend='_native_flash', weight_loading_mode='ssd_stream')
    for entry in (node, node.execute):
        with pytest.raises(runtime.AttentionProviderUnavailable, match='Native flash SDPA'):
            entry(**settings)
    server = object.__new__(WebServer)
    server.node_cache = {'owner': node}
    with pytest.raises(runtime.AttentionProviderUnavailable, match='Native flash SDPA'):
        server._prepare_native_owner_runtime_policies({'owner': settings}, 'test', resolved=True)
    assert server.node_cache['owner'] is node


def test_denoiser_requirement_preserves_all_processor_values_on_failure(monkeypatch):
    from modules.DiffusersRuntime import main as runtime
    monkeypatch.setattr(runtime, 'native_cudnn_attention_available', lambda _: True)

    class Component:
        def __init__(self, broken=False):
            self.processor = SimpleNamespace(_attention_backend='native')
            self.broken = broken

        def modules(self):
            return [self]

        def set_attention_backend(self, value):
            self.processor._attention_backend = value
            if self.broken:
                raise RuntimeError('second expert cannot accept provider')

    pipeline = SimpleNamespace(transformer=Component(), transformer_2=Component(broken=True),
                               controlnet=SimpleNamespace())
    with pytest.raises(RuntimeError, match='second expert cannot accept provider'):
        runtime.apply_attention_backend(pipeline, '_native_cudnn')
    for component in (pipeline.transformer, pipeline.transformer_2):
        assert component.processor._attention_backend == 'native'
        assert not hasattr(component, '_modiff_requested_attention')
    pipeline.transformer_2.broken = False
    assert runtime.apply_attention_backend(pipeline, '_native_cudnn')['applied'] == ['transformer', 'transformer_2']
    with pytest.raises(runtime.AttentionProviderUnavailable, match='absent'):
        runtime.apply_attention_backend(pipeline, '_native_cudnn', ['transformer', 'unet'])


def test_hub_kernel_client_does_not_authorize_implicitly_fetching_a_binary():
    from modules.DiffusersRuntime import main as runtime
    component = SimpleNamespace(set_attention_backend=lambda *_: pytest.fail('upstream setter must not fetch a kernel'))
    for name in runtime.HUB_ATTENTION_BACKENDS:
        with pytest.raises(runtime.AttentionProviderUnavailable, match='immutable Hub'):
            runtime.apply_attention_backend(SimpleNamespace(transformer=component), name)
    # The separately installed flash-attn library has its own execution path.
    runtime.require_attention_backend('flash')


def test_server_owns_provider_choices_and_transient_verification():
    from modiff.server import WebServer
    from modules.ModularDiffusers.loaders import ModelsLoader
    server = object.__new__(WebServer)
    server._option_descriptors = lambda _name, field: [{'value': value} for value in field['options']]
    exposed = server.describe_node_params({'attention_backend': ModelsLoader.params['attention_backend']})
    assert exposed['attention_backend']['runtimeOptions'] == 'choices'
    assert exposed['attention_backend']['default'] == 'inherit'
    assert server._coerce_runtime_hints({'verifyAttention': True})['verifyAttention'] is True
    with pytest.raises(ValueError, match='boolean'):
        server._coerce_runtime_hints({'verifyAttention': 'true'})


def test_host_counters_keep_windows_commit_distinct_from_ram_and_linux_swap(monkeypatch):
    import psutil
    from modiff import hardware
    from modiff.attention_observation import host_resource_measurement, sample_host_resources
    snapshot = {'source': 'GlobalMemoryStatusEx', 'available_bytes': 256, 'page_file_available_bytes': 700}
    monkeypatch.setattr(hardware, 'system_memory_snapshot', lambda: snapshot)
    monkeypatch.setattr(psutil, 'Process', lambda: SimpleNamespace(io_counters=lambda: SimpleNamespace(read_bytes=137)))
    assert sample_host_resources() == {'physicalAvailable': 256, 'commitAvailable': 700, 'processReadBytes': 137}
    snapshot['source'] = '/proc/meminfo'
    assert 'commitAvailable' not in sample_host_resources()
    assert host_resource_measurement({}, {}) == {}
    assert host_resource_measurement({'processReadBytes': 1}, {'processReadBytes': 0}) == {}


@pytest.mark.parametrize('verify', [False, True])
@pytest.mark.parametrize('sampled_memory', [
    {},
    {'memoryPeakMethod': 'mps-periodic-samples-v1', 'memorySampleCount': 2,
     'memorySampleIntervalMs': 50, 'sampledPeakAllocatedBytes': 128, 'sampledPeakDriverAllocatedBytes': 512},
], ids=['elapsed-only', 'sampled-accelerator'])
def test_optional_run_host_measurements_stay_outside_qualification(tmp_path, monkeypatch, verify, sampled_memory):
    from modiff import attention_observation
    from modiff.server import WebServer
    samples = Mock(side_effect=[{'physicalAvailable': 1000, 'commitAvailable': 5000, 'processReadBytes': 10},
                                {'physicalAvailable': 1200, 'commitAvailable': 4000, 'processReadBytes': 30}])
    monkeypatch.setattr(attention_observation, 'sample_host_resources', samples)
    server = WebServer(modules={'unit': {}}, work_dir=str(tmp_path), data_dir=str(tmp_path))
    server.current_task = {'task_id': 'test-host-counters', 'progress': 0}
    server.interrupt_flag = False
    messages = []
    server.queue_message = messages.append
    server.execute_node = lambda *_args, **_kwargs: None
    server._runtime_fingerprint = lambda: {'fingerprint': 'test'}
    server._reset_runtime_measurement = Mock()
    server._runtime_measurement = lambda **_kwargs: {'elapsedSeconds': 1}
    server._finish_mps_memory_sampling = Mock(return_value=sampled_memory)
    success = server._record_auto_resource_success = Mock()
    qualification = server._record_optimization_observations = Mock(return_value=[])
    server._execute_graph({'sid': 'test', 'paths': [['value']], 'nodes': {
        'value': {'module': 'modules.Primitive', 'action': 'Value', 'params': {}}},
        'runtimeHints': {'resourceMode': 'expert', 'verifyAttention': verify}})
    event = next(message for message in messages if message.get('type') == 'graph_completed')
    assert event['runtimeMeasurement'] == server.current_task['runtimeMeasurement']
    expected = {'elapsedSeconds': 1, **sampled_memory}
    assert success.call_args.args[2] == qualification.call_args.args[2] == expected
    assert {k: v for k, v in event['runtimeMeasurement'].items() if k != 'hostResources'} == expected
    if verify:
        assert samples.call_count == 2
        assert event['runtimeMeasurement']['hostResources'] == {
            'physicalAvailableStartBytes': 1000, 'physicalAvailableEndBytes': 1200,
            'commitAvailableStartBytes': 5000, 'commitAvailableEndBytes': 4000, 'processReadBytesDelta': 20,
        }
    else:
        samples.assert_not_called()
        assert 'hostResources' not in event['runtimeMeasurement']
