"""Portable ownership tests for staging packed CUDA weights before the normal CPU offload hook."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from modiff import quantized_cpu_handoff as handoff


class LogicalCudaParameter(torch.nn.Parameter):
    """Real CPU storage and aliases, with a simulated placement for this CUDA scheduling test."""

    @property
    def device(self):
        return getattr(self, 'logical_device', torch.device('cuda:0'))

    def to(self, *args, **kwargs):
        device = kwargs.get('device', args[0] if args else None)
        if device is not None:
            device = torch.device(device)
            if getattr(self, 'fail_transfer', False):
                raise RuntimeError('packed transfer failed')
            self.logical_device = device
            state = getattr(self, 'quant_state', None)
            if state is not None:
                fault = getattr(self, 'transfer_fault', None)
                for group in (state, state.state2):
                    group.absmax.to(device=device)
                    if fault != 'misplaced_scale' or group is not state.state2:
                        group.code.to(device=device)
                state.offset.to(device=device)
                if fault == 'lost_state':
                    self.quant_state = None
                elif fault == 'lost_nested':
                    state.state2 = None
                elif fault == 'lost_absmax':
                    state.absmax = None
        return self


def scale():
    return LogicalCudaParameter(torch.ones(2), requires_grad=False)


class Linear4bit(torch.nn.Module):
    def __init__(self, backing=None):
        super().__init__()
        data = torch.arange(64, dtype=torch.uint8) if backing is None else backing
        self.weight = LogicalCudaParameter(data, requires_grad=False)
        self.weight.bnb_quantized = True
        self.weight.quant_type = 'nf4'
        self.weight.quant_state = SimpleNamespace(
            nested=True, quant_type='nf4', absmax=scale(), code=scale(), offset=scale(),
            state2=SimpleNamespace(absmax=scale(), code=scale()),
        )
        self.weight.compress_statistics = True
        self.register_parameter('bias', None)


@pytest.fixture
def cuda_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, 'device', lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: calls.append('empty_cache'))
    return calls


def move(model, batch_bytes=128):
    return handoff._move_packed_leaves(model, Linear4bit, torch, batch_bytes)


def test_moves_original_packed_values_in_batches_and_leaves_native_hook_installation_to_caller(cuda_calls):
    model = torch.nn.Sequential(*(Linear4bit() for _ in range(5)))
    before = [leaf.weight.detach().clone() for leaf in model]
    target = move(model)
    assert target == torch.device('cuda:0')
    assert 2 <= len(cuda_calls) <= 4
    for leaf, original in zip(model, before):
        assert leaf.weight.device.type == 'cpu'
        assert torch.equal(leaf.weight, original)
        assert leaf.weight.bnb_quantized
        assert leaf.weight.quant_state.nested
        assert not hasattr(leaf, '_hf_hook')


@pytest.mark.parametrize('shared', ['same_weight', 'weight_view', 'same_bias', 'bias_view', 'buffer_view', 'module'])
def test_shared_parameters_storage_and_module_paths_stay_with_the_native_manager(shared, cuda_calls):
    first, second, independent = Linear4bit(), Linear4bit(), Linear4bit()
    model = torch.nn.ModuleList([first, second, independent])
    if shared == 'same_weight':
        second.weight = first.weight
    elif shared == 'weight_view':
        backing = torch.arange(128, dtype=torch.uint8)
        model[0] = first = Linear4bit(backing[:64])
        model[1] = second = Linear4bit(backing[32:96])
    elif shared in {'same_bias', 'bias_view'}:
        backing = torch.zeros(8)
        first.bias = LogicalCudaParameter(backing[:4], requires_grad=False)
        second.bias = first.bias if shared == 'same_bias' else LogicalCudaParameter(backing[2:6], requires_grad=False)
    elif shared == 'buffer_view':
        alias = LogicalCudaParameter(first.weight.detach()[2:], requires_grad=False)
        model.register_buffer('outside_leaf', alias)
    else:
        model.add_module('alias', first)

    assert move(model) == torch.device('cuda:0')
    assert independent.weight.device.type == 'cpu'
    assert first.weight.device.type == 'cuda'
    if shared in {'same_weight', 'weight_view', 'same_bias', 'bias_view'}:
        assert second.weight.device.type == 'cuda'


@pytest.mark.parametrize('reason', ['subclass', 'layer_to', 'layer_apply', 'hook', 'unpacked', 'fp4', 'already_cpu'])
def test_special_or_ineligible_leaves_are_never_moved_early(reason, cuda_calls):
    class Derived(Linear4bit):
        pass

    leaf = Derived() if reason == 'subclass' else Linear4bit()
    if reason in {'layer_to', 'layer_apply'}:
        def unexpected(*args, **kwargs):
            raise AssertionError('special layer method was invoked by the handoff')

        setattr(leaf, 'to' if reason == 'layer_to' else '_apply', unexpected)
    elif reason == 'hook':
        leaf._hf_hook = object()
    elif reason == 'unpacked':
        leaf.weight.bnb_quantized = False
    elif reason == 'fp4':
        leaf.weight.quant_type = 'fp4'
    elif reason == 'already_cpu':
        leaf.weight.logical_device = torch.device('cpu')

    assert move(torch.nn.Sequential(leaf)) is None
    assert not cuda_calls


def test_native_transfer_exception_survives_for_the_loader_to_report(cuda_calls):
    leaf = Linear4bit()
    leaf.weight.fail_transfer = True
    with pytest.raises(RuntimeError, match='packed transfer failed'):
        move(torch.nn.Sequential(leaf))
    assert leaf.weight.device.type == 'cuda'


@pytest.mark.parametrize('fault', ['lost_state', 'lost_nested', 'lost_absmax', 'misplaced_scale'])
def test_a_cpu_weight_with_lost_or_misplaced_nf4_statistics_cannot_be_registered(fault, cuda_calls):
    leaf = Linear4bit()
    leaf.weight.transfer_fault = fault
    with pytest.raises(RuntimeError, match='NF4|quantization state|CPU'):
        move(torch.nn.Sequential(leaf))


@pytest.mark.parametrize('shared', ['quant_state', 'nested_state'])
def test_shared_quantization_state_is_left_on_the_original_device(shared, cuda_calls):
    first, second = Linear4bit(), Linear4bit()
    if shared == 'quant_state':
        second.weight.quant_state = first.weight.quant_state
    else:
        first.weight.quant_state.state2 = second.weight.quant_state.state2 = object()
    assert move(torch.nn.Sequential(first, second)) is None
    assert not cuda_calls


@pytest.mark.parametrize('case', [
    'eligible', 'linux', 'rocm', 'no_cuda', 'no_quantization', 'other_quantizer', 'fp4',
    'eight_bit', 'resident', 'sequential', 'manager_disabled', 'manager_cpu', 'no_quantizer',
    'unreviewed_model', 'split_devices', 'dense_component', 'other_owner_leaf', 'other_owner_view',
    'other_owner_quant_state',
])
def test_only_the_windows_cuda_native_nf4_model_offload_route_stages(case, cuda_calls, monkeypatch):
    class NativeComponent(torch.nn.Sequential):
        pass

    NativeComponent.__module__ = 'diffusers.models' if case != 'unreviewed_model' else 'user_extension'
    leaves = (torch.nn.Linear(2, 2),) if case == 'dense_component' else (Linear4bit(), Linear4bit())
    model = NativeComponent(*leaves)
    config = SimpleNamespace(quant_method='other' if case == 'other_quantizer' else 'bitsandbytes',
                             load_in_4bit=case != 'eight_bit', bnb_4bit_quant_type='fp4' if case == 'fp4' else 'nf4')
    model.hf_quantizer = None if case == 'no_quantizer' else SimpleNamespace(quantization_config=config)
    manager = SimpleNamespace(_auto_offload_enabled=case != 'manager_disabled',
                              _auto_offload_device=torch.device('cpu' if case == 'manager_cpu' else 'cuda:0'))
    if case.startswith('other_owner_'):
        other = Linear4bit()
        if case == 'other_owner_leaf':
            other = model[0]
        elif case == 'other_owner_view':
            other.weight = LogicalCudaParameter(model[0].weight.detach()[1:], requires_grad=False)
        else:
            other.weight.quant_state = model[0].weight.quant_state
        manager.components = {'preexisting': other}
    monkeypatch.setattr(sys, 'platform', 'linux' if case == 'linux' else 'win32')
    monkeypatch.setattr(torch.version, 'hip', '7.2' if case == 'rocm' else None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: case != 'no_cuda')
    monkeypatch.setitem(sys.modules, 'bitsandbytes.nn', SimpleNamespace(Linear4bit=Linear4bit))
    if case == 'split_devices':
        model[1].weight.logical_device = torch.device('cuda:1')
    mode = {'resident': 'none', 'sequential': 'sequential_cpu'}.get(case, 'model_cpu')
    staged = handoff.prepare_quantized_cpu_handoff(
        model, quantization_config=None if case == 'no_quantization' else config, offload_mode=mode, manager=manager,
    )
    assert staged == (torch.device('cuda:0') if case == 'eligible' else None)
    assert bool(cuda_calls) == (case == 'eligible')


def test_finish_releases_only_for_a_successful_staging_device(cuda_calls):
    handoff.finish_quantized_cpu_handoff(None)
    assert not cuda_calls
    handoff.finish_quantized_cpu_handoff(torch.device('cuda:0'))
    assert cuda_calls == ['empty_cache']


def test_cleanup_restores_custom_strategy_if_native_removal_rebuilt_enabled_hooks():
    from unittest.mock import Mock

    owner = torch.nn.Linear(2, 2)
    strategy = object()
    manager = Mock(_auto_offload_enabled=True, _offload_strategy=strategy)
    pipeline = SimpleNamespace(transformer=owner, _components_manager=manager)

    def unload(*, names):
        assert names == ['transformer']
        pipeline.transformer = None
        manager._offload_strategy = object()

    pipeline.unload_components = unload
    handoff.discard_failed_cpu_handoff(pipeline, 'transformer', owner, 'cuda:0', strategy)
    manager.enable_auto_cpu_offload.assert_not_called()
    manager.set_offload_strategy.assert_called_once_with(strategy)
