"""Portable ownership tests for staging packed CUDA weights before the normal CPU offload hook."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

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


@pytest.fixture
def switch_case(monkeypatch):
    from diffusers.modular_pipelines import components_manager as sdk

    # The actual Diffusers strategy chooses owners using these measured sizes.
    # Only the free-device query and the eventual packed transfer are simulated.
    monkeypatch.setattr(sdk, 'TorchDeviceBackend', lambda _: SimpleNamespace(mem_get_info=lambda: (100, 200)))
    manager = sdk.ComponentsManager()
    manager.enable_auto_cpu_offload(device='cpu', memory_reserve_margin=0)
    original = manager._offload_strategy
    staged = Mock()
    monkeypatch.setattr(handoff, 'prepare_quantized_cpu_handoff', staged)

    def entry(name, size, hook_type=sdk.CustomOffloadHook):
        model = torch.nn.Linear(1, 1)
        model.get_memory_footprint = lambda: size
        model.hf_quantizer = SimpleNamespace(quantization_config=object())
        hook = hook_type(execution_device='cpu', offload_strategy=original)
        wrapped = sdk.UserCustomOffloadHook(name, model, hook)
        wrapped.attach()
        manager.model_hooks.append(wrapped)
        return wrapped

    def request(entries, size=110):
        return dict(hooks=entries, model_id='incoming',
                    model=SimpleNamespace(get_memory_footprint=lambda: size), execution_device=torch.device('cpu'))

    return SimpleNamespace(sdk=sdk, manager=manager, original=original, entry=entry, request=request, staged=staged)


def test_switch_leaves_selection_order_and_final_dense_transfers_to_the_native_strategy(switch_case):
    case = switch_case
    first, small, last = [case.entry(name, size) for name, size in [('decoder', 6), ('aux', 2), ('encoder', 4)]]
    entries = [first, small, last]
    expected = case.original(**case.request(entries))
    assert expected == [first, last]
    assert handoff.install_quantized_switch_handoff(case.manager, [entry.model for entry in entries])
    for entry in entries:
        entry.offload = Mock(wraps=entry.offload)

    assert first.hook.offload_strategy(**case.request(entries)) == expected
    assert [call.args[0] for call in case.staged.call_args_list] == [first.model, last.model]
    for call, entry in zip(case.staged.call_args_list, expected):
        assert call.kwargs == dict(quantization_config=entry.model.hf_quantizer.quantization_config,
                                   offload_mode='model_cpu', manager=case.manager, active_hook=entry.hook)
    assert all(entry.model._hf_hook is entry.hook and entry.offload.call_count == 0 for entry in entries)
    case.staged.reset_mock()
    assert first.hook.offload_strategy(**case.request(entries, size=10)) == []
    case.staged.assert_not_called()


@pytest.mark.parametrize('reason', ['empty', 'disabled', 'custom', 'subclass'])
def test_runtime_switch_keeps_existing_strategy_when_ineligible(switch_case, reason):
    case = switch_case
    outgoing = case.entry('outgoing', 2)
    if reason == 'custom':
        case.manager.set_offload_strategy(lambda **kwargs: [])
    elif reason == 'subclass':
        class CustomStrategy(case.sdk.AutoOffloadStrategy):
            pass
        case.manager.set_offload_strategy(CustomStrategy())
    elif reason == 'disabled':
        case.manager._auto_offload_enabled = False
    strategy = case.manager._offload_strategy
    assert not handoff.install_quantized_switch_handoff(case.manager, [] if reason == 'empty' else [outgoing.model])
    assert case.manager._offload_strategy is strategy
    assert outgoing.hook.offload_strategy is strategy


@pytest.mark.parametrize('reason', ['unadmitted', 'detached', 'hook_subclass'])
def test_selected_owner_needs_its_original_admission_and_attached_native_hook(switch_case, reason):
    case = switch_case

    class CustomHook(case.sdk.CustomOffloadHook):
        pass

    outgoing = case.entry('outgoing', 20, CustomHook if reason == 'hook_subclass' else case.sdk.CustomOffloadHook)
    admitted = torch.nn.Linear(1, 1) if reason == 'unadmitted' else outgoing.model
    assert handoff.install_quantized_switch_handoff(case.manager, [admitted])
    if reason == 'detached':
        outgoing.remove()
    assert case.manager._offload_strategy(**case.request([outgoing])) == [outgoing]
    case.staged.assert_not_called()


@pytest.mark.parametrize('repair_fails', [False, True])
def test_runtime_switch_repairs_only_failed_owner_and_preserves_initial_error(switch_case, repair_fails):
    case = switch_case
    broken = case.entry('broken', 12)
    unused = case.entry('unused', 4)
    assert handoff.install_quantized_switch_handoff(case.manager, [broken.model, unused.model])
    error = RuntimeError('packed transfer failed')
    case.staged.side_effect = error
    broken.offload = Mock(wraps=broken.offload, side_effect=RuntimeError('repair failed') if repair_fails else None)
    unused.offload = Mock()

    with pytest.raises(RuntimeError) as caught:
        case.manager._offload_strategy(**case.request([broken, unused]))
    assert caught.value is error
    assert case.manager._offload_strategy is case.original
    assert broken.hook.offload_strategy is case.original
    broken.offload.assert_called_once_with()
    unused.offload.assert_not_called()
    if repair_fails:
        assert broken.model._modiff_modular_runtime_policy == {'configuration_failed': True}
        assert any('repair failed' in note for note in error.__notes__)
    else:
        assert not hasattr(broken.model, '_modiff_modular_runtime_policy')


def test_runtime_move_only_exempts_the_exact_hook_on_the_outgoing_root(cuda_calls):
    model = torch.nn.Sequential(Linear4bit())
    model._hf_hook = active = object()
    model[0]._hf_hook = active
    assert handoff._move_packed_leaves(model, Linear4bit, torch, 128, active_hook=active) is None
    del model[0]._hf_hook
    assert handoff._move_packed_leaves(model, Linear4bit, torch, 128, active_hook=object()) is None
    assert not cuda_calls
    assert handoff._move_packed_leaves(model, Linear4bit, torch, 128, active_hook=active) == torch.device('cuda:0')


def test_native_cache_context_leaves_an_empty_registry_after_sampling(cuda_calls):
    from diffusers.models.cache_utils import CacheMixin
    from diffusers.hooks.hooks import HookRegistry, ModelHook

    model = torch.nn.Sequential(Linear4bit())
    with CacheMixin.cache_context(model, 'cond'):
        pass
    assert type(model._diffusers_hook) is HookRegistry
    child = HookRegistry.check_if_exists_or_initialize(model[0])
    child.register_hook(ModelHook(), 'live_hook')
    assert move(model) is None
    assert not cuda_calls
    child.remove_hook('live_hook')
    model[0]._diffusers_hook = SimpleNamespace(hooks={}, _hook_order=[], _fn_refs=[])
    assert move(model) is None
    model[0]._diffusers_hook = model._diffusers_hook
    assert move(model) is None
    model[0]._diffusers_hook = child
    assert move(model) == torch.device('cuda:0')


@pytest.mark.parametrize('case_name', ['resident_decoder', 'different_graph', 'replaced_strategy',
                                       'detached', 'ineligible_transfer', 'disabled', 'dense_failure'])
def test_sample_completion_releases_only_its_admitted_denoiser(switch_case, cuda_calls, case_name):
    case = switch_case
    denoiser = case.entry('sampler', 90)
    decoder = case.entry('already_resident_decoder', 1)
    other = case.entry('other_graph_sampler', 80)
    owners = [denoiser.model, other.model]
    assert handoff.install_quantized_switch_handoff(case.manager, owners)
    denoiser.offload = Mock(wraps=denoiser.offload)
    decoder.offload = Mock()
    other.offload = Mock()
    case.staged.return_value = None if case_name == 'ineligible_transfer' else torch.device('cuda:0')
    pipeline = SimpleNamespace(transformer=denoiser.model, vae=decoder.model)
    if case_name == 'different_graph':
        pipeline.transformer = torch.nn.Linear(1, 1)
    elif case_name == 'replaced_strategy':
        case.manager.set_offload_strategy(lambda **kwargs: [])
    elif case_name == 'disabled':
        case.manager._auto_offload_enabled = False
    elif case_name == 'detached':
        denoiser.remove()
    elif case_name == 'dense_failure':
        denoiser.offload.side_effect = RuntimeError('dense transfer failed')
        with pytest.raises(RuntimeError, match='dense transfer failed'):
            handoff.release_sampled_quantized_denoisers(case.manager, pipeline)
        assert denoiser.model._modiff_modular_runtime_policy == {'configuration_failed': True}
        assert case.manager._offload_strategy is case.original
        other.offload.assert_not_called()
        decoder.offload.assert_not_called()
        return
    handoff.release_sampled_quantized_denoisers(case.manager, pipeline)
    if case_name == 'resident_decoder':
        denoiser.offload.assert_called_once_with()
        assert denoiser.model._hf_hook is denoiser.hook
        assert cuda_calls == ['empty_cache']
    else:
        denoiser.offload.assert_not_called()
        assert not cuda_calls
    other.offload.assert_not_called()
    decoder.offload.assert_not_called()
