"""Required adapter ownership tests; mocked file receipt is not artifact qualification."""
from dataclasses import replace
import gc
from types import SimpleNamespace
from unittest import mock
import weakref

import pytest
import torch
from peft import LoraConfig, get_peft_model

from modiff import auxiliary_lora
from modiff import joint_av_model_adapters as adapters


def selection(workflow='t2va'):
    return adapters.required_joint_av_adapter(adapters.PIKA_PIPELINE,
        adapters.PIKA_REPOSITORY, adapters.PIKA_REVISION, workflow)


class Component(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(4, 4))

    def active_adapters(self):
        return self.network.active_adapters


class Pipeline:
    def __init__(self, contract):
        self.contract = contract
        self.transformer = Component() if contract.component == 'transformer' else None
        self.transformer_ref = Component() if contract.component == 'transformer_ref' else None
        self.loads = []
        self.activations = []
        self.inventory = {}
        self._collection = 'pika-owner'
        self._components_manager = SimpleNamespace(
            components={'actual-component': self.component},
            collections={self._collection: {'actual-component'}},
        )

    def get_list_adapters(self):
        return self.inventory

    def get_active_adapters(self):
        return self.component.active_adapters()

    @property
    def component(self):
        return getattr(self, self.contract.component)

    def load_lora_weights(self, directory, **kwargs):
        self.loads.append((directory, kwargs))
        self.component.network = get_peft_model(self.component.network,
            LoraConfig(r=128, lora_alpha=128, target_modules=['0']), adapter_name=adapters.ADAPTER_NAME)
        self.inventory = {self.contract.component: [adapters.ADAPTER_NAME]}

    def set_adapters(self, names, weights):
        self.activations.append((names, weights))


@pytest.fixture
def prepared(monkeypatch, tmp_path):
    monkeypatch.setattr(adapters, '_require_runtime', lambda pipeline: None)
    monkeypatch.setattr(adapters, '_validate_schedulers', lambda pipeline: None)
    contract = selection()
    resolved = auxiliary_lora.ResolvedLoraDescriptor('descriptor-digest', 'hub',
        adapters.PIKA_REPOSITORY, adapters.PIKA_REVISION, tmp_path, 'adapter.safetensors',
        contract.sha256, adapters.ADAPTER_NAME, 1.0, None, {}, contract.weight_name)
    monkeypatch.setattr(auxiliary_lora, 'resolve_lora_descriptor', lambda descriptor: resolved)
    return {}, resolved


def test_declaration_lookup_is_exact_and_does_not_grant_other_models_an_adapter():
    assert selection('t2va') == selection('fl2va')
    assert selection('ref2va').component == 'transformer_ref'
    assert selection('ref2va').sha256 != selection().sha256
    assert adapters.required_joint_av_adapter('MiniMaxH3ModularPipeline', None, None, None) is None
    for repository, revision, workflow in [
        ('other/model', adapters.PIKA_REVISION, 't2va'),
        (adapters.PIKA_REPOSITORY, 'main', 't2va'),
        (adapters.PIKA_REPOSITORY, adapters.PIKA_REVISION, 'other'),
    ]:
        with pytest.raises(ValueError):
            adapters.required_joint_av_adapter(adapters.PIKA_PIPELINE, repository, revision, workflow)


def test_apply_uses_official_file_api_once_and_keeps_fixed_scale(prepared):
    pipeline = Pipeline(selection())
    result = adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    assert result == (prepared[1],)
    assert pipeline.loads == [(str(prepared[1].load_directory), dict(weight_name='adapter.safetensors',
        adapter_name=adapters.ADAPTER_NAME, use_safetensors=True, local_files_only=True,
        low_cpu_mem_usage=True, load_into_transformer_ref=False))]
    assert pipeline.activations == [([adapters.ADAPTER_NAME], [1.0])]
    adapters.require_applied_model_adapter(pipeline.component, selection())
    adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    assert len(pipeline.loads) == len(pipeline.activations) == 1


def test_reference_adapter_routes_only_into_reference_partition(prepared, monkeypatch):
    contract = selection('ref2va')
    resolved = replace(prepared[1], content_sha256=contract.sha256, artifact_weight_name=contract.weight_name)
    monkeypatch.setattr(auxiliary_lora, 'resolve_lora_descriptor', lambda descriptor: resolved)
    pipeline = Pipeline(contract)
    adapters.apply_required_model_adapter(pipeline, contract, ({}, resolved))
    assert pipeline.loads[0][1]['load_into_transformer_ref'] is True
    adapters.require_applied_model_adapter(pipeline.component, contract)
    with pytest.raises(ValueError, match='binding'):
        adapters.require_applied_model_adapter(pipeline.component, selection())


@pytest.mark.parametrize('ownership', ['shared', 'foreign', 'unregistered', 'missing-manager'])
def test_first_adapter_injection_requires_exclusive_registered_owner(prepared, ownership):
    pipeline = Pipeline(selection())
    manager = pipeline._components_manager
    if ownership == 'shared':
        manager.collections['another-owner'] = {'actual-component'}
    elif ownership == 'foreign':
        pipeline._collection = 'another-owner'
    elif ownership == 'unregistered':
        manager.components.clear()
    else:
        pipeline._components_manager = None
    with pytest.raises(ValueError, match='exclusively owned'):
        adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    assert not pipeline.loads
    assert not pipeline.activations
    assert not hasattr(pipeline.component.network, 'peft_config')


def test_bound_component_reuse_does_not_mutate_a_later_shared_owner(prepared):
    pipeline = Pipeline(selection())
    adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    pipeline._components_manager.collections['stage-owner'] = {'actual-component'}
    adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    assert len(pipeline.loads) == len(pipeline.activations) == 1


def test_missing_foreign_and_changed_adapter_state_fail_closed(prepared):
    pipeline = Pipeline(selection())
    with pytest.raises(ValueError, match='binding'):
        adapters.require_applied_model_adapter(pipeline.component, selection())
    pipeline.inventory = {'transformer': ['foreign']}
    with pytest.raises(ValueError, match='foreign'):
        adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    assert not pipeline.loads
    pipeline.inventory = {}
    adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    from peft.tuners.tuners_utils import BaseTunerLayer
    layer = next(layer for layer in pipeline.component.modules() if isinstance(layer, BaseTunerLayer))
    layer.scaling[adapters.ADAPTER_NAME] = 0.0
    with pytest.raises(ValueError, match='scale one'):
        adapters.require_applied_model_adapter(pipeline.component, selection())
    with pytest.raises(ValueError, match='scale one'):
        adapters.apply_required_model_adapter(pipeline, selection(), prepared)


def test_changed_file_receipt_cannot_inject_or_borrow_another_component(prepared, monkeypatch):
    pipeline = Pipeline(selection())
    monkeypatch.setattr(auxiliary_lora, 'resolve_lora_descriptor',
                        lambda descriptor: replace(prepared[1], content_sha256='0' * 64))
    with pytest.raises(ValueError, match='changed'):
        adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    assert not pipeline.loads


def test_weak_receipt_does_not_keep_retired_model_component_alive(prepared):
    pipeline = Pipeline(selection())
    adapters.apply_required_model_adapter(pipeline, selection(), prepared)
    component = weakref.ref(pipeline.component)
    del pipeline
    gc.collect()
    assert component() is None


def test_preflight_uses_existing_bounded_immutable_descriptor_boundary(tmp_path, monkeypatch):
    artifact = tmp_path / 'adapter.safetensors'
    artifact.write_bytes(b'fixture')
    contract = selection()
    resolved = auxiliary_lora.ResolvedLoraDescriptor('fixture', 'hub', adapters.PIKA_REPOSITORY,
        adapters.PIKA_REVISION, tmp_path, artifact.name, contract.sha256, adapters.ADAPTER_NAME,
        1.0, None, {}, contract.weight_name)
    calls = []
    monkeypatch.setattr(auxiliary_lora, 'build_lora_descriptor', lambda **kwargs: calls.append(kwargs) or {})
    monkeypatch.setattr(auxiliary_lora, 'resolve_lora_descriptor', lambda descriptor: resolved)
    with pytest.raises(ValueError, match='byte size'):
        adapters.prepare_required_model_adapter(contract)
    assert calls[0] == dict(selection={'source': 'hub', 'value': adapters.PIKA_REPOSITORY},
        weight_name=contract.weight_name, revision=adapters.PIKA_REVISION,
        expected_sha256=contract.sha256, adapter_name=adapters.ADAPTER_NAME,
        scale=1.0, maximum_weight_bytes=contract.byte_size)


def prepare_loader_preflight(monkeypatch):
    from modules.ModularDiffusers import loaders
    node = loaders.ModelsLoader('required-adapter-loader')
    monkeypatch.setattr(node, '_effective_builtin_selector', lambda **kwargs: (
        {'source': 'hub', 'value': adapters.PIKA_REPOSITORY}, adapters.PIKA_REVISION))
    monkeypatch.setattr(node, '_preflight_reviewed_builtin_selection', lambda **kwargs: (
        'hub', adapters.PIKA_REPOSITORY, adapters.PIKA_REVISION, 'modular_model_index.json', {}))
    monkeypatch.setattr(loaders, '_reviewed_builtin_workflow_id', lambda model, workflow: workflow)
    return node


def test_loader_revalidates_missing_required_bytes_before_any_cache_reuse(monkeypatch):
    from modiff.NodeBase import NodeBase
    node = prepare_loader_preflight(monkeypatch)
    monkeypatch.setattr(adapters, 'prepare_required_model_adapter',
                        mock.Mock(side_effect=FileNotFoundError('not installed')))
    with mock.patch.object(NodeBase, '__call__') as cached:
        with pytest.raises(FileNotFoundError, match='not installed'):
            node._call_checked(model_type=adapters.PIKA_PIPELINE, workflow_id='t2va')
    cached.assert_not_called()


def test_cached_loader_also_requires_actual_active_component_binding(prepared, monkeypatch):
    from modiff.NodeBase import NodeBase
    node = prepare_loader_preflight(monkeypatch)
    node.loader = Pipeline(selection())
    monkeypatch.setattr(adapters, 'prepare_required_model_adapter', lambda selected: prepared)
    with mock.patch.object(NodeBase, '__call__', return_value={'cached': True}) as cached:
        with pytest.raises(ValueError, match='binding'):
            node._call_checked(model_type=adapters.PIKA_PIPELINE, workflow_id='t2va')
        assert cached.call_args.kwargs['_required_model_adapter_identity'] == prepared[1].descriptor_sha256
        adapters.apply_required_model_adapter(node.loader, selection(), prepared)
        assert node._call_checked(model_type=adapters.PIKA_PIPELINE, workflow_id='t2va') == {'cached': True}


def test_loader_rejects_extra_style_adapters_before_loading_or_reusing(monkeypatch):
    from modiff.NodeBase import NodeBase
    node = prepare_loader_preflight(monkeypatch)
    with mock.patch.object(NodeBase, '__call__') as cached:
        with pytest.raises(ValueError, match='extra style adapters'):
            node._call_checked(model_type=adapters.PIKA_PIPELINE, workflow_id='t2va', lora_list=[{}])
    cached.assert_not_called()


@pytest.mark.parametrize('name', ['unet', 'vae', 'controlnet'])
@pytest.mark.parametrize('connected', [{}, object()])
def test_loader_rejects_component_overrides_before_adapter_resolution_or_cache(monkeypatch, name, connected):
    from modiff.NodeBase import NodeBase
    node = prepare_loader_preflight(monkeypatch)
    prepare = mock.Mock()
    monkeypatch.setattr(adapters, 'prepare_required_model_adapter', prepare)
    with mock.patch.object(NodeBase, '__call__') as cached:
        with pytest.raises(ValueError, match='load its own components'):
            node._call_checked(model_type=adapters.PIKA_PIPELINE, workflow_id='t2va', **{name: connected})
    prepare.assert_not_called()
    cached.assert_not_called()


@pytest.mark.parametrize('name', ['transformer', 'transformer_ref'])
def test_required_adapter_identity_separates_implicit_component_reuse(name):
    from modules.ModularDiffusers.loaders import (
        _component_runtime_policy, assert_explicit_component_runtime_policy, reusable_component_ids,
    )
    binding = {'repository': adapters.PIKA_REPOSITORY, 'revision': adapters.PIKA_REVISION,
               'weight_name': selection().weight_name, 'sha256': selection().sha256,
               'component': selection().component, 'scale': 1.0}
    request = {'required_model_adapter': binding}
    component = SimpleNamespace(_modiff_modular_runtime_policy={})
    with pytest.raises(ValueError, match='policy'):
        assert_explicit_component_runtime_policy(name, component, request)
    stored = _component_runtime_policy(name, request)
    assert stored['required_model_adapter'] == binding
    unadapted, adapted = Component(), Component()
    adapted._modiff_modular_runtime_policy = stored
    manager = SimpleNamespace(_lookup_ids=lambda **_: ['unadapted', 'adapted'],
        get_one=lambda component_id: {'unadapted': unadapted, 'adapted': adapted}[component_id])
    assert reusable_component_ids(manager, name=name, load_id='same-pika-base', dtype=torch.float32,
        requested_quantization=None, offload_mode='none', device='cpu', runtime_policy=request) == ['adapted']
    binding['scale'] = 0
    assert stored['required_model_adapter']['scale'] == 1.0


def test_stage_refuses_missing_adapter_before_creating_an_official_block(monkeypatch):
    from modules.ModularDiffusers import workflow_blocks
    token = SimpleNamespace(_repo_id=adapters.PIKA_REPOSITORY, _revision=adapters.PIKA_REVISION)
    monkeypatch.setattr(workflow_blocks, 'require_component_binding', lambda *args, **kwargs: token)
    monkeypatch.setattr(workflow_blocks, 'collect_model_ids', lambda *args, **kwargs: ['actual-component'])
    monkeypatch.setattr(workflow_blocks, 'components', SimpleNamespace(
        get_components_by_ids=lambda **kwargs: {'transformer': Component()}))
    node = workflow_blocks.WorkflowJointAVTextEncode('required-stage')
    with mock.patch.object(workflow_blocks, 'pipeline_class_from_model_type') as create:
        with pytest.raises(ValueError, match='binding'):
            node._prepare_pipeline(pipeline_components={}, pipeline_class=adapters.PIKA_PIPELINE,
                                   workflow_id='t2va', block_path='text_encoder')
    create.assert_not_called()


def test_pika_runtime_refuses_foreign_overlay_unreviewed_base_and_wrong_pipeline(monkeypatch):
    from optional_provider_fixtures import h3_api_runtime
    h3_api_runtime()
    from diffusers import PikaH3FlexBlocks

    from modiff import diffusers_base_routes as routes
    from modiff import diffusers_profiles as profiles
    from modiff import runtime_overlays
    from modiff.joint_av_studio_specs import H3_EXECUTION_PROFILE, PIKA_EXECUTION_PROFILE, PIKA_RUNTIME_PROFILE

    pipeline = PikaH3FlexBlocks().get_workflow('t2va').init_pipeline()
    monkeypatch.setattr(runtime_overlays, 'active_diffusers_provider', lambda: {'profileId': 'unrelated'})
    with mock.patch.object(routes, 'reviewed_base_diffusers_available', return_value=True) as check_base:
        with pytest.raises(ValueError, match='reviewed video provider'):
            adapters._require_runtime(pipeline)
        check_base.assert_not_called()
    monkeypatch.setattr(runtime_overlays, 'active_diffusers_provider', lambda: {'profileId': PIKA_RUNTIME_PROFILE})
    adapters._require_runtime(pipeline)
    with pytest.raises(ValueError, match='actual reviewed pipeline class'):
        adapters._require_runtime(object())
    monkeypatch.setattr(runtime_overlays, 'active_diffusers_provider', lambda: None)
    monkeypatch.setattr(routes, 'reviewed_base_diffusers_available', lambda: False)
    with pytest.raises(ValueError, match='reviewed video provider'):
        adapters._require_runtime(pipeline)
    monkeypatch.setattr(routes, 'reviewed_base_diffusers_available', lambda: True)
    registry = profiles.DIFFUSERS_EXECUTION_PROFILES
    # MiniMax has a reviewed base route and shares the overlay but cannot authorize Pika.
    monkeypatch.setattr(profiles, 'DIFFUSERS_EXECUTION_PROFILES',
                        {**registry, PIKA_EXECUTION_PROFILE: registry[H3_EXECUTION_PROFILE]})
    with pytest.raises(ValueError, match='reviewed video provider'):
        adapters._require_runtime(pipeline)
    monkeypatch.setattr(profiles, 'DIFFUSERS_EXECUTION_PROFILES', registry)
    monkeypatch.delitem(routes.BASE_DIFFUSERS_ROUTES, PIKA_EXECUTION_PROFILE)
    with pytest.raises(ValueError, match='reviewed video provider'):
        adapters._require_runtime(pipeline)


def _tiny_pika_adapter(tmp_path, monkeypatch, workflow):
    from joint_av_tiny import install_tiny_pika_adapter

    from utils import huggingface

    cache = tmp_path / 'hub'
    monkeypatch.setattr(huggingface, '_hf_cache_locations', lambda: [('fixture', str(cache))])
    fixture = install_tiny_pika_adapter(cache, workflow, monkeypatch)
    return fixture, adapters.prepare_required_model_adapter(fixture)


@pytest.mark.parametrize('workflow', ['t2va', 'fl2va', 'ref2va'])
@pytest.mark.parametrize('pika', [False, True], ids=['minimax', 'pika'])
def test_tiny_joint_workflow_decodes_both_modalities_with_required_adapter(tmp_path, monkeypatch, workflow, pika):
    """SDK and MoDiff adapter behavior with generated CPU weights, independent of trained-model acceptance."""
    from optional_provider_fixtures import h3_api_runtime
    h3_api_runtime()
    from joint_av_tiny import generate, tiny_pipeline

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(41)
            pipeline = tiny_pipeline(pika, workflow)
            baseline = generate(pipeline, pika, workflow)
            if pika:
                fixture, prepared = _tiny_pika_adapter(tmp_path, monkeypatch, workflow)
                adapters.apply_required_model_adapter(pipeline, fixture, prepared)
                component = getattr(pipeline, fixture.component)
                adapters.require_applied_model_adapter(component, fixture)
                assert pipeline.get_list_adapters()[fixture.component] == [adapters.ADAPTER_NAME]
                adapters.apply_required_model_adapter(pipeline, fixture, prepared)
                state = generate(pipeline, pika, workflow)
                for field in ('videos', 'audio'):
                    assert not torch.equal(state.get(field), baseline.get(field))
                component.disable_adapters()
                with pytest.raises(ValueError, match='active|scale one'):
                    adapters.require_applied_model_adapter(component, fixture)
                restored = generate(pipeline, pika, workflow)
                for field in ('videos', 'audio'):
                    torch.testing.assert_close(restored.get(field), baseline.get(field))
            else:
                state = baseline
            for field in ('timesteps', 'audio_timesteps'):
                assert state.get(field).shape == (6 if pika else 2,)
            video, audio = state.get('videos'), state.get('audio')
            assert video.shape == (1, 124, 3, 32, 32)
            assert audio.shape == (1, 2, 414) and state.get('sampling_rate') == 32000
            for output in (video, audio):
                assert torch.isfinite(output).all() and output.std() > 0
            assert not torch.equal(video[:, 0], video[:, -1])
            assert not torch.equal(audio[:, 0], audio[:, 1])
            if workflow != 't2va':
                assert state.get('num_condition_video_rows') > 0
    finally:
        torch.set_num_threads(previous_threads)
