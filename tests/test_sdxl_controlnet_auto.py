from copy import deepcopy
from hashlib import sha256

import pytest

from modiff import model_artifact_catalog
from modiff.studio_execution_specs import SDXL_BASE_REPO, studio_model_dependencies_for_pair
import test_workflow_auto_resource as resources
from test_workflow_auto_resource import node, sdxl_ip_adapter_graph


setup = resources.setup
MODEL = 'StableDiffusionXLModularPipeline'
GIB = 1024 ** 3


def reviewed_control(setup, monkeypatch, tmp_path, mode='control_image', size=512):
    from PIL import Image
    from modiff.config import CONFIG

    monkeypatch.setitem(CONFIG.paths, 'work_dir', str(tmp_path))
    monkeypatch.setitem(CONFIG.paths, 'data', str(tmp_path / 'data'))
    images = tmp_path / 'data' / 'images'
    images.mkdir(parents=True)
    Image.new('RGB', (64, 64)).save(images / 'example.png')
    graph, _ = sdxl_ip_adapter_graph(setup, monkeypatch, tmp_path, mode, bind_control=True)
    _, candidate, hardware, _ = setup
    candidate.update(offloadMode='model_cpu', autoOffload=True)
    candidate['generation'].update(width=size, height=size)
    hardware.update(platform='linux')
    hardware['accelerator'].update(kind='cuda')
    pin_for = model_artifact_catalog.catalog_repository_pin
    candidate['artifactRevision'] = pin_for(SDXL_BASE_REPO)['revision']
    dependency, = [d for d in studio_model_dependencies_for_pair(MODEL, mode) if d['kind'] == 'controlnet']
    pin = deepcopy(pin_for(dependency['repo']))
    union = 'union' in mode
    nodes = graph['nodes']
    nodes['models']['params'].update(node('ModelsLoader', revision=pin_for(SDXL_BASE_REPO)['revision'],
                                          trust_remote_code=False, weight_loading_mode='cpu')['params'])
    nodes['controlnetModel'] = node('AutoModelLoader', model_type='controlnet',
                                    model_id={'source': 'hub', 'value': pin['repo']},
                                    revision=pin['revision'], variant=pin.get('variant', ''), subfolder='',
                                    component_class=pin.get('loadClass', ''), trust_remote_code=False,
                                    device='cuda:0', dtype='float16', offload_mode='none', auto_offload=False)
    nodes['controlnet']['params'].update(node('Controlnet', model_type=MODEL,
                                             controlnet_variant='union' if union else 'ordinary',
                                             control_mode=3 if union else 0, controlnet_conditioning_scale=.5,
                                             control_guidance_start=0, control_guidance_end=1)['params'])
    for stage in nodes.values():
        if stage['action'] in ('Denoise', 'ImageEncode', 'Controlnet'):
            stage['params'].update(width={'value': size}, height={'value': size})
        if stage['action'] == 'Load':
            stage['params']['file'] = {'value': ['@data/images/example.png']}
    # Tiny local stand-ins use the same snapshot and digest checks as production.
    snapshot = tmp_path / 'active' / ('models--' + pin['repo'].replace('/', '--')) / 'snapshots' / pin['revision']
    snapshot.mkdir(parents=True)
    for name in ('config.json', pin['weightName']):
        (snapshot / name).write_bytes(name.encode())
    pin.update(sha256=sha256(pin['weightName'].encode()).hexdigest(), byteSize=len(pin['weightName']))
    from modiff import sdxl_controlnet_auto
    monkeypatch.setitem(sdxl_controlnet_auto._CONFIG, dependency['id'],
                        (len(b'config.json'), sha256(b'config.json').hexdigest()))
    monkeypatch.setattr(model_artifact_catalog, 'catalog_repository_pin',
                        lambda name, **kwargs: pin if name == pin['repo'] else pin_for(name))
    return graph, dependency, snapshot


@pytest.mark.parametrize('mode', [
    'control_image', 'control_edit_image', 'control_inpaint',
    'control_union_image', 'control_union_edit_image', 'control_union_inpaint',
    'ip_adapter_control_image', 'ip_adapter_control_edit_image', 'ip_adapter_control_inpaint',
    'ip_adapter_control_union_image', 'ip_adapter_control_union_edit_image', 'ip_adapter_control_union_inpaint',
])
def test_auto_reserves_both_control_owners_and_preserves_the_graph(setup, monkeypatch, tmp_path, mode):
    plan, *_ = setup
    graph, dep, _ = reviewed_control(setup, monkeypatch, tmp_path, mode)
    before = deepcopy(graph)
    result = plan(graph)
    assert result['canAutoRun'], result['issues']
    assert graph == before
    primary, aux = result['loaders']
    assert aux['sharedWithModelOwnerId'] == primary['nodeId']
    assert aux['repository'] == dep['repo']
    assert aux['settings']['offloadMode'] == primary['settings']['offloadMode'] == 'model_cpu'
    assert result['requirements']['vramBytes'] >= 12 * GIB
    assert len(result['adapters']) == int('ip_adapter' in mode)
    assert {(p['nodeId'], p['field']) for p in result['patches']} == {
        (key, field) for key in ('models', 'controlnetModel') for field in ('auto_offload', 'offload_mode')
    }
    for patch in result['patches']:
        graph['nodes'][patch['nodeId']]['params'][patch['field']]['value'] = patch['value']
    dispatched = plan(graph)
    assert dispatched['canAutoRun'] and not dispatched['patches']
    assert dispatched['graphHash'] == result['plannedGraphHash']


@pytest.mark.parametrize('role, field, bad', [
    ('models', 'trust_remote_code', True), ('models', 'lora_list', ['lora']),
    ('models', 'repo_id', {'source': 'local', 'value': SDXL_BASE_REPO}),
    ('models', 'revision', 'f' * 40), ('models', 'dtype', 'bfloat16'),
    ('controlnetModel', 'model_id', {'source': 'hub', 'value': 'diffusers/controlnet-canny-sdxl-1.0'}),
    ('controlnetModel', 'variant', 'fp16'), ('controlnetModel', 'component_class', ''),
    ('controlnetModel', 'revision', 'f' * 40), ('controlnetModel', 'trust_remote_code', True),
    ('controlnetModel', 'subfolder', 'unet'), ('controlnetModel', 'dtype', 'bfloat16'),
    ('controlnetModel', 'device', 'cuda:1'), ('controlnetModel', 'weight_loading_mode', 'cuda'),
    ('controlnetModel', 'auto_offload', 0), ('controlnetModel', 'offload_mode', 'group_disk'),
    ('controlnetModel', 'extra', 1),
    ('controlnet', 'model_type', 'other'), ('controlnet', 'controlnet_variant', 'ordinary'),
    ('controlnet', 'control_mode', 4), ('controlnet', 'control_guidance_start', 1),
    ('controlnet', 'controlnet_conditioning_scale', -1), ('controlnet', 'width', 768),
    ('imageEncode', 'height', 768), ('denoise', 'num_inference_steps', 31),
    ('loadControlImage', 'file', ['@data/images/missing.png']),
    ('loadControlImage', 'file', ['@data/images/example.png'] * 2),
])
def test_unreviewed_settings_do_not_produce_partial_patches(setup, monkeypatch, tmp_path, role, field, bad):
    plan, *_ = setup
    graph, _, _ = reviewed_control(setup, monkeypatch, tmp_path, 'control_union_inpaint')
    graph['nodes'][role]['params'][field] = {'value': bad}
    before = deepcopy(graph)
    result = plan(graph)
    assert not result['canAutoRun'] and not result['patches'], result['issues']
    assert result['graphHash'] == result['plannedGraphHash']
    assert graph == before


@pytest.mark.parametrize('role, field', [
    ('controlnet', 'controlnet'), ('models', 'controlnet'), ('controlnet', 'control_image'),
    ('imageEncode', 'image'), ('imageEncode', 'mask_image'), ('imageEncode', 'vae'),
    ('prompt', 'text_encoders'), ('denoise', 'scheduler'), ('denoise', 'unet'),
    ('denoise', 'controlnet_bundle'), ('denoise', 'vae'), ('decode', 'vae'),
    ('ipAdapter', 'ip_adapter_image'), ('controlnetModel', 'auto_offload'),
    ('models', 'offload_mode'), ('models', 'auto_offload'), ('models', 'revision'),
])
def test_missing_component_state_or_media_fails_closed(setup, monkeypatch, tmp_path, role, field):
    plan, *_ = setup
    graph, _, _ = reviewed_control(setup, monkeypatch, tmp_path, 'ip_adapter_control_union_inpaint')
    del graph['nodes'][role]['params'][field]
    result = plan(graph)
    assert not result['canAutoRun'] and not result['patches']


@pytest.mark.parametrize('role, field', [
    ('controlnetModel', 'offload_mode'), ('controlnetModel', 'auto_offload'), ('preview', 'extra_model'),
])
def test_control_placement_is_editable_and_exclusively_owned(setup, monkeypatch, tmp_path, role, field):
    plan, *_ = setup
    graph, _, _ = reviewed_control(setup, monkeypatch, tmp_path)
    if role == 'preview':
        connection = dict(sourceId='controlnetModel', sourceKey='model')
    else:
        graph['nodes']['control'] = dict(module='modules.Primitive', action='String', params={})
        graph['paths'][0].insert(0, 'control')
        connection = dict(sourceId='control', sourceKey='value')
    graph['nodes'][role]['params'][field] = connection
    result = plan(graph)
    assert not result['canAutoRun'] and not result['patches']


@pytest.mark.parametrize('mode', ['control_image', 'control_union_image'])
@pytest.mark.parametrize('config', [True, False])
@pytest.mark.parametrize('damaged', [True, False])
def test_config_and_weight_are_both_verified_each_search(setup, monkeypatch, tmp_path, mode, config, damaged):
    plan, *_ = setup
    graph, dep, snapshot = reviewed_control(setup, monkeypatch, tmp_path, mode)
    assert plan(graph)['canAutoRun']
    name = 'config.json' if config else model_artifact_catalog.catalog_repository_pin(dep['repo'])['weightName']
    artifact = snapshot / name
    if damaged:
        artifact.write_bytes(b'!' * artifact.stat().st_size)
    else:
        artifact.unlink()
    result = plan(graph)
    assert not result['canAutoRun'] and not result['patches']
    assert name in str(result['issues'])


@pytest.mark.parametrize('size', [512, 768, 1024])
@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('mode', ['control_image', 'ip_adapter_control_union_image'])
def test_working_set_boundary_includes_ip_and_shared_memory(setup, monkeypatch, tmp_path, size, shared, mode):
    plan, _, hardware, _ = setup
    graph, _, _ = reviewed_control(setup, monkeypatch, tmp_path, mode, size=size)
    hardware['accelerator']['memoryKind'] = 'shared' if shared else 'dedicated'
    result = plan(graph)
    assert result['canAutoRun'], result['issues']
    ip = sum(row['systemRamBytes'] for row in result['adapters'])
    assert bool(ip) == ('ip_adapter' in mode)
    host, gpu = 10 * GIB + ip, (12 if size == 512 else 15) * GIB + ip
    assert result['requirements']['systemRamBytes'] == host
    assert result['requirements']['vramBytes'] == gpu
    hardware['systemMemory']['availableBytes'] = host + (gpu if shared else 0)
    hardware['accelerator']['freeBytes'] = gpu
    assert plan(graph)['canAutoRun']
    for pool, field in [('systemMemory', 'availableBytes'), ('accelerator', 'freeBytes')]:
        hardware[pool][field] -= 1
        blocked = plan(graph)
        assert not blocked['canAutoRun'] and not blocked['patches'], blocked['issues']
        hardware[pool][field] += 1


@pytest.mark.parametrize('device, color, allowed', [
    ('cpu:0', 'RGB', True), ('cpu', 'RGB', True), ('cpu:1', 'RGB', False),
    ('cpu:0', 'L', False), ('cuda:0', 'RGB', False),
])
def test_fresh_component_and_real_cpu_edges(setup, monkeypatch, tmp_path, device, color, allowed):
    plan, *_ = setup
    graph, _, _ = reviewed_control(setup, monkeypatch, tmp_path)
    nodes = graph['nodes']
    nodes['controlnetModel']['params'].update(weight_loading_mode={'value': 'cpu'}, device={'value': 'cuda'})
    params = nodes['controlnet']['params']
    nodes['edges'] = node('Canny', image=params['control_image'], output_mode=color, device=device)
    nodes['edges']['module'] = 'modules.ImageFilters'
    params['control_image'] = {'sourceId': 'edges', 'sourceKey': 'output'}
    order = graph['paths'][0]
    order.insert(order.index('controlnet'), 'edges')
    result = plan(graph)
    assert result['canAutoRun'] is allowed, result['issues']


@pytest.mark.parametrize('width,height,steps,allowed', [
    (1024, 768, 12, True), (768, 1024, 12, False), (896, 896, 12, False),
    (1024, 1024, 31, False), (1024, 1024, 0, False), (512, 512, 12.5, False),
])
def test_control_budget_does_not_cover_other_geometry_or_steps(setup, monkeypatch, tmp_path, width, height, steps, allowed):
    plan, candidate, *_ = setup
    graph, _, _ = reviewed_control(setup, monkeypatch, tmp_path, 'ip_adapter_control_union_inpaint')
    candidate['generation'].update(width=width, height=height, steps=steps)
    for key in ('denoise', 'controlnet', 'imageEncode'):
        graph['nodes'][key]['params'].update(width={'value': width}, height={'value': height})
    graph['nodes']['denoise']['params']['num_inference_steps']['value'] = steps
    result = plan(graph)
    assert result['canAutoRun'] is allowed, result['issues']


@pytest.mark.parametrize('mode', ['control_inpaint', 'ip_adapter_control_union_inpaint'])
def test_windows_control_commit_preserves_additional_owners(setup, monkeypatch, tmp_path, mode):
    plan, _, hardware, _ = setup
    graph, _, _ = reviewed_control(setup, monkeypatch, tmp_path, mode)
    hardware.update(platform='windows')
    hardware['systemMemory']['pageFileAvailableBytes'] = 32 * GIB
    result = plan(graph)
    assert result['canAutoRun'], result['issues']
    required = 20 * GIB + sum(row['systemRamBytes'] for row in result['adapters'])
    assert result['requirements']['systemCommitBytes'] == required
    hardware['systemMemory']['pageFileAvailableBytes'] = required - 1
    blocked = plan(graph)
    assert not blocked['canAutoRun'] and 'Windows commit' in str(blocked['issues'])
    assert 'short by 1 byte' in str(blocked['issues'])
    assert not blocked['patches']
    hardware['systemMemory']['pageFileAvailableBytes'] = required
    assert plan(graph)['canAutoRun']
