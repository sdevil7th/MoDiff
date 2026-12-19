"""Read-only admission of reviewed SDXL ControlNet components in Workflow Auto."""

from modiff.huggingface_cluster_admission import REVIEWED_CLUSTER_EXECUTION_CANDIDATES
from modiff.model_artifact_catalog import require_catalog_revision
from modiff.studio_execution_specs import (
    SDXL_BASE_REPO, studio_execution_spec_for_pair, studio_model_dependencies_for_pair,
)
from modiff.workflow_task_identity import modular_graph_tasks

_GIB = 1024 ** 3
_MODEL = 'StableDiffusionXLModularPipeline'
# The artifact catalog pins the weights. The component class and construction
# options also depend on config.json, including Union's reviewed class override.
_CONFIG = {
    'sdxl-controlnet-canny': (1309, '81f9bfed178f666c332892cd568a78ed8918fe08aaee994d05428a75ab44f2ca'),
    'sdxl-controlnet-union': (1235, 'b5b8f9a7619c9452f19407ef73a01ce3f061fcf932de43ddbaca336d12d02801'),
}


def _require(condition, reason):
    if not condition:
        raise ValueError(f'SDXL ControlNet Auto needs {reason}.')


def _check_route(nodes, owner, node_id, union, literal):
    from modiff.modular_workflow_contracts import PINNED_MODULAR_WORKFLOW_TRUTH
    from modiff.workflow_auto_values import inspect_control_image_file

    loader = owner['nodeId']
    members = owner['consumers']
    workflows = {row['workflowId'] for row in REVIEWED_CLUSTER_EXECUTION_CANDIDATES
                 if row['pipelineClass'] == _MODEL and row['studioMode'] == owner['mode']}
    workflow = literal(nodes, loader, 'workflow_id')
    _require(workflows == {workflow}, 'the exact declared workflow on the base loader')
    tasks = {name for name, route in PINNED_MODULAR_WORKFLOW_TRUTH[_MODEL].modes
             if route.upstream_workflow == workflow} or {workflow}
    _require(len(tasks) == 1 and modular_graph_tasks(nodes, loader, members, _MODEL) == tasks,
             'one complete reviewed branch with its original state connections')

    def stage(action):
        matches = [key for key in members if (nodes[key]['module'], nodes[key]['action'])
                   == ('modules.ModularDiffusers', action)]
        _require(len(matches) == 1, f'one {action} stage')
        return matches[0]

    # The state route alone does not bind the model components, source or
    # mask. Use the execution spec rather than relying on saved node IDs.
    spec = studio_execution_spec_for_pair(_MODEL, owner['mode'])
    roles = {'models': loader, 'controlnetModel': node_id}
    for role, name, *_ in spec['roles']:
        if role not in roles and name.startswith('modules.ModularDiffusers.'):
            roles[role] = stage(name.rsplit('.', 1)[1])
    sources = []
    for origin, port, target, field in spec['edges']:
        if target not in roles:
            continue
        param = nodes[roles[target]]['params'].get(field, {})
        if origin in roles:
            _require((param.get('sourceId'), param.get('sourceKey')) == (roles[origin], port),
                     f'the reviewed {origin} connection to {target}.{field}')
        elif field != 'control_image':
            sources.append(param)
    control, denoise = roles['controlnet'], roles['denoise']
    targets = {(key, field, param.get('sourceKey')) for key, node in nodes.items()
               for field, param in node['params'].items() if param.get('sourceId') == node_id}
    _require(targets == {(loader, 'controlnet', 'model'), (control, 'controlnet', 'model')},
             'the same model connected only to the base loader and ControlNet stage')
    variant = 'union' if union else 'ordinary'
    _require(literal(nodes, control, 'model_type') == _MODEL
             and literal(nodes, control, 'controlnet_variant') == variant
             and (not union or literal(nodes, control, 'control_mode') == 3),
             'the matching Canny component or Union in Canny mode')
    scale, start, end = [literal(nodes, control, field) for field in (
        'controlnet_conditioning_scale', 'control_guidance_start', 'control_guidance_end')]
    _require(all(type(value) in (int, float) and 0 <= value <= 1 for value in (scale, start, end))
             and start < end, 'a scale within 0–1 and a valid start and end interval')
    settings = owner['settings']
    shape = (settings.get('width'), settings.get('height'))
    _require(shape in {(512, 512), (768, 768), (1024, 1024), (1024, 768)}
             and settings.get('batchSize', 1) == 1 and settings.get('steps') in range(1, 31),
             'one image at 512, 768 or 1024 square or 1024 × 768, with 1–30 steps')
    stages = [control, denoise]
    if 'imageEncode' in roles:
        stages.append(roles['imageEncode'])
        mask = nodes[roles['imageEncode']]['params'].get('mask_image', {})
        _require(not mask.get('sourceId') or 'inpaint' in owner['mode'], 'a mask only for inpainting')
    for key in stages:
        for field, expected in zip(('width', 'height'), shape):
            value = literal(nodes, key, field)
            _require(value == expected or value == str(int(expected)), 'matching control, encoder and denoising dimensions')
    # The control image may be supplied directly or through the built-in
    # CPU edge detector. Do not infer a batch size from arbitrary images.
    image = nodes[control]['params'].get('control_image', {})
    producer = nodes.get(image.get('sourceId'), {})
    if (producer.get('module'), producer.get('action')) == ('modules.ImageFilters', 'Canny'):
        key = image['sourceId']
        _require(image.get('sourceKey') == 'output' and literal(nodes, key, 'output_mode') == 'RGB'
                 and literal(nodes, key, 'device') in ('cpu', 'cpu:0'), 'an RGB Canny guide on CPU')
        image = producer['params'].get('image', {})
    sources.append(image)
    for param in sources:
        source = nodes.get(param.get('sourceId'), {})
        files = source.get('params', {}).get('file', {})
        selected = files.get('value')
        _require((source.get('module'), source.get('action'), param.get('sourceKey')) == ('modules.Image', 'Load', 'image')
                 and not files.get('sourceId') and isinstance(selected, list) and len(selected) == 1
                 and isinstance(selected[0], str) and selected[0], 'one loaded image per media input')
        inspect_control_image_file(selected[0])
    return shape


def controlnet_owner(nodes, node_id, owners, hardware, patches, *, literal, verify, verified_files):
    from modiff.model_artifact_catalog import catalog_repository_pin

    _require(len(owners) == 1, 'one base model owner')
    owner = owners[0]
    settings, loader = owner['settings'], owner['nodeId']
    dependencies = [dep for dep in studio_model_dependencies_for_pair(_MODEL, owner['mode'])
                    if dep['kind'] == 'controlnet' and dep['id'] in _CONFIG]
    _require(len(dependencies) == 1, 'a reviewed Canny or Union workflow')
    dep = dependencies[0]
    pin = catalog_repository_pin(dep['repo'])
    _require(pin and pin['revision'] == dep['revision'] and pin['repo'] == dep['repo']
             and pin['purpose'] == dep['id'] + '-component', 'the reviewed component revision')
    device = settings['device']
    _require(hardware.get('accelerator', {}).get('kind') == 'cuda' and device in ('cuda', 'cuda:0')
             and settings['executionProfileId'] == 'sdxl-base:modular'
             and owner['repository'] == SDXL_BASE_REPO and settings.get('revision') == require_catalog_revision(SDXL_BASE_REPO)
             and settings['dtype'] == 'float16' and settings['quantizationMode'] == 'none'
             and settings.get('weightFormat', 'native') == 'native' and settings.get('weight_loading_mode', 'cpu') == 'cpu'
             and settings.get('attention_backend', 'inherit') == 'inherit'
             and settings['offloadMode'] == 'model_cpu' and settings['autoOffload'] is True,
             'pinned SDXL Base 1.0, native FP16 and model CPU offload on the primary CUDA or ROCm device')
    _require(literal(nodes, loader, 'repo_id') == {'source': 'hub', 'value': SDXL_BASE_REPO}
             and literal(nodes, loader, 'trust_remote_code') is False,
             'the pinned Hub model with remote code off')
    base = nodes[loader]['params']
    _require(base.get('offload_mode', {}).get('value') in ('none', 'model_cpu')
             and type(base.get('auto_offload', {}).get('value')) is bool
             and not any(base[field].get('sourceId') for field in ('offload_mode', 'auto_offload'))
             and not base.get('execution_recipe', {}).get('sourceId'),
             'editable model CPU offload controls on the base loader')
    for field in ('unet', 'vae', 'quant_config', 'lora_list'):
        param = nodes[loader]['params'].get(field, {})
        _require(not param.get('sourceId') and param.get('value') in (None, False, []),
                 'the unmodified base model without additional components, quantization or LoRAs')
    expected = dict(model_type='controlnet', model_id={'source': 'hub', 'value': dep['repo']},
                    revision=dep['revision'], dtype='float16', subfolder='',
                    variant=pin.get('variant', ''), component_class=pin.get('loadClass', ''), trust_remote_code=False)
    component = nodes[node_id]['params']
    placement = {'offload_mode': 'model_cpu', 'auto_offload': True}
    if 'weight_loading_mode' in component:
        expected['weight_loading_mode'] = 'cpu'
    _require(set(component) == expected.keys() | placement.keys() | {'device'}
             and not any(p.get('sourceId') for p in component.values())
             and literal(nodes, node_id, 'device') in ('cuda', 'cuda:0')
             and all(literal(nodes, node_id, key) == value for key, value in expected.items())
             and component['trust_remote_code'].get('value') is False
             and type(component['auto_offload'].get('value')) is bool
             and component['offload_mode'].get('value') in ('none', 'model_cpu'),
             'the exact pinned FP16 component, class, device and editable placement')
    shape = _check_route(nodes, owner, node_id, dep['id'] == 'sdxl-controlnet-union', literal)
    length, digest = _CONFIG[dep['id']]
    config = {'filename': 'config.json', 'byteSize': length, 'sha256': digest}
    verify(pin, [config], verified_files, 'SDXL ControlNet')
    for key, target in placement.items():
        if component[key]['value'] != target:
            patches.append({'nodeId': node_id, 'field': key, 'value': target})

    # This is a joint lower bound for one base + control branch. The primary
    # owner may have no parameter floor on shared devices. Charge the remaining
    # working set here, always adding at least the component itself. IP-Adapter
    # bytes and the normal parameter headroom stay separate in the planner.
    minimum = {'systemRamBytes': 10 * _GIB, 'vramBytes': (12 if shape == (512, 512) else 15) * _GIB}
    demand = {key: max(pin['byteSize'], value - owner['requirements'][key]) for key, value in minimum.items()}
    return {'nodeId': node_id, 'resourceOwnerKind': 'auxiliary_model', 'sharedWithModelOwnerId': loader,
            'modelType': pin.get('loadClass', 'ControlNetModel'), 'mode': owner['mode'], 'repository': dep['repo'],
            'candidateId': dep['id'] + '-fp16-model-cpu-v1', 'proofStatus': 'declared_safe',
            'consumers': sorted({loader, *owner['consumers']}), 'capacityRequirements': {},
            'requirements': {**demand, 'diskFreeBytes': 0}, 'workingMemoryPolicy': 'explicit_working_demand',
            'workingDemandEvidence': {'kind': 'joint_control_working_floor', 'componentFileBytes': pin['byteSize'],
                                      'minimum': minimum},
            'settings': {'device': device, 'dtype': 'float16', 'offloadMode': 'model_cpu', 'autoOffload': True,
                         'quantizationMode': 'none', 'revision': dep['revision']}}
