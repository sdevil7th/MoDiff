"""Task-local, opt-in observation of one real forward per denoiser component."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from logging import getLogger


log = getLogger(__name__)
_dispatch = ContextVar('modiff_attention_observation', default=None)
DENOISER_COMPONENT_NAMES = ('unet', 'transformer', 'transformer_2', 'prior')
MPS_SLICE_4 = "mps_slice_4"
HUB_PROCESSOR_BACKENDS = frozenset({"metal_flash_hub", "aiter_flash_hub"})
SCOPED_ATTENTION_BACKENDS = (MPS_SLICE_4, *sorted(HUB_PROCESSOR_BACKENDS))
SCOPED_ATTENTION_SIZES = {
    # Landscape four-head slicing produced distorted frames on MPS even at
    # the same token count as portrait. Never widen by pixel count alone.
    MPS_SLICE_4: ((512, 512), (384, 512)),
    "metal_flash_hub": ((512, 512), (512, 384), (384, 512)),
    "aiter_flash_hub": ((512, 512),),
}


def scoped_attention_size_label(provider):
    """Keep the displayed SD 1.5 dimensions aligned with the execution gate."""
    sizes = [f"{w} × {h}" for w, h in SCOPED_ATTENTION_SIZES[provider]]
    return sizes[0] if len(sizes) == 1 else ", ".join(sizes[:-1]) + " or " + sizes[-1]


def record_attention_processor(provider):
    """Report a scoped UNet processor only after its first forward was witnessed."""
    state = _dispatch.get()
    if state is not None and state['sampled'] and provider in SCOPED_ATTENTION_BACKENDS:
        state['components']['unet'] = dict(component='unet', requested=provider, providers=[provider],
                                          status='observed', coverage='first_forward')
        state['confirmed_processor'] = True


def sample_host_resources():
    """Take an optional host-wide availability and worker I/O sample without tensors."""
    from modiff.hardware import system_memory_snapshot
    sample = {}
    try:
        memory = system_memory_snapshot()
        available = memory.get('available_bytes')
        if type(available) is int and available >= 0:
            sample['physicalAvailable'] = available
        commit = memory.get('page_file_available_bytes')
        if memory.get('source') == 'GlobalMemoryStatusEx' and type(commit) is int and commit >= 0:
            sample['commitAvailable'] = commit
    except Exception:
        log.debug('Could not read host memory counters.', exc_info=True)
    try:
        import psutil
        value = psutil.Process().io_counters().read_bytes
        if type(value) is int and value >= 0:
            sample['processReadBytes'] = value
    except (ImportError, AttributeError, NotImplementedError, OSError):
        pass
    except Exception:
        log.debug('Could not read worker I/O counters.', exc_info=True)
    return sample


def host_resource_measurement(start, end):
    result = {key + boundary + 'Bytes': sample[key] for boundary, sample in (('Start', start), ('End', end))
              for key in ('physicalAvailable', 'commitAvailable') if key in sample}
    if 'processReadBytes' in start and 'processReadBytes' in end and end['processReadBytes'] >= start['processReadBytes']:
        result['processReadBytesDelta'] = end['processReadBytes'] - start['processReadBytes']
    return result


@contextmanager
def observe_node(task, node_id, node, module):
    """Record only the executor's actual sampling or an existing cached result."""
    if not task or not task.get('task_id') or module not in {
        'modules.DiffusersImage', 'modules.DiffusersVideo', 'modules.DiffusersAudio',
        'modules.DiffusersThreeD', 'modules.ModularDiffusers'
    }:
        yield
        return
    enabled = (task.get('runtimeHints') or {}).get('verifyAttention') is True
    state = {'enabled': enabled, 'sampled': False, 'components': {}}
    token = _dispatch.set(state)
    try:
        yield
        source = getattr(node, '_modiff_sampling_task', None)
        if state['sampled']:
            node._modiff_sampling_task = str(task['task_id'])
            rows = list(state['components'].values())
        elif source and getattr(node, '_cache_reason', None) in {'unchanged_inputs', 'usage_changed'}:
            rows = [dict(component='denoiser', status='cached', coverage='none', requested='unknown',
                         providers=[], sourceTaskId=source)]
        else:
            if source:
                node._modiff_sampling_task = None
            rows = []
        if rows and (enabled or state.get('confirmed_processor') or rows[0]['status'] == 'cached'):
            receipts = task.setdefault('attentionObservations', [])
            for row in rows[:max(0, 128 - len(receipts))]:
                receipts.append(dict(nodeId=str(node_id), stage='denoiser', **row))
    finally:
        _dispatch.reset(token)


class _ForwardProbe:
    def __init__(self, row):
        self.row = row
        self.started = False
        self.profile = None

    def start(self, module, args):
        if self.started:
            return
        self.started = True
        try:
            import torch
            if torch.autograd._profiler_enabled():
                # Nested profilers can consume or invalidate the outer trace.
                return
            # CPU operator events identify the actual dispatched ATen kernel,
            # including CUDA/HIP launches. No tensors or device traces are saved.
            profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
            profile.__enter__()
            self.profile = profile
        except Exception:
            log.debug('Denoiser attention observation unavailable.', exc_info=True)

    def finish(self, module=None, args=None, output=None):
        if self.profile is None:
            return
        profile, self.profile = self.profile, None
        try:
            profile.__exit__(None, None, None)
            if output is not None:
                from modiff.attention_probe import classify_sdpa_operators
                self.row['providers'] = classify_sdpa_operators(event.key for event in profile.key_averages())
                self.row['coverage'] = 'first_forward'
                if self.row['providers']:
                    self.row['status'] = 'observed'
        except Exception:
            log.debug('Could not read denoiser attention observation.', exc_info=True)


@contextmanager
def observe_denoiser(pipeline, *, sampling=True):
    try:
        with _observe_forward(pipeline, sampling):
            yield
    except (ValueError, RuntimeError) as exc:
        # A shape or mask can first become known inside the real sampler.
        # Keep its upstream reason, and attach a recovery action only when the
        # failing operation and the explicit native selection are both known.
        message = str(exc).lower()
        if sampling and any(reason in message for reason in (
            'not supported for native flash attention', 'no available kernel',
            'no viable backend for scaled_dot_product_attention',
        )):
            if any(getattr(getattr(pipeline, name, None), '_modiff_requested_attention', None)
                   in {'_native_flash', '_native_cudnn'} for name in DENOISER_COMPONENT_NAMES):
                exc.modiff_error_code = 'attention_provider_unavailable'
                exc.modiff_category = 'configuration'
                exc.modiff_recovery_hint = 'Choose Automatic to let PyTorch handle this input.'
        raise


@contextmanager
def _observe_forward(pipeline, sampling):
    state = _dispatch.get()
    if state is None or not sampling:
        yield
        return
    state['sampled'] = True
    if not state['enabled']:
        yield
        return
    with ExitStack() as cleanup:
        seen = set()
        for name in DENOISER_COMPONENT_NAMES:
            component = getattr(pipeline, name, None)
            if (component is None or not hasattr(component, 'forward') or id(component) in seen
                    or name in state['components']):
                continue
            seen.add(id(component))
            requested = getattr(component, '_modiff_requested_attention', None)
            if not isinstance(requested, str):
                policy = getattr(component, '_modiff_modular_runtime_policy', {})
                requested = policy.get('attention_backend', 'inherit') if isinstance(policy, dict) else 'unknown'
            row = dict(component=name, requested=requested, providers=[], status='unverified', coverage='none')
            state['components'][name] = row
            probe = _ForwardProbe(row)
            with ExitStack() as hooks:
                hooks.callback(probe.finish)
                try:
                    hooks.callback(component.register_forward_pre_hook(probe.start).remove)
                    hooks.callback(component.register_forward_hook(probe.finish, always_call=True).remove)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug('Component does not expose compatible forward hooks.', exc_info=True)
                else:
                    cleanup.enter_context(hooks.pop_all())
        yield
        if not state['components']:
            state['components']['denoiser'] = dict(component='denoiser', requested='unknown', providers=[],
                                                   status='unverified', coverage='none')


def sample_pipeline(pipeline, *args, **kwargs):
    with observe_denoiser(pipeline):
        return pipeline(*args, **kwargs)
