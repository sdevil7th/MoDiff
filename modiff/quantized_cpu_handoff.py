"""Bound Windows CUDA allocator pressure before a fresh NF4 owner gets its native CPU hook."""

import sys
from collections import Counter


def _storage_key(tensor):
    # Distinct Parameter objects can be views of the same allocation.
    if tensor.numel() == 0:
        return None
    pointer = tensor.untyped_storage().data_ptr()
    return (tensor.device, pointer) if pointer else None


def _has_hooks(module):
    return any(getattr(module, name, None) for name in (
        "_hf_hook", "_diffusers_hook", "_forward_hooks", "_forward_pre_hooks",
        "_backward_hooks", "_backward_pre_hooks",
    ))


def _state_on_cpu(state):
    for part in (state, getattr(state, "state2", None)):
        if part is not None and any(getattr(part, name).device.type != "cpu"
                                    for name in ("absmax", "code", "offset")
                                    if getattr(part, name, None) is not None):
            return False
    return True


def _state_signature(state):
    """Capture statistical layout without holding a view of the GPU storage."""
    tensors = []
    for part in (state, getattr(state, "state2", None)):
        for name in ("absmax", "code", "offset"):
            value = getattr(part, name, None)
            tensors.append((value.shape, value.dtype) if value is not None else None)
    return (getattr(state, "shape", None), getattr(state, "quant_type", None),
            getattr(state, "nested", False), tensors)


def _ownership_counts(modules):
    # Count every registered path, including repeated modules, tied parameters
    # and buffer aliases. Keep only identities: keeping GPU weights here would
    # prevent their allocator segments from being released after each move.
    storage_counts = Counter()
    state_counts = Counter()
    for _, module in modules:
        for tensor in (*module._parameters.values(), *module._buffers.values()):
            if tensor is None:
                continue
            storage_counts[_storage_key(tensor)] += 1
            state = getattr(tensor, "quant_state", None)
            if state is not None:
                state_counts[id(state)] += 1
                nested = getattr(state, "state2", None)
                if nested is not None:
                    state_counts[id(nested)] += 1
    return storage_counts, state_counts


def _move_packed_leaves(component, linear_class, torch, batch_bytes):
    modules = list(component.named_modules(remove_duplicate=False))
    if any(_has_hooks(module) for _, module in modules):
        return None
    try:
        storage_counts, state_counts = _ownership_counts(modules)
    except (RuntimeError, NotImplementedError):
        # A tensor implementation without a physical storage identity prevents
        # proving exclusive ownership. Leave this whole model to its manager.
        return None

    moved_device = None
    pending_bytes = 0
    for _, module in modules:
        if (type(module) is not linear_class or module._modules or module._buffers
                or set(module._parameters) - {"weight", "bias"}
                or "to" in vars(module) or "_apply" in vars(module)):
            continue
        weight = module.weight
        state = getattr(weight, "quant_state", None)
        device = weight.device
        if (device.type != "cuda" or getattr(weight, "bnb_quantized", False) is not True
                or getattr(weight, "quant_type", None) != "nf4" or state is None
                or state_counts[id(state)] != 1
                or (getattr(state, "state2", None) is not None and state_counts[id(state.state2)] != 1)
                or any(p.grad is not None or p.device != device or (storage := _storage_key(p)) is None
                       or storage_counts[storage] != 1 for p in module._parameters.values() if p is not None)):
            continue

        pending_bytes += weight.numel() * weight.element_size()
        dtype = weight.dtype
        nested_state = getattr(state, "state2", None)
        state_signature = _state_signature(state)
        # Params4bit.to moves these statistics in-place. Holding their object
        # identity across the call does not retain its old CUDA tensor fields.
        del weight
        module.to(device="cpu")
        if (module.weight.device.type != "cpu" or module.weight.dtype != dtype
                or getattr(module.weight, "bnb_quantized", False) is not True
                or getattr(module.weight, "quant_type", None) != "nf4"
                or module.weight.quant_state is not state or getattr(state, "state2", None) is not nested_state
                or _state_signature(state) != state_signature or not _state_on_cpu(state)):
            raise RuntimeError("Native bitsandbytes transfer did not preserve the CPU NF4 weight.")
        moved_device = device
        if pending_bytes >= batch_bytes:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
            pending_bytes = 0
    if moved_device is not None and pending_bytes:
        with torch.cuda.device(moved_device):
            torch.cuda.empty_cache()
    return moved_device


def prepare_quantized_cpu_handoff(component, *, quantization_config, offload_mode, manager):
    """Stage eligible packed leaves before the manager installs its ordinary whole-model hook."""
    if (sys.platform != "win32" or offload_mode != "model_cpu"
            or getattr(quantization_config, "load_in_4bit", False) is not True
            or getattr(quantization_config, "quant_method", None) != "bitsandbytes"
            or getattr(quantization_config, "bnb_4bit_quant_type", None) != "nf4"
            or getattr(manager, "_auto_offload_enabled", False) is not True):
        return None
    import torch

    target = getattr(manager, "_auto_offload_device", None)
    if (torch.version.hip is not None or not torch.cuda.is_available()
            or target is None or torch.device(target).type != "cuda"
            or type(component).__module__.split(".")[0] not in {"diffusers", "transformers"}
            or getattr(component, "hf_quantizer", None) is None):
        return None
    target = torch.device(target)
    if any(p.device != target for p in component.parameters()):
        return None
    owned_modules = {id(module) for module in component.modules()}
    others = [owner for owner in getattr(manager, "components", {}).values() if isinstance(owner, torch.nn.Module)]
    if any(id(module) in owned_modules for owner in others for module in owner.modules()):
        return None
    if others:
        try:
            own_storage, own_states = _ownership_counts(component.named_modules(remove_duplicate=False))
            for owner in others:
                storage, states = _ownership_counts(owner.named_modules(remove_duplicate=False))
                if own_storage.keys() & storage.keys() or own_states.keys() & states.keys():
                    return None
        except (RuntimeError, NotImplementedError):
            return None

    from bitsandbytes.nn import Linear4bit

    return _move_packed_leaves(component, Linear4bit, torch, 192 * 1024 ** 2)


def finish_quantized_cpu_handoff(device):
    """Release idle CUDA segments left by the manager moving the remaining model weights."""
    if device is not None:
        import torch

        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def discard_failed_cpu_handoff(pipeline, name, component, device, strategy):
    """Discard only this failed fresh owner, then restore surviving managers' CPU hooks."""
    manager = pipeline._components_manager
    if getattr(pipeline, name, None) is component:
        from accelerate.hooks import remove_hook_from_module

        # The pipeline publishes its attribute before ComponentsManager.add()
        # installs the hook. Unloading normally moves every parameter to CPU;
        # a second attempt to copy the doomed weights can repeat an OOM here.
        # Drop just the fresh owner's registrations, without mutating any
        # tensors, including shared tensors registered on independent owners.
        remove_hook_from_module(component, recurse=True)
        for module in component.modules():
            module._parameters.clear()
            module._buffers.clear()
        try:
            pipeline.unload_components(names=[name])
        finally:
            if manager._auto_offload_enabled is not True:
                manager.enable_auto_cpu_offload(device, offload_strategy=strategy)
            elif strategy is not None and manager._offload_strategy is not strategy:
                # Native remove() can recreate enabled hooks with the default
                # strategy. Restore any prior custom strategy on those hooks.
                manager.set_offload_strategy(strategy)
