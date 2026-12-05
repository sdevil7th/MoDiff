"""Attach exact block/shape context without dumping prompts, tensors or credentials."""

from contextlib import contextmanager
import sys


def observed_bnb4_components(pipeline, requested):
    """Inspect the registered owners without moving or reading any tensor data."""
    selected = [
        name for name, config in (requested or {}).items()
        if name in {'unet', 'transformer', 'transformer_2', 'text_encoder', 'text_encoder_2', 'text_encoder_3'}
        and getattr(config, 'load_in_4bit', False) is True and getattr(config, 'quant_method', None) == 'bitsandbytes'
    ]
    if not selected:
        return {}

    # A request alone must never import or activate an optional runtime.
    bnb = sys.modules.get('bitsandbytes')
    if bnb is None:
        return {name: {'status': 'provider_not_loaded'} for name in selected}
    import torch
    from accelerate.hooks import CpuOffload, SequentialHook
    from diffusers.modular_pipelines.components_manager import CustomOffloadHook

    observations = {}
    for name in selected:
        model = getattr(pipeline, name, None)
        quantizer = getattr(model, 'hf_quantizer', None)
        layers = packed = double = 0
        devices, compute_dtypes = set(), set()
        for layer in model.modules() if isinstance(model, torch.nn.Module) else ():
            if not isinstance(layer, bnb.nn.Linear4bit):
                continue
            layers += 1
            compute_dtypes.add(str(layer.compute_dtype))
            weight = layer.weight
            state = getattr(weight, 'quant_state', None)
            if (isinstance(weight, bnb.nn.Params4bit) and weight.bnb_quantized is True
                    and weight.dtype is torch.uint8 and weight.device.type != 'meta'
                    and weight.quant_type == 'nf4' and isinstance(state, bnb.functional.QuantState)
                    and state.quant_type == 'nf4' and tuple(state.shape or ()) == (layer.out_features, layer.in_features)):
                packed += 1
                devices.add(str(weight.device))
                if (weight.compress_statistics is True and state.nested is True
                        and isinstance(state.state2, bnb.functional.QuantState)):
                    double += 1
        hook = getattr(model, '_hf_hook', None)
        hooks = hook.hooks if isinstance(hook, SequentialHook) else (hook,)
        observations[name] = {
            'quantizerClass': type(quantizer).__name__ if quantizer is not None else None,
            'isLoadedIn4bit': getattr(model, 'is_loaded_in_4bit', False) is True,
            'linear4bitLayers': layers, 'packedNf4Layers': packed, 'doubleQuantizedLayers': double,
            'computeDtypes': sorted(compute_dtypes), 'packedDevices': sorted(devices),
            'modelCpuOffloadTargets': sorted({
                str(item.execution_device) for item in hooks if isinstance(item, (CpuOffload, CustomOffloadHook))
            }),
        }
    return observations


@contextmanager
def modular_execution_diagnostics(block, state, *, path):
    try:
        yield
    except Exception as error:
        label = f"Modular block {'/'.join(path)} ({type(block).__name__})"
        if isinstance(error, MemoryError) or any(cls.__name__ == "OutOfMemoryError" for cls in type(error).__mro__):
            error.add_note(label)
            raise
        shapes = []
        for spec in getattr(block, "inputs", ()):
            if not spec.name:
                continue
            value = state.get(spec.name)
            shape = getattr(value, "shape", None)
            if shape is not None:
                shapes.append(f"{spec.name}={tuple(shape)}")
            if len(shapes) == 8:
                break
        details = f" Input shapes: {', '.join(shapes)}." if shapes else ""
        raise ValueError(
            f"{label}: {error}.{details} Inspect this block's connected inputs and component requirements; the saved graph was not repaired or changed."
        ) from error
