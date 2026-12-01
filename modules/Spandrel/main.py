# Derived from cubiq/Mellon@5fd242921d13bff9fb03f4de405fdd39c2335e1f; modified by MoDiff.
import logging
import os
from os import path
from pathlib import Path
import shutil
import tempfile
import time

logger = logging.getLogger('modiff')

from modiff.NodeBase import NodeBase
from spandrel import ModelLoader
from utils.torch_utils import ImageToTensor, TensorToImage
from utils.image import resize
from modiff.config import CONFIG
from . import MODULE_MAP


def observed_placement(descriptor):
    """Inspect loaded tensor metadata inside the memory-manager lease, without copying weights."""
    import torch

    net = getattr(descriptor, "model", None)
    if not isinstance(net, torch.nn.Module):
        return None
    params = list(net.parameters())
    if not params:
        return None
    tensors = [*params, *net.buffers()]
    devices = sorted({str(t.device) for t in tensors})
    dtypes = sorted({str(t.dtype).removeprefix("torch.") for t in tensors if t.is_floating_point()})
    device_types = {tensor.device.type for tensor in tensors} & {"cpu", "cuda", "mps", "xpu"}
    return {
        "schemaVersion": 1,
        "source": "upscaler-inference",
        "modelClass": type(net).__name__[:128],
        "floatingDtypes": dtypes,
        "devices": devices,
        "parameterCount": len(params),
        "nonFloatingParameters": sum(not parameter.is_floating_point() for parameter in params),
        "quantizedTensors": sum(tensor.is_quantized for tensor in tensors),
        "hookedModules": sum(
            bool(getattr(module, "_hf_hook", None) or getattr(module, "_diffusers_hook", None)
                 or module._forward_pre_hooks or module._forward_hooks)
            for module in net.modules()
        ),
        "autocastEnabled": any(torch.is_autocast_enabled(kind) for kind in device_types),
    }


class Upscaler(NodeBase):
    params = MODULE_MAP["Upscaler"]["params"]

    def update_model_selection(self, values, ref):
        from modiff.controlled_artifacts import pin_upscaler_model_selection

        selection = values.get("model_id")
        if not selection or isinstance(selection, dict) and not selection.get("value"):
            return
        self.set_field_value({"model_id": pin_upscaler_model_selection(selection)})

    def __init__(self, node_id=None):
        super().__init__(node_id)

        self._model_path = None
        self._model = None
        self.last_inference_placement = None

    def execute(self, **kwargs):
        from modiff.builtin_media_evidence import enabled as capture_enabled

        self.last_inference_placement = None
        self._check_upscale_interrupt()
        image = kwargs.get("image")
        model_id = kwargs.get("model_id", None)
        model_source = model_id.get('source', 'local') if isinstance(model_id, dict) else 'local'
        model_path = model_id.get('value', None) if isinstance(model_id, dict) else model_id
        downscale = kwargs.get("downscale", 1.0)
        tile_size = int(kwargs.get("tile_size", 256) or 0)
        tile_overlap = int(kwargs.get("tile_overlap", 32) or 0)
        device = kwargs.get("device")
        online_status = CONFIG.hf['online_status']

        if not model_path:
            raise ValueError("Model ID is required")

        exact_artifact = isinstance(model_id, dict) and any(
            model_id.get(key) not in (None, '') for key in ('revision', 'sha256', 'byteSize')
        )
        reviewed_suffix = None
        if exact_artifact:
            from modiff.controlled_artifacts import resolve_upscaler_artifact

            resolved_artifact = resolve_upscaler_artifact(model_id)
            model_path = str(resolved_artifact.path)
            reviewed_suffix = Path(resolved_artifact.receipt["artifact"]["weightName"]).suffix.lower()
        elif model_source == 'hub':
            from utils.huggingface import cached_file_path

            if model_path.endswith((".safetensors", ".pt", ".pth", ".ckpt", ".pkl", ".bin")):
                path_segments = model_path.split('/')
                if len(path_segments) < 3:
                    raise ValueError(f"Invalid model path: {model_path}")

                file = '/'.join(path_segments[2:])
                repo_id = '/'.join(path_segments[:2])
                model_path = cached_file_path(repo_id, file)
            else:
                raise ValueError(
                    "A Hub upscaler must include a pinned filename, for example "
                    "amd/realesrgan-x4plus/RealESRGAN_x4plus.pth. Install that file through Model Manager first."
                )

            if not model_path:
                offline_hint = (
                    " Leave Offline mode before downloading, or add the pinned file to the cache manually."
                    if online_status == "Offline" else ""
                )
                raise FileNotFoundError(
                    f"Upscaler {repo_id}/{file} is not installed. Install the pinned file through Model Manager first."
                    + offline_hint
                )

        else:
            # check if path is absolute
            if not path.isabs(model_path):
                model_path = path.join(CONFIG.paths['models'], model_path)
            # check if file exist
            if not path.isfile(model_path):
                logger.error(f"Model {model_path} not found")
                return {"output": None}

        if not model_path:
            raise ValueError(f"Invalid model path: {model_path}")

        try:
            if model_path == self._model_path and self._model is not None:
                model = self._model
            else:
                loader_path = model_path
                temporary_loader_path = None
                if reviewed_suffix and not Path(model_path).suffix:
                    loader_dir = Path(CONFIG.paths["temp"]) / "spandrel-loader"
                    loader_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                    descriptor, alias = tempfile.mkstemp(prefix="verified-", suffix=reviewed_suffix, dir=loader_dir)
                    os.close(descriptor)
                    os.unlink(alias)
                    try:
                        os.link(model_path, alias)
                    except OSError:
                        shutil.copyfile(model_path, alias)
                    loader_path = alias
                    temporary_loader_path = alias
                try:
                    model = ModelLoader().load_from_file(loader_path).eval()
                finally:
                    if temporary_loader_path:
                        Path(temporary_loader_path).unlink(missing_ok=True)
                self._model_path = model_path
                self._model = model
        except Exception as e:
            logger.error(f"Error loading Spandrel model {model_path}")
            raise e

        self.mm_add(model, priority=0)
        started_at = time.perf_counter()

        def frame_progress(completed, total):
            self._check_upscale_interrupt()
            elapsed = max(0.0, time.perf_counter() - started_at)
            average = elapsed / completed if completed else None
            self.progress(
                int(100 * completed / total) if total else 100,
                phase="upscaling",
                message=f"Upscaling frame {completed}/{total}",
                current_step=completed,
                total_steps=total,
                elapsed_seconds=elapsed,
                average_step_seconds=average,
                eta_seconds=average * (total - completed) if average is not None else None,
            )

        def execute_on_device():
            placement = observed_placement(model) if exact_artifact and capture_enabled() else None
            result = Upscaler.upscale(
                image, model, tile_size=tile_size, tile_overlap=tile_overlap,
                check_interrupt=self._check_upscale_interrupt, frame_progress=frame_progress,
            )
            self.last_inference_placement = placement
            return result

        output = self.mm_exec(execute_on_device, device, models=[model])

        if downscale != 1.0:
            output = [resize(o, int(o.width * downscale), int(o.height * downscale), resample='LANCZOS') for o in output]

        if self.last_inference_placement and isinstance(self._execution_input_record, dict):
            self._execution_input_record["inferencePlacement"] = {**self.last_inference_placement, "batches": 1}
        return { "output": output }

    def _check_upscale_interrupt(self):
        if self._interrupt:
            raise InterruptedError("Execution interrupted by the user at an upscaler tile boundary.")

    @staticmethod
    def _upscale_tensor_tiled(image, model, tile_size=256, tile_overlap=32, *, check_interrupt=None):
        """Upscale one BCHW tensor without retaining full-resolution GPU features.

        ESRGAN-style networks can require tens of GiB of temporary activation
        memory for a 1024px input even though the model itself is small. Process
        overlapping input tiles and copy only each tile's non-overlap core into
        a CPU output tensor. This keeps the node model-agnostic while preserving
        seamless context around every tile boundary.
        """
        import torch

        if check_interrupt is not None:
            check_interrupt()
        if image.ndim == 3:
            image = image.unsqueeze(0)
        height, width = image.shape[-2:]
        tile_size = max(0, int(tile_size or 0))
        if tile_size == 0 or (height <= tile_size and width <= tile_size):
            output = model(image.to(model.device)).to("cpu")
            if check_interrupt is not None:
                check_interrupt()
            return output

        overlap = max(0, min(int(tile_overlap or 0), tile_size // 2))
        output = None
        scale_y = scale_x = None
        for top in range(0, height, tile_size):
            bottom = min(top + tile_size, height)
            input_top = max(0, top - overlap)
            input_bottom = min(height, bottom + overlap)
            for left in range(0, width, tile_size):
                if check_interrupt is not None:
                    check_interrupt()
                right = min(left + tile_size, width)
                input_left = max(0, left - overlap)
                input_right = min(width, right + overlap)
                tile = image[..., input_top:input_bottom, input_left:input_right].to(model.device)
                tile_output = model(tile).to("cpu")
                del tile
                if check_interrupt is not None:
                    check_interrupt()

                current_scale_y = tile_output.shape[-2] // (input_bottom - input_top)
                current_scale_x = tile_output.shape[-1] // (input_right - input_left)
                if current_scale_y <= 0 or current_scale_x <= 0:
                    raise ValueError("Upscaler returned an invalid spatial scale.")
                if output is None:
                    scale_y, scale_x = current_scale_y, current_scale_x
                    output = torch.empty(
                        (tile_output.shape[0], tile_output.shape[1], height * scale_y, width * scale_x),
                        dtype=tile_output.dtype,
                        device="cpu",
                    )
                elif (current_scale_y, current_scale_x) != (scale_y, scale_x):
                    raise ValueError("Upscaler returned an inconsistent spatial scale between tiles.")

                crop_top = (top - input_top) * scale_y
                crop_left = (left - input_left) * scale_x
                crop_bottom = crop_top + (bottom - top) * scale_y
                crop_right = crop_left + (right - left) * scale_x
                output[..., top * scale_y:bottom * scale_y, left * scale_x:right * scale_x] = tile_output[
                    ..., crop_top:crop_bottom, crop_left:crop_right
                ]
                del tile_output

        if output is None:
            raise ValueError("Upscaler received an empty image tensor.")
        return output

    @staticmethod
    def upscale(image, model, tile_size=256, tile_overlap=32, *, check_interrupt=None, frame_progress=None):
        image = ImageToTensor(image)
        image = image if isinstance(image, list) else [image]
        output = []
        if frame_progress is not None:
            frame_progress(0, len(image))

        for img in image:
            if img.ndim == 3:
                img = img.unsqueeze(0)
            # remove alpha channel
            if img.shape[1] == 4:
                img = img[:, :3]

            output.append(
                Upscaler._upscale_tensor_tiled(
                    img,
                    model,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                    check_interrupt=check_interrupt,
                )
            )
            if frame_progress is not None:
                frame_progress(len(output), len(image))
        del image

        if output:
            output = TensorToImage(output)

        return output
