"""Device selection for the pinned LongCat pipelines' token and image preparation."""

from diffusers import LongCatImageEditPipeline as SDKEditPipeline
from diffusers import LongCatImagePipeline as SDKImagePipeline


class _LongCatInputDevice:
    @property
    def device(self):
        device = super().device
        # Sequential offload leaves component weights on meta between forwards.
        # LongCat moves its inputs to pipeline.device before the encoder hook runs.
        encoder = getattr(self, "text_encoder", None)
        if device.type == "meta" and getattr(encoder, "_hf_hook", None) is not None:
            return getattr(self, "_offload_device", None) or device
        return device


class LongCatImagePipeline(_LongCatInputDevice, SDKImagePipeline):
    pass


class LongCatImageEditPipeline(_LongCatInputDevice, SDKEditPipeline):
    pass
