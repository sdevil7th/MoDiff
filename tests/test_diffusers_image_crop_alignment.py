"""Native crop outputs must line up with the source before the mask is applied."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

from modiff.model_artifact_catalog import catalog_revision
from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS, Inpaint, _tag_image_pipeline


class CropPipeline:
    _execution_device = "cpu"

    def __init__(self, output):
        self.output = output

    def __call__(self, *, image, mask_image, width, height, padding_mask_crop=None, **kwargs):
        self.padding = padding_mask_crop
        return SimpleNamespace(images=[self.output])


def render(name, source, mask, decoded, padding):
    pipeline = type(name, (CropPipeline,), {})(decoded)
    adapter = IMAGE_PIPELINE_ADAPTERS[name]
    repo = adapter.default_repo
    _tag_image_pipeline(pipeline, adapter, "inpaint", repo, "hub", catalog_revision(repo))
    with patch.object(VaeImageProcessor, "get_crop_region", wraps=VaeImageProcessor.get_crop_region) as region:
        result = Inpaint("crop-test").execute(
            pipeline=pipeline, image=source, mask_image=mask, prompt="Two colours",
            width=128, height=96, num_inference_steps=4, padding_mask_crop=padding,
        )
    assert pipeline.padding == (padding or None)
    return result["images"][0], region


@pytest.mark.parametrize("name,decoded_size", [
    ("ChromaInpaintPipeline", (128, 96)),
    ("FluxKontextInpaintPipeline", (160, 80)),  # native auto-resize changes the aspect ratio
])
def test_crop_is_returned_to_off_center_selection_before_one_soft_blend(name, decoded_size):
    source = Image.new("RGB", (128, 96), "black")
    mask = Image.new("L", source.size)
    mask.paste(255, (80, 20, 96, 36))
    mask.putpixel((84, 24), 128)
    decoded = Image.new("RGB", decoded_size, "blue")
    decoded.paste("red", (0, 0, decoded.width // 2, decoded.height))
    original = source.tobytes(), mask.tobytes()
    image, region = render(name, source, mask, decoded, 8)
    assert image.size == source.size
    assert image.getpixel((84, 24)) == (128, 0, 0)
    assert image.getpixel((92, 24)) == (0, 0, 255)
    assert image.getpixel((77, 24)) == source.getpixel((77, 24))
    assert (source.tobytes(), mask.tobytes()) == original
    region.assert_called_once_with(mask, *decoded_size, pad=8)


@pytest.mark.parametrize("name,padding", [
    ("ChromaInpaintPipeline", 0),
    ("FluxKontextInpaintPipeline", 0),
    ("FluxInpaintPipeline", 8),  # already restored by Diffusers
    ("QwenImageInpaintPipeline", 8),
])
def test_full_canvas_outputs_do_not_get_another_crop(name, padding):
    source = Image.new("RGB", (128, 96), "black")
    mask = Image.new("L", source.size)
    mask.paste(255, (92, 20, 108, 36))
    decoded = Image.new("RGB", source.size, "green")
    decoded.paste("blue", (92, 20, 108, 36))
    image, region = render(name, source, mask, decoded, padding)
    region.assert_not_called()
    assert image.getpixel((96, 24)) == (0, 0, 255)
    assert image.getpixel((89, 24)) == (0, 0, 0)
