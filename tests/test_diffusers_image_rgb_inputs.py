"""Source pixel channels at the ordinary image pipeline boundary."""
import unittest
from types import SimpleNamespace

from PIL import Image

from modiff.model_artifact_catalog import catalog_revision
from modules.DiffusersImage.main import (
    IMAGE_PIPELINE_ADAPTERS,
    Inpaint,
    _tag_image_pipeline,
    _vae_source_pixels,
)


class ImageSourceChannelTests(unittest.TestCase):
    def test_staged_fill_converts_only_the_vae_copy_and_keeps_the_composite_source(self):
        from diffusers.image_processor import VaeImageProcessor
        from modules.DiffusersImage.stage_execution import strategy_for_key

        class Fill:
            _execution_device = "cpu"
            vae = SimpleNamespace(config=SimpleNamespace(in_channels=3))
            image_processor = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=16)

            def __call__(self, **kwargs):
                self.seen = kwargs
                return SimpleNamespace(images=["latent"])

        owner = Fill()
        source = Image.new("RGBA", (32, 32), (10, 20, 30, 85))
        mask = Image.new("L", source.size, 0)
        encoding = SimpleNamespace(
            material={"prompt_embeds": None, "pooled_prompt_embeds": None},
            constraints={"width": 32, "height": 32},
            output_context={"source": source, "mask": mask},
        )
        values = {"seed": 7, "strength": 0.8, "guidance_scale": 30, "num_inference_steps": 50,
                  "max_sequence_length": 256}
        strategy = strategy_for_key("flux-fill-text:v1")
        self.assertEqual(strategy.denoise(owner, encoding, values, {}), ["latent"])
        self.assertEqual(tuple(owner.image_processor.preprocess(owner.seen["image"]).shape), (1, 3, 32, 32))
        self.assertIs(owner.seen["mask_image"], mask)
        self.assertIs(encoding.output_context["source"], source)
        self.assertEqual(source.mode, "RGBA")

    def test_qwen_edit_inpaint_sends_three_channels_and_keeps_the_explicit_mask(self):
        from diffusers.image_processor import VaeImageProcessor

        class QwenImageEditInpaintPipeline:
            _execution_device = "cpu"
            # AutoencoderKLQwenImage names its source channel count input_channels.
            vae = SimpleNamespace(config=SimpleNamespace(input_channels=3, z_dim=16))
            image_processor = VaeImageProcessor(vae_scale_factor=16)

            def __call__(self, **kwargs):
                self.source = kwargs["image"]
                self.mask = kwargs["mask_image"]
                self.pixels = self.image_processor.preprocess(self.source)
                return SimpleNamespace(images=[Image.new("RGB", self.source.size, "blue")])

        pipeline = QwenImageEditInpaintPipeline()
        adapter = IMAGE_PIPELINE_ADAPTERS[type(pipeline).__name__]
        repo = adapter.default_repo
        _tag_image_pipeline(pipeline, adapter, "inpaint", repo, "hub", catalog_revision(repo))
        source = Image.new("RGBA", (32, 32), (10, 20, 30, 85))
        mask = Image.new("L", source.size)
        mask.paste(255, (8, 8, 16, 16))
        before = source.tobytes(), mask.tobytes()
        result = Inpaint("source-channels").execute(
            pipeline=pipeline, image=source, mask_image=mask, prompt="Recolour the selected object."
        )

        self.assertEqual(tuple(pipeline.pixels.shape), (1, 3, 32, 32))
        self.assertEqual(pipeline.source.getpixel((0, 0)), (10, 20, 30))
        self.assertIs(pipeline.mask, mask)
        self.assertEqual((source.tobytes(), mask.tobytes()), before)
        output = result["images"][0]
        self.assertEqual(output.getpixel((0, 0)), (10, 20, 30))
        self.assertEqual(output.getpixel((9, 9)), (0, 0, 255))

    def test_rgb_source_channels_are_independent_of_the_latent_width(self):
        from diffusers.image_processor import VaeImageProcessor

        # Ordinary Qwen image-to-image and inpaint processors use the actual latent width.
        processor = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=16)
        source = Image.new("RGBA", (32, 32), (10, 20, 30, 85))
        for name in ("input_channels", "in_channels"):
            with self.subTest(name=name):
                pipeline = SimpleNamespace(
                    vae=SimpleNamespace(config=SimpleNamespace(**{name: 3})), image_processor=processor
                )
                rgb = _vae_source_pixels(pipeline, source)
                self.assertEqual(tuple(processor.preprocess(rgb).shape), (1, 3, 32, 32))

    def test_source_conversion_respects_rgba_vae_and_native_processor_modes(self):
        source = Image.new("RGBA", (16, 16), (15, 23, 73, 55))
        for channels, rgb, grayscale in ((4, False, False), (3, True, False), (3, False, True)):
            with self.subTest(channels=channels, rgb=rgb, grayscale=grayscale):
                processor = SimpleNamespace(vae_latent_channels=4, do_convert_rgb=rgb, do_convert_grayscale=grayscale)
                pipeline = SimpleNamespace(
                    vae=SimpleNamespace(config=SimpleNamespace(input_channels=channels)),
                    image_processor=SimpleNamespace(config=processor),
                )
                self.assertIs(_vae_source_pixels(pipeline, source), source)

    def test_movq_pixel_encoder_receives_rgb_for_each_pil_edit_input(self):
        from diffusers.image_processor import VaeImageProcessor

        processor = VaeImageProcessor(vae_scale_factor=8, vae_latent_channels=4)
        pipeline = SimpleNamespace(
            movq=SimpleNamespace(config=SimpleNamespace(in_channels=3)), image_processor=processor,
        )
        source = Image.new("RGBA", (32, 32), (12, 34, 56, 77))
        images = _vae_source_pixels(pipeline, [source, source])
        self.assertEqual(tuple(processor.preprocess(images).shape), (2, 3, 32, 32))
        self.assertEqual(source.getpixel((0, 0)), (12, 34, 56, 77))
        pipeline.vae = SimpleNamespace(config=SimpleNamespace(in_channels=4))
        self.assertIs(_vae_source_pixels(pipeline, source), source)
