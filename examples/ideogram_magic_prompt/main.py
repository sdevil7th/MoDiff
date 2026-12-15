"""Private example provider. Only a reviewed, explicitly enabled copy may run."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from modiff.NodeBase import NodeBase
from .artifacts import PUBLISHER, verified_inputs


def _check_publisher():
    for name, digest in PUBLISHER.items():
        path = Path(__file__).with_name(Path(name).name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Prepare and review both pinned Magic Prompt source files before activation.")


@contextmanager
def _adapt(encoder, directory, device, check):
    """Scope the adapter, interrupt hook and device move to this preview."""
    from peft.tuners.tuners_utils import cast_adapter_dtype

    if getattr(encoder, "peft_config", None) or getattr(encoder, "_hf_peft_config_loaded", False):
        raise ValueError("Magic Prompt needs a text encoder without another active adapter.")
    name = "magic_prompt"
    home = next(encoder.parameters()).device
    options = {"adapter_name": name, "adapter_kwargs": {"local_files_only": True}}
    # Check at each language-model step. The publisher's generation method
    # doesn't accept a stopping criterion, and a single turn can take minutes.
    hook = encoder.register_forward_pre_hook(check)
    try:
        encoder.load_adapter(str(directory), **options)
        check()
        # Restore the trained FP32 values after the initial BF16 attachment.
        cast_adapter_dtype(encoder, name)
        encoder.load_adapter(str(directory), hotswap=True, **options)
        encoder.to(device)
        encoder.enable_adapters()
        check()
        yield
    finally:
        hook.remove()
        try:
            if name in (getattr(encoder, "peft_config", None) or {}):
                try:
                    encoder.disable_adapters()
                finally:
                    encoder.delete_adapter(name)
        finally:
            if next(encoder.parameters()).device != home:
                encoder.to(home)
        if getattr(encoder, "peft_config", None) or getattr(encoder, "_hf_peft_config_loaded", False):
            raise RuntimeError("Text encoder cleanup failed. Release the model before running again.")


def _rewrite(encoder, device, inputs, check, progress):
    import torch
    from diffusers import ModularPipeline
    from transformers import Qwen3VLProcessor
    from .block import Ideogram46AutoPromptUpsampleStep
    from .modeling_prompt_enhancer import Ideogram46PromptEnhancerHead

    with verified_inputs() as root:
        check()
        processor = Qwen3VLProcessor.from_pretrained(str(root), local_files_only=True)
        head = Ideogram46PromptEnhancerHead.from_pretrained(
            str(root / "prompt_enhancer_head"), torch_dtype=torch.bfloat16, use_safetensors=True,
            local_files_only=True,
        ).to(device)
        check()
        with _adapt(encoder, root / "magic_prompt_lora", device, check):
            expansion = ModularPipeline(blocks=Ideogram46AutoPromptUpsampleStep())
            expansion.update_components(text_encoder=encoder, processor=processor, prompt_enhancer_head=head)
            if expansion.text_encoder is not encoder:
                raise RuntimeError("Magic Prompt must use the connected image pipeline's text encoder.")
            generator = torch.Generator(device=device).manual_seed(inputs["seed"])
            options = {"width": inputs["width"], "height": inputs["height"]}
            if "image" in inputs:
                sources = inputs["image"]
                if not isinstance(sources, (list, tuple)):
                    sources = [sources]
                options = {"reference_images": [source.convert("RGB") for source in sources]}
            check()
            progress(15, phase="encoding", message="Writing the suggestion")
            return expansion(prompt=inputs["prompt"], generator=generator, output="prompt", **options)


class ExpandPrompt(NodeBase):
    """Preview a structured caption using the connected image model and its ordered references."""

    label = "Magic Prompt"
    category = "Text"
    params = {
        "pipeline": {
            "label": "Image pipeline", "type": "image_diffusion_pipeline", "display": "input", "required": True,
            "promptPreview": {
                "schemaVersion": 1, "label": "Magic Prompt", "pipelineClass": "Ideogram46Pipeline",
                "modelId": "ideogram-ai/Ideogram-4.6-dev", "revision": "3293483fef40536b15b2edbb9696ecb870432493",
                "profileId": "ideogram-46-dev:direct", "modes": ["text_to_image", "edit_image", "multi_image_reference_edit"],
                "maxReferences": 8, "dtypes": ["bfloat16"], "deviceTypes": ["cuda"],
                "maxPromptCharacters": 8192, "maxCaptionCharacters": 65536,
            },
        },
        "prompt": {"label": "Original prompt", "type": "string", "display": "textarea", "default": ""},
        "reference": {"label": "Source images", "type": "image", "display": "input", "required": False},
        "expected_references": {
            "label": "Expected source count", "type": "int", "default": -1, "min": -1, "max": 8, "hidden": True,
        },
        "width": {"type": "int", "default": 1024},
        "height": {"type": "int", "default": 1024},
        "seed": {"label": "Prompt seed", "type": "int", "default": 173, "min": 0, "max": 4294967295},
        "caption": {"label": "Rewritten prompt", "type": "string", "display": "output"},
    }

    def _check(self, *_args):
        if self._interrupt:
            raise InterruptedError("Magic Prompt cancelled.")

    def execute(self, pipeline, prompt, width, height, seed, reference=None, expected_references=-1):
        import torch
        from modules.DiffusersImage.main import preflight_image_action

        spec = type(self).params["pipeline"]["promptPreview"]
        if (type(pipeline).__name__ != spec["pipelineClass"]
                or getattr(pipeline, "_modiff_image_repo", None) != spec["modelId"]
                or getattr(pipeline, "_modiff_image_revision", None) != spec["revision"]
                or getattr(pipeline, "_modiff_image_source", None) != "hub"
                or getattr(pipeline, "_modiff_image_mode", None) not in spec["modes"]):
            raise ValueError("Choose the pinned Ideogram 4.6 model in Model Setup to use Magic Prompt.")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > spec["maxPromptCharacters"]:
            raise ValueError("Enter an instruction of 1 to 8192 characters.")
        # A failed decode can shorten the list and silently change which
        # image is the anchor. Manual custom nodes can omit the count.
        if type(expected_references) is not int or not -1 <= expected_references <= spec["maxReferences"]:
            raise ValueError("Expected source count must be an integer from -1 to 8.")
        count = len(reference) if isinstance(reference, (tuple, list)) else int(reference is not None)
        if expected_references >= 0 and expected_references != count:
            noun = "source image" if expected_references == 1 else "source images"
            raise ValueError(f"Expected {expected_references} {noun}, received {count}. Check the files in Media Input.")
        values = dict(prompt=prompt, width=width, height=height, seed=seed)
        if reference is not None:
            # The publisher takes aspect ratios from the ordered source
            # images. Inactive custom dimensions must not change an edit.
            values.update(image=reference, edit_size="Match first image")
        adapter, inputs = preflight_image_action(pipeline, "Edit" if reference is not None else "Generate", values)
        if adapter.evaluation_profile_id != spec["profileId"]:
            raise ValueError("Choose the reviewed image profile.")
        device = torch.device(pipeline._execution_device)
        encoder = pipeline.text_encoder
        if device.type != "cuda" or next(encoder.parameters()).dtype != torch.bfloat16:
            raise ValueError("Magic Prompt needs a BF16 text encoder and a CUDA or ROCm device.")
        self._check()
        self.progress(5, phase="encoding", message="Preparing the prompt rewriter")
        captions = _rewrite(encoder, device, inputs, self._check, self.progress)
        self._check()
        if (not isinstance(captions, list) or len(captions) != 1 or not isinstance(captions[0], str)
                or len(captions[0]) > spec["maxCaptionCharacters"]):
            raise ValueError("Magic Prompt did not return a single caption.")
        parsed = json.loads(captions[0])
        key = "instruction_caption" if reference is not None else "compositional_deconstruction"
        if not isinstance(parsed, dict) or not isinstance(parsed.get(key), dict) or not parsed[key]:
            raise ValueError("Magic Prompt returned an incomplete caption. Try a more specific instruction.")
        self.progress(100, phase="encoding", message="Prompt ready for review")
        return {"caption": captions[0]}
