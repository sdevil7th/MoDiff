# Derived from cubiq/Mellon@5fd242921d13bff9fb03f4de405fdd39c2335e1f; modified by MoDiff.
from modiff.NodeBase import NodeBase
from PIL import Image, ImageColor, ImageOps
from modiff.config import CONFIG
from modiff.path_identifiers import resolve_runtime_input_path
from modiff.source_image_guidance import GUIDANCE_PORTS as GUIDANCE_FIELDS
from io import BytesIO
import logging
from utils.torch_utils import DEVICE_LIST, DEFAULT_DEVICE
from utils.paths import parse_filename
from utils.image import has_transparency
import hashlib
import json

logger = logging.getLogger('modiff')


def unpack_packed_latents(latents, height, width, vae_scale_factor):
    """Unpack FLUX-style latent patches for direct VAE previews."""

    batch_size, _num_patches, channels = latents.shape
    height = 2 * (int(height) // int(vae_scale_factor * 2))
    width = 2 * (int(width) // int(vae_scale_factor * 2))
    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    return latents.reshape(batch_size, channels // 4, height, width)


def decode_vae_latents(model, latents, size=None):
    """Decode standard or packed image latents without an experimental dependency."""

    from utils.torch_utils import TensorToImage

    if hasattr(model, 'post_quant_conv') and hasattr(model.post_quant_conv, 'parameters'):
        latents = latents.to(dtype=next(iter(model.post_quant_conv.parameters())).dtype)
    else:
        latents = latents.to(dtype=model.dtype)
    if size is not None:
        latents = unpack_packed_latents(
            latents,
            size[0],
            size[1],
            2 ** (len(model.config.block_out_channels) - 1),
        )
    shift_factor = getattr(model.config, 'shift_factor', 0) or 0
    latents = (latents / model.config.scaling_factor) + shift_factor
    images = model.decode(latents.to(model.device), return_dict=False)[0]
    images = images / 2 + 0.5
    return TensorToImage(images.to('cpu').detach().clone())

def collapse_single(values):
    return values[0] if len(values) == 1 else values


def flatten_pil_image_collection(value):
    """Normalize nested Diffusers image batches at the preview boundary.

    Some Diffusers pipelines preserve their batch grouping in the public
    output.  Qwen Image Layered, for example, returns one list of layer images
    per batch item.  That is already decoded media, not VAE latents.  Keep the
    pipeline value untouched upstream and flatten only for MoDiff's image
    preview/output node, whose contract is a single image or a flat image
    collection.
    """

    if isinstance(value, Image.Image):
        return [value]
    if isinstance(value, (list, tuple)):
        images = []
        for item in value:
            nested = flatten_pil_image_collection(item)
            if nested is None:
                return None
            images.extend(nested)
        return images
    return None

def alpha_to_mask(image):
    if has_transparency(image):
        return image.convert("RGBA").getchannel("A")
    return Image.new("L", image.size, 255)

class Load(NodeBase):
    """
    Load an image from a file
    """

    label = "Load Image"
    category = "image"
    resizable = True
    params = {
        "image": {
            "label": "Image",
            "display": "output",
            "type": "image",
        },
        'label': {
            "display": "ui_label",
            "value": "Load Image",
        },
        "file": {
            "label": False,
            "display": "filebrowser",
            "type": "str",
            "onChange": "show_authored_outputs",
            "fieldOptions": {
                "fileTypes": ["image"],
                "multiple": True,
            },
        },
        "alpha_channel": {
            "label": "Alpha Channel",
            "type": "string",
            "options": ["ignore", "add alpha", "remove alpha"],
            "default": "ignore",
        },
        "width": { "display": "output", "type": "int" },
        "height": { "display": "output", "type": "int" },
        "mask": { "display": "output", "type": "image", "label": "Alpha mask" },
        "source_hash": { "display": "output", "type": "str", "label": "Source hash" },
        "edit_mask": {"display": "output", "type": "image", "label": "Edit mask", "hidden": True},
        "structure_guide": {"display": "output", "type": "image", "label": "Structure guide", "hidden": True},
        "depth_map": {"display": "output", "type": "image", "label": "Prepared depth", "hidden": True},
        "pose_map": {"display": "output", "type": "image", "label": "Pose drawing", "hidden": True},
        "pose_joints": {"display": "output", "type": "collection", "label": "Normalized pose joints", "hidden": True},
        "regional_prompts": {"display": "output", "type": "collection", "label": "Regional prompts and masks", "hidden": True},
        "region_layout": {"display": "output", "type": "layout_conditioning", "label": "Regional prompt boxes", "hidden": True},
        "reference_images": {"display": "output", "type": "image", "label": "Ordered references", "hidden": True},
        "control_images": {"display": "output", "type": "image", "label": "Ordered control images", "hidden": True},
        "control_scales": {"display": "output", "type": "float", "label": "Control strengths", "hidden": True},
        "control_starts": {"display": "output", "type": "float", "label": "Control sampling starts", "hidden": True},
        "control_ends": {"display": "output", "type": "float", "label": "Control sampling ends", "hidden": True},
    }

    def show_authored_outputs(self, values, ref):
        from modiff.source_edits import image_edit_files, image_edit_values

        files = values.get("file") or []
        values = files if isinstance(files, list) else [files]
        outputs = {**image_edit_files(values), **image_edit_values(values)}
        self.set_field_visibility({key: key in outputs for key in ("edit_mask", "structure_guide", *GUIDANCE_FIELDS)})

    def execute(self, **kwargs):
        file = kwargs["file"]
        images = []
        widths = []
        heights = []
        masks = []
        source_hashes = []
        evidence_files = []

        file = file if isinstance(file, list) else [file]
        from modiff.source_edits import image_edit_files, image_edit_values
        authored = image_edit_values(file, load=True)
        for key, files in image_edit_files(file).items():
            batch = []
            for path in files:
                with Image.open(path) as derived:
                    batch.append(derived.copy())
            authored[key] = collapse_single(batch)
        for f in file:
            if f is None or f == "":
                continue
            original_value = str(f)

            try:
                if f.startswith("http://") or f.startswith("https://"):
                    from modiff.media_import import import_web_media

                    imported = import_web_media(f)
                    content = imported.read_bytes()
                else:
                    f = resolve_runtime_input_path(f)
                    if not f.exists():
                        continue
                    content = f.read_bytes()

                # Decode the exact snapshot whose bytes were hashed. Opening the
                # path again can read a replacement file after the hash read.
                source_hash = hashlib.sha256(content).hexdigest()
                with Image.open(BytesIO(content)) as decoded:
                    image = ImageOps.exif_transpose(decoded)
                    image.load()
                mask = alpha_to_mask(image)
                image = image.copy()

                alpha_channel = kwargs.get("alpha_channel", "ignore")
                if alpha_channel == "add alpha" and image.mode != "RGBA":
                    image = image.convert("RGBA")
                elif alpha_channel == "remove alpha" and has_transparency(image):
                    image = image.convert("RGBA").convert("RGB")
                    image.info.pop("transparency", None)
                images.append(image)
                widths.append(image.width)
                heights.append(image.height)
                masks.append(mask)
                source_hashes.append(source_hash)
                evidence_files.append({'sourceValue': original_value,
                                       'sha256': source_hash, 'byteSize': len(content)})
            except Exception as e:
                logger.error(f"Error loading image {f}: {e}")
                continue

        if len(images) == 0:
            raise ValueError("Load Image could not load any selected image. Check that the file or URL exists and is a supported image.")

        self.record_generation_inputs({
            "alpha_channel": kwargs.get("alpha_channel", "ignore"),
            "source_hashes": source_hashes,
            "source_widths": widths,
            "source_heights": heights,
            "source_modes": [image.mode for image in images],
        })
        from modiff.builtin_media_evidence import begin_media_capture
        begin_media_capture(self, kwargs, inputs={}, files={'file': evidence_files}).finish({'image': images})

        return {
            "image": collapse_single(images),
            "width": collapse_single(widths),
            "height": collapse_single(heights),
            "mask": collapse_single(masks),
            "source_hash": collapse_single(source_hashes),
            "edit_mask": authored.get("edit_mask"),
            "structure_guide": authored.get("structure_guide"),
            **{key: authored.get(key) for key in GUIDANCE_FIELDS},
        }

class Save(NodeBase):
    """
    Save an image to a file
    """

    label = "Save Image"
    category = "image"
    style = { "minWidth": 360 }
    resizable = True
    params = {
        "image": {
            "label": "Image",
            "display": "input",
            "type": "image",
        },
        "filename": {
            "label": "File",
            "type": "str",
            "default": "{PATH:images}/MoDiff_{HASH:6}.webp",
        },
        "quality": {
            "label": "Quality",
            "type": "int",
            "display": "slider",
            "default": 100,
            "min": 1,
            "max": 100
        },
        "metadata": {
            "label": "PNG Metadata",
            "display": "textarea",
            "type": "text",
            "default": "",
            "description": "Optional JSON metadata to embed into PNG outputs.",
        },
        "output": {
            "label": "Filename",
            "display": "output",
            "type": "str",
        },
        "saved_image_data": {
            "label": "Saved Images",
            "display": "output",
            "type": "image",
            "hidden": True,
        },
        "saved_images": {
            "label": "Saved Images",
            "display": "ui_image",
            "type": "url",
            "dataSource": "saved_image_data",
            "fieldOptions": {"format": "PNG"},
        },
    }

    def execute(self, **kwargs):
        from pathlib import Path

        image = kwargs.get("image")
        if not isinstance(image, list):
            image = [image]

        filename = kwargs.get("filename", "{PATH:images}/MoDiff_{HASH:6}.webp")
        extension = filename.split('.')[-1].lower()
        quality = kwargs.get("quality", 95)
        metadata = kwargs.get("metadata")
        output = []
        saved_images = []
        last_error = None

        for index, img in enumerate(image):
            if img is None:
                continue
            parsed_filename = parse_filename(filename, index=index)
            parsed_filename = Path(parsed_filename)

            if not parsed_filename.is_absolute():
                parsed_filename = Path(CONFIG.paths['data']) / parsed_filename

            try:
                if not parsed_filename.parent.exists():
                    parsed_filename.parent.mkdir(parents=True)

                if extension in ['jpg', 'jpeg']:
                    #image = img.convert("RGB")
                    img.save(parsed_filename, quality=quality)
                elif extension == 'png':
                    #image = img.convert("RGBA")
                    pnginfo = None
                    if metadata:
                        from PIL.PngImagePlugin import PngInfo
                        pnginfo = PngInfo()
                        try:
                            parsed_metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
                            if isinstance(parsed_metadata, dict):
                                for key, value in parsed_metadata.items():
                                    pnginfo.add_text(str(key), json.dumps(value) if not isinstance(value, str) else value)
                            else:
                                pnginfo.add_text("modiff_metadata", str(parsed_metadata))
                        except Exception:
                            pnginfo.add_text("modiff_metadata", str(metadata))
                    img.save(parsed_filename, pnginfo=pnginfo)
                elif extension == 'webp':
                    #image = img.convert("RGBA")
                    img.save(parsed_filename, quality=quality)
                else:
                    img.save(parsed_filename)
                output.append(str(parsed_filename))
                saved_images.append(img.copy())
            except Exception as e:
                logger.error(f"Error saving image {parsed_filename}: {e}")
                last_error = e

        if len(output) == 0:
            raise ValueError(
                "Save Image could not save any selected image. "
                "Check the input images, output filename, format and write access."
            ) from last_error
        if len(output) == 1:
            output = output[0]

        return { "output": output, "saved_image_data": collapse_single(saved_images) if saved_images else None }

class Preview(NodeBase):
    """
    Preview an image
    """
    label = "Preview Image"
    category = "image"
    resizable = True
    params = {
        "vae": { "type": "pipeline", "display": "input", "label": "VAE" },
        "device": { "type": "string", "default": DEFAULT_DEVICE, "options": DEVICE_LIST },
        "image": { "type": ["image", "latent"], "display": "input", "onChange": {
            "action": "show",
            "data": { True: ["vae", "device"], False: [] },
            "condition": { "type": "latent" }
        }},
        "preview": { "display": "ui_image", "type": "url", "dataSource": "output" },
        "output": { "type": "image", "display": "output", "label": "All images" },
        "export": { "type": "str", "default": "0", "description": "Export the image at the given index. Leave empty to export all images." },
        "filtered": { "type": "image", "display": "output", "label": "Selected image" },
    }

    def execute(self, **kwargs):
        image = kwargs["image"]
        export = kwargs["export"]
        from modiff.builtin_media_evidence import begin_media_capture
        capture = begin_media_capture(self, kwargs, inputs={'image': image})
        filtered = None
        if image is None:
            return {"output": None, "filtered": None}

        decoded_images = flatten_pil_image_collection(image)
        output = collapse_single(decoded_images) if decoded_images else image

        # if image is an Image or an array of Images, pass it to the preview
        if decoded_images is None:
            pipeline = kwargs["vae"]
            device = kwargs["device"]
            if pipeline is None:
                logger.error("VAE is required to decode latents")
                return {"output": None, "filtered": None}
            pipeline = pipeline.vae if hasattr(pipeline, 'vae') else pipeline
            if isinstance(image, list) or isinstance(image, tuple):
                output = self.mm_exec(
                    lambda: decode_vae_latents(pipeline, image[0], image[1]),
                    device,
                    models=[pipeline],
                )
            else:
                output = self.mm_exec(lambda: decode_vae_latents(pipeline, image), device, models=[pipeline])

        filtered = output
        if export != "":
            try:
                indices = [int(i.strip()) for i in str(export).split(",") if i.strip()]
                if len(indices) > 0:
                    if isinstance(output, list):
                        filtered = [output[i] for i in indices if 0 <= i < len(output)]
                        if len(filtered) == 0:
                            filtered = None
                        elif len(filtered) == 1:
                            filtered = filtered[0]
                    else:
                        filtered = output if 0 in indices else None
            except Exception:
                pass

        self.record_field_accounting(kwargs,
            consumed={'export': export, **({'device': kwargs['device']} if decoded_images is None else {})},
            inactive={'device': 'already-decoded-image'} if decoded_images is not None else {})
        capture.finish({'output': output, 'filtered': filtered})
        return {"output": output, "filtered": filtered}

class Resize(NodeBase):
    """
    Resize an image or a list of images
    """

    label = "Resize"
    category = "image"
    params = {
        "image": { "type": "image", "display": "input" },
        "method": { "type": "string", "default": "stretch", "options": ["stretch", "cover", "contain", "fit", "pad"],
                   "description": """
                   The method to use to resize the image.
                   `Stretch` will stretch the image to the given width and height.
                   `Cover` will resize to the maximum dimension that fits the given size keeping the aspect ratio.
                   `Contain` will resize to the minimum dimension that fits the given size keeping the aspect ratio.
                   `Fit` will resize to the given size and crop the excess.
                   `Pad` will resize to the given size and pad the excess space with black.
                    """
        },
        "width": { "type": "int", "default": 1024 },
        "height": { "type": "int", "default": 1024 },
        "multiple_of": { "label": "Multiple of", "type": "int", "default": 1, "min": 1, "description": "Ensure the resulting width and height are multiples of this value." },
        "interpolation": { "default": "bicubic", "options": ["nearest", "box", "bilinear", "hamming", "bicubic", "lanczos"] },
        "output": { "label": "Image", "type": "image", "display": "output" },
    }

    def execute(self, **kwargs):
        from utils.image import resize, fit, cover, contain, pad

        image = kwargs["image"]
        method = kwargs["method"]
        width = kwargs["width"]
        height = kwargs["height"]
        interpolation = kwargs["interpolation"]
        multiple_of = kwargs["multiple_of"]

        if multiple_of > 1:
            width = width // multiple_of * multiple_of
            height = height // multiple_of * multiple_of

        if method == "stretch":
            image = resize(image, width, height, interpolation)
        elif method == "cover":
            image = cover(image, width, height, interpolation)
        elif method == "contain":
            image = contain(image, width, height, interpolation)
        elif method == "fit":
            image = fit(image, width, height, interpolation)
        elif method == "pad":
            image = pad(image, width, height, interpolation)

        return {"output": image}


class Compare(NodeBase):
    label = "Image Compare"
    category = "image"
    resizable = True
    params = {
        "image_1": {
            "label": "Image From",
            "display": "input",
            "type": "image",
        },
        "image_2": {
            "label": "Image To",
            "display": "input",
            "type": "image",
        },
        "image_list": {
            "display": "output",
            "type": "image",
            "hidden": True
        },
        "compare": {
            "label": "Compare",
            "display": "ui_imagecompare",
            "type": "url",
            "dataSource": "image_list"
        },
    }

    def execute(self, **kwargs):
        image_1 = kwargs.get("image_1")
        image_2 = kwargs.get("image_2")
        image_1 = image_1[0] if isinstance(image_1, list) and len(image_1) > 0 else image_1
        image_2 = image_2[0] if isinstance(image_2, list) and len(image_2) > 0 else image_2

        return {
            "image_list": [image_1, image_2]
        }

class ApplyMask(NodeBase):
    label = "Apply Mask"
    category = "image"
    params = {
        "image": {
            "label": "Image",
            "display": "input",
            "type": "image",
        },
        "mask": {
            "label": "Mask",
            "display": "input",
            "type": "image",
        },
        "output": {
            "label": "Output",
            "display": "output",
            "type": "image",
        }
    }

    def execute(self, **kwargs):
        image = kwargs.get("image")
        mask = kwargs.get("mask")

        if image is None or mask is None:
            return {"output": None}

        image = [image] if not isinstance(image, list) else image
        mask = [mask] if not isinstance(mask, list) else mask

        if len(mask) < len(image):
            diff = len(image) - len(mask)
            mask = mask + [mask[-1]] * diff
        elif len(mask) > len(image):
            mask = mask[:len(image)]

        # Apply the mask to the image
        output = []
        for img, msk in zip(image, mask):
            img = img.convert("RGBA")
            msk = msk.convert("L")
            img.putalpha(msk)
            output.append(img)

        return {"output": output}

class Merge(NodeBase):
    label = "Merge Images"
    category = "image"
    params = {
        "image_from": {
            "label": "Image From",
            "display": "input",
            "type": "image",
        },
        "image_to": {
            "label": "Image To",
            "display": "input",
            "type": "image",
        },
        "mask": {
            "label": "Optional Mask",
            "display": "input",
            "type": "image",
            "description": "Optional mask to control the merging. If not provided, alpha compositing will be used."
        },
        "output": {
            "label": "Output",
            "display": "output",
            "type": "image",
        }
    }

    def execute(self, **kwargs):
        image_from = kwargs.get("image_from")
        image_to = kwargs.get("image_to")
        mask = kwargs.get("mask")

        if image_from is None or image_to is None:
            return {"output": None}

        image_from = [image_from] if not isinstance(image_from, list) else image_from
        image_to = [image_to] if not isinstance(image_to, list) else image_to
        if mask is not None:
            mask = [mask] if not isinstance(mask, list) else mask

        max_len = max(len(image_from), len(image_to), len(mask) if mask is not None else 0)

        def extend_list(lst, target_len):
            if len(lst) < target_len:
                return lst + [lst[-1]] * (target_len - len(lst))
            return lst[:target_len]

        image_from = extend_list(image_from, max_len)
        image_to = extend_list(image_to, max_len)
        if mask is not None:
            mask = extend_list(mask, max_len)
        else:
            mask = [None] * max_len

        output = []
        for img_from, img_to, msk in zip(image_from, image_to, mask):
            img_to = img_to.convert("RGBA")

            if img_from.size != img_to.size:
                img_from = img_from.resize(img_to.size, Image.Resampling.BICUBIC)
            img_from = img_from.convert("RGBA")

            if msk is not None:
                if msk.size != img_to.size:
                    msk = msk.resize(img_to.size, Image.Resampling.BICUBIC)
                msk = msk.convert("L")
                blended = Image.composite(img_from, img_to, msk)
            else:
                blended = Image.alpha_composite(img_to, img_from)

            output.append(blended)

        return {"output": output}


class ImageGrid(NodeBase):
    label = "Image Grid"
    category = "image"
    resizable = True
    params = {
        "images": {"label": "Images", "display": "input", "type": "image"},
        "columns": {"label": "Columns", "type": "int", "default": 2, "min": 1, "max": 100},
        "cell_width": {"label": "Cell Width (0 = auto)", "type": "int", "default": 0, "min": 0},
        "cell_height": {"label": "Cell Height (0 = auto)", "type": "int", "default": 0, "min": 0},
        "gap": {"label": "Gap", "type": "int", "default": 8, "min": 0, "max": 256},
        "background": {"label": "Background", "type": "string", "default": "#111111"},
        "fit": {"label": "Fit", "type": "string", "options": ["contain", "cover", "stretch"], "default": "contain"},
        "grid": {"label": "Grid", "display": "output", "type": "image"},
        "rows": {"label": "Rows", "display": "output", "type": "int"},
        "column_count": {"label": "Columns", "display": "output", "type": "int"},
    }

    def execute(self, **kwargs):
        images = kwargs.get("images")
        images = images if isinstance(images, (list, tuple)) else [images]
        images = [image for image in images if isinstance(image, Image.Image)]
        if not images:
            raise ValueError("Image Grid needs at least one image.")
        columns = max(1, min(len(images), int(kwargs.get("columns") or 1)))
        rows = (len(images) + columns - 1) // columns
        cell_width = int(kwargs.get("cell_width") or 0) or max(image.width for image in images)
        cell_height = int(kwargs.get("cell_height") or 0) or max(image.height for image in images)
        gap = max(0, int(kwargs.get("gap") or 0))
        try:
            background = ImageColor.getcolor(str(kwargs.get("background") or "#111111"), "RGBA")
        except ValueError as exc:
            raise ValueError("Image Grid background must be a CSS color such as #111111.") from exc
        canvas = Image.new(
            "RGBA",
            (columns * cell_width + (columns - 1) * gap, rows * cell_height + (rows - 1) * gap),
            background,
        )
        fit = str(kwargs.get("fit") or "contain")
        for index, image in enumerate(images):
            source = image.convert("RGBA")
            if fit == "stretch":
                tile = source.resize((cell_width, cell_height), Image.Resampling.LANCZOS)
            elif fit == "cover":
                tile = ImageOps.fit(source, (cell_width, cell_height), method=Image.Resampling.LANCZOS)
            else:
                tile = ImageOps.contain(source, (cell_width, cell_height), method=Image.Resampling.LANCZOS)
            column = index % columns
            row = index // columns
            x = column * (cell_width + gap) + (cell_width - tile.width) // 2
            y = row * (cell_height + gap) + (cell_height - tile.height) // 2
            canvas.alpha_composite(tile, (x, y))
        return {"grid": canvas, "rows": rows, "column_count": columns}


class SplitImageGrid(NodeBase):
    label = "Split Image Grid"
    category = "image"
    params = {
        "image": {"label": "Grid", "display": "input", "type": "image"},
        "rows": {"label": "Rows", "type": "int", "default": 2, "min": 1, "max": 100},
        "columns": {"label": "Columns", "type": "int", "default": 2, "min": 1, "max": 100},
        "gap": {"label": "Gap", "type": "int", "default": 0, "min": 0, "max": 256},
        "images": {"label": "Images", "display": "output", "type": "image"},
    }

    def execute(self, **kwargs):
        image = kwargs.get("image")
        if isinstance(image, list):
            image = image[0] if image else None
        if not isinstance(image, Image.Image):
            raise ValueError("Split Image Grid needs one image.")
        rows = max(1, int(kwargs.get("rows") or 1))
        columns = max(1, int(kwargs.get("columns") or 1))
        gap = max(0, int(kwargs.get("gap") or 0))
        content_width = image.width - gap * (columns - 1)
        content_height = image.height - gap * (rows - 1)
        if content_width < columns or content_height < rows:
            raise ValueError("Grid rows, columns, and gap leave no crop area.")
        cell_width = content_width // columns
        cell_height = content_height // rows
        output = []
        for row in range(rows):
            for column in range(columns):
                left = column * (cell_width + gap)
                top = row * (cell_height + gap)
                output.append(image.crop((left, top, left + cell_width, top + cell_height)))
        return {"images": output}
