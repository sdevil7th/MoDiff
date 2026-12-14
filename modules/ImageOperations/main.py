"""Model-neutral, deterministic image processing nodes."""

from __future__ import annotations

import math
import random
from typing import Any

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

from modiff.NodeBase import NodeBase
from utils.image import has_transparency


MAX_IMAGE_COUNT = 64
MAX_IMAGE_PIXELS = 16_777_216
MAX_TOTAL_PIXELS = 67_108_864
MAX_TILE_COUNT = 64
FILTER_OPERATIONS = [
    "gaussian_blur",
    "box_blur",
    "sharpen",
    "unsharp_mask",
    "glow",
    "film_grain",
    "chromatic_aberration",
]
IMAGE_CHANNELS = ["red", "green", "blue", "alpha", "luminance"]
MASK_CHANNELS = ["luminance", "alpha", "red", "green", "blue"]
RESIZE_FIT_MODES = ["stretch", "contain", "cover"]
RESIZE_RESAMPLING = ["nearest", "bilinear", "bicubic", "lanczos"]
STITCH_BACKGROUNDS = ["white", "black", "transparent"]
IMAGE_OPERATION_MODES = [
    "image_adjustment",
    "image_filter",
    "image_crop",
    "image_upscale",
    "image_stitch",
    "image_tile",
    "image_channels",
    "mask_composite",
]
IMAGE_OPERATION_PIPELINE_CLASS = "BuiltinImageOperationV1"


def _bounded_number(
    value: Any,
    *,
    name: str,
    minimum: float,
    maximum: float,
) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return number


def _images(value: Any, *, name: str = "image") -> tuple[list[Image.Image], bool]:
    singular = isinstance(value, Image.Image)
    values = [value] if singular else value
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} needs one or more images.")
    if len(values) > MAX_IMAGE_COUNT:
        raise ValueError(f"{name} accepts at most {MAX_IMAGE_COUNT} images per execution.")
    output = []
    total_pixels = 0
    for index, item in enumerate(values):
        if not isinstance(item, Image.Image):
            raise TypeError(f"{name} item {index + 1} must be a PIL image.")
        pixels = item.width * item.height
        if item.width < 1 or item.height < 1 or pixels > MAX_IMAGE_PIXELS:
            raise ValueError(f"{name} item {index + 1} must contain between 1 and {MAX_IMAGE_PIXELS} pixels.")
        total_pixels += pixels
        if total_pixels > MAX_TOTAL_PIXELS:
            raise ValueError(f"{name} exceeds the {MAX_TOTAL_PIXELS}-pixel execution limit.")
        output.append(item)
    return output, singular


def _collapse(values: list[Image.Image], singular: bool) -> Image.Image | list[Image.Image]:
    return values[0] if singular else values


def _split_color_alpha(image: Image.Image) -> tuple[Image.Image, Image.Image | None]:
    if has_transparency(image):
        rgba = image.convert("RGBA")
        return rgba.convert("RGB"), rgba.getchannel("A")
    return image.convert("RGB"), None


def _restore_alpha(image: Image.Image, alpha: Image.Image | None) -> Image.Image:
    if alpha is None:
        return image
    output = image.convert("RGBA")
    output.putalpha(alpha)
    return output


def _point_gain(channel: Image.Image, gain: float) -> Image.Image:
    return channel.point([max(0, min(255, round(index * gain))) for index in range(256)])


class AdjustImage(NodeBase):
    """Apply bounded color and tone adjustments while preserving alpha."""

    label = "Adjust Image"
    category = "Image Operations"
    resizable = True
    params = {
        "image": {"label": "Image", "display": "input", "type": "image"},
        "brightness": {
            "label": "Brightness",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 4.0,
            "step": 0.05,
        },
        "contrast": {
            "label": "Contrast",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 4.0,
            "step": 0.05,
        },
        "saturation": {
            "label": "Saturation",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 4.0,
            "step": 0.05,
        },
        "sharpness": {
            "label": "Sharpness",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 4.0,
            "step": 0.05,
        },
        "gamma": {
            "label": "Gamma",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.1,
            "max": 4.0,
            "step": 0.05,
        },
        "temperature": {
            "label": "Temperature",
            "display": "slider",
            "type": "float",
            "default": 0.0,
            "min": -1.0,
            "max": 1.0,
            "step": 0.05,
        },
        "tint": {
            "label": "Tint",
            "display": "slider",
            "type": "float",
            "default": 0.0,
            "min": -1.0,
            "max": 1.0,
            "step": 0.05,
        },
        "output": {"label": "Adjusted Image", "display": "output", "type": "image"},
    }

    def execute(self, **kwargs):
        images, singular = _images(kwargs.get("image"))
        brightness = _bounded_number(kwargs.get("brightness", 1.0), name="Brightness", minimum=0, maximum=4)
        contrast = _bounded_number(kwargs.get("contrast", 1.0), name="Contrast", minimum=0, maximum=4)
        saturation = _bounded_number(kwargs.get("saturation", 1.0), name="Saturation", minimum=0, maximum=4)
        sharpness = _bounded_number(kwargs.get("sharpness", 1.0), name="Sharpness", minimum=0, maximum=4)
        gamma = _bounded_number(kwargs.get("gamma", 1.0), name="Gamma", minimum=0.1, maximum=4)
        temperature = _bounded_number(kwargs.get("temperature", 0.0), name="Temperature", minimum=-1, maximum=1)
        tint = _bounded_number(kwargs.get("tint", 0.0), name="Tint", minimum=-1, maximum=1)
        gamma_lut = [round(((index / 255) ** (1 / gamma)) * 255) for index in range(256)]
        output = []
        for source in images:
            image, alpha = _split_color_alpha(source)
            image = ImageEnhance.Brightness(image).enhance(brightness)
            image = ImageEnhance.Contrast(image).enhance(contrast)
            image = ImageEnhance.Color(image).enhance(saturation)
            image = ImageEnhance.Sharpness(image).enhance(sharpness)
            image = image.point(gamma_lut * 3)
            red, green, blue = image.split()
            red = _point_gain(red, 1 + temperature * 0.5 - tint * 0.15)
            green = _point_gain(green, 1 + tint * 0.35)
            blue = _point_gain(blue, 1 - temperature * 0.5 - tint * 0.15)
            output.append(_restore_alpha(Image.merge("RGB", (red, green, blue)), alpha))
        return {"output": _collapse(output, singular)}


def _shift_channel(channel: Image.Image, offset: int) -> Image.Image:
    output = Image.new("L", channel.size, 0)
    width, height = channel.size
    if offset >= 0:
        if offset < width:
            output.paste(channel.crop((0, 0, width - offset, height)), (offset, 0))
    elif -offset < width:
        output.paste(channel.crop((-offset, 0, width, height)), (0, 0))
    return output


class FilterImage(NodeBase):
    """Apply one deterministic bounded filter to an image collection."""

    label = "Filter Image"
    category = "Image Operations"
    resizable = True
    params = {
        "image": {"label": "Image", "display": "input", "type": "image"},
        "operation": {
            "label": "Filter",
            "type": "string",
            "options": FILTER_OPERATIONS,
            "default": "gaussian_blur",
        },
        "amount": {
            "label": "Amount",
            "display": "slider",
            "type": "float",
            "default": 1.0,
            "min": 0.0,
            "max": 32.0,
            "step": 0.25,
        },
        "threshold": {
            "label": "Threshold",
            "display": "slider",
            "type": "int",
            "default": 3,
            "min": 0,
            "max": 255,
        },
        "seed": {"label": "Seed", "type": "int", "default": 0},
        "output": {"label": "Filtered Image", "display": "output", "type": "image"},
    }

    def execute(self, **kwargs):
        images, singular = _images(kwargs.get("image"))
        operation = str(kwargs.get("operation") or "gaussian_blur")
        allowed = set(FILTER_OPERATIONS)
        if operation not in allowed:
            raise ValueError(f"Unsupported image filter {operation!r}.")
        amount = _bounded_number(kwargs.get("amount", 1.0), name="Filter amount", minimum=0, maximum=32)
        threshold = int(_bounded_number(kwargs.get("threshold", 3), name="Filter threshold", minimum=0, maximum=255))
        try:
            seed = int(kwargs.get("seed", 0))
        except (TypeError, ValueError) as error:
            raise ValueError("Filter seed must be an integer.") from error
        output = []
        for image_index, source in enumerate(images):
            image, alpha = _split_color_alpha(source)
            if operation == "gaussian_blur":
                filtered = image.filter(ImageFilter.GaussianBlur(radius=amount))
            elif operation == "box_blur":
                filtered = image.filter(ImageFilter.BoxBlur(radius=amount))
            elif operation == "sharpen":
                filtered = ImageEnhance.Sharpness(image).enhance(1 + amount)
            elif operation == "unsharp_mask":
                filtered = image.filter(
                    ImageFilter.UnsharpMask(
                        radius=max(0.1, amount),
                        percent=min(500, round(amount * 50)),
                        threshold=threshold,
                    )
                )
            elif operation == "glow":
                blurred = image.filter(ImageFilter.GaussianBlur(radius=amount))
                filtered = ImageChops.screen(image, blurred)
            elif operation == "film_grain":
                generator = random.Random(seed + image_index)
                amplitude = min(64, round(amount * 2))
                noise = bytes(generator.randrange(256 - amplitude, 256) for _ in range(image.width * image.height))
                noise_image = Image.frombytes("L", image.size, noise).convert("RGB")
                filtered = ImageChops.multiply(image, noise_image)
            else:
                offset = round(amount)
                red, green, blue = image.split()
                filtered = Image.merge(
                    "RGB",
                    (_shift_channel(red, offset), green, _shift_channel(blue, -offset)),
                )
            output.append(_restore_alpha(filtered, alpha))
        return {"output": _collapse(output, singular)}


class CropImage(NodeBase):
    """Crop images to one explicit bounded rectangle."""

    label = "Crop Image"
    category = "Image Operations"
    params = {
        "image": {"label": "Image", "display": "input", "type": "image"},
        "x": {"label": "Left", "type": "int", "default": 0, "min": 0, "max": 32767},
        "y": {"label": "Top", "type": "int", "default": 0, "min": 0, "max": 32767},
        "width": {
            "label": "Width (0 = remaining)",
            "type": "int",
            "default": 0,
            "min": 0,
            "max": 32768,
        },
        "height": {
            "label": "Height (0 = remaining)",
            "type": "int",
            "default": 0,
            "min": 0,
            "max": 32768,
        },
        "output": {"label": "Cropped Image", "display": "output", "type": "image"},
        "output_width": {"label": "Width", "display": "output", "type": "int"},
        "output_height": {"label": "Height", "display": "output", "type": "int"},
    }

    def execute(self, **kwargs):
        images, singular = _images(kwargs.get("image"))
        values = {}
        for name, maximum in (("x", 32767), ("y", 32767), ("width", 32768), ("height", 32768)):
            try:
                value = int(kwargs.get(name, 0))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Crop {name} must be an integer.") from error
            if not 0 <= value <= maximum:
                raise ValueError(f"Crop {name} must be between 0 and {maximum}.")
            values[name] = value
        output = []
        output_sizes = set()
        for image in images:
            if values["x"] >= image.width or values["y"] >= image.height:
                raise ValueError("Crop origin must be inside every input image.")
            right = image.width if values["width"] == 0 else values["x"] + values["width"]
            bottom = image.height if values["height"] == 0 else values["y"] + values["height"]
            right = min(image.width, right)
            bottom = min(image.height, bottom)
            if right <= values["x"] or bottom <= values["y"]:
                raise ValueError("Crop rectangle must contain at least one pixel.")
            cropped = image.crop((values["x"], values["y"], right, bottom))
            output.append(cropped)
            output_sizes.add(cropped.size)
        if len(output_sizes) != 1:
            raise ValueError("Crop output dimensions must match across an image collection.")
        width, height = next(iter(output_sizes))
        return {
            "output": _collapse(output, singular),
            "output_width": width,
            "output_height": height,
        }


class ResizeImage(NodeBase):
    """Resize images with one bounded traditional interpolation contract."""

    label = "Resize Image"
    category = "Image Operations"
    params = {
        "image": {"label": "Image", "display": "input", "type": "image"},
        "width": {"label": "Target Width", "type": "int", "default": 1024, "min": 1, "max": 8192},
        "height": {"label": "Target Height", "type": "int", "default": 1024, "min": 1, "max": 8192},
        "fit_mode": {
            "label": "Fit",
            "type": "string",
            "options": RESIZE_FIT_MODES,
            "default": "contain",
        },
        "resampling": {
            "label": "Interpolation",
            "type": "string",
            "options": RESIZE_RESAMPLING,
            "default": "lanczos",
        },
        "output": {"label": "Resized Image", "display": "output", "type": "image"},
    }

    def execute(self, **kwargs):
        images, singular = _images(kwargs.get("image"))
        dimensions = {}
        for name in ("width", "height"):
            try:
                value = int(kwargs.get(name, 1024))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Resize {name} must be an integer.") from error
            if not 1 <= value <= 8192:
                raise ValueError(f"Resize {name} must be between 1 and 8192.")
            dimensions[name] = value
        target = (dimensions["width"], dimensions["height"])
        target_pixels = target[0] * target[1]
        if target_pixels > MAX_IMAGE_PIXELS:
            raise ValueError(f"Resize output must contain at most {MAX_IMAGE_PIXELS} pixels.")
        if target_pixels * len(images) > MAX_TOTAL_PIXELS:
            raise ValueError(f"Resize outputs exceed the {MAX_TOTAL_PIXELS}-pixel execution limit.")

        fit_mode = str(kwargs.get("fit_mode") or "contain")
        if fit_mode not in RESIZE_FIT_MODES:
            raise ValueError(f"Unsupported resize fit mode {fit_mode!r}.")
        resampling = str(kwargs.get("resampling") or "lanczos")
        if resampling not in RESIZE_RESAMPLING:
            raise ValueError(f"Unsupported resize interpolation {resampling!r}.")
        method = {
            "nearest": Image.Resampling.NEAREST,
            "bilinear": Image.Resampling.BILINEAR,
            "bicubic": Image.Resampling.BICUBIC,
            "lanczos": Image.Resampling.LANCZOS,
        }[resampling]

        output = []
        for source in images:
            if fit_mode == "stretch":
                resized = source.resize(target, resample=method)
            elif fit_mode == "contain":
                resized = ImageOps.contain(source, target, method=method)
            else:
                resized = ImageOps.fit(source, target, method=method, centering=(0.5, 0.5))
            output.append(resized)
        return {"output": _collapse(output, singular)}


class TileImage(NodeBase):
    """Split one image into a bounded row-major grid without losing pixels."""

    label = "Split Image into Tiles"
    category = "Image Operations"
    params = {
        "image": {"label": "Image", "display": "input", "type": "image"},
        "rows": {"label": "Rows", "type": "int", "default": 2, "min": 1, "max": 8},
        "columns": {"label": "Columns", "type": "int", "default": 2, "min": 1, "max": 8},
        "tiles": {"label": "Tiles", "display": "output", "type": "image"},
        "count": {"label": "Tile Count", "display": "output", "type": "int"},
        "layout": {"label": "Tile Rectangles", "display": "output", "type": "collection"},
    }

    def execute(self, **kwargs):
        # Merge and some model adapters return a list even for one image.
        images, _ = _images(kwargs.get("image"))
        if len(images) != 1:
            raise ValueError("Split Image into Tiles accepts exactly one image per execution.")
        try:
            rows = int(kwargs.get("rows", 2))
            columns = int(kwargs.get("columns", 2))
        except (TypeError, ValueError) as error:
            raise ValueError("Tile rows and columns must be integers.") from error
        if not 1 <= rows <= 8 or not 1 <= columns <= 8 or rows * columns > MAX_TILE_COUNT:
            raise ValueError("Tile layout must contain between 1 and 64 tiles with at most 8 rows or columns.")
        image = images[0]
        if rows > image.height or columns > image.width:
            raise ValueError("Tile rows and columns cannot exceed the image dimensions.")
        x_bounds = [round(index * image.width / columns) for index in range(columns + 1)]
        y_bounds = [round(index * image.height / rows) for index in range(rows + 1)]
        tiles = []
        layout = []
        for row in range(rows):
            for column in range(columns):
                box = (
                    x_bounds[column],
                    y_bounds[row],
                    x_bounds[column + 1],
                    y_bounds[row + 1],
                )
                tiles.append(image.crop(box))
                layout.append(
                    {
                        "index": len(tiles) - 1,
                        "row": row,
                        "column": column,
                        "x": box[0],
                        "y": box[1],
                        "width": box[2] - box[0],
                        "height": box[3] - box[1],
                    }
                )
        return {"tiles": tiles, "count": len(tiles), "layout": layout}


def stitch_reference_images(images):
    """Bounded, ordered equal-height RGB canvas used by reference-edit recipes."""
    images, _ = _images(images, name="reference images")
    if len(images) > 8:
        raise ValueError("Horizontal reference composition supports at most eight images.")
    height = max(image.height for image in images)
    widths = [max(1, round(image.width * height / image.height)) for image in images]
    width = sum(widths)
    if width > 8192 or height > 8192 or width * height > MAX_TOTAL_PIXELS:
        raise ValueError("Reference composition exceeds the 8192-side or total-pixel execution limit.")
    canvas = Image.new("RGB", (width, height))
    left = 0
    for image, target_width in zip(images, widths, strict=True):
        image = image.convert("RGB")
        if image.size != (target_width, height):
            image = image.resize((target_width, height), Image.Resampling.LANCZOS)
        canvas.paste(image, (left, 0))
        left += target_width
    return canvas


class StitchImages(NodeBase):
    """Join a bounded image collection into a deterministic row-major grid."""

    label = "Stitch Images"
    category = "Image Operations"
    params = {
        "image": {"label": "Images", "display": "input", "type": "image"},
        "layout": {"label": "Layout", "type": "string", "default": "grid",
                   "options": ["grid", "horizontal_reference"]},
        "columns": {"label": "Columns", "type": "int", "default": 2, "min": 1, "max": 8},
        "spacing": {"label": "Spacing", "type": "int", "default": 0, "min": 0, "max": 1024},
        "background": {
            "label": "Background",
            "type": "string",
            "options": STITCH_BACKGROUNDS,
            "default": "white",
        },
        "match_size": {"label": "Match Cell Size", "type": "bool", "default": True},
        "output": {"label": "Stitched Image", "display": "output", "type": "image"},
        "rows": {"label": "Rows", "display": "output", "type": "int"},
        "count": {"label": "Image Count", "display": "output", "type": "int"},
    }

    def execute(self, **kwargs):
        images, singular = _images(kwargs.get("image"), name="images")
        layout = kwargs.get("layout", "grid")
        if layout == "horizontal_reference":
            return {"output": stitch_reference_images(images), "rows": 1, "count": len(images)}
        if layout != "grid":
            raise ValueError("Unsupported stitch layout.")
        if singular or len(images) < 2:
            raise ValueError("Stitch Images requires between 2 and 64 source images.")
        try:
            columns = int(kwargs.get("columns", 2))
            spacing = int(kwargs.get("spacing", 0))
        except (TypeError, ValueError) as error:
            raise ValueError("Stitch columns and spacing must be integers.") from error
        if not 1 <= columns <= 8:
            raise ValueError("Stitch columns must be between 1 and 8.")
        if not 0 <= spacing <= 1024:
            raise ValueError("Stitch spacing must be between 0 and 1024 pixels.")
        rows = math.ceil(len(images) / columns)
        if rows > 8:
            raise ValueError("Stitch layout must use at most 8 rows.")

        background = str(kwargs.get("background") or "white")
        if background not in STITCH_BACKGROUNDS:
            raise ValueError(f"Unsupported stitch background {background!r}.")
        match_size = bool(kwargs.get("match_size", True))
        if match_size:
            cell_width = max(image.width for image in images)
            cell_height = max(image.height for image in images)
        else:
            sizes = {image.size for image in images}
            if len(sizes) != 1:
                raise ValueError("Stitch inputs must share dimensions when match_size is disabled.")
            cell_width, cell_height = next(iter(sizes))

        output_width = columns * cell_width + (columns - 1) * spacing
        output_height = rows * cell_height + (rows - 1) * spacing
        output_pixels = output_width * output_height
        if output_width > 8192 or output_height > 8192 or output_pixels > MAX_TOTAL_PIXELS:
            raise ValueError("Stitch output exceeds the 8192-side or total-pixel execution limit.")

        preserve_alpha = background == "transparent" or any(has_transparency(image) for image in images)
        mode = "RGBA" if preserve_alpha else "RGB"
        fill = {
            "white": (255, 255, 255, 255) if preserve_alpha else (255, 255, 255),
            "black": (0, 0, 0, 255) if preserve_alpha else (0, 0, 0),
            "transparent": (0, 0, 0, 0),
        }[background]
        output = Image.new(mode, (output_width, output_height), fill)
        for index, source in enumerate(images):
            image = source.convert(mode)
            if match_size and image.size != (cell_width, cell_height):
                image = ImageOps.contain(image, (cell_width, cell_height), method=Image.Resampling.LANCZOS)
            column = index % columns
            row = index // columns
            x = column * (cell_width + spacing) + (cell_width - image.width) // 2
            y = row * (cell_height + spacing) + (cell_height - image.height) // 2
            if mode == "RGBA":
                output.alpha_composite(image, (x, y))
            else:
                output.paste(image, (x, y))
        return {"output": output, "rows": rows, "count": len(images)}


class ImageChannels(NodeBase):
    """Extract one channel as a grayscale image while exposing all channels."""

    label = "Extract Image Channels"
    category = "Image Operations"
    params = {
        "image": {"label": "Image", "display": "input", "type": "image"},
        "channel": {
            "label": "Selected Channel",
            "type": "string",
            "options": IMAGE_CHANNELS,
            "default": "luminance",
        },
        "output": {"label": "Selected Channel", "display": "output", "type": "image"},
        "red": {"label": "Red", "display": "output", "type": "image"},
        "green": {"label": "Green", "display": "output", "type": "image"},
        "blue": {"label": "Blue", "display": "output", "type": "image"},
        "alpha": {"label": "Alpha", "display": "output", "type": "image"},
        "luminance": {"label": "Luminance", "display": "output", "type": "image"},
    }

    def execute(self, **kwargs):
        images, singular = _images(kwargs.get("image"))
        channel = str(kwargs.get("channel") or "luminance")
        allowed = set(IMAGE_CHANNELS)
        if channel not in allowed:
            raise ValueError(f"Unsupported image channel {channel!r}.")
        values = {name: [] for name in allowed}
        for image in images:
            rgba = image.convert("RGBA")
            red, green, blue, alpha = rgba.split()
            values["red"].append(red)
            values["green"].append(green)
            values["blue"].append(blue)
            values["alpha"].append(alpha)
            values["luminance"].append(image.convert("L"))
        return {name: _collapse(channel_images, singular) for name, channel_images in values.items()} | {
            "output": _collapse(values[channel], singular)
        }


class MaskComposite(NodeBase):
    """Composite one foreground over one background through a bounded mask."""

    label = "Composite Images with Mask"
    category = "Image Operations"
    params = {
        "background": {"label": "Background", "display": "input", "type": "image"},
        "foreground": {"label": "Foreground", "display": "input", "type": "image"},
        "mask": {"label": "Mask", "display": "input", "type": "image"},
        "mask_channel": {
            "label": "Mask Channel",
            "type": "string",
            "options": MASK_CHANNELS,
            "default": "luminance",
        },
        "invert_mask": {"label": "Invert Mask", "type": "bool", "default": False},
        "output": {"label": "Composite", "display": "output", "type": "image"},
    }

    def execute(self, **kwargs):
        background, _ = _images(kwargs.get("background"), name="background")
        foreground, _ = _images(kwargs.get("foreground"), name="foreground")
        masks, _ = _images(kwargs.get("mask"), name="mask")
        if not len(background) == len(foreground) == len(masks) == 1:
            raise ValueError("Mask Composite accepts exactly one background, foreground, and mask image.")
        background_image = background[0]
        foreground_image = foreground[0]
        mask_image = masks[0]
        if len({background_image.size, foreground_image.size, mask_image.size}) != 1:
            raise ValueError("Mask Composite background, foreground, and mask dimensions must match.")
        if (
            sum(image.width * image.height for image in (background_image, foreground_image, mask_image))
            > MAX_TOTAL_PIXELS
        ):
            raise ValueError(f"Mask Composite inputs exceed the {MAX_TOTAL_PIXELS}-pixel execution limit.")

        channel = str(kwargs.get("mask_channel") or "luminance")
        if channel not in MASK_CHANNELS:
            raise ValueError(f"Unsupported mask channel {channel!r}.")
        rgba_mask = mask_image.convert("RGBA")
        if channel == "luminance":
            mask = mask_image.convert("L")
        else:
            mask = rgba_mask.getchannel({"alpha": "A", "red": "R", "green": "G", "blue": "B"}[channel])
        if bool(kwargs.get("invert_mask", False)):
            mask = ImageOps.invert(mask)

        output_mode = "RGBA" if has_transparency(background_image) or has_transparency(foreground_image) else "RGB"
        output = Image.composite(
            foreground_image.convert(output_mode),
            background_image.convert(output_mode),
            mask,
        )
        # An ordinary quality-100 WebP still changes unselected pixels.
        # Keep this hint on the in-memory result, outside the saved graph.
        output.info["modiff_lossless_preview"] = True
        return {"output": output}


class ProcessImage(NodeBase):
    """Dispatch one reviewed built-in image task through a stable generic facade."""

    label = "Process Image"
    category = "Image Operations"
    resizable = True
    params = {
        "image": {"label": "Image", "display": "input", "type": "image"},
        "mask": {"label": "Mask", "display": "input", "type": "image"},
        "pipeline_class": {
            "label": "Built-in Contract",
            "type": "string",
            "default": IMAGE_OPERATION_PIPELINE_CLASS,
            "hidden": True,
        },
        "operation": {
            "label": "Operation",
            "type": "string",
            "options": IMAGE_OPERATION_MODES,
            "default": "image_adjustment",
        },
        "brightness": {"label": "Brightness", "type": "float", "default": 1.0, "min": 0.0, "max": 4.0},
        "contrast": {"label": "Contrast", "type": "float", "default": 1.0, "min": 0.0, "max": 4.0},
        "saturation": {"label": "Saturation", "type": "float", "default": 1.0, "min": 0.0, "max": 4.0},
        "sharpness": {"label": "Sharpness", "type": "float", "default": 1.0, "min": 0.0, "max": 4.0},
        "gamma": {"label": "Gamma", "type": "float", "default": 1.0, "min": 0.1, "max": 4.0},
        "temperature": {"label": "Temperature", "type": "float", "default": 0.0, "min": -1.0, "max": 1.0},
        "tint": {"label": "Tint", "type": "float", "default": 0.0, "min": -1.0, "max": 1.0},
        "filter_operation": {
            "label": "Filter",
            "type": "string",
            "options": FILTER_OPERATIONS,
            "default": "gaussian_blur",
        },
        "amount": {"label": "Filter Amount", "type": "float", "default": 1.0, "min": 0.0, "max": 32.0},
        "threshold": {"label": "Filter Threshold", "type": "int", "default": 3, "min": 0, "max": 255},
        "seed": {"label": "Filter Seed", "type": "int", "default": 0},
        "x": {"label": "Crop Left", "type": "int", "default": 0, "min": 0, "max": 32767},
        "y": {"label": "Crop Top", "type": "int", "default": 0, "min": 0, "max": 32767},
        "width": {"label": "Crop Width", "type": "int", "default": 0, "min": 0, "max": 32768},
        "height": {"label": "Crop Height", "type": "int", "default": 0, "min": 0, "max": 32768},
        "resize_width": {"label": "Resize Width", "type": "int", "default": 1024, "min": 1, "max": 8192},
        "resize_height": {"label": "Resize Height", "type": "int", "default": 1024, "min": 1, "max": 8192},
        "resize_fit_mode": {
            "label": "Resize Fit",
            "type": "string",
            "options": RESIZE_FIT_MODES,
            "default": "contain",
        },
        "resize_resampling": {
            "label": "Resize Interpolation",
            "type": "string",
            "options": RESIZE_RESAMPLING,
            "default": "lanczos",
        },
        "stitch_columns": {"label": "Stitch Columns", "type": "int", "default": 2, "min": 1, "max": 8},
        "stitch_spacing": {"label": "Stitch Spacing", "type": "int", "default": 0, "min": 0, "max": 1024},
        "stitch_background": {
            "label": "Stitch Background",
            "type": "string",
            "options": STITCH_BACKGROUNDS,
            "default": "white",
        },
        "stitch_match_size": {"label": "Match Stitch Cells", "type": "bool", "default": True},
        "rows": {"label": "Tile Rows", "type": "int", "default": 2, "min": 1, "max": 8},
        "columns": {"label": "Tile Columns", "type": "int", "default": 2, "min": 1, "max": 8},
        "channel": {
            "label": "Channel",
            "type": "string",
            "options": IMAGE_CHANNELS,
            "default": "luminance",
        },
        "composite_mask_channel": {
            "label": "Composite Mask Channel",
            "type": "string",
            "options": MASK_CHANNELS,
            "default": "luminance",
        },
        "composite_invert_mask": {"label": "Invert Composite Mask", "type": "bool", "default": False},
        "output": {"label": "Processed Image", "display": "output", "type": "image"},
    }

    def execute(self, **kwargs):
        if kwargs.get("pipeline_class", IMAGE_OPERATION_PIPELINE_CLASS) != IMAGE_OPERATION_PIPELINE_CLASS:
            raise ValueError("Process Image received an unsupported built-in contract identity.")
        operation = str(kwargs.get("operation") or "image_adjustment")
        if operation not in IMAGE_OPERATION_MODES:
            raise ValueError(f"Unsupported built-in image operation {operation!r}.")
        self.record_generation_inputs({**kwargs, 'pipeline_class': 'BuiltinImageOperationV1', 'executed_task': operation})
        from modiff.builtin_media_evidence import begin_media_capture
        capture = begin_media_capture(self, kwargs, inputs={'image': kwargs.get('image'), 'mask': kwargs.get('mask')})
        result = self._execute_operation(**kwargs)
        capture.finish({'output': result['output']})
        return result

    def _execute_operation(self, **kwargs):
        operation = str(kwargs.get('operation') or 'image_adjustment')
        image = kwargs.get("image")
        if operation == "image_adjustment":
            fields = (
                "brightness",
                "contrast",
                "saturation",
                "sharpness",
                "gamma",
                "temperature",
                "tint",
            )
            return AdjustImage().execute(
                image=image,
                **{field: kwargs[field] for field in fields if field in kwargs},
            )
        if operation == "image_filter":
            return FilterImage().execute(
                image=image,
                operation=kwargs.get("filter_operation", "gaussian_blur"),
                amount=kwargs.get("amount", 1.0),
                threshold=kwargs.get("threshold", 3),
                seed=kwargs.get("seed", 0),
            )
        if operation == "image_crop":
            result = CropImage().execute(
                image=image,
                x=kwargs.get("x", 0),
                y=kwargs.get("y", 0),
                width=kwargs.get("width", 0),
                height=kwargs.get("height", 0),
            )
            return {"output": result["output"]}
        if operation == "image_upscale":
            return ResizeImage().execute(
                image=image,
                width=kwargs.get("resize_width", 1024),
                height=kwargs.get("resize_height", 1024),
                fit_mode=kwargs.get("resize_fit_mode", "contain"),
                resampling=kwargs.get("resize_resampling", "lanczos"),
            )
        if operation == "image_stitch":
            result = StitchImages().execute(
                image=image,
                columns=kwargs.get("stitch_columns", 2),
                spacing=kwargs.get("stitch_spacing", 0),
                background=kwargs.get("stitch_background", "white"),
                match_size=kwargs.get("stitch_match_size", True),
            )
            return {"output": result["output"]}
        if operation == "image_tile":
            result = TileImage().execute(
                image=image,
                rows=kwargs.get("rows", 2),
                columns=kwargs.get("columns", 2),
            )
            return {"output": result["tiles"]}
        if operation == "mask_composite":
            images, singular = _images(image)
            if singular or len(images) != 2:
                raise ValueError("Mask Composite requires exactly two source images: background, then foreground.")
            return MaskComposite().execute(
                background=images[0],
                foreground=images[1],
                mask=kwargs.get("mask"),
                mask_channel=kwargs.get("composite_mask_channel", "luminance"),
                invert_mask=kwargs.get("composite_invert_mask", False),
            )
        return {
            "output": ImageChannels().execute(
                image=image,
                channel=kwargs.get("channel", "luminance"),
            )["output"]
        }
