"""Deterministic source-image authoring. Geometry is relative to the oriented original."""

import math
import re

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Expected a number between {low} and {high}.")
    return value


def _color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", value):
        raise ValueError("Choose an RGB colour.")
    return value


def _stroke(layer, action, source, *, selection):
    points = action.get("points")
    if not isinstance(points, list) or not 1 <= len(points) <= 8192:
        raise ValueError("A stroke needs between 1 and 8192 points.")
    coords = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("A point needs two coordinates.")
        coords.append(
            (round(number(point[0], 0, 1) * (layer.width - 1)), round(number(point[1], 0, 1) * (layer.height - 1)))
        )
    width = round(number(action.get("width", 12), 1, 1024))
    shape = Image.new("L", layer.size)
    draw = ImageDraw.Draw(shape)
    tool = action.get("tool")
    begin, end = coords[0], coords[-1]
    if tool in {"brush", "erase", "line"}:
        path = [begin, end] if tool == "line" else coords
        draw.line(path, fill=255, width=width, joint="curve")
        radius = (width - 1) / 2
        for x, y in {begin, end}:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
            draw.point((x, y), fill=255)
    elif tool in {"rectangle", "ellipse"}:
        x, y = begin
        u, v = end
        getattr(draw, tool)((min(x, u), min(y, v), max(x, u), max(y, v)), fill=255)
    elif tool == "lasso":
        if len(coords) < 3:
            raise ValueError("Draw a closed region with at least three points.")
        draw.polygon(coords, fill=255)
    elif tool in {"fill", "matching"}:
        import numpy as np
        from scipy import ndimage

        rgb = np.asarray(source.convert("RGB")).astype(np.int16)
        close = np.max(np.abs(rgb - rgb[begin[1], begin[0]]), axis=2) <= number(action.get("tolerance", 16), 0, 255)
        if tool == "fill":
            labels, _ = ndimage.label(close)
            close = labels == labels[begin[1], begin[0]]
        shape = Image.fromarray(close.astype(np.uint8) * 255)
    elif tool == "alpha":
        shape = source.getchannel("A")
    else:
        raise ValueError("Unknown drawing tool.")
    if action.get("subtract") or tool == "erase":
        layer.paste(0 if selection else (0, 0, 0, 0), mask=shape)
    elif selection:
        layer.paste(255, mask=shape)
    else:
        ink = Image.new("RGBA", layer.size, _color(action.get("color", "#191919")))
        opacity = number(action.get("opacity", 1), 0, 1)
        ink.putalpha(shape.point(lambda p: round(p * opacity)))
        layer.alpha_composite(ink)


def _render_original(source, recipe, *, prepared_guide=None):
    if source is None:
        size = tuple(int(number(recipe.get(key, 768), 1, 8192)) for key in ("width", "height"))
        if math.prod(size) > 16_000_000:
            raise ValueError("Choose a canvas of at most 16 megapixels.")
        background = recipe.get("background", "#ffffff")
        image = Image.new("RGBA", size, (0, 0, 0, 0) if background == "transparent" else _color(background))
    else:
        with Image.open(source) as decoded:
            if decoded.width * decoded.height > 16_000_000:
                raise ValueError("Source editing supports up to 16 megapixels.")
            image = ImageOps.exif_transpose(decoded).convert("RGBA")
    strokes = recipe.get("strokes", [])
    regions = recipe.get("regions", [])
    if not isinstance(strokes, list) or not isinstance(regions, list) or len(strokes) > 1024 or len(regions) > 32:
        raise ValueError("The drawing exceeds the supported layer or stroke count.")
    if (max(1, len(strokes)) + len(regions)) * image.width * image.height > 1_200_000_000:
        raise ValueError("This drawing exceeds the editor's processing budget.")
    names = set()
    for region in regions:
        if not isinstance(region, dict) or not isinstance(region.get("id"), str) or not 1 <= len(region["id"]) <= 80:
            raise ValueError("A region needs an identifier.")
        if region["id"] in names | {"paint", "guide"} or region.get("role") not in {"edit", "protect"}:
            raise ValueError("Region identifiers must be unique and have an edit or protect role.")
        names.add(region["id"])
    groups = {}
    for stroke in strokes:
        if not isinstance(stroke, dict) or stroke.get("layer") not in names | {"paint", "guide"}:
            raise ValueError("A stroke refers to an unknown layer.")
        groups.setdefault(stroke["layer"], []).append(stroke)
    paint = Image.new("RGBA", image.size)
    for stroke in groups.get("paint", []):
        sampled = Image.alpha_composite(image, paint) if stroke.get("tool") in {"fill", "matching"} else image
        _stroke(paint, stroke, sampled, selection=False)
    image = Image.alpha_composite(image, paint)
    if recipe.get("invertImage"):
        alpha = image.getchannel("A")
        image = ImageOps.invert(image.convert("RGB")).convert("RGBA")
        image.putalpha(alpha)
    mask = Image.new("L", image.size)
    protect = Image.new("L", image.size)
    for region in regions:
        selection = Image.new("L", image.size)
        for stroke in groups.get(region["id"], []):
            _stroke(selection, stroke, image, selection=True)
        if region.get("invert"):
            selection = ImageOps.invert(selection)
        grow = int(number(region.get("grow", 0), -32, 32))
        if grow:
            from scipy.ndimage import maximum_filter, minimum_filter
            import numpy as np

            filt = maximum_filter if grow > 0 else minimum_filter
            selection = Image.fromarray(filt(np.asarray(selection), size=2 * abs(grow) + 1))
        feather = number(region.get("feather", 0), 0, 128)
        if feather:
            selection = selection.filter(ImageFilter.GaussianBlur(feather))
        if region["role"] == "protect":
            protect = ImageChops.lighter(protect, selection)
        else:
            mask = ImageChops.lighter(mask, selection)
    mask = ImageChops.subtract(mask, protect)
    outputs = {"image": image}
    if regions:
        outputs["mask"] = mask
    if recipe.get("guide") == "outline":
        gray = image.convert("L")
        soften = number(recipe.get("smooth", 0), 0, 16)
        if soften:
            gray = gray.filter(ImageFilter.GaussianBlur(soften))
        threshold = number(recipe.get("detail", 24), 0, 255)
        edges = gray.filter(ImageFilter.FIND_EDGES).point(lambda p: 255 if p > threshold else 0)
        ImageDraw.Draw(edges).rectangle((0, 0, edges.width - 1, edges.height - 1), outline=0)
        if recipe.get("clearSelection"):
            edges.paste(0, mask=mask)
        guide = edges.convert("RGBA")
    elif recipe.get("guide") == "sketch":
        guide = image.copy()
    elif recipe.get("guide") == "imported":
        if prepared_guide is None:
            raise ValueError("Choose a prepared guide file.")
        with Image.open(prepared_guide) as opened:
            if opened.width * opened.height > 16_000_000:
                raise ValueError("The guide exceeds the source editor's pixel limit.")
            guide = ImageOps.exif_transpose(opened).convert("RGBA")
        if guide.size != image.size:
            raise ValueError("The prepared guide must match the source dimensions after orientation.")
    elif recipe.get("guide") in {None, "none"}:
        return outputs
    else:
        raise ValueError("Unknown structure guide.")
    if recipe.get("invertGuide"):
        guide = ImageOps.invert(guide.convert("RGB")).convert("RGBA")
    for stroke in groups.get("guide", []):
        if stroke.get("tool") == "erase":
            stroke = {
                **stroke,
                "tool": "brush",
                "color": "#ffffff" if recipe.get("invertGuide") else "#000000",
                "opacity": 1,
            }
        _stroke(guide, stroke, guide, selection=False)
    outputs["guide"] = guide
    return outputs


def render_image(source, recipe, *, prepared_guide=None, include_edit_canvas=False):
    outputs = _render_original(source, recipe, prepared_guide=prepared_guide)
    margins = recipe.get("expand", {})
    if not isinstance(margins, dict):
        raise ValueError("Canvas expansion needs four pixel margins.")
    border = tuple(int(number(margins.get(key, 0), 0, 4096)) for key in ("left", "top", "right", "bottom"))
    if not any(border):
        return outputs
    width, height = outputs["image"].size
    if (width + border[0] + border[2]) * (height + border[1] + border[3]) > 16_000_000:
        raise ValueError("The expanded canvas must fit within 16 megapixels.")
    # The drawing surface stays in original coordinates even after changing the margins.
    original = outputs.copy()
    outputs["mask"] = ImageOps.expand(original.get("mask", Image.new("L", (width, height))), border, fill=255)
    outputs["image"] = ImageOps.expand(original["image"], border, fill=(0, 0, 0, 0))
    if "guide" in original:
        outputs["guide"] = ImageOps.expand(
            original["guide"], border, fill="white" if recipe.get("invertGuide") else "black"
        )
    if include_edit_canvas:
        outputs.update({"canvas_" + key: value for key, value in original.items()})
    return outputs
