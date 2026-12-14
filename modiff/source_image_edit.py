"""Deterministic source-image authoring. Geometry is relative to the oriented original."""

import math
import re

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from modiff.source_edit_worker import check_source_edit


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Expected a number between {low} and {high}.")
    return value


def mask_edge(selection, region):
    grow = int(number(region.get("grow", 0), -32, 32))
    if grow:
        from scipy.ndimage import maximum_filter, minimum_filter
        import numpy as np

        filt = maximum_filter if grow > 0 else minimum_filter
        selection = Image.fromarray(filt(np.asarray(selection), size=2 * abs(grow) + 1))
    feather = number(region.get("feather", 0), 0, 128)
    return selection.filter(ImageFilter.GaussianBlur(feather)) if feather else selection


def _color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", value):
        raise ValueError("Choose an RGB colour.")
    return value


def _stroke(layer, action, source, *, selection):
    check_source_edit()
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
    elif tool == "magic-v1":
        if not selection or len(coords) != 1:
            raise ValueError("Magic Select needs a single click in a region.")
        try:
            import cv2
        except (ImportError, OSError) as exc:
            raise ValueError("Magic Select requires OpenCV. Repair the MoDiff installation or choose a drawing tool.") from exc
        try:
            shape = _magic_selection(source, begin, action)
        except cv2.error as exc:
            raise ValueError("Could not select this region. Try a smaller image or use the brush.") from exc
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


def _magic_selection(source, point, action):
    """Intersect a seed-relative colour limit with a local boundary test."""
    import cv2
    import numpy as np

    method = action.get("method")
    if method not in ("colour", "edge"):
        raise ValueError("Choose Colour or Edge-aware selection.")
    contiguous = action.get("contiguous", True)
    if any(type(action.get(key, False)) is not bool for key in ("contiguous", "smooth", "subtract")):
        raise ValueError("Selection switches require booleans.")
    if method == "edge" and not contiguous:
        raise ValueError("Edge-aware selection needs a connected area.")
    tolerance = number(action.get("tolerance", 84), 0, 255)
    sensitivity = number(action.get("sensitivity", 78), 0, 100)
    x, y = point
    pixels = np.asarray(source)
    seed = pixels[y, x, :3].astype(np.int16)
    transparent = pixels[y, x, 3] == 0
    # Reserve one byte per pixel for hard barriers. Work in strips so the
    # temporary signed colour differences stay small even on a 4K photograph.
    flags = np.zeros((source.height + 2, source.width + 2), dtype=np.uint8)
    blocked = flags[1:-1, 1:-1]
    rows = max(1, 262144 // source.width)
    for top in range(0, source.height, rows):
        check_source_edit()
        strip = pixels[top : top + rows]
        stop = (strip[:, :, 3] == 0) != transparent
        if not transparent:
            red, green, blue = (strip[:, :, :3].astype(np.int16) - seed).transpose(2, 0, 1)
            high = np.maximum(np.maximum(red, green), blue)
            low = np.minimum(np.minimum(red, green), blue)
            distance = np.maximum(high, -low)
            if method == "edge":
                # A common shift in all three channels is usually shading.
                # Limit it separately so a gradual ramp cannot travel forever.
                stop |= (high - low > tolerance) | (distance * 0.58 > tolerance)
            else:
                stop |= distance > tolerance
        blocked[top : top + rows] = stop
    if contiguous:
        check_source_edit()
        # Floating range tests each neighbour. Mask barriers still limit the
        # entire walk relative to the initial click. Mark accepted pixels 255.
        step = int(255 - 2.5 * sensitivity) if method == "edge" and not transparent else 255
        cv2.floodFill(
            pixels[:, :, :3].copy(), flags, point, (0, 0, 0),
            (step,) * 3, (step,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8),
        )
    # OpenCV's scalar compare overload is ambiguous for a one-pixel image.
    selected = np.equal(blocked, 255 if contiguous else 0).view(np.uint8)
    selected *= 255
    if action.get("smooth"):
        selected = cv2.medianBlur(selected, 3)
        selected[(pixels[:, :, 3] == 0) != transparent] = 0
        selected[y, x] = 255
    return Image.fromarray(selected)


def _object_region(image, box, marks):
    """Local marker-based watershed in a user-defined crop. No model is loaded."""
    import numpy as np
    from scipy import ndimage

    def point(value):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError("An object marker needs two coordinates.")
        return (round(number(value[0], 0, 1) * (image.width - 1)), round(number(value[1], 0, 1) * (image.height - 1)))

    if not isinstance(box, list) or len(box) != 2 or not isinstance(marks, list) or len(marks) > 128:
        raise ValueError("Choose an object box and at most 128 correction points.")
    (x, y), (u, v) = map(point, box)
    left, right = sorted((x, u))
    top, bottom = sorted((y, v))
    size = (right - left + 1, bottom - top + 1)
    if min(size) < 5:
        raise ValueError("Draw a box at least five pixels wide and high, leaving a margin around the object.")
    box_image = image.crop((left, top, right + 1, bottom + 1)).convert("RGB")
    box_image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    if min(box_image.size) < 3:
        raise ValueError("Use a smaller box around the object or choose the brush for a narrow detail.")
    pixels = np.asarray(box_image).astype(np.float32)
    gradient = np.maximum.reduce(
        [
            np.hypot(ndimage.sobel(channel, axis=0), ndimage.sobel(channel, axis=1))
            for channel in pixels.transpose(2, 0, 1)
        ]
    )
    gradient *= 255 / max(float(gradient.max()), 1)
    seeds = np.zeros(gradient.shape, dtype=np.int32)
    seeds[[0, -1], :] = 2
    seeds[:, [0, -1]] = 2
    for mark in marks:
        if not isinstance(mark, dict) or mark.get("role") not in {"include", "exclude"}:
            raise ValueError("An object point needs a foreground or background role.")
        px, py = point(mark.get("point"))
        if not left < px < right or not top < py < bottom:
            raise ValueError("Place correction points inside the object box.")
        col = round((px - left) * (box_image.width - 1) / (size[0] - 1))
        row = round((py - top) * (box_image.height - 1) / (size[1] - 1))
        seeds[row, col] = 1 if mark["role"] == "include" else 2
    if not (seeds == 1).any():
        seeds[box_image.height // 2, box_image.width // 2] = 1
    # In areas of perfectly uniform colour every route would otherwise have
    # identical cost, allowing a distant marker to flood up to another seed.
    relief = gradient + 2 * ndimage.distance_transform_edt(seeds == 0)
    relief = np.rint(relief * (65535 / max(float(relief.max()), 1))).astype(np.uint16)
    labels = ndimage.watershed_ift(relief, seeds)
    mask = Image.new("L", image.size)
    mask.paste(
        Image.fromarray((labels == 1).astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST), (left, top)
    )
    return mask


def _render_original(source, recipe, *, prepared_guide=None, region_files=None, active_region=None):
    from modiff.source_image_guidance import draw_pose, prompt_regions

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
    if active_region is not None and (not isinstance(active_region, str) or active_region not in names):
        raise ValueError("Select a region in this image.")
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
    prompted = prompt_regions(recipe)
    regional_masks = {}
    active_mask = None
    for region in regions:
        selection = (
            _object_region(image, region["objectBox"], region.get("objectMarks", []))
            if region.get("objectBox") is not None
            else Image.new("L", image.size)
        )
        if region.get("maskSource"):
            from modiff.source_region_media import image_region_mask

            path = (region_files or {}).get(region["maskSource"])
            if path is None:
                raise ValueError("Relink the imported region mask.")
            imported = image_region_mask(path, region.get("maskChannel", "brightness"), image.size)
            selection = ImageChops.lighter(selection, imported)
        for stroke in groups.get(region["id"], []):
            if stroke.get("tool") == "accepted-mask-v1":
                from modiff.source_region_media import image_region_mask

                path = (region_files or {}).get(stroke.get("file"))
                if path is None or type(stroke.get("subtract", False)) is not bool:
                    raise ValueError("Relink the accepted object mask.")
                pixels = image_region_mask(path, "brightness", image.size)
                combine = ImageChops.subtract if stroke.get("subtract") else ImageChops.lighter
                selection = combine(selection, pixels)
            else:
                _stroke(selection, stroke, image, selection=True)
        if region.get("invert"):
            selection = ImageOps.invert(selection)
        selection = mask_edge(selection, region)
        if active_region == region["id"]:
            # Only for preview, before protected pixels are subtracted.
            active_mask = selection
        if region["role"] == "protect":
            protect = ImageChops.lighter(protect, selection)
        else:
            mask = ImageChops.lighter(mask, selection)
            if region in prompted:
                regional_masks[f"region{prompted.index(region)}"] = selection
    if recipe.get("protectSelection") is True:
        if not mask.getbbox():
            raise ValueError("Select some pixels before protecting the selection.")
        mask = ImageOps.invert(mask)
    mask = ImageChops.subtract(mask, protect)
    outputs = {"image": image}
    if active_mask is not None:
        outputs["selection"] = active_mask
    outputs.update({key: ImageChops.subtract(selection, protect) for key, selection in regional_masks.items()})
    if recipe.get("pose"):
        outputs["pose"] = draw_pose(image.size, recipe["pose"])
    elif recipe.get("poseSource"):
        with Image.open((region_files or {})[recipe["poseSource"]]) as decoded:
            prepared_pose = ImageOps.exif_transpose(decoded)
            if prepared_pose.size != image.size:
                raise ValueError("The prepared pose must match the original image dimensions.")
            outputs["pose"] = prepared_pose.convert("RGB")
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


def render_image(source, recipe, *, prepared_guide=None, include_edit_canvas=False, region_files=None, active_region=None):
    outputs = _render_original(source, recipe, prepared_guide=prepared_guide, region_files=region_files,
                               active_region=active_region if include_edit_canvas else None)
    margins = recipe.get("expand", {})
    if not isinstance(margins, dict):
        raise ValueError("Canvas expansion needs four pixel margins.")
    border = tuple(int(number(margins.get(key, 0), 0, 4096)) for key in ("left", "top", "right", "bottom"))
    width, height = outputs["image"].size
    expanded_size = (width + border[0] + border[2], height + border[1] + border[3])
    if math.prod(expanded_size) > 16_000_000:
        raise ValueError("The expanded canvas must fit within 16 megapixels.")
    expanded_depth = None
    if recipe.get("depth"):
        from modiff.source_image_guidance import prepare_depth
        settings = recipe["depth"]
        depth = prepare_depth((region_files or {})[settings["file"]], {(width, height), expanded_size}, settings)
        if depth.size == (width, height):
            outputs["depth"] = depth
        else:
            expanded_depth = depth
            left, top = border[:2]
            outputs["depth"] = depth.crop((left, top, left + width, top + height))
    if not any(border):
        return outputs
    # The drawing surface stays in original coordinates even after changing the margins.
    original = outputs.copy()
    outputs["mask"] = ImageOps.expand(original.get("mask", Image.new("L", (width, height))), border, fill=255)
    outputs["image"] = ImageOps.expand(original["image"], border, fill=(0, 0, 0, 0))
    if "guide" in original:
        outputs["guide"] = ImageOps.expand(
            original["guide"], border, fill="white" if recipe.get("invertGuide") else "black"
        )
    for key, value in original.items():
        if key == "depth" and expanded_depth is not None:
            outputs["depth"] = expanded_depth
        elif key in ("pose", "depth") or key.startswith("region"):
            outputs[key] = ImageOps.expand(value, border, fill=0)
    if include_edit_canvas:
        # Selection is already in original coordinates and has no expanded view.
        outputs.update({"canvas_" + key: value for key, value in original.items() if key != "selection"})
    return outputs
