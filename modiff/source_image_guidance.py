"""Operator-authored image guidance on the existing source reader."""

import re
import json

from PIL import Image, ImageDraw, ImageOps

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_image_edit import number


GUIDANCE_PORTS = {
    "depth_map": ("Prepared depth", "image"),
    "pose_map": ("Pose drawing", "image"),
    "pose_joints": ("Normalized pose joints", "collection"),
    "regional_prompts": ("Regional prompts and masks", "collection"),
    "region_layout": ("Regional prompt boxes", "layout_conditioning"),
    "reference_images": ("Ordered references", "image"),
    "control_images": ("Ordered control images", "image"),
    "control_scales": ("Control strengths", "float"),
    "control_starts": ("Control sampling starts", "float"),
    "control_ends": ("Control sampling ends", "float"),
}

# COCO-18/OpenPose body order. Invisible joints omit the adjacent limbs.
BODY_LINKS = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9),
              (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17))
PALETTE = ((255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
           (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
           (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
           (255, 0, 255), (255, 0, 170), (255, 0, 85))


def draw_pose(size, pose):
    if not isinstance(pose, dict) or pose.get("schema") != "coco18":
        raise ValueError("Choose a pose with the COCO 18 body joint order.")
    joints = pose.get("joints")
    if not isinstance(joints, list) or len(joints) != 18:
        raise ValueError("The pose needs exactly 18 body joints.")
    def normalized_points(values, count):
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"Expected {count} pose points.")
        points = []
        for joint in values:
            if not isinstance(joint, list) or len(joint) != 3 or type(joint[2]) is not bool:
                raise ValueError("Each joint needs normalized x, y and a visibility switch.")
            x, y = [number(value, 0, 1) for value in joint[:2]]
            points.append((round(x * (size[0] - 1)), round(y * (size[1] - 1))) if joint[2] else None)
        return points

    points = normalized_points(joints, 18)
    result = Image.new("RGB", size)
    draw = ImageDraw.Draw(result)
    width = max(1, round(min(size) * 0.008))
    for index, (start, end) in enumerate(BODY_LINKS):
        if points[start] is not None and points[end] is not None:
            draw.line((points[start], points[end]), fill=PALETTE[index], width=width)
    for index, point in enumerate(points):
        if point is not None:
            x, y = point
            draw.ellipse((x - width, y - width, x + width, y + width), fill=PALETTE[index])
    for key in ("leftHand", "rightHand", "face"):
        if key not in pose:
            continue
        detail = normalized_points(pose[key], 68 if key == "face" else 21)
        radius = max(1, width // 3)
        if key != "face":
            for digit in range(5):
                chain = [0, *range(1 + digit * 4, 5 + digit * 4)]
                for a, b in zip(chain, chain[1:]):
                    if detail[a] is not None and detail[b] is not None:
                        draw.line((detail[a], detail[b]), fill=PALETTE[digit * 3], width=radius)
        for point in detail:
            if point is not None:
                x, y = point
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="white")
    return result


def prepare_depth(path, sizes, settings):
    with Image.open(path) as decoded:
        if decoded.width * decoded.height > 16_000_000:
            raise ValueError("The depth map exceeds 16 megapixels.")
        depth = ImageOps.exif_transpose(decoded)
        if depth.size not in sizes:
            raise ValueError("The depth map must match the source or expanded canvas dimensions after orientation.")
        if depth.mode not in ("1", "L", "I", "F") and not depth.mode.startswith("I;16"):
            # Reject false-colour visualizations rather than invent numerical depth.
            rgb = depth.convert("RGB")
            from PIL import ImageChops
            red, green, blue = rgb.split()
            if ImageChops.difference(red, green).getbbox() or ImageChops.difference(red, blue).getbbox():
                raise ValueError("Choose a grayscale depth map, not a colour visualization.")
            depth = red
        import numpy as np
        data = np.asarray(depth, dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError("The depth map contains non-finite values.")
        lower, upper = float(data.min()), float(data.max())
        near = number(settings.get("low", 0), 0, 1)
        far = number(settings.get("high", 1), 0, 1)
        if far <= near:
            raise ValueError("The upper depth limit must exceed the lower limit.")
        normalized = (data - lower) / (upper - lower) if upper > lower else np.zeros_like(data)
        normalized = np.clip((normalized - near) / (far - near), 0, 1)
        if settings.get("invert", False):
            normalized = 1 - normalized
        return Image.fromarray(np.rint(normalized * 255).astype(np.uint8))


def image_guidance_files(recipe, resolve):
    """Resolve, validate and retain prepared image assets without invoking model inference."""
    saved, files, known = dict(recipe), {}, {}
    pixels = 0

    def resolve_image(ref):
        nonlocal pixels
        if not isinstance(ref, str) or not ref:
            raise ValueError("Select a managed image file.")
        if ref not in known:
            name, path = resolve(ref)
            with Image.open(path) as image:
                count = image.width * image.height
                pixels += count
                if count > 16_000_000 or pixels > 32_000_000:
                    raise ValueError("Guidance supports 16 megapixels per image and 32 megapixels in total.")
                image.verify()
            known[ref], files[name] = name, path
        return known[ref]

    if "depth" in recipe:
        depth = recipe["depth"]
        if not isinstance(depth, dict):
            raise ValueError("Invalid prepared depth settings.")
        saved["depth"] = {**depth, "file": resolve_image(depth.get("file"))}
    if recipe.get("poseSource"):
        if recipe.get("pose"):
            raise ValueError("Choose an imported pose map or editable joints.")
        saved["poseSource"] = resolve_image(recipe["poseSource"])
    for key, limit in (("references", 10), ("controlStack", 4)):
        if key not in recipe:
            continue
        items = recipe[key]
        if not isinstance(items, list) or len(items) > limit:
            raise ValueError(f"Choose at most {limit} items for {key}.")
        saved[key] = []
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or len(item["name"]) > 120:
                raise ValueError("A guide or reference needs a short name.")
            if key == "controlStack":
                number(item.get("strength", 1), 0, 2)
                start, end = [number(item.get(k, d), 0, 1) for k, d in (("start", 0), ("end", 1))]
                if start > end or type(item.get("enabled", True)) is not bool:
                    raise ValueError("Each control needs an ordered sampling interval and an on/off setting.")
                if item.get("use") is not None:
                    role = item["use"]
                    available = {"guide": recipe.get("guide") not in (None, "none"),
                                 "pose": bool(recipe.get("pose") or recipe.get("poseSource")),
                                 "depth": bool(recipe.get("depth"))}
                    if not isinstance(role, str) or role not in available or item.get("file"):
                        raise ValueError("Select one guide from this source or import one prepared image.")
                    if item.get("enabled", True) and not available[role]:
                        raise ValueError(f"Restore the {role} on this source or disable its control in Combine guides.")
                    saved[key].append({**item, "file": ""})
                    continue
            saved[key].append({**item, "file": resolve_image(item.get("file"))})
    return saved, files


def prompt_regions(recipe):
    result = []
    for region in recipe.get("regions", []):
        prompt = region.get("prompt", "")
        if not isinstance(prompt, str) or len(prompt) > 4096:
            raise ValueError("Each regional prompt must fit in 4096 characters.")
        if region.get("role") == "edit" and prompt.strip():
            negative = region.get("negativePrompt", "")
            if not isinstance(negative, str) or len(negative) > 4096:
                raise ValueError("Each regional negative prompt must fit in 4096 characters.")
            number(region.get("strength", 1), 0, 2)
            result.append(region)
    if len(result) > 8:
        raise ValueError("Choose up to eight separately prompted regions.")
    return result


def save_region_layout(recipe, images, directory):
    """Box-layout adapters use caption tags and bounding boxes, not independent masked conditioning."""
    if not recipe.get("regionLayout"):
        return
    from modiff.layout_conditioning import parse_layout_conditioning
    boxes = []
    for index, region in enumerate(prompt_regions(recipe)):
        mask = images[f"region{index}"]
        bounds = mask.getbbox()
        if not bounds:
            raise ValueError(f"Draw a nonempty mask for regional prompt {index+1}.")
        boxes.append({"id":f"Region{index+1}", "description":region["prompt"],
                      "targetBox":[round(v / mask.size[i % 2], 8) for i, v in enumerate(bounds)]})
    if not boxes:
        raise ValueError("Add a regional prompt with a painted mask to use layout boxes.")
    layout = parse_layout_conditioning({"schemaVersion":1,"coordinateSpace":"normalized_xyxy","regions":boxes})
    (directory/"layout.json").write_text(json.dumps(layout, allow_nan=False),encoding="utf-8")


def structured_outputs(path, data_root, *, load):
    from modiff.source_edits import revision_record

    record = revision_record(path, data_root)
    if not record or path.name != "image.png":
        return {}
    recipe = record["recipe"]
    outputs = {}
    if recipe.get("pose"):
        pose = recipe["pose"]
        margins = recipe.get("expand", {})
        if load and any(margins.values()):
            with Image.open(path) as rendered:
                width, height = rendered.size
            left, top, right, bottom = (margins.get(k, 0) for k in ("left", "top", "right", "bottom"))
            # The recipe uses original source coordinates. The output accompanies the expanded pose raster.
            pose = dict(pose)
            for group in ("joints", "leftHand", "rightHand", "face"):
                if group in pose:
                    pose[group] = [
                        [(left + x * (width - left - right - 1)) / max(1, width - 1),
                         (top + y * (height - top - bottom - 1)) / max(1, height - 1), visible]
                        for x, y, visible in pose[group]
                    ]
        outputs["pose_joints"] = pose
    for key, port in (("references", "reference_images"), ("controlStack", "control_images")):
        items = [item for item in recipe.get(key, []) if item.get("enabled", True)]
        if not items:
            continue
        outputs[port] = []
        if load:
            if len(items) > (4 if key == "controlStack" else 10):
                raise ValueError("Too many images in the saved reference or guide set.")
            pixels = 0
            for item in items:
                if key == "controlStack" and item.get("use") in ("guide", "pose", "depth"):
                    image_path = path.parent / (item["use"] + ".png")
                    if image_path.resolve() != image_path:
                        raise ValueError("Invalid stored control guide.")
                else:
                    identifier = item["file"]
                    if not re.fullmatch(r"@data/source-originals/[a-f0-9]{64}\.[a-z0-9]{1,8}", identifier):
                        raise ValueError("Relink the original guide or reference image.")
                    image_path = resolve_data_path_identifier(identifier, data_root)
                with Image.open(image_path) as image:
                    area = image.width * image.height
                    pixels += area
                    if area > 16_000_000 or pixels > 32_000_000:
                        raise ValueError("The saved reference or guide set exceeds its image budget.")
                    outputs[port].append(ImageOps.exif_transpose(image).convert("RGB"))
        if key == "controlStack":
            for field, name, default in (("strength", "control_scales", 1), ("start", "control_starts", 0),
                                         ("end", "control_ends", 1)):
                outputs[name] = [item.get(field, default) for item in items]
    regions = prompt_regions(recipe)
    if regions:
        outputs["regional_prompts"] = [
            {"name": item["name"], "prompt": item["prompt"], "negativePrompt": item.get("negativePrompt", ""),
             "strength": item.get("strength", 1), "mask": record["outputs"][f"region{index}"]}
            for index, item in enumerate(regions)
        ]
    if "layout" in record.get("outputs", {}):
        candidate = path.parent / "layout.json"
        if candidate.resolve() != candidate or candidate.stat().st_size > 65536:
            raise ValueError("Invalid saved regional layout.")
        outputs["region_layout"] = json.loads(candidate.read_text(encoding="utf-8")) if load else True
    return outputs
