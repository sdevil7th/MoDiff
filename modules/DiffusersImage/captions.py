"""Caption controls for reviewed pipelines. The execution input remains one string."""
import json

from modiff.layout_conditioning import parse_layout_conditioning


# Labels are independent of the publisher's serialized identifiers. Preserve
# order, including the two different style field orders for photos and art.
_CHANGES = {
    "object_reference:object_modify": "Change an object",
    "object_reference:object_move": "Move an object",
    "object_add": "Add an object",
    "object_remove": "Remove an object",
    "character_reference:character_modify": "Change a person or character",
    "character_reference:character_move": "Move a person or character",
    "character_add": "Add a character",
    "character_remove": "Remove a character",
    "text_reference:text_modify": "Replace or restyle text",
    "text_reference:text_move": "Move text",
    "text_add": "Add text",
    "text_remove": "Remove text",
    "style_reference": "Match a style",
    "perspective_shift": "Change perspective",
    "spot_change": "Change a small detail",
    "background_variation": "Change the background",
    "color_palette": "Change colours",
    "layout_reference": "Match a layout",
    "background_removal": "Remove the background",
    "ui_change": "Edit a user interface",
    "inpainting": "Fill a described area",
    "upscale": "Refine detail",
    "resolution_changes": "Adapt to a new resolution",
    "aspect_ratio_changes": "Reframe",
    "general_edits": "Other edit",
}


def _field(key, label, kind="text", **options):
    return dict(key=key, label=label, kind=kind, **options)


def _instructions(key, label, types):
    return _field(key, label, "list", fields=[
        _field("type", "Task", "choice", choices=types),
        _field("desc", "Description"),
    ])


def caption_guide(mode):
    """A small declarative form. The client never selects a model or a pipeline."""
    if mode == "text_to_image":
        return dict(title="Compose the scene", fields=[
            _field("high_level_description", "Scene", optional=True),
            _field("style_description", "Light and style", "group", optional=True, fields=[
                _field("aesthetics", "Look"),
                _field("lighting", "Light"),
                _field("photo", "Camera and lens", when={"medium": "photograph"}),
                _field("medium", "Medium", "choice", choices={
                    "photograph": "Photograph", "illustration": "Illustration", "3d_render": "3D render",
                    "painting": "Painting", "graphic_design": "Graphic design",
                }),
                _field("art_style", "Art style", unless={"medium": "photograph"}),
                _field("color_palette", "Palette", "palette", limit=16, optional=True),
            ]),
            _field("compositional_deconstruction", "Composition", "group", fields=[
                _field("background", "Background"),
                _field("elements", "Objects and lettering", "list", fields=[
                    _field("type", "Element", "choice", choices={"obj": "Object", "text": "Text"}),
                    _field("bbox", "Position", "box", optional=True),
                    _field("text", "Exact lettering", when={"type": "text"}),
                    _field("desc", "Appearance"),
                    _field("color_palette", "Palette", "palette", limit=5, optional=True),
                ]),
            ]),
        ])
    changes = {k: v for k, v in _CHANGES.items()
               if mode == "edit_image" or k not in {"text_remove", "object_remove", "character_remove"}}
    styles = {"style_reference": "Reference style", "color_palette": "Palette or lighting"}
    return dict(title="Direct the edit", fields=[
        _field("instruction_caption", "Refer to each source by number, starting with image 1", "group", fields=[
            _field("high_level_instruction", "Edit instruction"),
            _instructions("content_change_instructions", "Change", changes),
            _instructions("content_that_stay_the_same", "Keep", {
                "object_reference:object_same": "Object", "character_reference:character_same": "Character",
                "text_reference:text_same": "Text", "background_reference": "Background",
                "layout_reference": "Layout", "style_reference": "Style",
            }),
            _instructions("style_change_instructions", "Change the style", {**styles, "style_transfer": "Transfer style"}),
            _instructions("style_that_stay_the_same", "Preserve the style", styles),
        ]),
    ])


def scene_with_regions(prompt, layout, *, applied=None):
    """Map normalized MoDiff target boxes into caption y,x coordinates once."""
    parsed = parse_layout_conditioning(layout)
    if not parsed or not parsed["regions"]:
        return prompt
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Regional guidance needs a single scene description.")
    if prompt.lstrip().startswith("{"):
        try:
            scene = json.loads(prompt)
            elements = scene["compositional_deconstruction"]["elements"]
            if not isinstance(elements, list):
                raise TypeError
        except (TypeError, KeyError, ValueError, RecursionError) as exc:
            raise ValueError("Add regions to a scene caption with an elements list, or use a plain prompt.") from exc
    else:
        elements = []
        scene = {"high_level_description": prompt,
                 "compositional_deconstruction": {"background": prompt, "elements": elements}}
    offset = len(elements)
    for region in parsed["regions"]:
        if region.get("source") or region.get("action", "place") != "place":
            raise ValueError("Scene layout accepts target regions only. Use Edit Image for reference changes.")
        left, top, right, bottom = (round(coord * 1000) for coord in region["targetBox"])
        if left >= right or top >= bottom:
            raise ValueError("Enlarge the region so it covers at least one caption grid unit.")
        elements.append({"type": "obj", "bbox": [top, left, bottom, right], "desc": region["description"]})
    if applied is not None:
        import hashlib
        # Bind only the elements actually appended after coordinate rounding.
        encoded = json.dumps(elements[offset:], sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode("utf-8")
        applied["layout_sha256"] = hashlib.sha256(encoded).hexdigest()
    return json.dumps(scene, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
