"""Render authored video guides on the very frames delivered by the trimmed source."""

from bisect import bisect_right
from contextlib import ExitStack
from fractions import Fraction
import time

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from modiff.source_image_edit import mask_edge, number
from modiff.source_edit_worker import check_source_edit


def _keys(region):
    entries = region.get("keys", [] if region.get("maskSource") else None)
    if not isinstance(entries, list) or len(entries) > 1024:
        raise ValueError("A tracked region accepts at most 1024 anchors.")
    result = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid region anchor.")
        at = number(entry.get("time"), 0, 7200)
        rect = entry.get("rect")
        if "contour" in entry:
            outline = entry["contour"]
            if not isinstance(outline, list) or not 6 <= len(outline) <= 512 or len(outline) % 2:
                raise ValueError("A freehand correction needs 3 to 256 points.")
            rect = [number(v, 0, 1) for v in outline]
        elif rect is not None:
            if not isinstance(rect, list) or len(rect) != 4:
                raise ValueError("A region needs two corners.")
            rect = [number(v, 0, 1) for v in rect]
        result.append((at, rect))
    result.sort(key=lambda key: key[0])
    if len(set(at for at, _ in result)) != len(result):
        raise ValueError("Replace the existing anchor at this time.")
    return result


def region_at(keys, at, interpolate):
    index = bisect_right(keys, at + 1e-7, key=lambda entry: entry[0]) - 1
    if index < 0:
        return None
    t, rect = keys[index]
    if rect is None or not interpolate or index + 1 == len(keys):
        return rect
    right, next_rect = keys[index + 1]
    if next_rect is None or len(rect) != len(next_rect):
        return rect
    ratio = max(0, min(1, (at - t) / (right - t)))
    return [a + (b - a) * ratio for a, b in zip(rect, next_rect)]


def _box(mask, rect):
    x, y, u, v = rect
    ImageDraw.Draw(mask).rectangle(
        (
            round(min(x, u) * (mask.width - 1)),
            round(min(y, v) * (mask.height - 1)),
            round(max(x, u) * (mask.width - 1)),
            round(max(y, v) * (mask.height - 1)),
        ),
        fill=255,
    )


def _region_seed(size, rect, framing):
    seed = Image.new("L", framing.source if framing else size)
    if len(rect) == 4:
        _box(seed, rect)
    else:
        coords = [(round(x * (seed.width - 1)), round(y * (seed.height - 1))) for x, y in zip(rect[::2], rect[1::2])]
        ImageDraw.Draw(seed).polygon(coords, fill=255)
    return framing.mask(seed) if framing else seed


def render_video_guides(clip, recipe, framing=None, *, region_files=None, reference_samples=None):
    import av
    from modiff.source_video_anchors import FrameReferences

    regions = recipe.get("videoRegions", [])
    if not isinstance(regions, list) or len(regions) > 16:
        raise ValueError("A clip supports up to 16 named regions.")
    regions_with_keys = []
    for region in regions:
        if not isinstance(region, dict) or region.get("role") not in {"edit", "protect"}:
            raise ValueError("A video region needs an edit or protect role.")
        if region.get("direction", "forward") not in ("forward", "backward", "both"):
            raise ValueError("Choose forward, backward, or both directions for motion following.")
        regions_with_keys.append((region, _keys(region)))
    guides = recipe.get("videoOutline", False)
    anchors = recipe.get("anchors", False)
    references = FrameReferences(recipe, clip.parent)
    if not (regions or guides or anchors or references.times):
        return []
    track = any(region.get("followMotion") for region in regions)
    review = []
    masks = {}
    previous_gray = None
    previous_time = float(recipe.get("start", 0)) - 1e-6
    if track:
        import numpy as np
        from modiff.mask_motion import advance_source_outline, motion_field

        try:
            import cv2
        except ImportError as exc:
            raise ValueError("Motion following needs OpenCV. Choose Hold or Interpolate for manual anchors.") from exc
    with ExitStack() as stack:
        container = stack.enter_context(av.open(str(clip)))
        source = container.streams.video[0]
        writers = {}
        images = {}
        first_time = None
        imported = {}
        imported_count = sum(bool(region.get("maskSource")) for region in regions)
        deadline = time.monotonic() + 180
        from modiff.source_reverse_masks import ReverseMasks

        reverse = ReverseMasks(stack, clip, regions_with_keys, recipe, framing, review, deadline)
        for index, frame in enumerate(container.decode(source)):
            check_source_edit()
            if (
                index >= 3600
                or (index + 1) * frame.width * frame.height * (1 + imported_count) > 950_000_000
                or time.monotonic() > deadline
            ):
                raise ValueError("Select a shorter clip to render masks, outlines or anchors.")
            if frame.pts is None:
                raise ValueError("This frame lacks a presentation timestamp.")
            t = frame.pts * frame.time_base
            first_time = t if first_time is None else first_time
            at = recipe.get("start", 0) + float(t)
            picture = frame.to_image()
            if references.times:
                references.observe(float(t), picture)
            if anchors:
                if index == 0:
                    picture.save(clip.parent / "first.png")
                last = picture
            if regions:
                edit, protect = (Image.new("L", picture.size) for _ in range(2))
                if track:
                    if picture.width * picture.height > 4_200_000:
                        raise ValueError(
                            "Motion following supports frames up to 4.2 megapixels. Use manual anchors for larger clips."
                        )
                    gray = cv2.cvtColor(np.asarray(picture.convert("RGB")), cv2.COLOR_RGB2GRAY)
                    field = motion_field(previous_gray, gray) if masks and previous_gray is not None else None
                for slot, (region, keys) in enumerate(regions_with_keys):
                    target = protect if region["role"] == "protect" else edit
                    if region.get("maskSource"):
                        from modiff.source_region_media import clip_region_masks

                        if slot not in imported:
                            path = (region_files or {}).get(region["maskSource"])
                            if path is None:
                                raise ValueError("Relink the imported mask clip.")
                            reader = clip_region_masks(
                                path,
                                region.get("maskChannel", "brightness"),
                                framing.source if framing else picture.size,
                                recipe.get("start", 0),
                            )
                            stack.callback(reader.close)
                            imported[slot] = reader
                        sample = next(imported[slot], None)
                        if sample is None or abs(sample[0] - at) > 0.00101:
                            raise ValueError(
                                "The mask clip must match the source frame times across the selected range."
                            )
                        seed = framing.mask(sample[1]) if framing else sample[1]
                        target.paste(ImageChops.lighter(target, mask_edge(seed, region)))
                    if not region.get("followMotion"):
                        rect = region_at(keys, at, region.get("interpolate", False))
                        if rect is not None:
                            seed = mask_edge(_region_seed(picture.size, rect, framing), region)
                            target.paste(ImageChops.lighter(target, seed))
                        continue
                    use_reverse = reverse.selected(slot, index)
                    if use_reverse:
                        target.paste(ImageChops.lighter(target, mask_edge(reverse.image(slot, index), region)))
                    if region.get("direction") == "backward":
                        continue
                    key = bisect_right(keys, at + 1e-7, key=lambda entry: entry[0]) - 1
                    if key >= 0 and keys[key][0] > previous_time + 1e-7:
                        rect = keys[key][1]
                        masks.pop(slot, None)
                        if rect is not None:
                            seed = _region_seed(picture.size, rect, framing)
                            masks[slot] = np.asarray(seed)
                    elif slot in masks:
                        propagated, score = advance_source_outline(masks[slot], field, previous_gray, gray, region)
                        if field is None or score < 0.55:
                            del masks[slot]
                            if not use_reverse:
                                review.append(
                                    {
                                        "name": str(region.get("name") or "Object")[:120],
                                        "time": float(t - first_time),
                                        "sourceTime": at,
                                        "reason": "Shot change" if field is None else "Lost match",
                                    }
                                )
                        else:
                            masks[slot] = propagated
                    if slot in masks and not use_reverse:
                        seed = mask_edge(Image.fromarray(masks[slot]), region)
                        target.paste(ImageChops.lighter(target, seed))
                if track:
                    previous_gray = gray
                    previous_time = at
                images["mask"] = ImageChops.subtract(edit, protect)
            if guides:
                edges = picture.convert("L").filter(ImageFilter.FIND_EDGES)
                cutoff = number(recipe.get("detail", 24), 0, 255)
                edges = edges.point(lambda p: 255 if p > cutoff else 0)
                ImageDraw.Draw(edges).rectangle((0, 0, edges.width - 1, edges.height - 1), outline=0)
                images["guide"] = ImageOps.invert(edges) if recipe.get("invertGuide") else edges
            for name, image in images.items():
                if name not in writers:
                    output = stack.enter_context(av.open(str(clip.parent / (name + ".mkv")), mode="w"))
                    stream = output.add_stream("ffv1", rate=source.average_rate or Fraction(24))
                    stream.width, stream.height = image.size
                    stream.pix_fmt = "gray"
                    stream.codec_context.time_base = source.time_base
                    writers[name] = (output, stream)
                output, stream = writers[name]
                encoded = av.VideoFrame.from_image(image).reformat(format="gray")
                encoded.time_base = source.time_base
                encoded.pts = round((t - first_time) / source.time_base)
                for packet in stream.encode(encoded):
                    output.mux(packet)
        if first_time is None:
            raise ValueError("There are no frames in the selected range.")
        if references.times:
            duration = float(t)
            if source.duration:
                duration = float(((source.start_time or 0) + source.duration) * source.time_base)
            references.finish(duration)
            if reference_samples is not None:
                reference_samples.extend(references.samples)
        if anchors:
            last.save(clip.parent / "last.png")
        for output, stream in writers.values():
            for packet in stream.encode():
                output.mux(packet)
    return review
