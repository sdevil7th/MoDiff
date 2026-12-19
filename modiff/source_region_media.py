"""Read an operator-supplied mask on the oriented source coordinate and time grids."""

from fractions import Fraction

from PIL import Image, ImageOps

from modiff.source_edit_worker import check_source_edit


def region_media(recipe, resolve):
    """Resolve each distinct file once, before rendering or transferring the recipe."""
    key = "videoRegions" if recipe.get("kind") == "video" else "regions"
    regions = recipe.get(key, [])
    if not isinstance(regions, list) or len(regions) > (16 if key == "videoRegions" else 32):
        raise ValueError("Too many source regions.")
    saved, paths, names = [], {}, {}
    total = 0
    def retain(reference):
        nonlocal total
        if not isinstance(reference, str) or not reference:
            raise ValueError("Choose a valid selection file.")
        if reference not in names:
            name, path = resolve(reference)
            total += path.stat().st_size
            if total > 512 * 1024**2:
                raise ValueError("Imported region masks must fit within 512 MiB.")
            paths[name], names[reference] = path, name
        return names[reference]

    if recipe.get("kind") == "image":
        strokes = recipe.get("strokes", [])
        if not isinstance(strokes, list) or len(strokes) > 1024:
            raise ValueError("Too many image strokes.")
        accepted = [s for s in strokes if isinstance(s, dict) and s.get("tool") == "accepted-mask-v1"]
        if len(accepted) > 32:
            raise ValueError("Use at most 32 accepted object masks per image.")
        if accepted:
            recipe = {**recipe, "strokes": [
                {**s, "file": retain(s.get("file"))} if isinstance(s, dict) and s.get("tool") == "accepted-mask-v1"
                else s for s in strokes
            ]}

    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("Invalid source region.")
        reference = region.get("maskSource")
        if reference is not None:
            if (
                not isinstance(reference, str)
                or not reference
                or region.get("maskChannel", "brightness") not in ("brightness", "alpha")
            ):
                raise ValueError("Choose a mask file and channel.")
            region = {**region, "maskSource": retain(reference)}
        saved.append(region)
    return ({**recipe, key: saved} if paths else recipe), paths


def _channel(image, channel, size):
    if image.size != size:
        raise ValueError("The prepared mask must match the oriented source dimensions.")
    if channel == "alpha":
        if "A" not in image.getbands() and "transparency" not in image.info:
            raise ValueError("This mask has no alpha channel. Choose Brightness.")
        return image.convert("RGBA").getchannel("A")
    return image.convert("L")


def image_region_mask(path, channel, size):
    with Image.open(path) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError("The prepared mask exceeds the source editor's pixel limit.")
        return _channel(ImageOps.exif_transpose(image), channel, size)


def clip_region_masks(path, channel, size, start):
    import av

    with path.open("rb") as file, av.open(file, options={"protocol_whitelist": "pipe"}) as container:
        if not container.streams.video:
            raise ValueError("Select a clip with a video mask track.")
        track = container.streams.video[0]
        if track.width * track.height != size[0] * size[1]:
            raise ValueError("The mask clip must match the source dimensions.")
        origin = Fraction(container.start_time or 0, av.time_base)
        if start:
            container.seek(int((origin + Fraction(str(start))) / track.time_base), stream=track)
        for index, frame in enumerate(container.decode(track)):
            check_source_edit()
            if index >= 7200 or frame.pts is None or frame.width * frame.height > 16_000_000:
                raise ValueError("The mask clip exceeds the editor limits or has missing frame times.")
            timestamp = float(frame.pts * frame.time_base - origin)
            if timestamp < start - 0.001:
                continue
            if channel == "alpha":
                if not any(component.is_alpha for component in frame.format.components):
                    raise ValueError("This mask clip has no alpha channel. Choose Brightness.")
                image = Image.fromarray(frame.to_ndarray(format="rgba"))
            else:
                image = frame.to_image()
            rotation = frame.rotation % 360
            yield timestamp, _channel(image.rotate(rotation, expand=True) if rotation else image, channel, size)
