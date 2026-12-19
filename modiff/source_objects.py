"""On-demand object proposals in source coordinates. Nothing runs during preview."""

import base64
from fractions import Fraction
import io
import math
import time

from modiff.source_image_edit import _magic_selection, number, render_image
from modiff.source_edit_worker import check_source_edit


def pixel(image, point):
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError("Click inside the picture.")
    return [round(number(v, 0, 1) * (size - 1)) for v, size in zip(point, image.size)]


def select_colour(image, point, tolerance):
    return _magic_selection(image, pixel(image, point), dict(method="edge", tolerance=tolerance, smooth=True))


def video_outline(mask):
    import cv2
    import numpy as np

    contours, _ = cv2.findContours(np.asarray(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or min(mask.size) < 2:
        raise ValueError("No outline found. Choose a point inside a larger object.")
    contour = max(contours, key=cv2.contourArea)
    for tolerance in (0.6, 1, 2, 4, 8, 16, 32):
        polygon = cv2.approxPolyDP(contour, tolerance, True).reshape(-1, 2)
        if 3 <= len(polygon) <= 256:
            return (polygon / (mask.width - 1, mask.height - 1)).ravel().tolist()
    raise ValueError("Cannot outline this object. Draw a correction instead.")


def frame_at(path, seconds):
    import av

    if not path:
        raise ValueError("Choose a clip before selecting a subject.")
    at = number(seconds, 0, 7200)
    with path.open("rb") as f, av.open(f, options={"protocol_whitelist": "pipe"}) as media:
        if not media.streams.video:
            raise ValueError("Select a video file.")
        stream = media.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = 1
        if not 0 < codec.width * codec.height <= 16_000_000:
            raise ValueError("Select a video with frames up to 16 megapixels.")
        origin = Fraction(media.start_time or 0, av.time_base)
        if at:
            media.seek(math.floor((at + origin) / stream.time_base), stream=stream, backward=True)
        frame = None
        deadline = time.monotonic() + 15
        for index, current in enumerate(media.decode(stream)):
            check_source_edit()
            if index >= 2048 or time.monotonic() > deadline or current.width * current.height > 16_000_000:
                raise ValueError("This frame exceeds the selection budget.")
            if current.pts is None:
                continue
            timestamp = float(current.pts * current.time_base - origin)
            if timestamp > at + 1e-6 and frame is not None:
                break
            frame = current
            if timestamp >= at - 1e-6:
                break
        if frame is None:
            raise ValueError("Move to a visible frame.")
        image = frame.to_image()
        if frame.rotation:
            image = image.rotate(frame.rotation, expand=True)
        return image.convert("RGBA"), float(frame.pts * frame.time_base - origin)


def propose(source, recipe, options, *, cancelled=lambda: False):
    method = options.get("method")
    if recipe.get("version") != 1 or recipe.get("kind") not in ("image", "video"):
        raise ValueError("Select an image or clip.")
    video = recipe["kind"] == "video"
    if method not in ("edge", "object", "name") or not video and method == "edge":
        raise ValueError("Choose a supported object selection method.")
    points = options.get("points", [])
    if not isinstance(points, list) or len(points) > 16 or not all(isinstance(p, dict) for p in points):
        raise ValueError("Use at most 16 points.")
    labels = [p.get("include") for p in points]
    if not all(type(label) is bool for label in labels) or (method != "name" and True not in labels):
        raise ValueError("Mark a point inside the subject.")
    phrase = options.get("phrase", "") if method == "name" else ""
    if not isinstance(phrase, str) or len(phrase) > 120 or method == "name" and not phrase.strip(" ."):
        raise ValueError("Describe one object in 120 characters or fewer.")
    if video:
        image, timestamp = frame_at(source, options.get("time"))
        if timestamp < number(recipe.get("start", 0), 0, 7200) - 1e-6 or (
            recipe.get("end") is not None and timestamp >= number(recipe["end"], 0, 7200)
        ):
            raise ValueError("Select a frame inside the trimmed range.")
    else:
        strokes = recipe.get("strokes", [])
        if not isinstance(strokes, list) or len(strokes) > 1024 or not all(isinstance(s, dict) for s in strokes):
            raise ValueError("Invalid source drawing.")
        # Selection uses exactly the painted original and never an expanded or resized preview.
        draft = {k: recipe[k] for k in ("width", "height", "background", "invertImage") if k in recipe}
        draft["strokes"] = [s for s in strokes if s.get("layer") == "paint"]
        image = render_image(source, draft)["image"]
    if method == "edge":
        mask = select_colour(image, points[labels.index(True)].get("point"), options.get("tolerance", 84))
    else:
        from modiff.source_object_models import predict_object

        mask = predict_object(
            image,
            [pixel(image, p.get("point")) for p in points],
            list(map(int, labels)),
            phrase.strip(),
            number(options.get("confidence", 0.3), 0.05, 0.95),
            cancelled=cancelled,
        )
    if video:
        return {"contour": video_outline(mask), "time": timestamp}
    buffer = io.BytesIO()
    mask.save(buffer, format="PNG")
    return {"png": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")}
