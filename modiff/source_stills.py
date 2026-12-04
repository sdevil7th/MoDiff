"""Create a bounded silent source clip from ordered stills on an integer frame grid."""

import time

import av
from PIL import Image, ImageOps

from modiff.path_identifiers import data_path_identifier, resolve_data_path_identifier
from modiff.source_edit_worker import check_source_edit


def build_still_source(recipe, root, work, preserve):
    stills = recipe.get("stills")
    fps = recipe.get("fps", 24)
    if type(fps) is not int or not 1 <= fps <= 60 or not isinstance(stills, list) or not 1 <= len(stills) <= 32:
        raise ValueError("Choose 1–32 pictures and a frame rate between 1 and 60.")
    saved, snapshots = [], []
    base = work / "original-sequence.mp4"
    total = 0
    deadline = time.monotonic() + 180
    with av.open(str(base), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.codec_context.thread_count = 2
        for item in stills:
            if not isinstance(item, dict) or type(item.get("frames")) is not int or not 1 <= item["frames"] <= 3600:
                raise ValueError("Each still needs a positive whole number of frames, up to 3600.")
            snap, target = preserve(resolve_data_path_identifier(item.get("file"), root), root, work)
            snapshots.append((snap, target))
            saved.append({**item, "file": data_path_identifier(target, root)})
            with Image.open(snap) as im:
                if im.width * im.height > 16_000_000:
                    raise ValueError("Use stills of at most 16 megapixels.")
                picture = ImageOps.exif_transpose(im).convert("RGBA")
            if not total:
                stream.width, stream.height = picture.size
                stream.pix_fmt = "yuv444p" if picture.width % 2 or picture.height % 2 else "yuv420p"
            total += item["frames"]
            if total > 3600 or total * stream.width * stream.height > 950_000_000:
                raise ValueError("Use a shorter or smaller guide sequence.")
            canvas = Image.new("RGB", picture.size)
            canvas.paste(picture, mask=picture.getchannel("A"))
            canvas = ImageOps.pad(canvas, (stream.width, stream.height), color="black")
            for index in range(item["frames"]):
                check_source_edit()
                if time.monotonic() > deadline:
                    raise ValueError("This sequence exceeded the source editor's time budget.")
                frame = av.VideoFrame.from_image(canvas)
                frame.pts = total - item["frames"] + index
                for packet in stream.encode(frame):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    source, original = preserve(base, root, work)
    snapshots.append((source, original))
    return source, original, {**recipe, "stills": saved}, snapshots
