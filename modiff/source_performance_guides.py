"""Bind prepared body-pose and close-up face clips to one source timeline."""

from contextlib import ExitStack
from itertools import zip_longest
import time
from bisect import bisect_right
from fractions import Fraction
from tempfile import TemporaryDirectory

from modiff.path_identifiers import data_path_identifier, resolve_data_path_identifier
from modiff.source_edit_worker import check_source_edit
from modiff.source_image_edit import number


def prepare_performance_guides(recipe, root, work, rendered, preserve, render):
    import av

    pair = recipe.get("performanceClips")
    if (
        not isinstance(pair, dict)
        or set(pair) != {"pose", "face"}
        or not all(isinstance(v, str) and v for v in pair.values())
    ):
        raise ValueError("Choose a prepared body-pose clip and a face clip from the same performance.")
    originals, snapshots = {}, []
    for role in ("pose", "face"):
        snapshot, target = preserve(resolve_data_path_identifier(pair[role], root), root, work)
        originals[role] = data_path_identifier(target, root)
        snapshots.append((snapshot, target))
    if originals["pose"] == originals["face"]:
        raise ValueError("Choose separate body-pose and face guides. The two roles cannot use the same file.")
    trim = {key: recipe[key] for key in ("start", "end") if key in recipe}
    trim.update(kind="video", operation="trim", linkedAudio=False)
    for (role, _), (snapshot, _) in zip(originals.items(), snapshots, strict=True):
        # Framing is a spatial edit in the original picture geometry; a
        # pre-cropped face guide is already in its own coordinate system.
        settings = {**trim, "framing": recipe.get("framing") if role == "pose" else None}
        render(snapshot, settings, rendered / f"{role}.mp4")
    with ExitStack() as stack:
        containers = [
            stack.enter_context(av.open(str(rendered / name))) for name in ("clip.mp4", "pose.mp4", "face.mp4")
        ]
        streams = [container.streams.video[0] for container in containers]
        if (streams[0].width, streams[0].height) != (streams[1].width, streams[1].height):
            raise ValueError("The body-pose clip must match the picture dimensions; the face can be a close-up.")
        readers = [container.decode(stream) for container, stream in zip(containers, streams, strict=True)]
        deadline = time.monotonic() + 120
        pixels = 0
        for index, frames in enumerate(zip_longest(*readers)):
            check_source_edit()
            if any(frame is None or frame.pts is None for frame in frames):
                raise ValueError("The picture, pose and face clips must cover the same frames.")
            times = [frame.pts * frame.time_base for frame in frames]
            # Allow different container time bases to round the same instant.
            tolerance = min(0.00101, float(max(frame.time_base for frame in frames)))
            if max(times) - min(times) > tolerance:
                raise ValueError("The pose and face guides must match the picture presentation times.")
            pixels += sum(frame.width * frame.height for frame in frames)
            if index >= 3600 or pixels > 950_000_000 or time.monotonic() > deadline:
                raise ValueError("Select a shorter performance to check the paired guides.")
    return {**recipe, "performanceClips": originals}, snapshots


def _performer_keys(recipe, end):
    start = recipe.get("start", 0)
    raw = recipe["performerKeys"]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 128:
        raise ValueError("Mark 1 to 128 performer poses in the clip.")
    keys = []
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("A performer key needs joint positions and a face crop.")
        at = number(row.get("time"), start, end)
        if keys and at <= keys[-1][0]:
            raise ValueError("Place the performer poses at distinct times in order.")
        joints, face = row.get("joints"), row.get("face")
        if not isinstance(joints, list) or len(joints) != 18:
            raise ValueError("A manual performer needs 18 body joints.")
        for joint in joints:
            if not isinstance(joint, list) or len(joint) != 3 or type(joint[2]) is not bool:
                raise ValueError("A body joint needs x, y and a visibility switch.")
            number(joint[0], 0, 1)
            number(joint[1], 0, 1)
        if not isinstance(face, list) or len(face) != 4:
            raise ValueError("Mark the performer's face crop.")
        left, top, right, bottom = [number(x, 0, 1) for x in face]
        if left >= right or top >= bottom:
            raise ValueError("Draw a face crop with positive width and height.")
        keys.append((at, joints, face))
    return keys


def _pose_at(keys, at):
    right = bisect_right(keys, at, key=lambda k: k[0])
    if right == 0 or right == len(keys):
        return keys[0 if right == 0 else -1][1:]
    (t1, j1, f1), (t2, j2, f2) = keys[right - 1], keys[right]
    if abs(t1 - at) < 1e-7:
        return j1, f1
    alpha = (at - t1) / (t2 - t1)

    def mix(a, b):
        return a + alpha * (b - a)

    return [
        [mix(x, u), mix(y, v), present and following]
        for (x, y, present), (u, v, following) in zip(j1, j2, strict=True)
    ], [mix(a, b) for a, b in zip(f1, f2, strict=True)]


def render_manual_performance(recipe, snapshot, rendered, framing, render):
    import av
    from pathlib import Path
    from PIL import Image, ImageOps
    from modiff.source_image_guidance import draw_pose

    if "performanceClips" in recipe:
        raise ValueError("Choose either prepared guides or manual performer poses.")
    end = recipe.get("end")
    if end is None:
        from modiff.source_timeline import inspect_source_window

        end = inspect_source_window(snapshot, track="video", span=0.01, bins=1)["durationSeconds"]
    keys = _performer_keys(recipe, end)
    with ExitStack() as stack:
        picture = rendered / "clip.mp4"
        if framing:
            # The editor's landmarks refer to original picture coordinates. Preserve the
            # face outside a crop; apply the picture transformation only to the body map.
            picture = Path(stack.enter_context(TemporaryDirectory(dir=rendered.parent))) / "unframed.mp4"
            render(snapshot, {**recipe, "framing": None, "linkedAudio": False}, picture)
        container = stack.enter_context(av.open(str(picture)))
        source = container.streams.video[0]
        writers = []
        for name, size in (("pose", framing.size if framing else (source.width, source.height)), ("face", (256, 256))):
            out = stack.enter_context(av.open(str(rendered / f"{name}.mp4"), "w"))
            stream = out.add_stream("libx264", rate=source.average_rate or Fraction(24))
            stream.width, stream.height = size
            stream.pix_fmt = "yuv444p" if any(n % 2 for n in size) else "yuv420p"
            stream.codec_context.time_base = source.time_base
            stream.codec_context.thread_count = 2
            stream.codec_context.max_b_frames = 0
            writers.append((out, stream))
        deadline = time.monotonic() + 120
        pixels = 0
        for index, frame in enumerate(container.decode(source)):
            check_source_edit()
            pixels += frame.width * frame.height + writers[0][1].width * writers[0][1].height + 256**2
            if (
                index >= 3600
                or pixels > 950_000_000
                or frame.width * frame.height > 16_000_000
                or time.monotonic() > deadline
            ):
                raise ValueError("Select a shorter or smaller range for performer guides.")
            if frame.pts is None:
                raise ValueError("The performer clip needs native presentation times.")
            at = recipe.get("start", 0) + float(frame.pts * frame.time_base)
            joints, crop = _pose_at(keys, at)
            pose = draw_pose((frame.width, frame.height), {"schema": "coco18", "joints": joints})
            if framing:
                pose = Image.merge("RGB", tuple(framing.mask(channel) for channel in pose.split()))
            left, top, right, bottom = crop
            x, y = min(frame.width - 1, int(left * frame.width)), min(frame.height - 1, int(top * frame.height))
            face = frame.to_image().crop(
                (x, y, max(x + 1, round(right * frame.width)), max(y + 1, round(bottom * frame.height)))
            )
            face = ImageOps.pad(face, (256, 256), method=Image.Resampling.LANCZOS, color="black")
            for (out, stream), image in zip(writers, (pose, face), strict=True):
                encoded = av.VideoFrame.from_image(image)
                encoded.pts, encoded.time_base = frame.pts, frame.time_base
                for packet in stream.encode(encoded):
                    out.mux(packet)
        for out, stream in writers:
            for packet in stream.encode():
                out.mux(packet)
