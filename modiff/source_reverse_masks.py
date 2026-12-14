"""Bounded backwards pass over actual trimmed frames, using the same optical flow as forwards."""

from bisect import bisect_left, bisect_right
from tempfile import TemporaryFile
import time

from modiff.source_edit_worker import check_source_edit


class ReverseMasks:
    def __init__(self, stack, clip, regions, recipe, framing, review, deadline):
        self.by_slot = {}
        slots = [
            (i, region, keys)
            for i, (region, keys) in enumerate(regions)
            if region.get("followMotion") and region.get("direction", "forward") in ("backward", "both")
        ]
        if not slots:
            return
        import av
        import cv2
        import numpy as np
        from modiff.mask_motion import advance_source_outline, motion_field
        from modiff.source_video_edit import _region_seed

        gray_file = stack.enter_context(TemporaryFile(dir=clip.parent))
        times = []
        with av.open(str(clip)) as source:
            for i, frame in enumerate(source.decode(video=0)):
                check_source_edit()
                pixels = frame.width * frame.height
                if (
                    frame.pts is None
                    or pixels > 4_200_000
                    or i >= 3600
                    or (i + 1) * (pixels + (pixels + 7) // 8 * len(slots)) > 256 * 1024**2
                ):
                    raise ValueError(
                        "Select a shorter or smaller range for backward tracking (256 MiB working limit)."
                    )
                if time.monotonic() > deadline:
                    raise ValueError("Select a shorter range to track backward.")
                size = (frame.width, frame.height)
                if i and size != self.size:
                    raise ValueError("A tracked clip must have a constant picture size.")
                self.size = size
                gray_file.write(cv2.cvtColor(frame.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY).tobytes())
                times.append(recipe.get("start", 0) + float(frame.pts * frame.time_base))
        if not times:
            return
        edits = {}
        masks = {}
        self.stride = (pixels + 7) // 8
        for slot, region, keys in slots:
            buffer = stack.enter_context(TemporaryFile(dir=clip.parent))
            buffer.truncate(self.stride * len(times))
            seeds = {}
            for t, shape in keys:
                i = bisect_left(times, t - 1e-7)
                if t >= recipe.get("start", 0) - 1e-7 and i < len(times):
                    seeds[i] = shape
            edits[slot] = seeds
            self.by_slot[slot] = (region.get("direction"), tuple(sorted(seeds)), seeds, buffer)
        previous = None
        for i in reversed(range(len(times))):
            check_source_edit()
            if time.monotonic() > deadline:
                raise ValueError("Select a shorter range to track backward.")
            gray_file.seek(i * pixels)
            gray = np.frombuffer(gray_file.read(pixels), dtype=np.uint8).reshape(self.size[1], self.size[0])
            flow = motion_field(previous, gray) if masks and previous is not None else None
            for slot, region, _ in slots:
                if i in edits[slot]:
                    masks.pop(slot, None)
                    shape = edits[slot][i]
                    if shape is not None:
                        masks[slot] = np.asarray(_region_seed(self.size, shape, framing))
                elif slot in masks:
                    value, score = advance_source_outline(masks[slot], flow, previous, gray, region)
                    if score < 0.55 or flow is None:
                        masks.pop(slot)
                        if self.selected(slot, i):
                            review.append(
                                {
                                    "name": str(region.get("name") or "Object")[:120],
                                    "time": times[i] - times[0],
                                    "sourceTime": times[i],
                                    "reason": "Shot change (backward)" if flow is None else "Lost match (backward)",
                                }
                            )
                    else:
                        masks[slot] = value
                if slot in masks:
                    stream = self.by_slot[slot][-1]
                    stream.seek(i * self.stride)
                    stream.write(np.packbits(masks[slot]).tobytes())
            previous = gray

    def selected(self, slot, i):
        if slot not in self.by_slot:
            return False
        direction, indices, seeds, _ = self.by_slot[slot]
        if direction == "backward":
            return True
        right = bisect_left(indices, i)
        return (
            right < len(indices)
            and (not right or i - indices[right - 1] > indices[right] - i)
            and seeds[indices[right]] is not None
        )

    def image(self, slot, i):
        import numpy as np
        from PIL import Image

        _, indices, seeds, stream = self.by_slot[slot]
        left = bisect_right(indices, i) - 1
        if left >= 0 and seeds[indices[left]] is None:
            return Image.new("L", self.size)
        stream.seek(i * self.stride)
        values = np.unpackbits(
            np.frombuffer(stream.read(self.stride), dtype=np.uint8), count=self.size[0] * self.size[1]
        )
        return Image.fromarray(values.reshape(self.size[1], self.size[0]) * 255)
