"""Select ordered references from actual output frames after the trim and crop."""

import math

from PIL import Image


MAX_REFERENCES = 16
VIDEO_EDIT_PORTS = (
    "timing_cues",
    "mask_video",
    "guide_video",
    "first_frame",
    "last_frame",
    "reference_frames",
    "reference_times",
    "pose_video",
    "face_video",
    "shot_plan",
)


def reference_filename(index):
    return f"reference-{index:02d}.png"


class FrameReferences:
    def __init__(self, recipe, directory):
        self.start = recipe.get("start", 0)
        end = recipe.get("end")
        self.times = recipe.get("videoReferenceTimes", [])
        if not isinstance(self.times, list) or len(self.times) > MAX_REFERENCES:
            raise ValueError(f"Choose at most {MAX_REFERENCES} reference frames.")
        if any(
            type(t) not in (int, float)
            or not math.isfinite(t)
            or not self.start <= t <= 7200
            or (end is not None and t >= end)
            for t in self.times
        ) or any(a >= b for a, b in zip(self.times, self.times[1:])):
            raise ValueError("Reference times must be distinct, ordered, and inside the selected clip.")
        self.directory = directory
        self.samples = []
        self.previous = None
        self.pixels = 0

    def _save(self, frame):
        time, picture = frame
        if self.samples and time <= self.samples[-1]["time"]:
            raise ValueError("Two references land on the same video frame. Move or remove one.")
        slot = len(self.samples)
        self.pixels += picture.width * picture.height
        if self.pixels > 64_000_000:
            raise ValueError("The reference images exceed the decoded pixel limit.")
        picture.save(self.directory / reference_filename(slot))
        self.samples.append({"requested": self.times[slot], "time": time, "sourceTime": self.start + time})

    def observe(self, time, picture):
        if len(self.samples) == len(self.times):
            return
        if picture.width * picture.height > 16_000_000:
            raise ValueError("Use reference frames of at most 16 megapixels.")
        current = (time, picture)
        while len(self.samples) < len(self.times):
            wanted = self.times[len(self.samples)] - self.start
            if wanted > time:
                break
            previous = self.previous
            self._save(previous if previous and wanted - previous[0] <= time - wanted else current)
        self.previous = current

    def finish(self, duration):
        while self.previous and len(self.samples) < len(self.times):
            if self.times[len(self.samples)] - self.start >= duration:
                raise ValueError("A reference falls outside the edited clip.")
            self._save(self.previous)


def read_references(directory, record, *, load, interrupted):
    samples = record.get("referenceSamples", [])
    if not samples:
        return {}
    if not isinstance(samples, list) or len(samples) > MAX_REFERENCES or not all(isinstance(s, dict) for s in samples):
        raise ValueError("Saved reference frames are invalid.")
    times = [entry.get("time") for entry in samples]
    if any(type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= 7200 for t in times):
        raise ValueError("Saved reference times are invalid.")
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Saved reference times must be in order.")
    images = []
    pixels = 0
    for i in range(len(times)):
        if interrupted and interrupted():
            raise InterruptedError("Reference frame loading interrupted.")
        file = directory / reference_filename(i)
        if file.resolve() != file or not file.is_file():
            raise ValueError("A saved reference frame is missing or has moved.")
        if load:
            with Image.open(file) as picture:
                pixels += picture.width * picture.height
                if picture.width * picture.height > 16_000_000 or pixels > 64_000_000:
                    raise ValueError("The reference images exceed the decoded pixel limit.")
                images.append(picture.convert("RGB"))
    return {"reference_frames": images if load else True, "reference_times": times if load else True}
