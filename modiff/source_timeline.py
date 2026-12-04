"""Inspect a bounded window of a local source at its native presentation times."""

import math
import time
from fractions import Fraction
from pathlib import Path


def _channel_peaks(frame, timestamp, start, end, peaks, spectral_samples=None):
    import numpy as np

    rate = frame.sample_rate
    first = max(0, math.ceil((start - timestamp) * rate))
    last = min(frame.samples, math.ceil((end - timestamp) * rate))
    if last <= first:
        return
    channels, bins, _ = peaks.shape
    data = frame.to_ndarray()
    data = data if frame.format.is_planar else data.reshape(-1, channels).T
    data = data[:, first:last]
    if np.issubdtype(data.dtype, np.integer):
        midpoint = 2 ** (8 * data.dtype.itemsize - 1)
        offset = midpoint if np.issubdtype(data.dtype, np.unsignedinteger) else 0
        data = (data.astype(np.float64) - offset) / midpoint
    if spectral_samples is not None:
        offset = max(0, round((timestamp - start) * rate) + first)
        count = min(data.shape[1], len(spectral_samples) - offset)
        if count > 0:
            spectral_samples[offset : offset + count] = data[0, :count]
    # Compute each boundary once, in sample coordinates. Floating-point
    # rounding at a bucket edge can otherwise assign an impulse to both bins.
    bucket_start = max(0, math.floor((timestamp + Fraction(first, rate) - start) * bins / (end - start)))
    bucket_end = min(bins, math.ceil((timestamp + Fraction(last, rate) - start) * bins / (end - start)))
    for bucket in range(bucket_start, bucket_end):
        left = max(first, math.ceil((start + (end - start) * bucket / bins - timestamp) * rate))
        right = min(last, math.ceil((start + (end - start) * (bucket + 1) / bins - timestamp) * rate))
        if right > left:
            samples = data[:, left - first : right - first]
            peaks[:, bucket, 0] = np.minimum(peaks[:, bucket, 0], samples.min(axis=1))
            peaks[:, bucket, 1] = np.maximum(peaks[:, bucket, 1], samples.max(axis=1))


def _picture_url(image, fmt):
    from base64 import b64encode
    from io import BytesIO

    encoded = BytesIO()
    image.save(encoded, format=fmt)
    return f"data:image/{fmt.lower()};base64," + b64encode(encoded.getvalue()).decode("ascii")


def _spectrogram(samples, bins):
    import numpy as np
    from PIL import Image

    width = min(bins, 256)
    window = np.hanning(512)
    padded = np.pad(samples, (256, 256))
    starts = np.linspace(0, len(samples) - 1, width).astype(int)
    magnitude = np.abs(np.fft.rfft(padded[starts[:, None] + np.arange(512)] * window, axis=1)) / (window.sum() / 2)
    db = 20 * np.log10(np.maximum(magnitude, 1e-5))
    pixels = (np.clip((db + 80) / 80, 0, 1) * 255).astype(np.uint8).T[::-1]
    return _picture_url(Image.fromarray(pixels), "PNG")


def inspect_source_window(path: Path, *, track="video", start=0.0, span=10.0, bins=128, details=False):
    if track not in {"audio", "video"}:
        raise ValueError("Select an audio or video track.")
    if not (math.isfinite(start) and start >= 0 and math.isfinite(span) and 0 < span <= 30):
        raise ValueError("Select a finite time window of at most 30 seconds.")
    if not isinstance(bins, int) or not 1 <= bins <= 1024:
        raise ValueError("Choose between 1 and 1024 waveform columns.")

    import av
    import numpy as np

    with Path(path).open("rb") as source, av.open(source, options={"protocol_whitelist": "pipe"}) as container:
        streams = getattr(container.streams, track)
        if not streams:
            raise ValueError(f"This file has no {track} track.")
        stream = streams[0]
        origin = Fraction(container.start_time or 0, av.time_base)
        duration = (
            Fraction(container.duration, av.time_base)
            if container.duration is not None
            else stream.duration * stream.time_base
            if stream.duration is not None
            else None
        )
        start, span = Fraction(str(start)), Fraction(str(span))
        if duration is not None and start >= duration:
            raise ValueError("The selected window starts after the end of the source.")
        end = min(start + span, duration) if duration is not None else start + span
        result = {
            "startSeconds": float(start),
            "endSeconds": float(end),
            "durationSeconds": float(duration) if duration is not None else None,
            "hasVideo": bool(container.streams.video),
            "hasAudio": bool(container.streams.audio),
        }
        codec = stream.codec_context
        codec.thread_count = 1
        samples = None
        if track == "video":
            from importlib.util import find_spec

            result["motionTracking"] = find_spec("cv2") is not None
            if codec.width * codec.height > 32_000_000:
                raise ValueError("This frame exceeds the source monitor's pixel limit.")
            result.update(width=codec.width, height=codec.height, frameTimes=[], frameAtStart=None)
            if details:
                result["filmstrip"] = []
                next_thumbnail = start
        else:
            names = [channel.name for channel in codec.layout.channels]
            if not 1 <= len(names) <= 32:
                raise ValueError("Unsupported channel count.")
            result.update(sampleRate=codec.sample_rate, channelNames=names)
            peaks = np.zeros((len(names), bins, 2))
            if details:
                length = math.ceil((end - start) * codec.sample_rate)
                if not 1 <= length <= 6_000_000:
                    raise ValueError("Choose a shorter window for the spectrogram.")
                samples = np.zeros(length, dtype=np.float32)
        if start:
            container.seek(math.floor((start + origin) / stream.time_base), stream=stream, backward=True)
        deadline = time.monotonic() + 20
        for index, packet in enumerate(container.demux(stream)):
            if index >= 20000 or time.monotonic() > deadline:
                raise ValueError("The selected window exceeds the source monitor's decode budget.")
            finished = False
            for frame in packet.decode():
                if frame.pts is None:
                    continue
                timestamp = frame.pts * frame.time_base - origin
                if timestamp >= end:
                    finished = True
                    break
                if track == "audio":
                    _channel_peaks(frame, timestamp, start, end, peaks, samples)
                else:
                    if timestamp <= start:
                        result["frameAtStart"] = float(timestamp)
                    if timestamp >= start:
                        result["frameTimes"].append(float(timestamp))
                        if details and timestamp >= next_thumbnail and len(result["filmstrip"]) < 6:
                            image = frame.to_image()
                            image.thumbnail((144, 96))
                            result["filmstrip"].append(
                                {"time": float(timestamp), "image": _picture_url(image, "JPEG")}
                            )
                            next_thumbnail = timestamp + (end - start) / 6
            if finished:
                break
        if track == "audio":
            result["peaks"] = peaks.tolist()
            if samples is not None:
                result["spectrogram"] = _spectrogram(samples, bins)
        return result
