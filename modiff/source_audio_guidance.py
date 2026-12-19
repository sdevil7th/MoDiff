"""Author audio guides from local recordings. All time coordinates are in seconds."""

from collections.abc import Mapping
from pathlib import Path

from modiff.path_identifiers import data_path_identifier, resolve_data_path_identifier
from modiff.source_edit_worker import check_source_edit
from modiff.source_image_edit import number


AUDIO_PORTS = {
    "selected_sound": ("Selected sound", "audio"),
    "melody_audio": ("Melody audio", "audio"),
    "melody_notes": ("Melody notes", "collection"),
    "reference_audio": ("Music reference", "audio"),
    "repaint_ranges": ("Repaint ranges", "collection"),
    "edited_speech": ("Edited speech", "audio"),
    "sound_layer": ("Timed sound layer", "audio"),
}


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("An audio guide must be a settings object.")
    return value


def _entries(value, limit, label):
    if not isinstance(value, list) or not 1 <= len(value) <= limit:
        raise ValueError(f"Provide between one and {limit} {label}.")
    return [_object(item) for item in value]


def _text(value, limit, label):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Enter a {label} of up to {limit} characters.")
    return value.strip()


def _range(settings, duration):
    start = number(settings.get("start", 0), 0, duration)
    end = number(settings.get("end", duration), start, duration)
    if end <= start:
        raise ValueError("A sound passage must finish after it starts.")
    return start, end


def audio_attachments(guidance):
    """Enumerate just the supported file fields for staging and portable backups."""
    g = _object(guidance)
    for key in ("part", "melody", "reference", "foley"):
        if key in g:
            item = _object(g[key])
            if "file" in item:
                yield item, "file"
            if key == "foley" and "picture" in item:
                yield item, "picture"
    if "speech" in g:
        for region in _entries(g["speech"], 32, "speech passages"):
            if "file" in region:
                yield region, "file"


def _meta(source, kind="audio"):
    from modiff.source_timeline import inspect_source_window

    return inspect_source_window(source, track=kind, span=0.01, bins=1)


def _bounded(rate, frames, channels):
    from modules.Audio.main import MAX_AUDIO_OPERATION_DURATION_SECONDS, MAX_AUDIO_OPERATION_SCALAR_SAMPLES

    if not (
        8000 <= rate <= 192000
        and 1 <= channels <= 8
        and 0 < frames <= rate * MAX_AUDIO_OPERATION_DURATION_SECONDS
        and frames * channels <= MAX_AUDIO_OPERATION_SCALAR_SAMPLES
    ):
        raise ValueError("Choose a shorter sound passage within the audio processor's sample limit.")


def _wave(source, settings, target):
    """Decode an exact passage through the existing restricted source codec."""
    from modiff.source_edits import _timed_output
    from modules.Audio.main import MAX_AUDIO_OPERATION_FILE_BYTES, _read_wav

    meta = _meta(source)
    start, end = _range(settings, meta["durationSeconds"])
    rate = meta["sampleRate"]
    _bounded(rate, round((end - start) * rate), len(meta["channelNames"]))
    _timed_output(source, {"kind": "audio", "start": start, "end": end}, target)
    if target.stat().st_size > MAX_AUDIO_OPERATION_FILE_BYTES:
        raise ValueError("The decoded guide exceeds the audio processor's sample limit.")
    result = _read_wav(target)
    samples = result["samples"].reshape(-1, result["channels"])
    _bounded(result["sample_rate"], len(samples), samples.shape[1])
    return result["sample_rate"], samples


def _write(path, rate, samples):
    from scipy.io import wavfile

    wavfile.write(path, rate, samples.astype("float32", copy=False))


def _notes(settings, meta, target):
    import numpy as np

    start, end = _range(settings, meta["durationSeconds"])
    rate = meta["sampleRate"]
    n = round(end * rate) - round(start * rate)
    _bounded(rate, n, 1)
    wave = np.zeros(n, dtype=np.float32)
    normalized = []
    for note in _entries(settings.get("notes"), 256, "melody notes"):
        check_source_edit()
        at, stop = _range(note, meta["durationSeconds"])
        pitch = note.get("pitch")
        if type(pitch) is not int or not 0 <= pitch <= 127 or at < start or stop > end:
            raise ValueError("Each MIDI pitch and note interval must fit inside the melody passage.")
        i, j = round(at * rate) - round(start * rate), round(stop * rate) - round(start * rate)
        if j <= i:
            raise ValueError("Each note must cover at least one sample.")
        t = np.arange(j - i, dtype=np.float32) / rate
        envelope = np.clip(np.minimum(t, (j - i - 1) / rate - t) / 0.008, 0, 1)
        wave[i:j] += 0.18 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t) * envelope
        normalized.append({"start": at - start, "end": stop - start, "pitch": pitch})
    peak = np.abs(wave).max()
    _write(target, rate, wave / max(1.0, peak))
    return normalized


def _detect_notes(source, settings, work):
    """Estimate sustained monophonic notes. Frame times refer to the original recording."""
    from math import gcd
    import numpy as np
    from scipy.signal import correlate, find_peaks, resample_poly

    meta = _meta(source)
    start, end = _range(settings, meta["durationSeconds"])
    if end - start > 30:
        raise ValueError("Choose up to 30 seconds of a single voice or instrument to detect notes.")
    rate, samples = _wave(source, settings, work / "melody-input.wav")
    divisor = gcd(rate, 12000)
    mono = resample_poly(samples.mean(axis=1), 12000 // divisor, rate // divisor)
    hop, length = 240, 960
    notes = []
    previous = None
    for i in range(0, max(1, len(mono) - length + 1), hop):
        check_source_edit()
        segment = mono[i : i + length].astype(np.float64)
        segment -= np.mean(segment)
        pitch = None
        if len(segment) == length and np.sqrt(np.mean(segment**2)) >= 0.006:
            ac = correlate(segment, segment, mode="full", method="fft")[length - 1 :]
            energy = np.r_[0, np.cumsum(segment**2)]
            lags = np.arange(9, 201)
            score = ac[lags] / np.sqrt(np.maximum(1e-24, energy[length - lags] * (energy[-1] - energy[lags])))
            candidates, _ = find_peaks(score, height=0.8)
            if len(candidates):
                strong = candidates[score[candidates] >= 0.98 * np.max(score[candidates])]
                lag = lags[strong[0]]
                pitch = int(np.rint(69 + 12 * np.log2((12000 / lag) / 440)))
        at = min(end, start + (i + length / 2) / 12000)
        if previous is not None and previous["pitch"] != pitch:
            if at - previous["start"] >= 0.08:
                notes.append({**previous, "end": at})
            previous = None
        if pitch is not None and previous is None:
            previous = {"start": start if i == 0 else at, "pitch": pitch}
    if previous is not None and end - previous["start"] >= 0.08:
        notes.append({**previous, "end": end})
    if not notes:
        raise ValueError("No sustained single notes were found. Try a clean hum, or enter the notes yourself.")
    if len(notes) > 256:
        raise ValueError("Use a shorter melody passage with up to 256 notes.")
    return notes


def _repair(source, passages, files, work, output):
    import numpy as np
    from scipy.signal import resample_poly
    from math import gcd

    rate, base = _wave(source, {}, output)
    duration = len(base) / rate
    previous_end = 0
    ordered = sorted(
        _entries(passages, 32, "speech passages"), key=lambda item: number(item.get("start"), 0, duration)
    )
    for i, edit in enumerate(ordered):
        check_source_edit()
        _text(edit.get("name"), 128, "passage name")
        start, end = _range(edit, duration)
        first, last = round(start * rate), round(end * rate)
        if first < previous_end or first >= last:
            raise ValueError("Speech repair passages must be non-overlapping and contain at least one sample.")
        previous_end = last
        mode = edit.get("mode")
        if mode == "silence":
            replacement = np.zeros_like(base[first:last])
        elif mode in {"take", "room"} and edit.get("file") in files:
            src = files[edit["file"]]
            available = _meta(src)["durationSeconds"]
            r, take = _wave(src, {"end": min(available, end - start)}, work / f"repair-{i}.wav")
            if r != rate:
                common = gcd(rate, r)
                take = resample_poly(take, rate // common, r // common, axis=0).astype(np.float32)
            if take.shape[1] == 1:
                take = np.broadcast_to(take, (len(take), base.shape[1]))
            elif take.shape[1] != base.shape[1]:
                raise ValueError("Use a mono replacement or match the original channel count.")
            replacement = np.zeros_like(base[first:last])
            if mode == "room":
                replacement[:] = take[np.arange(len(replacement)) % len(take)]
            else:
                n = min(len(replacement), len(take))
                replacement[:n] = take[:n]
        else:
            raise ValueError("Choose silence, import room tone, or supply a recorded speech take.")
        fade = min(round(number(edit.get("fadeMs", 8), 0, 250) * rate / 1000), len(replacement) // 2)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            replacement[:fade] = base[first : first + fade] * (1 - ramp) + replacement[:fade] * ramp
            replacement[-fade:] = base[last - fade : last] * ramp + replacement[-fade:] * (1 - ramp)
        base[first:last] = replacement
    _write(output, rate, base)


def render_audio_guidance(source, recipe, data_root, work, rendered, preserve):
    """Render only explicitly authored guides and preserve the exact external originals."""
    import copy
    import numpy as np
    from modiff.source_backup import BACKUP_LIMIT

    guidance = copy.deepcopy(_object(recipe["audioGuidance"]))
    if set(guidance) - {"part", "melody", "reference", "repaint", "speech", "foley"}:
        raise ValueError("Unknown audio guidance operation.")
    snapshots, files, manifest = [], {}, {}
    originals = {}
    attachment_bytes = 0
    for item, key in audio_attachments(guidance):
        ref = item[key]
        if not isinstance(ref, str) or not ref.startswith("@data/"):
            raise ValueError("Select a managed recording or picture clip.")
        if ref not in originals:
            original = resolve_data_path_identifier(ref, data_root)
            attachment_bytes += original.stat().st_size
            if attachment_bytes > BACKUP_LIMIT:
                raise ValueError("The audio guide attachments exceed the portable source byte limit.")
            staged, target = preserve(original, data_root, work)
            canonical = data_path_identifier(target, data_root)
            snapshots.append((staged, target))
            files[canonical] = staged
            originals[ref] = canonical
        item[key] = originals[ref]
    for key, role in (("part", "selected_sound"), ("melody", "melody_audio"), ("reference", "reference_audio")):
        if key not in guidance:
            continue
        check_source_edit()
        item = _object(guidance[key])
        track = files[item["file"]] if "file" in item else source
        out = rendered / (role + ".wav")
        if key == "reference" and item.get("role") not in {"cover", "timbre", "continuation"}:
            raise ValueError("Choose the intended music reference role.")
        if key == "melody" and item.get("mode") in {"notes", "detect"}:
            if item["mode"] == "detect":
                item["notes"] = _detect_notes(track, item, work)
                item["mode"] = "notes"
            manifest["melody_notes"] = _notes(item, _meta(track), out)
        else:
            if key == "melody" and item.get("mode", "audio") != "audio":
                raise ValueError("Choose melody audio or editable notes.")
            rate, samples = _wave(track, item, out)
            db = number(item.get("gainDb", 0), -96, 24)
            method = item.get("isolate", "recording") if key == "part" else "recording"
            if method in {"center", "sides"}:
                if samples.shape[1] != 2:
                    raise ValueError("Center and side separation requires a stereo recording.")
                mid = samples.mean(axis=1, keepdims=True)
                center = np.repeat(mid, 2, axis=1)
                sides = samples - center
                samples, rest = (center, sides) if method == "center" else (sides, center)
                _write(rendered / "remaining_sound.wav", rate, rest)
            elif method != "recording":
                raise ValueError("Choose the recording, stereo center, or stereo sides.")
            if db or method != "recording":
                _write(out, rate, np.clip(samples * 10 ** (db / 20), -1, 1))
    if "repaint" in guidance:
        duration = _meta(source)["durationSeconds"]
        spans = []
        for zone in _entries(guidance["repaint"], 32, "repaint ranges"):
            start, end = _range(zone, duration)
            spans.append(
                {
                    "name": _text(zone.get("name"), 128, "range name"),
                    "instruction": _text(zone.get("instruction"), 1000, "repaint instruction"),
                    "start": start,
                    "end": end,
                }
            )
        manifest["repaint_ranges"] = spans
    if "speech" in guidance:
        _repair(source, guidance["speech"], files, work, rendered / "edited_speech.wav")
    if "foley" in guidance:
        item = guidance["foley"]
        if not item.get("picture") or not item.get("file"):
            raise ValueError("Link a picture clip and select its sound take.")
        duration = _meta(files[item["picture"]], "video")["durationSeconds"]
        start, end = _range(item, duration)
        take = files[item["file"]]
        rate, samples = _wave(take, {"end": min(_meta(take)["durationSeconds"], end - start)}, work / "foley.wav")
        _bounded(rate, round(duration * rate), samples.shape[1])
        layer = np.zeros((round(duration * rate), samples.shape[1]), dtype=np.float32)
        first = round(start * rate)
        n = min(len(samples), round(end * rate) - first)
        if n <= 0:
            raise ValueError("The selected picture interval must cover at least one sound sample.")
        layer[first : first + n] = np.clip(samples[:n] * 10 ** (number(item.get("gainDb", 0), -96, 24) / 20), -1, 1)
        _write(rendered / "sound_layer.wav", rate, layer)
    _check_guide_size(rendered)
    return {**recipe, "audioGuidance": guidance}, snapshots, manifest


def _check_guide_size(directory):
    from modules.Audio.main import MAX_AUDIO_OPERATION_SCALAR_SAMPLES

    maximum_bytes = MAX_AUDIO_OPERATION_SCALAR_SAMPLES * 4 + 65536
    total = 0
    for name, (_, kind) in AUDIO_PORTS.items():
        path = directory / (name + ".wav")
        if kind == "audio" and path.is_file() and path.resolve() == path:
            total += path.stat().st_size
    if total > maximum_bytes:
        raise ValueError("Choose shorter audio guides to stay within the source reader's combined sample budget.")


def load_audio_guidance(path: Path, record: Mapping, *, load=False, interrupted=None):
    from modules.Audio.main import MAX_AUDIO_OPERATION_FILE_BYTES, _bounded_audio_object, _read_wav

    _check_guide_size(path.parent)
    result = {}
    manifest = record.get("audioGuides", {})
    for key, (_, kind) in AUDIO_PORTS.items():
        if kind == "collection":
            if key in manifest:
                result[key] = manifest[key] if load else True
            continue
        output = path.parent / (key + ".wav")
        if output.resolve() != output or not output.is_file():
            continue
        if output.stat().st_size > MAX_AUDIO_OPERATION_FILE_BYTES:
            raise ValueError("The authored audio guide exceeds the decoded-file limit.")
        if interrupted and interrupted():
            raise InterruptedError("Reading the authored audio guide was cancelled.")
        if load:
            value = _bounded_audio_object(_read_wav(output), label=AUDIO_PORTS[key][0])
            result[key] = {**value, "path": str(output)}
        else:
            result[key] = True
    return result
