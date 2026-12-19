"""Place source-editor sound cues through MoDiff's existing bounded mixer."""

from modiff.path_identifiers import data_path_identifier, resolve_data_path_identifier
from modiff.source_edit_worker import check_source_edit, run_source_codec
from modiff.source_image_edit import number


def mix_layers(primary, recipe, data_root, work, preserve):
    import numpy as np
    from imageio_ffmpeg import get_ffmpeg_exe
    from scipy.io import wavfile
    from modules.Audio.main import MixLayer, _apply_half_cosine_fades, _read_wav, MAX_AUDIO_OPERATION_SCALAR_SAMPLES
    from modiff.source_edits import _timed_output
    from modiff.source_timeline import inspect_source_window

    layers = recipe.get("soundLayers", [])
    if not isinstance(layers, list) or len(layers) > 8:
        raise ValueError("A source supports up to eight sound layers.")
    if not layers:
        return recipe, [], []
    video = recipe["kind"] == "video"
    info = inspect_source_window(primary, track=recipe["kind"], span=0.01, bins=1)
    audio_path = work / "bed.wav" if video else primary
    if info["hasAudio"]:
        base_info = inspect_source_window(primary, track="audio", span=0.01, bins=1) if video else info
        if (
            base_info["durationSeconds"] * base_info["sampleRate"] * len(base_info["channelNames"])
            > MAX_AUDIO_OPERATION_SCALAR_SAMPLES
        ):
            raise ValueError("Select a shorter range to mix layers.")
        if video:
            _timed_output(primary, {"kind": "audio"}, audio_path)
    else:
        frames = round(info["durationSeconds"] * 48000)
        if not 0 < frames * 2 <= MAX_AUDIO_OPERATION_SCALAR_SAMPLES:
            raise ValueError("Select a shorter clip to add a soundtrack.")
        wavfile.write(audio_path, 48000, np.zeros((frames, 2), dtype=np.float32))
    audio = _read_wav(audio_path)
    snapshots, saved, levels = [], [], []
    solo = any(isinstance(layer, dict) and layer.get("solo") for layer in layers)
    if solo:
        audio["samples"] = audio["samples"] * 0
    for i, layer in enumerate(layers):
        check_source_edit()
        if not isinstance(layer, dict) or not isinstance(layer.get("file"), str):
            raise ValueError("Select a managed recording for each layer.")
        offset = number(layer.get("offset", 0), 0, audio["duration_seconds"])
        level = number(layer.get("level", 0), -96, 24)
        snap, target = preserve(resolve_data_path_identifier(layer["file"], data_root), data_root, work)
        snap_info = inspect_source_window(snap, track="audio", span=0.01, bins=1)
        snapshots.append((snap, target))
        saved.append({**layer, "file": data_path_identifier(target, data_root)})
        if layer.get("mute") or (solo and not layer.get("solo")):
            continue
        if offset >= audio["duration_seconds"]:
            raise ValueError("Place the layer before the end of the edit.")
        take = min(snap_info["durationSeconds"], audio["duration_seconds"] - offset)
        if take * snap_info["sampleRate"] * len(snap_info["channelNames"]) > MAX_AUDIO_OPERATION_SCALAR_SAMPLES:
            raise ValueError("This layer exceeds the mixer sample limit.")
        layer_wav = work / f"layer-{i}.wav"
        _timed_output(snap, {"kind": "audio", "end": take}, layer_wav)
        sound = _read_wav(layer_wav)
        fade_in = number(layer.get("fadeIn", 0), 0, 7200)
        fade_out = number(layer.get("fadeOut", 0), 0, 7200)
        if fade_in or fade_out:
            frames = sound["samples"].reshape(-1, sound["channels"])
            sound["samples"] = _apply_half_cosine_fades(
                frames, sound["sample_rate"], fade_in, fade_out, 0, len(frames)
            ).reshape(sound["samples"].shape)
        audio = MixLayer().execute(
            main=audio, layer=sound, level_db=level, start_seconds=offset, peak_policy="layer_only"
        )["output"]
        levels.append(
            {
                "name": str(layer.get("name", "Sound layer"))[:128],
                "gain": audio["applied_layer_gain"],
                "audibleSeconds": take,
                "truncated": take < snap_info["durationSeconds"],
            }
        )
    wavfile.write(audio_path, audio["sample_rate"], audio["samples"].astype("float32"))
    if video:
        muxed = work / "mixed.mp4"
        result = run_source_codec(
            [
                get_ffmpeg_exe(),
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(primary),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(muxed),
            ],
            timeout=180,
        )
        if result:
            raise ValueError("Could not attach the edited soundtrack to this clip.")
        muxed.replace(primary)
    return {**recipe, "soundLayers": saved}, snapshots, levels
