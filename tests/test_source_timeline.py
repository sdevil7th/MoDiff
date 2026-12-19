"""Time and level evidence used by source editors. Fixtures require no model or GPU."""

from fractions import Fraction
import wave

import av
import numpy as np
import pytest

from modiff.source_timeline import inspect_source_window


def stereo_impulses(path):
    signal = np.zeros((8000, 2), dtype="<i2")
    signal[4000, 0] = 16384
    signal[5999, 1] = -8192
    signal[6000, 0] = 32767
    with wave.open(str(path), "wb") as output:
        output.setparams((2, 2, 8000, 0, "NONE", ""))
        output.writeframes(signal.tobytes())


def test_audio_duration_accepts_the_last_sample_boundary_for_trimming(tmp_path):
    from modiff.source_edits import save_revision
    from modiff.path_identifiers import resolve_data_path_identifier
    from scipy.io import wavfile

    rate, frames = 22050, 148245
    src = tmp_path / "spoken.wav"
    wavfile.write(src, rate, np.ones(frames, dtype=np.int16))
    duration = frames / rate
    assert inspect_source_window(src, track="audio", span=0.01, bins=1)["durationSeconds"] == duration
    cut = 82666
    revision = save_revision(src, {"version": 1, "kind": "audio", "start": cut / rate, "end": duration}, tmp_path)
    got_rate, samples = wavfile.read(resolve_data_path_identifier(revision["file"], tmp_path))
    assert (got_rate, len(samples)) == (rate, frames - cut)


def test_waveform_keeps_channels_and_an_exclusive_end(tmp_path):
    src = tmp_path / "source.wav"
    stereo_impulses(src)
    record = inspect_source_window(src, track="audio", start=0.5, span=0.25, bins=2)
    assert record["durationSeconds"] == pytest.approx(1)
    assert record["sampleRate"] == 8000
    assert record["channelNames"] == ["FL", "FR"] or len(record["channelNames"]) == 2
    assert record["peaks"] == [[[0.0, 0.5], [0.0, 0.0]], [[0.0, 0.0], [-0.25, 0.0]]]
    assert record["startSeconds"] == 0.5
    assert record["endSeconds"] == 0.75


def test_spectrogram_resolves_known_frequency_on_the_labelled_channel(tmp_path):
    from PIL import Image
    from base64 import b64decode
    from io import BytesIO

    src = tmp_path / "two-tones.wav"
    t = np.arange(8000) / 8000
    signals = np.column_stack([np.sin(2 * np.pi * 1000 * t), np.sin(2 * np.pi * 250 * t)])
    with wave.open(str(src), "wb") as file:
        file.setparams((2, 2, 8000, 0, "NONE", ""))
        file.writeframes((signals * 16000).astype("<i2").tobytes())
    info = inspect_source_window(src, track="audio", span=0.5, bins=32, details=True)
    img = np.array(Image.open(BytesIO(b64decode(info["spectrogram"].split(",")[1]))))
    assert img.shape == (257, 32)
    assert 256 - np.argmax(img[:, 16]) == 64


def test_boundary_snapping_uses_channel_one_samples_and_handles_silence(tmp_path):
    src = tmp_path / "boundaries.wav"
    rate = 48000
    signal = np.zeros((rate, 2), dtype="<i2")
    signal[:, 1] = (20000 * np.sin(np.arange(rate) * 0.1)).astype("<i2")
    signal[rate // 2 :, 0] = (16000 * np.sin(np.arange(rate // 2) * 2 * np.pi * 100 / rate)).astype("<i2")
    with wave.open(str(src), "wb") as out:
        out.setparams((2, 2, rate, 0, "NONE", ""))
        out.writeframes(signal.tobytes())

    def snap(mode, start, target):
        return inspect_source_window(src, track="audio", start=start, span=0.08, bins=1, snap=mode, target=target)[
            "snapTime"
        ]

    assert snap("zero", 0.51, 0.531) == pytest.approx(0.53, abs=1 / rate)
    assert snap("attack", 0.46, 0.508) == pytest.approx(0.5, abs=0.004)
    assert snap("zero", 0.01, 0.02) is None
    assert snap("attack", 0.01, 0.02) is None
    with pytest.raises(ValueError, match="quarter-second"):
        inspect_source_window(src, track="audio", span=30, snap="zero", target=1)


def test_video_uses_actual_presentation_timestamps(tmp_path):
    src = tmp_path / "variable.mkv"
    tb = Fraction(1, 1000)
    with av.open(str(src), "w") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height, stream.pix_fmt = 24, 16, "yuv420p"
        stream.time_base = stream.codec_context.time_base = tb
        for pts in (0, 40, 105, 145, 250):
            frame = av.VideoFrame.from_ndarray(np.full((16, 24, 3), pts, dtype="uint8"), format="rgb24")
            frame.time_base, frame.pts = tb, pts
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    record = inspect_source_window(src, track="video", start=0.05, span=0.17, bins=8)
    assert record["frameTimes"] == pytest.approx([0.105, 0.145])
    assert record["frameAtStart"] == pytest.approx(0.04)
    assert record["hasAudio"] is False
    assert (record["width"], record["height"]) == (24, 16)
    film = inspect_source_window(src, track="video", start=0.05, span=0.17, bins=8, details=True)["filmstrip"]
    assert [f["time"] for f in film] == pytest.approx([0.105, 0.145])
    assert all(f["image"].startswith("data:image/jpeg;base64,") for f in film)


@pytest.mark.parametrize(
    "options",
    [
        {"track": "other"},
        {"span": float("nan")},
        {"start": float("inf")},
        {"start": -1},
        {"span": 0},
        {"span": 3600},
        {"bins": 100_000},
    ],
)
def test_invalid_windows_fail_before_opening_media(tmp_path, options):
    with pytest.raises(ValueError):
        inspect_source_window(tmp_path / "missing.wav", **{"track": "audio", **options})


def test_audio_only_selection_cannot_supply_video(tmp_path):
    src = tmp_path / "source.wav"
    stereo_impulses(src)
    with pytest.raises(ValueError, match="video"):
        inspect_source_window(src, track="video")
