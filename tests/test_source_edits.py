import subprocess

import numpy as np
import pytest
from PIL import Image

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_edits import revision_record, save_revision
from modiff.source_image_edit import render_image


def box(layer, start, end, **kw):
    return dict(layer=layer, tool="rectangle", points=[start, end], **kw)


def test_delete_crossfades_only_the_join_in_stereo(tmp_path, monkeypatch):
    from scipy.io import wavfile
    from modiff.config import CONFIG
    from modiff.source_edits import timed_edit_outputs

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    rate = 8000
    left = np.r_[np.full(2000, 0.5), np.zeros(2000), np.full(4000, -0.5)].astype("float32")
    src = tmp_path / "seams.wav"
    wavfile.write(src, rate, np.column_stack((left, -left)))
    recipe = dict(
        version=1, kind="audio", operation="delete", start=0.25, end=0.5, crossfadeMs=50,
        cues=[dict(name="Left", time=0.20), dict(name="Removed", time=0.30),
              dict(name="Right", time=0.50), dict(name="Beat", time=0.75)],
    )
    record = save_revision(src, recipe, tmp_path)
    hz, audio = wavfile.read(resolve_data_path_identifier(record["file"], tmp_path))
    assert (hz, audio.shape) == (rate, (5600, 2))
    np.testing.assert_array_equal(audio[:1600, 0], 0.5)
    np.testing.assert_array_equal(audio[2000:, 0], -0.5)
    np.testing.assert_array_equal(audio[:, 0], -audio[:, 1])
    assert np.all(np.diff(audio[1600:2000, 0]) < 0)
    assert abs(audio[1800, 0]) < 0.01
    cues = timed_edit_outputs(record["file"])["timing_cues"]
    assert [cue["name"] for cue in cues] == ["Left", "Right", "Beat"]
    assert [cue["time"] for cue in cues] == pytest.approx([0.20, 0.20, 0.45])
    rounded = save_revision(src, {**recipe, "crossfadeMs": 50.08}, tmp_path)
    assert timed_edit_outputs(rounded["file"])["timing_cues"][-1]["time"] == pytest.approx(0.5 - 401 / rate)
    head = save_revision(src, {**recipe, "start": 0}, tmp_path)
    assert [p["time"] for p in timed_edit_outputs(head["file"])["timing_cues"]] == pytest.approx([0, 0.25])
    with pytest.raises(ValueError, match="both sides"):
        save_revision(src, {**recipe, "crossfadeMs": 300}, tmp_path)


def test_box_and_correction_points_select_rounded_object_without_box_corners(tmp_path):
    from PIL import ImageDraw

    original = tmp_path / "object.png"
    scene = Image.new("RGB", (120, 80), "navy")
    draw = ImageDraw.Draw(scene)
    draw.ellipse((25, 15, 75, 65), fill="orange")
    draw.ellipse((76, 34, 91, 50), fill="orange")
    scene.save(original)
    region = dict(
        id="fruit",
        role="edit",
        objectBox=[[0.12, 0.08], [0.85, 0.92]],
        objectMarks=[dict(point=[0.42, 0.5], role="include"), dict(point=[0.70, 0.52], role="exclude")],
    )
    recipe = dict(version=1, kind="image", regions=[region])
    result = render_image(original, recipe)
    assert result["mask"].getpixel((48, 38)) == 255
    assert result["mask"].getpixel((83, 42)) == 0
    assert result["mask"].getpixel((22, 12)) == 0
    assert result["image"].convert("RGB").tobytes() == scene.tobytes()
    recipe["strokes"] = [box("fruit", [0.36, 0.4], [0.44, 0.55], subtract=True)]
    assert render_image(original, recipe)["mask"].getpixel((48, 38)) == 0


def test_portrait_mask_protection_and_saved_graph_reader(tmp_path, monkeypatch):
    from modiff.config import CONFIG
    from modules.Image.main import Load
    from modules.MediaSource.main import ReadLocalMedia

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    source = tmp_path / "original.png"
    Image.new("RGB", (19, 41), "red").save(source)
    recipe = dict(
        version=1,
        kind="image",
        regions=[dict(id="sign", role="edit"), dict(id="face", role="protect")],
        guide="outline",
        clearSelection=True,
        strokes=[
            box("sign", [0, 0], [0.8, 1]),
            box("face", [0.1, 0.1], [0.3, 0.4]),
            box("guide", [0.3, 0.1], [0.6, 0.6], color="#ffffff"),
        ],
    )
    revision = save_revision(source, recipe, tmp_path)
    file = resolve_data_path_identifier(revision["file"], tmp_path)
    assert revision_record(file, tmp_path) == revision
    with Image.open(source) as before:
        assert np.array_equal(before, Image.open(file).convert("RGB"))
    for node in [Load("edited-image"), ReadLocalMedia("edited-media")]:
        out = node(file=[revision["file"]])
        assert out["image"].size == out["edit_mask"].size == out["structure_guide"].size == (19, 41)
        assert out["edit_mask"].getpixel((3, 12)) == 0
        assert out["edit_mask"].getpixel((10, 30)) == 255
        assert out["structure_guide"].getpixel((9, 8))[0] == 255
    for node in [Load("ordinary-image"), ReadLocalMedia("ordinary-media")]:
        out = node(file=[str(source)])
        assert out["image"].size == (19, 41)
        assert out["edit_mask"] is None and out["structure_guide"] is None
    # Reopening must use preserved pixels even if the imported file changes.
    Image.new("RGB", (19, 41), "blue").save(source)
    original = resolve_data_path_identifier(revision["source"], tmp_path)
    next_rev = save_revision(original, {**recipe, "invertImage": True}, tmp_path)
    assert next_rev["file"] != revision["file"]
    assert Image.open(file).getpixel((0, 0)) == (255, 0, 0, 255)


def test_draw_blank_and_erase_only_the_paint():
    result = render_image(
        None,
        dict(
            width=31,
            height=9,
            background="transparent",
            strokes=[
                box("paint", [0, 0], [1, 1], color="#33aa55"),
                dict(tool="erase", layer="paint", width=3, points=[[0, 0], [1, 1]]),
            ],
        ),
    )
    assert result["image"].getpixel((0, 0))[3] == 0
    assert result["image"].getpixel((30, 0)) == (51, 170, 85, 255)


def test_outpaint_offsets_source_mask_and_guide_together():
    recipe = dict(
        width=9,
        height=7,
        expand=dict(left=3, bottom=2),
        guide="sketch",
        regions=[dict(id="keep", role="protect")],
        strokes=[box("paint", [0, 0], [0.5, 0.5], color="#445566")],
    )
    out = render_image(None, recipe, include_edit_canvas=True)
    assert out["canvas_image"].size == (9, 7)
    assert all(out[k].size == (12, 9) for k in ("image", "guide", "mask"))
    assert out["image"].getpixel((3, 0)) == out["guide"].getpixel((3, 0)) == (68, 85, 102, 255)
    assert out["mask"].getpixel((2, 0)) == out["mask"].getpixel((11, 8)) == 255
    assert out["mask"].getpixel((3, 0)) == 0


@pytest.mark.parametrize("mode,factor", [("gain", 0.5), ("fade_in", 0.25), ("fade_out", 0.75)])
def test_named_range_level_and_fades_preserve_outside_samples(tmp_path, mode, factor):
    from scipy.io import wavfile

    source = tmp_path / "input.wav"
    wavfile.write(source, 8000, np.full(8000, 0.5, dtype=np.float32))
    recipe = dict(
        version=1,
        kind="audio",
        operation=mode,
        gain=-6.020599913279624,
        start=0.25,
        end=0.75,
        ranges=[dict(name="verse", start=0.25, end=0.75)],
    )
    record = save_revision(source, recipe, tmp_path)
    _, samples = wavfile.read(resolve_data_path_identifier(record["file"], tmp_path))
    assert len(samples) == 8000
    assert samples[3000] == pytest.approx(0.5 * factor)
    np.testing.assert_array_equal(samples[:2000], 0.5)
    np.testing.assert_array_equal(samples[6000:], 0.5)
    with pytest.raises(ValueError, match="range"):
        save_revision(source, {**recipe, "ranges": [dict(name="invalid", start=0.5, end=0.5)]}, tmp_path)


@pytest.mark.parametrize("operation, length", [("silence", 8000), ("delete", 6000), ("trim", 2000)])
def test_pcm_boundaries_survive_edits(tmp_path, operation, length):
    from scipy.io import wavfile

    source = tmp_path / "source.wav"
    samples = np.arange(8000, dtype=np.int16) + 101
    wavfile.write(source, 8000, np.column_stack((samples, -samples)))
    rev = save_revision(
        source,
        dict(version=1, kind="audio", operation=operation, start=0.25, end=0.5, cues=[dict(name="entry", time=0.3)]),
        tmp_path,
    )
    output = resolve_data_path_identifier(rev["file"], tmp_path)
    rate, actual = wavfile.read(output)
    assert (rate, actual.shape) == (8000, (length, 2))
    expected = (
        samples
        if operation == "silence"
        else np.r_[samples[:2000], samples[4000:]]
        if operation == "delete"
        else samples[2000:4000]
    )
    if operation == "silence":
        expected = samples.copy()
        expected[2000:4000] = 0
    np.testing.assert_allclose(actual[:, 0], expected / 32768, atol=1e-6)
    np.testing.assert_allclose(actual[:, 1], -expected / 32768, atol=1e-6)
    assert revision_record(output, tmp_path)["recipe"]["cues"][0]["time"] == 0.3


@pytest.mark.parametrize("linked", [False, True])
def test_trim_preserves_picture_and_linked_sound(tmp_path, linked):
    import av
    from imageio_ffmpeg import get_ffmpeg_exe

    src = tmp_path / "test.mp4"
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x24:rate=12:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )
    rev = save_revision(src, dict(kind="video", version=1, start=0.5, end=1.5, linkedAudio=linked), tmp_path)
    with av.open(str(resolve_data_path_identifier(rev["file"], tmp_path))) as output:
        assert bool(output.streams.audio) == linked
        assert len(list(output.decode(video=0))) == 12
        assert output.duration / av.time_base == pytest.approx(1, abs=0.02)


def test_invalid_revision_never_publishes_a_partial_file(tmp_path):
    with pytest.raises(ValueError):
        save_revision(None, dict(version=1, kind="image", width=1e7), tmp_path)
    assert not list((tmp_path / "source-edits").iterdir())


@pytest.mark.parametrize("fit", ["contain", "cover"])
def test_video_crop_rotation_and_fit_move_all_guides_with_picture(tmp_path, fit):
    import av
    from imageio_ffmpeg import get_ffmpeg_exe

    src = tmp_path / "marker.mp4"
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=80x60:rate=8:duration=1,drawbox=x=28:y=18:w=14:h=18:color=white:t=fill",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=640:duration=1",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )
    framing = dict(left=10, right=20, top=10, rotation=90, width=64, height=80, fit=fit)
    vertices = [28 / 79, 18 / 59, 41 / 79, 18 / 59, 41 / 79, 35 / 59, 28 / 79, 35 / 59]
    recipe = dict(
        kind="video",
        version=1,
        framing=framing,
        anchors=True,
        videoOutline=True,
        videoRegions=[dict(role="edit", keys=[dict(time=0, contour=vertices)])],
    )
    rec = save_revision(src, recipe, tmp_path)
    file = resolve_data_path_identifier(rec["file"], tmp_path)
    with av.open(str(file)) as movie:
        assert movie.streams.audio and len(list(movie.decode(video=0))) == 8
    with av.open(str(file.parent / "mask.mkv")) as masks:
        mask = np.array(next(masks.decode(video=0)).to_image().convert("L")) > 127
    for key in ("first.png", "last.png"):
        with Image.open(file.parent / key) as im:
            assert im.size == (64, 80)
            white = np.array(im.convert("L")) > 127
            assert np.sum(mask & white) / np.sum(mask | white) > 0.85
    with av.open(str(file.parent / "guide.mkv")) as guides:
        guide = np.array(next(guides.decode(video=0)).to_image().convert("L"))
        assert guide.shape == mask.shape and (guide[mask] > 100).any()


def test_video_freehand_masks_ignore_box_corners_and_support_soft_edges():
    from modiff.source_image_edit import mask_edge
    from modiff.source_video_edit import _keys, _region_seed, region_at

    initial = [0.1, 0.1, 0.7, 0.1, 0.1, 0.7]
    later = [0.3, 0.3, 0.9, 0.3, 0.3, 0.9]
    keys = _keys(dict(keys=[dict(time=0, contour=initial), dict(time=1, contour=later)]))
    shape = region_at(keys, 0.5, True)
    seed = _region_seed((101, 101), shape, None)
    assert seed.getpixel((70, 70)) == 0 and seed.getpixel((25, 25)) == 255
    soft = mask_edge(seed, dict(grow=2, feather=2))
    assert 0 < soft.getpixel((19, 38)) < 255
    with pytest.raises(ValueError, match="3 to 256"):
        _keys(dict(keys=[dict(time=0, contour=[0, 0])]))


def test_clip_framing_rejects_invalid_crop_and_excessive_scale():
    from modiff.source_framing import clip_framing

    for setting in (
        dict(left=70, right=40),
        dict(width=20000),
        dict(rotation=3),
        dict(fit="none"),
        dict(width=8192, height=8192),
        dict(left=98, width=4000, height=2, fit="cover"),
    ):
        with pytest.raises(ValueError):
            clip_framing(setting, (120, 96))


def test_still_sequence_uses_authored_frame_counts_and_retains_each_original(tmp_path):
    import av

    Image.new("RGB", (20, 12), "red").save(tmp_path / "red.png")
    Image.new("RGB", (10, 12), "blue").save(tmp_path / "blue.png")
    recipe = dict(
        version=1,
        kind="video",
        fps=10,
        stills=[dict(file="@data/red.png", frames=2), dict(file="@data/blue.png", frames=3)],
    )
    record = save_revision(None, recipe, tmp_path)
    file = resolve_data_path_identifier(record["file"], tmp_path)
    with av.open(file) as movie:
        assert not movie.streams.audio
        frames = [f.to_image() for f in movie.decode(video=0)]
    assert len(frames) == 5
    assert frames[1].getpixel((10, 6))[0] > 220 and frames[2].getpixel((10, 6))[2] > 220
    assert max(frames[-1].getpixel((0, 5))) < 30
    assert all(s["file"].startswith("@data/source-originals/") for s in record["recipe"]["stills"])
    refreshed = save_revision(None, {**record["recipe"], "anchors": True}, tmp_path)
    assert set(refreshed["outputs"]) == {"first", "last"}


def test_sound_layer_limiter_preserves_samples_outside_its_cue(tmp_path):
    from scipy.io import wavfile

    main = tmp_path / "bed.wav"
    layer = tmp_path / "effect.wav"
    wavfile.write(main, 8000, np.full(8000, 0.75, dtype=np.float32))
    wavfile.write(layer, 8000, np.full(800, 0.75, dtype=np.float32))
    recipe = dict(
        kind="audio",
        version=1,
        start=0,
        end=1,
        soundLayers=[dict(name="pass", file="@data/effect.wav", offset=0.25, level=0)],
    )
    revision = save_revision(main, recipe, tmp_path)
    _, out = wavfile.read(resolve_data_path_identifier(revision["file"], tmp_path))
    np.testing.assert_array_equal(out[:2000], 0.75)
    np.testing.assert_array_equal(out[2800:], 0.75)
    np.testing.assert_array_equal(out[2000:2800], 1)
    assert revision["levels"][0]["gain"] == pytest.approx(1 / 3)


def test_add_faded_stereo_layer_to_silent_video_without_changing_picture(tmp_path):
    import av
    from scipy.io import wavfile
    from imageio_ffmpeg import get_ffmpeg_exe

    clip = tmp_path / "silent.mp4"
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:size=64x48:rate=10:duration=1",
            "-c:v",
            "libx264",
            str(clip),
        ],
        check=True,
    )
    samples = np.zeros((24000, 2), dtype=np.float32)
    samples[:, 0] = 0.6 * np.sin(2 * np.pi * 440 * np.arange(len(samples)) / 48000)
    wavfile.write(tmp_path / "cue.wav", 48000, samples)
    revision = save_revision(
        clip,
        {
            "kind": "video",
            "version": 1,
            "soundLayers": [{"file": "@data/cue.wav", "offset": 0.25, "fadeIn": 0.12, "fadeOut": 0.12}],
        },
        tmp_path,
    )
    final = resolve_data_path_identifier(revision["file"], tmp_path)
    with av.open(str(final)) as movie:
        assert len(list(movie.decode(video=0))) == 10
    with av.open(str(final)) as movie:
        pcm = np.concatenate([f.to_ndarray() for f in movie.decode(audio=0)], axis=1)
    assert abs(pcm[0, 4000:8000]).max() < 0.001
    assert abs(pcm[0, 12000:12400]).max() < 0.12
    assert abs(pcm[0, 20000:21000]).max() > 0.45
    assert abs(pcm[0, 35600:36000]).max() < 0.12
    assert abs(pcm[1]).max() < 0.01
    assert abs(pcm[0, 41000:44000]).max() < 0.001


def test_follow_motion_tracks_stops_at_cut_and_reacquires_at_manual_anchor(tmp_path):
    import av
    import numpy as np
    from modiff.source_video_edit import render_video_guides

    clip = tmp_path / "movement.mkv"
    rng = np.random.default_rng(701)
    patch = rng.integers(30, 190, (18, 18), dtype=np.uint8)
    with av.open(str(clip), "w") as movie:
        stream = movie.add_stream("ffv1", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "gray"
        for i in range(7):
            pixels = np.full((48, 64), 14 if i < 4 else 245, dtype=np.uint8)
            if i < 4:
                left = 6 + 2 * i
                pixels[12:30, left : left + 18] = patch
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="gray")):
                movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
    key = {"time": 0, "rect": [8 / 63, 14 / 47, 19 / 63, 25 / 47]}
    fix = {"time": 0.6, "rect": [0.7, 0.7, 0.9, 0.9]}
    review = render_video_guides(
        clip,
        {
            "videoRegions": [
                {"name": "Box", "role": "edit", "keys": [key, fix], "followMotion": True},
            ]
        },
    )
    with av.open(str(tmp_path / "mask.mkv")) as movie:
        masks = [np.asarray(frame.to_image().convert("L")) for frame in movie.decode(video=0)]
    centers = [np.nonzero(mask)[1].mean() for mask in masks[:4]]
    np.testing.assert_allclose(centers, [13.5, 15.5, 17.5, 19.5], atol=1)
    assert not masks[4].any() and not masks[5].any()
    assert masks[6][37, 50] == 255
    assert review == [dict(name="Box", time=0.4, sourceTime=0.4, reason="Shot change")]


def test_clip_regions_include_an_explicit_absence_and_independent_anchors(tmp_path, monkeypatch):
    import av
    from imageio_ffmpeg import get_ffmpeg_exe
    from modiff.config import CONFIG
    from modiff.source_edits import timed_edit_outputs

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    src = tmp_path / "clip.mp4"
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x24:rate=12:duration=1",
            "-c:v",
            "libx264",
            str(src),
        ],
        check=True,
    )
    recipe = dict(
        kind="video",
        version=1,
        start=0,
        end=1,
        anchors=True,
        videoOutline=True,
        videoRegions=[
            dict(
                id="wheel",
                role="edit",
                keys=[
                    dict(time=0, rect=[0, 0, 0.5, 0.5]),
                    dict(time=0.5, rect=None),
                    dict(time=0.75, rect=[0.5, 0.5, 1, 1]),
                ],
            )
        ],
        cues=[dict(name="return", time=0.75)],
    )
    revision = save_revision(src, recipe, tmp_path)
    out = timed_edit_outputs(revision["file"], load=True)
    assert out["timing_cues"] == [dict(name="return", time=0.75, sourceTime=0.75)]
    assert len(out["mask_video"]) == len(out["guide_video"]) == 12
    assert out["first_frame"].size == out["last_frame"].size == (32, 24)
    assert out["mask_video"][5].getpixel((2, 2))[0] == 255
    assert out["mask_video"][6].getbbox() is None
    assert out["mask_video"][9].getpixel((30, 22))[0] == 255
    with av.open(str(resolve_data_path_identifier(revision["file"], tmp_path))) as clip:
        assert len(list(clip.decode(video=0))) == 12
