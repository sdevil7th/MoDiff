from fractions import Fraction

import av
import numpy as np
import pytest
from PIL import Image

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_backup import restore_backup, write_backup
from modiff.source_edits import preview_image, revision_record, save_revision


def test_region_alpha_and_brightness_survive_backup_and_reopen(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    pixels = np.zeros((12, 20, 4), dtype=np.uint8)
    pixels[1:10, 3:16, 3] = 255
    pixels[3:5, 6:8, :3] = 255
    file = a / "mask.png"
    Image.fromarray(pixels).save(file)
    regions = [
        dict(id="subject", role="edit", maskSource="@data/mask.png", maskChannel="alpha"),
        dict(id="window", role="protect", maskSource="@data/mask.png", maskChannel="brightness"),
    ]
    settings = dict(version=1, kind="image", width=20, height=12, regions=regions)
    assert "mask" in preview_image(None, settings, a)["views"]
    record = save_revision(None, settings, a)
    assert record["recipe"]["regions"][0]["maskSource"] == record["recipe"]["regions"][1]["maskSource"]
    write_backup(resolve_data_path_identifier(record["file"], a), a, tmp_path / "source.zip")
    restored = resolve_data_path_identifier(restore_backup(tmp_path / "source.zip", b, accepted_kinds={"image"}), b)
    reopened = save_revision(None, revision_record(restored, b)["recipe"], b)
    with Image.open(resolve_data_path_identifier(reopened["outputs"]["mask"], b)) as mask:
        np.testing.assert_array_equal(np.asarray(mask), pixels[:, :, 3] - pixels[:, :, 0])
    with pytest.raises(ValueError, match="dimensions"):
        save_revision(None, {**settings, "width": 8}, a)
    Image.new("RGB", (20, 12)).save(file)
    with pytest.raises(ValueError, match="no alpha"):
        save_revision(None, settings, a)


def make_clip(file, rate):
    with av.open(str(file), "w") as writer:
        stream = writer.add_stream("ffv1", rate=rate)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "gray"
        for i in range(10):
            frame = np.zeros((32, 64), dtype=np.uint8)
            frame[8:16, 3 * i : 3 * i + 8] = 255
            video = av.VideoFrame.from_ndarray(frame, format="gray")
            video.time_base = Fraction(1, rate)
            video.pts = i
            for packet in stream.encode(video):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)


def test_mask_clip_matches_trimmed_source_frames_and_rejects_wrong_time_grid(tmp_path):
    clip, mask = tmp_path / "source.mkv", tmp_path / "stencil.mkv"
    make_clip(clip, 10)
    make_clip(mask, 10)
    recipe = dict(
        kind="video",
        version=1,
        start=0.2,
        end=0.8,
        videoRegions=[dict(id="vehicle", role="edit", maskSource="@data/stencil.mkv")],
    )
    saved = save_revision(clip, recipe, tmp_path)
    with av.open(str(resolve_data_path_identifier(saved["outputs"]["mask"], tmp_path))) as reader:
        frames = [f.to_ndarray(format="gray") for f in reader.decode(video=0)]
    assert len(frames) == 6
    for i, frame in enumerate(frames, start=2):
        assert frame[9, 3 * i + 2] > 250 and frame[9, 3 * i - 1] < 5
    with pytest.raises(ValueError, match="no alpha"):
        save_revision(clip, {**recipe, "videoRegions": [{**recipe["videoRegions"][0], "maskChannel": "alpha"}]}, tmp_path)
    make_clip(mask, 20)
    with pytest.raises(ValueError, match="frame times"):
        save_revision(clip, recipe, tmp_path)
