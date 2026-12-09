from fractions import Fraction
import json
import sys
from types import SimpleNamespace

import av
import numpy as np
import pytest

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_edits import save_revision, timed_edit_outputs
from modiff.source_backup import restore_backup, write_backup


def clip(path, times=(0, 100, 300, 500, 700, 900), color=0):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width, stream.height = 96, 64
        stream.pix_fmt = "yuv420p"
        stream.codec_context.max_b_frames = 0
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, t in enumerate(times):
            rgb = np.zeros((64, 96, 3), dtype=np.uint8)
            rgb[:, :, color] = 30 + i * 20
            rgb[20:40, 20 + i : 40 + i, :] = 220
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = t, Fraction(1, 1000)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def test_vfr_ordered_references_and_performance_through_both_readers_and_backup(tmp_path, monkeypatch):
    from modules.Video.main import Load
    from modules.MediaSource.main import ReadLocalMedia
    from modiff.config import CONFIG
    from modules.DiffusersVideo.ltx25_full import temporal_reference_positions

    work = tmp_path / "data"
    work.mkdir()
    monkeypatch.setitem(CONFIG.paths, "data", str(work))
    picture = clip(work / "picture.mp4")
    clip(work / "body.mp4", color=1)
    clip(work / "close-up.mp4", color=2)
    record = save_revision(
        picture,
        dict(
            version=1,
            kind="video",
            start=0.1,
            end=0.98,
            videoReferenceTimes=[0.11, 0.53, 0.87],
            performanceClips={"pose": "@data/body.mp4", "face": "@data/close-up.mp4"},
        ),
        work,
    )
    assert [s["time"] for s in record["referenceSamples"]] == pytest.approx([0, 0.4, 0.8], abs=0.002)
    for node in (Load("ordered-video-source"), ReadLocalMedia("ordered-local-reader")):
        values = node(file=[record["file"]])
        assert len(values["reference_frames"]) == 3
        assert values["reference_times"] == pytest.approx([0, 0.4, 0.8], abs=0.002)
        assert temporal_reference_positions(values["reference_times"], 24, 121, 8) == [0, 1, 2]
        assert len(values["pose_video"]) == len(values["face_video"]) == len(values["video"]) == 5
        assert np.asarray(values["pose_video"][1])[0, 0, 1] > np.asarray(values["face_video"][1])[0, 0, 1]
        assert values["shot_plan"] is None and values["mask_video"] is None
    for node in (Load("plain-video-source"), ReadLocalMedia("plain-local-reader")):
        values = node(file=[str(picture)])
        assert values["reference_frames"] is None and values["reference_times"] is None
        assert values["pose_video"] is None and values["face_video"] is None
    archive = tmp_path / "video.zip"
    write_backup(resolve_data_path_identifier(record["file"], work), work, archive)
    target = tmp_path / "copy"
    target.mkdir()
    assert restore_backup(archive, target, accepted_kinds={"video"}) == record["file"]
    for identifier in record["outputs"].values():
        assert (
            resolve_data_path_identifier(identifier, work).read_bytes()
            == resolve_data_path_identifier(identifier, target).read_bytes()
        )
    # Source timestamps have different spacing even though all three tracks have the same frame count.
    clip(work / "incorrect.mp4", (0, 100, 200, 500, 700, 900), color=2)
    with pytest.raises(ValueError, match="presentation times"):
        save_revision(
            picture,
            dict(version=1, kind="video", performanceClips={"pose": "@data/body.mp4", "face": "@data/incorrect.mp4"}),
            work,
        )


def test_colliding_missing_and_out_of_range_references_fail(tmp_path):
    from modules.DiffusersVideo.ltx25_full import temporal_reference_positions

    picture = clip(tmp_path / "clip.mp4")
    for t in [[0.01, 0.02], [0.99, 1.1], [0.5, 0.1]]:
        with pytest.raises(ValueError, match="reference|Reference"):
            save_revision(picture, dict(version=1, kind="video", videoReferenceTimes=t), tmp_path)
    for t in [[0, 0.01], [1, 0], [6], [-1], [True], [float("nan")]]:
        with pytest.raises(ValueError, match="Reference"):
            temporal_reference_positions(t, 24, 121, 8)
    assert not list((tmp_path / "source-edits").iterdir())


def test_manual_video_tools_and_field_visibility_without_opencv(tmp_path, monkeypatch):
    from modiff.config import CONFIG
    from modules.Video.main import Load

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    monkeypatch.setitem(sys.modules, "cv2", None)
    source = clip(tmp_path / "source.mp4")
    record = save_revision(
        source,
        {
            "version": 1,
            "kind": "video",
            "videoReferenceTimes": [0.1],
            "videoRegions": [{"role": "edit", "keys": [{"time": 0, "rect": [0.2, 0.2, 0.6, 0.6]}]}],
        },
        tmp_path,
    )
    visibility = {}
    # Registry field-action handlers receive a FieldMetadata host, not a Load instance.
    Load.show_authored_outputs(
        SimpleNamespace(set_field_visibility=visibility.update), {"file": [record["file"]]}, None
    )
    assert visibility["reference_frames"] and visibility["mask_video"] and not visibility["pose_video"]
    with pytest.raises(ValueError, match="needs OpenCV"):
        save_revision(
            source,
            {
                "version": 1,
                "kind": "video",
                "videoRegions": [
                    {"role": "edit", "followMotion": True, "keys": [{"time": 0, "rect": [0, 0, 0.3, 0.3]}]}
                ],
            },
            tmp_path,
        )


def test_authored_pose_and_face_follow_native_times_and_survive_reopen(tmp_path, monkeypatch):
    from modiff.config import CONFIG
    from modules.Video.main import Load

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    picture = clip(tmp_path / "performer.mp4")

    def mark(at, x):
        joints = [[x, 0.4, False] for _ in range(18)]
        joints[0], joints[1] = [x, 0.25, True], [x, 0.5, True]
        return {"time": at, "joints": joints, "face": [0.2, 0.28, 0.45, 0.66]}

    keys = [mark(0.1, 0.25), mark(0.7, 0.75)]
    with pytest.raises(ValueError, match="between"):
        save_revision(picture, {"kind": "video", "version": 1, "performerKeys": [mark(3, 0.5)]}, tmp_path)
    r = save_revision(
        picture, {"kind": "video", "version": 1, "start": 0.1, "end": 0.9, "performerKeys": keys}, tmp_path
    )
    output = Load("performer-source")(file=[r["file"]])
    assert len(output["pose_video"]) == len(output["face_video"]) == len(output["video"]) == 4

    def xs(image):
        return np.where(np.asarray(image).max(axis=-1) > 100)[1].mean()

    assert xs(output["pose_video"][0]) < xs(output["pose_video"][2]) < xs(output["pose_video"][-1])
    assert output["face_video"][0].size == (256, 256) and np.asarray(output["face_video"][0]).max() > 140

    def times(ref):
        with av.open(str(resolve_data_path_identifier(ref, tmp_path))) as container:
            return [float(f.pts * f.time_base) for f in container.decode(video=0)]

    assert times(r["file"]) == times(r["outputs"]["pose"]) == times(r["outputs"]["face"])
    archive = tmp_path / "manual.zip"
    write_backup(resolve_data_path_identifier(r["file"], tmp_path), tmp_path, archive)
    other = tmp_path / "worker"
    other.mkdir()
    restored = restore_backup(archive, other, accepted_kinds={"video"})
    assert restored == r["file"]
    assert (
        json.loads((resolve_data_path_identifier(restored, other).parent / "edit.json").read_text())["recipe"][
            "performerKeys"
        ]
        == keys
    )
    # A video guide must actually be the stored output format, including when restored from a backup.
    from PIL import Image

    face = resolve_data_path_identifier(r["outputs"]["face"], tmp_path)
    Image.new("RGB", (64, 64)).save(face, format="GIF")
    with pytest.raises(av.error.InvalidDataError):
        timed_edit_outputs(r["file"], load=True)


def test_backwards_tracking_obeys_absence_and_bidirectional_boundaries(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from modiff.config import CONFIG

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    source = clip(tmp_path / "clip.mp4")

    def masks(direction, keys):
        r = save_revision(
            source,
            dict(
                version=1,
                kind="video",
                videoRegions=[dict(name="Cube", role="edit", followMotion=True, direction=direction, keys=keys)],
            ),
            tmp_path,
        )
        return [np.asarray(f)[..., 0].max() for f in timed_edit_outputs(r["file"], load=True)["mask_video"]]

    box = dict(time=0.5, rect=[0.2, 0.3, 0.45, 0.6])
    assert masks("backward", [box]) == [255, 255, 255, 255, 0, 0]
    assert masks("both", [box]) == [255] * 6
    assert masks("backward", [dict(time=0.1, rect=None), box])[1:3] == [0, 0]
    assert masks("forward", [box]) == [0, 0, 0, 255, 255, 255]


def test_shot_plan_preserves_original_timing_and_does_not_mux_speech(tmp_path, monkeypatch):
    from scipy.io import wavfile
    from modiff.config import CONFIG

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    source = clip(tmp_path / "movie.mp4")
    wavfile.write(tmp_path / "word.wav", 8000, np.zeros(4000, dtype=np.int16))
    draft = dict(
        version=1,
        kind="video",
        start=0.1,
        end=0.9,
        cameraKeys=[dict(time=0.1, x=0.5, y=0.5, zoom=1), dict(time=0.7, x=0.6, y=0.6, zoom=2)],
        subjectName="Dancer",
        subjectPath=[dict(time=0.2, x=0.25, y=0.4), dict(time=0.6, x=0.75, y=0.4)],
        speechGuide={"file": "@data/word.wav", "offset": 0.4, "in": 0.1, "out": 0.3},
    )
    r = save_revision(source, draft, tmp_path)
    plan = timed_edit_outputs(r["file"], load=True)["shot_plan"]
    assert plan["cameraKeys"][1]["time"] == pytest.approx(0.6)
    assert plan["subjectPath"][0]["sourceTime"] == 0.2
    assert plan["drivingSpeech"]["outputOffset"] == pytest.approx(0.3)
    assert plan["drivingSpeech"]["file"].startswith("@data/source-originals/")
    with av.open(str(resolve_data_path_identifier(r["file"], tmp_path))) as video:
        assert len(video.streams.audio) == 0
    assert json.loads(resolve_data_path_identifier(r["outputs"]["shot-plan"], tmp_path).read_text()) == plan
    with pytest.raises(ValueError, match="speech passage"):
        save_revision(source, {**draft, "speechGuide": {**draft["speechGuide"], "offset": 0.85}}, tmp_path)
