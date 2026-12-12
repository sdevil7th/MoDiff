import hashlib
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_backup import restore_backup, write_backup
from modiff.source_edits import save_revision, timed_edit_outputs


def test_audio_guides_are_distinct_reproducible_outputs(tmp_path, monkeypatch):
    from modiff.config import CONFIG
    from modules.Audio.main import Load
    from modules.MediaSource.main import ReadLocalMedia

    root = tmp_path / "original"
    root.mkdir()
    monkeypatch.setitem(CONFIG.paths, "data", str(root))
    rate = 8000
    t = np.arange(rate, dtype="float32") / rate
    main = np.column_stack((np.sin(2 * np.pi * 220 * t), np.cos(2 * np.pi * 220 * t))) * 0.4
    wavfile.write(root / "mix.wav", rate, main)
    wavfile.write(root / "part.wav", rate, np.full(rate, 0.25, dtype="float32"))
    mix_hash = hashlib.sha256((root / "mix.wav").read_bytes()).hexdigest()
    from imageio_ffmpeg import get_ffmpeg_exe

    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=32x32:d=1:r=12",
            "-c:v",
            "libx264",
            str(root / "picture.mp4"),
        ],
        check=True,
    )
    first = {"name": "Opening", "start": 0.1, "end": 0.3, "instruction": "Softer bass"}
    second = {"name": "Response", "start": 0.5, "end": 0.7, "instruction": "Brief rise"}
    guide = {
        "part": {"file": "@data/part.wav", "start": 0.25, "end": 0.5, "gainDb": -6},
        "melody": {"mode": "notes", "start": 0.1, "end": 0.5, "notes": [{"start": 0.2, "end": 0.3, "pitch": 69}]},
        "reference": {"role": "cover", "start": 0.5, "end": 0.9},
        "repaint": [second, first],
        "speech": [
            {"name": "Repair", "start": 0.25, "end": 0.5, "mode": "take", "file": "@data/part.wav", "fadeMs": 0}
        ],
        "foley": {"picture": "@data/picture.mp4", "file": "@data/part.wav", "start": 0.6, "end": 0.8},
    }
    record = save_revision(root / "mix.wav", {"kind": "audio", "version": 1, "audioGuidance": guide}, root)
    path = resolve_data_path_identifier(record["file"], root)
    flags = timed_edit_outputs(str(path))
    assert all(flag is True for flag in flags.values())
    assert set(flags) == {
        "selected_sound",
        "reference_audio",
        "melody_audio",
        "melody_notes",
        "edited_speech",
        "sound_layer",
        "repaint_ranges",
    }
    for reader in (Load(), ReadLocalMedia()):
        out = reader.execute(file=[str(path)])
        assert all(k in out for k in flags)
        np.testing.assert_allclose(out["audio"]["samples"], main)
        assert out["repaint_ranges"] == [second, first]
        np.testing.assert_allclose(out["selected_sound"]["samples"].ravel(), np.full(2000, 0.25 * 10 ** (-6 / 20)))
        np.testing.assert_allclose(out["reference_audio"]["samples"], main[4000:7200])
        expected = main.copy()
        expected[2000:4000] = 0.25
        np.testing.assert_array_equal(out["edited_speech"]["samples"], expected)
        assert out["melody_notes"][0]["pitch"] == 69
        assert out["melody_notes"][0]["start"] == pytest.approx(0.1)
        melody = out["melody_audio"]["samples"].ravel()
        assert melody.shape == (3200,)
        assert np.all(melody[:800] == 0) and np.max(np.abs(melody[800:1600])) > 0.17 and np.all(melody[1600:] == 0)
        layer = out["sound_layer"]["samples"].ravel()
        assert len(layer) == rate and np.all(layer[:4800] == 0) and np.all(layer[6400:] == 0)
        np.testing.assert_allclose(layer[4800:6400], 0.25)
    assert hashlib.sha256((root / "mix.wav").read_bytes()).hexdigest() == mix_hash
    assert record["recipe"]["audioGuidance"]["foley"]["file"].startswith("@data/source-originals/")
    archive = tmp_path / "audio.zip"
    write_backup(path, root, archive)
    destination = tmp_path / "restored"
    destination.mkdir()
    restored = restore_backup(archive, destination, accepted_kinds={"audio"})
    assert restored == record["file"]
    for file in record["outputs"].values():
        assert (
            resolve_data_path_identifier(file, destination).read_bytes()
            == resolve_data_path_identifier(file, root).read_bytes()
        )


@pytest.mark.parametrize(
    "guide",
    [
        {"part": {"file": "@data/../x.wav"}},
        {"melody": {"mode": "notes", "notes": [{"start": 0.1, "end": 0.09, "pitch": 62}]}},
        {
            "speech": [
                {"start": 0, "end": 0.4, "name": "A", "mode": "silence"},
                {"start": 0.1, "end": 0.2, "name": "B", "mode": "silence"},
            ]
        },
        {"foley": {"file": "@data/test.wav", "picture": "@data/test.wav"}},
        {"reference": {"role": "unknown"}},
        {"runProvider": {"repo": "unknown"}},
    ],
)
def test_invalid_audio_guidance_is_atomic(tmp_path, guide):
    source = tmp_path / "test.wav"
    wavfile.write(source, 8000, np.zeros(8000, dtype="float32"))
    with pytest.raises(ValueError):
        save_revision(source, {"version": 1, "kind": "audio", "audioGuidance": guide}, tmp_path)
    assert not list((tmp_path / "source-edits").iterdir())


def test_saved_audio_template_reads_authored_ports_in_graph(tmp_path, monkeypatch):
    """Exercise the shipped trim template through MoDiff's normal ordered graph executor."""
    import json
    from pathlib import Path

    from modiff.config import CONFIG
    from modiff.server import WebServer
    from modiff.source_audio_guidance import AUDIO_PORTS
    from modules import MODULE_MAP

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    source = tmp_path / "base.wav"
    rate = 16000
    wavfile.write(source, rate, (np.arange(rate, dtype="float32") / rate - 0.5)[:, None])
    layer = tmp_path / "layer.wav"
    wavfile.write(layer, rate, np.full(rate // 8, 0.2, dtype="float32"))
    recipe = {
        "kind": "audio",
        "version": 1,
        "soundLayers": [{"file": "@data/layer.wav", "offset": 0.2, "level": 0}],
        "cues": [{"name": "Downbeat", "time": 0.2}],
        "audioGuidance": {
            "part": {"start": 0.25, "end": 0.5},
            "reference": {"role": "cover", "start": 0.1, "end": 0.6},
        },
    }
    record = save_revision(source, recipe, tmp_path)
    document = Path(__file__).resolve().parents[1] / "data/graphs/studio/builtin-audio-operation/audio-trim.json"
    saved = json.loads(document.read_text(encoding="utf8"))
    nodes = {}
    for node in saved["nodes"]:
        data = node["data"]
        args = {
            name: {"value": p.get("value", p.get("default"))}
            for name, p in data["params"].items()
            if ("value" in p or "default" in p) and not p.get("display", "").startswith(("ui_", "output"))
        }
        nodes[node["id"]] = {"module": data["module"], "action": data["action"], "params": args}
    for edge in saved["edges"]:
        nodes[edge["target"]]["params"][edge["targetHandle"]] = {
            "sourceId": edge["source"],
            "sourceKey": edge["sourceHandle"],
        }
    ids = {value["action"]: key for key, value in nodes.items()}
    reader, processor, sink = (ids[stage] for stage in ("Load", "ProcessAudio", "Export"))
    graph = {"sid": "audio-guidance", "nodes": nodes, "paths": [[reader, processor, sink]]}
    nodes[reader]["params"]["file"] = {"value": [record["file"]]}
    nodes[sink]["params"]["filename"] = {"value": str(tmp_path / "export.wav")}
    nodes[sink]["params"]["sample_rate"] = {"value": rate}
    server = WebServer(modules=MODULE_MAP, work_dir=str(tmp_path), data_dir=str(tmp_path))
    monkeypatch.setattr(server, "queue_message", lambda *_: None)
    for module, action in (("modules.MediaSource", "ReadLocalMedia"), ("modules.Audio", "Load")):
        spec = MODULE_MAP[module][action]
        assert set(AUDIO_PORTS).issubset(spec["params"])
        for key, (label, kind) in AUDIO_PORTS.items():
            assert spec["params"][key]["label"] == label
            assert spec["params"][key]["type"] == kind
            assert spec["params"][key]["hidden"]
    for role, expected_length in (("audio", rate), ("selected_sound", rate // 4), ("reference_audio", rate // 2)):
        nodes[processor]["params"]["source"]["sourceKey"] = role
        server.current_task = {"task_id": role, "sid": "audio-guidance", "status": "running", "progress": 0}
        server._execute_graph(json.loads(json.dumps(graph)))
        loaded = server.node_cache[reader].output
        assert loaded["timing_cues"] == [{"name": "Downbeat", "time": 0.2, "sourceTime": 0.2}]
        result = server.node_cache[sink].output
        out_rate, samples = wavfile.read(result["file"])
        assert out_rate == rate and len(samples) == expected_length
        assert loaded[role]["samples"].size == samples.size


def test_stereo_channel_separation_and_monophonic_note_detection(tmp_path, monkeypatch):
    from modiff.config import CONFIG

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    rate = 16000
    t = np.arange(rate, dtype="float32") / rate
    center = 0.18 * np.sin(2 * np.pi * 440 * t)
    difference = 0.11 * np.sin(2 * np.pi * 220 * t)
    stereo = np.stack([center + difference, center - difference], axis=1)
    wavfile.write(tmp_path / "mix.wav", rate, stereo)
    recipe = {
        "version": 1,
        "kind": "audio",
        "audioGuidance": {"part": {"isolate": "center"}, "melody": {"mode": "detect"}},
    }
    record = save_revision(tmp_path / "mix.wav", recipe, tmp_path)
    actual = timed_edit_outputs(record["file"], load=True)
    part = actual["selected_sound"]["samples"]
    np.testing.assert_allclose(part[:, 0], center, atol=1e-7)
    np.testing.assert_allclose(part[:, 1], center, atol=1e-7)
    _, rest = wavfile.read(resolve_data_path_identifier(record["outputs"]["remaining_sound"], tmp_path))
    np.testing.assert_allclose(part + rest, stereo, atol=1e-7)
    assert [n["pitch"] for n in actual["melody_notes"]] == [69]
    assert record["recipe"]["audioGuidance"]["melody"]["mode"] == "notes"
    replay = save_revision(tmp_path / "mix.wav", record["recipe"], tmp_path)
    assert (
        resolve_data_path_identifier(record["outputs"]["melody_audio"], tmp_path).read_bytes()
        == resolve_data_path_identifier(replay["outputs"]["melody_audio"], tmp_path).read_bytes()
    )
    archive = tmp_path / "transfer.zip"
    write_backup(resolve_data_path_identifier(record["file"], tmp_path), tmp_path, archive)
    other = tmp_path / "other"
    other.mkdir()
    restore_backup(archive, other, accepted_kinds={"audio"})
    np.testing.assert_allclose(
        wavfile.read(resolve_data_path_identifier(record["outputs"]["remaining_sound"], other))[1], rest
    )
    mono = tmp_path / "mono.wav"
    wavfile.write(mono, rate, np.zeros(rate, dtype="float32"))
    for guide, msg in [({"part": {"isolate": "sides"}}, "stereo"), ({"melody": {"mode": "detect"}}, "No sustained")]:
        with pytest.raises(ValueError, match=msg):
            save_revision(mono, {"version": 1, "kind": "audio", "audioGuidance": guide}, tmp_path)


def test_room_tone_repair_preserves_timing_at_a_different_sample_rate(tmp_path, monkeypatch):
    from modiff.config import CONFIG

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    rate = 16000
    t = np.arange(rate, dtype="float32") / rate
    main = np.column_stack([np.sin(2 * np.pi * 300 * t) * 0.4, np.sin(2 * np.pi * 350 * t) * 0.3])
    wavfile.write(tmp_path / "voice.wav", rate, main)
    wavfile.write(tmp_path / "room.wav", 8000, np.full(800, 0.025, dtype="float32"))
    record = save_revision(
        tmp_path / "voice.wav",
        {
            "version": 1,
            "kind": "audio",
            "audioGuidance": {
                "speech": [
                    {
                        "name": "Platform",
                        "mode": "room",
                        "file": "@data/room.wav",
                        "start": 0.25,
                        "end": 0.75,
                        "fadeMs": 5,
                    },
                ]
            },
        },
        tmp_path,
    )
    actual = timed_edit_outputs(record["file"], load=True)["edited_speech"]["samples"]
    assert actual.shape == main.shape
    np.testing.assert_equal(actual[:4000], main[:4000])
    np.testing.assert_equal(actual[12000:], main[12000:])
    assert np.max(np.abs(actual[4100:11900])) < 0.04
