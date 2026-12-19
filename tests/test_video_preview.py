"""Exercise actual playback media without a generation or delivery export."""
from pathlib import Path

import imageio.v2 as imageio
import pytest
from PIL import Image

from modiff import media_assets
from modules.Video import main as video


def test_frames_create_a_cleanable_preview_and_files_are_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(media_assets, 'asset_root', lambda root=None: tmp_path)
    monkeypatch.setattr(media_assets, 'current_task_id', lambda: 'preview-test')
    node = video.Preview()
    frames = [Image.new('RGB', (32, 16), color) for color in ('red', 'blue', 'green')]
    result = node.execute(video=frames, fps=3)
    path = Path(result['file'])
    assert path.is_file()
    with imageio.get_reader(path, 'ffmpeg') as reader:
        assert reader.count_frames() == 3
        assert reader.get_meta_data()['fps'] == 3
    before = path.read_bytes()
    for source in (str(path), {'path': str(path)}):
        assert node.execute(video=source, fps=24) == result
    assert path.read_bytes() == before
    records = media_assets.list_media_assets()
    assert len(records) == 1 and records[0]['temporary'] and not records[0]['pinned']


def test_invalid_preview_leaves_no_media(tmp_path, monkeypatch):
    monkeypatch.setattr(media_assets, 'asset_root', lambda root=None: tmp_path)
    with pytest.raises((ValueError, TypeError)):
        video.Preview().execute(video=[])
    assert not list(tmp_path.rglob('*.mp4'))


def test_local_reader_and_typed_video_delivery_preserve_sound(tmp_path, monkeypatch):
    import av
    import numpy as np
    from scipy.io import wavfile
    from modules.MediaSource.main import ReadLocalMedia
    from modules.VideoConditioning.main import ClipEdgePreprocessor

    reader = ReadLocalMedia()
    still = tmp_path / 'source.png'
    Image.new('RGB', (32, 32), 'green').save(still)
    assert reader.execute(file=[str(still)])['image'].size == (32, 32)
    sound = tmp_path / 'tone.wav'
    wavfile.write(sound, 8000, (12000 * np.sin(np.arange(8000) * 0.2)).astype('int16'))
    assert reader.execute(file=[str(sound)])['audio']['sample_rate'] == 8000
    clip = tmp_path / 'clip.mp4'
    video.ExportWithAudio().execute(video=[Image.new('RGB', (32, 32), color) for color in ('green', 'white')],
                                    audio=str(sound), filename=str(clip), fps=2)
    old_bytes = clip.read_bytes()
    visibility = {}
    monkeypatch.setattr(reader, 'set_field_visibility', visibility.update)
    reader.show_reader({'file': [str(clip)]}, {})
    assert visibility['clip'] and visibility['video'] and visibility['audio_track'] and not visibility['image']
    original = reader.execute(file=[str(clip)])
    assert original['audio'] is None and len(original['video']) == 2
    assert reader.execute(file=[str(clip)], audio_track=True)['audio']['duration_seconds'] > 0
    assert video.Preview().execute(video=original['clip']) == {'file': str(clip)}
    assert len(ClipEdgePreprocessor().execute(video=original['clip'])['output']) == 2
    out = tmp_path / 'result.mp4'
    video.ExportClip().execute(video=original['clip'], filename=str(out), fps=2, clip_audio='preserve')
    with av.open(str(out)) as media:
        assert media.streams.audio and media.streams.video[0].frames == 2
    with pytest.raises(ValueError, match='different'):
        video.ExportClip().execute(video=original['clip'], filename=str(clip), clip_audio='preserve')
    assert clip.read_bytes() == old_bytes

    # Exercise the real clip reader, encoder and audio muxer. Only the model call
    # is replaced, so this verifies media routing without regenerating an asset.
    from modules.Spandrel.main import Upscaler
    from unittest.mock import MagicMock

    monkeypatch.setattr(media_assets, 'asset_root', lambda root=None: tmp_path / 'assets')
    monkeypatch.setattr(media_assets, 'current_task_id', lambda: 'upscale-test')
    monkeypatch.setattr(Upscaler, 'execute', lambda self, image, **kw: {'output': [image.resize((64, 64))]})
    upscaler = video.UpscaleVideo()
    upscaler.progress = MagicMock()
    scaled = upscaler.execute(source=original['clip'], fps=24)
    with av.open(scaled['video_out']) as encoded:
        assert encoded.streams.audio and encoded.streams.video[0].average_rate == 2
        assert [(frame.width, frame.height) for frame in encoded.decode(video=0)] == [(64, 64)] * 2
    assert clip.read_bytes() == old_bytes


def test_unreadable_local_selection_and_cover_art(tmp_path):
    import subprocess
    import numpy as np
    from scipy.io import wavfile
    from imageio_ffmpeg import get_ffmpeg_exe
    from modiff.media_io import local_media_streams

    invalid = tmp_path / 'invalid.png'
    invalid.write_bytes(b'not an image')
    with pytest.raises(ValueError, match='readable'):
        local_media_streams(invalid)
    cover = tmp_path / 'cover.jpg'
    Image.new('RGB', (32, 32), 'blue').save(cover)
    wav = tmp_path / 'source.wav'
    wavfile.write(wav, 8000, np.zeros(8000, dtype='int16'))
    music = tmp_path / 'album.mp3'
    subprocess.run([get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                    '-i', str(wav), '-i', str(cover), '-map', '0:a', '-map', '1:v',
                    '-c:v', 'copy', '-disposition:v', 'attached_pic', str(music)], check=True)
    assert local_media_streams(music) == ('audio', False)
