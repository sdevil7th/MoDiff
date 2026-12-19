"""Local ModelsLoader → joint stages → MP4, using generated CPU checkpoints."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from imageio_ffmpeg import get_ffmpeg_exe, read_frames
from joint_av_tiny import generate, install_tiny_pika_adapter, tiny_pipeline
from optional_provider_fixtures import h3_api_runtime
from PIL import Image
from scipy.io import wavfile

from modiff.joint_av_artifacts import reviewed_joint_av_artifact_closure
from modules.ModularDiffusers import _MoDiffComponentsManager, loaders
from modules.ModularDiffusers import workflow_blocks as blocks
from modules.Video.main import ExportWithAudio
from utils import huggingface


@pytest.fixture
def local_cache(tmp_path, monkeypatch):
    from huggingface_hub import constants

    cache = tmp_path / 'hub'
    monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', True)
    monkeypatch.setattr(huggingface, '_hf_cache_locations', lambda: [('fixture', str(cache))])
    manager = _MoDiffComponentsManager()
    monkeypatch.setattr(loaders, 'components', manager)
    monkeypatch.setattr(blocks, 'components', manager)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(41)
            yield cache
    finally:
        torch.set_num_threads(previous)


def _checkpoint(cache, pika, workflow, monkeypatch):
    model = 'PikaH3FlexModularPipeline' if pika else 'MiniMaxH3ModularPipeline'
    spec = reviewed_joint_av_artifact_closure(model, workflow)
    repo, revision = spec['repository'], spec['revision']
    snapshot = cache / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
    snapshot.mkdir(parents=True)
    # Use the reviewed Pika index format for both synthetic snapshots. The
    # MiniMax fixture changes the model and component ownership explicitly.
    index = json.loads((Path(__file__).parent / 'fixtures/pika_h3_flex_modular_index.v1.json').read_bytes())
    if not pika:
        index.pop('_release_notice')
        index.update(_class_name=model, _blocks_class_name='MiniMaxH3Blocks')
        for name, declaration in index.items():
            if not name.startswith('_'):
                declaration[2]['pretrained_model_name_or_path'] = repo
    (snapshot / 'modular_model_index.json').write_text(json.dumps(index), encoding='utf-8')
    source = tiny_pipeline(pika, workflow, native_geometry=True)
    # Only one transformer partition is physically present. Unpruned loads fail.
    for name in source.pretrained_component_names:
        getattr(source, name).save_pretrained(snapshot / name)
    if pika:
        install_tiny_pika_adapter(cache, workflow, monkeypatch)
    return model, repo, revision


def _run_stages(bundle, model, workflow, pika):
    base = {'pipeline_class': model, 'pipeline_components': bundle, 'workflow_id': workflow}
    geometry = {'height': 32, 'width': 32, 'num_frames': 124}
    state = None
    if workflow != 't2va':
        image = Image.new('RGB', (32, 32), (20, 96, 46))
        if workflow == 'ref2va':
            inputs = blocks.WorkflowJointAVReferenceAssembler('av-reference').execute(
                pipeline_class=model, reference_kind='image', image=image)
        else:
            inputs = {'image': image}
        state = blocks.WorkflowJointAVBeforeEncode('av-before').execute(
            **base, **inputs, **geometry, block_path='before_encode')['state_out']
    state = blocks.WorkflowJointAVTextEncode('av-text').execute(
        **base, prompt='boat', state_in=state, block_path='text_encoder')['state_out']
    if workflow != 't2va':
        state = blocks.WorkflowJointAVVaeEncode('av-vae').execute(
            **base, state_in=state, block_path='vae_encoder')['state_out']
    steps = {} if pika else {'num_inference_steps': 3}
    state = blocks.WorkflowJointAVDenoise('av-denoise').execute(
        **base, **steps, **(geometry if workflow == 't2va' else {}),
        seed=11, state_in=state, block_path='denoise')['state_out']
    return blocks.WorkflowJointAVDecode('av-decode').execute(**base, state_in=state, block_path='decode')


def _assert_export(path, frames, samples):
    reader = read_frames(str(path), pix_fmt='rgb24')
    try:
        metadata = next(reader)
        assert metadata['fps'] == 24 and metadata['size'] == (32, 32)
        video = np.stack([np.frombuffer(frame, np.uint8).reshape(32, 32, 3) for frame in reader])
    finally:
        reader.close()
    assert video.shape == frames.shape == (124, 32, 32, 3)
    # H.264 chroma subsampling is lossy. Compare brightness across the whole
    # clip instead of requiring identical raw RGB pixels.
    luma = np.array([0.299, 0.587, 0.114])
    assert np.mean(np.abs(video @ luma - frames @ luma)) < 10
    wav = path.with_suffix('.wav')
    subprocess.run([get_ffmpeg_exe(), '-v', 'error', '-i', str(path), '-map', '0:a:0',
                    '-c:a', 'pcm_f32le', str(wav)], check=True, timeout=30)
    rate, decoded = wavfile.read(wav)
    assert rate == 32000 and decoded.shape[1] == 2
    # MiniMax emits whole audio latents. Pika trims the last one. Allow one
    # additional AAC packet of padding after the common generated duration.
    duration_samples = round(len(video) / 24 * rate)
    assert duration_samples <= len(decoded) <= duration_samples + 1024
    assert np.isfinite(decoded).all() and np.all(decoded.std(axis=0) > 0)
    expected = np.clip(samples.T[:duration_samples], -1, 1)
    assert np.mean(np.abs(decoded[:duration_samples] - expected)) < 0.03


@pytest.mark.parametrize('workflow', ['t2va', 'fl2va', 'ref2va'])
@pytest.mark.parametrize('pika', [False, True], ids=['minimax', 'pika'])
def test_loaded_joint_stages_match_official_workflow_and_export_playable_media(
        local_cache, monkeypatch, tmp_path, workflow, pika):
    h3_api_runtime()
    model, repo, revision = _checkpoint(local_cache, pika, workflow, monkeypatch)
    loader = loaders.ModelsLoader('av-loader')
    loaded = loader.execute(
        model_type=model, repo_id={'source': 'hub', 'value': repo}, revision=revision, workflow_id=workflow,
        dtype=torch.float32, device='cpu', auto_offload=False, offload_mode='none')
    bundle = loaded['pipeline_components']
    assert set(bundle) & {'transformer', 'transformer_ref'} == {
        'transformer_ref' if workflow == 'ref2va' else 'transformer'}
    result = _run_stages(bundle, model, workflow, pika)
    frames = np.stack([np.asarray(frame) for frame in result['video']])
    audio = result['audio']
    assert result['sample_rate'] == audio['sample_rate'] == 32000 and audio['channels'] == 2
    samples = audio['samples']
    assert 0 <= samples.shape[1] - round(124 / 24 * 32000) < 800
    assert np.isfinite(samples).all() and np.all(samples.std(axis=1) > 0)

    direct = generate(loader.loader, pika, workflow)
    expected = direct.get('videos')[0].permute(0, 2, 3, 1).numpy()
    np.testing.assert_allclose(frames, np.rint(expected * 255), atol=1)
    np.testing.assert_allclose(samples, direct.get('audio')[0].numpy(), atol=1e-5, rtol=1e-5)

    path = tmp_path / 'joint.mp4'
    export = ExportWithAudio('av-export').execute(
        video=result['video'], audio=audio, fps=24, filename=str(path))
    assert Path(export['file']) == path and export['frames'] == 124
    assert export['duration_seconds'] == pytest.approx(124 / 24)
    _assert_export(path, frames, samples)
