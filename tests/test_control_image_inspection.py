"""The CPU Canny input is decoded at source resolution, before SDXL resizing."""

import pytest
from PIL import Image

from modiff import workflow_auto_values


@pytest.fixture
def image_roots(tmp_path, monkeypatch):
    from modiff.config import CONFIG

    work, data = tmp_path / 'work', tmp_path / 'media'
    work.mkdir()
    data.mkdir()
    monkeypatch.setitem(CONFIG.paths, 'work_dir', str(work))
    monkeypatch.setitem(CONFIG.paths, 'data', str(data))
    return work, data


def test_inspect_real_control_inputs_and_recheck_replaced_file(image_roots):
    work, data = image_roots
    Image.new('L', (512, 512)).save(work / 'mask.png')
    Image.new('RGB', (1024, 1024)).save(data / 'source.webp')
    workflow_auto_values.inspect_control_image_file('mask.png')
    workflow_auto_values.inspect_control_image_file('@data/source.webp')
    Image.new('RGB', (1025, 512)).save(data / 'source.webp')
    with pytest.raises(ValueError, match='1024'):
        workflow_auto_values.inspect_control_image_file('@data/source.webp')


@pytest.mark.parametrize('name', [
    None, '', [], ['mask.png'], 'https://example.test/image.png', r'\\remote\share\image.png',
    '../outside.png', '@data/../outside.png', 'missing.png', 'corrupt.png',
])
def test_control_source_requires_one_decodable_managed_file(name, image_roots):
    work, _ = image_roots
    Image.new('RGB', (16, 16)).save(work.parent / 'outside.png')
    (work / 'corrupt.png').write_bytes(b'not an image')
    with pytest.raises(ValueError, match='ControlNet Auto'):
        workflow_auto_values.inspect_control_image_file(name)


def test_disguised_document_never_reaches_an_external_renderer(image_roots, monkeypatch):
    work, _ = image_roots
    (work / 'document.png').write_bytes(b'%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 32 32\n%%EndComments\n')
    monkeypatch.setattr('PIL.EpsImagePlugin.Ghostscript', lambda *_a, **_kw: pytest.fail('invoked renderer'))
    with pytest.raises(ValueError, match='safely inspect'):
        workflow_auto_values.inspect_control_image_file('document.png')


def test_control_refuses_escaped_file(image_roots):
    work, data = image_roots
    outside = work.parent / 'outside.png'
    Image.new('RGB', (16, 16)).save(outside)
    with pytest.raises(ValueError, match='configured work/data roots'):
        workflow_auto_values.inspect_control_image_file(str(outside))
    try:
        (data / 'escape.png').symlink_to(outside)
    except OSError:
        return  # Absolute escape above remains covered on restricted Windows hosts.
    with pytest.raises(ValueError, match='configured work/data roots'):
        workflow_auto_values.inspect_control_image_file('@data/escape.png')


def test_control_checks_size_before_decoding_and_rejects_animation(image_roots, monkeypatch):
    work, _ = image_roots
    Image.new('RGB', (16, 16)).save(work / 'motion.gif', save_all=True,
        append_images=[Image.new('RGB', (16, 16), 'red')])
    with pytest.raises(ValueError, match='static frame'):
        workflow_auto_values.inspect_control_image_file('motion.gif')
    Image.new('RGB', (512, 1025)).save(work / 'large.png')
    with (work / 'oversized.png').open('wb') as stream:
        stream.truncate(32 * 1024**2 + 1)
    monkeypatch.setattr('PIL.PngImagePlugin.PngImageFile.load', lambda *_: pytest.fail('decoded oversized source'))
    with pytest.raises(ValueError, match='1024'):
        workflow_auto_values.inspect_control_image_file('large.png')
    with pytest.raises(ValueError, match='32 MiB'):
        workflow_auto_values.inspect_control_image_file('oversized.png')
