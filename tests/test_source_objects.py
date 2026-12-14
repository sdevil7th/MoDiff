"""Selections must work offline after acceptance, without installing any model."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from modiff.source_image_edit import render_image
from modiff.source_edits import save_revision
from modiff.source_backup import restore_backup, write_backup
from modiff.source_region_media import region_media


def test_accepted_selections_in_stroke_order_and_backup(tmp_path):
    src = tmp_path / "frame.png"
    Image.new("RGB", (64, 48)).save(src)
    for i in range(2):
        mask = Image.new("L", (64, 48))
        ImageDraw.Draw(mask).rectangle((10 + i * 10, 6, 40 + i * 10, 40), fill=255)
        mask.save(tmp_path / f"mask{i}.png")
    recipe = dict(
        kind="image",
        version=1,
        regions=[dict(id="a", role="edit")],
        strokes=[
            dict(tool="accepted-mask-v1", layer="a", file=f"@data/mask{i}.png", subtract=bool(i)) for i in range(2)
        ],
    )
    result = save_revision(src, recipe, tmp_path)
    root = tmp_path / "source-edits" / result["file"].split("/")[-2]
    with Image.open(root / "mask.png") as m:
        assert m.getbbox() == (10, 6, 20, 41)
    archive = tmp_path / "backup.zip"
    write_backup(root / "image.png", tmp_path, archive)
    new = tmp_path / "new"
    new.mkdir()
    restore_backup(archive, new, accepted_kinds={"image"})
    from modiff.path_identifiers import resolve_data_path_identifier

    r, files = region_media(result["recipe"], lambda name: (name, resolve_data_path_identifier(name, new)))
    assert render_image(src, r, region_files=files)["mask"].getbbox() == (10, 6, 20, 41)


def test_video_click_selects_subject_not_neighbour():
    from modiff.source_objects import video_outline, select_colour

    image = Image.new("RGBA", (150, 100), "black")
    draw = ImageDraw.Draw(image)
    draw.ellipse((10, 20, 55, 80), fill="white")
    draw.rectangle((100, 10, 140, 90), fill="white")
    mask = select_colour(image, [0.24, 0.5], 30)
    outline = np.array(video_outline(mask)).reshape(-1, 2)
    assert 6 <= len(outline) <= 256
    assert 0.05 < min(outline[:, 0]) < 0.1 and 0.35 < max(outline[:, 0]) < 0.4
    with pytest.raises(ValueError):
        video_outline(Image.new("L", (50, 50)))


def test_seek_click_and_follow_motion_across_frames(tmp_path, monkeypatch):
    import av
    from modiff.config import CONFIG
    from modiff.source_edits import timed_edit_outputs
    from modiff.source_objects import propose

    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    source = tmp_path / "moving.mp4"
    with av.open(str(source), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 128, 96, "yuv420p"
        for i in range(9):
            rgb = np.zeros((96, 128, 3), dtype=np.uint8)
            rgb[25:71, 16 + i * 3 : 48 + i * 3] = 235
            rgb[25:71, 91:124] = 235
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    recipe = dict(kind="video", version=1)
    options = dict(method="edge", points=[dict(point=[0.32, 0.5], include=True)], time=0.45)
    anchor = propose(source, recipe, options)
    assert anchor["time"] == pytest.approx(0.4)
    pts = np.array(anchor["contour"]).reshape(-1, 2)
    assert 0.2 < pts[:, 0].min() < 0.25 and 0.43 < pts[:, 0].max() < 0.48
    anchor["rect"] = [*pts.min(0), *pts.max(0)]
    recipe.update(
        videoRegions=[
            dict(name="Subject", role="edit", followMotion=True, matchOutline=True, direction="both", keys=[anchor])
        ]
    )
    result = save_revision(source, recipe, tmp_path)
    masks = timed_edit_outputs(result["file"], load=True)["mask_video"]
    assert len(masks) == 9
    for i, mask in enumerate(masks):
        pixels = np.asarray(mask)[..., 0] > 127
        assert not pixels[:, 90:].any()
        target = np.zeros_like(pixels)
        target[25:71, 16 + i * 3 : 48 + i * 3] = True
        assert (pixels & target).sum() / (pixels | target).sum() > 0.85
    with pytest.raises(ValueError, match="trimmed"):
        propose(source, dict(recipe, start=0.6), options)


def test_protect_and_sequential_region_pixel_contract(tmp_path):
    from modules.ImageOperations.main import MaskComposite

    background = Image.new("RGB", (61, 37), "green")
    src = tmp_path / "frame.png"
    background.save(src)
    strokes = []
    regions = []
    for i, (role, x) in enumerate([("edit", 2), ("protect", 10), ("edit", 18)]):
        mask = Image.new("L", background.size)
        ImageDraw.Draw(mask).rectangle((x, 3, x + (3 if role == "protect" else 20), 26), fill=255)
        mask.save(tmp_path / f"{i}.png")
        regions.append(dict(id=f"r{i}", role=role, prompt=["red", "stay", "blue"][i]))
        strokes.append(dict(tool="accepted-mask-v1", layer=f"r{i}", file=f"@data/{i}.png"))
    recipe = dict(kind="image", version=1, regions=regions, strokes=strokes)
    saved = save_revision(src, recipe, tmp_path, "regions")
    assert saved["selectionSize"] == [61, 37]
    assert "region2" not in saved["outputs"]
    frame = background
    for i, color in enumerate(["red", "blue"]):
        with Image.open(tmp_path / saved["outputs"][f"region{i}"].removeprefix("@data/")) as m:
            frame = MaskComposite.execute(
                None, background=frame, foreground=Image.new("RGB", frame.size, color), mask=m
            )["output"]
    expected = background.copy()
    draw = ImageDraw.Draw(expected)
    draw.rectangle((2, 3, 22, 26), fill="red")
    draw.rectangle((10, 3, 13, 26), fill="green")
    draw.rectangle((18, 3, 38, 26), fill="blue")
    np.testing.assert_array_equal(frame, expected)
    inverse = render_image(
        src,
        dict(recipe, protectSelection=True),
        region_files={s["file"]: tmp_path / f"{i}.png" for i, s in enumerate(strokes)},
    )
    assert inverse["mask"].getpixel((40, 8)) == 255 and inverse["mask"].getpixel((11, 8)) == 0
    with pytest.raises(ValueError, match="visible"):
        save_revision(src, dict(recipe, strokes=strokes[:2]), tmp_path, "regions")
    with pytest.raises(ValueError, match="visible"):
        save_revision(src, dict(recipe, strokes=[]), tmp_path, "mask")


def test_model_setup_is_read_only_and_verification_rejects_corrupt_weights(tmp_path, monkeypatch):
    from modiff import source_object_models as models

    monkeypatch.setattr(models, "cache_roots", lambda: [tmp_path])
    assert not any(entry["ready"] for entry in models.selection_setup())
    with pytest.raises(ValueError, match="Download"):
        models.predict_object(None, [], [], "cup", 0.3)
    assert not list(tmp_path.iterdir())
    revision = "a" * 40
    model = models.SelectionModel("demo/test", revision, {"model.safetensors": (3, "b" * 64)})
    snapshot = tmp_path / "models--demo--test" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="installed"):
        model.snapshot([tmp_path], verify=True)


@pytest.mark.parametrize(
    "bad",
    [
        dict(method="object", points=[]),
        dict(method="object", points=[dict(point=[0.4, 0.4], include=True)] * 17),
        dict(method="name", phrase="...."),
        dict(method="name", phrase="x" * 121),
        dict(method="edge"),
    ],
)
def test_invalid_request_stops_before_model_loading(bad):
    from modiff.source_objects import propose

    with pytest.raises(ValueError):
        propose(None, dict(version=1, kind="image"), bad)


def test_studio_preserves_every_masked_pixel_in_saved_webp():
    import io
    import base64
    from modules.ImageOperations.main import MaskComposite
    from modiff.server import to_bytes, to_base64

    background = Image.fromarray(np.random.default_rng(26).integers(0, 256, (71, 109, 3), dtype=np.uint8))
    matte = Image.new("L", background.size)
    ImageDraw.Draw(matte).ellipse((17, 9, 72, 52), fill=255)
    composite = MaskComposite.execute(
        None, background=background, foreground=Image.new("RGB", background.size, "red"), mask=matte
    )["output"]
    for encoded in [to_bytes("image", composite), base64.b64decode(to_base64("image", composite).split(",")[1])]:
        with Image.open(io.BytesIO(encoded)) as saved:
            assert saved.format == "WEBP"
            np.testing.assert_array_equal(saved, composite)
    assert to_bytes("image", background)[12:16] == b"VP8 "
    assert to_bytes("image", composite, {"format": "JPEG"})[:2] == b"\xff\xd8"


def test_named_pick_allows_small_still_and_checks_projection_memory(monkeypatch):
    from types import SimpleNamespace
    import psutil
    from modiff import source_object_models as models

    monkeypatch.setattr(models.SelectionModel, "snapshot", lambda self, roots, **kw: "fixture")
    memory = SimpleNamespace(available=3850 * 1024**2)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)
    monkeypatch.setattr(models, "_locate", lambda *args: [1, 1, 9, 9])
    monkeypatch.setattr(models, "_segment", lambda snapshot, rgb, points, labels, box: box)

    def pick(size):
        return models.predict_object(Image.new("L", size), [], [], "jug", 0.3, roots=[])

    assert pick((512, 512)) == [1, 1, 9, 9]
    with pytest.raises(ValueError, match="system memory"):
        pick((4096, 4096))
    memory.available = 3 * 1024**3
    with pytest.raises(ValueError, match="system memory"):
        pick((512, 512))
