"""Pixel-level regression checks for click selections in the source editor."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_backup import restore_backup, write_backup
from modiff.source_edits import preview_image, revision_record, save_revision
from modiff.source_image_edit import render_image


def click(x, **settings):
    return {"layer": "subject", "tool": "magic-v1", "points": [[x / 19, .5]],
            "method": "edge", "tolerance": 100, "sensitivity": 90, **settings}


def recipe(*actions):
    return {"kind": "image", "version": 1, "regions": [{"id": "subject", "role": "edit"}],
            "strokes": list(actions)}


@pytest.fixture
def scene(tmp_path):
    pixels = np.full((12, 20, 4), [30, 60, 140, 255], dtype=np.uint8)
    pixels[:, 3:8, :3] += np.arange(1, 6, dtype=np.uint8)[None, :, None] * 10
    pixels[:, 8:10, :3] = [100, 90, 140]
    pixels[:, 10, 3] = 0
    path = tmp_path / "subject.png"
    Image.fromarray(pixels).save(path)
    return path


def test_gradual_shading_stops_at_edge_and_sensitivity_is_live(scene):
    sharp = render_image(scene, recipe(click(0)))
    assert sharp["mask"].getbbox() == (0, 0, 8, 12)
    assert np.count_nonzero(sharp["mask"]) == 96
    assert render_image(scene, recipe(click(0, sensitivity=0)))["mask"].getbbox() == (0, 0, 10, 12)
    assert render_image(scene, recipe(click(0, tolerance=0)))["mask"].getbbox() == (0, 0, 3, 12)
    assert render_image(scene, recipe(click(10)))["mask"].getbbox() == (10, 0, 11, 12)
    assert np.array_equal(sharp["image"], Image.open(scene))


def test_independent_clicks_subtract_and_global_colour(scene):
    colour = click(0, method="colour", tolerance=20)
    assert render_image(scene, recipe(colour))["mask"].getbbox() == (0, 0, 5, 12)
    both = render_image(scene, recipe(colour, click(15)))["mask"]
    assert np.count_nonzero(both) == 14 * 12
    assert np.array_equal(both, render_image(scene, recipe(dict(colour, contiguous=False)))["mask"])
    result = render_image(scene, recipe(colour, click(15), dict(colour, subtract=True)))
    assert result["mask"].getbbox() == (11, 0, 20, 12)
    assert render_image(scene, recipe())["mask"].getbbox() is None


@pytest.mark.parametrize("size", [(1, 1), (1, 4), (3, 1)])
def test_thin_images_and_transparent_seed(tmp_path, size):
    source = tmp_path / "thin.png"
    Image.new("RGBA", size).save(source)
    mask = render_image(source, recipe(click(0, smooth=True)))["mask"]
    assert mask.getextrema() == (255, 255)


def test_four_connected_detail_and_hole_over_sketch_paint():
    paint = {"tool": "rectangle", "layer": "paint", "color": "#010101"}
    draft = recipe(
        dict(paint, points=[[.1, .1], [.4, .4]]),
        dict(paint, points=[[.5, .5], [.8, .8]]),
        dict(paint, points=[[.2, .2], [.2, .2]], color="#ffffff"),
        click(0, points=[[.1, .1]], tolerance=0),
    )
    draft.update(width=11, height=11, background="#ffffff")
    mask = render_image(None, draft)["mask"]
    assert mask.getbbox() == (1, 1, 5, 5)
    assert mask.getpixel((2, 2)) == 0
    assert np.count_nonzero(mask) == 15


def test_active_protection_and_editable_backup(scene, tmp_path):
    draft = recipe(click(1, smooth=True), click(1, layer="keep", method="colour", tolerance=0))
    draft["regions"][0]["prompt"] = "glossy"
    draft["regions"].append({"role": "protect", "id": "keep"})
    draft["expand"] = {"left": 3}
    response = preview_image(scene, draft, tmp_path, active_region="keep")
    def decoded(name):
        return Image.open(io.BytesIO(base64.b64decode(response["views"][name].split(",")[1])))
    assert decoded("selection").getbbox() == (0, 0, 3, 12)
    assert "canvas_selection" not in response["views"]
    assert decoded("canvas_mask").getbbox() == (3, 0, 8, 12)
    assert decoded("mask").getpixel((0, 0)) == 255
    record = save_revision(scene, draft, tmp_path)
    assert "selection" not in record["outputs"]
    archive = tmp_path / "copy.zip"
    write_backup(resolve_data_path_identifier(record["file"], tmp_path), tmp_path, archive)
    other = tmp_path / "new"
    other.mkdir()
    restored = resolve_data_path_identifier(restore_backup(archive, other, accepted_kinds={"image"}), other)
    reopened = revision_record(restored, other)
    assert reopened["recipe"]["strokes"] == draft["strokes"]
    again = save_revision(resolve_data_path_identifier(reopened["source"], other), reopened["recipe"], other)
    for key in ("mask", "region0"):
        assert resolve_data_path_identifier(again["outputs"][key], other).read_bytes() == (
            resolve_data_path_identifier(record["outputs"][key], tmp_path).read_bytes()
        )


@pytest.mark.parametrize("bad", [
    {"method": "unknown"}, {"method": "edge", "contiguous": False}, {"layer": "paint"},
    {"points": [[0, 0], [1, 1]]}, {"smooth": 1}, {"tolerance": 256}, {"tolerance": True},
    {"sensitivity": -1}, {"sensitivity": 101}, {"subtract": "false"}, {"contiguous": 0},
])
def test_reject_invalid_clicks(scene, bad):
    with pytest.raises(ValueError):
        render_image(scene, recipe(click(0, **bad)))


def test_existing_fills_keep_rgb_only_semantics(scene):
    legacy = render_image(scene, recipe(click(0, tool="matching", tolerance=0)))
    assert legacy["mask"].getpixel((10, 0)) == 255
    assert render_image(scene, recipe(click(0, tool="fill", tolerance=0)))["mask"].getbbox() == (0, 0, 3, 12)
