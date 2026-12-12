"""Saved image guidance is decoded by both shipped source readers."""

from PIL import Image
import base64
import hashlib
from io import BytesIO
import numpy as np
import pytest

from modiff.config import CONFIG
from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_backup import restore_backup, write_backup
from modiff.source_edits import preview_image, revision_record, save_revision
from modules.Image.main import Load
from modules.MediaSource.main import ReadLocalMedia


def recipe():
    return {"version": 1, "kind": "image", "guide": "outline", "detail": 20,
            "pose": {"schema": "coco18", "joints": [[i / 20, .4, i != 5] for i in range(18)]},
            "depth": {"file": "@data/depth.png", "low": 0, "high": 1, "invert": True},
            "references": [{"file": "@data/blue.png", "name": "Blue"}, {"file": "@data/source.png", "name": "Scene"}],
            "controlStack": [{"file": "@data/blue.png", "name": "Muted", "enabled": False},
                             {"file": "@data/depth.png", "name": "Depth", "strength": .8, "start": .15, "end": .75}],
            "regions": [{"id": "wall", "name": "Wall", "role": "edit", "prompt": "stone", "negativePrompt": "brick",
                         "strength": .65, "maskSource": "@data/depth.png"},
                        {"id": "door", "name": "Door", "role": "protect", "maskSource": "@data/protect.png"}],
            "strokes": [{"layer": "paint", "tool": "brush", "width": 3, "color": "#00bb00",
                         "points": [[.1,.1],[.5,.1]], "opacity": 1}]}


@pytest.fixture
def originals(tmp_path, monkeypatch):
    monkeypatch.setitem(CONFIG.paths, "data", str(tmp_path))
    Image.new("RGB", (24,16), "white").save(tmp_path / "source.png")
    Image.new("RGB", (24,16), "blue").save(tmp_path / "blue.png")
    Image.fromarray(np.tile(np.arange(24, dtype=np.uint16)*2000, (16,1))).save(tmp_path / "depth.png")
    protect = Image.new("L", (24,16))
    protect.putpixel((15,8),255)
    protect.save(tmp_path / "protect.png")
    return tmp_path


def test_depth_handoff_identifies_the_actual_edited_png(originals):
    source = originals / "source.png"
    draft = save_revision(source, {**recipe(), "editorTool": "depth"}, originals)
    rendered = resolve_data_path_identifier(draft["file"], originals)
    assert draft["renderedSha256"] == hashlib.sha256(rendered.read_bytes()).hexdigest()
    assert draft["renderedSha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
    assert Load().execute(file=[draft["file"]])["source_hash"] == draft["renderedSha256"]


def test_source_guidance_survives_edit_read_backup_and_reopen(originals):
    root = originals
    before = (root/"source.png").read_bytes()
    r = recipe()
    assert {"image","mask","guide","pose","depth","region0"} <= preview_image(root/"source.png",r,root)["views"].keys()
    record = save_revision(root/"source.png", r, root)
    for node in (Load(), ReadLocalMedia()):
        actual = node.execute(file=[record["file"]])
        assert actual["image"].getpixel((6,2)) != (255,255,255,255)
        assert actual["structure_guide"].size == actual["image"].size
        assert actual["depth_map"].getpixel((0,0)) == 255 and actual["depth_map"].getpixel((23,0)) == 0
        assert actual["pose_map"].getbbox() and actual["pose_joints"]["joints"][5][-1] is False
        assert actual["control_scales"] == [.8] and actual["control_starts"] == [.15] and actual["control_ends"] == [.75]
        assert len(actual["control_images"]) == 1
        assert [v.getpixel((0,0)) for v in actual["reference_images"]] == [(0,0,255),(255,255,255)]
        region, = actual["regional_prompts"]
        assert region["prompt"] == "stone" and region["negativePrompt"] == "brick" and region["strength"] == .65
        with Image.open(resolve_data_path_identifier(region["mask"], root)) as rendered:
            assert rendered.getpixel((15,8)) == 0 and rendered.getpixel((14,8)) == 255
    assert (root/"source.png").read_bytes() == before
    archive = root/"copy.zip"
    write_backup(resolve_data_path_identifier(record["file"],root),root,archive)
    other = root/"other"
    other.mkdir()
    restored = resolve_data_path_identifier(restore_backup(archive,other,accepted_kinds={"image"}),other)
    reread = revision_record(restored,other)
    again = save_revision(resolve_data_path_identifier(reread["source"],other),reread["recipe"],other)
    for key in record["outputs"]:
        assert resolve_data_path_identifier(record["outputs"][key],root).read_bytes() == resolve_data_path_identifier(again["outputs"][key],other).read_bytes()


def test_depth_from_an_expanded_predict_map_workflow_preserves_the_prediction_in_its_margins(originals):
    ramp = np.tile(np.arange(28, dtype=np.uint8), (18, 1))
    Image.fromarray(ramp).save(originals / "expanded.png")
    pose = {"schema": "coco18", "joints": [[0, 0, True]] * 18}
    record = save_revision(originals / "source.png", {
        "version": 1, "kind": "image", "expand": {"left": 2, "right": 2, "bottom": 2},
        "depth": {"file": "@data/expanded.png"},
        "pose": pose,
    }, originals)
    result = Load().execute(file=[record["file"]])
    assert result["depth_map"].size == result["image"].size == (28, 18)
    assert result["depth_map"].getpixel((27, 17)) == 255
    assert result["pose_joints"]["joints"][0] == pytest.approx([2/27, 0, True])
    assert record["recipe"]["pose"] == pose


@pytest.mark.parametrize("field,bad,match", [
    ("depth", {"file":"@data/blue.png"}, "grayscale"),
    ("depth", {"file":"@data/depth.png","low":.7,"high":.3}, "upper depth"),
    ("pose", {"schema":"coco18","joints":[]}, "18 body"),
    ("controlStack", [{"file":"@data/blue.png","name":"bad","start":.9,"end":.2}], "ordered"),
    ("references", [{"file":"@data/blue.png","name":"a"}]*11, "at most"),
])
def test_malformed_guidance_is_rejected_atomically(originals,field,bad,match):
    with pytest.raises(ValueError,match=match):
        save_revision(originals/"source.png",{**recipe(),field:bad},originals)
    assert not list((originals/"source-edits").iterdir())


def test_layout_box_and_exact_masks_remain_distinct_and_unset_ports_are_explicit(originals):
    root = originals
    r = {"version":1, "kind":"image", "regionLayout":True,
         "regions":[{"id":"wall","name":"Wall","role":"edit","maskSource":"@data/protect.png","prompt":"White stone"}]}
    revision = save_revision(root/"source.png",r,root)
    for node in (Load(), ReadLocalMedia()):
        out = node.execute(file=[revision["file"]])
        assert out["reference_images"] is None and out["pose_map"] is None and out["control_scales"] is None
        region, = out["region_layout"]["regions"]
        assert region["targetBox"] == pytest.approx([15/24,8/16,16/24,9/16],abs=1e-7)
        assert region["id"] == "Region1" and out["regional_prompts"][0]["mask"].endswith("/region0.png")
        from modiff.layout_conditioning import resolve_layout_prompt
        value = resolve_layout_prompt("Use <Region1>",out["region_layout"])
        assert "White stone" in str(value)


def test_native_inspection_window_and_optional_pose_details(originals):
    root = originals
    y,x = np.mgrid[:584,:1100]
    pixels = np.uint8((x+y) % 255)
    Image.fromarray(pixels).save(root/"large.png")
    r = {"version":1,"kind":"image","guide":"sketch"}
    area = preview_image(root/"large.png",r,root,{"x":133,"y":50,"view":"guide"})
    preview = Image.open(BytesIO(base64.b64decode(area["views"]["image"].split(",")[1])))
    assert (area["width"],area["height"]) == preview.size == (768,512)
    np.testing.assert_array_equal(np.asarray(preview.convert("L")),pixels[50:562,133:901])
    with pytest.raises(ValueError,match="number"):
        preview_image(root/"large.png",r,root,{"x":1100,"y":0,"view":"guide"})
    pose = {**recipe()["pose"],"leftHand":[[.1+i/40,.9,True] for i in range(21)],"face":[[.1,.75,True]]*68}
    rev=save_revision(root/"source.png",{"version":1,"kind":"image","pose":pose},root)
    assert Load().execute(file=rev["file"])["pose_joints"]["leftHand"] == pose["leftHand"]
    prepared=save_revision(root/"source.png",{"version":1,"kind":"image","poseSource":"@data/blue.png"},root)
    out=Load().execute(file=prepared["file"])
    assert out["pose_joints"] is None and out["pose_map"].getpixel((10,3)) == (0,0,255)


def test_control_stack_reads_this_revisions_guides_in_authored_order(originals):
    r = recipe()
    r["controlStack"] = [{"name":"Depth","use":"depth","enabled":True,"strength":.4},
                         {"name":"Outline","use":"guide","enabled":True,"end":.75}]
    revision = save_revision(originals/"source.png", r, originals)
    out = Load().execute(file=revision["file"])
    depth, outline = out["control_images"]
    assert depth.tobytes() == out["depth_map"].convert("RGB").tobytes()
    assert outline.tobytes() == out["structure_guide"].convert("RGB").tobytes()
    assert out["control_scales"] == [.4,1] and out["control_ends"] == [1,.75]
    archive = originals/"stack.zip"
    write_backup(resolve_data_path_identifier(revision["file"], originals), originals, archive)
    with pytest.raises(ValueError,match="Restore the guide"):
        save_revision(originals/"source.png",{**r,"guide":"none"},originals)


def test_image_ports_are_in_the_static_discovery_registry():
    from modules import MODULE_MAP
    from modiff.source_image_guidance import GUIDANCE_PORTS
    for module, action in (("modules.Image","Load"),("modules.MediaSource","ReadLocalMedia")):
        params = MODULE_MAP[module][action]["params"]
        for port,(label,kind) in GUIDANCE_PORTS.items():
            assert (params[port]["type"],params[port]["label"],params[port]["hidden"]) == (kind,label,True)
