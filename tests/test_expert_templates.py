"""Explicit evaluation templates stay out of the release and Gallery catalogues."""

from hashlib import sha256
from pathlib import Path

import pytest

from modiff import expert_templates as templates


@pytest.fixture
def active(monkeypatch):
    monkeypatch.setattr(templates, "selected_diffusers_evaluation_authoring_profile_ids",
                        lambda: ("ideogram-46-dev:direct",))


def test_exact_runtime_required_even_for_direct_open(tmp_path, monkeypatch):
    for profiles in ((), ("other:direct",)):
        monkeypatch.setattr(templates, "selected_diffusers_evaluation_authoring_profile_ids", lambda: profiles)
        assert templates.expert_templates(tmp_path) == []
        assert templates.expert_templates(tmp_path, "golden-hull-4k") is None


def test_only_exact_bundled_graphs_can_be_opened(tmp_path, active):
    cards = templates.expert_templates(tmp_path)
    assert [(c["id"], c["mode"]) for c in cards] == [
        ("first-light-on-the-lake-4k", "text_to_image"), ("golden-hull-4k", "edit_image")]
    for card in cards:
        assert not card.get("preview") and not card.get("source")
        assert card["repo"] == "ideogram-ai/Ideogram-4.6-dev"
        graph = templates.expert_templates(tmp_path, card["id"])
        action = "Generate" if card["mode"] == "text_to_image" else "Edit"
        params = next(n["data"]["params"] for n in graph["nodes"] if n["data"]["action"] == action)
        assert [params[k]["value"] for k in ("width", "height", "seed")] == [3840, 2160, 173]
        assert "jade water" not in params["prompt"]["value"]
    for key in ("", "../golden-hull-4k", "unknown", "golden-hull-4k.workflow.json"):
        assert templates.expert_templates(tmp_path, key) is None


def test_only_verified_local_source_is_bound(tmp_path, active, monkeypatch):
    name = "first-light-on-the-lake-4k"
    folder = tmp_path / "inputs" / "expert-templates"
    folder.mkdir(parents=True)
    source = folder / f"{name}.png"
    source.write_bytes(b"unrelated")
    def load_file():
        graph = templates.expert_templates(tmp_path, "golden-hull-4k")
        return next(n["data"]["params"]["file"].get("value") for n in graph["nodes"]
                    if n["data"]["action"] == "Load")
    monkeypatch.setitem(templates.PREVIEW_HASHES, name, sha256(b"exact").hexdigest())
    assert not load_file()
    source.write_bytes(b"exact")
    assert templates.expert_templates(tmp_path)[0]["preview"] == source.relative_to(tmp_path).as_posix()
    assert load_file() == [source.relative_to(tmp_path).as_posix()]
    source.unlink()
    assert not load_file()


def test_small_card_preview_never_supplies_edit_pixels(tmp_path, active, monkeypatch):
    slug = "first-light-on-the-lake-4k"
    folder = tmp_path / "inputs" / "expert-templates"
    folder.mkdir(parents=True)
    preview = folder / f"{slug}-preview.png"
    original = folder / f"{slug}.png"
    monkeypatch.setitem(templates.PREVIEW_HASHES, slug + "-preview", sha256(b"small").hexdigest())
    monkeypatch.setitem(templates.PREVIEW_HASHES, slug, sha256(b"large").hexdigest())
    preview.write_bytes(b"small")
    first, edit = templates.expert_templates(tmp_path)
    assert first["preview"] == preview.relative_to(tmp_path).as_posix()
    assert edit["source"] is None
    original.write_bytes(b"large")
    first, edit = templates.expert_templates(tmp_path)
    assert first["preview"] != edit["source"] == original.relative_to(tmp_path).as_posix()
    graph = templates.expert_templates(tmp_path, edit["id"])
    reader, = (n["data"] for n in graph["nodes"] if n["data"]["action"] == "Load")
    assert reader["params"]["file"]["value"] == [edit["source"]]
    preview.write_bytes(b"unrelated")
    assert templates.expert_templates(tmp_path)[0]["preview"] == edit["source"]


def test_path_boundary_and_graph_integrity(tmp_path, active, monkeypatch):
    root = tmp_path / "examples"
    root.mkdir()
    monkeypatch.setattr(templates, "EXAMPLES", root)
    path = root / "first-light-on-the-lake-4k.workflow.json"
    path.write_text('{"nodes":[]}')
    assert templates.expert_templates(tmp_path) == []
    assert templates.expert_templates(tmp_path, "first-light-on-the-lake-4k") is None
    assert templates.verified_bytes(root, Path("..") / "x", "0"*64) is None


def test_template_http_rejects_paths_and_duplicate_keys(tmp_path, active):
    import asyncio
    import json
    from types import SimpleNamespace

    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request
    from modiff.server import WebServer

    async def check():
        async def get(query):
            return await WebServer.expert_templates(
                SimpleNamespace(work_dir=tmp_path), make_mocked_request("GET", "/expert_templates" + query))
        response = await get("")
        assert response.headers["Cache-Control"] == "private, no-store"
        assert len(json.loads(response.body)) == 2
        assert "nodes" in json.loads((await get("?id=golden-hull-4k")).body)
        for query in ["?id=", "?id=../x", "?id=foo&id=bar", "?file=config.ini"]:
            with pytest.raises(web.HTTPBadRequest):
                await get(query)
        with pytest.raises(web.HTTPNotFound):
            await get("?id=missing")

    asyncio.run(check())
