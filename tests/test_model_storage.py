import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modiff.model_storage import inspect_model_storage


def blob(root, repo, payload=b"hello", *, key="a" * 64):
    path = root / ("models--team--" + repo) / "blobs" / key
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(payload)
    return path


def test_estimates_are_not_removal_advice(tmp_path):
    one = blob(tmp_path, "first")
    blob(tmp_path, "second")
    blob(tmp_path, "different-size", b"longer")
    blob(tmp_path, "third", key="b" * 64)
    blob(tmp_path, "third", key="bad-key.incomplete")
    alias = tmp_path / "models--team--alias" / "blobs" / one.name
    alias.parent.mkdir(parents=True)
    os.link(one, alias)
    dataset = tmp_path / "datasets--team--first" / "blobs" / "sample"
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b"gallery")
    before = set(tmp_path.rglob("*"))
    with patch.object(Path, "open", side_effect=AssertionError("must not open weight files")):
        result = inspect_model_storage(tmp_path)
    assert result["indexedBytes"] == 21
    assert result["indexedRepos"] == ["team/alias", "team/different-size", "team/first", "team/second", "team/third"]
    assert result["possibleDuplicateBytes"] == 5
    assert sorted(result["possibleDuplicateRepos"]) == ["team/alias", "team/first", "team/second"]
    assert result["partial"] is False
    assert set(tmp_path.rglob("*")) == before
    assert str(tmp_path) not in json.dumps(result)


def test_cache_limit_and_nonexistent_path(tmp_path):
    assert not inspect_model_storage(tmp_path / "missing")["indexedBytes"]
    assert not (tmp_path / "missing").exists()
    blob(tmp_path, "example")
    assert inspect_model_storage(tmp_path, max_entries=1)["partial"]


def test_windows_snapshot_and_symlink_boundaries(tmp_path):
    root = tmp_path / "cache"
    snapshots = root / "models--team--one" / "snapshots" / ("f" * 40) / "model"
    snapshots.mkdir(parents=True)
    (snapshots / "weights.bin").write_bytes(b"content")
    assert inspect_model_storage(root)["indexedBytes"] == 7
    other = blob(tmp_path / "outside", "private")
    try:
        (root / "models--team--escape").symlink_to(other.parent.parent, target_is_directory=True)
        (snapshots / "other").symlink_to(other)
    except OSError:
        pytest.skip("Cannot create test symlinks")
    assert inspect_model_storage(root)["indexedBytes"] == 7


def test_read_only_storage_endpoint_uses_configured_cache(tmp_path):
    from modiff.server import WebServer

    async def exercise():
        root = tmp_path / "cache"
        blob(root, "owned")
        other = tmp_path / "other"
        blob(other, "unrelated", b"123456")
        server = WebServer(modules={}, work_dir=str(tmp_path), data_dir=str(tmp_path))
        with patch("modiff.server.model_download_cache_root", return_value=root):
            res = await server.model_cache_storage(SimpleNamespace(query={"path": str(other)}))
            body = json.loads(res.text)
            assert body["indexedBytes"] == 5
            assert body["cacheFreeBytes"] > 0
            assert body["dataFreeBytes"] > 0
            assert isinstance(body["sameDrive"], bool)
            assert "path" not in body
            assert body["indexedRepos"] == ["team/owned"]
            blob(root, "added")
            with patch.object(server, "_refresh_model_indexes", side_effect=AssertionError("no global scan")):
                fresh = await server.model_cache_storage(SimpleNamespace(query={"refresh": "true"}))
            assert json.loads(fresh.text)["indexedRepos"] == ["team/added", "team/owned"]

    asyncio.run(exercise())
