"""Operator review, controlled import, restore and model-free sample contracts."""
from pathlib import Path

import pytest

from modiff.custom_extensions import ExtensionStore, python_node_files

SOURCE = '''from modiff.NodeBase import NodeBase
MODIFF_RUNTIME_ROLE = "data"
class Ink(NodeBase):
    label = "Ink"
    params = {
        "prompt": {"display":"input","type":"string","required":False},
        "text": {"type":"string","default":"hello","fallbackFor":"prompt"},
        "out": {"display":"output","type":"string"},
    }
    def execute(self, text, prompt=None):
        return {"out": (prompt or text).upper()}
'''


def test_wrong_fallback_is_rejected():
    with pytest.raises(ValueError, match="fallbackFor"):
        python_node_files(SOURCE.replace(':"prompt"', ':"out"').encode())


def test_review_candidate_lifetime_and_snapshot(tmp_path):
    from modiff.custom_review import Reviews, history, restore

    store = ExtensionStore(tmp_path / "custom")
    marker = tmp_path / "executed"
    source = SOURCE + f'\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n'
    reviews = Reviews()
    body = dict(kind="file", name="StudioInk", content=source)
    review = reviews.prepare(store, body)
    assert not marker.exists() and not store.list()
    reviews.cancel(review['token'])
    with pytest.raises(ValueError, match='expired'):
        reviews.publish(store, review['token'], review['module']['codeHash'])
    review = reviews.prepare(store, body)
    with pytest.raises(ValueError):
        reviews.publish(store, review['token'], 'wrong')
    assert not marker.exists() and not store.list()
    review = reviews.prepare(store, body)
    code = review['module']['codeHash']
    item = reviews.publish(store, review['token'], code)
    assert not marker.exists()
    with pytest.raises(ValueError, match="exists"):
        reviews.prepare(store, body)
    store.enable(item['name'], code_hash=code, consent=True)
    try:
        assert marker.exists()
        path = Path(item['path']) / 'main.py'
        path.write_text(SOURCE.replace('"out"', '"other"'))
        changed = store.inspect(item['name'])
        current = history(store, changed)
        assert current['previous']['main.py'] == source
        assert any("out" in issue for issue in current["conflicts"])
        with pytest.raises(ValueError, match='changed'):
            restore(store, item['name'], 'stale', code)
        restore(store, item['name'], changed['codeHash'], code)
        assert path.read_bytes() == source.encode()
        assert not store.inspect(item['name'])['enabled']
    finally:
        store.unload(item['name'])


@pytest.mark.parametrize("bad", ['category = {}', 'description = {"unsafe"}', 'params = {"field":{"default": b"not json"}}'])
def test_invalid_card_cannot_break_discovery(bad):
    content = SOURCE.replace("    def execute", f"    {bad}\n    def execute")
    with pytest.raises(ValueError):
        python_node_files(content.encode())


def test_metadata_usage_including_nested_saved_and_recovery_snapshots(tmp_path):
    import json
    from modiff.custom_review import _usage
    root = tmp_path / "user-workflows"
    root.mkdir()
    for i, (intent, module) in enumerate([("saved", "custom.Ink"), ("draft", "custom.Ink"), ("saved", "custom.Other")]):
        content = {"intent": intent, "title": "Example",
                   "snapshot": {"blocks": [{"nodes": [{"data": {"module": module, "action": "Test"}}]}]}}
        (root / f"{i}.json").write_text(json.dumps(content))
    (root / 'broken.json').write_text('{')
    summary = _usage(tmp_path, "custom.Ink")
    assert summary["incomplete"]
    assert summary["checked"] == 3
    assert sorted(e["intent"] for e in summary["matched"]) == ["draft", "saved"]
    assert all(e["actions"] == ["Test"] for e in summary["matched"])


def test_port_difference_preserves_relabels_and_blocks_new_requirements():
    from modiff.custom_review import conflicts
    from modiff.custom_extensions import _preview
    def declarations(source):
        return _preview(python_node_files(source.encode()))["nodes"]
    old = declarations(SOURCE)
    assert not list(conflicts(old, declarations(SOURCE.replace('"out": {', '"out": {"label":"Caption",'))))
    assert any("binding" in issue for issue in conflicts(old, declarations(SOURCE.replace('"fallbackFor":"prompt"', '"label":"Text"'))))
    assert any("value" in issue for issue in conflicts(old, declarations(SOURCE.replace('"default":"hello",', ''))))


def test_token_rejects_mismatched_dependencies_and_unapproved_import(tmp_path, monkeypatch):
    from modiff import custom_review
    reviews = custom_review.Reviews()
    store = ExtensionStore(tmp_path / 'custom')
    body = dict(kind='file', name='Ink', content=SOURCE)
    item = reviews.prepare(store, body)
    monkeypatch.setattr(custom_review, "dependencies", lambda files: [{"requirement":"new", "installed":"1", "status":"satisfied"}])
    with pytest.raises(ValueError, match="changed"):
        reviews.publish(store, item["token"], item["module"]["codeHash"])
    assert store.list() == []


def test_sample_receipts_are_bounded_and_typed():
    from modiff.custom_sample import _describe, _fixture
    for kind in ("audio", "video", "image"):
        report = _describe(_fixture(kind), {"type": kind})
        assert report["media"].startswith("data:")
        assert len(report["media"]) < 2000000
    for kind, value in (("bool", 0), ("int", True), ("float", "2"), ("string", _fixture("image")), ("video", [])):
        with pytest.raises(ValueError):
            _describe(value, {"type": kind})
    with pytest.raises(ValueError, match="smaller"):
        _describe("x" * 66000, {"type": "string"})


def test_concurrent_discovery_and_replacement_do_not_lose_other_approvals(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from modiff import custom_extensions as extensions
    root = tmp_path / "custom"
    replace = extensions.os.replace
    attempts = []

    def replace_with_contention(source, destination):
        attempts.append(destination)
        if len(attempts) < 3:
            error = PermissionError("Windows temporarily holds the file open")
            error.winerror = 5
            raise error
        replace(source, destination)

    monkeypatch.setattr(extensions.os, "replace", replace_with_contention)

    def update(index):
        store = ExtensionStore(root)
        store._save(f"Name{index}", {"enabled": False})
        return store._state()

    with ThreadPoolExecutor(4) as pool:
        states = list(pool.map(update, range(10)))
    assert len(attempts) == 12
    assert all(f"Name{index}" in state for index, state in enumerate(states))
    assert len(ExtensionStore(root)._state()) == 10
    assert not list(root.glob(".extensions-*"))


def test_reader_sizes_the_read_to_the_open_descriptor_and_rejects_changes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from modiff import custom_extensions as extensions
    file = tmp_path / "test.py"
    file.write_bytes(b"short")
    assert extensions._read_source(file) == b"short"
    with monkeypatch.context() as patch:
        patch.setattr(extensions.os, "fstat", lambda _: SimpleNamespace(st_size=2))
        with pytest.raises(ValueError, match="changed"):
            extensions._read_source(file)
