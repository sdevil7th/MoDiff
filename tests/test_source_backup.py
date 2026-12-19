from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_backup import restore_backup, write_backup
from modiff.source_edits import revision_record, save_revision


def test_portable_source_preserves_pixels_originals_and_identifiers(tmp_path):
    first, second = (tmp_path / name for name in ("first", "second"))
    first.mkdir()
    second.mkdir()
    image = first / "original.png"
    Image.new("RGB", (21, 17), "navy").save(image)
    record = save_revision(image, {"version": 1, "kind": "image", "guide": "outline", "expand": {"left": 3}}, first)
    archive = tmp_path / "source.zip"
    write_backup(resolve_data_path_identifier(record["file"], first), first, archive)
    with pytest.raises(ValueError, match="matches this media"):
        restore_backup(archive, second, accepted_kinds={"audio"})
    assert not (second / "source-edits").exists()
    for _ in range(2):
        path = restore_backup(archive, second, accepted_kinds={"image"})
        assert path == record["file"]
    primary = resolve_data_path_identifier(path, second)
    assert revision_record(primary, second) == record
    for identifier in [path, record["source"], *record["outputs"].values()]:
        assert (
            resolve_data_path_identifier(identifier, first).read_bytes()
            == resolve_data_path_identifier(identifier, second).read_bytes()
        )
    primary.write_bytes(b"conflicting local edit")
    with pytest.raises(ValueError, match="already uses"):
        restore_backup(archive, second, accepted_kinds={"image"})
    assert primary.read_bytes() == b"conflicting local edit"


def test_invalid_backup_preserves_current_files(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    entry = save_revision(None, {"version": 1, "kind": "image", "width": 18, "height": 22}, first)
    archive, changed = tmp_path / "ok.zip", tmp_path / "changed.zip"
    write_backup(resolve_data_path_identifier(entry["file"], first), first, archive)
    with ZipFile(archive) as original, ZipFile(changed, "w") as edited:
        for name in original.namelist():
            edited.writestr(name, b"wrong bytes" if Path(name).name == "image.png" else original.read(name))
    with pytest.raises(ValueError, match="content check"):
        restore_backup(changed, second, accepted_kinds={"image"})
    assert list(second.iterdir()) == []
