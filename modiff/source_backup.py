"""Transfer a single editable source and its original media between MoDiff installations."""

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from modiff.path_identifiers import resolve_data_path_identifier
from modiff.source_edits import publish_original, revision_record


BACKUP_LIMIT = 512 * 1024**2
_PRIMARY = {"image": "image.png", "audio": "sound.wav", "video": "clip.mp4"}
_EXTRA = {
    "image": {"mask.png", "guide.png", "pose.png", "depth.png", "layout.json"} | {f"region{i}.png" for i in range(8)},
    "audio": {"selected_sound.wav", "remaining_sound.wav", "melody_audio.wav", "reference_audio.wav", "edited_speech.wav", "sound_layer.wav"},
    "video": {"mask.mkv", "guide.mkv", "first.png", "last.png", "pose.mp4", "face.mp4", "shot-plan.json"},
}
_MEDIA = {
    "png",
    "jpg",
    "jpeg",
    "webp",
    "avif",
    "gif",
    "bmp",
    "ico",
    "tif",
    "tiff",
    "mp4",
    "m4v",
    "mov",
    "webm",
    "mkv",
    "avi",
    "mpeg",
    "mpg",
    "ts",
    "mts",
    "m2ts",
    "wmv",
    "flv",
    "wav",
    "wave",
    "bwf",
    "aif",
    "aiff",
    "flac",
    "mp3",
    "m4a",
    "aac",
    "ogg",
    "oga",
    "opus",
    "wma",
}


def _inventory(record):
    if not isinstance(record, dict) or not isinstance(record.get("recipe"), dict):
        raise ValueError("The backup needs a saved edit recipe.")
    r = record["recipe"]
    kind = r.get("kind")
    parts = re.fullmatch(r"@data/source-edits/([0-9a-f]{32})/([a-z0-9.]+)", str(record.get("file")))
    if not parts or r.get("version") != 1 or kind not in _PRIMARY or parts[2] != _PRIMARY[kind]:
        raise ValueError("Unknown backup or source version.")
    base = "source-edits/" + parts[1] + "/"
    files = {base + parts[2], base + "edit.json"}
    allowed_outputs = _EXTRA[kind]
    if kind == "video" and record.get("referenceSamples"):
        from modiff.source_video_anchors import MAX_REFERENCES, reference_filename

        samples = record["referenceSamples"]
        if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_REFERENCES:
            raise ValueError("Invalid source reference list in backup.")
        references = {reference_filename(i) for i in range(len(samples))}
        if not {Path(name).stem for name in references}.issubset(record["outputs"]):
            raise ValueError("The backup is missing a reference frame.")
        allowed_outputs = allowed_outputs | references
    for key, identifier in record["outputs"].items():
        name = str(identifier).split("/")[-1]
        if name not in allowed_outputs or key != Path(name).stem or identifier != "@data/" + base + name:
            raise ValueError("Invalid source output in the backup.")
        files.add(base + name)
    originals = [record.get("source"), r.get("guideSource")]
    if kind == "video" and "speechGuide" in r:
        guide = r["speechGuide"]
        if not isinstance(guide, dict) or not isinstance(guide.get("file"), str):
            raise ValueError("The backup is missing the driving recording.")
        originals.append(guide["file"])
    if kind == "video" and "performanceClips" in r:
        clips = r["performanceClips"]
        if not isinstance(clips, dict) or set(clips) != {"pose", "face"} or not {"pose", "face"}.issubset(record["outputs"]):
            raise ValueError("The backup is missing a performance guide.")
        originals.extend(clips.values())
    if kind == "video" and "performerKeys" in r and not {"pose", "face"}.issubset(record["outputs"]):
        raise ValueError("The backup is missing an authored performance guide.")
    if kind == "image":
        originals.append(r.get("poseSource"))
        for stroke in r.get("strokes", []):
            if not isinstance(stroke, dict):
                raise ValueError("Invalid drawing stroke in the backup.")
            if stroke.get("tool") == "accepted-mask-v1":
                if not isinstance(stroke.get("file"), str) or not stroke["file"]:
                    raise ValueError("Missing accepted selection file.")
                originals.append(stroke["file"])
        if r.get("depth"):
            originals.append(r["depth"]["file"])
        for image_set in ("references", "controlStack"):
            originals.extend(item["file"] for item in r.get(image_set, []))
    if kind == "audio" and "audioGuidance" in r:
        from modiff.source_audio_guidance import audio_attachments

        originals.extend(item[key] for item, key in audio_attachments(r["audioGuidance"]))
    for region in r.get("videoRegions" if kind == "video" else "regions", []):
        if not isinstance(region, dict):
            raise ValueError("Invalid source region in the backup.")
        originals.append(region.get("maskSource"))
    for group in ("stills", "soundLayers"):
        for item in r.get(group, []):
            originals.append(item["file"])
    for original in filter(None, originals):
        match = re.fullmatch(r"@data/(source-originals/[0-9a-f]{64}\.([a-z0-9]+))", original)
        if not match or match[2] not in _MEDIA:
            raise ValueError("This source references media outside its stored originals.")
        files.add(match[1])
    if len(files) > 128:
        raise ValueError("Too many files in the source backup.")
    return base, files


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_backup(source, root, destination):
    record = revision_record(source, root)
    base, names = _inventory(record)
    files = {n: resolve_data_path_identifier("@data/" + n, root) for n in names}
    if sum(p.stat().st_size for p in files.values()) > BACKUP_LIMIT - 1024**2:
        raise ValueError("Source backup exceeds 512 MiB. Back up the source directories together.")
    manifest = {"version": 1, "edit": base + "edit.json", "files": {}}
    with ZipFile(destination, "w", compression=ZIP_STORED) as backup:
        for name, path in sorted(files.items()):
            if not path.is_file() or path != Path(root).resolve() / name:
                raise ValueError("A source backup file is missing or was relocated.")
            manifest["files"][name] = _digest(path)
            backup.write(path, name)
        backup.writestr("source.json", json.dumps(manifest, sort_keys=True))


def restore_backup(archive, root, *, accepted_kinds):
    root = Path(root).resolve()
    if archive.stat().st_size > BACKUP_LIMIT:
        raise ValueError("Source backup exceeds 512 MiB.")
    try:
        with ZipFile(archive) as backup, TemporaryDirectory(dir=root) as temp:
            items = backup.infolist()
            if (
                len(items) > 129
                or len({f.filename for f in items}) != len(items)
                or sum(f.file_size for f in items) > BACKUP_LIMIT
                or any(f.compress_type != ZIP_STORED or f.flag_bits & 1 for f in items)
            ):
                raise ValueError("Unsupported source backup.")
            if backup.getinfo("source.json").file_size > 32768:
                raise ValueError("Invalid backup manifest.")
            manifest = json.loads(backup.read("source.json"))
            edit = manifest["edit"]
            if (
                manifest["version"] != 1
                or not re.fullmatch(r"source-edits/[0-9a-f]{32}/edit\.json", edit)
                or backup.getinfo(edit).file_size > 3_000_000
            ):
                raise ValueError("Invalid backup recipe.")
            record = json.loads(backup.read(edit))
            base, names = _inventory(record)
            if record["recipe"]["kind"] not in accepted_kinds:
                raise ValueError("Choose a backup that matches this media source.")
            if (
                edit != base + "edit.json"
                or set(manifest["files"]) != names
                or set(backup.namelist()) != names | {"source.json"}
            ):
                raise ValueError("The backup file list does not match its recipe.")
            staged = Path(temp)
            for name in sorted(names):
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with backup.open(name) as entry, path.open("xb") as out:
                    while data := entry.read(1024 * 1024):
                        out.write(data)
                digest = _digest(path)
                if digest != manifest["files"][name] or (name.startswith("source-originals/") and digest != path.stem):
                    raise ValueError("A file in the backup failed its content check.")
            # Publish verified content-addressed blobs first, then publish the
            # complete revision in one rename. Concurrent imports share blobs.
            original_dir = resolve_data_path_identifier("@data/source-originals", root)
            if original_dir != root / "source-originals":
                raise ValueError("The source storage directory was relocated.")
            original_dir.mkdir(exist_ok=True)
            for path in (staged / "source-originals").glob("*"):
                publish_original(path, original_dir / path.name)
            final = resolve_data_path_identifier("@data/" + base.rstrip("/"), root)
            if final != root / base.rstrip("/"):
                raise ValueError("The revision directory was relocated.")
            final.parent.mkdir(exist_ok=True)
            try:
                (staged / base).rename(final)
            except OSError:
                if not final.is_dir():
                    raise
                expected = {Path(n).name for n in names if n.startswith(base)}
                if {p.name for p in final.iterdir()} != expected or any(
                    (final / name).resolve() != final / name or _digest(final / name) != manifest["files"][base + name]
                    for name in expected
                ):
                    raise ValueError("A different edit already uses this revision identifier.")
            return record["file"]
    except (BadZipFile, KeyError, TypeError, AttributeError, UnicodeDecodeError) as exc:
        raise ValueError("Choose a MoDiff editable source backup.") from exc
