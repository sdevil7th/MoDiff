"""Read-only estimates for the configured model cache. Never grants deletion authority."""

from __future__ import annotations

import os
import re
import shutil
import stat
from collections import defaultdict
from pathlib import Path


def _drive(path: Path):
    # An empty installation may not have created its model cache yet.
    for candidate in (path, *path.parents):
        try:
            return candidate.stat().st_dev, shutil.disk_usage(candidate).free
        except FileNotFoundError:
            continue
        except OSError:
            break
    return None, None


def storage_capacity(cache: Path, data: Path) -> dict:
    cache_dev, cache_free = _drive(cache)
    data_dev, data_free = _drive(data)
    return {
        "cacheFreeBytes": cache_free,
        "dataFreeBytes": data_free,
        "sameDrive": cache_dev == data_dev if None not in (cache_dev, data_dev) else None,
    }


def inspect_model_storage(root: Path, *, max_entries: int = 100_000) -> dict:
    """Count known regular model files once, skipping links and transient writes.

    Hub blob names identify *candidates* for deduplication. Reading the bytes of
    very large checkpoints during a UI request would block real workloads.
    Windows may store ordinary files directly under snapshots instead.
    """
    total = 0
    partial = False
    seen = set()
    indexed = set()
    groups = defaultdict(lambda: defaultdict(set))
    scanned = 0

    def entries(folder: Path):
        nonlocal partial, scanned
        if scanned >= max_entries:
            partial = True
            return
        try:
            with os.scandir(folder) as iterator:
                for entry in iterator:
                    scanned += 1
                    if scanned > max_entries:
                        partial = True
                        return
                    try:
                        info = entry.stat(follow_symlinks=False)
                        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            continue
                        if os.name == "nt":
                            # DirEntry.stat() has no file index on Windows.
                            info = os.stat(entry.path, follow_symlinks=False)
                        yield entry, info
                    except OSError:
                        partial = True
        except FileNotFoundError:
            if folder != root:
                partial = True
        except OSError:
            partial = True

    def visit(folder: Path, repo: str, *, blobs: bool, depth=0):
        nonlocal partial, total
        for entry, info in entries(folder):
            if stat.S_ISDIR(info.st_mode) and not blobs:
                if depth >= 12:
                    partial = True
                else:
                    visit(Path(entry.path), repo, blobs=False, depth=depth + 1)
            if not stat.S_ISREG(info.st_mode) or entry.name.endswith(".incomplete"):
                continue
            indexed.add(repo)
            key = (info.st_dev, info.st_ino) if info.st_ino else entry.path
            if key not in seen:
                total += info.st_size
                seen.add(key)
            if blobs and info.st_size and re.fullmatch(r"[0-9a-f]{64}", entry.name):
                groups[entry.name, info.st_size][key].add(repo)

    for directory, meta in entries(root):
        if not stat.S_ISDIR(meta.st_mode) or not directory.name.startswith("models--"):
            continue
        repo = directory.name.removeprefix("models--").replace("--", "/")
        if not re.fullmatch(r"[\w.-]{1,96}(?:/[\w.-]{1,96})?", repo):
            partial = True
            continue
        for subdir, info in entries(Path(directory.path)):
            if stat.S_ISDIR(info.st_mode) and subdir.name in ("blobs", "snapshots"):
                visit(Path(subdir.path), repo, blobs=subdir.name == "blobs")

    duplicate_bytes = 0
    repos = set()
    for (_, size), copies in groups.items():
        if len(copies) > 1:
            duplicate_bytes += size * (len(copies) - 1)
            for owners in copies.values():
                repos.update(owners)
    return {
        "indexedBytes": total,
        "indexedRepos": sorted(indexed),
        "possibleDuplicateBytes": duplicate_bytes,
        "possibleDuplicateRepos": sorted(repos),
        "partial": partial,
    }
