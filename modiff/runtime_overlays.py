"""Security boundary for app-managed Python package overlays.

The functions in this module are deliberately standard-library only.  They
stage packages without mutating the running interpreter, serialize every
installer through one process- and OS-backed lease, and validate a completed overlay in
an isolated child interpreter before it can be promoted or activated.
"""

from __future__ import annotations

from dataclasses import dataclass
import ast
import base64
import configparser
import csv
from email.parser import BytesParser
from email.policy import default as email_policy
import hashlib
import importlib
import importlib.machinery
import importlib.util
from importlib import metadata
import json
import io
import os
from pathlib import Path
import platform
from pathlib import PurePosixPath
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
from typing import Any, Iterable
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener
import zipfile


PYPI_SIMPLE_INDEX = "https://pypi.org/simple"
_DIGEST_PREFIX = "sha256:"
MANAGED_ROOT = Path(
    os.environ.get("MODIFF_MANAGED_ROOT") or Path(__file__).resolve().parents[1] / ".modiff"
)
INSTALL_LEASE_PATH = MANAGED_ROOT / "optimizations" / "install.lock"
_INSTALL_LOCK = threading.Lock()
_ACTIVE_INSTALL: "InstallLease | None" = None
MAX_LOCKED_ARCHIVE_BYTES = 512 * 1024**2
MAX_LOCKED_ARCHIVE_TOTAL_BYTES = 2 * 1024**3
MAX_LOCKED_WHEEL_ENTRIES = 100_000
MAX_LOCKED_WHEEL_MEMBER_BYTES = 512 * 1024**2
MAX_LOCKED_WHEEL_TOTAL_BYTES = 2 * 1024**3
_VERIFIED_DIFFUSERS_PROVIDER: dict[str, Any] | None = None


class OverlayCancelled(RuntimeError):
    """Raised after the caller cancels an in-progress staging operation."""


class OverlayInstallBusy(RuntimeError):
    """Raised when another optional-runtime install owns the global lease."""


class OverlayStorageUnsafe(RuntimeError):
    """Raised when the managed lease/staging root fails containment checks."""


def ensure_managed_directory(path: Path, *, managed_root: Path = MANAGED_ROOT) -> Path:
    """Create/validate a directory chain without accepting links or reparse points."""

    root = Path(managed_root)
    root.mkdir(parents=True, exist_ok=True)
    root_info = root.lstat()
    if (
        not stat.S_ISDIR(root_info.st_mode)
        or stat.S_ISLNK(root_info.st_mode)
        or bool(
            getattr(root_info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
    ):
        raise RuntimeError("The managed runtime root is a link or reparse point.")
    trusted_root = root.resolve(strict=True)
    raw_path = Path(path)
    try:
        relative = raw_path.absolute().relative_to(root.absolute())
    except ValueError as exc:
        raise RuntimeError("The managed runtime directory escapes its root.") from exc
    current = root
    for part in relative.parts:
        current = current / part
        try:
            current.mkdir()
        except FileExistsError:
            pass
        info = current.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or stat.S_ISLNK(info.st_mode)
            or bool(
                getattr(info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            )
        ):
            raise RuntimeError("A managed runtime directory is a link or reparse point.")
        current.resolve(strict=True).relative_to(trusted_root)
    return current.resolve(strict=True)


def _managed_child(
    path: Path,
    parent: Path,
    *,
    managed_root: Path | None = None,
) -> tuple[Path, str]:
    """Return one validated direct-child name beneath an anchored parent."""

    raw_path = Path(path).absolute()
    raw_parent = Path(parent).absolute()
    if (
        raw_path.parent != raw_parent
        or raw_path.name in {"", ".", ".."}
        or len(raw_path.name) > 255
        or any(ord(character) < 32 or ord(character) == 127 for character in raw_path.name)
    ):
        raise OverlayStorageUnsafe("A managed runtime operation has an invalid child path.")
    try:
        trusted_parent = ensure_managed_directory(
            raw_parent,
            managed_root=MANAGED_ROOT if managed_root is None else managed_root,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise OverlayStorageUnsafe("A managed runtime parent directory is unsafe.") from exc
    return trusted_parent, raw_path.name


def _safe_directory_details(details: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(details.st_mode)
        and not stat.S_ISLNK(details.st_mode)
        and not bool(
            getattr(details, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
    )


def _windows_open_path(
    path: Path,
    *,
    directory: bool,
    writable: bool = False,
    write_attributes: bool = False,
) -> tuple[Any, tuple[int, int]]:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    desired_access = 0x00010000 | 0x00000080 | 0x00100000
    if write_attributes:
        desired_access |= 0x00000100  # FILE_WRITE_ATTRIBUTES
    if writable:
        desired_access |= 0x40000000  # GENERIC_WRITE
    if directory:
        desired_access |= 0x00000001 | 0x00000020  # FILE_LIST_DIRECTORY | FILE_TRAVERSE
    handle = kernel32.CreateFileW(
        str(path),
        desired_access,
        0x00000001 | 0x00000002 | 0x00000004,
        None,
        3,  # OPEN_EXISTING
        0x02000000 | 0x00200000,  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        None,
    )
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())

    class FILE_INFO(ctypes.Structure):
        _fields_ = [
            ("attributes", wintypes.DWORD),
            ("creation_low", wintypes.DWORD),
            ("creation_high", wintypes.DWORD),
            ("access_low", wintypes.DWORD),
            ("access_high", wintypes.DWORD),
            ("write_low", wintypes.DWORD),
            ("write_high", wintypes.DWORD),
            ("volume_serial", wintypes.DWORD),
            ("size_high", wintypes.DWORD),
            ("size_low", wintypes.DWORD),
            ("links", wintypes.DWORD),
            ("index_high", wintypes.DWORD),
            ("index_low", wintypes.DWORD),
        ]

    kernel32.GetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.POINTER(FILE_INFO))
    kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    info = FILE_INFO()
    if not kernel32.GetFileInformationByHandle(handle, ctypes.byref(info)):
        error = ctypes.get_last_error()
        kernel32.CloseHandle(handle)
        raise ctypes.WinError(error)
    is_directory = bool(info.attributes & 0x00000010)
    is_reparse = bool(info.attributes & 0x00000400)
    if is_directory != directory or is_reparse or (not directory and info.links != 1):
        kernel32.CloseHandle(handle)
        raise OverlayStorageUnsafe("A managed runtime entry is not an exact regular path.")
    identity = (int(info.volume_serial), (int(info.index_high) << 32) | int(info.index_low))
    return handle, identity


def _windows_close_handle(handle: Any) -> None:
    import ctypes
    from ctypes import wintypes

    if handle is not None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(handle)


def _windows_rename_directory(
    source: Path,
    destination: Path,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    import ctypes
    from ctypes import wintypes

    source_handle = parent_handle = destination_handle = None
    try:
        source_handle, source_identity = _windows_open_path(source, directory=True)
        if expected_identity is not None and source_identity != expected_identity:
            raise OverlayStorageUnsafe("The staged runtime directory changed identity.")
        parent_handle, _ = _windows_open_path(destination.parent, directory=True)
        handle_destination = _windows_final_path(parent_handle) / destination.name
        try:
            handle_destination.lstat()
        except FileNotFoundError:
            pass
        else:
            raise OverlayStorageUnsafe("A managed runtime promotion target already exists.")

        destination_name = str(handle_destination)
        name_length = len(destination_name)

        class FILE_RENAME_INFO_EX(ctypes.Structure):
            _fields_ = [
                ("flags", wintypes.DWORD),
                ("root", wintypes.HANDLE),
                ("name_bytes", wintypes.DWORD),
                ("name", wintypes.WCHAR * (name_length + 1)),
            ]

        rename = FILE_RENAME_INFO_EX()
        rename.flags = 0x00000002  # FILE_RENAME_FLAG_WRITE_THROUGH
        rename.root = None
        rename.name_bytes = len(destination_name.encode("utf-16-le"))
        rename.name = destination_name
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.SetFileInformationByHandle.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        kernel32.SetFileInformationByHandle.restype = wintypes.BOOL
        if not kernel32.SetFileInformationByHandle(
            source_handle,
            22,  # FileRenameInfoEx
            ctypes.byref(rename),
            FILE_RENAME_INFO_EX.name.offset + rename.name_bytes,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        destination_handle, destination_identity = _windows_open_path(
            handle_destination,
            directory=True,
        )
        if destination_identity != source_identity:
            raise OverlayStorageUnsafe("The promoted runtime directory changed identity.")
    finally:
        _windows_close_handle(destination_handle)
        _windows_close_handle(parent_handle)
        _windows_close_handle(source_handle)


def _posix_open_directory(path: str | Path, *, directory_fd: int | None = None) -> int:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    return os.open(path, flags, dir_fd=directory_fd)


def _posix_rename_noreplace(
    source_parent_fd: int,
    source_name: str,
    destination_parent_fd: int,
    destination_name: str,
) -> None:
    import ctypes

    library = ctypes.CDLL(None, use_errno=True)
    source = os.fsencode(source_name)
    destination = os.fsencode(destination_name)
    if sys.platform.startswith("linux") and hasattr(library, "renameat2"):
        operation = library.renameat2
        flag = 1  # RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(library, "renameatx_np"):
        operation = library.renameatx_np
        flag = 0x00000004  # RENAME_EXCL
    else:
        raise OverlayStorageUnsafe(
            "This platform lacks the required exclusive handle-relative rename primitive."
        )
    operation.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    operation.restype = ctypes.c_int
    if operation(
        source_parent_fd,
        source,
        destination_parent_fd,
        destination,
        flag,
    ) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination_name)


def _posix_rename_directory(
    source: Path,
    destination: Path,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    source_parent_fd = destination_parent_fd = source_fd = None
    try:
        source_parent_fd = _posix_open_directory(source.parent)
        destination_parent_fd = _posix_open_directory(destination.parent)
        source_fd = _posix_open_directory(source.name, directory_fd=source_parent_fd)
        source_details = os.fstat(source_fd)
        named_details = os.stat(source.name, dir_fd=source_parent_fd, follow_symlinks=False)
        if (
            not _safe_directory_details(source_details)
            or (
                expected_identity is not None
                and (source_details.st_dev, source_details.st_ino) != expected_identity
            )
            or (source_details.st_dev, source_details.st_ino)
            != (named_details.st_dev, named_details.st_ino)
        ):
            raise OverlayStorageUnsafe("The staged runtime directory changed identity.")
        try:
            os.stat(destination.name, dir_fd=destination_parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise OverlayStorageUnsafe("A managed runtime promotion target already exists.")
        _posix_rename_noreplace(
            source_parent_fd,
            source.name,
            destination_parent_fd,
            destination.name,
        )
        promoted = os.stat(destination.name, dir_fd=destination_parent_fd, follow_symlinks=False)
        if (source_details.st_dev, source_details.st_ino) != (promoted.st_dev, promoted.st_ino):
            raise OverlayStorageUnsafe("The promoted runtime directory changed identity.")
        os.fsync(destination_parent_fd)
        if source_parent_fd != destination_parent_fd:
            os.fsync(source_parent_fd)
    finally:
        for descriptor in (source_fd, destination_parent_fd, source_parent_fd):
            if descriptor is not None:
                os.close(descriptor)


def managed_directory_identity(path: Path) -> tuple[int, int]:
    """Capture the filesystem identity of one safe managed directory."""

    trusted_parent, name = _managed_child(path, path.parent)
    anchored = trusted_parent / name
    if os.name == "nt":
        handle = None
        try:
            handle, identity = _windows_open_path(anchored, directory=True)
            return identity
        finally:
            _windows_close_handle(handle)
    parent_descriptor = descriptor = None
    try:
        parent_descriptor = _posix_open_directory(trusted_parent)
        descriptor = _posix_open_directory(name, directory_fd=parent_descriptor)
        details = os.fstat(descriptor)
        return int(details.st_dev), int(details.st_ino)
    finally:
        for opened in (descriptor, parent_descriptor):
            if opened is not None:
                os.close(opened)


def flush_managed_directory(path: Path, *, managed_root: Path | None = None) -> None:
    """Durably flush metadata changes for one exact managed directory."""

    try:
        anchored = ensure_managed_directory(
            path,
            managed_root=MANAGED_ROOT if managed_root is None else managed_root,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise OverlayStorageUnsafe("The managed directory flush target is unsafe.") from exc
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        handle = None
        try:
            handle, _ = _windows_open_path(anchored, directory=True, writable=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.FlushFileBuffers.argtypes = (wintypes.HANDLE,)
            kernel32.FlushFileBuffers.restype = wintypes.BOOL
            if not kernel32.FlushFileBuffers(handle):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _windows_close_handle(handle)
        return
    descriptor = None
    try:
        descriptor = _posix_open_directory(anchored)
        os.fsync(descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def promote_managed_directory(
    source: Path,
    destination: Path,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    """Move one exact managed directory without replacing an existing target."""

    source_parent, source_name = _managed_child(source, source.parent)
    destination_parent, destination_name = _managed_child(destination, destination.parent)
    anchored_source = source_parent / source_name
    anchored_destination = destination_parent / destination_name
    try:
        if os.name == "nt":
            _windows_rename_directory(
                anchored_source,
                anchored_destination,
                expected_identity=expected_identity,
            )
        else:
            _posix_rename_directory(
                anchored_source,
                anchored_destination,
                expected_identity=expected_identity,
            )
    except OverlayStorageUnsafe:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise OverlayStorageUnsafe("The staged runtime directory could not be promoted safely.") from exc


def _posix_remove_contents(directory_fd: int) -> None:
    for name in os.listdir(directory_fd):
        details = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISDIR(details.st_mode) and not stat.S_ISLNK(details.st_mode):
            child_fd = _posix_open_directory(name, directory_fd=directory_fd)
            try:
                opened = os.fstat(child_fd)
                if (details.st_dev, details.st_ino) != (opened.st_dev, opened.st_ino):
                    raise OverlayStorageUnsafe("A managed cleanup directory changed identity.")
                _posix_remove_contents(child_fd)
                current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
                    raise OverlayStorageUnsafe("A managed cleanup directory changed identity.")
                os.rmdir(name, dir_fd=directory_fd)
            finally:
                os.close(child_fd)
        else:
            os.unlink(name, dir_fd=directory_fd)


def _windows_final_path(handle: Any) -> Path:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetFinalPathNameByHandleW.argtypes = (
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    )
    kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    size = kernel32.GetFinalPathNameByHandleW(handle, None, 0, 0)
    if not size or size > 32768:
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_unicode_buffer(size)
    written = kernel32.GetFinalPathNameByHandleW(handle, buffer, size, 0)
    if not written or written >= size:
        raise ctypes.WinError(ctypes.get_last_error())
    return Path(buffer.value)


def _windows_delete_handle(handle: Any) -> None:
    import ctypes
    from ctypes import wintypes

    class FILE_DISPOSITION_INFO_EX(ctypes.Structure):
        _fields_ = [("flags", wintypes.DWORD)]

    disposition = FILE_DISPOSITION_INFO_EX(0x00000001 | 0x00000002 | 0x00000010)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetFileInformationByHandle.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel32.SetFileInformationByHandle.restype = wintypes.BOOL
    if not kernel32.SetFileInformationByHandle(
        handle,
        21,  # FileDispositionInfoEx
        ctypes.byref(disposition),
        ctypes.sizeof(disposition),
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def _windows_remove_contents(directory_handle: Any) -> None:
    directory = _windows_final_path(directory_handle)
    with os.scandir(directory) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        child = directory / name
        child_details = child.lstat()
        is_directory = stat.S_ISDIR(child_details.st_mode)
        child_handle = None
        try:
            child_handle, _ = _windows_open_path(child, directory=is_directory)
            if is_directory:
                _windows_remove_contents(child_handle)
            _windows_delete_handle(child_handle)
        finally:
            _windows_close_handle(child_handle)


def remove_managed_directory(
    path: Path,
    *,
    parent: Path,
    expected_identity: tuple[int, int] | None = None,
) -> bool:
    """Quarantine and remove one exact direct-child directory without following links."""

    trusted_parent, name = _managed_child(path, parent)
    source = trusted_parent / name
    try:
        details = source.lstat()
    except FileNotFoundError:
        return False
    if not _safe_directory_details(details):
        raise OverlayStorageUnsafe("The managed cleanup target is not a regular directory.")
    quarantine = trusted_parent / f".cleanup-{uuid.uuid4().hex}"
    if os.name == "nt":
        _windows_rename_directory(
            source,
            quarantine,
            expected_identity=expected_identity,
        )
        handle = None
        try:
            handle, _ = _windows_open_path(quarantine, directory=True)
            _windows_remove_contents(handle)
            _windows_delete_handle(handle)
        finally:
            _windows_close_handle(handle)
        return True

    parent_fd = directory_fd = None
    try:
        parent_fd = _posix_open_directory(trusted_parent)
        directory_fd = _posix_open_directory(name, directory_fd=parent_fd)
        opened = os.fstat(directory_fd)
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)
            or (
                expected_identity is not None
                and (opened.st_dev, opened.st_ino) != expected_identity
            )
        ):
            raise OverlayStorageUnsafe("The managed cleanup target changed identity.")
        _posix_rename_noreplace(parent_fd, name, parent_fd, quarantine.name)
        quarantined = os.stat(quarantine.name, dir_fd=parent_fd, follow_symlinks=False)
        if (opened.st_dev, opened.st_ino) != (quarantined.st_dev, quarantined.st_ino):
            raise OverlayStorageUnsafe("The quarantined cleanup target changed identity.")
        _posix_remove_contents(directory_fd)
        quarantined = os.stat(quarantine.name, dir_fd=parent_fd, follow_symlinks=False)
        if (opened.st_dev, opened.st_ino) != (quarantined.st_dev, quarantined.st_ino):
            raise OverlayStorageUnsafe("The quarantined cleanup target changed identity.")
        os.rmdir(quarantine.name, dir_fd=parent_fd)
        return True
    except OverlayStorageUnsafe:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise OverlayStorageUnsafe("The managed runtime directory could not be removed safely.") from exc
    finally:
        for descriptor in (directory_fd, parent_fd):
            if descriptor is not None:
                os.close(descriptor)


def remove_managed_file(
    path: Path,
    *,
    parent: Path,
    managed_root: Path | None = None,
) -> bool:
    """Remove one exact regular direct-child file without following replacements."""

    trusted_parent, name = _managed_child(
        path,
        parent,
        managed_root=managed_root,
    )
    target = trusted_parent / name
    try:
        details = target.lstat()
    except FileNotFoundError:
        return False
    if (
        not stat.S_ISREG(details.st_mode)
        or stat.S_ISLNK(details.st_mode)
        or getattr(details, "st_nlink", 1) != 1
        or bool(
            getattr(details, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
    ):
        raise OverlayStorageUnsafe("The managed cleanup target is not a regular file.")
    if os.name == "nt":
        handle = None
        try:
            handle, _ = _windows_open_path(target, directory=False)
            _windows_delete_handle(handle)
            return True
        except OverlayStorageUnsafe:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise OverlayStorageUnsafe("The managed runtime file could not be removed safely.") from exc
        finally:
            _windows_close_handle(handle)

    parent_fd = target_fd = None
    try:
        parent_fd = _posix_open_directory(trusted_parent)
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        target_fd = os.open(name, flags, dir_fd=parent_fd)
        opened = os.fstat(target_fd)
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(opened.st_mode)
            or getattr(opened, "st_nlink", 1) != 1
            or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)
        ):
            raise OverlayStorageUnsafe("The managed cleanup file changed identity.")
        os.unlink(name, dir_fd=parent_fd)
        return True
    except OverlayStorageUnsafe:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise OverlayStorageUnsafe("The managed runtime file could not be removed safely.") from exc
    finally:
        for descriptor in (target_fd, parent_fd):
            if descriptor is not None:
                os.close(descriptor)


@dataclass
class InstallLease:
    """One authoritative process-local install and its running subprocess."""

    token: str
    owner_kind: str
    owner_id: str
    cancel_event: threading.Event
    process: subprocess.Popen | None = None
    lock_file: Any = None
    committed: bool = False
    staged_identity: tuple[int, int] | None = None


def _acquire_os_lock() -> Any:
    lock_file = None
    try:
        lock_parent = ensure_managed_directory(
            INSTALL_LEASE_PATH.parent,
            managed_root=MANAGED_ROOT,
        )
        lock_path = lock_parent / INSTALL_LEASE_PATH.name
        flags = os.O_RDWR | os.O_CREAT
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(lock_path, flags, 0o600)
        lock_file = os.fdopen(descriptor, "r+b", closefd=True)
        path_info = lock_path.lstat()
        file_info = os.fstat(lock_file.fileno())
        if (
            not stat.S_ISREG(path_info.st_mode)
            or stat.S_ISLNK(path_info.st_mode)
            or bool(
                getattr(path_info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            )
            or getattr(path_info, "st_nlink", 1) != 1
            or (path_info.st_dev, path_info.st_ino) != (file_info.st_dev, file_info.st_ino)
        ):
            raise OSError("The optional-runtime lease file is unsafe.")
        lock_path.resolve(strict=True).relative_to(lock_parent)
    except (OSError, RuntimeError, ValueError) as exc:
        if lock_file is not None:
            lock_file.close()
        raise OverlayStorageUnsafe("The optional-runtime lease path is unsafe.") from exc
    try:
        if os.name == "nt":
            import msvcrt

            if lock_file.seek(0, os.SEEK_END) == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, IOError) as exc:
        lock_file.close()
        raise OverlayInstallBusy("Another optional-runtime installation is already active.") from exc
    return lock_file


def _release_os_lock(lock_file: Any) -> None:
    if lock_file is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except (OSError, IOError):
        pass
    finally:
        lock_file.close()


def reserve_install(owner_kind: str, owner_id: str) -> InstallLease:
    """Reserve the one install slot before an HTTP handler returns ``202``."""

    global _ACTIVE_INSTALL
    kind = str(owner_kind or "").strip()
    identifier = str(owner_id or "").strip()
    if not kind or not identifier or len(kind) > 64 or len(identifier) > 256:
        raise ValueError("A bounded install owner kind and identifier are required.")
    with _INSTALL_LOCK:
        if _ACTIVE_INSTALL is not None:
            raise OverlayInstallBusy("Another optional-runtime installation is already active.")
        lock_file = _acquire_os_lock()
        lease = InstallLease(
            token=f"overlay-install-{uuid.uuid4().hex}",
            owner_kind=kind,
            owner_id=identifier,
            cancel_event=threading.Event(),
            lock_file=lock_file,
        )
        _ACTIVE_INSTALL = lease
        return lease


def active_install() -> dict[str, str] | None:
    with _INSTALL_LOCK:
        if _ACTIVE_INSTALL is None:
            return None
        return {
            "token": _ACTIVE_INSTALL.token,
            "ownerKind": _ACTIVE_INSTALL.owner_kind,
            "ownerId": _ACTIVE_INSTALL.owner_id,
        }


def cancel_install(token: str) -> bool:
    """Signal cancellation and terminate the exact child process, if running."""

    with _INSTALL_LOCK:
        lease = _ACTIVE_INSTALL
        if lease is None or lease.token != token or lease.committed:
            return False
        lease.cancel_event.set()
        process = lease.process
    if process is not None:
        _terminate_process(process)
    return True


def release_install(lease: InstallLease) -> None:
    global _ACTIVE_INSTALL
    with _INSTALL_LOCK:
        if _ACTIVE_INSTALL is lease:
            _ACTIVE_INSTALL = None
        lease.process = None
        lock_file = lease.lock_file
        lease.lock_file = None
    _release_os_lock(lock_file)


def promote_staged_environment(lease: InstallLease, staged: Path, destination: Path) -> None:
    """Atomically commit only while the exact uncancelled lease is authoritative."""

    with _INSTALL_LOCK:
        if _ACTIVE_INSTALL is not lease or lease.cancel_event.is_set() or lease.committed:
            raise OverlayCancelled("Optional-runtime installation was cancelled before promotion.")
        promote_managed_directory(
            staged,
            destination,
            expected_identity=lease.staged_identity,
        )
        lease.committed = True


def _set_lease_process(lease: InstallLease, process: subprocess.Popen | None) -> None:
    with _INSTALL_LOCK:
        if _ACTIVE_INSTALL is not lease:
            if process is not None:
                _terminate_process(process)
            raise OverlayCancelled("The optional-runtime install lease is no longer active.")
        lease.process = process


def _terminate_process(process: subprocess.Popen) -> None:
    if os.name == "nt" and process.poll() is not None:
        return
    process_group = process.pid
    try:
        if os.name != "nt":
            os.killpg(process_group, signal.SIGTERM)
        else:
            system_root = Path(os.environ.get("SystemRoot") or r"C:\Windows")
            taskkill = (system_root / "System32" / "taskkill.exe").resolve()
            subprocess.run(
                [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
                timeout=5,
            )
        process.wait(timeout=2)
    except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        if os.name != "nt":
            # The leader can exit while a child ignores SIGTERM. Always issue
            # the terminal signal to the original process group as well.
            os.killpg(process_group, signal.SIGKILL)
        else:
            if process.poll() is None:
                process.kill()
        if process.poll() is None:
            process.wait(timeout=2)
    except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
        pass


def sanitized_install_environment(site_packages: Path) -> dict[str, str]:
    """Return an install environment that cannot redirect the reviewed index."""

    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("PIP_", "UV_"))
        and key.upper() not in {"PYTHONPATH", "PYTHONHOME"}
    }
    environment.update(
        {
            "PIP_NO_INPUT": "1",
            "UV_NO_PROGRESS": "1",
            "UV_NO_CONFIG": "1",
            "MODIFF_STAGED_SITE_PACKAGES": str(site_packages),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return environment


def _stream_sha256(
    path: Path,
    *,
    maximum_bytes: int,
    cancel_event: threading.Event | None = None,
) -> tuple[str, int]:
    details = path.lstat()
    if (
        not stat.S_ISREG(details.st_mode)
        or stat.S_ISLNK(details.st_mode)
        or details.st_nlink != 1
        or bool(
            getattr(details, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
        or details.st_size > maximum_bytes
    ):
        raise RuntimeError("A locked optional-runtime artifact is unsafe or oversized.")
    hasher = hashlib.sha256()
    observed = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            if cancel_event is not None and cancel_event.is_set():
                raise OverlayCancelled("Optional-runtime artifact verification was cancelled.")
            observed += len(chunk)
            if observed > maximum_bytes:
                raise RuntimeError("A locked optional-runtime artifact exceeds its safe limit.")
            hasher.update(chunk)
    if observed != details.st_size:
        raise RuntimeError("A locked optional-runtime artifact changed while it was read.")
    return hasher.hexdigest(), observed


def locked_artifact_path(archive_root: Path, artifact: dict[str, Any]) -> Path:
    """Derive a contained cache path from a reviewed artifact lock."""

    digest = str(artifact.get("sha256") or "").lower()
    filename = str(artifact.get("filename") or "")
    if (
        len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or not filename
        or len(filename) > 256
        or Path(filename).name != filename
        or not filename.endswith(".whl")
    ):
        raise RuntimeError("The optional-runtime artifact lock is malformed.")
    root = archive_root.resolve(strict=True)
    candidate = (root / digest / filename).resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise RuntimeError("The optional-runtime artifact cache path escapes its root.") from exc
    return candidate


def cache_locked_artifacts(
    artifacts: Iterable[dict[str, Any]],
    archive_root: Path,
    *,
    lease: InstallLease,
) -> list[Path]:
    """Acquire exact catalog URLs into a hash-addressed cache under the lease."""

    archive_root.mkdir(parents=True, exist_ok=True)
    root_info = archive_root.lstat()
    if (
        not stat.S_ISDIR(root_info.st_mode)
        or stat.S_ISLNK(root_info.st_mode)
        or bool(
            getattr(root_info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
    ):
        raise RuntimeError("The optional-runtime artifact cache root is unsafe.")
    opener = build_opener(ProxyHandler({}), HTTPSHandler())
    cached: list[Path] = []
    total = 0
    for artifact in artifacts:
        if lease.cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime artifact acquisition was cancelled.")
        destination = locked_artifact_path(archive_root, artifact)
        expected_size = artifact.get("byteSize")
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size <= 0
            or expected_size > MAX_LOCKED_ARCHIVE_BYTES
        ):
            raise RuntimeError("The optional-runtime artifact size lock is malformed.")
        destination.parent.mkdir(parents=False, exist_ok=True)
        parent_info = destination.parent.lstat()
        if not stat.S_ISDIR(parent_info.st_mode) or stat.S_ISLNK(parent_info.st_mode):
            raise RuntimeError("The optional-runtime artifact cache directory is unsafe.")
        if destination.exists():
            observed_digest, observed_size = _stream_sha256(
                destination,
                maximum_bytes=MAX_LOCKED_ARCHIVE_BYTES,
                cancel_event=lease.cancel_event,
            )
            if observed_digest != artifact["sha256"] or observed_size != expected_size:
                raise RuntimeError("A cached optional-runtime artifact failed its catalog digest.")
            total += observed_size
            if total > MAX_LOCKED_ARCHIVE_TOTAL_BYTES:
                raise RuntimeError("The locked artifact set exceeds its reviewed size bound.")
            cached.append(destination)
            continue
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
        try:
            request = Request(
                str(artifact["url"]),
                headers={"User-Agent": "MoDiff optional-runtime artifact acquisition"},
            )
            with opener.open(request, timeout=15) as response, temporary.open("xb") as output:
                if response.geturl() != artifact["url"]:
                    raise RuntimeError("A locked artifact URL redirected outside its reviewed source.")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != expected_size:
                    raise RuntimeError("A locked optional-runtime artifact has an unexpected size.")
                hasher = hashlib.sha256()
                observed_size = 0
                while chunk := response.read(1024 * 1024):
                    if lease.cancel_event.is_set():
                        raise OverlayCancelled("Optional-runtime artifact acquisition was cancelled.")
                    observed_size += len(chunk)
                    if observed_size > MAX_LOCKED_ARCHIVE_BYTES:
                        raise RuntimeError("A locked optional-runtime artifact is oversized.")
                    output.write(chunk)
                    hasher.update(chunk)
                output.flush()
                os.fsync(output.fileno())
            if hasher.hexdigest() != artifact["sha256"] or observed_size != expected_size:
                raise RuntimeError("A downloaded optional-runtime artifact failed its catalog digest.")
            temporary.replace(destination)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        total += observed_size
        if total > MAX_LOCKED_ARCHIVE_TOTAL_BYTES:
            raise RuntimeError("The locked artifact set exceeds its reviewed size bound.")
        cached.append(destination)
    return cached


def _wheel_target_path(member_name: str) -> str:
    if (
        not member_name
        or len(member_name) > 1024
        or "\\" in member_name
        or any(ord(character) < 32 or ord(character) == 127 for character in member_name)
    ):
        raise RuntimeError("A locked wheel contains an invalid member path.")
    path = PurePosixPath(member_name)
    if (
        path.is_absolute()
        or len(path.parts) > 64
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise RuntimeError("A locked wheel contains a traversal path.")
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"{prefix}{index}" for prefix in ("COM", "LPT") for index in range(1, 10)
    }
    for part in path.parts:
        if (
            ":" in part
            or any(character in '<>"|?*' for character in part)
            or part.rstrip(" .") != part
            or part.split(".", 1)[0].upper() in reserved
        ):
            raise RuntimeError("A locked wheel contains a Windows-unsafe member path.")
    parts = list(path.parts)
    if parts[0].endswith(".data"):
        # Wheel archives commonly include explicit directory entries for the
        # ``.data`` root and its scheme before the authenticated files. Give
        # those inert markers deterministic internal targets while preserving
        # the normal Wheel mapping for actual scheme members.
        if len(parts) == 1:
            parts = [".modiff-wheel-data", parts[0]]
        elif len(parts) == 2 and parts[1] in {"purelib", "platlib", "scripts", "data"}:
            parts = [".modiff-wheel-data", *parts]
        elif len(parts) < 3 or parts[1] not in {"purelib", "platlib", "scripts", "data"}:
            raise RuntimeError("A locked wheel uses an unsupported data installation scheme.")
        else:
            # The owned uv --target installation maps standard Wheel data
            # members into that same overlay root. Keep the complete payload
            # in its authenticated seal; never install into sys.prefix.
            parts = (["bin"] if parts[1] == "scripts" else []) + parts[2:]
    if not parts:
        raise RuntimeError("A locked wheel member has no install target.")
    target = PurePosixPath(*parts).as_posix()
    if PurePosixPath(target).suffix.lower() == ".pth" or PurePosixPath(target).name.lower() in {
        "sitecustomize.py",
        "usercustomize.py",
    }:
        raise RuntimeError("A locked wheel contains a forbidden startup hook.")
    return target


def _validate_locked_wheel_record(
    body: bytes,
    archive_files: dict[str, tuple[str, int]],
    record_name: str,
) -> None:
    """Require RECORD to authenticate every file in the reviewed wheel once."""

    try:
        text = body.decode("utf-8", errors="strict")
        rows = csv.reader(io.StringIO(text, newline=""), strict=True)
        observed: set[str] = set()
        for row_count, row in enumerate(rows, start=1):
            if row_count > MAX_LOCKED_WHEEL_ENTRIES or len(row) != 3:
                raise RuntimeError("A locked wheel RECORD has an invalid row structure.")
            name, digest, size = row
            if not name or name in observed:
                raise RuntimeError("A locked wheel RECORD contains an invalid or duplicate path.")
            _wheel_target_path(name)
            observed.add(name)
            expected = archive_files.get(name)
            if expected is None:
                raise RuntimeError("A locked wheel RECORD names a file outside the wheel archive.")
            if name == record_name:
                if digest or size:
                    raise RuntimeError("A locked wheel RECORD must leave its own digest and size empty.")
                continue
            expected_digest, expected_size = expected
            encoded_digest = base64.urlsafe_b64encode(bytes.fromhex(expected_digest)).rstrip(b"=").decode("ascii")
            if digest != f"sha256={encoded_digest}" or size != str(expected_size):
                raise RuntimeError("A locked wheel RECORD does not match its archived file bytes.")
    except (csv.Error, UnicodeDecodeError) as exc:
        raise RuntimeError("A locked wheel RECORD is not valid bounded UTF-8 CSV.") from exc
    if observed != set(archive_files):
        raise RuntimeError("A locked wheel RECORD does not cover every archived file exactly once.")


def _expanded_wheel_filename_tags(filename_parts: list[str]) -> set[str]:
    components = [part.split(".") for part in filename_parts[-3:]]
    if any(
        not values
        or len(values) > 16
        or any(
            not value
            or len(value) > 64
            or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for character in value)
            for value in values
        )
        for values in components
    ):
        raise RuntimeError("A locked wheel filename contains invalid compatibility tags.")
    tags = {
        f"{python_tag}-{abi_tag}-{platform_tag}"
        for python_tag in components[0]
        for abi_tag in components[1]
        for platform_tag in components[2]
    }
    if not tags or len(tags) > 256:
        raise RuntimeError("A locked wheel filename contains too many compatibility tags.")
    return tags


def locked_artifact_file_seal(
    artifacts: Iterable[dict[str, Any]],
    archive_root: Path,
    *,
    lease: InstallLease | None = None,
) -> dict[str, str]:
    """Authenticate wheel archives and derive their exact extracted file seal."""

    root = archive_root.resolve(strict=True)
    expected_files: dict[str, str] = {}
    casefolded: set[str] = set()
    total_archive_bytes = 0
    total_member_bytes = 0
    entries = 0
    seen_distributions: set[str] = set()
    for artifact in artifacts:
        if lease is not None and lease.cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime artifact verification was cancelled.")
        archive = locked_artifact_path(root, artifact)
        archive.resolve(strict=True).relative_to(root)
        observed_digest, observed_size = _stream_sha256(
            archive,
            maximum_bytes=MAX_LOCKED_ARCHIVE_BYTES,
            cancel_event=lease.cancel_event if lease is not None else None,
        )
        total_archive_bytes += observed_size
        if (
            total_archive_bytes > MAX_LOCKED_ARCHIVE_TOTAL_BYTES
            or observed_digest != artifact.get("sha256")
            or observed_size != artifact.get("byteSize")
        ):
            raise RuntimeError("A locked wheel archive failed its catalog identity.")
        filename_parts = str(artifact.get("filename") or "").removesuffix(".whl").split("-")
        distribution = _normalized_distribution(artifact.get("distribution"))
        version = str(artifact.get("version") or "")
        if (
            len(filename_parts) < 5
            or _normalized_distribution(filename_parts[0]) != distribution
            or filename_parts[1] != version
            or distribution in seen_distributions
        ):
            raise RuntimeError("A locked wheel filename does not match its reviewed project/version.")
        seen_distributions.add(distribution)
        metadata_documents: list[bytes] = []
        wheel_documents: list[bytes] = []
        record_targets: list[str] = []
        record_documents: list[bytes] = []
        archive_files: dict[str, tuple[str, int]] = {}
        metadata_parents: set[str] = set()
        try:
            wheel = zipfile.ZipFile(archive)
        except (OSError, zipfile.BadZipFile) as exc:
            raise RuntimeError("A locked optional-runtime artifact is not a valid wheel ZIP.") from exc
        with wheel:
            seen_archive_members: set[str] = set()
            for info in wheel.infolist():
                if lease is not None and lease.cancel_event.is_set():
                    raise OverlayCancelled("Optional-runtime artifact verification was cancelled.")
                entries += 1
                if entries > MAX_LOCKED_WHEEL_ENTRIES:
                    raise RuntimeError("The locked wheel set contains too many members.")
                target = _wheel_target_path(info.filename.rstrip("/"))
                folded = unicodedata.normalize("NFC", target).casefold()
                if target in seen_archive_members or folded in casefolded:
                    raise RuntimeError("The locked wheel set contains duplicate install targets.")
                seen_archive_members.add(target)
                mode = (info.external_attr >> 16) & 0xFFFF
                file_type = stat.S_IFMT(mode)
                expected_types = {0, stat.S_IFDIR} if info.is_dir() else {0, stat.S_IFREG}
                if stat.S_ISLNK(mode) or file_type not in expected_types:
                    raise RuntimeError("A locked wheel contains a non-regular member.")
                if info.is_dir():
                    continue
                casefolded.add(folded)
                if info.file_size > MAX_LOCKED_WHEEL_MEMBER_BYTES:
                    raise RuntimeError("A locked wheel member exceeds its safe size.")
                total_member_bytes += info.file_size
                if total_member_bytes > MAX_LOCKED_WHEEL_TOTAL_BYTES:
                    raise RuntimeError("The locked wheel set exceeds its extracted size bound.")
                hasher = hashlib.sha256()
                observed_member_size = 0
                bounded_document = (
                    bytearray()
                    if target.endswith(
                        (".dist-info/METADATA", ".dist-info/WHEEL", ".dist-info/RECORD")
                    )
                    else None
                )
                with wheel.open(info, "r") as source:
                    while chunk := source.read(1024 * 1024):
                        if lease is not None and lease.cancel_event.is_set():
                            raise OverlayCancelled(
                                "Optional-runtime artifact verification was cancelled."
                            )
                        observed_member_size += len(chunk)
                        if observed_member_size > info.file_size:
                            raise RuntimeError("A locked wheel member expanded beyond its declared size.")
                        hasher.update(chunk)
                        if bounded_document is not None:
                            document_limit = (
                                4 * 1024 * 1024
                                if target.endswith(".dist-info/RECORD")
                                else 2 * 1024 * 1024
                            )
                            if len(bounded_document) + len(chunk) > document_limit:
                                raise RuntimeError("A locked wheel metadata document is oversized.")
                            bounded_document.extend(chunk)
                if observed_member_size != info.file_size:
                    raise RuntimeError("A locked wheel member was truncated.")
                member_digest = hasher.hexdigest()
                expected_files[target] = member_digest
                archive_name = PurePosixPath(info.filename).as_posix()
                archive_files[archive_name] = (member_digest, observed_member_size)
                if target.endswith(".dist-info/METADATA"):
                    metadata_documents.append(bytes(bounded_document or b""))
                    metadata_parents.add(PurePosixPath(target).parent.as_posix())
                elif target.endswith(".dist-info/WHEEL"):
                    wheel_documents.append(bytes(bounded_document or b""))
                    metadata_parents.add(PurePosixPath(target).parent.as_posix())
                elif target.endswith(".dist-info/RECORD"):
                    record_targets.append(target)
                    record_documents.append(bytes(bounded_document or b""))
                    metadata_parents.add(PurePosixPath(target).parent.as_posix())
        if (
            len(metadata_documents) != 1
            or len(wheel_documents) != 1
            or len(record_targets) != 1
            or len(metadata_parents) != 1
        ):
            raise RuntimeError("A locked wheel must contain one matching METADATA, WHEEL, and RECORD.")
        _validate_locked_wheel_record(record_documents[0], archive_files, record_targets[0])
        dist_info_name = next(iter(metadata_parents)).removesuffix(".dist-info")
        if "-" not in dist_info_name:
            raise RuntimeError("A locked wheel has an invalid dist-info directory name.")
        dist_info_project, dist_info_version = dist_info_name.rsplit("-", 1)
        if (
            _normalized_distribution(dist_info_project) != distribution
            or dist_info_version != version
        ):
            raise RuntimeError("A locked wheel dist-info path does not match its catalog lock.")
        parsed_metadata = BytesParser(policy=email_policy).parsebytes(metadata_documents[0])
        if (
            _normalized_distribution(parsed_metadata.get("Name")) != distribution
            or str(parsed_metadata.get("Version") or "") != version
        ):
            raise RuntimeError("A locked wheel METADATA identity does not match its catalog lock.")
        parsed_wheel = BytesParser(policy=email_policy).parsebytes(wheel_documents[0])
        expected_wheel_tags = _expanded_wheel_filename_tags(filename_parts)
        wheel_tags = [str(value) for value in (parsed_wheel.get_all("Tag") or [])]
        if (
            not parsed_wheel.get("Wheel-Version")
            or str(parsed_wheel.get("Root-Is-Purelib") or "").lower()
            not in {"true", "false"}
            or len(wheel_tags) != len(set(wheel_tags))
            or set(wheel_tags) != expected_wheel_tags
        ):
            raise RuntimeError("A locked wheel has an invalid WHEEL identity document.")
    return dict(sorted(expected_files.items()))


def normalize_locked_wheel_install(
    site_packages: Path,
    artifacts: Iterable[dict[str, Any]],
    archive_root: Path,
    *,
    lease: InstallLease | None = None,
) -> None:
    """Remove bounded installer bookkeeping and restore authenticated RECORDs."""

    artifact_list = [dict(item) for item in artifacts]
    expected = locked_artifact_file_seal(artifact_list, archive_root, lease=lease)
    root = site_packages.resolve(strict=True)
    metadata_roots = {
        PurePosixPath(path).parent.as_posix()
        for path in expected
        if path.endswith(".dist-info/METADATA")
    }
    for metadata_root in metadata_roots:
        if lease is not None and lease.cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime normalization was cancelled.")
        for filename in ("INSTALLER", "direct_url.json", "REQUESTED", "uv_cache.json"):
            relative = f"{metadata_root}/{filename}"
            if relative in expected:
                continue
            candidate = root.joinpath(*PurePosixPath(relative).parts)
            try:
                details = candidate.lstat()
            except FileNotFoundError:
                continue
            if (
                not stat.S_ISREG(details.st_mode)
                or stat.S_ISLNK(details.st_mode)
                or bool(
                    getattr(details, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                )
            ):
                raise RuntimeError("An installer-generated receipt is not a safe regular file.")
            candidate.resolve(strict=True).relative_to(root)
            candidate.unlink()
    if ".lock" not in expected:
        lock_path = root / ".lock"
        try:
            lock_details = lock_path.lstat()
        except FileNotFoundError:
            pass
        else:
            if (
                not stat.S_ISREG(lock_details.st_mode)
                or stat.S_ISLNK(lock_details.st_mode)
                or getattr(lock_details, "st_nlink", 1) != 1
                or bool(
                    getattr(lock_details, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                )
            ):
                raise RuntimeError("The installer-generated overlay lock is not a safe regular file.")
            lock_path.resolve(strict=True).relative_to(root)
            lock_path.unlink()
    generated_scripts: set[str] = set()
    for artifact in artifact_list:
        if lease is not None and lease.cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime normalization was cancelled.")
        archive = locked_artifact_path(archive_root, artifact)
        with zipfile.ZipFile(archive) as wheel:
            for info in wheel.infolist():
                if lease is not None and lease.cancel_event.is_set():
                    raise OverlayCancelled("Optional-runtime normalization was cancelled.")
                if info.is_dir():
                    continue
                target = _wheel_target_path(info.filename)
                if target.endswith(".dist-info/entry_points.txt"):
                    if info.file_size > 2 * 1024 * 1024:
                        raise RuntimeError("A locked wheel entry-point document is oversized.")
                    parser = configparser.ConfigParser(interpolation=None, strict=True)
                    parser.optionxform = str
                    try:
                        parser.read_string(wheel.read(info).decode("utf-8"))
                    except (UnicodeDecodeError, configparser.Error) as exc:
                        raise RuntimeError("A locked wheel has invalid entry-point metadata.") from exc
                    for section in ("console_scripts", "gui_scripts"):
                        if not parser.has_section(section):
                            continue
                        for script_name in parser.options(section):
                            if (
                                not script_name
                                or len(script_name) > 128
                                or any(
                                    character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
                                    for character in script_name
                                )
                            ):
                                raise RuntimeError("A locked wheel has an unsafe entry-point name.")
                            generated_scripts.add(script_name)
                if not target.endswith(".dist-info/RECORD"):
                    continue
                if info.file_size > 4 * 1024 * 1024:
                    raise RuntimeError("A locked wheel RECORD is oversized.")
                body = wheel.read(info)
                if hashlib.sha256(body).hexdigest() != expected[target]:
                    raise RuntimeError("A locked wheel RECORD failed its archive identity.")
                destination = root.joinpath(*PurePosixPath(target).parts)
                destination.parent.resolve(strict=True).relative_to(root)
                try:
                    details = destination.lstat()
                    if not stat.S_ISREG(details.st_mode) or stat.S_ISLNK(details.st_mode):
                        raise RuntimeError("An installed wheel RECORD is not a regular file.")
                except FileNotFoundError:
                    pass
                temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
                try:
                    with temporary.open("xb") as output:
                        output.write(body)
                        output.flush()
                        os.fsync(output.fileno())
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
    for script_name in generated_scripts:
        if lease is not None and lease.cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime normalization was cancelled.")
        for relative in tuple(
            f"{directory}/{filename}"
            for directory in ("bin", "Scripts")
            for filename in (
                script_name,
                f"{script_name}.exe",
                f"{script_name}-script.py",
                f"{script_name}.exe.manifest",
            )
        ):
            if relative in expected:
                continue
            candidate = root.joinpath(*PurePosixPath(relative).parts)
            try:
                details = candidate.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(details.st_mode) or stat.S_ISLNK(details.st_mode):
                raise RuntimeError("An installer-generated console script is not a regular file.")
            candidate.resolve(strict=True).relative_to(root)
            candidate.unlink()
    for directory in (root / "bin", root / "Scripts"):
        try:
            if not any(directory.iterdir()):
                directory.rmdir()
        except FileNotFoundError:
            pass


def _overlay_directory_inventory(
    site_packages: Path, *, cancel_event: threading.Event | None = None
) -> set[str]:
    root = site_packages.resolve(strict=True)
    directories: set[str] = set()
    pending = [root]
    entries = 1
    while pending:
        if cancel_event is not None and cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime overlay verification was cancelled.")
        parent = pending.pop()
        with os.scandir(parent) as children:
            for child in children:
                entries += 1
                if entries > 100_000:
                    raise RuntimeError("The overlay directory inventory exceeds its safe bound.")
                path = Path(child.path)
                details = path.lstat()
                if stat.S_ISDIR(details.st_mode):
                    resolved = path.resolve(strict=True)
                    resolved.relative_to(root)
                    directories.add(resolved.relative_to(root).as_posix())
                    pending.append(resolved)
    return directories


def _expected_parent_directories(relative_files: Iterable[str]) -> set[str]:
    directories: set[str] = set()
    for filename in relative_files:
        parent = PurePosixPath(filename).parent
        while parent != PurePosixPath("."):
            directories.add(parent.as_posix())
            parent = parent.parent
    return directories


def verify_artifact_anchored_overlay(
    site_packages: Path,
    artifacts: Iterable[dict[str, Any]],
    archive_root: Path,
    *,
    lease: InstallLease | None = None,
) -> dict[str, Any]:
    """Match every extracted byte to rehashed catalog-locked wheel archives."""

    artifact_list = [dict(item) for item in artifacts]
    if not artifact_list:
        raise RuntimeError("An artifact-anchored overlay requires a complete wheel lock.")
    expected = locked_artifact_file_seal(artifact_list, archive_root, lease=lease)
    root = site_packages.resolve(strict=True)
    cancel_event = lease.cancel_event if lease is not None else None
    actual_paths = scan_overlay_tree(site_packages, cancel_event=cancel_event)
    actual_names = {path.resolve(strict=True).relative_to(root).as_posix() for path in actual_paths}
    if (
        actual_names != set(expected)
        or _overlay_directory_inventory(site_packages, cancel_event=cancel_event)
        != _expected_parent_directories(expected)
    ):
        raise RuntimeError("The extracted overlay does not exactly match its locked wheels.")
    actual: dict[str, str] = {}
    for path in actual_paths:
        if lease is not None and lease.cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime overlay verification was cancelled.")
        resolved = path.resolve(strict=True)
        relative = resolved.relative_to(root).as_posix()
        digest, _size = _stream_sha256(
            resolved,
            maximum_bytes=MAX_LOCKED_WHEEL_MEMBER_BYTES,
            cancel_event=lease.cancel_event if lease is not None else None,
        )
        if digest != expected[relative]:
            raise RuntimeError("An extracted overlay file differs from its locked wheel.")
        actual[relative] = digest
    anchor_body = {
        "schemaVersion": 1,
        "artifacts": artifact_list,
        "fileSeal": dict(sorted(actual.items())),
    }
    encoded = json.dumps(anchor_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    anchor_body["digest"] = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
    return anchor_body


def observed_overlay_file_seal(site_packages: Path) -> dict[str, str]:
    root = site_packages.resolve(strict=True)
    seal: dict[str, str] = {}
    for path in scan_overlay_tree(site_packages):
        resolved = path.resolve(strict=True)
        relative = resolved.relative_to(root).as_posix()
        digest, _size = _stream_sha256(resolved, maximum_bytes=MAX_LOCKED_WHEEL_MEMBER_BYTES)
        seal[relative] = digest
    return dict(sorted(seal.items()))


_WATCHDOG_SCRIPT = r'''
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

parent_pid = int(sys.argv[1])
command = json.loads(sys.argv[2])

def install_windows_job():
    if os.name != "nt":
        return None
    class BASIC_LIMITS(ctypes.Structure):
        _fields_ = [
            ("per_process_time", ctypes.c_longlong),
            ("per_job_time", ctypes.c_longlong),
            ("flags", wintypes.DWORD),
            ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t),
            ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority_class", wintypes.DWORD),
            ("scheduling_class", wintypes.DWORD),
        ]
    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "read_operations", "write_operations", "other_operations",
            "read_bytes", "write_bytes", "other_bytes",
        )]
    class EXTENDED_LIMITS(ctypes.Structure):
        _fields_ = [
            ("basic", BASIC_LIMITS),
            ("io", IO_COUNTERS),
            ("process_memory", ctypes.c_size_t),
            ("job_memory", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t),
            ("peak_job_memory", ctypes.c_size_t),
        ]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    )
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = EXTENDED_LIMITS()
    limits.basic.flags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    return job

windows_job = install_windows_job()

def parent_alive():
    if os.name != "nt":
        return os.getppid() == parent_pid
    SYNCHRONIZE = 0x00100000
    WAIT_TIMEOUT = 0x00000102
    handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, parent_pid)
    if not handle:
        return False
    try:
        return ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)

child = subprocess.Popen(command)
while child.poll() is None:
    if not parent_alive():
        if os.name == "nt":
            ctypes.windll.kernel32.TerminateJobObject(windows_job, 137)
            raise SystemExit(137)
        os.killpg(os.getpgrp(), signal.SIGKILL)
    time.sleep(0.05)
raise SystemExit(child.returncode)
'''


def run_cancellable_command(
    command: list[str],
    *,
    environment: dict[str, str],
    lease: InstallLease,
    timeout: int,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Run one owned child process and make cancellation stop that process."""

    if lease.cancel_event.is_set():
        raise OverlayCancelled("Optional-runtime installation was cancelled.")
    creation: dict[str, Any] = {"start_new_session": True}
    lock_fd = lease.lock_file.fileno()
    os.set_inheritable(lock_fd, True)
    if os.name == "nt":
        creation = {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
            | getattr(subprocess, "CREATE_NO_WINDOW", 0),
            "close_fds": False,
        }
    else:
        creation["pass_fds"] = (lock_fd,)
    started = time.monotonic()
    working_directory = Path(cwd or tempfile.gettempdir()).resolve(strict=True)
    if not working_directory.is_dir():
        raise RuntimeError("Optional-runtime subprocess working directory is unavailable.")
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stdout_file, tempfile.TemporaryFile(
        mode="w+", encoding="utf-8", errors="replace"
    ) as stderr_file:
        watchdog_command = [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _WATCHDOG_SCRIPT,
            str(os.getpid()),
            json.dumps(command, separators=(",", ":")),
        ]
        try:
            process = subprocess.Popen(
                watchdog_command,
                stdout=stdout_file,
                stderr=stderr_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=environment,
                cwd=str(working_directory),
                **creation,
            )
        finally:
            os.set_inheritable(lock_fd, False)
        _set_lease_process(lease, process)
        try:
            while process.poll() is None:
                if lease.cancel_event.wait(0.05):
                    _terminate_process(process)
                    raise OverlayCancelled("Optional-runtime installation was cancelled.")
                if time.monotonic() - started > timeout:
                    _terminate_process(process)
                    raise RuntimeError("Optional-runtime subprocess exceeded its time limit.")
                output_bytes = os.fstat(stdout_file.fileno()).st_size + os.fstat(stderr_file.fileno()).st_size
                if output_bytes > 8 * 1024**2:
                    _terminate_process(process)
                    raise RuntimeError("Optional-runtime subprocess output exceeded its safe limit.")
            if lease.cancel_event.is_set():
                raise OverlayCancelled("Optional-runtime installation was cancelled.")
            output_bytes = os.fstat(stdout_file.fileno()).st_size + os.fstat(stderr_file.fileno()).st_size
            if output_bytes > 8 * 1024**2:
                raise RuntimeError("Optional-runtime subprocess output exceeded its safe limit.")
            stdout_file.seek(0, os.SEEK_END)
            stdout_size = stdout_file.tell()
            stdout_file.seek(max(0, stdout_size - 8000))
            stderr_file.seek(0, os.SEEK_END)
            stderr_size = stderr_file.tell()
            stderr_file.seek(max(0, stderr_size - 8000))
            return {
                "returnCode": int(process.returncode or 0),
                "stdout": stdout_file.read(),
                "stderr": stderr_file.read(),
                "elapsedSeconds": time.monotonic() - started,
            }
        finally:
            _set_lease_process(lease, None)


def _normalized_distribution(value: str) -> str:
    return str(value or "").strip().lower().replace("_", "-").replace(".", "-")


def _resolved_distribution_origin(distribution: metadata.Distribution) -> str:
    raw_path = getattr(distribution, "_path", None)
    if raw_path is None:
        raise RuntimeError("Installed distribution metadata has no resolvable origin.")
    return str(Path(raw_path).resolve(strict=True))


def _import_identity(import_name: str, metadata_origin: str, *, specification=None) -> dict[str, Any]:
    spec = specification if specification is not None else importlib.util.find_spec(import_name)
    if spec is None:
        raise RuntimeError(f"Required base module {import_name!r} is unavailable.")
    metadata_root = Path(metadata_origin).resolve(strict=True).parent
    origin = spec.origin
    resolved_origin = None
    if origin not in {None, "namespace", "built-in", "frozen"}:
        resolved = Path(origin).resolve(strict=True)
        try:
            resolved.relative_to(metadata_root)
        except ValueError as exc:
            raise RuntimeError(f"Base module {import_name!r} does not match its distribution origin.") from exc
        resolved_origin = str(resolved)
    locations = []
    for location in list(spec.submodule_search_locations or []):
        resolved = Path(location).resolve(strict=True)
        try:
            resolved.relative_to(metadata_root)
        except ValueError as exc:
            raise RuntimeError(f"Base package {import_name!r} has an unexpected search path.") from exc
        locations.append(str(resolved))
    if resolved_origin is None and not locations:
        raise RuntimeError(f"Base module {import_name!r} has no filesystem import identity.")
    return {"origin": resolved_origin, "searchLocations": sorted(locations)}


def declared_diffusers_provider(packages: Iterable[dict[str, Any]], specs: Iterable[dict[str, Any]]) -> dict | None:
    """Select one exact source-controlled provider; package names/ENV grant nothing."""
    from modiff.optional_runtimes import OPTIONAL_RUNTIME_PROFILES

    packages, specs = list(packages), list(specs)
    declarations = []
    for record in specs:
        specification = record.get("spec", {})
        if "providesDiffusers" not in specification:
            continue
        profile = OPTIONAL_RUNTIME_PROFILES.get(record.get("id"))
        if (record.get("kind") != "optional_runtime" or profile is None
                or profile.provides_diffusers is not True or specification.get("providesDiffusers") is not True
                or record.get("specDigest") != profile.spec_digest or specification != profile.to_spec_dict()):
            raise RuntimeError("The Diffusers provider declaration is not an exact reviewed runtime spec.")
        declarations.append(record)
    staged = [package for package in packages if package.get("distribution") == "diffusers"]
    if not declarations and not staged:
        return None
    if len(declarations) != 1 or len(staged) != 1:
        raise RuntimeError("Select exactly one declared Diffusers provider; conflicting or undeclared providers refuse.")
    record, package = declarations[0], staged[0]
    expected = [item for item in record["spec"]["stagedPackages"] if item["distribution"] == "diffusers"]
    if (len(expected) != 1 or package != expected[0] or package.get("role") != "runtime_root"
            or package.get("importName") != "diffusers"
            or any(item.get("distribution") in {"torch", "torchvision", "transformers", "peft"} for item in packages)
            or any(item.get("distribution") == "diffusers" for selected in specs
                   for item in selected.get("spec", {}).get("baseRequirements", []))):
        raise RuntimeError("A declared Diffusers provider must preserve the other base model libraries.")
    return {"profileId": record["id"], "specDigest": record["specDigest"],
            "distribution": "diffusers", "version": package["requiredVersion"]}


def _diffusers_identity_at(expected: dict[str, Any]) -> dict[str, Any]:
    """Reobserve the original installation, without importing it over a provider."""
    from packaging.requirements import Requirement
    from modiff.base_runtime import base_model_runtime_contract
    from modiff.diffusers_evaluation_runtime import selected_diffusers_evaluation_contract

    origin = Path(expected["metadataOrigin"])
    if not origin.is_absolute() or origin.resolve(strict=True) != origin:
        raise RuntimeError("The original Diffusers metadata origin changed.")
    distribution = metadata.Distribution.at(origin)
    specification = importlib.machinery.PathFinder.find_spec("diffusers", [str(origin.parent)])
    if specification is None:
        raise RuntimeError("The original Diffusers package is unavailable at its verified base origin.")
    evaluation = selected_diffusers_evaluation_contract(
        distribution_resolver=lambda _name: distribution, specification_resolver=lambda _name: specification)
    declarations = [Requirement(item) for item in base_model_runtime_contract()["dependencies"]
                    if Requirement(item).name.lower().replace("_", "-") == "diffusers"]
    if len(declarations) != 1 or declarations[0].url is not None or not declarations[0].specifier:
        raise RuntimeError("Diffusers must retain one ordinary compatible-version declaration.")
    requirement = Requirement(evaluation["dependency"]) if evaluation else declarations[0]
    record = distribution.read_text("RECORD")
    direct_body = distribution.read_text("direct_url.json")
    direct = json.loads(direct_body) if direct_body else None
    if (not requirement.specifier.contains(str(distribution.version), prereleases=bool(evaluation))
            or not isinstance(record, str) or not record
            or direct is not None and (not isinstance(direct, dict) or "dir_info" in direct)):
        raise RuntimeError("The original Diffusers installation is incompatible or changed.")
    actual = {"distribution": "diffusers", "version": str(distribution.version), "declaration": str(requirement),
        **({"evaluationRuntime": evaluation} if evaluation else {}), "directUrl": direct,
        "recordDigest": "sha256:" + hashlib.sha256(record.encode("utf-8")).hexdigest(),
        "metadataOrigin": _resolved_distribution_origin(distribution),
        "importIdentity": _import_identity("diffusers", str(origin), specification=specification)}
    if actual != expected:
        raise RuntimeError("The original Diffusers installation identity drifted.")
    return actual


def _provider_identity(declaration: dict[str, Any], site_packages: Path) -> dict[str, Any]:
    site = site_packages.resolve(strict=True)
    distribution = metadata.distribution("diffusers")
    origin = _resolved_distribution_origin(distribution)
    identity = _import_identity("diffusers", origin)
    record = distribution.read_text("RECORD")
    if (str(distribution.version) != declaration["version"]
            or Path(origin).parent != site
            or identity != {"origin": str(site / "diffusers/__init__.py"),
                            "searchLocations": [str(site / "diffusers")]}
            or not isinstance(record, str) or not record or len(record) > 2 * 1024 * 1024):
        raise RuntimeError("The active Diffusers provider has an unexpected version or import origin.")
    return {**declaration, "metadataOrigin": origin, "importIdentity": identity,
            "recordDigest": "sha256:" + hashlib.sha256(record.encode("utf-8")).hexdigest()}


def register_verified_diffusers_provider(site_packages: Path, packages, specs, base_identity: dict[str, Any]) -> dict | None:
    """Called only by sealed startup after fresh validation, never a hot switch."""
    global _VERIFIED_DIFFUSERS_PROVIDER
    declaration = declared_diffusers_provider(packages, specs)
    if declaration is None:
        if _VERIFIED_DIFFUSERS_PROVIDER is not None:
            raise RuntimeError("Changing the active Diffusers provider requires a worker restart.")
        return None
    if _VERIFIED_DIFFUSERS_PROVIDER is not None:
        raise RuntimeError("A Diffusers provider is already selected; restart before another selection.")
    _diffusers_identity_at(base_identity)
    identity = _provider_identity(declaration, site_packages)
    _VERIFIED_DIFFUSERS_PROVIDER = {"declaration": declaration, "sitePackages": str(site_packages.resolve(strict=True)),
                                  "baseIdentity": json.loads(json.dumps(base_identity)), "identity": identity}
    return json.loads(json.dumps(identity))


def active_diffusers_provider() -> dict | None:
    """Read-only process identity; no loose environment or caller selection."""
    if _VERIFIED_DIFFUSERS_PROVIDER is None:
        return None
    selected = _VERIFIED_DIFFUSERS_PROVIDER
    actual = _provider_identity(selected["declaration"], Path(selected["sitePackages"]))
    if actual != selected["identity"]:
        raise RuntimeError("The active Diffusers provider installation identity drifted.")
    return json.loads(json.dumps(actual))



def _diffusers_provider_root_contract(profile) -> dict[str, Any]:
    """Compare the reviewed root without treating auxiliary wheels as Diffusers."""
    return {
        "packages": [package.to_spec_dict() for package in profile.packages
                     if package.distribution == "diffusers"],
        "artifacts": [dict(row) for row in profile.artifact_locks
                      if row.get("distribution") == "diffusers"],
        "sources": [dict(row) for row in profile.source_builds
                    if row.get("distribution") == "diffusers"],
    }


def _declared_diffusers_provider_satisfies(provider, expected) -> bool:
    """A current source declaration cannot substitute a same-version root."""
    declared = provider.id == expected.id or (
        expected.id, expected.spec_digest
    ) in provider.satisfies_profiles
    return bool(
        provider.provides_diffusers is True
        and declared
        and _diffusers_provider_root_contract(provider) == _diffusers_provider_root_contract(expected)
    )


def exact_diffusers_provider_available(profile_id: str) -> bool:
    """Only the named sealed provider may expose its own optional Expert routes."""
    selected = _VERIFIED_DIFFUSERS_PROVIDER
    return bool(
        selected is not None
        and selected["declaration"]["profileId"] == profile_id
        and required_diffusers_provider_available(profile_id)
    )


def required_diffusers_provider_available(profile_id: str | None) -> bool:
    """Observe sealed execution authority; declarations remain visible without it."""
    if profile_id is None:
        return True
    if type(profile_id) is not str:
        return False
    from modiff.optional_runtimes import OPTIONAL_RUNTIME_PROFILES
    expected = OPTIONAL_RUNTIME_PROFILES.get(profile_id)
    if expected is None or expected.provides_diffusers is not True:
        return False
    target = expected.contract_for_target()
    if not target.cutover_ready or not target.activation_available:
        return False
    try:
        selected = active_diffusers_provider()
        if selected is None:
            return False
        provider = OPTIONAL_RUNTIME_PROFILES.get(selected["profileId"])
        if provider is None or selected["specDigest"] != provider.spec_digest:
            return False
        provider_target = provider.contract_for_target()
        if not provider_target.cutover_ready or not provider_target.activation_available:
            return False
        return bool(
            _declared_diffusers_provider_satisfies(provider, expected)
            and selected["distribution"] == "diffusers"
            and selected["version"] == next(
                package.version for package in expected.packages if package.distribution == "diffusers"
            )
            and base_diffusers_identity() is not None
        )
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, metadata.PackageNotFoundError):
        return False


def base_diffusers_identity() -> dict | None:
    """An active overlay never replaces the underlying base installation witness."""
    if _VERIFIED_DIFFUSERS_PROVIDER is None:
        return None
    active_diffusers_provider()
    return _diffusers_identity_at(_VERIFIED_DIFFUSERS_PROVIDER["baseIdentity"])


def _diffusers_identity() -> dict[str, Any]:
    """Bind the compatible installed package, separately from catalog source provenance."""
    original = base_diffusers_identity()
    if original is not None:
        return original
    from packaging.requirements import Requirement
    from modiff.base_runtime import base_model_runtime_contract
    from modiff.diffusers_evaluation_runtime import selected_diffusers_evaluation_contract

    evaluation = selected_diffusers_evaluation_contract()
    declarations = [
        Requirement(item) for item in base_model_runtime_contract()["dependencies"]
        if Requirement(item).name.lower().replace("_", "-") == "diffusers"
    ]
    if len(declarations) != 1 or declarations[0].url is not None or not declarations[0].specifier:
        raise RuntimeError("Diffusers must have one ordinary compatible-version declaration.")
    requirement = Requirement(evaluation["dependency"]) if evaluation else declarations[0]
    try:
        distribution = metadata.distribution("diffusers")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("The compatible Diffusers distribution is unavailable.") from exc
    if not requirement.specifier.contains(str(distribution.version), prereleases=bool(evaluation)):
        raise RuntimeError(f"Diffusers {distribution.version} does not satisfy {requirement.specifier}.")
    try:
        raw_direct = distribution.read_text("direct_url.json")
        direct = json.loads(raw_direct) if raw_direct else None
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("Diffusers has unreadable installation provenance.") from exc
    if direct is not None and (not isinstance(direct, dict) or "dir_info" in direct):
        raise RuntimeError("Diffusers must be an installed distribution, not an editable source tree.")
    record = distribution.read_text("RECORD")
    if not isinstance(record, str) or not record:
        raise RuntimeError("Diffusers has no installed distribution record.")
    metadata_origin = _resolved_distribution_origin(distribution)
    return {
        "distribution": "diffusers",
        "version": str(distribution.version),
        "declaration": str(requirement),
        **({"evaluationRuntime": evaluation} if evaluation else {}),
        "directUrl": direct,
        "recordDigest": f"sha256:{hashlib.sha256(record.encode('utf-8')).hexdigest()}",
        "metadataOrigin": metadata_origin,
        "importIdentity": _import_identity("diffusers", metadata_origin),
    }


def _accelerator_identity() -> dict[str, str]:
    # runtime_profile is itself standard-library only and does not import Torch.
    from modiff.runtime_profile import (
        MANIFEST_PATH,
        PROJECT_ROOT,
        RUNTIME_CONTRACT_SCHEMA,
        load_manifest,
        lock_digest,
        read_state,
        runtime_contract_paths,
    )

    saved = read_state(Path(sys.prefix))
    from modiff.base_runtime import base_runtime_status
    native = base_runtime_status()
    specialist_receipt = isinstance(saved, dict) and saved.get("profile") in {
        "amd-rocm-linux", "amd-instinct-rocm-linux", "amd-pytorch-windows",
    }
    if native["verified"] and not specialist_receipt:
        version = str(native["packages"].get("torch") or "")
        local_version = version.partition("+")[2]
        build = {}
        try:
            version_source = metadata.distribution("torch").locate_file("torch/version.py")
            for statement in ast.parse(Path(version_source).read_text(encoding="utf-8")).body:
                target = statement.target if isinstance(statement, ast.AnnAssign) else (
                    statement.targets[0] if isinstance(statement, ast.Assign) and len(statement.targets) == 1 else None
                )
                if isinstance(target, ast.Name) and target.id in {"cuda", "hip"}:
                    build[target.id] = ast.literal_eval(statement.value)
        except (OSError, SyntaxError, TypeError, ValueError, metadata.PackageNotFoundError):
            pass
        profile_id = (
            "intel-xpu" if "xpu" in local_version else
            "amd-rocm-linux" if "rocm" in local_version or build.get("hip") else
            "nvidia-cuda" if local_version.startswith("cu") or build.get("cuda") else
            "apple-mps" if sys.platform == "darwin" and (saved or {}).get("profile") != "cpu" else "cpu"
        )
        paths = (PROJECT_ROOT / "pyproject.toml", PROJECT_ROOT / "uv.lock", MANIFEST_PATH)
        contract_files = []
        for path in paths:
            body = path.read_bytes()
            contract_files.append({"path": str(path.resolve(strict=True)), "size": len(body),
                                   "sha256": hashlib.sha256(body).hexdigest()})
        return {"profileId": profile_id, "lockDigest": native.get("underlying_base_digest", native["current_digest"]),
                "manifestRevision": str(load_manifest().get("revision") or ""), "contractFiles": contract_files}
    if (
        not isinstance(saved, dict)
        or saved.get("runtime_contract_schema") != RUNTIME_CONTRACT_SCHEMA
    ):
        raise RuntimeError("The accelerator profile has no verified installation receipt.")
    profile_id = str(saved.get("profile") or "")
    installed_digest = str(saved.get("lock_digest") or "")
    manifest = load_manifest()
    profile = manifest.get("profiles", {}).get(profile_id)
    requirement_name = profile.get("requirements") if isinstance(profile, dict) else None
    if not profile_id or not isinstance(requirement_name, str) or not requirement_name:
        raise RuntimeError("The accelerator profile contract is unavailable.")
    requirement = PROJECT_ROOT / requirement_name
    current_digest = lock_digest(
        requirement,
        contract_paths=runtime_contract_paths(requirement),
        profile=profile_id,
    )
    if installed_digest != current_digest:
        raise RuntimeError("The accelerator profile lock has drifted and requires repair.")
    contract_files = []
    for path in (*runtime_contract_paths(requirement), MANIFEST_PATH):
        resolved = Path(path).resolve(strict=True)
        body = resolved.read_bytes()
        contract_files.append(
            {
                "path": str(resolved),
                "size": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        )
    return {
        "profileId": profile_id,
        "lockDigest": current_digest,
        "manifestRevision": str(manifest.get("revision") or ""),
        "contractFiles": contract_files,
    }


def current_base_binding(base_distributions: Iterable[str | dict[str, Any]]) -> dict[str, Any]:
    """Freeze every host identity an overlay is allowed to depend on."""

    base_packages = []
    seen: set[str] = set()
    for raw_contract in base_distributions:
        if isinstance(raw_contract, dict):
            raw_name = raw_contract.get("distribution")
            import_name = str(raw_contract.get("importName") or "").strip()
            specifier = str(raw_contract.get("specifier") or "").strip()
        else:
            raw_name = raw_contract
            import_name = str(raw_contract).replace("-", "_")
            specifier = ""
        name = _normalized_distribution(raw_name)
        if not name or not import_name or name in seen:
            continue
        seen.add(name)
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Required base distribution {name!r} is unavailable.") from exc
        base_packages.append(
            {
                "distribution": name,
                "importName": import_name,
                "specifier": specifier,
                "version": str(distribution.version),
                "metadataOrigin": _resolved_distribution_origin(distribution),
            }
        )
        base_packages[-1]["importIdentity"] = _import_identity(
            import_name,
            base_packages[-1]["metadataOrigin"],
        )
    packaging_contract = next(
        (item for item in base_packages if item["distribution"] == "packaging"),
        None,
    )
    if packaging_contract is None:
        raise RuntimeError("The optional-runtime base contract must include packaging.")
    packaging_module = importlib.import_module("packaging")
    if str(Path(packaging_module.__file__).resolve(strict=True)) != packaging_contract["importIdentity"]["origin"]:
        raise RuntimeError("The trusted packaging module does not match its frozen import origin.")
    from packaging.specifiers import SpecifierSet

    for package in base_packages:
        if package["specifier"] and package["version"] not in SpecifierSet(package["specifier"]):
            raise RuntimeError(
                f"Base distribution {package['distribution']!r} violates its reviewed constraint."
            )
    return {
        "schemaVersion": 1,
        "python": {
            "implementation": sys.implementation.name,
            "version": platform.python_version(),
            "cacheTag": str(sys.implementation.cache_tag or ""),
            "hexVersion": sys.hexversion,
        },
        "accelerator": _accelerator_identity(),
        "diffusers": _diffusers_identity(),
        "basePackages": sorted(base_packages, key=lambda item: item["distribution"]),
    }


def binding_digest(binding: dict[str, Any]) -> str:
    body = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{_DIGEST_PREFIX}{hashlib.sha256(body).hexdigest()}"


def binding_matches(
    expected: dict[str, Any],
    base_distributions: Iterable[str | dict[str, Any]],
) -> bool:
    try:
        return expected == current_base_binding(base_distributions)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def scan_overlay_tree(
    site_packages: Path, *, cancel_event: threading.Event | None = None
) -> list[Path]:
    """Reject links, reparse points, and .pth startup directives."""

    root = site_packages.resolve(strict=True)
    maximum_entries = 100_000
    maximum_bytes = 2 * 1024**3
    maximum_file_bytes = 512 * 1024**2
    maximum_depth = 64
    entries = 1
    total_bytes = 0
    regular_files: list[Path] = []
    pending = [site_packages]
    while pending:
        if cancel_event is not None and cancel_event.is_set():
            raise OverlayCancelled("Optional-runtime overlay scan was cancelled.")
        path = pending.pop()
        try:
            depth = len(path.relative_to(site_packages).parts)
        except ValueError as exc:
            raise RuntimeError("The staged overlay escapes its managed root.") from exc
        if depth > maximum_depth:
            raise RuntimeError("The staged overlay exceeds the maximum directory depth.")
        try:
            info = path.lstat()
        except OSError as exc:
            raise RuntimeError("The staged overlay contains an unreadable path.") from exc
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise RuntimeError("The staged overlay contains a link or reparse-point escape.")
        try:
            path.resolve(strict=True).relative_to(root)
        except ValueError as exc:
            raise RuntimeError("The staged overlay escapes its managed site-packages root.") from exc
        if path.is_file() and path.suffix.lower() == ".pth":
            raise RuntimeError("The staged overlay contains a forbidden .pth startup directive.")
        if path.name.lower() in {"sitecustomize.py", "usercustomize.py"}:
            raise RuntimeError("The staged overlay contains a forbidden interpreter startup module.")
        if stat.S_ISREG(info.st_mode):
            if info.st_nlink != 1:
                raise RuntimeError("The staged overlay contains a multiply-linked file.")
            regular_files.append(path)
            total_bytes += int(info.st_size)
            if info.st_size > maximum_file_bytes:
                raise RuntimeError("The staged overlay contains an oversized file.")
            if total_bytes > maximum_bytes:
                raise RuntimeError("The staged overlay exceeds the maximum validated size.")
        elif stat.S_ISDIR(info.st_mode):
            try:
                with os.scandir(path) as children:
                    for child in children:
                        entries += 1
                        if entries > maximum_entries:
                            raise RuntimeError("The staged overlay contains too many filesystem entries.")
                        pending.append(Path(child.path))
            except OSError as exc:
                raise RuntimeError("The staged overlay contains an unreadable directory.") from exc
        else:
            raise RuntimeError("The staged overlay contains a non-regular filesystem entry.")
    return regular_files


def overlay_file_seal(site_packages: Path, expected_distributions: Iterable[str]) -> dict[str, str]:
    """Require every staged file to be owned by a reviewed wheel RECORD."""

    root = site_packages.resolve(strict=True)
    regular_files = scan_overlay_tree(site_packages)
    expected = {_normalized_distribution(name) for name in expected_distributions}
    # Bound every metadata document before importlib.metadata is allowed to
    # parse it. Its ``Distribution.files`` and ``metadata`` properties may
    # otherwise materialize an attacker-sized RECORD/METADATA document.
    metadata_roots: set[Path] = set()
    for path in regular_files:
        relative = path.resolve(strict=True).relative_to(root)
        if len(relative.parts) != 2 or not relative.parts[0].endswith(".dist-info"):
            continue
        if relative.name not in {"METADATA", "RECORD"}:
            continue
        metadata_root = (root / relative.parts[0]).resolve(strict=True)
        metadata_roots.add(metadata_root)
    if len(metadata_roots) != len(expected):
        raise RuntimeError("The staged wheel metadata inventory is incomplete or unexpected.")
    for metadata_root in metadata_roots:
        metadata_path = metadata_root / "METADATA"
        record_path = metadata_root / "RECORD"
        try:
            metadata_info = metadata_path.lstat()
            record_info = record_path.lstat()
        except OSError as exc:
            raise RuntimeError("A staged wheel has missing metadata inventory.") from exc
        if (
            not stat.S_ISREG(metadata_info.st_mode)
            or not stat.S_ISREG(record_info.st_mode)
            or metadata_info.st_size > 2 * 1024 * 1024
            or record_info.st_size > 4 * 1024 * 1024
        ):
            raise RuntimeError("A staged wheel has oversized or invalid metadata inventory.")
        with record_path.open("r", encoding="utf-8", errors="strict", newline="") as record:
            for record_rows, row in enumerate(record, start=1):
                if record_rows > 100_000 or len(row) > 16_384:
                    raise RuntimeError("A staged wheel RECORD exceeds its safe parsing bounds.")
    discovered: dict[str, list[metadata.Distribution]] = {}
    for distribution in metadata.distributions(path=[str(root)]):
        raw_metadata_root = getattr(distribution, "_path", None)
        try:
            metadata_root = Path(raw_metadata_root).resolve(strict=True)
        except (OSError, TypeError) as exc:
            raise RuntimeError("A staged distribution metadata origin is invalid.") from exc
        if metadata_root not in metadata_roots:
            raise RuntimeError("The staged overlay contains unexpected distribution metadata.")
        name = _normalized_distribution(distribution.metadata.get("Name") or "")
        discovered.setdefault(name, []).append(distribution)
    if set(discovered) != expected or any(len(values) != 1 for values in discovered.values()):
        raise RuntimeError("The staged distribution set does not match the reviewed closure.")
    owned: set[Path] = set()
    for distributions in discovered.values():
        distribution = distributions[0]
        files = distribution.files
        if files is None:
            raise RuntimeError("A staged distribution has no RECORD file inventory.")
        for relative in files:
            try:
                lexical = Path(distribution.locate_file(relative)).resolve(strict=False)
                lexical.relative_to(root)
            except ValueError:
                # Wheel console scripts may be recorded outside target
                # site-packages; they are not importable overlay content.
                continue
            try:
                located = lexical.resolve(strict=True)
            except OSError as exc:
                raise RuntimeError("A staged wheel RECORD entry is missing.") from exc
            if not located.is_file():
                raise RuntimeError("A staged wheel RECORD entry is not a regular file.")
            file_hash = getattr(relative, "hash", None)
            if file_hash is not None:
                hasher = hashlib.new(file_hash.mode)
                with located.open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        hasher.update(chunk)
                observed = base64.urlsafe_b64encode(hasher.digest()).rstrip(b"=").decode("ascii")
                if observed != file_hash.value:
                    raise RuntimeError("A staged wheel file does not match its RECORD digest.")
            owned.add(located)
    actual = {path.resolve(strict=True) for path in regular_files}
    owned_relative = {path.relative_to(root).as_posix() for path in owned}
    if (
        actual != owned
        or _overlay_directory_inventory(site_packages)
        != _expected_parent_directories(owned_relative)
    ):
        raise RuntimeError("The staged overlay contains unowned or missing wheel files.")
    seal: dict[str, str] = {}
    for path in sorted(actual, key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        hasher = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                hasher.update(chunk)
        seal[relative] = hasher.hexdigest()
    return seal


def overlay_file_seal_matches(
    site_packages: Path,
    expected_distributions: Iterable[str],
    expected_seal: dict[str, str],
) -> bool:
    try:
        return overlay_file_seal(site_packages, expected_distributions) == expected_seal
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


_VALIDATION_SCRIPT = r'''
import importlib
import importlib.machinery
import importlib.util
from importlib import metadata
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import stat
import sys

payload_body = Path(sys.argv[1]).read_bytes()
if len(payload_body) > 4 * 1024 * 1024 or hashlib.sha256(payload_body).hexdigest() != sys.argv[2]:
    raise RuntimeError("the isolated validation payload failed its bounded digest")
payload = json.loads(payload_body.decode("utf-8"))
site = Path(payload["sitePackages"]).resolve(strict=True)

def verify_trusted_file_seal():
    expected = payload.get("trustedFileSeal")
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("the isolated validator has no trusted file seal")
    actual = {}
    pending = [(site, 0)]
    entries = 1
    total_bytes = 0
    while pending:
        path, depth = pending.pop()
        if depth > 64:
            raise RuntimeError("the overlay exceeds the validator depth bound")
        details = path.lstat()
        if stat.S_ISLNK(details.st_mode) or bool(
            getattr(details, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise RuntimeError("the overlay contains a link or reparse point")
        path.resolve(strict=True).relative_to(site)
        if stat.S_ISDIR(details.st_mode):
            with os.scandir(path) as children:
                for child in children:
                    entries += 1
                    if entries > 100_000:
                        raise RuntimeError("the overlay exceeds the validator entry bound")
                    pending.append((Path(child.path), depth + 1))
            continue
        if not stat.S_ISREG(details.st_mode):
            raise RuntimeError("the overlay contains a non-regular entry")
        if details.st_nlink != 1:
            raise RuntimeError("the overlay contains a multiply-linked file")
        relative = path.resolve(strict=True).relative_to(site).as_posix()
        if path.suffix.lower() == ".pth" or path.name.lower() in {"sitecustomize.py", "usercustomize.py"}:
            raise RuntimeError("the overlay contains an interpreter startup hook")
        if details.st_size > 512 * 1024**2:
            raise RuntimeError("an overlay file exceeds the validator size bound")
        total_bytes += details.st_size
        if total_bytes > 2 * 1024**3:
            raise RuntimeError("the overlay exceeds the validator total size bound")
        hasher = hashlib.sha256()
        observed = 0
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                observed += len(chunk)
                if observed > details.st_size:
                    raise RuntimeError("an overlay file changed while validation read it")
                hasher.update(chunk)
        if observed != details.st_size:
            raise RuntimeError("an overlay file changed while validation read it")
        actual[relative] = hasher.hexdigest()
    if actual != expected:
        raise RuntimeError("the overlay no longer matches its trusted file seal")

verify_trusted_file_seal()
sys.path.insert(0, str(site))

def deny_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise RuntimeError("network access is forbidden during optional-runtime validation")

sys.addaudithook(deny_network)

def inside(path):
    try:
        Path(path).resolve(strict=True).relative_to(site)
        return True
    except (OSError, TypeError, ValueError):
        return False

def inside_root(path, root):
    try:
        Path(path).resolve(strict=True).relative_to(Path(root).resolve(strict=True))
        return True
    except (OSError, TypeError, ValueError):
        return False

def assert_import_origin(import_name, metadata_origin, *, must_be_overlay, expected_identity=None):
    spec = importlib.util.find_spec(import_name)
    if spec is None:
        raise RuntimeError(f"module {import_name!r} has no import specification")
    roots = list(spec.submodule_search_locations or [])
    origin = spec.origin
    candidates = [value for value in [origin, *roots] if value not in {None, "namespace", "built-in", "frozen"}]
    if not candidates:
        raise RuntimeError(f"module {import_name!r} has no filesystem origin")
    metadata_root = str(Path(metadata_origin).resolve(strict=True).parent)
    observed_origin = None
    observed_locations = []
    for candidate in candidates:
        if must_be_overlay:
            if not inside(candidate):
                raise RuntimeError(f"module {import_name!r} escapes the overlay")
        elif inside(candidate) or not inside_root(candidate, metadata_root):
            raise RuntimeError(f"base module {import_name!r} has an unexpected import origin")
    if origin not in {None, "namespace", "built-in", "frozen"}:
        observed_origin = str(Path(origin).resolve(strict=True))
    observed_locations = sorted(str(Path(value).resolve(strict=True)) for value in roots)
    if expected_identity is not None and {
        "origin": observed_origin,
        "searchLocations": observed_locations,
    } != expected_identity:
        raise RuntimeError(f"base module {import_name!r} import identity drifted")

for spec_record in payload["specs"]:
    canonical = json.dumps(spec_record["spec"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    observed_digest = "sha256:" + hashlib.sha256(canonical).hexdigest()
    if observed_digest != spec_record["specDigest"]:
        raise RuntimeError("the executable optional-runtime spec digest does not match")
    for incompatible in spec_record["spec"].get("incompatibleDistributions", []):
        try:
            metadata.distribution(incompatible)
        except metadata.PackageNotFoundError:
            continue
        raise RuntimeError(f"optional runtime has a conflicting import provider: {incompatible}")

canonical_binding = json.dumps(payload["binding"], sort_keys=True, separators=(",", ":")).encode("utf-8")
if "sha256:" + hashlib.sha256(canonical_binding).hexdigest() != payload["bindingDigest"]:
    raise RuntimeError("the host binding digest does not match")
for contract_file in payload["binding"]["accelerator"]["contractFiles"]:
    body = Path(contract_file["path"]).resolve(strict=True).read_bytes()
    if len(body) != contract_file["size"] or hashlib.sha256(body).hexdigest() != contract_file["sha256"]:
        raise RuntimeError("the accelerator profile contract changed during validation")

overlay_distributions = {}
for distribution in metadata.distributions(path=[str(site)]):
    name = str(distribution.metadata.get("Name") or "").lower().replace("_", "-").replace(".", "-")
    overlay_distributions.setdefault(name, []).append(distribution)

expected_distributions = {contract["distribution"] for contract in payload["packages"]}
if set(overlay_distributions) != expected_distributions:
    raise RuntimeError("the overlay distribution set does not match the reviewed staged closure")

provider = payload.get("diffusersProvider")
providers = [record for record in payload["specs"] if record["spec"].get("providesDiffusers") is True]
if provider is not None:
    if (len(providers) != 1 or providers[0].get("kind") != "optional_runtime"
            or provider != {"profileId": providers[0]["id"], "specDigest": providers[0]["specDigest"],
                            "distribution": "diffusers", "version": next((item["requiredVersion"]
                                for item in payload["packages"] if item["distribution"] == "diffusers"), None)}
            or any(name in expected_distributions for name in ("torch", "torchvision", "transformers", "peft"))
            or [item for item in providers[0]["spec"].get("stagedPackages", []) if item["distribution"] == "diffusers"]
               != [item for item in payload["packages"] if item["distribution"] == "diffusers"]
            or any(item.get("distribution") == "diffusers" for record in payload["specs"]
                   for item in record["spec"].get("baseRequirements", []))):
        raise RuntimeError("the isolated Diffusers provider declaration is invalid")
elif providers or "diffusers" in expected_distributions:
    raise RuntimeError("an undeclared Diffusers provider cannot shadow the base package")

observed = []
for contract in payload["packages"]:
    name = contract["distribution"]
    matches = overlay_distributions.get(name, [])
    if len(matches) != 1:
        raise RuntimeError(f"overlay distribution {name!r} has {len(matches)} metadata records")
    distribution = matches[0]
    if str(distribution.version) != contract["requiredVersion"]:
        raise RuntimeError(f"overlay distribution {name!r} has the wrong version")
    if not inside(getattr(distribution, "_path", None)):
        raise RuntimeError(f"overlay distribution {name!r} metadata escapes the overlay")
    assert_import_origin(contract["importName"], getattr(distribution, "_path", None), must_be_overlay=True)
    module = importlib.import_module(contract["importName"])
    if not inside(getattr(module, "__file__", None)):
        raise RuntimeError(f"overlay module {contract['importName']!r} did not load from the overlay")
    origin = getattr(getattr(module, "__spec__", None), "origin", None)
    if origin not in {None, "namespace"} and not inside(origin):
        raise RuntimeError(f"overlay module {contract['importName']!r} spec escapes the overlay")
    for package_path in list(getattr(module, "__path__", []) or []):
        if not inside(package_path):
            raise RuntimeError(f"overlay module {contract['importName']!r} package path escapes the overlay")
    required_classes = set(contract.get("requiredClassSymbols", []))
    for symbol in contract.get("requiredSymbols", []):
        if ":" in symbol:
            module_name, attribute_path = symbol.split(":", 1)
            value = importlib.import_module(module_name)
            if not inside(getattr(value, "__file__", None)):
                raise RuntimeError("a reviewed overlay submodule escaped the overlay")
        else:
            attribute_path = symbol
            value = module
        for part in attribute_path.split("."):
            if not hasattr(value, part):
                raise RuntimeError(f"overlay module {contract['importName']!r} lacks a reviewed symbol")
            value = getattr(value, part)
        if ".dummy_" in str(getattr(value, "__module__", "")):
            raise RuntimeError(f"overlay module {contract['importName']!r} resolved a dummy symbol")
        if symbol in required_classes:
            if not inspect.isclass(value):
                raise RuntimeError(f"overlay module {contract['importName']!r} resolved a non-class symbol")
        elif not callable(value):
            raise RuntimeError(f"overlay module {contract['importName']!r} resolved a non-callable symbol")
    observed.append({"distribution": name, "version": str(distribution.version)})

for spec_record in payload["specs"]:
    kernel = spec_record["spec"].get("hubKernel")
    if not kernel:
        continue
    # The HF verification policy and Sigstore trust roots are themselves from
    # the attested wheels. Keep TUF offline and isolated from user data.
    from kernels.verify import GitHubWorkflowPolicy
    from kernels_data import Digest, Metadata
    from sigstore.models import Bundle
    from sigstore.verify import Verifier
    variant = site.parent / "hub-kernel" / kernel["variant"]
    def read_locked(filename):
        lock = next(item for item in kernel["files"] if item["name"] == filename)
        path = variant / filename
        if path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path:
            raise RuntimeError("unexpected Hub kernel signature path")
        with path.open("rb") as stream:
            data = stream.read(lock["bytes"] + 1)
        if len(data) != lock["bytes"] or hashlib.sha256(data).hexdigest() != lock["sha256"]:
            raise RuntimeError("Hub kernel metadata changed during validation")
        return data
    data = read_locked("metadata.json")
    bundle = Bundle.from_json(read_locked("metadata.json.sigstore"))
    signer = "https://github.com/huggingface/kernels-community/.github/workflows/" + kernel["workflow"]
    Verifier.production(offline=True).verify_artifact(
        data, bundle, GitHubWorkflowPolicy(
            repo_id="huggingface/kernels-community", signer_uris=[signer + "@refs/heads/main"]
        )
    )
    signed_digest = Metadata.from_bytes(data).digest
    if signed_digest is None:
        raise RuntimeError("The Hub kernel metadata has no signed digest.")
    signed_digest.validate(Digest.hash_variant(signed_digest.algorithm, variant))

for base in payload["binding"]["basePackages"]:
    name = base["distribution"]
    if name in overlay_distributions:
        raise RuntimeError(f"base-owned distribution {name!r} was shadowed into the overlay")
    distribution = metadata.distribution(name)
    origin = str(Path(getattr(distribution, "_path", "")).resolve(strict=True))
    if str(distribution.version) != base["version"] or origin != base["metadataOrigin"]:
        raise RuntimeError(f"base-owned distribution {name!r} drifted during validation")
    assert_import_origin(
        base["importName"],
        origin,
        must_be_overlay=False,
        expected_identity=base["importIdentity"],
    )
    base_module = importlib.import_module(base["importName"])
    actual_origin = getattr(base_module, "__file__", None)
    if base["importIdentity"]["origin"] is not None and str(Path(actual_origin).resolve(strict=True)) != base["importIdentity"]["origin"]:
        raise RuntimeError(f"base module {base['importName']!r} loaded from an unexpected origin")
    actual_locations = sorted(str(Path(value).resolve(strict=True)) for value in list(getattr(base_module, "__path__", []) or []))
    if actual_locations != base["importIdentity"]["searchLocations"]:
        raise RuntimeError(f"base package {base['importName']!r} loaded with an unexpected search path")

from packaging.specifiers import SpecifierSet
for base in payload["binding"]["basePackages"]:
    if base.get("specifier") and base["version"] not in SpecifierSet(base["specifier"]):
        raise RuntimeError(f"base-owned distribution {base['distribution']!r} violates its reviewed constraint")

diffusers = (metadata.Distribution.at(payload["binding"]["diffusers"]["metadataOrigin"])
             if provider is not None else metadata.distribution("diffusers"))
raw_direct = diffusers.read_text("direct_url.json")
direct = json.loads(raw_direct) if raw_direct else None
diffusers_identity = payload["binding"]["diffusers"]
requirement = importlib.import_module("packaging.requirements").Requirement(diffusers_identity["declaration"])
record = diffusers.read_text("RECORD")
if (
    requirement.url is not None
    or not requirement.specifier.contains(str(diffusers.version), prereleases=bool(diffusers_identity.get("evaluationRuntime")))
    or str(diffusers.version) != diffusers_identity["version"]
    or direct != diffusers_identity["directUrl"]
    or (direct is not None and (not isinstance(direct, dict) or "dir_info" in direct))
    or not isinstance(record, str)
    or f"sha256:{hashlib.sha256(record.encode('utf-8')).hexdigest()}" != diffusers_identity["recordDigest"]
    or str(Path(getattr(diffusers, "_path", "")).resolve(strict=True)) != diffusers_identity["metadataOrigin"]
):
    raise RuntimeError("Diffusers installation identity drifted during validation")

def verify_evaluation_installation(evaluation, installation_identity, declaration):
    if not sys.dont_write_bytecode:
        raise RuntimeError("Diffusers evaluation requires a no-bytecode (-B) validator")
    if (not isinstance(evaluation, dict) or evaluation.get("dependency") != str(declaration)
            or not isinstance(evaluation.get("installedFiles"), dict) or not evaluation["installedFiles"]):
        raise RuntimeError("Diffusers evaluation identity drifted during validation")
    base_site = Path(installation_identity["metadataOrigin"]).parent
    installed_files = evaluation["installedFiles"]
    if len(installed_files) > 4096:
        raise RuntimeError("Diffusers evaluation file census exceeds its bound")
    checked_directories = {}

    def evaluation_plain(path, *, directory=False):
        details = path.lstat()
        if (stat.S_ISLNK(details.st_mode)
                or getattr(details, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise RuntimeError("Diffusers evaluation contains a link or reparse point")
        if not (stat.S_ISDIR(details.st_mode) if directory else stat.S_ISREG(details.st_mode)):
            raise RuntimeError("Diffusers evaluation has a non-plain filesystem entry")
        return details

    def directory_identity(details):
        return details.st_dev, details.st_ino, details.st_mode, getattr(details, "st_file_attributes", 0)

    total_bytes = 0
    for relative, expected in installed_files.items():
        candidate = base_site / relative
        for parent in candidate.parents:
            if parent not in checked_directories:
                checked_directories[parent] = directory_identity(evaluation_plain(parent, directory=True))
        before = evaluation_plain(candidate)
        if not candidate.resolve(strict=True).is_relative_to(base_site):
            raise RuntimeError("Diffusers evaluation file origin drifted during validation")
        total_bytes += before.st_size
        if before.st_size > 128 * 1024 * 1024 or total_bytes > 128 * 1024 * 1024:
            raise RuntimeError("Diffusers evaluation files exceed the expanded bound")
        hasher = hashlib.sha256()
        observed = 0
        with candidate.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                observed += len(chunk)
                if observed > before.st_size:
                    raise RuntimeError("Diffusers evaluation file changed while validation read it")
                hasher.update(chunk)
        after = evaluation_plain(candidate)
        if (observed != before.st_size
                or any(getattr(before, key) != getattr(after, key) for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns"))
                or hasher.hexdigest() != expected):
            raise RuntimeError("Diffusers evaluation file identity drifted during validation")
    actual_package = set()
    package_root = base_site / "diffusers"
    observed_entries = 0
    for directory, directories, files in os.walk(package_root, followlinks=False):
        parent = Path(directory)
        evaluation_plain(parent, directory=True)
        observed_entries += 1 + len(directories) + len(files)
        if observed_entries > 4096 * 4 or len(parent.relative_to(package_root).parts) > 64:
            raise RuntimeError("Diffusers evaluation census exceeds its traversal bound")
        for name in directories:
            evaluation_plain(parent / name, directory=True)
        for name in files:
            candidate = parent / name
            evaluation_plain(candidate)
            if candidate.suffix.lower() == ".pyc":
                raise RuntimeError("Diffusers evaluation installation contains unreviewed bytecode")
            actual_package.add(candidate.relative_to(base_site).as_posix())
            if len(actual_package) > 4096:
                raise RuntimeError("Diffusers evaluation census exceeds its file bound")
    if actual_package != {name for name in installed_files if name.startswith("diffusers/")}:
        raise RuntimeError("Diffusers evaluation package census drifted during validation")
    for parent, identity in checked_directories.items():
        if directory_identity(evaluation_plain(parent, directory=True)) != identity:
            raise RuntimeError("Diffusers evaluation ancestor changed during validation")


evaluation = diffusers_identity.get("evaluationRuntime")
if evaluation is not None:
    verify_evaluation_installation(evaluation, diffusers_identity, requirement)

if provider is not None:
    # Reobserve the original package's actual base-only spec without changing
    # sys.path or importing it over the explicitly selected provider.
    original_root = Path(diffusers_identity["metadataOrigin"]).resolve(strict=True).parent
    original_spec = importlib.machinery.PathFinder.find_spec("diffusers", [str(original_root)])
    if original_spec is None:
        raise RuntimeError("the original base Diffusers package is missing")
    original_import = {"origin": str(Path(original_spec.origin).resolve(strict=True)),
        "searchLocations": sorted(str(Path(item).resolve(strict=True)) for item in original_spec.submodule_search_locations or [])}
    if original_import != diffusers_identity["importIdentity"]:
        raise RuntimeError("the original base Diffusers import identity drifted")
    selected = metadata.distribution("diffusers")
    selected_origin = str(Path(selected._path).resolve(strict=True))
    expected_import = {"origin": str(site / "diffusers/__init__.py"), "searchLocations": [str(site / "diffusers")]}
    assert_import_origin("diffusers", selected_origin, must_be_overlay=True, expected_identity=expected_import)
    selected_record = selected.read_text("RECORD")
    if str(selected.version) != provider["version"] or not isinstance(selected_record, str) or not selected_record:
        raise RuntimeError("the selected Diffusers provider identity drifted")
    provider_observed = {**provider, "recordDigest": "sha256:" + hashlib.sha256(selected_record.encode("utf-8")).hexdigest()}
    diffusers_root = str(Path(selected_origin).parent)
else:
    assert_import_origin("diffusers", diffusers_identity["metadataOrigin"], must_be_overlay=False,
                         expected_identity=diffusers_identity["importIdentity"])
    expected_import = diffusers_identity["importIdentity"]
    diffusers_root = str(Path(diffusers_identity["metadataOrigin"]).resolve(strict=True).parent)
diffusers_module = importlib.import_module("diffusers")
if str(Path(diffusers_module.__file__).resolve(strict=True)) != expected_import["origin"]:
    raise RuntimeError("Diffusers loaded from an unexpected origin")
if sorted(str(Path(value).resolve(strict=True)) for value in list(diffusers_module.__path__)) != expected_import["searchLocations"]:
    raise RuntimeError("Diffusers loaded with an unexpected package path")
dummy_type = importlib.import_module("diffusers.utils.import_utils").DummyObject
for spec_record in payload["specs"]:
    for symbol in spec_record["spec"].get("requiredDiffusersSymbols", []):
        value = diffusers_module
        for part in symbol.split("."):
            if not hasattr(value, part):
                raise RuntimeError("Diffusers lacks a reviewed optional-runtime symbol")
            value = getattr(value, part)
        if (
            not inspect.isclass(value)
            or getattr(value, "__name__", None) != symbol.split(".")[-1]
            or not str(getattr(value, "__module__", "")).startswith("diffusers")
            or not inside_root(inspect.getfile(value), diffusers_root)
            or isinstance(value, dummy_type)
            or ".utils.dummy_" in str(getattr(value, "__module__", ""))
        ):
            raise RuntimeError("Diffusers resolved a dummy optional-runtime symbol")
    required_method_parameters = {
        item["method"]: set(item.get("requiredParameters", []))
        for item in spec_record["spec"].get("pipelineAdapterMethods", [])
    }
    for pipeline_symbol in spec_record["spec"].get("pipelineAdapterSymbols", []):
        pipeline_class = getattr(diffusers_module, pipeline_symbol, None)
        if not inspect.isclass(pipeline_class) or isinstance(pipeline_class, dummy_type):
            raise RuntimeError("Diffusers lacks a real reviewed pipeline adapter class")
        for method_name, parameter_names in required_method_parameters.items():
            method = getattr(pipeline_class, method_name, None)
            if not callable(method) or not parameter_names.issubset(inspect.signature(method).parameters):
                raise RuntimeError("A reviewed Diffusers pipeline adapter signature drifted")
    if (
        spec_record.get("kind") == "optional_runtime"
        and "add_weighted_adapter"
        not in spec_record["spec"].get("excludedQualificationSymbols", [])
    ):
        raise RuntimeError("The unproven weighted-adapter merge API must remain excluded")
if any(spec_record["spec"].get("requirePeftBackend") for spec_record in payload["specs"]):
    if importlib.import_module("diffusers.utils").USE_PEFT_BACKEND is not True:
        raise RuntimeError("Diffusers did not enable its reviewed PEFT backend")

python_identity = payload["binding"]["python"]
if (
    sys.implementation.name != python_identity["implementation"]
    or platform.python_version() != python_identity["version"]
    or str(sys.implementation.cache_tag or "") != python_identity["cacheTag"]
    or sys.hexversion != python_identity["hexVersion"]
):
    raise RuntimeError("Python identity drifted during validation")

print(json.dumps({"status": "passed", "packages": observed,
                  **({"diffusersProvider": provider_observed} if provider is not None else {})}, sort_keys=True))
'''


def run_fresh_validation(
    site_packages: Path,
    *,
    packages: Iterable[dict[str, Any]],
    binding: dict[str, Any],
    specs: Iterable[dict[str, Any]],
    lease: InstallLease,
    timeout: int = 180,
    trusted_file_seal: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate exact versions, origins, symbols, and host binding in ``-I``."""

    package_list, spec_list = list(packages), list(specs)
    provider = declared_diffusers_provider(package_list, spec_list)
    expected_names = [str(package["distribution"]) for package in package_list]
    before_seal = (
        observed_overlay_file_seal(site_packages)
        if trusted_file_seal is not None
        else overlay_file_seal(site_packages, expected_names)
    )
    if trusted_file_seal is not None and before_seal != trusted_file_seal:
        raise RuntimeError("The staged overlay does not match its catalog-derived file seal.")
    payload = {
        "sitePackages": str(site_packages.resolve(strict=True)),
        "packages": package_list,
        "binding": binding,
        "bindingDigest": binding_digest(binding),
        "specs": spec_list,
        **({"diffusersProvider": provider} if provider is not None else {}),
        "trustedFileSeal": before_seal,
    }
    validation_environment = {
        key: value
        for key, value in os.environ.items()
        if key.upper() not in {"PYTHONPATH", "PYTHONHOME"}
    }
    validation_environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "DIFFUSERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": "-1",
        }
    )
    with tempfile.TemporaryDirectory(prefix="modiff-overlay-validation-") as temporary:
        validation_root = Path(temporary).resolve(strict=True)
        if any(record["spec"].get("hubKernel") for record in spec_list):
            for key in ("HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
                validation_environment[key] = str(validation_root)
        payload_path = validation_root / "payload.json"
        payload_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(payload_body) > 4 * 1024 * 1024:
            raise RuntimeError("The isolated validation payload exceeds its safe limit.")
        payload_path.write_bytes(payload_body)
        result = run_cancellable_command(
            [
                sys.executable,
                "-I",
                "-s",
                "-B",
                "-c",
                _VALIDATION_SCRIPT,
                str(payload_path),
                hashlib.sha256(payload_body).hexdigest(),
            ],
            environment=validation_environment,
            lease=lease,
            timeout=timeout,
            cwd=validation_root,
        )
    detail = None
    if result["stdout"].strip():
        try:
            detail = json.loads(result["stdout"].strip().splitlines()[-1])
        except ValueError:
            detail = None
    expected = sorted(str(package["distribution"]) for package in payload["packages"])
    observed = (
        sorted(str(package.get("distribution")) for package in detail.get("packages", []))
        if isinstance(detail, dict) and isinstance(detail.get("packages"), list)
        else []
    )
    passed = (
        result["returnCode"] == 0
        and isinstance(detail, dict)
        and detail.get("status") == "passed"
        and observed == expected
        and not lease.cancel_event.is_set()
        and (
            observed_overlay_file_seal(site_packages)
            if trusted_file_seal is not None
            else overlay_file_seal(site_packages, expected_names)
        )
        == before_seal
    )
    return {
        "status": "passed" if passed else "failed",
        "returnCode": result["returnCode"],
        "detail": detail if passed else None,
        "error": None if passed else "The isolated optional-runtime validation failed.",
        "elapsedSeconds": result["elapsedSeconds"],
        "binding": binding if passed else None,
        "bindingDigest": binding_digest(binding) if passed else None,
        "fileSeal": before_seal if passed else None,
    }
