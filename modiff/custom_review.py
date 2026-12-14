"""Inert source review. Only a lease-protected handler may publish or restore files."""

import base64
import json
import os
import platform
import secrets
import tempfile
import threading
import time
from pathlib import Path
from itertools import islice

from modiff.custom_extensions import (
    ExtensionError, ExtensionStore, MAX_TOTAL_BYTES, _linked, _preview, _replace_record,
    code_identity, dependencies, module_name, python_node_files, source_files,
)

LIFETIME = 900
RETAIN = 4


def _text(files):
    return {key: data.decode("utf-8", "replace") for key, data in files.items()}


def _snapshot(store, name):
    return store.root / (".approved-" + module_name(name) + ".json")


def remember(store, item, files):
    """One last-good snapshot per module, outside its importable package."""
    deps = item["dependencies"]
    if item["codeHash"] != code_identity(files, deps):
        raise ExtensionError("Source changed before approval.")
    payload = {"hash": item["codeHash"], "deps": deps,
               "files": {k: base64.b64encode(v).decode("ascii") for k, v in files.items()}}
    dest = _snapshot(store, item["name"])
    if dest.is_file() and not _linked(dest) and item["approvedHash"] == item["codeHash"]:
        try:
            if _previous(store, item)[0] == files:
                return
        except ExtensionError:
            pass  # Rebuild only from the newly verified, executable identity.
    fd, path = tempfile.mkstemp(dir=store.root, prefix=".approved-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f)
        _replace_record(path, dest)
    finally:
        Path(path).unlink(missing_ok=True)


def _previous(store, item):
    path = _snapshot(store, item["name"])
    if not item["approvedHash"] or not path.exists():
        return {}, []
    if _linked(path) or path.stat().st_size > 2 * MAX_TOTAL_BYTES:
        raise ExtensionError("Invalid approved source archive.")
    try:
        record = json.loads(path.read_bytes())
        files = {k: base64.b64decode(v, validate=True) for k, v in record["files"].items()}
        if record["hash"] == item["approvedHash"] == code_identity(files, record["deps"]):
            return files, record["deps"]
    except (KeyError, AttributeError, ValueError, TypeError, RecursionError):
        pass
    raise ExtensionError("Previous source could not be verified.")


def conflicts(previous, current):
    for action, before in previous.items():
        if action not in current:
            yield f"{action} was removed."
            continue
        params = current[action]["params"]
        for key, field in before["params"].items():
            other = params.get(key)
            if other is None:
                yield f"{action}.{key} was removed or renamed."
            elif any(other.get(k) != field.get(k) for k in ("type", "display", "fallbackFor", "isInput")):
                yield f"{action}.{key} changed its type, direction or binding."
        for key, field in params.items():
            if field.get("display") != "output" and field.get("required", True) and "default" not in field:
                old = before["params"].get(key)
                if not old or not old.get("required", True) or "default" in old:
                    yield f"{action}.{key} now requires a value."


def _usage(data_dir, key):
    """Bound inspection to local workflow documents. No execution or source lookup."""
    result = {"matched": [], "checked": 0, "incomplete": False}
    if not data_dir:
        return result
    from modiff.workflow_store import _root, _read, _LOCK
    folder = _root(data_dir)
    if _linked(folder):
        return dict(result, incomplete=True)
    budget = 64 * 1024 * 1024
    for index, path in enumerate(islice(folder.glob("*.json"), 513)):
        if index >= 512:
            result["incomplete"] = True
            break
        try:
            with _LOCK:
                if _linked(path) or not path.is_file() or path.stat().st_size > min(budget, MAX_TOTAL_BYTES):
                    result["incomplete"] = True
                    continue
                budget -= path.stat().st_size
                doc = _read(path)
            result["checked"] += 1
            pending = [doc["snapshot"]]
            matches = []
            while pending:
                obj = pending.pop()
                if isinstance(obj, dict):
                    if obj.get("module") == key and isinstance(obj.get("action"), str):
                        matches.append(obj["action"][:96])
                    pending.extend(v for v in obj.values() if isinstance(v, (list, dict)))
                elif isinstance(obj, list):
                    pending.extend(v for v in obj if isinstance(v, (list, dict)))
            if matches:
                result["matched"].append({"title": str(doc.get("title") or path.stem)[:160],
                                          "intent": doc["intent"], "actions": sorted(set(matches))[:32]})
        except (OSError, ValueError, RecursionError):
            result["incomplete"] = True
    return result


def history(store, item, data_dir=None):
    files = source_files(Path(item["path"]))
    if code_identity(files, dependencies(files)) != item["codeHash"]:
        raise ExtensionError("Source changed during inspection. Check again.")
    old, deps = _previous(store, item)
    prior = _preview(old)["nodes"] if old else {}
    return dict(module=item, backend=platform.node(), source=_text(files), previous=_text(old),
                previousDependencies=deps, conflicts=list(conflicts(prior, item["preview"]["nodes"])),
                usage=_usage(data_dir, item["moduleKey"]),
                canRestore=bool(old and files.keys() == old.keys() and files != old))


def restore(store, name, current, previous):
    """Restore only matching file sets. Never delete an operator's extra files."""
    item = store.inspect(name)
    if current != item["codeHash"] or previous != item["approvedHash"]:
        raise ExtensionError("Source changed. Check again.")
    old, _ = _previous(store, item)
    path = Path(item["path"])
    files = source_files(path)
    if not old or files.keys() != old.keys() or current != code_identity(files, dependencies(files)):
        raise ExtensionError("Cannot restore a different file set. Use a separate copy.")
    store.disable(name)
    # Take destination paths only from a fresh bounded scan, never the archive.
    for key in (["main.py"] if path.is_file() else files):
        target = path if path.is_file() else path / key
        if files[key] == old[key]:
            continue
        if _linked(target) or target.read_bytes() != files[key]:
            raise ExtensionError("Source changed. Source remains disabled.")
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".restore-")
        try:
            with os.fdopen(fd, "wb") as writer:
                writer.write(old[key])
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)


def _write(root, files):
    for key, content in files.items():
        target = Path(root) / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


class Reviews:
    """Per-server, single-use, short-lived reviews. No registry or import effects."""

    def __init__(self):
        self.items = {}
        self.lock = threading.Lock()
        self.timer = None

    def _expire(self):
        with self.lock:
            now = time.monotonic()
            self.items = {key: value for key, value in self.items.items() if value[0] > now}
            self.timer = None
            if self.items:
                self._schedule()

    def _schedule(self):
        if self.timer is None:
            delay = max(0, next(iter(self.items.values()))[0] - time.monotonic())
            self.timer = threading.Timer(delay, self._expire)
            self.timer.daemon = True
            self.timer.start()

    def cancel(self, token):
        with self.lock:
            return self.items.pop(token, None)

    def prepare(self, store, body):
        kind = body["kind"]
        name = module_name(body["name"])
        if store.path(name).exists():
            raise ExtensionError("Module already exists. Review it in Manage or choose another module name.")
        if kind not in ("local", "git", "hub", "file"):
            raise ExtensionError("Choose a Python file, backend path, Git or Hugging Face.")
        revision, source = body.get("revision"), body.get("source")
        if kind == "file":
            if not isinstance(body.get("content"), str) or source or revision:
                raise ExtensionError("Supply only Python file contents and a module name.")
        elif ("content" in body or not isinstance(source, str) or not 0 < len(source) <= 4096
              or (revision is not None and (kind == "local" or not isinstance(revision, str) or len(revision) > 256))):
            raise ExtensionError("Check the source path and revision.")
        with tempfile.TemporaryDirectory(prefix="modiff-review-") as temp:
            scratch = ExtensionStore(Path(temp) / "pending")
            if kind == "file":
                _write(scratch.root / name, python_node_files(body["content"].encode()))
                item = scratch.inspect(name)
            else:
                if kind in ("git", "hub"):
                    from modiff.custom_extension_source import resolve_git_extension, resolve_hub_extension
                    resolved = (resolve_git_extension if kind == "git" else resolve_hub_extension)(source, revision)
                    source, revision = resolved["source"], resolved["revision"]
                item = scratch.stage(name=name, kind=kind, source=source, revision=revision)
            files = source_files(scratch.path(name))
        item.update(kind=kind, path=str(store.root / name))
        token = secrets.token_urlsafe(32)
        with self.lock:
            while len(self.items) >= RETAIN:
                del self.items[next(iter(self.items))]
            self.items[token] = time.monotonic() + LIFETIME, item, files
            self._schedule()
        return dict(token=token, module=item, backend=platform.node(), source=_text(files),
                    previous={}, previousDependencies=[], conflicts=[], expiresIn=LIFETIME)

    def publish(self, store, token, code_hash):
        pending = self.cancel(token)
        if not pending or pending[0] < time.monotonic():
            raise ExtensionError("This review expired. Inspect again.")
        _, item, files = pending
        deps = dependencies(files)
        if code_hash != item["codeHash"] or code_identity(files, deps) != code_hash:
            raise ExtensionError("Code or dependencies changed. Review again.")
        if any(dep["status"] != "satisfied" for dep in deps):
            raise ExtensionError("Resolve the listed dependencies before enabling.")
        name = item["name"]
        with tempfile.TemporaryDirectory(prefix="modiff-publish-") as tmp:
            _write(tmp, files)
            store.stage(name=name, kind="local", source=tmp)
        store._save(name, {"kind": item["kind"], "revision": item["revision"], "enabled": False})
        return store.inspect(name)
