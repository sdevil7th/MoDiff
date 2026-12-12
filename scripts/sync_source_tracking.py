"""Finish a paired npm install without changing the selected accelerator stack."""

from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def migrate_headless(root, uv, version, sync, verify):
    """Cache both wheels before replacing the former Gallery provider."""
    legacy = "opencv-python-headless"
    for dist in metadata.distributions():
        for requirement in map(Requirement, dist.requires or ()):
            if canonicalize_name(requirement.name) == legacy and (not requirement.marker or requirement.marker.evaluate()):
                raise SystemExit(f"{dist.metadata['Name']} requires {legacy}. Use a separate MoDiff environment.")
    if metadata.distribution(legacy).read_text("direct_url.json"):
        raise SystemExit("The installed headless OpenCV uses a custom source. Use the MoDiff installer to repair it.")

    previous = f"{legacy}=={version}"
    pip = [uv, "pip"]
    python = ["--python", sys.executable]
    with TemporaryDirectory(prefix="modiff-tracking-") as scratch:
        env = {**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix}
        if env.get("UV_NO_CACHE", "").lower() in {"1", "true", "yes", "on"}:
            env.update(UV_NO_CACHE="false", UV_CACHE_DIR=str(Path(scratch) / "cache"))
        # Both operations below can fail without changing the running environment.
        subprocess.run([*pip, "install", *python, "--target", str(Path(scratch) / "previous"),
                        "--no-deps", "--only-binary", ":all:", previous], env=env, check=True)
        subprocess.run(sync, cwd=root, check=True,
                       env={**env, "UV_PROJECT_ENVIRONMENT": str(Path(scratch) / "candidate")})
        try:
            subprocess.run([*pip, "uninstall", *python, legacy], check=True)
            subprocess.run([*sync, "--offline"], cwd=root, env=env, check=True)
            subprocess.run(verify, cwd=root, check=True)
        except (subprocess.SubprocessError, KeyboardInterrupt):
            # These wheels share files under cv2. Remove the replacement before restoring its predecessor.
            try:
                metadata.version("opencv-python")
            except metadata.PackageNotFoundError:
                pass
            else:
                subprocess.run([*pip, "uninstall", *python, "opencv-python"], check=True)
            subprocess.run([*pip, "install", *python, "--offline", "--no-deps", "--reinstall-package", legacy, previous],
                           check=True, env=env)
            raise


def main():
    root = Path(__file__).resolve().parents[1]
    if not (root / ".venv").samefile(sys.prefix):
        raise SystemExit("Use the paired MoDiff backend's virtual environment.")
    providers = {}
    for name in ("opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless"):
        try:
            providers[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    if len(providers) > 1:
        raise SystemExit("Multiple packages own cv2 in the backend. Repair it with the MoDiff installer.")
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    version = next(p["version"] for p in lock["package"] if p["name"] == "opencv-python")
    verify = [sys.executable, "-c", "from modiff.mask_motion import verify_motion_tracking; verify_motion_tracking()"]
    if any(name.startswith("opencv-contrib") for name in providers):
        raise SystemExit("The installed OpenCV contrib wheel supplies additional APIs. Use a separate MoDiff environment.")
    if providers.get("opencv-python") != version:
        from modiff.tool_locks import resolve_uv

        uv = resolve_uv(root / ".modiff")
        command = [uv, "sync", "--locked", "--inexact", "--only-group", "motion-tracking"]
        try:
            numpy_version = metadata.version("numpy")
        except metadata.PackageNotFoundError:
            pass
        else:
            if int(numpy_version.split(".")[0]) < 2:
                raise SystemExit("OpenCV requires NumPy 2. Update the backend with its normal accelerator setup.")
            command.extend(["--no-install-package", "numpy"])
        if "opencv-python-headless" in providers:
            migrate_headless(root, uv, providers["opencv-python-headless"], command, verify)
            return
        subprocess.run(command, check=True, cwd=root, env={**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix})
    # A fresh interpreter also works on Windows, where a loaded DLL cannot be replaced.
    subprocess.run(verify, cwd=root, check=True)


if __name__ == "__main__":
    from filelock import FileLock

    with FileLock(str(Path(sys.prefix) / ".modiff-source-tracking.lock"), timeout=180):
        main()
