"""Finish a paired npm install without changing the selected accelerator stack."""

from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import tomllib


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
    if providers and "opencv-python" not in providers:
        # An older installation may already own cv2. Never overwrite its files.
        print("Checking motion tracking with the existing OpenCV provider.")
    elif providers.get("opencv-python") != version:
        from modiff.tool_locks import resolve_uv

        command = [resolve_uv(root / ".modiff"), "sync", "--locked", "--inexact", "--only-group", "motion-tracking"]
        try:
            numpy_version = metadata.version("numpy")
        except metadata.PackageNotFoundError:
            pass
        else:
            if int(numpy_version.split(".")[0]) < 2:
                raise SystemExit("OpenCV requires NumPy 2. Update the backend with its normal accelerator setup.")
            command.extend(["--no-install-package", "numpy"])
        subprocess.run(command, check=True, cwd=root, env={**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix})
    # A fresh interpreter also works on Windows, where a loaded DLL cannot be replaced.
    subprocess.run(
        [sys.executable, "-c", "from modiff.mask_motion import verify_motion_tracking; verify_motion_tracking()"],
        cwd=root, check=True,
    )


if __name__ == "__main__":
    main()
