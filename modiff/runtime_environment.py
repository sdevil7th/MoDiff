"""Process defaults that must be applied before importing Torch.

Windows wheels cannot all use expandable CUDA segments. On Linux ROCm,
expandable segments can exhaust file descriptors before device memory. Use
PyTorch's default GPU allocator on those runtimes, return unused Windows CPU
allocator pages promptly, and preserve explicit operator settings.
"""

from __future__ import annotations

import os
import importlib.metadata
import json
import re
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path


def rocm_library_directory(
    environment: Mapping[str, str],
    *,
    system_root: Path = Path("/opt/rocm"),
) -> Path | None:
    """Select one ROCm SDK prefix for a child process using the Ryzen wheels."""
    configured_root = environment.get("ROCM_PATH") or environment.get("HIP_PATH")
    roots = (Path(configured_root),) if configured_root else (system_root, system_root / "core")
    return next((root / "lib" for root in roots if (root / "lib").is_dir()), None)


def configure_rocm_library_path(
    environment: MutableMapping[str, str],
    *,
    system_root: Path = Path("/opt/rocm"),
) -> None:
    library_dir = rocm_library_directory(environment, system_root=system_root)
    if library_dir is None:
        return
    sdk = str(library_dir.resolve())
    paths = [sdk]
    if existing := environment.get("LD_LIBRARY_PATH"):
        paths.extend(path for path in existing.split(os.pathsep) if path != sdk)
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    environment.setdefault("ROCM_PATH", str(library_dir.parent))
    environment.setdefault("HIP_PATH", str(library_dir.parent))
    environment.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")


def configure_launch_profile(
    environment: MutableMapping[str, str],
    *,
    venv: Path,
    project: Path,
) -> None:
    """Apply the selected Ryzen profile before exec so the OS loader sees its SDK."""
    if not sys.platform.startswith("linux"):
        return
    from modiff.runtime_profile import read_state

    profile = environment.get("MODIFF_RUNTIME_PROFILE") or (read_state(venv) or {}).get("profile")
    if not profile and venv.resolve() == (project / ".venv").resolve():
        # Older project-managed installations recorded the selection only in the journal.
        try:
            journal = json.loads((project / ".modiff" / "install-state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            journal = None
        if isinstance(journal, dict):
            profile = journal.get("profile")
    if profile == "amd-rocm-linux":
        configure_rocm_library_path(environment)


def prepare_worker_environment(*, project: Path) -> None:
    """Give a direct `main.py --worker` the supervisor's pre-import settings."""
    if not sys.platform.startswith("linux"):
        return
    # ImageIO normally runs os.setpgrp in a forked FFmpeg child. Calling
    # Python before exec can deadlock after Torch starts native threads.
    os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
    inherited = os.environ.get("LD_LIBRARY_PATH")
    configure_launch_profile(os.environ, venv=Path(sys.prefix), project=project)
    if os.environ.get("LD_LIBRARY_PATH") != inherited:
        # The native loader reads this path at process startup. The resolver
        # prepends the selected SDK only once, so the replacement, and workers
        # already launched by the supervisor, proceed without another exec.
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], os.environ)


def configure_allocator(
    environment: MutableMapping[str, str] | None = None,
    *,
    platform_name: str | None = None,
    torch_version: str | None = None,
) -> dict[str, str | bool | None]:
    environment = os.environ if environment is None else environment
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name == "win32":
        # Windows Torch uses mimalloc. Its delayed purge can retain freed tensor
        # pages while idle, starving the next Auto plan even after owner cleanup.
        # Apply the supported startup option before Torch loads its allocator;
        # GPU allocator overrides must not bypass this independent host default.
        environment.setdefault("MIMALLOC_PURGE_DELAY", "0")
    explicit_key = next(
        (key for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF") if key in environment),
        None,
    )
    if explicit_key is not None:
        value = environment[explicit_key]
        return {
            "source": "operator",
            "variable": explicit_key,
            "setting": value,
            "warning": (
                "This Windows PyTorch build may not support expandable_segments; remove that option if it warns."
                if platform_name == "win32" and "expandable_segments:True" in value.replace(" ", "")
                else None
            ),
        }
    if platform_name.startswith("linux"):
        if torch_version is None:
            try:
                torch_version = importlib.metadata.version("torch")
            except importlib.metadata.PackageNotFoundError:
                torch_version = ""
        if "+rocm" in torch_version.lower():
            return {"source": "torch_default", "variable": None, "setting": None, "warning": None}
        version = re.match(r"^(\d+)\.(\d+)", torch_version)
        modern = version is not None and tuple(map(int, version.groups())) >= (2, 9)
        variable = "PYTORCH_ALLOC_CONF" if modern else "PYTORCH_CUDA_ALLOC_CONF"
        environment[variable] = "expandable_segments:True"
        return {"source": "platform_default", "variable": variable, "setting": "expandable_segments:True", "warning": None}
    return {"source": "torch_default", "variable": None, "setting": None, "warning": None}


def configure_model_loading(
    environment: MutableMapping[str, str] | None = None,
    *,
    platform_name: str | None = None,
) -> None:
    """Set official loader defaults before model-library imports.

    Windows CPU allocations made by short-lived loader threads can remain
    committed after another thread frees the tensors. Load serially by default
    there; keep the existing parallel default elsewhere. Each operator setting
    is independent, including an explicitly empty value.
    """
    environment = os.environ if environment is None else environment
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name == "win32":
        environment.setdefault("HF_ENABLE_PARALLEL_LOADING", "0")
        environment.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    else:
        environment.setdefault("HF_ENABLE_PARALLEL_LOADING", "YES")


def diffusers_parallel_loading_enabled() -> bool:
    """Read the reviewed loader's captured flag without importing its runtime.

    ModelMixin captures a copy at import. Later environment or constants edits
    cannot make its active parallel loader serial. Unknown loaded contracts use
    the conservative parallel reserve; a future import reads the current env.
    """
    for name in ("diffusers.models.modeling_utils", "diffusers.utils.constants"):
        module = sys.modules.get(name)
        if module is not None:
            value = vars(module).get("HF_ENABLE_PARALLEL_LOADING")
            return value if type(value) is bool else True
    return os.environ.get("HF_ENABLE_PARALLEL_LOADING", "").upper() in {"1", "ON", "YES", "TRUE"}
