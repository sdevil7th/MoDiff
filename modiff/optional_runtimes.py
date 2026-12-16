"""Declarative contracts for workflow-specific optional model runtimes.

This module is intentionally Python-standard-library only.  Registry discovery,
template browsing, and Auto planning may inspect these contracts and local
distribution metadata, but must never import, install, or activate the declared
packages. Installation and activation are performed only by the app-owned
optional-runtime endpoints.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path
from types import MappingProxyType


OPTIONAL_RUNTIME_SCHEMA_VERSION = 1
QUALIFICATION_WORKLOAD_CUDA_NF4 = "cuda-nf4-v1"
DIFFUSERS_FLUX3_RUNTIME_PROFILE_ID = "huggingface-diffusers-flux3-7ecb1e1"
DIFFUSERS_VIDEO_RUNTIME_PROFILE_ID = "huggingface-diffusers-video-d0b9b1b"
DIFFUSERS_H3_IMAGE_RUNTIME_PROFILE_ID = "huggingface-diffusers-h3-image-875373a"
DIFFUSERS_IDEOGRAM46_RUNTIME_PROFILE_ID = "huggingface-diffusers-ideogram46-7db8167"
DIFFUSERS_COMFY_RUNTIME_PROFILE_ID = "huggingface-diffusers-comfy-7db8167-kitchen-0243"
DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID = "huggingface-diffusers-flux3-7ecb1e1-bitsandbytes-0.50.0"
TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID = "huggingface-transformers-peft-5.14.1-0.20.0"
TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID = "huggingface-transformers-main-96fe6dce-peft-0.20.0"
GALLERY_MEDIA_RUNTIME_PROFILE_ID = "gallery-media-opencv-5.0.0.93-pyav-18.1.0"
TORCHAO_RUNTIME_PROFILE_ID = "pytorch-torchao-0.17.0"
WINDOWS_TRITON_RUNTIME_PROFILE_ID = "triton-windows-3.6.0.post26"
METAL_KERNELS_RUNTIME_PROFILE_ID = "huggingface-metal-kernels-0.16.0"
AITER_KERNELS_RUNTIME_PROFILE_ID = "huggingface-aiter-kernels-0.16.0"
HUB_KERNEL_PROFILES = MappingProxyType({
    METAL_KERNELS_RUNTIME_PROFILE_ID: "metal_flash_hub",
    AITER_KERNELS_RUNTIME_PROFILE_ID: "aiter_flash_hub",
})
_WINDOWS_TRITON_TORCH = "2.11.0+cu128"
TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID = "huggingface-transformers-main-96fe6dce-peft-0.20.0-quanto-0.2.7"
TRANSFORMERS_MAIN_PEFT_GGUF_RUNTIME_PROFILE_ID = "huggingface-transformers-main-96fe6dce-peft-0.20.0-gguf-0.19.0"
TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_RUNTIME_PROFILE_ID = (
    "huggingface-transformers-main-96fe6dce-peft-0.20.0-bitsandbytes-0.50.0"
)
TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID = "huggingface-transformers-peft-5.17.0-0.20.0"
TRANSFORMERS_MAIN_COMMIT = "96fe6dce36cc929a5ffd3e34296554c4cb6b669e"
TRANSFORMERS_MAIN_REVIEW_BASE_COMMIT = "a597f974857b3d92939971296bc0deb93d33d780"
TRANSFORMERS_MAIN_REVIEWED_DELTA_PATHS = (
    "tests/models/axk1/test_modeling_axk1.py",
    "tests/models/gemma/test_modeling_gemma.py",
)
_MAX_OBSERVED_VERSION_LENGTH = 128

_OPTIONAL_RUNTIME_TARGETS = (
    ("linux", "cp312", "x86_64"),
    ("linux", "cp312", "arm64"),
    ("macos", "cp312", "x86_64"),
    ("macos", "cp312", "arm64"),
    ("windows", "cp312", "x86_64"),
    ("windows", "cp312", "arm64"),
)


def optional_runtime_target(
    *,
    platform_name: str | None = None,
    machine: str | None = None,
) -> tuple[str, str]:
    """Return one normalized runtime target without importing optional packages."""

    selected_platform = str(platform_name or "").strip().lower()
    if not selected_platform:
        selected_platform = (
            "windows" if sys.platform.startswith("win") else "macos" if sys.platform == "darwin" else "linux"
        )
    selected_machine = str(machine or platform.machine()).strip().lower()
    normalized_machine = {
        "amd64": "x86_64",
        "x64": "x86_64",
        "aarch64": "arm64",
    }.get(selected_machine, selected_machine)
    return selected_platform, normalized_machine


_PURE_RUNTIME_WHEELS = (
    (
        "transformers",
        "5.14.1",
        "transformers-5.14.1-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/6f/67/8d85ca2323233ae3c0365a659c4e52ee1f587b440e4bc577e7d8e4416d0f/transformers-5.14.1-py3-none-any.whl",
        "9db974c4079ede2d1a3ea7ca5a240df33f2cc26fc2b36ba64c5f2a4f43b6e725",
        11625234,
    ),
    (
        "peft",
        "0.20.0",
        "peft-0.20.0-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/28/79/13bcabb8048126422d5c4b880575d40886c726f354db88cfeed4325525bb/peft-0.20.0-py3-none-any.whl",
        "0fbba16ffebfad3de96e06f2da6860fd860292324b85b6141909fa1e26ea9233",
        775777,
    ),
    (
        "typer",
        "0.27.1",
        "typer-0.27.1-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/43/89/9518bc0c3929bee36b3a4a8e3daddd6e03f92f9961c66d4983b837160543/typer-0.27.1-py3-none-any.whl",
        "53150287edd11baeb4e4722c8e394fcdf8181c0ae89485cba8d25c778d5edd56",
        122874,
    ),
    (
        "annotated-doc",
        "0.0.5",
        "annotated_doc-0.0.5-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/3e/30/e900b21425a860e195f32e37657aa1f7c7f2b1bfb26f03ca209b90933c06/annotated_doc-0.0.5-py3-none-any.whl",
        "117bac03a25ede5df5440e855b32d556049ca169ead221505badf432fed4b101",
        5302,
    ),
    (
        "rich",
        "15.0.0",
        "rich-15.0.0-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/82/3b/64d4899d73f91ba49a8c18a8ff3f0ea8f1c1d75481760df8c68ef5235bf5/rich-15.0.0-py3-none-any.whl",
        "33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb",
        310654,
    ),
    (
        "markdown-it-py",
        "4.2.0",
        "markdown_it_py-4.2.0-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/b3/81/4da04ced5a082363ecfa159c010d200ecbd959ae410c10c0264a38cac0f5/markdown_it_py-4.2.0-py3-none-any.whl",
        "9f7ebbcd14fe59494226453aed97c1070d83f8d24b6fc3a3bcf9a38092641c4a",
        91687,
    ),
    (
        "mdurl",
        "0.1.2",
        "mdurl-0.1.2-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/b3/38/89ba8ad64ae25be8de66a6d463314cf1eb366222074cfda9ee839c56a4b4/mdurl-0.1.2-py3-none-any.whl",
        "84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8",
        9979,
    ),
    (
        "pygments",
        "2.20.0",
        "pygments-2.20.0-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/f4/7e/a72dd26f3b0f4f2bf1dd8923c85f7ceb43172af56d63c7383eb62b332364/pygments-2.20.0-py3-none-any.whl",
        "81a9e26dd42fd28a23a2d169d86d7ac03b46e2f8b59ed4698fb4785f946d0176",
        1231151,
    ),
    (
        "shellingham",
        "1.5.4",
        "shellingham-1.5.4-py2.py3-none-any.whl",
        "https://files.pythonhosted.org/packages/e0/f9/0595336914c5619e5f28a1fb793285925a8cd4b432c9da0a987836c7f822/shellingham-1.5.4-py2.py3-none-any.whl",
        "7ecfff8f2fd72616f7481040475a65b2bf8af90a56c89140852d1120324e8686",
        9755,
    ),
)
_TOKENIZERS_RUNTIME_WHEELS = {
    ("linux", "x86_64"): (
        "tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "https://files.pythonhosted.org/packages/2e/76/932be4b50ef6ccedf9d3c6639b056a967a86258c6d9200643f01269211ca/tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67",
        3274982,
    ),
    ("linux", "arm64"): (
        "tokenizers-0.22.2-cp39-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
        "https://files.pythonhosted.org/packages/d6/84/7990e799f1309a8b87af6b948f31edaa12a3ed22d11b352eaf4f4b2e5753/tokenizers-0.22.2-cp39-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
        "2249487018adec45d6e3554c71d46eb39fa8ea67156c640f7513eb26f318cec7",
        3290736,
    ),
    ("macos", "x86_64"): (
        "tokenizers-0.22.2-cp39-abi3-macosx_10_12_x86_64.whl",
        "https://files.pythonhosted.org/packages/92/97/5dbfabf04c7e348e655e907ed27913e03db0923abb5dfdd120d7b25630e1/tokenizers-0.22.2-cp39-abi3-macosx_10_12_x86_64.whl",
        "544dd704ae7238755d790de45ba8da072e9af3eea688f698b137915ae959281c",
        3100275,
    ),
    ("macos", "arm64"): (
        "tokenizers-0.22.2-cp39-abi3-macosx_11_0_arm64.whl",
        "https://files.pythonhosted.org/packages/2e/47/174dca0502ef88b28f1c9e06b73ce33500eedfac7a7692108aec220464e7/tokenizers-0.22.2-cp39-abi3-macosx_11_0_arm64.whl",
        "1e418a55456beedca4621dbab65a318981467a2b188e982a23e117f115ce5001",
        2981472,
    ),
    ("windows", "x86_64"): (
        "tokenizers-0.22.2-cp39-abi3-win_amd64.whl",
        "https://files.pythonhosted.org/packages/65/71/0670843133a43d43070abeb1949abfdef12a86d490bea9cd9e18e37c5ff7/tokenizers-0.22.2-cp39-abi3-win_amd64.whl",
        "c9ea31edff2968b44a88f97d784c2f16dc0729b8b143ed004699ebca91f05c48",
        2747786,
    ),
    ("windows", "arm64"): (
        "tokenizers-0.22.2-cp39-abi3-win_arm64.whl",
        "https://files.pythonhosted.org/packages/72/f4/0de46cfa12cdcbcd464cc59fde36912af405696f687e53a091fb432f694c/tokenizers-0.22.2-cp39-abi3-win_arm64.whl",
        "9ce725d22864a1e965217204946f830c37876eee3b2ba6fc6255e8e903d5fcbc",
        2612133,
    ),
}

_QUANTO_LINUX_X86_64_WHEELS = (
    (
        "optimum-quanto",
        "0.2.7",
        "optimum_quanto-0.2.7-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/8d/33/4ad914b0ae7e46296fe00d76d084be351fef69816b3498ed32a178471c8a/optimum_quanto-0.2.7-py3-none-any.whl",
        "1369b1d9a4a197f88c0d1c67e8d950694e5b86ce4c9f3878e178d5be35339f61",
        165_285,
    ),
    (
        "ninja",
        "1.13.0",
        "ninja-1.13.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "https://files.pythonhosted.org/packages/ed/de/0e6edf44d6a04dabd0318a519125ed0415ce437ad5a1ec9b9be03d9048cf/ninja-1.13.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "fb46acf6b93b8dd0322adc3a4945452a4e774b75b91293bafcc7b7f8e6517dfa",
        180_716,
    ),
)

_GGUF_RUNTIME_WHEEL = (
    "gguf",
    "0.19.0",
    "gguf-0.19.0-py3-none-any.whl",
    "https://files.pythonhosted.org/packages/b3/bb/d71d6da82763528c2c2ed6b59a9d6142c6595545a4c448e2085d155e88c2/gguf-0.19.0-py3-none-any.whl",
    "70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd",
    118_475,
)

_BITSANDBYTES_LINUX_X86_64_WHEEL = (
    "bitsandbytes",
    "0.50.0",
    "bitsandbytes-0.50.0-py3-none-manylinux_2_24_x86_64.whl",
    "https://files.pythonhosted.org/packages/22/08/9501f4fc830448a6862bd5313df94a7dd1ae678f4f81087b96569d4a6f8b/bitsandbytes-0.50.0-py3-none-manylinux_2_24_x86_64.whl",
    "173d137610468bec9cddbaa2e049254e97792657ab984e3e737bec1772c1668c",
    40_860_117,
)


def _quanto_linux_x86_64_artifact_locks() -> tuple[dict, ...]:
    return tuple(
        {
            "distribution": distribution,
            "version": version,
            "filename": filename,
            "url": url,
            "sha256": sha256,
            "byteSize": byte_size,
            "platform": "linux",
            "pythonTag": "cp312",
            "machine": "x86_64",
        }
        for distribution, version, filename, url, sha256, byte_size in _QUANTO_LINUX_X86_64_WHEELS
    )


def _gguf_artifact_locks() -> tuple[dict, ...]:
    distribution, version, filename, url, sha256, byte_size = _GGUF_RUNTIME_WHEEL
    return tuple(
        {
            "distribution": distribution,
            "version": version,
            "filename": filename,
            "url": url,
            "sha256": sha256,
            "byteSize": byte_size,
            "platform": platform_name,
            "pythonTag": python_tag,
            "machine": machine,
        }
        for platform_name, python_tag, machine in _OPTIONAL_RUNTIME_TARGETS
    )


def _bitsandbytes_linux_x86_64_artifact_locks() -> tuple[dict, ...]:
    distribution, version, filename, url, sha256, byte_size = _BITSANDBYTES_LINUX_X86_64_WHEEL
    return (
        {
            "distribution": distribution,
            "version": version,
            "filename": filename,
            "url": url,
            "sha256": sha256,
            "byteSize": byte_size,
            "platform": "linux",
            "pythonTag": "cp312",
            "machine": "x86_64",
        },
    )


def _transformers_peft_artifact_locks() -> tuple[dict, ...]:
    locks = []
    for platform_name, python_tag, machine in _OPTIONAL_RUNTIME_TARGETS:
        tokenizers = _TOKENIZERS_RUNTIME_WHEELS[(platform_name, machine)]
        wheels = (
            _PURE_RUNTIME_WHEELS[0],
            _PURE_RUNTIME_WHEELS[1],
            ("tokenizers", "0.22.2", *tokenizers),
            *_PURE_RUNTIME_WHEELS[2:],
        )
        for distribution, version, filename, url, sha256, byte_size in wheels:
            locks.append(
                {
                    "distribution": distribution,
                    "version": version,
                    "filename": filename,
                    "url": url,
                    "sha256": sha256,
                    "byteSize": byte_size,
                    "platform": platform_name,
                    "pythonTag": python_tag,
                    "machine": machine,
                }
            )
    return tuple(locks)


def _transformers_main_source_build() -> dict:
    return {
        "schemaVersion": 1,
        "distribution": "transformers",
        "version": "5.16.0.dev0",
        "sourceArtifact": {
            "kind": "github_commit_tarball",
            "repository": "huggingface/transformers",
            "commit": TRANSFORMERS_MAIN_COMMIT,
            "archiveRoot": f"transformers-{TRANSFORMERS_MAIN_COMMIT}",
            "filename": f"transformers-{TRANSFORMERS_MAIN_COMMIT}.tar.gz",
            "url": (f"https://codeload.github.com/huggingface/transformers/tar.gz/{TRANSFORMERS_MAIN_COMMIT}"),
            "sha256": "e9903aec337657fd8ae1fd1e7812efed159c2cf4444e83e7fc877e252127e1b3",
            "byteSize": 20_532_315,
        },
        "recipe": "modiff_pure_python_wheel_v1",
        "pythonTag": "py3",
        "sourceDateEpoch": 315_532_800,
        "sourceFiles": ["LICENSE", "README.md", "pyproject.toml", "setup.py"],
        "sourceTrees": ["src/transformers"],
        "buildDependencies": [],
        "wheelMetadata": {
            "summary": "Transformers: the model-definition framework for state-of-the-art machine learning models in text, vision, audio, and multimodal models, for both inference and training.",
            "license": "Apache 2.0 License",
            "requiresPython": ">=3.10.0",
            "requiresDist": [
                "huggingface-hub>=1.5.0,<2.0",
                "numpy>=1.17",
                "packaging>=20.0",
                "pyyaml>=5.1",
                "regex>=2025.10.22",
                "tokenizers>=0.22.0,<=0.23.0",
                "typer",
                "safetensors>=0.8.0",
                "tqdm>=4.60",
            ],
            "consoleScripts": {
                "transformers": "transformers.cli.transformers:main",
            },
            "packageRoot": "src",
            "licenseFile": "LICENSE",
        },
        "outputWheel": {
            "distribution": "transformers",
            "version": "5.16.0.dev0",
            "filename": "transformers-5.16.0.dev0-py3-none-any.whl",
            "sha256": "8a439d25595c6dde486cfbd5a6ed8158e0fe7554ec236491668425e11952898f",
            "byteSize": 52_395_984,
            "platform": "any",
            "pythonTag": "py3",
            "machine": "any",
        },
    }


@dataclass(frozen=True)
class OptionalRuntimePackageContract:
    """One exact distribution in a reviewed optional-runtime specification."""

    distribution: str
    import_name: str
    version: str
    publisher: str
    project_url: str
    distribution_url: str
    license: str
    role: str
    required_symbols: tuple[str, ...]
    required_class_symbols: tuple[str, ...] = ()

    @property
    def requirement(self) -> str:
        return f"{self.distribution}=={self.version}"

    def to_spec_dict(self) -> dict:
        return {
            "distribution": self.distribution,
            "importName": self.import_name,
            "requiredVersion": self.version,
            "requirement": self.requirement,
            # Provenance and license are reviewed contract declarations, not
            # claims derived from mutable installed-distribution metadata.
            "publisher": self.publisher,
            "projectUrl": self.project_url,
            "distributionUrl": self.distribution_url,
            "license": self.license,
            "role": self.role,
            "requiredSymbols": list(self.required_symbols),
            "requiredClassSymbols": list(self.required_class_symbols),
        }


@dataclass(frozen=True)
class OptionalRuntimeBaseContract:
    """One dependency deliberately supplied by the verified base profile."""

    distribution: str
    import_name: str
    specifier: str = ""
    platforms: tuple[str, ...] = ()

    def to_spec_dict(self) -> dict:
        value = {
            "distribution": self.distribution,
            "importName": self.import_name,
            "specifier": self.specifier,
        }
        if self.platforms:
            value["platforms"] = list(self.platforms)
        return value


@dataclass(frozen=True)
class OptionalRuntimeTargetContract:
    """Qualification and action policy for one exact OS/architecture target."""

    platform: str
    machine: str
    contract_state: str
    cutover_ready: bool
    install_action_available: bool
    activation_available: bool

    def __post_init__(self) -> None:
        if (
            (self.platform, "cp312", self.machine) not in _OPTIONAL_RUNTIME_TARGETS
            or self.contract_state not in {"qualified", "candidate_unqualified"}
            or any(
                type(value) is not bool
                for value in (
                    self.cutover_ready,
                    self.install_action_available,
                    self.activation_available,
                )
            )
            or len(
                {
                    self.cutover_ready,
                    self.install_action_available,
                    self.activation_available,
                }
            )
            != 1
            or (self.contract_state == "qualified") != self.cutover_ready
        ):
            raise ValueError("Invalid optional-runtime target contract.")

    def to_spec_dict(self) -> dict:
        return {
            "platform": self.platform,
            "machine": self.machine,
            "contractState": self.contract_state,
            "cutoverReady": self.cutover_ready,
            "installActionAvailable": self.install_action_available,
            "activationAvailable": self.activation_available,
        }


@dataclass(frozen=True)
class OptionalRuntimeProfile:
    """An exact composite runtime contract that is not yet executable."""

    id: str
    label: str
    packages: tuple[OptionalRuntimePackageContract, ...]
    base_packages: tuple[OptionalRuntimeBaseContract, ...]
    required_diffusers_symbols: tuple[str, ...] = ()
    require_peft_backend: bool = False
    artifact_locks: tuple[dict, ...] = ()
    source_builds: tuple[dict, ...] = ()
    pipeline_adapter_symbols: tuple[str, ...] = ()
    excluded_qualification_symbols: tuple[str, ...] = ()
    pipeline_adapter_methods: tuple[tuple[str, tuple[str, ...]], ...] = ()
    contract_state: str = "candidate_unqualified"
    install_policy: str = "explicit_first_use"
    cutover_ready: bool = False
    install_action_available: bool = False
    activation_available: bool = False
    target_contracts: tuple[OptionalRuntimeTargetContract, ...] = ()
    satisfies_profiles: tuple[tuple[str, str], ...] = ()
    incompatible_distributions: tuple[str, ...] = ()
    provides_diffusers: bool = False
    qualification_workload: str | None = None
    hub_kernel: dict | None = None

    def __post_init__(self) -> None:
        if type(self.provides_diffusers) is not bool:
            raise ValueError("Diffusers provider selection must be an explicit boolean.")
        if self.provides_diffusers:
            staged = [package for package in self.packages if package.distribution == "diffusers"]
            if (len(staged) != 1 or staged[0].role != "runtime_root"
                    or staged[0].import_name != "diffusers"
                    or any(package.distribution in {"torch", "torchvision", "transformers", "peft"}
                           for package in self.packages)
                    or any(package.distribution == "diffusers" for package in self.base_packages)):
                raise ValueError("A Diffusers provider requires one exact root and preserves all other base model libraries.")
        elif any(package.distribution == "diffusers" for package in self.packages):
            raise ValueError("Staging Diffusers requires an explicit provider declaration.")
        if self.qualification_workload is not None:
            if (type(self.qualification_workload) is not str
                    or self.qualification_workload != QUALIFICATION_WORKLOAD_CUDA_NF4):
                raise ValueError("Optional-runtime qualification requires a supported declared workload.")
            auxiliary = tuple(package for package in self.packages if package.distribution == "bitsandbytes")
            if (not self.provides_diffusers or len(auxiliary) != 1 or auxiliary[0].version != "0.50.0"):
                raise ValueError("CUDA NF4 qualification requires an explicit Diffusers/bitsandbytes 0.50.0 closure.")
        targets = tuple((contract.platform, contract.machine) for contract in self.target_contracts)
        if len(set(targets)) != len(targets):
            raise ValueError("Optional-runtime target contracts must be unique.")

    def contract_for_target(
        self,
        *,
        platform_name: str | None = None,
        machine: str | None = None,
    ) -> OptionalRuntimeTargetContract:
        """Resolve effective actions for one explicit target, failing closed."""

        selected_platform, selected_machine = optional_runtime_target(
            platform_name=platform_name,
            machine=machine,
        )
        if not self.target_contracts:
            return OptionalRuntimeTargetContract(
                platform=selected_platform,
                machine=selected_machine,
                contract_state=self.contract_state,
                cutover_ready=self.cutover_ready,
                install_action_available=self.install_action_available,
                activation_available=self.activation_available,
            )
        matches = tuple(
            contract
            for contract in self.target_contracts
            if contract.platform == selected_platform and contract.machine == selected_machine
        )
        if len(matches) == 1:
            return matches[0]
        return OptionalRuntimeTargetContract(
            platform=selected_platform,
            machine=selected_machine,
            contract_state="unsupported_target",
            cutover_ready=False,
            install_action_available=False,
            activation_available=False,
        )

    def to_spec_dict(self) -> dict:
        """Return immutable fields used to identify the exact reviewed spec."""

        spec = {
            "schemaVersion": OPTIONAL_RUNTIME_SCHEMA_VERSION,
            "id": self.id,
            "label": self.label,
            "contractState": self.contract_state,
            "cutoverReady": self.cutover_ready,
            "installActionAvailable": self.install_action_available,
            "activationAvailable": self.activation_available,
            "installPolicy": self.install_policy,
            "targetContracts": [contract.to_spec_dict() for contract in self.target_contracts],
            "packages": [package.to_spec_dict() for package in self.packages if package.role == "runtime_root"],
            "stagedPackages": [package.to_spec_dict() for package in self.packages],
            "baseRequirements": [package.to_spec_dict() for package in self.base_packages],
            "requiredDiffusersSymbols": list(self.required_diffusers_symbols),
            "requirePeftBackend": self.require_peft_backend,
            "artifactLocks": [dict(artifact) for artifact in self.artifact_locks],
            "pipelineAdapterSymbols": list(self.pipeline_adapter_symbols),
            "excludedQualificationSymbols": list(self.excluded_qualification_symbols),
            "pipelineAdapterMethods": [
                {"method": method, "requiredParameters": list(parameters)}
                for method, parameters in self.pipeline_adapter_methods
            ],
        }
        if self.provides_diffusers:
            spec["providesDiffusers"] = True
        if self.hub_kernel is not None:
            # Bind the Hub code as well as the wheel set to install consent.
            spec["hubKernel"] = deepcopy(self.hub_kernel)
        if self.qualification_workload is not None:
            spec["qualificationWorkload"] = self.qualification_workload
        if self.satisfies_profiles:
            spec["satisfiesProfiles"] = [
                {"id": profile_id, "specDigest": spec_digest} for profile_id, spec_digest in self.satisfies_profiles
            ]
        if self.source_builds:
            spec["sourceBuilds"] = [deepcopy(source_build) for source_build in self.source_builds]
        if self.incompatible_distributions:
            spec["incompatibleDistributions"] = list(self.incompatible_distributions)
        return spec

    @property
    def spec_digest(self) -> str:
        canonical = json.dumps(
            self.to_spec_dict(),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


_TRANSFORMERS_PEFT_PROFILE = OptionalRuntimeProfile(
    id=TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID,
    label="Hugging Face Transformers + PEFT",
    packages=(
        OptionalRuntimePackageContract(
            distribution="transformers",
            import_name="transformers",
            version="5.14.1",
            publisher="Hugging Face",
            project_url="https://github.com/huggingface/transformers",
            distribution_url="https://pypi.org/project/transformers/",
            license="Apache-2.0",
            role="runtime_root",
            required_symbols=(
                "Qwen2_5_VLForConditionalGeneration",
                "Qwen2Tokenizer",
                "Qwen2VLProcessor",
                "AutoConfig",
                "AutoTokenizer",
                "AutoModelForCausalLM",
                "LlamaForCausalLM",
                "CLIPImageProcessor",
                "CLIPVisionModel",
                "UMT5EncoderModel",
                "T5EncoderModel",
                "T5Tokenizer",
                "T5TokenizerFast",
                "PreTrainedModel",
                "PreTrainedTokenizerFast",
                "CLIPTextModel",
                "CLIPTextModelWithProjection",
                "CLIPTokenizer",
                "CLIPVisionModelWithProjection",
                "SiglipImageProcessor",
                "SiglipVisionModel",
                "Qwen2TokenizerFast",
                "Qwen3ForCausalLM",
                "Qwen3Model",
                "Qwen3VLForConditionalGeneration",
                "Qwen3VLProcessor",
                "AutoProcessor",
                "AutoModelForImageTextToText",
                "Idefics3ForConditionalGeneration",
                "Idefics3Processor",
                "AutoModelForMultimodalLM",
                "JanusForConditionalGeneration",
                "JanusProcessor",
                "JanusImageProcessor",
                "AutoModelForSpeechSeq2Seq",
                "AutoModelForCTC",
                "AnyToAnyPipeline",
                "pipeline",
                "Mistral3Model",
                "Mistral3ForConditionalGeneration",
                "Ministral3ForCausalLM",
                "GlmImageForConditionalGeneration",
                "GlmImageProcessor",
                "ByT5Tokenizer",
                "BitsAndBytesConfig",
                "GemmaModel",
                "Gemma2Model",
                "GemmaPreTrainedModel",
                "Gemma2PreTrainedModel",
                "GemmaTokenizer",
                "GemmaTokenizerFast",
                "transformers.models.t5gemma.modeling_t5gemma:T5GemmaEncoder",
                "LlamaTokenizer",
                "LlamaTokenizerFast",
                "transformers.core_model_loading:tqdm",
                "transformers.utils.logging:tqdm",
                "transformers.utils.logging:get_verbosity",
                "transformers.utils.logging:set_verbosity",
            ),
            required_class_symbols=(
                "Qwen2_5_VLForConditionalGeneration",
                "Qwen2Tokenizer",
                "Qwen2VLProcessor",
                "AutoConfig",
                "AutoTokenizer",
                "AutoModelForCausalLM",
                "LlamaForCausalLM",
                "CLIPImageProcessor",
                "CLIPVisionModel",
                "UMT5EncoderModel",
                "T5EncoderModel",
                "T5Tokenizer",
                "T5TokenizerFast",
                "PreTrainedModel",
                "PreTrainedTokenizerFast",
                "CLIPTextModel",
                "CLIPTextModelWithProjection",
                "CLIPTokenizer",
                "CLIPVisionModelWithProjection",
                "SiglipImageProcessor",
                "SiglipVisionModel",
                "Qwen2TokenizerFast",
                "Qwen3ForCausalLM",
                "Qwen3Model",
                "Qwen3VLForConditionalGeneration",
                "Qwen3VLProcessor",
                "AutoProcessor",
                "AutoModelForImageTextToText",
                "Idefics3ForConditionalGeneration",
                "Idefics3Processor",
                "AutoModelForMultimodalLM",
                "JanusForConditionalGeneration",
                "JanusProcessor",
                "JanusImageProcessor",
                "AutoModelForSpeechSeq2Seq",
                "AutoModelForCTC",
                "AnyToAnyPipeline",
                "Mistral3Model",
                "Mistral3ForConditionalGeneration",
                "Ministral3ForCausalLM",
                "GlmImageForConditionalGeneration",
                "GlmImageProcessor",
                "ByT5Tokenizer",
                "BitsAndBytesConfig",
                "GemmaModel",
                "Gemma2Model",
                "GemmaPreTrainedModel",
                "Gemma2PreTrainedModel",
                "GemmaTokenizer",
                "GemmaTokenizerFast",
                "transformers.models.t5gemma.modeling_t5gemma:T5GemmaEncoder",
                "LlamaTokenizer",
                "LlamaTokenizerFast",
            ),
        ),
        OptionalRuntimePackageContract(
            distribution="peft",
            import_name="peft",
            version="0.20.0",
            publisher="Hugging Face",
            project_url="https://github.com/huggingface/peft",
            distribution_url="https://pypi.org/project/peft/",
            license="Apache-2.0",
            role="runtime_root",
            required_symbols=(
                "LoraConfig",
                "PeftConfig",
                "PeftModel",
                "inject_adapter_in_model",
                "set_peft_model_state_dict",
                "tuners.tuners_utils.BaseTunerLayer",
                "tuners.lora.layer.LoraLayer",
                "utils.other._get_submodules",
                "utils.save_and_load.get_peft_model_state_dict",
                "peft.utils.hotswap:check_hotswap_configs_compatible",
                "peft.utils.hotswap:hotswap_adapter_from_state_dict",
                "peft.utils.hotswap:prepare_model_for_compiled_hotswap",
            ),
            required_class_symbols=(
                "LoraConfig",
                "PeftConfig",
                "PeftModel",
                "tuners.tuners_utils.BaseTunerLayer",
                "tuners.lora.layer.LoraLayer",
            ),
        ),
        OptionalRuntimePackageContract(
            distribution="tokenizers",
            import_name="tokenizers",
            version="0.22.2",
            publisher="Hugging Face",
            project_url="https://github.com/huggingface/tokenizers",
            distribution_url="https://pypi.org/project/tokenizers/",
            license="Apache-2.0",
            role="runtime_dependency",
            required_symbols=("Tokenizer", "tokenizers.tokenizers:Tokenizer"),
            required_class_symbols=("Tokenizer", "tokenizers.tokenizers:Tokenizer"),
        ),
        OptionalRuntimePackageContract(
            distribution="typer",
            import_name="typer",
            version="0.27.1",
            publisher="FastAPI",
            project_url="https://github.com/fastapi/typer",
            distribution_url="https://pypi.org/project/typer/",
            license="MIT",
            role="runtime_dependency",
            required_symbols=("Typer",),
            required_class_symbols=("Typer",),
        ),
        OptionalRuntimePackageContract(
            distribution="annotated-doc",
            import_name="annotated_doc",
            version="0.0.5",
            publisher="FastAPI",
            project_url="https://github.com/fastapi/annotated-doc",
            distribution_url="https://pypi.org/project/annotated-doc/",
            license="MIT",
            role="runtime_dependency",
            required_symbols=("Doc",),
            required_class_symbols=("Doc",),
        ),
        OptionalRuntimePackageContract(
            distribution="rich",
            import_name="rich",
            version="15.0.0",
            publisher="Textualize",
            project_url="https://github.com/Textualize/rich",
            distribution_url="https://pypi.org/project/rich/",
            license="MIT",
            role="runtime_dependency",
            required_symbols=("print",),
        ),
        OptionalRuntimePackageContract(
            distribution="markdown-it-py",
            import_name="markdown_it",
            version="4.2.0",
            publisher="Executable Books",
            project_url="https://github.com/executablebooks/markdown-it-py",
            distribution_url="https://pypi.org/project/markdown-it-py/",
            license="MIT",
            role="runtime_dependency",
            required_symbols=("MarkdownIt",),
            required_class_symbols=("MarkdownIt",),
        ),
        OptionalRuntimePackageContract(
            distribution="mdurl",
            import_name="mdurl",
            version="0.1.2",
            publisher="Executable Books",
            project_url="https://github.com/executablebooks/mdurl",
            distribution_url="https://pypi.org/project/mdurl/",
            license="MIT",
            role="runtime_dependency",
            required_symbols=("encode",),
        ),
        OptionalRuntimePackageContract(
            distribution="pygments",
            import_name="pygments",
            version="2.20.0",
            publisher="Pygments",
            project_url="https://github.com/pygments/pygments",
            distribution_url="https://pypi.org/project/Pygments/",
            license="BSD-2-Clause",
            role="runtime_dependency",
            required_symbols=("highlight",),
        ),
        OptionalRuntimePackageContract(
            distribution="shellingham",
            import_name="shellingham",
            version="1.5.4",
            publisher="Sarugaku",
            project_url="https://github.com/sarugaku/shellingham",
            distribution_url="https://pypi.org/project/shellingham/",
            license="ISC",
            role="runtime_dependency",
            required_symbols=("detect_shell",),
        ),
    ),
    # These transitive dependencies remain owned by the reviewed base profile.
    # Their exact observed versions and metadata origins are frozen into each
    # validation binding; the accelerator lock digest alone is not sufficient.
    base_packages=tuple(
        OptionalRuntimeBaseContract(
            distribution=distribution,
            import_name=import_name,
            specifier=specifier,
        )
        for distribution, import_name, specifier in (
            ("accelerate", "accelerate", ">=0.21.0"),
            ("anyio", "anyio", ""),
            ("certifi", "certifi", ""),
            ("click", "click", ""),
            ("filelock", "filelock", ""),
            ("fsspec", "fsspec", ""),
            ("h11", "h11", ""),
            ("hf-xet", "hf_xet", ""),
            ("httpcore", "httpcore", ""),
            ("httpx", "httpx", ""),
            ("huggingface-hub", "huggingface_hub", ">=1.5.0,<2.0"),
            ("idna", "idna", ""),
            ("jinja2", "jinja2", ""),
            ("markupsafe", "markupsafe", ""),
            ("mpmath", "mpmath", ""),
            ("networkx", "networkx", ""),
            ("numpy", "numpy", ">=1.17"),
            ("packaging", "packaging", ">=20.0"),
            ("pillow", "PIL", ">=10.0.1,<=15.0"),
            ("protobuf", "google.protobuf", ">=6.31.1"),
            ("psutil", "psutil", ""),
            ("pyyaml", "yaml", ">=5.1"),
            ("regex", "regex", ">=2025.10.22"),
            ("safetensors", "safetensors", ">=0.8.0"),
            ("sentencepiece", "sentencepiece", ">=0.2.0"),
            ("setuptools", "setuptools", ""),
            ("sympy", "sympy", ""),
            ("torch", "torch", ">=2.6.0"),
            ("torchvision", "torchvision", ">=0.21.0"),
            ("tqdm", "tqdm", ">=4.60"),
            ("typing-extensions", "typing_extensions", ""),
        )
    )
    + (
        OptionalRuntimeBaseContract(
            distribution="colorama",
            import_name="colorama",
            specifier="",
            platforms=("windows",),
        ),
    ),
    required_diffusers_symbols=(
        "ComponentSpec",
        "ComponentsManager",
        "ModularPipeline",
        "AutoencoderKLWan",
        "BitsAndBytesConfig",
        "QwenImagePipeline",
        "QwenImageControlNetModel",
        "QwenImageControlNetPipeline",
        "QwenImageLayeredPipeline",
        "QwenImageEditPipeline",
        "QwenImageEditPlusPipeline",
        "QwenImageImg2ImgPipeline",
        "QwenImageInpaintPipeline",
        "QwenImageEditInpaintPipeline",
        "ChromaImg2ImgPipeline",
        "ChromaInpaintPipeline",
        "LTX2Pipeline",
        "QwenImageModularPipeline",
        "QwenImageEditModularPipeline",
        "QwenImageEditPlusModularPipeline",
        "QwenImageLayeredModularPipeline",
        "MiniMaxMusic3ModularPipeline",
        "AnimateDiffPAGPipeline",
        "AnimateDiffVideoToVideoPipeline",
        "AnimateDiffControlNetPipeline",
        "AnimateDiffVideoToVideoControlNetPipeline",
        "CogVideoXVideoToVideoPipeline",
        "WanVACEPipeline",
        "WanVideoToVideoPipeline",
        "WanPipeline",
        "WanImageToVideoPipeline",
        "WanModularPipeline",
        "WanImage2VideoModularPipeline",
        "LTXConditionPipeline",
        "AceStepPipeline",
        "StableAudioPipeline",
        "LongCatAudioDiTPipeline",
        "AudioLDM2Pipeline",
        "ShapEPipeline",
        "ShapEImg2ImgPipeline",
        "StableDiffusionXLModularPipeline",
        "StableDiffusionXLPipeline",
        "StableDiffusionXLImg2ImgPipeline",
        "StableDiffusionXLInpaintPipeline",
        "StableDiffusionControlNetPipeline",
        "StableDiffusionControlNetImg2ImgPipeline",
        "StableDiffusionControlNetInpaintPipeline",
        "StableDiffusionControlNetPAGPipeline",
        "StableDiffusionControlNetPAGInpaintPipeline",
        "StableDiffusionXLControlNetPipeline",
        "StableDiffusionXLControlNetImg2ImgPipeline",
        "StableDiffusionXLControlNetInpaintPipeline",
        "StableDiffusionXLControlNetPAGPipeline",
        "StableDiffusionXLControlNetPAGImg2ImgPipeline",
        "ZImageImg2ImgPipeline",
        "ZImageInpaintPipeline",
        "FluxImg2ImgPipeline",
        "FluxInpaintPipeline",
        "FluxPipeline",
        "Flux2KleinPipeline",
        "Flux2KleinInpaintPipeline",
        "FluxKontextPipeline",
        "FluxKontextInpaintPipeline",
        "FluxFillPipeline",
        "FluxControlPipeline",
        "FluxControlImg2ImgPipeline",
        "FluxControlInpaintPipeline",
        "FluxPriorReduxPipeline",
        "FluxModularPipeline",
        "FluxKontextModularPipeline",
        "Flux2KleinModularPipeline",
        "ErnieImagePipeline",
        "ErnieImageTransformer2DModel",
        "AutoencoderKLFlux2",
        "GlmImagePipeline",
        "GlmImageTransformer2DModel",
        "HunyuanDiTPipeline",
        "HunyuanDiTControlNetPipeline",
        "HunyuanDiT2DModel",
        "HunyuanDiT2DControlNetModel",
        "JoyImageEditPipeline",
        "JoyImageEditPlusPipeline",
        "JoyImageEditTransformer3DModel",
        "JoyImageEditPlusTransformer3DModel",
        "Kandinsky3Pipeline",
        "Kandinsky3Img2ImgPipeline",
        "Kandinsky3UNet",
        "LongCatImagePipeline",
        "LongCatImageEditPipeline",
        "LongCatImageTransformer2DModel",
        "LuminaPipeline",
        "LuminaNextDiT2DModel",
        "Lumina2Pipeline",
        "Lumina2Transformer2DModel",
        "OmniGenPipeline",
        "OmniGenTransformer2DModel",
        "OvisImagePipeline",
        "OvisImageTransformer2DModel",
        "PRXPipeline",
        "PRXTransformer2DModel",
        "NucleusMoEImagePipeline",
        "NucleusMoEImageTransformer2DModel",
        "AutoencoderKLQwenImage",
    ),
    require_peft_backend=True,
    # Exact locks do not enable installation by themselves. Qualification,
    # action availability, activation, and cutover remain separate gates.
    artifact_locks=_transformers_peft_artifact_locks(),
    pipeline_adapter_symbols=(
        "AceStepPipeline",
        "FluxPipeline",
        "Flux2KleinPipeline",
        "LTXConditionPipeline",
        "QwenImagePipeline",
        "QwenImageControlNetPipeline",
        "QwenImageLayeredPipeline",
        "QwenImageEditPipeline",
        "QwenImageEditPlusPipeline",
        "QwenImageImg2ImgPipeline",
        "QwenImageInpaintPipeline",
        "ChromaImg2ImgPipeline",
        "ChromaInpaintPipeline",
        "LTX2Pipeline",
        "StableDiffusionXLPipeline",
        "StableDiffusionXLImg2ImgPipeline",
        "StableDiffusionXLInpaintPipeline",
        "ZImageImg2ImgPipeline",
        "ZImageInpaintPipeline",
        "FluxImg2ImgPipeline",
        "FluxInpaintPipeline",
        "FluxKontextInpaintPipeline",
        "Flux2KleinInpaintPipeline",
        "WanPipeline",
    ),
    excluded_qualification_symbols=("add_weighted_adapter",),
    pipeline_adapter_methods=(
        ("load_lora_weights", ("pretrained_model_name_or_path_or_dict", "adapter_name", "hotswap")),
        ("set_adapters", ("adapter_names", "adapter_weights")),
        ("delete_adapters", ("adapter_names",)),
        ("fuse_lora", ("components", "lora_scale", "safe_fusing", "adapter_names")),
        ("unfuse_lora", ("components",)),
        ("unload_lora_weights", ()),
        ("get_list_adapters", ()),
        ("enable_lora_hotswap", ("kwargs",)),
    ),
    # Windows and Linux x86-64 have executable qualification evidence. Other
    # architectures stay base-delivered until the same qualifier runs there.
    contract_state="qualified_platform_scoped",
    cutover_ready=True,
    install_action_available=True,
    activation_available=True,
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name,
            machine=machine,
            contract_state=(
                "qualified"
                if (platform_name, machine) in {("linux", "x86_64"), ("windows", "x86_64")}
                else "candidate_unqualified"
            ),
            cutover_ready=(platform_name, machine) in {("linux", "x86_64"), ("windows", "x86_64")},
            install_action_available=(platform_name, machine) in {("linux", "x86_64"), ("windows", "x86_64")},
            activation_available=(platform_name, machine) in {("linux", "x86_64"), ("windows", "x86_64")},
        )
        for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS
    ),
)


_TRANSFORMERS_MAIN_PEFT_PROFILE = replace(
    _TRANSFORMERS_PEFT_PROFILE,
    id=TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
    label="Hugging Face Transformers main + PEFT (Linux x86-64 qualified)",
    packages=(
        replace(
            _TRANSFORMERS_PEFT_PROFILE.packages[0],
            version="5.16.0.dev0",
            distribution_url=(f"https://github.com/huggingface/transformers/commit/{TRANSFORMERS_MAIN_COMMIT}"),
        ),
        *_TRANSFORMERS_PEFT_PROFILE.packages[1:],
    ),
    artifact_locks=tuple(
        dict(artifact)
        for artifact in _TRANSFORMERS_PEFT_PROFILE.artifact_locks
        if artifact["distribution"] != "transformers"
    ),
    source_builds=(_transformers_main_source_build(),),
    # Actions are admitted by exact target contracts below. Keep the profile
    # defaults closed so no unlisted or newly detected platform inherits the
    # Linux qualification.
    contract_state="qualified_platform_scoped",
    cutover_ready=False,
    install_action_available=False,
    activation_available=False,
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name,
            machine=machine,
            contract_state=(
                "qualified" if (platform_name, machine) == ("linux", "x86_64") else "candidate_unqualified"
            ),
            cutover_ready=(platform_name, machine) == ("linux", "x86_64"),
            install_action_available=(platform_name, machine) == ("linux", "x86_64"),
            activation_available=(platform_name, machine) == ("linux", "x86_64"),
        )
        for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS
    ),
)


_TRANSFORMERS_MAIN_PEFT_QUANTO_PROFILE = replace(
    _TRANSFORMERS_MAIN_PEFT_PROFILE,
    id=TRANSFORMERS_MAIN_PEFT_QUANTO_RUNTIME_PROFILE_ID,
    label="Transformers main + PEFT + Optimum Quanto 0.2.7 (Linux x86-64 candidate)",
    packages=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.packages,
        OptionalRuntimePackageContract(
            distribution="optimum-quanto",
            import_name="optimum.quanto",
            version="0.2.7",
            publisher="Hugging Face",
            project_url="https://github.com/huggingface/optimum-quanto",
            distribution_url="https://pypi.org/project/optimum-quanto/0.2.7/",
            license="Apache-2.0",
            role="runtime_root",
            required_symbols=("freeze", "quantize"),
        ),
        OptionalRuntimePackageContract(
            distribution="ninja",
            import_name="ninja",
            version="1.13.0",
            publisher="Kitware and contributors",
            project_url="https://github.com/scikit-build/ninja-python-distributions",
            distribution_url="https://pypi.org/project/ninja/1.13.0/",
            license="Apache-2.0 AND BSD-3-Clause",
            role="runtime_dependency",
            required_symbols=("ninja",),
        ),
    ),
    required_diffusers_symbols=tuple(
        dict.fromkeys((*_TRANSFORMERS_MAIN_PEFT_PROFILE.required_diffusers_symbols, "QuantoConfig"))
    ),
    artifact_locks=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.artifact_locks,
        *_quanto_linux_x86_64_artifact_locks(),
    ),
    contract_state="candidate_unqualified",
    cutover_ready=False,
    install_action_available=False,
    activation_available=False,
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name,
            machine=machine,
            contract_state=(
                "qualified" if (platform_name, machine) == ("linux", "x86_64") else "candidate_unqualified"
            ),
            cutover_ready=(platform_name, machine) == ("linux", "x86_64"),
            install_action_available=(platform_name, machine) == ("linux", "x86_64"),
            activation_available=(platform_name, machine) == ("linux", "x86_64"),
        )
        for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS
    ),
    satisfies_profiles=(
        (
            TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
            _TRANSFORMERS_MAIN_PEFT_PROFILE.spec_digest,
        ),
    ),
)


_TRANSFORMERS_MAIN_PEFT_GGUF_PROFILE = replace(
    _TRANSFORMERS_MAIN_PEFT_PROFILE,
    id=TRANSFORMERS_MAIN_PEFT_GGUF_RUNTIME_PROFILE_ID,
    label="Transformers main + PEFT + GGUF 0.19.0 (Linux x86-64 qualified)",
    packages=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.packages,
        OptionalRuntimePackageContract(
            distribution="gguf",
            import_name="gguf",
            version="0.19.0",
            publisher="ggml.org and llama.cpp contributors",
            project_url="https://github.com/ggml-org/llama.cpp",
            distribution_url="https://pypi.org/project/gguf/0.19.0/",
            license="MIT",
            role="runtime_root",
            required_symbols=("GGUFReader",),
        ),
    ),
    required_diffusers_symbols=tuple(
        dict.fromkeys(
            (
                *_TRANSFORMERS_MAIN_PEFT_PROFILE.required_diffusers_symbols,
                "GGUFQuantizationConfig",
                "FluxTransformer2DModel",
            )
        )
    ),
    artifact_locks=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.artifact_locks,
        *_gguf_artifact_locks(),
    ),
    contract_state="qualified_platform_scoped",
    cutover_ready=False,
    install_action_available=False,
    activation_available=False,
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name,
            machine=machine,
            contract_state=(
                "qualified" if (platform_name, machine) == ("linux", "x86_64") else "candidate_unqualified"
            ),
            cutover_ready=(platform_name, machine) == ("linux", "x86_64"),
            install_action_available=(platform_name, machine) == ("linux", "x86_64"),
            activation_available=(platform_name, machine) == ("linux", "x86_64"),
        )
        for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS
    ),
    satisfies_profiles=(
        (
            TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
            _TRANSFORMERS_MAIN_PEFT_PROFILE.spec_digest,
        ),
    ),
)


_TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE = replace(
    _TRANSFORMERS_MAIN_PEFT_PROFILE,
    id=TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_RUNTIME_PROFILE_ID,
    label="Transformers main + PEFT + bitsandbytes 0.50.0 (Linux x86-64 qualified)",
    packages=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.packages,
        OptionalRuntimePackageContract(
            distribution="bitsandbytes",
            import_name="bitsandbytes",
            version="0.50.0",
            publisher="bitsandbytes contributors",
            project_url="https://github.com/bitsandbytes-foundation/bitsandbytes",
            distribution_url="https://pypi.org/project/bitsandbytes/0.50.0/",
            license="MIT",
            role="runtime_root",
            required_symbols=("functional.dequantize_4bit", "nn.Linear4bit"),
            required_class_symbols=("nn.Linear4bit",),
        ),
    ),
    artifact_locks=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.artifact_locks,
        *_bitsandbytes_linux_x86_64_artifact_locks(),
    ),
    contract_state="qualified_platform_scoped",
    cutover_ready=False,
    install_action_available=False,
    activation_available=False,
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name,
            machine=machine,
            contract_state=(
                "qualified" if (platform_name, machine) == ("linux", "x86_64") else "candidate_unqualified"
            ),
            cutover_ready=(platform_name, machine) == ("linux", "x86_64"),
            install_action_available=(platform_name, machine) == ("linux", "x86_64"),
            activation_available=(platform_name, machine) == ("linux", "x86_64"),
        )
        for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS
    ),
    satisfies_profiles=(
        (
            TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
            _TRANSFORMERS_MAIN_PEFT_PROFILE.spec_digest,
        ),
    ),
)


_GALLERY_MEDIA_PROFILE = replace(
    _TRANSFORMERS_MAIN_PEFT_PROFILE,
    id=GALLERY_MEDIA_RUNTIME_PROFILE_ID,
    label="OpenCV 5.0.0.93",
    packages=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.packages,
        OptionalRuntimePackageContract(
            distribution="opencv-python-headless",
            import_name="cv2",
            version="5.0.0.93",
            publisher="OpenCV on Wheels",
            project_url="https://github.com/opencv/opencv-python",
            distribution_url="https://pypi.org/project/opencv-python-headless/",
            license="Apache-2.0 AND MIT; bundled third-party notices",
            role="runtime_root",
            required_symbols=(
                "Canny",
                "GaussianBlur",
                "Sobel",
                "calcOpticalFlowFarneback",
                "cvtColor",
                "remap",
            ),
        ),
    ),
    # OpenCV needs NumPy 2. Video decoding uses the PyAV already pinned in the base.
    base_packages=(
        *(
            replace(package, specifier=">=2,<3") if package.distribution == "numpy" else package
            for package in _TRANSFORMERS_MAIN_PEFT_PROFILE.base_packages
        ),
        OptionalRuntimeBaseContract("av", "av", "==18.1.1"),
    ),
    artifact_locks=(
        *_TRANSFORMERS_MAIN_PEFT_PROFILE.artifact_locks,
        {
            "distribution": "opencv-python-headless",
            "version": "5.0.0.93",
            "filename": "opencv_python_headless-5.0.0.93-cp37-abi3-manylinux_2_28_x86_64.whl",
            "url": (
                "https://files.pythonhosted.org/packages/9b/21/"
                "f6ef335f6e65724aa78b8d792b48d40a48c381715f1e62f5a5049e09d07e/"
                "opencv_python_headless-5.0.0.93-cp37-abi3-manylinux_2_28_x86_64.whl"
            ),
            "sha256": "ed709fdf9aa0bd1f2ed8549e71d19449b03a675bb581eb292285f6861953be37",
            "byteSize": 61_204_038,
            "platform": "linux",
            "pythonTag": "cp312",
            "machine": "x86_64",
        },
        {
            "distribution": "opencv-python-headless",
            "version": "5.0.0.93",
            "filename": "opencv_python_headless-5.0.0.93-cp37-abi3-win_amd64.whl",
            "url": (
                "https://files.pythonhosted.org/packages/b8/88/"
                "763b967f7efd7226b82c9fae16d560cba049b1f0c036647e65c610fd636e/"
                "opencv_python_headless-5.0.0.93-cp37-abi3-win_amd64.whl"
            ),
            "sha256": "829717b6a95554f273e49e357cee3b3a2a26b6f4842fbc1bed2b45bdd8f87e0e",
            "byteSize": 43_825_962,
            "platform": "windows",
            "pythonTag": "cp312",
            "machine": "x86_64",
        },
    ),
    # The composite validates the exact Transformers main contract as part of
    # the same authenticated environment. This lets loader and media worker
    # checks remain independently fail-closed while one overlay satisfies both.
    satisfies_profiles=(
        (
            TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID,
            _TRANSFORMERS_MAIN_PEFT_PROFILE.spec_digest,
        ),
    ),
)

# Published Hugging Face wheels, locked separately from historical qualified
# profiles. Availability remains closed until this exact target passes the
# portable qualifier; installing new versions must not rewrite an old identity.
_TRANSFORMERS_517_WHEELS = (
    {
        "distribution": "transformers",
        "version": "5.17.0",
        "filename": "transformers-5.17.0-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/e8/d0/c502b60d684adbd98a8dc7d5bb866842772b816ac4354e4608be240041ae/transformers-5.17.0-py3-none-any.whl",
        "sha256": "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801",
        "byteSize": 12295140,
        "platform": "linux",
        "pythonTag": "cp312",
        "machine": "x86_64"
    },
    {
        "distribution": "tokenizers",
        "version": "0.23.1",
        "filename": "tokenizers-0.23.1-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "url": "https://files.pythonhosted.org/packages/0d/d5/1353e5f677ec27c2494fb6a6725e82d56c985f53e90ec511369e7e4f02c6/tokenizers-0.23.1-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "sha256": "5075b405006415ea148a992d093699c66eb01952bf59f4d5727089a98bda45a4",
        "byteSize": 3346235,
        "platform": "linux",
        "pythonTag": "cp312",
        "machine": "x86_64"
    },
    {
        "distribution": "transformers",
        "version": "5.17.0",
        "filename": "transformers-5.17.0-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/e8/d0/c502b60d684adbd98a8dc7d5bb866842772b816ac4354e4608be240041ae/transformers-5.17.0-py3-none-any.whl",
        "sha256": "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801",
        "byteSize": 12295140,
        "platform": "linux",
        "pythonTag": "cp312",
        "machine": "arm64"
    },
    {
        "distribution": "tokenizers",
        "version": "0.23.1",
        "filename": "tokenizers-0.23.1-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
        "url": "https://files.pythonhosted.org/packages/6c/36/e006edf031154cba92b8416057d92c3abe3635e4c4b0aa0b5b9bb39dde70/tokenizers-0.23.1-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
        "sha256": "1bf13402aff9bc533c89cb849ec3b412dc3fbeacc9744840e423d7bf3f7dc0e3",
        "byteSize": 3374081,
        "platform": "linux",
        "pythonTag": "cp312",
        "machine": "arm64"
    },
    {
        "distribution": "transformers",
        "version": "5.17.0",
        "filename": "transformers-5.17.0-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/e8/d0/c502b60d684adbd98a8dc7d5bb866842772b816ac4354e4608be240041ae/transformers-5.17.0-py3-none-any.whl",
        "sha256": "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801",
        "byteSize": 12295140,
        "platform": "macos",
        "pythonTag": "cp312",
        "machine": "x86_64"
    },
    {
        "distribution": "tokenizers",
        "version": "0.23.1",
        "filename": "tokenizers-0.23.1-cp310-abi3-macosx_10_12_x86_64.whl",
        "url": "https://files.pythonhosted.org/packages/87/39/b87a87d5bb9470610b80a2d31df42fcffeaf35118b8b97952b2aff598cc7/tokenizers-0.23.1-cp310-abi3-macosx_10_12_x86_64.whl",
        "sha256": "e03d6ffcbe0d56ee9c1ccd070e70a13fa750727c0277e138152acbc0252c2224",
        "byteSize": 3146732,
        "platform": "macos",
        "pythonTag": "cp312",
        "machine": "x86_64"
    },
    {
        "distribution": "transformers",
        "version": "5.17.0",
        "filename": "transformers-5.17.0-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/e8/d0/c502b60d684adbd98a8dc7d5bb866842772b816ac4354e4608be240041ae/transformers-5.17.0-py3-none-any.whl",
        "sha256": "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801",
        "byteSize": 12295140,
        "platform": "macos",
        "pythonTag": "cp312",
        "machine": "arm64"
    },
    {
        "distribution": "tokenizers",
        "version": "0.23.1",
        "filename": "tokenizers-0.23.1-cp310-abi3-macosx_11_0_arm64.whl",
        "url": "https://files.pythonhosted.org/packages/e2/6a/068ed9f6e444c9d7e9d55ce134181325700f3d7f30410721bdc8f848d727/tokenizers-0.23.1-cp310-abi3-macosx_11_0_arm64.whl",
        "sha256": "e0948bbb1ac1d7cdfc9fb6d62c596e3b7550036ad60ecd654a66ad273326324e",
        "byteSize": 3054954,
        "platform": "macos",
        "pythonTag": "cp312",
        "machine": "arm64"
    },
    {
        "distribution": "transformers",
        "version": "5.17.0",
        "filename": "transformers-5.17.0-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/e8/d0/c502b60d684adbd98a8dc7d5bb866842772b816ac4354e4608be240041ae/transformers-5.17.0-py3-none-any.whl",
        "sha256": "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801",
        "byteSize": 12295140,
        "platform": "windows",
        "pythonTag": "cp312",
        "machine": "x86_64"
    },
    {
        "distribution": "tokenizers",
        "version": "0.23.1",
        "filename": "tokenizers-0.23.1-cp310-abi3-win_amd64.whl",
        "url": "https://files.pythonhosted.org/packages/97/c9/2553f72aaf65a2797d4229e37fa7fbe38ffbf3e32912d31bdd78b3323e59/tokenizers-0.23.1-cp310-abi3-win_amd64.whl",
        "sha256": "e7bfaf995c1bdbbd21d13539decb6650967013759318627d85daeb7881af16b7",
        "byteSize": 2798223,
        "platform": "windows",
        "pythonTag": "cp312",
        "machine": "x86_64"
    },
    {
        "distribution": "transformers",
        "version": "5.17.0",
        "filename": "transformers-5.17.0-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/e8/d0/c502b60d684adbd98a8dc7d5bb866842772b816ac4354e4608be240041ae/transformers-5.17.0-py3-none-any.whl",
        "sha256": "78ec1ce21579b38dfb83950a0658cd119f87212a2fcfdff478096ce9d6c03801",
        "byteSize": 12295140,
        "platform": "windows",
        "pythonTag": "cp312",
        "machine": "arm64"
    },
    {
        "distribution": "tokenizers",
        "version": "0.23.1",
        "filename": "tokenizers-0.23.1-cp310-abi3-win_arm64.whl",
        "url": "https://files.pythonhosted.org/packages/cd/2b/2be299bab55fc595e3d38567edb1a87f86e594842968fa9515a07bdcf422/tokenizers-0.23.1-cp310-abi3-win_arm64.whl",
        "sha256": "a26197957d8e4425dfba746315f3c425ea00cfa8367c5fbc4ec73447893dcea9",
        "byteSize": 2664127,
        "platform": "windows",
        "pythonTag": "cp312",
        "machine": "arm64"
    },
)

_TRANSFORMERS_517_PEFT_PROFILE = replace(
    _TRANSFORMERS_PEFT_PROFILE,
    id=TRANSFORMERS_517_PEFT_RUNTIME_PROFILE_ID,
    label="Hugging Face Transformers 5.17 + PEFT (Linux x86-64 qualified)",
    packages=tuple(
        replace(package, version={"transformers": "5.17.0", "tokenizers": "0.23.1"}[package.distribution])
        if package.distribution in {"transformers", "tokenizers"} else package
        for package in _TRANSFORMERS_PEFT_PROFILE.packages
    ),
    artifact_locks=tuple(
        dict(artifact) for artifact in _TRANSFORMERS_PEFT_PROFILE.artifact_locks
        if artifact["distribution"] not in {"transformers", "tokenizers"}
    ) + _TRANSFORMERS_517_WHEELS,
    required_diffusers_symbols=(*_TRANSFORMERS_PEFT_PROFILE.required_diffusers_symbols,
        "QwenImage21Pipeline", "QwenImage21Transformer2DModel", "AutoencoderKLQwenImage21"),
    contract_state="qualified_platform_scoped",
    cutover_ready=False,
    install_action_available=False,
    activation_available=False,
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name, machine=machine,
            contract_state="qualified" if (platform_name, machine) == ("linux", "x86_64") else "candidate_unqualified",
            cutover_ready=(platform_name, machine) == ("linux", "x86_64"),
            install_action_available=(platform_name, machine) == ("linux", "x86_64"),
            activation_available=(platform_name, machine) == ("linux", "x86_64"),
        )
        for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS
    ),
    # The verified optional-runtime regression suite exercises the existing
    # image/audio adapters on this build. Bind compatibility to exact reviewed
    # specs; no quantization or media-package extras are implied by this alias.
    satisfies_profiles=(
        (TRANSFORMERS_PEFT_RUNTIME_PROFILE_ID, _TRANSFORMERS_PEFT_PROFILE.spec_digest),
        (TRANSFORMERS_MAIN_PEFT_RUNTIME_PROFILE_ID, _TRANSFORMERS_MAIN_PEFT_PROFILE.spec_digest),
    ),
)


def _native_base_auxiliary_profile(
    profile: OptionalRuntimeProfile,
    *,
    label: str,
    diffusers_symbols: tuple[str, ...],
    linux_installation_qualified: bool = False,
) -> OptionalRuntimeProfile:
    """Keep auxiliary wheel delivery separate from the required model libraries.

    Historical profile IDs remain workflow references; the changed spec digest
    rejects their previous composite-overlay receipts. An enabled target has
    passed fresh native-base installation and bounded CPU package checks; it
    does not imply model, accelerator, Auto-route, or performance qualification.
    """
    core = {package.distribution: package for package in _TRANSFORMERS_MAIN_PEFT_PROFILE.packages}
    extra = tuple(package for package in profile.packages if package.distribution not in core)
    extra_names = {package.distribution for package in extra}
    # These direct constraints match the ordinary project dependency floors.
    # Other former scaffold dependencies are resolved by Transformers/PEFT in
    # the base and bound to their actual version and import origin at install.
    minimums = {
        "transformers": ">=5.18.0",
        "peft": ">=0.21.2",
        "huggingface-hub": ">=1.31.0,<2.0",
        "accelerate": ">=1.4.0",
    }
    base = {
        package.distribution: replace(
            package, specifier=minimums.get(package.distribution, package.specifier)
        )
        for package in profile.base_packages
    }
    for name, package in core.items():
        base[name] = OptionalRuntimeBaseContract(name, package.import_name, minimums.get(name, ""))
    # GGUF's authenticated METADATA requires Requests; keep it in the existing
    # application environment with the other shared numerical/I/O libraries.
    base["requests"] = OptionalRuntimeBaseContract("requests", "requests", ">=2.25")
    targets = []
    for contract in profile.target_contracts:
        qualified = linux_installation_qualified and (contract.platform, contract.machine) == ("linux", "x86_64")
        targets.append(replace(
            contract,
            contract_state="qualified" if qualified else "candidate_unqualified",
            cutover_ready=qualified,
            install_action_available=qualified,
            activation_available=qualified,
        ))
    return replace(
        profile,
        label=label,
        packages=extra,
        base_packages=tuple(base.values()),
        artifact_locks=tuple(lock for lock in profile.artifact_locks if lock["distribution"] in extra_names),
        source_builds=(),
        satisfies_profiles=(),
        required_diffusers_symbols=diffusers_symbols,
        pipeline_adapter_symbols=(),
        pipeline_adapter_methods=(),
        require_peft_backend=bool(diffusers_symbols),
        contract_state="candidate_unqualified",
        cutover_ready=False,
        install_action_available=False,
        activation_available=False,
        target_contracts=tuple(targets),
    )


_TRANSFORMERS_MAIN_PEFT_QUANTO_PROFILE = _native_base_auxiliary_profile(
    _TRANSFORMERS_MAIN_PEFT_QUANTO_PROFILE,
    label="Optimum Quanto 0.2.7",
    diffusers_symbols=("QuantoConfig",),
    linux_installation_qualified=True,
)
# The Windows port publishes a distinct wheel that owns the same import as
# upstream Triton. Only the tested CPython, CUDA and PyTorch combination may
# stage it. A successful install alone does not establish compiler readiness.
_WINDOWS_TRITON_PROFILE = OptionalRuntimeProfile(
    id=WINDOWS_TRITON_RUNTIME_PROFILE_ID,
    label="Triton for Windows · PyTorch 2.11 CUDA 12.8",
    packages=(OptionalRuntimePackageContract(
        distribution="triton-windows", import_name="triton", version="3.6.0.post26",
        publisher="Triton Windows maintainers",
        project_url="https://github.com/triton-lang/triton-windows",
        distribution_url="https://pypi.org/project/triton-windows/3.6.0.post26/",
        license="MIT", role="runtime_root", required_symbols=("jit", "compile"),
    ),),
    base_packages=(
        OptionalRuntimeBaseContract("packaging", "packaging", ">=20.0"),
        OptionalRuntimeBaseContract("torch", "torch", f"=={_WINDOWS_TRITON_TORCH}"),
    ),
    incompatible_distributions=("triton", "pytorch-triton", "pytorch-triton-rocm"),
    excluded_qualification_symbols=("add_weighted_adapter",),
    artifact_locks=({
        "distribution": "triton-windows", "version": "3.6.0.post26",
        "platform": "windows", "machine": "x86_64", "pythonTag": "cp312",
        "filename": "triton_windows-3.6.0.post26-cp312-cp312-win_amd64.whl",
        "url": "https://files.pythonhosted.org/packages/62/1e/8d9814e67ba3f20094cf3c69e7815a491f20beb86469a647550ba86728b0/"
               "triton_windows-3.6.0.post26-cp312-cp312-win_amd64.whl",
        "sha256": "189d8c57911aa9d2ff983a715e5c967b325f576307db60924cab22b501a36515", "byteSize": 47_402_104,
    },),
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name, machine=machine,
            contract_state="qualified" if qualified else "candidate_unqualified",
            cutover_ready=qualified, install_action_available=qualified, activation_available=qualified,
        )
        for platform_name, _, machine in _OPTIONAL_RUNTIME_TARGETS
        for qualified in [(platform_name, machine) == ("windows", "x86_64")]
    ),
)


def _hub_kernel_profiles() -> dict[str, OptionalRuntimeProfile]:
    """Reviewed client and signature verifier wheels, with one exact payload per OS."""
    catalog = json.loads(
        (Path(__file__).resolve().parent.parent / "data/hub-kernel-artifacts.v1.json").read_text(encoding="utf-8")
    )
    packages = tuple(
        OptionalRuntimePackageContract(
            distribution=name, import_name=item["module"], version=item["version"],
            publisher="Hugging Face" if name in {"kernels", "kernels-data"} else item["project"].split("/")[0],
            project_url=f"https://github.com/{item['project']}",
            distribution_url=f"https://pypi.org/project/{name}/{item['version']}/",
            license=item["license"], role="runtime_root" if name == "kernels" else "dependency",
            required_symbols=("get_local_kernel", "kernels.verify:GitHubWorkflowPolicy") if name == "kernels" else (),
        )
        for name, item in catalog["wheels"].items()
    )
    base = (
        OptionalRuntimeBaseContract("huggingface-hub", "huggingface_hub", ">=1.31.0,<2.0"),
        OptionalRuntimeBaseContract("packaging", "packaging", ">=20.0"),
        OptionalRuntimeBaseContract("pyyaml", "yaml", ">=6"),
        OptionalRuntimeBaseContract("requests", "requests", ">=2.27"),
        OptionalRuntimeBaseContract("rich", "rich", ">=13"),
        OptionalRuntimeBaseContract("typing-extensions", "typing_extensions", ">=4.14.1"),
    )
    profiles = {}
    for profile_id, provider in HUB_KERNEL_PROFILES.items():
        if profile_id == METAL_KERNELS_RUNTIME_PROFILE_ID:
            os_name, arch, label = "macos", "arm64", "Metal Flash SDPA · Apple Silicon"
            hardware = (OptionalRuntimeBaseContract("torch", "torch", "==2.11.0"),)
        else:
            os_name, arch, label = "linux", "x86_64", "AITER FlashAttention · ROCm Triton"
            hardware = (
                OptionalRuntimeBaseContract("torch", "torch", "==2.9.1+rocm7.2.0.lw.git7e1940d4"),
                OptionalRuntimeBaseContract("triton", "triton", "==3.5.1+rocm7.2.0.gita272dfa8"),
            )
        locks = []
        for name, item in catalog["wheels"].items():
            wheel = item.get("any") or item[os_name]
            locks.append({
                "distribution": name, "version": item["version"], "platform": os_name, "machine": arch,
                "pythonTag": "cp312", "filename": wheel["url"].rsplit("/", 1)[1], **wheel,
            })
        profiles[profile_id] = OptionalRuntimeProfile(
            id=profile_id, label=label, packages=packages, base_packages=base + hardware,
            artifact_locks=tuple(locks), hub_kernel=catalog["kernels"][provider],
            excluded_qualification_symbols=("add_weighted_adapter",),
            target_contracts=tuple(
                OptionalRuntimeTargetContract(
                    platform=platform_name, machine=machine,
                    contract_state="qualified" if eligible else "candidate_unqualified",
                    cutover_ready=eligible, install_action_available=eligible, activation_available=eligible,
                )
                for platform_name, _, machine in _OPTIONAL_RUNTIME_TARGETS
                for eligible in [(platform_name, machine) == (os_name, arch)]
            ),
        )
    return profiles


_TORCHAO_PROFILE = OptionalRuntimeProfile(
    id=TORCHAO_RUNTIME_PROFILE_ID,
    label="TorchAO 0.17.0",
    packages=(OptionalRuntimePackageContract(
        distribution="torchao", import_name="torchao", version="0.17.0", publisher="PyTorch",
        project_url="https://github.com/pytorch/ao", distribution_url="https://pypi.org/project/torchao/0.17.0/",
        license="BSD-3-Clause", role="runtime_root", required_symbols=("quantize_",),
    ),),
    base_packages=_TRANSFORMERS_MAIN_PEFT_QUANTO_PROFILE.base_packages,
    required_diffusers_symbols=("TorchAoConfig",),
    excluded_qualification_symbols=("add_weighted_adapter",),
    artifact_locks=({
        "distribution": "torchao", "version": "0.17.0", "platform": "linux", "machine": "x86_64", "pythonTag": "cp312",
        "filename": "torchao-0.17.0-cp310-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
        "url": "https://files.pythonhosted.org/packages/32/fe/a4036a8e80fa800c92dbcbf75f541cd4c106248b6b579db6dab1800f616a/"
               "torchao-0.17.0-cp310-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
        "sha256": "87a418ce0ec064a821ceab83c921b501acef0ce9a6ccd1be358fcd16c3ae8c58", "byteSize": 3_206_172,
    },),
    target_contracts=tuple(
        OptionalRuntimeTargetContract(
            platform=platform_name, machine=machine,
            contract_state="qualified" if qualified else "candidate_unqualified",
            cutover_ready=qualified, install_action_available=qualified, activation_available=qualified,
        )
        for platform_name, _, machine in _OPTIONAL_RUNTIME_TARGETS
        for qualified in [(platform_name, machine) == ("linux", "x86_64")]
    ),
)
_TRANSFORMERS_MAIN_PEFT_GGUF_PROFILE = _native_base_auxiliary_profile(
    _TRANSFORMERS_MAIN_PEFT_GGUF_PROFILE,
    label="GGUF 0.19.0",
    diffusers_symbols=("GGUFQuantizationConfig", "FluxTransformer2DModel"),
    linux_installation_qualified=True,
)
_TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE = _native_base_auxiliary_profile(
    _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE,
    label="bitsandbytes 0.50.0",
    diffusers_symbols=("BitsAndBytesConfig",),
)
_TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE = replace(
    _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE,
    artifact_locks=(
        *_TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.artifact_locks,
        {
            "distribution": "bitsandbytes", "version": "0.50.0",
            "filename": "bitsandbytes-0.50.0-py3-none-win_amd64.whl",
            "url": "https://files.pythonhosted.org/packages/78/40/7b2253f94ec8c6235606aa393f315d941d02c44f141b7bccae14202b3fea/bitsandbytes-0.50.0-py3-none-win_amd64.whl",
            "sha256": "7f9ebf51d76a00341711cdd557af97555274b5aad3444975ff9927866a18bc11",
            "byteSize": 37_961_095, "platform": "windows", "pythonTag": "cp312", "machine": "x86_64",
        },
    ),
    target_contracts=tuple(
        replace(contract, contract_state="qualified", cutover_ready=True,
                install_action_available=True, activation_available=True)
        if (contract.platform, contract.machine) == ("windows", "x86_64") else contract
        for contract in _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.target_contracts
    ),
)
_GALLERY_MEDIA_PROFILE = _native_base_auxiliary_profile(
    _GALLERY_MEDIA_PROFILE,
    label="OpenCV 5.0.0.93 video conditioning",
    diffusers_symbols=(),
    linux_installation_qualified=True,
)
_GALLERY_MEDIA_PROFILE = replace(
    _GALLERY_MEDIA_PROFILE,
    incompatible_distributions=("opencv-python", "opencv-contrib-python", "opencv-contrib-python-headless"),
)


_cosmos_runtime_artifacts = json.loads(
    (Path(__file__).resolve().parent.parent / "data/cosmos-safety-runtime-artifacts.v1.json").read_text(encoding="utf-8")
)
_COSMOS_SAFETY_PROFILE = OptionalRuntimeProfile(
    id="cosmos-guardrail-0.3.1",
    label="Cosmos Guardrail 0.3.1",
    packages=tuple(OptionalRuntimePackageContract(
        **{**value, "required_symbols": tuple(value["required_symbols"])}
    ) for value in _cosmos_runtime_artifacts["packages"]),
    base_packages=tuple(OptionalRuntimeBaseContract(*value) for value in (
        ("packaging", "packaging", ">=21"), ("torch", "torch", ">=2.6"),
        ("torchvision", "torchvision", ">=0.21"), ("transformers", "transformers", ">=5.18"),
        ("peft", "peft", ">=0.14"), ("huggingface-hub", "huggingface_hub", ">=1.31,<2"),
        ("attrs", "attrs", ">=25.1"), ("numpy", "numpy", ">=2,<3"),
        ("scipy", "scipy", ">=1.11.4"), ("networkx", "networkx", ">=3"),
        ("pillow", "PIL", ">=11.1"), ("protobuf", "google.protobuf", ""),
        ("safetensors", "safetensors", ">=0.5.3"), ("sentencepiece", "sentencepiece", ">=0.2"),
        ("requests", "requests", ">=2.28"), ("tqdm", "tqdm", ""),
        ("imageio", "imageio", ""), ("imageio-ffmpeg", "imageio_ffmpeg", ""),
        ("click", "click", ""), ("regex", "regex", ""),
    )),
    required_diffusers_symbols=("Cosmos3OmniModularPipeline", "Cosmos3DistilledModularPipeline"),
    excluded_qualification_symbols=("add_weighted_adapter",),
    artifact_locks=tuple(_cosmos_runtime_artifacts["artifactLocks"]),
    incompatible_distributions=("opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless"),
    target_contracts=tuple(OptionalRuntimeTargetContract(
        platform=platform_name, machine=machine,
        contract_state="qualified" if (platform_name, machine) == ("linux", "x86_64") else "candidate_unqualified",
        cutover_ready=(platform_name, machine) == ("linux", "x86_64"),
        install_action_available=(platform_name, machine) == ("linux", "x86_64"),
        activation_available=(platform_name, machine) == ("linux", "x86_64"),
    ) for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS),
)


def assert_optional_runtime_distribution_compatibility(profile, *, version_resolver=None):
    """An optional package must not silently replace another provider's import namespace."""
    resolve_version = version_resolver or metadata.version
    if profile.id in HUB_KERNEL_PROFILES:
        try:
            compatible = (
                sys.implementation.cache_tag == "cpython-312"
                and (profile.id != METAL_KERNELS_RUNTIME_PROFILE_ID or int(platform.mac_ver()[0].split(".")[0]) >= 26)
                and all(resolve_version(dep.distribution) == dep.specifier[2:]
                        for dep in profile.base_packages if dep.distribution in {"torch", "triton"})
            )
        except (metadata.PackageNotFoundError, ValueError, TypeError, OSError):
            compatible = False
        if not compatible:
            raise RuntimeError(f"{profile.label} requires its reviewed CPython, OS and accelerator build.")
    if profile.id == WINDOWS_TRITON_RUNTIME_PROFILE_ID:
        try:
            compatible = (
                sys.implementation.cache_tag == "cpython-312"
                and resolve_version("torch") == _WINDOWS_TRITON_TORCH
            )
        except (metadata.PackageNotFoundError, ValueError, TypeError, OSError):
            compatible = False
        if not compatible:
            raise RuntimeError(f"Triton for Windows requires CPython 3.12 and PyTorch {_WINDOWS_TRITON_TORCH}.")
    for distribution in profile.incompatible_distributions:
        try:
            resolve_version(distribution)
        except metadata.PackageNotFoundError:
            continue
        raise RuntimeError(
            f"Optional runtime {profile.id!r} requires {distribution!r} to be absent; "
            "prepare a reviewed environment with a single provider before installing or activating it."
        )


_flux3_source_build = json.loads(
    (Path(__file__).resolve().parent.parent / "data/diffusers-flux3-source-build.v1.json").read_text(encoding="utf-8")
)
_FLUX3_DIFFUSERS_CLASSES = (
    "Flux3ModularPipeline", "Flux3DistilledModularPipeline", "Flux3Transformer2DModel",
    "AutoencoderKLFlux2", "FlowMatchEulerDiscreteScheduler", "ClassifierFreeGuidance",
    "ModularPipeline", "ComponentsManager", "ComponentSpec",
)
_FLUX3_BASE_REQUIREMENTS = {
    package.distribution: replace(package, specifier=">=1.32.0,<2.0")
    if package.distribution == "huggingface-hub" else package
    for package in _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.base_packages
}
for _distribution, _import_name in (
    ("urllib3", "urllib3"), ("charset-normalizer", "charset_normalizer"),
    ("importlib-metadata", "importlib_metadata"),
):
    _FLUX3_BASE_REQUIREMENTS.setdefault(
        _distribution, OptionalRuntimeBaseContract(_distribution, _import_name),
    )
_DIFFUSERS_FLUX3_PROFILE = OptionalRuntimeProfile(
    id=DIFFUSERS_FLUX3_RUNTIME_PROFILE_ID,
    label="Official Diffusers FLUX 3 source runtime",
    packages=(OptionalRuntimePackageContract(
        distribution="diffusers", import_name="diffusers", version=_flux3_source_build["version"],
        publisher="Hugging Face", project_url="https://github.com/huggingface/diffusers",
        distribution_url=_flux3_source_build["sourceArtifact"]["url"], license="Apache-2.0",
        role="runtime_root", required_symbols=(*_FLUX3_DIFFUSERS_CLASSES,
            "diffusers.loaders.lora_conversion_utils:_convert_non_diffusers_flux3_lora_to_diffusers"),
        required_class_symbols=_FLUX3_DIFFUSERS_CLASSES,
    ),),
    base_packages=tuple(_FLUX3_BASE_REQUIREMENTS.values()),
    required_diffusers_symbols=_FLUX3_DIFFUSERS_CLASSES,
    require_peft_backend=True,
    pipeline_adapter_symbols=("Flux3ModularPipeline", "Flux3DistilledModularPipeline"),
    pipeline_adapter_methods=(("load_components", ("names", "workflow")), ("__call__", ("state", "output"))),
    source_builds=(_flux3_source_build,),
    excluded_qualification_symbols=("add_weighted_adapter",),
    provides_diffusers=True,
    # Pure-Python packaging is not target installation or model qualification.
    target_contracts=tuple(OptionalRuntimeTargetContract(
        platform=platform_name, machine=machine, contract_state="candidate_unqualified",
        cutover_ready=False, install_action_available=False, activation_available=False,
    ) for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS),
)


def _diffusers_source_profile(profile_id, label, build_name, pipelines, components, *,
                              methods=(("load_components", ("names", "workflow")), ("__call__", ("state", "output")))):
    """Declare the exact component classes and pipeline API a source provider must pass."""
    build_path = Path(__file__).resolve().parents[1] / "data" / build_name
    source_build = json.loads(build_path.read_text(encoding="utf-8"))
    symbols = (*pipelines, *components, "ModularPipeline", "ComponentsManager", "ComponentSpec")
    return OptionalRuntimeProfile(
        id=profile_id,
        label=label,
        packages=(OptionalRuntimePackageContract(
            distribution="diffusers", import_name="diffusers", version=source_build["version"],
            publisher="Hugging Face", project_url="https://github.com/huggingface/diffusers",
            distribution_url=source_build["sourceArtifact"]["url"], license="Apache-2.0",
            role="runtime_root", required_symbols=symbols, required_class_symbols=symbols,
        ),),
        base_packages=tuple(_FLUX3_BASE_REQUIREMENTS.values()),
        required_diffusers_symbols=symbols,
        require_peft_backend=True,
        pipeline_adapter_symbols=pipelines,
        pipeline_adapter_methods=methods,
        source_builds=(source_build,),
        excluded_qualification_symbols=("add_weighted_adapter",),
        provides_diffusers=True,
        target_contracts=tuple(OptionalRuntimeTargetContract(
            platform=platform_name, machine=machine, contract_state="candidate_unqualified",
            cutover_ready=False, install_action_available=False, activation_available=False,
        ) for platform_name, _python_tag, machine in _OPTIONAL_RUNTIME_TARGETS),
    )


_DIFFUSERS_VIDEO_PROFILE = _diffusers_source_profile(
    DIFFUSERS_VIDEO_RUNTIME_PROFILE_ID,
    "Official Diffusers joint video source runtime",
    "diffusers-video-source-build.v1.json",
    ("MiniMaxH3ModularPipeline", "PikaH3FlexModularPipeline"),
    ("MiniMaxH3Scheduler", "MiniMaxH3Transformer3DModel", "AutoencoderKLMiniMaxH3", "AutoencoderKLMiniMaxH3Audio"),
)
_DIFFUSERS_H3_IMAGE_PROFILE = _diffusers_source_profile(
    DIFFUSERS_H3_IMAGE_RUNTIME_PROFILE_ID,
    "Official Diffusers MiniMax H3 Image source runtime",
    "diffusers-h3-image-source-build.v1.json",
    ("MiniMaxH3ImageModularPipeline",),
    ("MiniMaxH3ImageBlocks", "MiniMaxH3Scheduler", "MiniMaxH3ImageTransformer2DModel", "AutoencoderKLMiniMaxH3Image"),
)
_DIFFUSERS_IDEOGRAM46_PROFILE = _diffusers_source_profile(
    DIFFUSERS_IDEOGRAM46_RUNTIME_PROFILE_ID,
    "Official Diffusers Ideogram 4.6 source runtime",
    "diffusers-ideogram46-source-build.v1.json",
    ("Ideogram46Pipeline",),
    ("Ideogram46Transformer2DModel", "AutoencoderKLFlux2", "FlowMatchEulerDiscreteScheduler"),
    methods=(
        ("encode_prompt", ("prompt", "reference_images", "grid_h", "grid_w")),
        ("__call__", ("prompt", "reference_images", "height", "width", "num_inference_steps",
                      "generator", "guidance_scale", "snapback", "callback_on_step_end")),
    ),
)


# A helper wheel is not a standalone model provider. Its presence beside a
# different activated Diffusers build must never grant execution authority.
_COMFY_SOURCE = _diffusers_source_profile(
    DIFFUSERS_COMFY_RUNTIME_PROFILE_ID,
    "Official Diffusers with Comfy Kitchen quantized components",
    "diffusers-ideogram46-source-build.v1.json",
    ("ZImagePipeline", "QwenImagePipeline"),
    ("ZImageTransformer2DModel", "QwenImageTransformer2DModel", "ComfyQuantizationConfig"),
    methods=(("__call__", ("prompt", "num_inference_steps", "generator")),),
)
_COMFY_KITCHEN = OptionalRuntimePackageContract(
    distribution="comfy-kitchen", import_name="comfy_kitchen", version="0.2.43",
    publisher="Comfy-Org", project_url="https://github.com/Comfy-Org/comfy-kitchen",
    distribution_url="https://pypi.org/project/comfy-kitchen/0.2.43/",
    license="Apache-2.0", role="runtime_dependency", required_symbols=(),
)
_DIFFUSERS_COMFY_PROFILE = replace(
    _COMFY_SOURCE, packages=(*_COMFY_SOURCE.packages, _COMFY_KITCHEN),
    artifact_locks=tuple({
        "distribution": "comfy-kitchen", "version": "0.2.43",
        "filename": "comfy_kitchen-0.2.43-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/fa/9b/eee4f475f865411820552de4905aa2baacd906de1f34410bd59825aabe54/comfy_kitchen-0.2.43-py3-none-any.whl",
        "sha256": "946482a0496c4d13cdfaf2614b74ef6fab7d900f77d030e645f7277a965adc7d", "byteSize": 380194,
        "platform": system, "pythonTag": tag, "machine": machine,
    } for system, tag, machine in _OPTIONAL_RUNTIME_TARGETS),
)


OPTIONAL_RUNTIME_PROFILES: Mapping[str, OptionalRuntimeProfile] = MappingProxyType(
    {
        _TRANSFORMERS_517_PEFT_PROFILE.id: _TRANSFORMERS_517_PEFT_PROFILE,
        _TRANSFORMERS_PEFT_PROFILE.id: _TRANSFORMERS_PEFT_PROFILE,
        _TRANSFORMERS_MAIN_PEFT_PROFILE.id: _TRANSFORMERS_MAIN_PEFT_PROFILE,
        _TRANSFORMERS_MAIN_PEFT_QUANTO_PROFILE.id: _TRANSFORMERS_MAIN_PEFT_QUANTO_PROFILE,
        _TORCHAO_PROFILE.id: _TORCHAO_PROFILE,
        _WINDOWS_TRITON_PROFILE.id: _WINDOWS_TRITON_PROFILE,
        **_hub_kernel_profiles(),
        _TRANSFORMERS_MAIN_PEFT_GGUF_PROFILE.id: _TRANSFORMERS_MAIN_PEFT_GGUF_PROFILE,
        _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.id: _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE,
        _GALLERY_MEDIA_PROFILE.id: _GALLERY_MEDIA_PROFILE,
        _COSMOS_SAFETY_PROFILE.id: _COSMOS_SAFETY_PROFILE,
        _DIFFUSERS_FLUX3_PROFILE.id: _DIFFUSERS_FLUX3_PROFILE,
        _DIFFUSERS_VIDEO_PROFILE.id: _DIFFUSERS_VIDEO_PROFILE,
        _DIFFUSERS_H3_IMAGE_PROFILE.id: _DIFFUSERS_H3_IMAGE_PROFILE,
        _DIFFUSERS_IDEOGRAM46_PROFILE.id: _DIFFUSERS_IDEOGRAM46_PROFILE,
        _DIFFUSERS_COMFY_PROFILE.id: _DIFFUSERS_COMFY_PROFILE,
    }
)


def project_optional_runtime_qualification(
    profile: OptionalRuntimeProfile,
    *,
    platform_name: str | None = None,
    machine: str | None = None,
) -> OptionalRuntimeProfile:
    """Project one pending target for the isolated qualification harness."""

    target = profile.contract_for_target(
        platform_name=platform_name,
        machine=machine,
    )
    target_flags = (
        target.cutover_ready,
        target.install_action_available,
        target.activation_available,
    )
    if target.contract_state == "qualified" and target_flags == (True, True, True):
        return profile
    if target.contract_state != "candidate_unqualified" or target_flags != (False, False, False):
        raise RuntimeError("qualification requires a coherent qualified or pending target contract")
    qualified_target = replace(
        target,
        contract_state="qualified",
        cutover_ready=True,
        install_action_available=True,
        activation_available=True,
    )
    return replace(
        profile,
        target_contracts=tuple(
            qualified_target
            if (contract.platform, contract.machine) == (target.platform, target.machine)
            else contract
            for contract in profile.target_contracts
        ),
    )


# Recorded maintained qualification on clean source 627843d5a97cef4ed2cf7ab06d089f0f900af471:
# exact source/wheel, official APIs and tiny CLIP/PEFT CPU workload, including
# base identity preservation and rollback. This grants no model/GPU/Auto proof.
_DIFFUSERS_FLUX3_PROFILE = project_optional_runtime_qualification(
    _DIFFUSERS_FLUX3_PROFILE, platform_name='linux', machine='x86_64',
)
_DIFFUSERS_FLUX3_PROFILE = project_optional_runtime_qualification(
    _DIFFUSERS_FLUX3_PROFILE, platform_name='windows', machine='x86_64',
)
# The Windows managed installer and its CPU Canny/PyAV check passed against
# the required native base. Keep the same workflow profile ID on both hosts.
_GALLERY_MEDIA_PROFILE = project_optional_runtime_qualification(
    _GALLERY_MEDIA_PROFILE, platform_name="windows", machine="x86_64",
)
OPTIONAL_RUNTIME_PROFILES = MappingProxyType({
    **OPTIONAL_RUNTIME_PROFILES,
    _DIFFUSERS_FLUX3_PROFILE.id: _DIFFUSERS_FLUX3_PROFILE,
    _GALLERY_MEDIA_PROFILE.id: _GALLERY_MEDIA_PROFILE,
})


# Exact provider installation/API/tiny CPU workload and rollback were observed
# on clean Linux source 15364109e4cd03b4dc83e7455b1dcff837e52dcc. The private
# receipt has SHA-256 8d584e8e1e1486a1cca5facad3658c0f36fcd6760f26fffbe41f2bacaddb6097.
# This enables package actions on that target, not model/GPU/Auto qualification.
_DIFFUSERS_VIDEO_PROFILE = project_optional_runtime_qualification(
    _DIFFUSERS_VIDEO_PROFILE, platform_name='linux', machine='x86_64',
)
# Both x86_64 package targets passed isolated installation, activation and rollback
# on clean source 84514dfe52ebe91f0be6ce5a709ff0ff5a83a855. Model execution is
# separately admitted by the graph and its exact artifact binding.
for _platform in ("linux", "windows"):
    _DIFFUSERS_H3_IMAGE_PROFILE = project_optional_runtime_qualification(
        _DIFFUSERS_H3_IMAGE_PROFILE, platform_name=_platform, machine="x86_64",
    )
# Clean 306bed2f30d5ed2e8906e0f51d4b8a01f9e3fb04 passed isolated source
# installation, activation, API and CPU checks, and base rollback on these
# targets. Package qualification does not establish model fit or Auto support.
for _platform, _machine in (("linux", "x86_64"), ("windows", "x86_64"), ("macos", "arm64")):
    _DIFFUSERS_IDEOGRAM46_PROFILE = project_optional_runtime_qualification(
        _DIFFUSERS_IDEOGRAM46_PROFILE, platform_name=_platform, machine=_machine,
    )
OPTIONAL_RUNTIME_PROFILES = MappingProxyType({
    **OPTIONAL_RUNTIME_PROFILES,
    _DIFFUSERS_VIDEO_PROFILE.id: _DIFFUSERS_VIDEO_PROFILE,
    _DIFFUSERS_H3_IMAGE_PROFILE.id: _DIFFUSERS_H3_IMAGE_PROFILE,
    _DIFFUSERS_IDEOGRAM46_PROFILE.id: _DIFFUSERS_IDEOGRAM46_PROFILE,
})


# This explicitly selected closure never copies an earlier active overlay.
# The auxiliary profile stages only bitsandbytes; TF/PEFT remain base-owned.
# Qualification of either separate package does not qualify their combination.
_DIFFUSERS_FLUX3_BITSANDBYTES_PROFILE = replace(
    _DIFFUSERS_FLUX3_PROFILE,
    id=DIFFUSERS_FLUX3_BITSANDBYTES_RUNTIME_PROFILE_ID,
    label="Official Diffusers FLUX 3 + bitsandbytes 0.50.0",
    qualification_workload=QUALIFICATION_WORKLOAD_CUDA_NF4,
    packages=(
        *_DIFFUSERS_FLUX3_PROFILE.packages,
        *_TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.packages,
    ),
    artifact_locks=(
        *_DIFFUSERS_FLUX3_PROFILE.artifact_locks,
        *_TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.artifact_locks,
    ),
    required_diffusers_symbols=tuple(dict.fromkeys((
        *_DIFFUSERS_FLUX3_PROFILE.required_diffusers_symbols,
        *_TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.required_diffusers_symbols,
    ))),
    satisfies_profiles=(
        (_DIFFUSERS_FLUX3_PROFILE.id, _DIFFUSERS_FLUX3_PROFILE.spec_digest),
        (
            _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.id,
            _TRANSFORMERS_MAIN_PEFT_BITSANDBYTES_PROFILE.spec_digest,
        ),
    ),
    contract_state="candidate_unqualified",
    cutover_ready=False,
    install_action_available=False,
    activation_available=False,
    target_contracts=tuple(
        replace(contract, contract_state="candidate_unqualified", cutover_ready=False,
                install_action_available=False, activation_available=False)
        for contract in _DIFFUSERS_FLUX3_PROFILE.target_contracts
    ),
)
# Recorded maintained qualification on clean source ada881395bb4e51a6c2337919b6936defa8996fe:
# exact combined delivery, official APIs and tiny CUDA NF4 compatibility, with
# original-base preservation and rollback. This grants no pretrained/fit/Auto proof.
_DIFFUSERS_FLUX3_BITSANDBYTES_PROFILE = project_optional_runtime_qualification(
    _DIFFUSERS_FLUX3_BITSANDBYTES_PROFILE, platform_name="windows", machine="x86_64",
)
OPTIONAL_RUNTIME_PROFILES = MappingProxyType({
    **OPTIONAL_RUNTIME_PROFILES,
    _DIFFUSERS_FLUX3_BITSANDBYTES_PROFILE.id: _DIFFUSERS_FLUX3_BITSANDBYTES_PROFILE,
})


def _selected_profiles(profile_ids: Iterable[str] | None) -> tuple[OptionalRuntimeProfile, ...]:
    requested_ids = tuple(OPTIONAL_RUNTIME_PROFILES) if profile_ids is None else tuple(profile_ids)
    selected: list[OptionalRuntimeProfile] = []
    seen: set[str] = set()
    for raw_profile_id in requested_ids:
        profile_id = str(raw_profile_id or "").strip()
        if profile_id in seen:
            continue
        try:
            profile = OPTIONAL_RUNTIME_PROFILES[profile_id]
        except KeyError as exc:
            raise ValueError(f"Unknown optional runtime profile {profile_id!r}.") from exc
        seen.add(profile_id)
        selected.append(profile)
    return tuple(selected)


def _bounded_observed_version(value: object) -> str:
    """Return bounded printable metadata text suitable for a public response."""

    rendered = str(value).strip()
    rendered = "".join(character if character.isprintable() else "?" for character in rendered)
    if len(rendered) > _MAX_OBSERVED_VERSION_LENGTH:
        rendered = rendered[: _MAX_OBSERVED_VERSION_LENGTH - 3] + "..."
    return rendered


def _package_status(
    package: OptionalRuntimePackageContract,
    *,
    version_resolver: Callable[[str], str],
) -> dict:
    public = package.to_spec_dict()
    try:
        installed_version = _bounded_observed_version(version_resolver(package.distribution))
    except metadata.PackageNotFoundError:
        return {**public, "status": "missing"}
    except (ValueError, TypeError, OSError):
        # Corrupt or unreadable local distribution metadata cannot establish an
        # exact match.  Classify it with the same fail-closed readiness as a
        # version mismatch without reflecting untrusted exception text.
        return {
            **public,
            "status": "wrong_version",
            "metadataState": "unreadable",
        }

    return {
        **public,
        "status": "present_unqualified" if installed_version == package.version else "wrong_version",
        "installedVersion": installed_version,
    }


def public_optional_runtime_profiles(
    profile_ids: Iterable[str] | None = None,
    *,
    version_resolver: Callable[[str], str] | None = None,
    platform_name: str | None = None,
    machine: str | None = None,
) -> list[dict]:
    """Publish exact contracts plus local metadata-only presence observations.

    Exact package presence is intentionally reported as ``present_unqualified``:
    this slice neither validates an overlay origin nor makes the runtime ready
    for optional-runtime cutover.
    """

    resolve_version = version_resolver or metadata.version
    public_profiles = []
    for profile in _selected_profiles(profile_ids):
        target_contract = profile.contract_for_target(
            platform_name=platform_name,
            machine=machine,
        )
        if (profile.id == WINDOWS_TRITON_RUNTIME_PROFILE_ID or profile.id in HUB_KERNEL_PROFILES) and target_contract.cutover_ready:
            try:
                assert_optional_runtime_distribution_compatibility(profile, version_resolver=resolve_version)
            except (RuntimeError, ValueError, TypeError, OSError):
                target_contract = replace(
                    target_contract, contract_state="candidate_unqualified",
                    cutover_ready=False, install_action_available=False, activation_available=False,
                )
        root_packages = [package for package in profile.packages if package.role == "runtime_root"]
        package_statuses = [_package_status(package, version_resolver=resolve_version) for package in root_packages]
        package_states = {package["status"] for package in package_statuses}
        if "missing" in package_states:
            status = "missing"
        elif "wrong_version" in package_states:
            status = "wrong_version"
        else:
            status = "present_unqualified"

        public_profiles.append(
            {
                **profile.to_spec_dict(),
                **target_contract.to_spec_dict(),
                "specDigest": profile.spec_digest,
                "status": status,
                "requirements": [package.requirement for package in root_packages],
                "stagedRequirements": [package.requirement for package in profile.packages],
                "packages": package_statuses,
            }
        )
    return public_profiles


def optional_runtime_requirements(profile_ids: Iterable[str]) -> tuple[str, ...]:
    """Resolve exact requirements without consulting the host environment."""

    requirements: list[str] = []
    for profile in _selected_profiles(profile_ids):
        for package in profile.packages:
            if package.requirement not in requirements:
                requirements.append(package.requirement)
    return tuple(requirements)


def optional_runtime_base_distributions(
    profile_ids: Iterable[str],
    *,
    platform_name: str | None = None,
) -> tuple[str, ...]:
    """Resolve base-owned dependency names for the current platform."""

    selected_platform = platform_name or (
        "windows" if sys.platform.startswith("win") else "macos" if sys.platform == "darwin" else "linux"
    )
    distributions: list[str] = []
    for profile in _selected_profiles(profile_ids):
        for package in profile.base_packages:
            if package.platforms and selected_platform not in package.platforms:
                continue
            if package.distribution not in distributions:
                distributions.append(package.distribution)
    return tuple(distributions)


def optional_runtime_base_contracts(
    profile_ids: Iterable[str],
    *,
    platform_name: str | None = None,
) -> tuple[dict, ...]:
    """Resolve executable base-owned contracts for fresh-process validation."""

    selected_platform = platform_name or (
        "windows" if sys.platform.startswith("win") else "macos" if sys.platform == "darwin" else "linux"
    )
    contracts: list[dict] = []
    seen: set[str] = set()
    for profile in _selected_profiles(profile_ids):
        for package in profile.base_packages:
            if package.platforms and selected_platform not in package.platforms:
                continue
            if package.distribution in seen:
                continue
            seen.add(package.distribution)
            contracts.append(package.to_spec_dict())
    return tuple(contracts)
