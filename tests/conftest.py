"""Keep test registry discovery away from the operator's installed extensions."""

import os
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def portable_cpu_bfloat16_math():
    # Numerical contracts retain real BF16 forwards and exact assertions; they
    # do not qualify optimized CPU kernels. Hosted Windows terminated inside
    # BF16 Linear in both timestep and condition-matching Flux tests.
    import torch

    with torch.backends.mkldnn.flags(enabled=False):
        yield


def pytest_configure(config):
    # This runs before collection: several test modules import the node registry
    # at module scope, before any autouse fixture could isolate discovery.
    from modiff.custom_extensions import ExtensionStore

    directory = TemporaryDirectory(prefix="modiff-test-extensions-")
    original_init = ExtensionStore.__init__

    def isolated_init(self, root=None):
        original_init(self, root if root is not None else directory.name)

    patch = pytest.MonkeyPatch()
    patch.setattr(ExtensionStore, "__init__", isolated_init)
    config.add_cleanup(directory.cleanup)
    config.add_cleanup(patch.undo)


def _restore_empty_git_environment(keys):
    """Keep native child processes in sync with Python's restored environment."""
    import ctypes

    for key in keys:
        if os.environ.get(key) == "" and not ctypes.windll.kernel32.SetEnvironmentVariableW(key, ""):
            raise ctypes.WinError()


# On Windows patch.dict(os.environ) restores an empty value in Python but
# the C runtime removes it from the environment inherited by a child. Git
# needs every indexed value, including an intentionally empty credential
# helper. Preserve the exact inherited configuration, only between tests.
if os.name == "nt":
    _empty_git_values = tuple(
        key for key, value in os.environ.items()
        if key.startswith("GIT_CONFIG_VALUE_") and value == ""
    )

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_teardown(item, nextitem):
        if _empty_git_values:
            _restore_empty_git_environment(_empty_git_values)
