from importlib import metadata
from types import SimpleNamespace
from unittest.mock import Mock
import subprocess

import pytest

from scripts import sync_source_tracking as install


def test_headless_required_by_an_extension_is_preserved(tmp_path, monkeypatch):
    extension = SimpleNamespace(metadata={"Name": "photo-tool"}, requires=["opencv_python_headless>=4"])
    monkeypatch.setattr(metadata, "distributions", lambda: [extension])
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit, match="photo-tool requires opencv-python-headless"):
        install.migrate_headless(tmp_path, "uv", "5.0", ["sync"], ["verify"])
    run.assert_not_called()


@pytest.mark.parametrize("failure", ["prepare", "verify"])
def test_failed_replacement_preserves_or_restores_the_old_wheel(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(metadata, "distributions", lambda: [])
    monkeypatch.setattr(metadata, "distribution", lambda name: SimpleNamespace(read_text=lambda path: None))
    monkeypatch.setattr(metadata, "version", lambda name: "5.0")
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        if (failure == "prepare" and cmd == ["sync"]) or (failure == "verify" and cmd == ["verify"]):
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        install.migrate_headless(tmp_path, "uv", "4.12", ["sync"], ["verify"])
    if failure == "prepare":
        assert not any("uninstall" in cmd for cmd in commands)
    else:
        assert [cmd[-1] for cmd in commands if "uninstall" in cmd] == ["opencv-python-headless", "opencv-python"]
        assert "--offline" in commands[-1] and commands[-1][-1] == "opencv-python-headless==4.12"
