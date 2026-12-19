"""Operator uv discovery and recovery from copied toolchains."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest

from modiff import install, tool_locks


@pytest.mark.parametrize(("minor", "has_base"), [(12, True), (13, True), (12, False)])
def test_staging_reuses_compatible_installer_python_outside_managed_store(tmp_path, monkeypatch, minor, has_base):
    base = tmp_path / "operators-python"
    base.touch()
    commands = []
    monkeypatch.setattr(install, "MANAGED_ROOT", tmp_path / ".modiff")
    monkeypatch.setattr(install.sys, "_base_executable", str(base) if has_base else None)
    monkeypatch.setattr(install.sys, "version_info", (3, minor))
    monkeypatch.setattr(install, "_run", lambda command, env: commands.append(command))
    target = tmp_path / ".venv.next"
    install._ensure_venv("uv", target)
    expected = str(base.resolve()) if minor == 12 and has_base else "3.12"
    assert commands == [["uv", "venv", "--relocatable", "--python", expected, str(target)]]


@pytest.mark.skipif(sys.version_info[:2] != (3, 12) or not shutil.which("uv"), reason="uses the native uv and Python 3.12")
def test_console_entry_point_uses_promoted_environment(tmp_path, monkeypatch):
    # A local wheel exercises uv's platform-specific console script writer.
    metadata = "prefix_probe-1.0.dist-info"
    files = {
        "prefix_probe.py": "def main():\n    import sys\n    print(sys.prefix)\n",
        f"{metadata}/METADATA": "Metadata-Version: 2.1\nName: prefix-probe\nVersion: 1.0\n",
        f"{metadata}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{metadata}/entry_points.txt": "[console_scripts]\nprefix-probe = prefix_probe:main\n",
    }
    record = f"{metadata}/RECORD"
    files[record] = "".join(f"{name},,\n" for name in [*files, record])
    wheel = tmp_path / "prefix_probe-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)

    current = tmp_path / ".venv"
    staged = tmp_path / ".venv.next"
    monkeypatch.setattr(install, "MANAGED_ROOT", tmp_path / ".modiff")
    monkeypatch.setattr(install, "VENV", current)
    monkeypatch.setattr(install, "STAGED_VENV", staged)
    monkeypatch.setattr(install, "PREVIOUS_VENV", tmp_path / ".venv.previous")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_OFFLINE", "true")
    monkeypatch.setenv("PATH", str(Path(sys._base_executable).parent) + os.pathsep + os.environ["PATH"])
    uv = shutil.which("uv")
    python = install._ensure_venv(uv, staged)
    subprocess.run([uv, "pip", "install", "--python", python, "--no-deps", wheel], check=True)
    install._promote_staged_environment()
    executable = current / ("Scripts/prefix-probe.exe" if os.name == "nt" else "bin/prefix-probe")
    result = subprocess.run([executable], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert Path(result.stdout.strip()).samefile(current)


@pytest.mark.parametrize("platform_name,foreign", [("windows", "uv-linux/uv"), ("linux", "uv.exe"), ("macos", "uv-linux/uv")])
def test_foreign_app_local_uv_is_never_executed(tmp_path, monkeypatch, platform_name, foreign):
    executable = tmp_path / "tools" / "uv" / foreign
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"foreign")
    monkeypatch.setattr(tool_locks.shutil, "which", lambda _: None)
    monkeypatch.setattr(tool_locks, "_uv_version", lambda _: pytest.fail("Do not execute foreign binaries"))
    with pytest.raises(RuntimeError, match="Install uv"):
        tool_locks.resolve_uv(tmp_path, platform_name=platform_name, machine="x86_64")


def test_operator_uv_upgrade_does_not_require_an_old_receipt(tmp_path, monkeypatch):
    executable = tmp_path / "uv"
    executable.write_bytes(b"operator uv")
    monkeypatch.setattr(tool_locks.shutil, "which", lambda _: str(executable))
    observed = []
    monkeypatch.setattr(tool_locks, "_uv_version", lambda path: observed.append(path) or "0.12.23")
    assert tool_locks.resolve_uv(tmp_path) == str(executable)
    assert observed == [executable]


def test_linked_app_local_uv_is_rejected_when_path_uv_is_absent(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    tools = tmp_path / "tools"
    tools.mkdir()
    try:
        (tools / "uv").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks requires permission on this host")
    monkeypatch.setattr(tool_locks.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="Install uv"):
        tool_locks.resolve_uv(tmp_path)


def test_uv_must_report_a_real_version(tmp_path, monkeypatch):
    monkeypatch.setattr(tool_locks.subprocess, "run", lambda *args, **kw: subprocess.CompletedProcess(args, 0, stdout="forged", stderr=""))
    with pytest.raises(RuntimeError, match="did not report a uv version"):
        tool_locks._uv_version(tmp_path / "uv")


@pytest.mark.parametrize("stale_action", ["./run.sh", r".\run.ps1"])
@pytest.mark.parametrize("arguments,expected", [
    ([], r".\install.ps1 -Accelerator auto -Resume"),
    (["--accelerator", "cpu", "--backend-only"], r".\install.ps1 -Accelerator cpu -Resume -BackendOnly"),
])
def test_failed_install_reports_current_plan_resume_command(tmp_path, monkeypatch, capsys, stale_action, arguments, expected):
    journal = tmp_path / "install-state.json"
    journal.write_text(json.dumps({"next_action": stale_action}), encoding="utf-8")
    monkeypatch.setattr(install, "MANAGED_ROOT", tmp_path)
    monkeypatch.setattr(install, "JOURNAL_PATH", journal)
    monkeypatch.setattr(install, "detect_host", lambda: {
        "os": "windows", "architecture": "x86_64", "nvidia_usable": True,
    })

    def fail_uv():
        raise RuntimeError("toolchain failed")

    monkeypatch.setattr(install, "_ensure_uv", fail_uv)
    assert install.main(["--json", *arguments]) == 2
    payload = json.loads(capsys.readouterr().err)
    assert payload["resume_command"] == expected
    assert json.loads(journal.read_text(encoding="utf-8"))["next_action"] == expected


def test_windows_node_does_not_pair_linux_binary_with_windows_npm(tmp_path, monkeypatch):
    managed = tmp_path / "tools" / "node"
    old = managed / "node-linux" / "bin" / "node"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"linux node")
    (old.parent / "npm").write_bytes(b"linux npm")
    monkeypatch.setattr(install, "MANAGED_ROOT", tmp_path)
    monkeypatch.setattr(install, "normalized_os", lambda: "windows")
    downloads = []

    def download(name):
        downloads.append(name)
        (managed / "node.exe").write_bytes(b"windows node")
        (managed / "npm.cmd").write_bytes(b"windows npm")
        return managed

    monkeypatch.setattr(install, "_download_tool", download)

    def command(argv):
        assert Path(argv[0]).name == "node.exe"
        return {"returncode": 0, "stdout": "24.12.0", "stderr": ""}

    monkeypatch.setattr(install, "_command", command)
    result = install._ensure_node()
    assert downloads == ["node"]
    assert Path(result["npm"]).name == "npm.cmd"


def test_guided_install_rejects_broken_required_package_before_promotion(tmp_path, monkeypatch):
    from modiff import preflight

    current, staged = tmp_path / '.venv', tmp_path / '.venv.next'
    current.mkdir()
    marker = current / 'keep.txt'
    marker.write_text('working environment', encoding='utf-8')
    monkeypatch.setattr(install, 'VENV', current)
    monkeypatch.setattr(install, 'STAGED_VENV', staged)
    monkeypatch.setattr(install, 'MANAGED_ROOT', tmp_path)
    journal = tmp_path / 'install-state.json'
    monkeypatch.setattr(install, 'JOURNAL_PATH', journal)
    plan = {
        'profile': 'cpu', 'support_tier': 'stable', 'manifest_revision': 'test', 'steps': [], 'issues': [],
        'execution_ready': True, 'requirements': 'requirements/profiles/cpu.txt', 'resume_command': 'repair',
    }
    monkeypatch.setattr(install, 'build_plan', lambda _: plan)
    monkeypatch.setattr(install, '_ensure_uv', lambda: 'uv')
    monkeypatch.setattr(install, '_ensure_venv', lambda _uv, target: target / 'python')
    monkeypatch.setattr(install, '_install_reviewed_diffusers', lambda *_: None)
    monkeypatch.setattr(install, '_run', lambda *args, **kwargs: None)
    monkeypatch.setattr(preflight, 'required_package_statuses', lambda: [
        {'distribution': 'av', 'available': False, 'error': 'Unknown codec: libx264'},
    ])

    def command(argv, **kwargs):
        assert Path(argv[0]) == staged / 'python'
        if 'required_package_statuses' in argv[-1]:
            with pytest.raises(SystemExit) as error:
                exec(argv[-1], {})
            return {'returncode': 1, 'stdout': '', 'stderr': str(error.value)}
        return {'returncode': 0, 'stdout': '{}', 'stderr': ''}

    monkeypatch.setattr(install, '_command', command)
    monkeypatch.setattr(install, '_promote_staged_environment', lambda: pytest.fail('Broken staged environment was promoted'))
    assert install.main(['--backend-only', '--json']) == 2
    saved = json.loads(journal.read_text(encoding='utf-8'))
    assert saved['status'] == 'failed'
    assert saved['current_phase'] == 'validation'
    assert saved['rollback'] == {'performed': False, 'reason': 'staged environment was never promoted'}
    assert saved['next_action'] == 'repair'
    assert 'Required package validation failed: av: Unknown codec: libx264' in saved['failure']
    assert marker.read_text(encoding='utf-8') == 'working environment'
