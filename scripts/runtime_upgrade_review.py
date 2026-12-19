"""Offline review of the actual executable dependencies. Also a CI pytest plugin.

Run with python -m scripts.runtime_upgrade_review for a read-only inventory.
No source checkout, checkpoint, network, special runtime or accelerator needed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tomllib

from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "tests/fixtures/runtime-upgrade-review.v1.json"

# Only suites expected to pass on *every* ordinary CPU installation belong
# here. Separate, sealed-provider reproductions still require their own job.
REQUIRED = frozenset({
    "test_runtime_upgrade_review", "test_diffusers_stable_distribution", "test_base_runtime_metadata",
    "test_auxiliary_runtime_profiles", "test_diffusers_bitsandbytes_provider", "test_optional_diffusers_provider",
    "test_comfy_quantization", "test_flux3_text_encoder_quantization", "test_ideogram_runtime",
    "test_flux3_stable_delivery", "test_flux3_tiny_stage_dispatch", "test_flux3_bfl_stage_dispatch",
    "test_flux3_native_lora", "test_modular_weight_formats", "test_h3_stable_compatibility",
    "test_h3_image_tiny_stage_dispatch", "test_h3_image_operations", "test_pika_h3_loading_registration", "test_joint_av_audio_offload",
    "test_joint_av_loop_progress", "test_joint_av_model_adapters", "test_joint_av_stage_media",
    "test_image_adapter_authoring_policy", "test_native_uv_runtime", "test_native_warm_allocator_preparation",
})


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def dependency_inputs(root):
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    lock = (root / "uv.lock").read_text(encoding="utf-8")
    dependencies = project["project"]["dependencies"]
    names = {Requirement(value).name for value in dependencies}
    versions = {}
    for package in tomllib.loads(lock)["package"]:
        if package["name"] in names:
            versions.setdefault(package["name"], set()).add(package["version"])
    # Cover transitive artifacts, platform overrides and install options too.
    profiles = root / "requirements/profiles"
    files = [root / "modiff/compatibility/accelerators.v1.json",
             *profiles.glob("*.toml"), *profiles.glob("*.txt")]
    return {
        "lockedBase": {name: sorted(values) for name, values in sorted(versions.items())},
        "lockDigest": hashlib.sha256(lock.encode()).hexdigest(),
        "declarationDigest": _digest([dependencies, project["project"]["optional-dependencies"],
                                      project["project"]["requires-python"], project["tool"]["uv"]]),
        "installerDigest": _digest({file.relative_to(root).as_posix(): file.read_text(encoding="utf-8")
                                    for file in files}),
    }


def consumers():
    # Inspect the resolved declarations, after legacy Transformers/PEFT aliases
    # have been mapped to base delivery. No registry or user extensions needed.
    from modiff.diffusers_base_routes import has_reviewed_base_route
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    return {
        key: {
            "pipeline": value.pipeline_class, "model": value.model_type, "tasks": sorted(value.modes),
            "loader": f"{value.loader_module}.{value.loader_action}", "path": value.execution_path,
            "delivery": value.optional_runtime_delivery,
            "targets": sorted(value.optional_runtime_platform_deliveries),
            "public": value.public, "optional": sorted(value.optional_runtime_profiles),
            "provider": value.required_diffusers_provider, "stableAlternative": has_reviewed_base_route(value),
        }
        for key, value in sorted(DIFFUSERS_EXECUTION_PROFILES.items())
    }


def inventory(routes):
    from modiff.diffusers_profiles import BASE_MODEL_RUNTIME_PROFILE_IDS
    from modiff.optional_runtimes import GALLERY_MEDIA_RUNTIME_PROFILE_ID, OPTIONAL_RUNTIME_PROFILES

    profiles = {}
    for key, profile in sorted(OPTIONAL_RUNTIME_PROFILES.items()):
        bindings = {name: spec for name, spec in routes.items() if key in spec["optional"]}
        if key in BASE_MODEL_RUNTIME_PROFILE_IDS or key == GALLERY_MEDIA_RUNTIME_PROFILE_ID:
            delivery = "historical"
        elif bindings and all(item["stableAlternative"] for item in bindings.values()):
            delivery = "base-or-provider"
        elif bindings:
            delivery = "required"
        else:
            delivery = "feature"
        profiles[key] = {
            "delivery": delivery, "consumers": sorted(bindings),
            "packages": sorted(p.requirement for p in profile.packages if p.role == "runtime_root"),
            "enabledTargets": sorted(f"{p.platform}/{p.machine}" for p in profile.target_contracts
                                     if p.cutover_ready and p.activation_available),
            "spec": profile.spec_digest,
        }
    return {**dependency_inputs(ROOT), "consumersDigest": _digest(routes), "profiles": profiles}


def validate_review(current, reviewed):
    """List all changes, including a consumer still referring to a historical ID."""
    problems = []
    for key, value in current.items():
        if key != "profiles" and value != reviewed.get(key):
            problems.append(f"{key} changed. Recheck the dependency and its consumers.")
    records = reviewed["profiles"]
    for name in sorted(set(records) | set(current["profiles"])):
        actual = current["profiles"].get(name)
        record = records.get(name, {})
        if not actual or any(value != record.get(key) for key, value in actual.items()):
            problems.append(f"{name} has a missing or stale dependency review.")
            continue
        if actual["delivery"] == "historical" and actual["consumers"]:
            problems.append(f"{name} is historical but selected by {actual['consumers']}.")
        if not record.get("reason", "").strip() or not record.get("retest", "").strip():
            problems.append(f"{name} needs a reason and a retest condition.")
        if actual["delivery"] != "historical" and any(".dev" in p for p in actual["packages"]):
            if record.get("reviewedAgainst") != current["lockedBase"]["diffusers"]:
                problems.append(f"{name} exception must be rechecked against the locked release.")
    return problems


class RequiredChecks:
    """Refuse missing, skipped, deselected or expected-failing stable probes."""

    def __init__(self):
        self.pending = set()
        self.required_paths = {f"tests/{name}.py" for name in REQUIRED}
        self.missing = set(self.required_paths)

    def pytest_itemcollected(self, item):
        path = item.nodeid.split("::", 1)[0]
        if path in self.required_paths:
            self.missing.discard(path)
            self.pending.add(item.nodeid)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
            self.pending.discard(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus or not (self.missing or self.pending):
            return
        session.exitstatus = 1
        failures = sorted(self.missing | self.pending)
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            reporter.write_sep("=", f"FAILED: {len(failures)} missing or incomplete required runtime checks", red=True)
            for name in failures:
                reporter.write_line(name)


def pytest_configure(config):
    config.pluginmanager.register(RequiredChecks())


if __name__ == "__main__":
    execution = consumers()
    current = inventory(execution)
    print(json.dumps({**current, "consumers": execution}, indent=2))
    errors = validate_review(current, json.loads(REVIEW.read_bytes()))
    if errors:
        raise SystemExit("\n".join(errors))
