"""Execution resolves the same installed roots as model discovery, without downloads."""
import logging
import json

import pytest
from huggingface_hub.errors import CorruptedCacheException

from utils import huggingface as hf

REVISION = "a" * 40


@pytest.fixture
def selected_cache(tmp_path, monkeypatch):
    from modiff import model_artifact_catalog as catalog
    # Load existing profile declarations before narrowing this test's catalog.
    from modiff.auto_resource import artifact_cache_status  # noqa: F401
    primary, secondary = tmp_path / "primary", tmp_path / "secondary"
    primary.mkdir()
    repo = "example/selected"
    snapshot = secondary / "models--example--selected" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    files = {"modular_model_index.json": b"{}", "variants/fp8r/model.safetensors": b"weights"}
    for name, body in files.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    plan = {"revision": REVISION, "files": [
        {"name": "modular_model_index.json", "size": 2},
        {"name": "native.safetensors", "size": 6},
    ]}
    (snapshot / "native.safetensors").write_bytes(b"native")
    receipt = snapshot.parent.parent / ".modiff_download_plan.json"
    receipt.write_text(json.dumps(plan))
    inventories = [{"repo": repo, "revision": REVISION, "files": [
        {"path": name, "byteSize": len(body)} for name, body in files.items()
    ]}]
    monkeypatch.setattr(catalog, "read_model_artifact_catalog", lambda: {"models": [], "downloadInventories": inventories})
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(primary)), ("secondary", str(secondary))])
    monkeypatch.setattr(hf, "HfApi", lambda *args, **kwargs: pytest.fail("Cache observation must not call the Hub"))
    record = {"id": repo, "cache_dirs": [str(primary), str(secondary)], "revisions": [{"hash": REVISION}]}
    return primary, snapshot, receipt, record, inventories


@pytest.mark.parametrize("native_complete", [True, False])
def test_observed_selection_ignores_old_native_receipt(selected_cache, native_complete):
    from modiff.auto_resource import artifact_cache_status
    primary, snapshot, receipt, record, _ = selected_cache
    before = receipt.read_bytes()
    if not native_complete:
        (snapshot / "native.safetensors").unlink()
    status = artifact_cache_status(record["id"], [record])
    assert status.get("observedSelections") == [{
        "revision": REVISION,
        "files": ["modular_model_index.json", "variants/fp8r/model.safetensors"],
        "complete": True,
        "state": "complete", "totalBytes": 9, "downloadBytes": 0,
    }]
    assert status["complete"] is native_complete
    assert status["plannedFiles"] == ["modular_model_index.json", "native.safetensors"]
    assert receipt.read_bytes() == before
    assert list(primary.iterdir()) == []


@pytest.mark.parametrize("removed,complete", [
    (None, True), ("variants/fp8r/model.safetensors", False), ("modular_model_index.json", False)
])
def test_revision_only_loader_without_receipt_uses_runtime_files(selected_cache, removed, complete):
    from modiff.auto_resource import artifact_cache_status
    _, snapshot, receipt, record, inventories = selected_cache
    receipt.unlink()
    inventories[0]["files"].extend([
        {"path": "README.md", "byteSize": 50}, {"path": ".gitattributes", "byteSize": 10}])
    if removed:
        (snapshot / removed).unlink()
    status = artifact_cache_status(record["id"], [record])
    assert status["observedRevisions"] == [
        {"revision": REVISION, "complete": complete, "state": "complete" if complete else "absent"}]
    # A declared file selection still requires every named file, including docs.
    assert not status["observedSelections"][0]["complete"]
    assert not status["plannedRevision"]


def test_revision_checks_do_not_borrow_health_from_a_second_root(selected_cache):
    import shutil
    from modiff.auto_resource import artifact_cache_status
    primary, snapshot, receipt, record, inventories = selected_cache
    receipt.unlink()
    (snapshot / "config.json").write_bytes(b"{}")
    inventories[0]["files"].append({"path": "config.json", "byteSize": 2})
    first = primary / snapshot.relative_to(snapshot.parents[2])
    shutil.copytree(snapshot, first)
    (first / "config.json").write_bytes(b"!!")
    status = artifact_cache_status(record["id"], [record])
    assert status["complete"]  # a usable secondary copy exists
    assert status["observedRevisions"] == [{"revision": REVISION, "complete": False, "state": "damaged"}]
    exact, = status["observedSelections"]
    assert not exact["complete"] and exact["state"] == "damaged"
    assert exact["missingFiles"] == ["config.json"] and exact["downloadBytes"] == 2


@pytest.mark.parametrize("name,body", [
    ("variants/fp8r/config.json", b"[]"),
    ("variants/fp8r/model.safetensors.index.json", b"!!"),
    ("variants/fp8r/scheduler_config.json", b"\xff\xff"),
])
def test_damaged_selected_json_only_blocks_the_variant_using_it(selected_cache, name, body):
    _, snapshot, _, record, inventories = selected_cache
    (snapshot / name).write_bytes(body)
    inventories[0]["files"].append({"path": name, "byteSize": len(body)})
    inventories.append({"repo": record["id"], "revision": REVISION, "files": [
        {"path": "modular_model_index.json", "byteSize": 2},
        {"path": "native.safetensors", "byteSize": 6},
    ]})
    broken, usable = hf.observed_catalog_cache_selections(record["id"])
    assert broken["state"] == "damaged" and broken["missingFiles"] == [name]
    assert broken["downloadBytes"] == len(body) and not broken["complete"]
    assert usable["complete"] and usable["downloadBytes"] == 0


def test_metadata_above_the_inspection_limit_cannot_authorize_a_variant(selected_cache):
    _, snapshot, _, record, inventories = selected_cache
    payload = b"{}" + b" " * 1024**2
    (snapshot / "modular_model_index.json").write_bytes(payload)
    inventories[0]["files"][0]["byteSize"] = len(payload)
    observation, = hf.observed_catalog_cache_selections(record["id"])
    assert observation["state"] == "inaccessible"
    assert not observation["complete"] and observation["downloadBytes"] is None


def test_observed_variants_remain_separate_without_a_receipt_or_weight_reads(selected_cache, monkeypatch):
    from modiff.auto_resource import artifact_cache_status
    _, snapshot, receipt, record, inventories = selected_cache
    receipt.unlink()
    inventories.append({"repo": record["id"], "revision": REVISION, "files": [
        {"path": "modular_model_index.json", "byteSize": 2},
        {"path": "variants/nvfp4/model.safetensors", "byteSize": 4},
    ]})
    original_open = hf.Path.open

    def open_metadata_only(path, *args, **kwargs):
        assert path.suffix != ".safetensors", "Discovery must not read or hash model payloads"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(hf.Path, "open", open_metadata_only)
    status = artifact_cache_status(record["id"], [record])
    assert [item["complete"] for item in status["observedSelections"]] == [True, False]
    missing = status["observedSelections"][1]
    assert missing["state"] == "absent"
    assert missing["downloadBytes"] == 4
    assert missing["missingFiles"] == ["variants/nvfp4/model.safetensors"]
    assert not receipt.exists()
    assert (snapshot / "variants/fp8r/model.safetensors").stat().st_size == 7


@pytest.mark.parametrize("problem", ["missing", "size", "revision", "escape", "invalid_path", "split_roots", "earlier_incomplete"])
def test_observed_selection_rejects_incomplete_or_different_loader_snapshot(selected_cache, tmp_path, problem):
    from modiff.auto_resource import artifact_cache_status
    primary, snapshot, _, record, inventories = selected_cache
    weight = snapshot / "variants/fp8r/model.safetensors"
    if problem == "missing":
        weight.unlink()
    elif problem == "size":
        weight.write_bytes(b"bad")
    elif problem == "revision":
        inventories[0]["revision"] = "b" * 40
    elif problem == "escape":
        outside = tmp_path / "outside.safetensors"
        outside.write_bytes(b"weights")
        weight.unlink()
        weight.symlink_to(outside)
    elif problem == "invalid_path":
        inventories[0]["files"].append({"path": "../outside.safetensors", "byteSize": 7})
    else:
        first = primary / snapshot.relative_to(snapshot.parents[2])
        first.mkdir(parents=True)
        (first / "modular_model_index.json").write_bytes(b"{}")
        if problem == "split_roots":
            (snapshot / "modular_model_index.json").unlink()
        assert hf.exact_cached_snapshot_path(record["id"], REVISION, "modular_model_index.json") == first
    status = artifact_cache_status(record["id"], [record])
    observations = status.get("observedSelections")
    assert observations and observations[0]["complete"] is False
    if problem in {"size", "revision", "escape", "invalid_path"}:
        assert status["observedRevisions"][0]["state"] == observations[0]["state"]
        assert observations[0]["state"] == {"size": "damaged", "revision": "revision_missing"}.get(problem, "inaccessible")


def test_shared_files_do_not_imply_prior_variant_install(selected_cache):
    from modiff.auto_resource import artifact_cache_status
    _, snapshot, receipt, record, inventories = selected_cache
    inventories.append({"repo": record["id"], "revision": REVISION, "files": [
        {"path": "modular_model_index.json", "byteSize": 2},
        {"path": "native.safetensors", "byteSize": 6},
    ]})
    (snapshot / "variants/fp8r/model.safetensors").unlink()
    first, second = artifact_cache_status(record["id"], [record])["observedSelections"]
    assert first["state"] == "absent" and first["downloadBytes"] == 7
    assert second["state"] == "complete" and second["downloadBytes"] == 0
    receipt.write_text(json.dumps({"revision": REVISION, "files": [
        {"name": f["path"], "size": f["byteSize"]} for f in inventories[0]["files"]]}))
    assert artifact_cache_status(record["id"], [record])["observedSelections"][0]["state"] == "partial"
    receipt.write_text(json.dumps({**json.loads(receipt.read_text()), "verified_complete": True}))
    assert artifact_cache_status(record["id"], [record])["observedSelections"][0]["state"] == "damaged"


def _variant_plan(inventories):
    return {"revision": REVISION, "snapshot_commit": REVISION, "files": [
        {"name": f["path"], "size": f["byteSize"]} for f in inventories[0]["files"]]}


@pytest.mark.parametrize("verified", [False, True])
def test_missing_index_counts_only_missing_bytes_but_never_allows_loading(selected_cache, verified):
    from modiff.auto_resource import artifact_cache_status
    _, snapshot, receipt, record, inventories = selected_cache
    receipt.write_text(json.dumps({**_variant_plan(inventories), "verified_complete": verified}))
    (snapshot / "modular_model_index.json").unlink()
    item, = artifact_cache_status(record["id"], [record])["observedSelections"]
    assert item["state"] == ("damaged" if verified else "partial")
    assert item["missingFiles"] == ["modular_model_index.json"]
    assert item["downloadBytes"] == 2 and not item["complete"]
    with pytest.raises(FileNotFoundError):
        hf.exact_cached_snapshot_path(record["id"], REVISION, "modular_model_index.json")


def test_never_borrow_download_history_from_a_different_root(selected_cache):
    from modiff.auto_resource import artifact_cache_status
    primary, snapshot, receipt, record, inventories = selected_cache
    first = primary / snapshot.relative_to(snapshot.parents[2])
    first.mkdir(parents=True)
    (first / "modular_model_index.json").write_bytes(b"{}")
    receipt.write_text(json.dumps({**_variant_plan(inventories), "verified_complete": True}))
    item, = artifact_cache_status(record["id"], [record])["observedSelections"]
    assert item["state"] == "absent" and item["downloadBytes"] == 7
    # The second root becomes authoritative once it owns the only marker.
    (first / "modular_model_index.json").unlink()
    assert artifact_cache_status(record["id"], [record])["observedSelections"][0]["complete"]


def test_linked_receipt_cannot_classify_or_overwrite_another_file(selected_cache, tmp_path):
    from modiff.auto_resource import artifact_cache_status
    _, snapshot, receipt, record, inventories = selected_cache
    (snapshot / "variants/fp8r/model.safetensors").unlink()
    external = tmp_path / "external.json"
    original = json.dumps({**_variant_plan(inventories), "verified_complete": True})
    external.write_text(original)
    receipt.unlink()
    receipt.symlink_to(external)
    item, = artifact_cache_status(record["id"], [record])["observedSelections"]
    assert item["state"] == "absent"
    hf._write_repo_download_plan(record["id"], str(snapshot.parents[2]), _variant_plan(inventories))
    assert external.read_text() == original


def test_failed_receipt_replacement_preserves_previous_plan(selected_cache, monkeypatch):
    _, snapshot, receipt, record, inventories = selected_cache
    previous = receipt.read_bytes()
    before = set(receipt.parent.iterdir())
    attempts = []

    def interrupt(source, destination):
        assert destination == receipt and source.parent == receipt.parent
        assert receipt.read_bytes() == previous
        attempts.append(json.loads(source.read_bytes())["verified_complete"])
        raise OSError("simulated interrupted replacement")

    monkeypatch.setattr(hf.os, "replace", interrupt)
    hf._write_repo_download_plan(record["id"], str(snapshot.parents[2]),
                                 {**_variant_plan(inventories), "verified_complete": True})
    assert attempts == [True] and receipt.read_bytes() == previous
    assert set(receipt.parent.iterdir()) == before


def test_oversized_or_foreign_receipts_are_ignored(selected_cache):
    _, snapshot, receipt, record, inventories = selected_cache
    valid = _variant_plan(inventories)
    receipt.write_bytes(json.dumps(valid).encode() + b" " * hf._MAX_RECEIPT_BYTES)
    assert hf.read_repo_download_plan(record["id"], snapshot.parents[2]) is None
    receipt.write_text(json.dumps({**valid, "repo_id": "other/model"}))
    assert hf.read_repo_download_plan(record["id"], snapshot.parents[2]) is None


def test_partial_snapshot_does_not_authorize_loading_if_hub_cannot_find_marker(selected_cache, monkeypatch):
    _, _, _, record, _ = selected_cache
    monkeypatch.setattr(hf, "cached_file_path", lambda *args, **kwargs: False)
    item, = hf.observed_catalog_cache_selections(record["id"])
    assert item["state"] == "inaccessible"
    assert not item["complete"] and item["downloadBytes"] is None


@pytest.mark.parametrize("complete", [True, False])
def test_only_successful_final_validation_marks_a_download_complete(selected_cache, monkeypatch, complete):
    _, snapshot, receipt, record, inventories = selected_cache
    plan = _variant_plan(inventories)
    monkeypatch.setitem(hf.CONFIG.hf, "cache_dir", str(snapshot.parents[2]))
    monkeypatch.setattr(hf, "_repo_download_plan", lambda *args: plan)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: str(snapshot))
    monkeypatch.setattr(hf, "_repair_validation_summary",
                        lambda *args: {"complete": complete, "reason": "fixture"})
    result = hf.download_hub_model(record["id"], revision=REVISION)
    assert result["complete"] is complete
    assert json.loads(receipt.read_bytes())["verified_complete"] is complete


def test_cache_locations_share_one_read_only_inspection_but_refresh_across_requests(monkeypatch):
    calls = []
    monkeypatch.setattr(hf, "_discovered_appdata_hf_cache_roots", lambda: calls.append(True) or [])
    with hf.cache_observation_scope():
        hf._hf_cache_locations()
        with hf.cache_observation_scope():
            hf._hf_cache_locations()
    assert len(calls) == 1
    hf._hf_cache_locations()
    assert len(calls) == 2


def test_startup_cache_override_keeps_the_user_default_discoverable(tmp_path, monkeypatch):
    monkeypatch.setitem(hf.CONFIG.hf, "cache_dir", str(tmp_path / "configured"))
    monkeypatch.setattr(hf, "HUGGINGFACE_HUB_CACHE", str(tmp_path / "configured"))
    monkeypatch.setattr(hf.Path, "home", classmethod(lambda cls: tmp_path / "user"))
    monkeypatch.setattr(hf, "_common_appdata_hf_cache_candidates", lambda: [])
    monkeypatch.setattr(hf, "_discovered_appdata_hf_cache_roots", lambda: [])
    assert str(tmp_path / "user/.cache/huggingface/hub") in [path for _, path in hf._hf_cache_locations()]


@pytest.fixture
def caches(tmp_path, monkeypatch):
    primary, secondary = tmp_path / "primary", tmp_path / "secondary"
    primary.mkdir()
    snapshot = secondary / "models--example--audio" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text("{}")
    monkeypatch.setitem(hf.CONFIG.hf, "cache_dir", str(primary))
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(primary)), ("default", str(secondary))])
    return primary, secondary, snapshot


def test_exact_installed_secondary_snapshot_is_loadable(caches):
    _, _, snapshot = caches
    assert hf.exact_cached_snapshot_path("example/audio", REVISION) == snapshot


def test_reviewed_motion_adapter_readiness_recovers_from_a_stale_variant_plan(tmp_path, monkeypatch):
    from modiff import auto_resource
    from modiff.model_artifact_catalog import catalog_repository_pin
    from modiff.studio_execution_specs import ANIMATEDIFF_MOTION_REPO

    repo = ANIMATEDIFF_MOTION_REPO
    pin = catalog_repository_pin(repo)
    revision, weight = pin["revision"], pin["weightName"]
    body = b"reviewed motion weights"
    monkeypatch.setattr(auto_resource, "catalog_repository_pin", lambda _repo: {**pin, "byteSize": len(body)}, raising=False)
    relative = f"models--{repo.replace('/', '--')}/snapshots/{revision}"
    primary, secondary = tmp_path / "primary", tmp_path / "secondary"
    old_snapshot, current_snapshot = primary / relative, secondary / relative
    old_snapshot.mkdir(parents=True)
    (old_snapshot / "config.json").write_text("{}", encoding="utf-8")
    obsolete = "diffusion_pytorch_model.fp16.safetensors"
    (old_snapshot / obsolete).write_bytes(body)
    receipt = old_snapshot.parent.parent / ".modiff_download_plan.json"
    receipt.write_text(json.dumps({"revision": revision, "files": [{"name": obsolete, "size": len(body)}]}),
                       encoding="utf-8")
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(primary)), ("secondary", str(secondary))])
    record = {"id": repo, "cache_dirs": [str(primary), str(secondary)], "revisions": [{"hash": revision}]}

    incomplete = auto_resource.artifact_cache_status(repo, [record])
    assert not incomplete["complete"] and incomplete["repairRequired"]
    assert weight in incomplete["missingFiles"]

    current_snapshot.mkdir(parents=True)
    (current_snapshot / weight).write_bytes(body)
    assert not auto_resource.artifact_cache_status(repo, [record])["complete"], "Do not join files across cache roots"
    (current_snapshot / "config.json").write_text("{}", encoding="utf-8")
    complete = auto_resource.artifact_cache_status(repo, [record])
    assert complete["complete"]
    assert complete["plannedRevision"] == revision
    assert set(complete["plannedFiles"]) == {"config.json", weight}
    assert hf.exact_cached_snapshot_path(repo, revision, weight) == current_snapshot
    assert json.loads(receipt.read_bytes())["files"][0]["name"] == obsolete


@pytest.mark.parametrize("canonical_alias", [False, True])
def test_cache_root_alias_accepts_lexical_and_canonical_files(tmp_path, monkeypatch, canonical_alias):
    actual = tmp_path / "actual"
    actual.mkdir()
    configured = tmp_path / "configured"
    configured.symlink_to(actual, target_is_directory=True)
    weight = actual / "weight.safetensors"
    weight.write_bytes(b"cached")
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(configured))])
    alias = weight if canonical_alias else configured / weight.name
    assert hf.resolve_managed_hf_cache_file(alias) == weight.resolve()

    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"private")
    (actual / "escape.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        hf.resolve_managed_hf_cache_file(alias.parent / "escape.safetensors")


def test_primary_cache_wins_and_wrong_revision_never_substitutes(caches):
    primary, _, _ = caches
    snapshot = primary / "models--example--audio" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text("{}")
    assert hf.exact_cached_snapshot_path("example/audio", REVISION) == snapshot
    with pytest.raises(FileNotFoundError):
        hf.exact_cached_snapshot_path("example/audio", "b" * 40)


def test_cross_cache_symlink_does_not_expand_file_authority(caches, tmp_path):
    primary, secondary, snapshot = caches
    outside = tmp_path / "private.json"
    outside.write_text("{}")
    link = snapshot / "escape.json"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        hf.resolve_managed_hf_cache_file(link)
    other_cache_file = primary / "other.json"
    other_cache_file.write_text("{}")
    linked = secondary / "other.json"
    linked.symlink_to(other_cache_file)
    with pytest.raises(ValueError, match="outside"):
        hf.resolve_managed_hf_cache_file(linked)


def _installed_model(cache, repo_id="example/image"):
    snapshot = cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text('{"_class_name": "QwenImagePipeline"}')
    return snapshot


@pytest.mark.parametrize("compact", [False, True])
def test_discovery_skips_absent_secondary_cache_without_error(tmp_path, monkeypatch, caplog, compact):
    primary, secondary = tmp_path / "configured", tmp_path / "unused-default"
    _installed_model(primary)
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(primary)), ("default", str(secondary))])
    monkeypatch.setattr(hf.logger, "propagate", True)

    with caplog.at_level(logging.DEBUG, logger="modiff"):
        models = hf.get_local_models(compact=compact)

    assert [model["id"] for model in models] == ["example/image"]
    assert models[0]["class_names"] == ["QwenImagePipeline"]
    if not compact:
        assert models[0]["cache_dir"] == str(primary)
        assert models[0]["cache_dirs"] == [str(primary)]
    assert not secondary.exists()
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)
    assert any(record.levelno == logging.DEBUG and str(secondary) in record.message for record in caplog.records)


def test_discovery_still_scans_existing_secondary_cache(tmp_path, monkeypatch):
    primary, secondary = tmp_path / "configured", tmp_path / "default"
    _installed_model(primary, "example/primary")
    _installed_model(secondary, "example/secondary")
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(primary)), ("default", str(secondary))])

    models = hf.get_local_models()

    assert [model["id"] for model in models] == ["example/primary", "example/secondary"]
    assert [model["cache_dir"] for model in models] == [str(primary), str(secondary)]


def test_auto_scans_models_without_crawling_datasets_and_rechecks_snapshots(tmp_path, monkeypatch):
    from modiff.auto_resource import artifact_revision_cache_status

    primary, secondary = tmp_path / "primary", tmp_path / "secondary"
    first = _installed_model(primary)
    second = _installed_model(secondary)
    weights = second / "weights.safetensors"
    weights.write_bytes(b"model")
    # Hub considers this unrelated model corrupt. It must not become eligible.
    broken = _installed_model(primary, "example/broken")
    refs = broken.parent.parent / "refs"
    refs.mkdir()
    (refs / "main").write_text("b" * 40)
    (primary / "datasets--example--large" / "snapshots" / REVISION).mkdir(parents=True)
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("first", str(primary)), ("second", str(secondary))])
    expected = [model for model in hf.get_local_models() if model["type"] == "model"]
    monkeypatch.setattr(hf, "scan_cache_dir", lambda *_: pytest.fail("Auto walked the entire Hub cache"))
    models = hf.get_local_models(models_only=True)
    assert [model["id"] for model in models] == ["example/image"]
    assert models[0]["cache_dirs"] == [str(primary), str(secondary)]
    assert models[0]["revisions"] == expected[0]["revisions"]
    assert models[0]["class_names"] == expected[0]["class_names"]

    def ready():
        models = hf.get_local_models(models_only=True)
        return artifact_revision_cache_status("example/image", REVISION, models)["exactRevisionComplete"]

    assert ready()
    weights.unlink()
    assert not ready()
    (first / "weights.safetensors").write_bytes(b"replacement")
    assert ready()
    first.rename(first.with_name("b" * 40))
    assert not ready()


def test_auto_scan_matches_hub_for_shared_blobs_and_unfinished_downloads(tmp_path, monkeypatch):
    from modiff.auto_resource import artifact_revision_cache_status
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("first", str(tmp_path))])
    snapshot = _installed_model(tmp_path)
    repo_blobs = snapshot.parent.parent / "blobs"
    repo_blobs.mkdir()
    shared = tmp_path / "blobs" / "ab" / ("ab" * 32)
    shared.parent.mkdir(parents=True)
    (tmp_path / "blobs" / ".huggingface-shared-blobs").write_text("1")
    shared.write_bytes(b"shared weight")
    blob = repo_blobs / ("f" * 64)
    try:
        blob.symlink_to(shared)
        (snapshot / "weights.safetensors").symlink_to(blob)
    except OSError as error:
        pytest.skip(f"Symlinks unavailable on this filesystem: {error}")
    (repo_blobs / "unfinished.incomplete").write_bytes(b"partial")
    baseline = hf.get_local_models()
    models = hf.get_local_models(models_only=True)
    assert len(models) == 1
    # Reading the model may change access times on some filesystems.
    assert dict(models[0], last_accessed=None) == dict(baseline[0], last_accessed=None)
    status = artifact_revision_cache_status("example/image", REVISION, models)
    assert status["exactRevisionComplete"]
    assert status["activeFiles"] == ["blobs/unfinished.incomplete"]
    shared.unlink()
    assert hf.get_local_models(models_only=True) == hf.get_local_models() == []


def test_auto_scan_falls_back_to_public_hub_api_without_single_repo_scanner(tmp_path, monkeypatch):
    _installed_model(tmp_path)
    (tmp_path / "datasets--example--data" / "snapshots" / REVISION).mkdir(parents=True)
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("first", str(tmp_path))])
    monkeypatch.setattr(hf, "_scan_cached_repo", None)
    assert [model["id"] for model in hf.get_local_models(models_only=True)] == ["example/image"]


def test_model_store_only_indexes_models_without_changing_full_hub_discovery(tmp_path, monkeypatch):
    from modiff.modelstore import ModelStore

    _installed_model(tmp_path)
    (tmp_path / "datasets--example--media" / "snapshots" / REVISION).mkdir(parents=True)
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("first", str(tmp_path))])
    monkeypatch.setattr(ModelStore, "update_local", lambda self: None)
    store = ModelStore()
    assert store.get_hf_ids() == ["example/image"]
    assert not store.is_hf_cached("example/media")
    _installed_model(tmp_path, "example/second")
    store.update_hf()
    assert store.get_hf_ids() == ["example/image", "example/second"]
    assert {entry["type"] for entry in hf.get_local_models()} == {"model", "dataset"}


@pytest.mark.parametrize("failure", ["stat_permission", "scan_permission", "scan_corruption"])
def test_discovery_retains_real_cache_errors_and_other_locations(tmp_path, monkeypatch, caplog, failure):
    primary, secondary = tmp_path / "configured", tmp_path / "default"
    primary.mkdir()
    _installed_model(secondary)
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(primary)), ("default", str(secondary))])
    monkeypatch.setattr(hf.logger, "propagate", True)
    real_scan = hf.scan_cache_dir
    real_stat = hf.Path.stat
    error = CorruptedCacheException("corrupt cache") if failure == "scan_corruption" else PermissionError("cache access denied")

    def scan(cache_dir):
        if cache_dir == str(primary):
            raise error
        return real_scan(cache_dir)

    def stat(path, *args, **kwargs):
        if path == primary:
            raise error
        return real_stat(path, *args, **kwargs)

    if failure == "stat_permission":
        monkeypatch.setattr(hf.Path, "stat", stat)
    else:
        monkeypatch.setattr(hf, "scan_cache_dir", scan)
    with caplog.at_level(logging.DEBUG, logger="modiff"):
        models = hf.get_local_models()

    assert [model["id"] for model in models] == ["example/image"]
    assert models[0]["cache_dir"] == str(secondary)
    errors = [record.message for record in caplog.records if record.levelno >= logging.ERROR]
    assert errors == [f"Error scanning cache directory {primary}: {error}"]


def test_discovery_retains_non_directory_cache_error(tmp_path, monkeypatch, caplog):
    primary, secondary = tmp_path / "configured", tmp_path / "default"
    primary.write_text("wrong cache path")
    _installed_model(secondary)
    monkeypatch.setattr(hf, "_hf_cache_locations", lambda: [("configured", str(primary)), ("default", str(secondary))])
    monkeypatch.setattr(hf.logger, "propagate", True)

    with caplog.at_level(logging.DEBUG, logger="modiff"):
        models = hf.get_local_models()

    assert [model["id"] for model in models] == ["example/image"]
    errors = [record.message for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(errors) == 1 and str(primary) in errors[0] and "expects a directory" in errors[0]
