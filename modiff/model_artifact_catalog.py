from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "model-artifact-catalog.json"
AUTO_TRUST_LEVELS = {"official", "modiff_qualified"}
COMMUNITY_DISPLAY_MIN_DOWNLOADS = 1_000
COMMUNITY_DISPLAY_MIN_LIKES = 10
IMMUTABLE_HUB_REVISION = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)


def pipeline_layout_issue(repo: str) -> str | None:
    """These pinned upstream files need component conversion before pipeline loading."""
    if repo.casefold() in {"black-forest-labs/flux.1-dev-fp8", "black-forest-labs/flux.1-kontext-dev-nvfp4"}:
        return (f"{repo} is a single checkpoint without a Diffusers model_index.json. "
                "Choose the original pipeline and a supported offload mode.")
    return None


def read_model_artifact_catalog() -> dict[str, Any]:
    with CATALOG_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schemaVersion") != 1 or not isinstance(payload.get("models"), list):
        raise ValueError("Unsupported model artifact catalog schema.")
    defaults = payload.get("artifactDefaults") if isinstance(payload.get("artifactDefaults"), dict) else {}
    checked_at = payload.get("checkedAt")
    for model in payload["models"]:
        if not isinstance(model, dict):
            continue
        model.setdefault("baseRevision", None)
        artifacts = model.get("artifacts") if isinstance(model.get("artifacts"), list) else []
        expanded = []
        for raw in artifacts:
            if not isinstance(raw, dict):
                continue
            artifact = {**defaults, **raw}
            artifact["popularitySnapshot"] = {
                "checkedAt": checked_at,
                "downloads": int(raw.get("downloads") or 0),
                "likes": int(raw.get("likes") or 0),
            }
            trust = str(raw.get("trust") or "community")
            if "qualificationEvidence" not in raw:
                artifact["qualificationEvidence"] = {
                    "status": "runtime-qualified" if trust == "modiff_qualified" else "documented" if trust == "official" else "community-option",
                    "source": "modiff-qualification" if trust == "modiff_qualified" else "publisher" if trust == "official" else "hub-popularity-snapshot",
                }
            format_name = str(raw.get("format") or "native")
            if "supportedBackends" not in raw:
                artifact["supportedBackends"] = (
                    ["cuda"]
                    if format_name in {"diffusers-bnb", "nvfp4", "mxfp8"}
                    else ["cuda", "rocm"]
                    if format_name == "fp8"
                    else ["cuda", "rocm", "mps", "cpu"]
                    if format_name == "gguf"
                    else defaults.get("supportedBackends", [])
                )
            if "supportedPlatforms" not in raw and format_name in {"nvfp4", "mxfp8"}:
                artifact["supportedPlatforms"] = ["linux"]
            expanded.append(artifact)
        model["artifacts"] = expanded
    return payload


def catalog_model(model_type: str) -> dict[str, Any] | None:
    for model in read_model_artifact_catalog()["models"]:
        if isinstance(model, dict) and model.get("modelType") == model_type:
            return model
    return None


def catalog_artifact(model_type: str, repo: str) -> dict[str, Any] | None:
    model = catalog_model(model_type)
    for artifact in (model or {}).get("artifacts") or []:
        if isinstance(artifact, dict) and str(artifact.get("repo") or "").lower() == repo.lower():
            return artifact
    return None


def catalog_repository_pin(repo: str, *, model_type: str | None = None) -> dict[str, Any] | None:
    """Return the reviewed immutable pin for a cataloged Hub repository.

    Base models, optional artifacts, and fixed auxiliary repositories all use
    the same lookup so loaders cannot accidentally follow a moving branch for
    one part of a curated pipeline. Repository matching is case-insensitive,
    but the catalog remains the source of truth for the canonical spelling.
    """

    repository = str(repo or "").strip()
    if not repository:
        return None
    return _catalog_repository_pin(read_model_artifact_catalog(), repository, model_type=model_type)


def _catalog_repository_pin(
    catalog: dict[str, Any], repo: str, *, model_type: str | None = None,
) -> dict[str, Any] | None:
    """Keep batch publication and individual loaders on the same lookup rules."""

    repository = str(repo or "").strip()
    if not repository:
        return None
    repository_lower = repository.lower()
    models = catalog["models"]
    if model_type:
        scoped = [model for model in models if model.get("modelType") == model_type]
        models = scoped + [model for model in models if model not in scoped]
    for model in models:
        if str(model.get("baseRepo") or "").lower() == repository_lower:
            return {
                "repo": model["baseRepo"],
                "revision": model.get("baseRevision"),
                "license": model.get("baseLicense"),
                "kind": "base",
                "modelType": model.get("modelType"),
            }
        for artifact in model.get("artifacts") or []:
            if str(artifact.get("repo") or "").lower() == repository_lower:
                return {**artifact, "kind": "artifact", "modelType": model.get("modelType")}
    for pin in catalog.get("repositoryPins") or []:
        if isinstance(pin, dict) and str(pin.get("repo") or "").lower() == repository_lower:
            return {**pin, "kind": "auxiliary"}
    return None


def catalog_artifact_file(repo: str, filename: str) -> dict[str, Any] | None:
    """Return one exact reviewed file contract from a cataloged artifact."""

    pin = catalog_repository_pin(repo)
    if pin is None or pin.get("kind") != "artifact":
        return None
    selected = str(filename or "").strip()
    matches = [
        item
        for item in pin.get("files") or []
        if isinstance(item, dict) and item.get("filename") == selected
    ]
    if len(matches) > 1:
        raise ValueError(f"Cataloged artifact {repo!r} has duplicate file contracts for {selected!r}.")
    if not matches:
        return None
    contract = matches[0]
    digest = str(contract.get("sha256") or "").lower()
    byte_size = contract.get("byteSize")
    if (
        not selected.lower().endswith(".gguf")
        or "/" in selected
        or "\\" in selected
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or isinstance(byte_size, bool)
        or not isinstance(byte_size, int)
        or byte_size <= 0
    ):
        raise ValueError(f"Cataloged artifact {repo!r} has an invalid immutable file contract.")
    return {**contract, "sha256": digest}


def catalog_download_inventory(repo: str, revision: str | None, files: list[str]) -> dict[str, Any] | None:
    """Return exact selected-file metadata, never a download/runtime approval.

    Keep this separate from single-file GGUF execution contracts. Any changed
    revision or app file selection invalidates the inventory instead of
    inheriting a base-family byte count.
    """
    if not revision or not files:
        return None
    matches = [item for item in read_model_artifact_catalog().get("downloadInventories", [])
               if str(item.get("repo", "")).lower() == repo.lower() and item.get("revision") == revision]
    if not matches:
        return None
    selected = []
    for inventory in matches:
        entries = inventory.get("files")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Invalid download inventory for {repo!r}.")
        names = [entry.get("path") if isinstance(entry, dict) else None for entry in entries]
        if (any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)
                or any(type(entry.get("byteSize")) is not int or entry["byteSize"] < 0 for entry in entries)):
            raise ValueError(f"Invalid download file metadata for {repo!r}.")
        if set(names) == set(files):
            selected.append(inventory)
    if len(selected) > 1:
        raise ValueError(f"Duplicate exact download selections for {repo!r} at {revision!r}.")
    if not selected:
        return None
    inventory = selected[0]
    return {**inventory, "exactBytes": sum(entry["byteSize"] for entry in inventory['files'])}


def catalog_weight_format_bytes(capability: dict[str, Any]) -> dict[str, int]:
    """Exact on-disk totals. Partial cache deltas require a separate observation."""
    repo = capability.get("defaultRepo")
    revisions = capability.get("revisionCandidates") or []
    variants = capability.get("weightFormatSelections")
    if not repo or not variants or len(revisions) != 1:
        return {}
    revision = revisions[0]
    selections = [{"repo": repo, "revision": revision, "weightFormat": "native",
                   "downloadFiles": capability.get("downloadFiles")}, *variants]
    totals = {}
    for selection in selections:
        if selection.get("repo") != repo or selection.get("revision") != revision:
            continue
        inventory = catalog_download_inventory(repo, revision, selection.get("downloadFiles") or [])
        if inventory:
            totals[selection["weightFormat"]] = inventory["exactBytes"]
    return totals


def catalog_revision(repo: str, *, model_type: str | None = None) -> str | None:
    """Return and validate the immutable revision recorded for ``repo``."""

    pin = catalog_repository_pin(repo, model_type=model_type)
    if pin is None:
        return None
    return _catalog_pin_revision(repo, pin)


def _catalog_pin_revision(repo: str, pin: dict[str, Any]) -> str:
    revision = str(pin.get("revision") or "").strip()
    if not IMMUTABLE_HUB_REVISION.fullmatch(revision):
        raise ValueError(f"Cataloged Hugging Face repository {repo!r} is missing a 40-character commit revision.")
    return revision.lower()


def catalog_profile_repository_revisions(profiles: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Bind declared profile repositories to reviewed commits with one catalog read.

    The caller selects the profiles eligible for this additive public metadata.
    Unrelated catalog artifacts and unknown repositories are never inferred.
    These pins describe authoring inputs, not runtime or artifact qualification.
    """

    if not profiles:
        return {}
    catalog = read_model_artifact_catalog()
    result = {}
    for profile in profiles:
        pairs = []
        seen = set()
        for repo in (
            profile.get("default_repo"), profile.get("fallback_repo"), *profile.get("compatible_repos", []),
        ):
            repository = str(repo or "").strip()
            if not repository or repository.lower() in seen:
                continue
            seen.add(repository.lower())
            pin = _catalog_repository_pin(catalog, repository, model_type=profile.get("model_type"))
            if pin is not None:
                pairs.append({"repo": repository, "revision": _catalog_pin_revision(repository, pin)})
        if len(pairs) > 32:
            raise ValueError(f"Execution profile {profile['id']!r} has more than 32 reviewed repository revisions.")
        if pairs:
            result[profile["id"]] = pairs
    return result


def resolve_model_revision(
    repo: str,
    revision: Any = None,
    *,
    model_type: str | None = None,
    source: str | None = None,
) -> str | None:
    """Preserve an explicit revision or pin a known curated Hub repository.

    Unknown repositories retain normal user-selected Hugging Face semantics.
    Local selections never inherit a Hub pin, even if their display value
    happens to match a cataloged repository ID.
    """

    explicit = str(revision or "").strip() or None
    if explicit is not None:
        return explicit
    if source is not None and str(source).strip().lower() != "hub":
        return None
    return catalog_revision(repo, model_type=model_type)


def require_catalog_revision(repo: str, *, model_type: str | None = None) -> str:
    """Return a reviewed pin for a fixed built-in repository or fail closed."""

    revision = catalog_revision(repo, model_type=model_type)
    if revision is None:
        raise ValueError(f"Built-in Hugging Face repository {repo!r} has no reviewed catalog revision.")
    return revision


def community_artifact_is_discoverable(artifact: dict[str, Any]) -> bool:
    return bool(
        int(artifact.get("downloads") or 0) >= COMMUNITY_DISPLAY_MIN_DOWNLOADS
        or int(artifact.get("likes") or 0) >= COMMUNITY_DISPLAY_MIN_LIKES
    )


def public_model_artifact_catalog() -> dict[str, Any]:
    catalog = read_model_artifact_catalog()
    return {
        **catalog,
        "policy": {
            "autoTrustLevels": sorted(AUTO_TRUST_LEVELS),
            "communityDisplayMinimumDownloads": COMMUNITY_DISPLAY_MIN_DOWNLOADS,
            "communityDisplayMinimumLikes": COMMUNITY_DISPLAY_MIN_LIKES,
            "popularityIsCompatibilityProof": False,
        },
    }


def refreshed_hub_metadata(*, model_type: str | None = None, repo: str | None = None) -> dict[str, Any]:
    """Return a live discovery overlay; never mutate vetted catalog selection fields."""
    from huggingface_hub import HfApi
    from modiff.config import CONFIG

    catalog = read_model_artifact_catalog()
    api = HfApi(token=CONFIG.hf.get("token"), library_name="MoDiff")
    refreshed = []
    for model in catalog["models"]:
        if model_type and model.get("modelType") != model_type:
            continue
        for artifact in model.get("artifacts") or []:
            artifact_repo = str(artifact.get("repo") or "")
            if not artifact_repo or (repo and artifact_repo.lower() != repo.lower()):
                continue
            try:
                info = api.model_info(artifact_repo)
                refreshed.append({
                    "modelType": model.get("modelType"),
                    "repo": artifact_repo,
                    "liveRevision": getattr(info, "sha", None),
                    "downloads": int(getattr(info, "downloads", 0) or 0),
                    "likes": int(getattr(info, "likes", 0) or 0),
                    "status": "available",
                })
            except Exception as exc:
                refreshed.append({
                    "modelType": model.get("modelType"),
                    "repo": artifact_repo,
                    "status": "unavailable",
                    "message": str(exc),
                })
    return {
        "checkedAt": datetime.now(timezone.utc).isoformat(),
        "selectionChanged": False,
        "artifacts": refreshed,
    }
