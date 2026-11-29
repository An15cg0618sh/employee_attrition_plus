"""Centralized, integrity-verified model artifact management."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib

from src.config import (
    ARTIFACTS_DIR,
    BASELINE_MODEL_PATH,
    MODEL_REGISTRY_PATH,
    OPTIMIZED_MODEL_PATH,
)
from src.model_training import TrainedModelBundle

ArtifactSlot = Literal["baseline", "optimized"]


@dataclass
class ArtifactLoadResult:
    """Result of loading a protected model artifact."""

    bundle: TrainedModelBundle | None
    slot: ArtifactSlot
    path: Path
    sha256: str = ""
    status: str = "missing"  # loaded | missing | corrupt | integrity_mismatch
    message: str = ""


def _slot_path(slot: ArtifactSlot) -> Path:
    if slot == "baseline":
        return BASELINE_MODEL_PATH
    if slot == "optimized":
        return OPTIMIZED_MODEL_PATH
    raise ValueError(f"Unknown artifact slot: {slot!r}")


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_registry(registry_path: Path = MODEL_REGISTRY_PATH) -> dict[str, Any]:
    """Load the JSON model registry safely, returning empty structure if missing/corrupt."""
    if not registry_path.exists():
        return {"artifacts": {}}
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("artifacts"), dict):
            return data
    except Exception:  # noqa: BLE001
        pass
    return {"artifacts": {}, "warning": "Registry file was corrupted and reset in memory."}


def _save_registry(registry: dict[str, Any], registry_path: Path = MODEL_REGISTRY_PATH) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def save_protected_model(
    bundle: TrainedModelBundle,
    slot: ArtifactSlot,
    overwrite: bool = False,
    registry_path: Path = MODEL_REGISTRY_PATH,
    artifact_path: Path | None = None,
) -> tuple[Path, str]:
    """Persist a TrainedModelBundle to a protected slot with SHA-256 registration."""
    if bundle.is_custom_session:
        raise ValueError(
            "Custom session models are isolated in memory and cannot be saved directly to protected slots."
        )

    target_path = artifact_path or _slot_path(slot)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Protected {slot} artifact already exists at {target_path.name}. "
            "Explicit user confirmation (overwrite=True) is required to replace it."
        )

    joblib.dump(bundle, target_path)
    file_hash = compute_file_sha256(target_path)

    registry = load_registry(registry_path)
    registry.setdefault("artifacts", {})[slot] = {
        "filename": target_path.name,
        "sha256": file_hash,
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "metadata": bundle.to_metadata_dict(),
    }
    _save_registry(registry, registry_path)
    return target_path, file_hash


def load_protected_model(
    slot: ArtifactSlot,
    registry_path: Path = MODEL_REGISTRY_PATH,
    artifact_path: Path | None = None,
) -> ArtifactLoadResult:
    """Safely load a protected model artifact after verifying registry integrity."""
    target_path = artifact_path or _slot_path(slot)
    # Enforce path containment inside ARTIFACTS_DIR when using default directory
    if artifact_path is None:
        resolved = target_path.resolve()
        if ARTIFACTS_DIR.resolve() not in resolved.parents:
            return ArtifactLoadResult(
                bundle=None,
                slot=slot,
                path=target_path,
                status="corrupt",
                message="Artifact path outside protected artifacts directory is not permitted.",
            )

    if not target_path.exists():
        return ArtifactLoadResult(
            bundle=None,
            slot=slot,
            path=target_path,
            status="missing",
            message=f"No saved {slot} model artifact found at {target_path.name}.",
        )

    actual_hash = compute_file_sha256(target_path)
    registry = load_registry(registry_path)
    registered_entry = registry.get("artifacts", {}).get(slot)

    if registered_entry and registered_entry.get("sha256"):
        expected_hash = registered_entry["sha256"]
        if actual_hash != expected_hash:
            return ArtifactLoadResult(
                bundle=None,
                slot=slot,
                path=target_path,
                sha256=actual_hash,
                status="integrity_mismatch",
                message=(
                    f"Integrity check failed for {slot} artifact: SHA-256 mismatch. "
                    "Refusing to load unverified or modified joblib file."
                ),
            )
    else:
        return ArtifactLoadResult(
            bundle=None,
            slot=slot,
            path=target_path,
            sha256=actual_hash,
            status="integrity_mismatch",
            message=(
                f"Artifact {target_path.name} is not registered in model_registry.json. "
                "Refusing to load unregistered joblib file."
            ),
        )

    try:
        loaded = joblib.load(target_path)
    except Exception as exc:  # noqa: BLE001
        return ArtifactLoadResult(
            bundle=None,
            slot=slot,
            path=target_path,
            sha256=actual_hash,
            status="corrupt",
            message=f"Failed to deserialize {slot} artifact: {exc}",
        )

    if not isinstance(loaded, TrainedModelBundle):
        return ArtifactLoadResult(
            bundle=None,
            slot=slot,
            path=target_path,
            sha256=actual_hash,
            status="corrupt",
            message=f"Loaded {slot} artifact has unexpected type {type(loaded).__name__}.",
        )

    return ArtifactLoadResult(
        bundle=loaded,
        slot=slot,
        path=target_path,
        sha256=actual_hash,
        status="loaded",
        message=f"Loaded {slot} model ({loaded.model_name}, {loaded.version_tag}).",
    )
