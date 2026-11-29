"""Tests for protected artifact integrity, isolation, and corruption handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.artifact_manager import load_protected_model, save_protected_model
from src.model_training import train_model_pipeline


def _train_dummy_bundle(is_custom: bool = False):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, 50),
            "c1": rng.choice(["a", "b"], 50),
            "quit": ([0] * 30) + ([1] * 20),
        }
    )
    bundle, _, _, _, _ = train_model_pipeline(
        df, ["x1", "c1"], "quit", model_type="logistic_regression", is_custom_session=is_custom
    )
    return bundle


def test_protected_artifacts_present_and_verified() -> None:
    base = load_protected_model("baseline")
    opt = load_protected_model("optimized")
    assert base.status == "loaded"
    assert base.bundle is not None
    assert opt.status == "loaded"
    assert opt.bundle is not None


def test_tampered_artifact_rejected(tmp_path: Path) -> None:
    bundle = _train_dummy_bundle(is_custom=False)
    reg_path = tmp_path / "registry.json"
    art_path = tmp_path / "baseline_model.joblib"

    save_protected_model(bundle, "baseline", overwrite=True, registry_path=reg_path, artifact_path=art_path)
    # Tamper with artifact bytes
    art_path.write_bytes(b"tampered bytes")

    res = load_protected_model("baseline", registry_path=reg_path, artifact_path=art_path)
    assert res.status == "integrity_mismatch"
    assert res.bundle is None


def test_custom_session_model_cannot_overwrite_protected_slot(tmp_path: Path) -> None:
    custom_bundle = _train_dummy_bundle(is_custom=True)
    with pytest.raises(ValueError, match="Custom session models"):
        save_protected_model(
            custom_bundle,
            "baseline",
            overwrite=True,
            registry_path=tmp_path / "reg.json",
            artifact_path=tmp_path / "base.joblib",
        )


def test_overwrite_requires_explicit_confirmation(tmp_path: Path) -> None:
    bundle = _train_dummy_bundle(is_custom=False)
    reg_path = tmp_path / "registry.json"
    art_path = tmp_path / "baseline_model.joblib"

    save_protected_model(bundle, "baseline", overwrite=False, registry_path=reg_path, artifact_path=art_path)
    with pytest.raises(FileExistsError):
        save_protected_model(bundle, "baseline", overwrite=False, registry_path=reg_path, artifact_path=art_path)
