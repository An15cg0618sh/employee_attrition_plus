"""Tests for SHAP explainability and deterministic fallbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.explainability import compute_global_explanation, compute_local_explanation
from src.model_training import train_model_pipeline


def _sample_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    return pd.DataFrame(
        {
            "satisfaction_level": rng.uniform(0.1, 0.99, n),
            "last_evaluation": rng.uniform(0.3, 1.0, n),
            "department": rng.choice(["sales", "IT", "hr"], n),
            "quit": rng.integers(0, 2, n),
        }
    )


def test_global_and_local_shap_explanation() -> None:
    df = _sample_df()
    bundle, X_tr, X_te, y_tr, y_te = train_model_pipeline(
        df, ["satisfaction_level", "last_evaluation", "department"], "quit", model_type="random_forest"
    )
    g_res = compute_global_explanation(bundle, X_te, y_sample=y_te, max_samples=20)
    assert g_res.method_used == "SHAP"
    assert set(g_res.importance_df["feature"]) == {"satisfaction_level", "last_evaluation", "department"}
    assert "causation" in g_res.disclaimer.lower()

    l_res = compute_local_explanation(bundle, X_te.iloc[[0]])
    assert "SHAP" in l_res.method_used
    assert len(l_res.contributions_df) == 3


def test_explainability_fallback_chain() -> None:
    df = _sample_df()
    bundle, X_tr, X_te, y_tr, y_te = train_model_pipeline(
        df, ["satisfaction_level", "last_evaluation", "department"], "quit", model_type="logistic_regression"
    )
    perm_res = compute_global_explanation(
        bundle, X_te, y_sample=y_te, max_samples=20, force_method="permutation"
    )
    assert "Permutation" in perm_res.method_used
    assert len(perm_res.importance_df) == 3

    native_res = compute_global_explanation(
        bundle, X_te, y_sample=None, max_samples=20, force_method="native"
    )
    assert "Native" in native_res.method_used
    assert len(native_res.importance_df) == 3
