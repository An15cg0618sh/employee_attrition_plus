"""Tests for preprocessing, leakage prevention, and model training reproducibility."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_preprocessing import prepare_features_and_target, split_train_test
from src.model_training import train_model_pipeline


def _make_sample_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "num_a": rng.normal(0, 1, size=n),
            "num_b": rng.uniform(10, 50, size=n),
            "cat_a": rng.choice(["sales", "IT", "hr"], size=n),
            "quit": ([0] * int(n * 0.7)) + ([1] * (n - int(n * 0.7))),
        }
    )


def test_split_preserves_disjoint_indices_no_leakage() -> None:
    df = _make_sample_df(100)
    X, y, _ = prepare_features_and_target(df, ["num_a", "num_b", "cat_a"], "quit")
    X_tr, X_te, y_tr, y_te = split_train_test(X, y, test_size=0.2, random_state=42)
    assert len(set(X_tr.index) & set(X_te.index)) == 0
    assert len(X_tr) == 80
    assert len(X_te) == 20


def test_training_reproducibility_and_custom_isolation() -> None:
    df = _make_sample_df(80)
    b1, _, _, _, _ = train_model_pipeline(
        df,
        ["num_a", "num_b", "cat_a"],
        "quit",
        model_type="logistic_regression",
        random_state=42,
        is_custom_session=True,
    )
    b2, _, _, _, _ = train_model_pipeline(
        df,
        ["num_a", "num_b", "cat_a"],
        "quit",
        model_type="logistic_regression",
        random_state=42,
        is_custom_session=True,
    )
    assert b1.is_custom_session is True
    assert b1.metrics.f1 == b2.metrics.f1
    assert b1.metrics.accuracy == b2.metrics.accuracy
    assert b1.model_fingerprint == b2.model_fingerprint
