"""Tests for evaluation edge cases, model comparison, and bounded optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.model_comparison import compare_models
from src.model_evaluation import evaluate_predictions
from src.model_training import train_model_pipeline
from src.optimization import optimize_model_pipeline


def test_evaluate_predictions_single_class_safe() -> None:
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.7, 0.3])
    metrics = evaluate_predictions(y_true, y_pred, y_prob=y_prob)
    assert metrics.roc_auc is None
    assert metrics.pr_auc is None
    assert any("single class" in w.lower() for w in metrics.warnings)


def test_optimization_and_comparison() -> None:
    rng = np.random.default_rng(7)
    n = 90
    df = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n),
            "f2": rng.uniform(0, 10, n),
            "dept": rng.choice(["A", "B"], n),
            "quit": ([0] * 60) + ([1] * 30),
        }
    )
    base, X_tr, X_te, y_tr, y_te = train_model_pipeline(
        df, ["f1", "f2", "dept"], "quit", model_type="decision_tree", random_state=42
    )
    opt, summary = optimize_model_pipeline(
        X_tr,
        y_tr,
        X_te,
        y_te,
        ["f1", "f2", "dept"],
        ["f1", "f2"],
        ["dept"],
        "quit",
        base.target_mapping,
        base.dataset_fingerprint,
        model_type="decision_tree",
        n_iter=3,
        cv_folds=2,
        random_state=42,
    )
    assert opt.is_optimized is True
    assert "best_params" in summary
    comp = compare_models([base, opt])
    assert len(comp) == 2
