"""Model evaluation metrics with safe handling of edge cases."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationMetrics:
    """Standardized binary classification evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    pr_auc: float | None
    confusion_matrix: list[list[int]]
    support: int
    positive_rate_true: float
    positive_rate_pred: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "confusion_matrix": self.confusion_matrix,
            "support": self.support,
            "positive_rate_true": self.positive_rate_true,
            "positive_rate_pred": self.positive_rate_pred,
            "warnings": list(self.warnings),
        }


def get_positive_probabilities(pipeline: Any, X: pd.DataFrame) -> np.ndarray | None:
    """Safely extract positive-class probabilities from a fitted estimator/pipeline."""
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return np.asarray(probs[:, 1], dtype=float)
        if probs.ndim == 2 and probs.shape[1] == 1:
            return np.asarray(probs[:, 0], dtype=float)
    if hasattr(pipeline, "decision_function"):
        scores = np.asarray(pipeline.decision_function(X), dtype=float)
        # Sigmoid calibration fallback for ranking metrics
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
    return None


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_prob: np.ndarray | None = None,
) -> EvaluationMetrics:
    """Compute binary classification metrics safely, including single-class edge cases."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    warnings: list[str] = []

    if len(y_true_arr) == 0:
        raise ValueError("Cannot evaluate metrics on an empty array.")

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist()

    unique_true = np.unique(y_true_arr)
    roc_auc: float | None = None
    pr_auc: float | None = None

    if len(unique_true) < 2:
        warnings.append(
            "Ground truth contains only a single class; ROC-AUC and PR-AUC are undefined."
        )
    elif y_prob is None:
        warnings.append("Model does not expose probabilities; ROC-AUC and PR-AUC omitted.")
    else:
        y_prob_arr = np.asarray(y_prob, dtype=float)
        if np.isnan(y_prob_arr).any():
            warnings.append("Predicted probabilities contain NaN; ROC-AUC and PR-AUC omitted.")
        else:
            roc_auc = round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4)
            pr_auc = round(float(average_precision_score(y_true_arr, y_prob_arr)), 4)

    return EvaluationMetrics(
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix=cm,
        support=int(len(y_true_arr)),
        positive_rate_true=round(float(np.mean(y_true_arr == 1)), 4),
        positive_rate_pred=round(float(np.mean(y_pred_arr == 1)), 4),
        warnings=warnings,
    )


def evaluate_classifier(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Evaluate a fitted classification pipeline on a test dataset."""
    y_prob = get_positive_probabilities(pipeline, X_test)
    if y_prob is not None and threshold != 0.5:
        y_pred = (y_prob >= threshold).astype(int)
    else:
        y_pred = np.asarray(pipeline.predict(X_test), dtype=int)
    return evaluate_predictions(y_test, y_pred, y_prob=y_prob)
