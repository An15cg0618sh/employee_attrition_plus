"""Model comparison utilities across baseline, optimized, and custom models."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.model_training import TrainedModelBundle


def compare_models(bundles: list[TrainedModelBundle]) -> pd.DataFrame:
    """Create a comparison table sorted by F1 and ROC-AUC."""
    if not bundles:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        m = bundle.metrics
        rows.append(
            {
                "model_id": bundle.model_id,
                "model_name": bundle.model_name,
                "version_tag": bundle.version_tag,
                "is_optimized": bundle.is_optimized,
                "is_custom_session": bundle.is_custom_session,
                "accuracy": m.accuracy,
                "precision": m.precision,
                "recall": m.recall,
                "f1": m.f1,
                "roc_auc": m.roc_auc if m.roc_auc is not None else float("nan"),
                "pr_auc": m.pr_auc if m.pr_auc is not None else float("nan"),
                "cv_f1_mean": bundle.cv_metrics.get("cv_f1_mean", float("nan")),
                "train_size": bundle.train_size,
                "test_size": bundle.test_size,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["f1", "roc_auc"], ascending=[False, False], na_position="last")
    return df.reset_index(drop=True)
