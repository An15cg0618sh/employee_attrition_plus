"""Responsible attrition prediction workflows (aggregate batch & demonstration record)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import RESPONSIBLE_AI_NOTICE
from src.model_evaluation import get_positive_probabilities
from src.model_training import TrainedModelBundle
from src.schema_validation import validate_dataset_schema


@dataclass
class BatchPredictionSummary:
    """Aggregate-only summary of batch predictions (no employee ranking or PII)."""

    total_records: int
    predicted_positive_count: int
    predicted_negative_count: int
    predicted_positive_rate: float
    mean_probability: float | None
    probability_bins: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_version: str = ""
    notice: str = RESPONSIBLE_AI_NOTICE


@dataclass
class SinglePredictionResult:
    """Prediction output for a single demonstration record."""

    predicted_label: int
    predicted_probability: float | None
    risk_band: str
    threshold_used: float
    model_version: str
    notice: str = RESPONSIBLE_AI_NOTICE


def _risk_band(prob: float | None, threshold: float) -> str:
    if prob is None:
        return "Unknown (no probability)"
    if prob >= max(0.7, threshold + 0.15):
        return "Elevated Statistical Score"
    if prob >= threshold:
        return "Moderate Statistical Score"
    return "Lower Statistical Score"


def predict_attrition_batch(
    bundle: TrainedModelBundle,
    df: pd.DataFrame,
    threshold: float = 0.5,
) -> tuple[BatchPredictionSummary, np.ndarray, np.ndarray | None]:
    """Run batch prediction on a schema-compatible DataFrame, returning aggregate stats."""
    schema = validate_dataset_schema(
        df,
        target_col=bundle.target_col if bundle.target_col in df.columns else None,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    if not schema.is_compatible_with_model:
        raise ValueError(" ".join(schema.actionable_messages))

    X = df[bundle.feature_cols].copy()
    y_prob = get_positive_probabilities(bundle.pipeline, X)
    if y_prob is not None:
        y_pred = (y_prob >= threshold).astype(int)
        mean_prob = round(float(np.mean(y_prob)), 4)
        hist_counts, bin_edges = np.histogram(y_prob, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        bins_df = pd.DataFrame(
            {
                "probability_range": [
                    f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}" for i in range(len(hist_counts))
                ],
                "count": [int(c) for c in hist_counts],
            }
        )
    else:
        y_pred = np.asarray(bundle.pipeline.predict(X), dtype=int)
        mean_prob = None
        bins_df = pd.DataFrame()

    pos_count = int(np.sum(y_pred == 1))
    total = int(len(y_pred))
    summary = BatchPredictionSummary(
        total_records=total,
        predicted_positive_count=pos_count,
        predicted_negative_count=total - pos_count,
        predicted_positive_rate=round(float(pos_count / total), 4) if total > 0 else 0.0,
        mean_probability=mean_prob,
        probability_bins=bins_df,
        model_version=f"{bundle.model_name} ({bundle.version_tag})",
    )
    return summary, y_pred, y_prob


def predict_single_record(
    bundle: TrainedModelBundle,
    record: dict[str, Any],
    threshold: float = 0.5,
) -> SinglePredictionResult:
    """Predict attrition likelihood for a single demonstration record."""
    row_df = pd.DataFrame([{col: record.get(col) for col in bundle.feature_cols}])
    y_prob = get_positive_probabilities(bundle.pipeline, row_df)
    prob_val = round(float(y_prob[0]), 4) if y_prob is not None else None
    if prob_val is not None:
        pred_label = int(prob_val >= threshold)
    else:
        pred_label = int(bundle.pipeline.predict(row_df)[0])

    return SinglePredictionResult(
        predicted_label=pred_label,
        predicted_probability=prob_val,
        risk_band=_risk_band(prob_val, threshold),
        threshold_used=threshold,
        model_version=f"{bundle.model_name} ({bundle.version_tag})",
    )
