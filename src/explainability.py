"""Explainable AI module with SHAP primary and deterministic fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import RANDOM_STATE
from src.data_ingestion import compute_dataframe_fingerprint
from src.model_evaluation import get_positive_probabilities
from src.model_training import TrainedModelBundle

CAUSATION_DISCLAIMER = (
    "Model explanations describe how features contributed to the model's statistical output. "
    "They do NOT establish real-world causation or justify individual employment actions."
)


@dataclass
class GlobalExplanationResult:
    """Global feature importance and optional SHAP summary matrix."""

    method_used: str
    importance_df: pd.DataFrame
    model_fingerprint: str
    dataset_fingerprint: str
    cache_key: str
    shap_values_agg: pd.DataFrame | None = None
    X_sample_display: pd.DataFrame | None = None
    fallback_reason: str = ""
    disclaimer: str = CAUSATION_DISCLAIMER


@dataclass
class LocalExplanationResult:
    """Local feature contribution explanation for a single demonstration record."""

    method_used: str
    contributions_df: pd.DataFrame
    predicted_probability: float | None
    base_value: float | None
    model_fingerprint: str
    fallback_reason: str = ""
    disclaimer: str = CAUSATION_DISCLAIMER


def _map_transformed_to_original(
    transformed_names: list[str],
    original_features: list[str],
) -> list[str]:
    """Map ColumnTransformer feature names (num__col, cat__col_val) back to original columns."""
    # Sort original features longest-first to avoid prefix collisions
    sorted_orig = sorted(original_features, key=len, reverse=True)
    mapped: list[str] = []
    for name in transformed_names:
        clean = name
        if "__" in clean:
            clean = clean.split("__", 1)[1]
        matched = clean
        for orig in sorted_orig:
            if clean == orig or clean.startswith(f"{orig}_"):
                matched = orig
                break
        mapped.append(matched)
    return mapped


def _extract_positive_shap_matrix(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across SHAP versions and binary classifiers to (n_samples, n_features)."""
    if hasattr(shap_values, "values"):
        vals = np.asarray(shap_values.values)
    else:
        vals = np.asarray(shap_values)

    if isinstance(shap_values, list):
        # Old SHAP returns [class0_array, class1_array]
        arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
        return arr

    if vals.ndim == 3:
        # (n_samples, n_features, 2) -> positive class index 1
        idx = 1 if vals.shape[2] > 1 else 0
        return vals[:, :, idx]

    if vals.ndim == 2:
        return vals

    if vals.ndim == 1:
        return vals.reshape(1, -1)

    raise ValueError(f"Unsupported SHAP output shape: {vals.shape}")


def _compute_shap_matrix(
    bundle: TrainedModelBundle,
    X_sample: pd.DataFrame,
) -> tuple[np.ndarray, list[str], float | None]:
    """Compute SHAP values on preprocessed features using the appropriate explainer."""
    import shap

    preprocessor = bundle.pipeline.named_steps["preprocessor"]
    classifier = bundle.pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_sample[bundle.feature_cols])
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    X_transformed = np.asarray(X_transformed, dtype=float)

    try:
        transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]
    except Exception:  # noqa: BLE001
        transformed_names = [f"f_{i}" for i in range(X_transformed.shape[1])]

    base_value: float | None = None
    if bundle.model_type in ("random_forest", "decision_tree", "gradient_boosting"):
        explainer = shap.TreeExplainer(classifier)
        raw_shap = explainer.shap_values(X_transformed)
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev_arr = np.asarray(ev).ravel()
            base_value = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
        elif ev is not None:
            base_value = float(ev)
    elif bundle.model_type == "logistic_regression":
        explainer = shap.LinearExplainer(classifier, X_transformed)
        raw_shap = explainer.shap_values(X_transformed)
        ev = getattr(explainer, "expected_value", None)
        if ev is not None:
            ev_arr = np.asarray(ev).ravel()
            base_value = float(ev_arr[0])
    else:
        explainer = shap.Explainer(classifier, X_transformed)
        raw_shap = explainer(X_transformed)

    matrix = _extract_positive_shap_matrix(raw_shap)
    return matrix, transformed_names, base_value


def _native_feature_importance(bundle: TrainedModelBundle) -> pd.DataFrame | None:
    """Extract model-native feature importances or absolute coefficients, aggregated to original features."""
    preprocessor = bundle.pipeline.named_steps["preprocessor"]
    classifier = bundle.pipeline.named_steps["classifier"]

    raw_imp: np.ndarray | None = None
    if hasattr(classifier, "feature_importances_"):
        raw_imp = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_, dtype=float)
        raw_imp = np.abs(coef[0] if coef.ndim > 1 else coef)

    if raw_imp is None:
        return None

    try:
        transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]
    except Exception:  # noqa: BLE001
        transformed_names = [f"f_{i}" for i in range(len(raw_imp))]

    mapped = _map_transformed_to_original(transformed_names, bundle.feature_cols)
    df = (
        pd.DataFrame({"feature": mapped, "importance": raw_imp})
        .groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return df


def compute_global_explanation(
    bundle: TrainedModelBundle,
    X_sample: pd.DataFrame,
    y_sample: pd.Series | None = None,
    max_samples: int = 200,
    force_method: str | None = None,
) -> GlobalExplanationResult:
    """Compute global feature importance with fallback chain: SHAP -> Permutation -> Native."""
    X_eval = X_sample[bundle.feature_cols].head(max_samples).copy()
    dataset_fp = compute_dataframe_fingerprint(X_eval)
    cache_key = f"{bundle.model_fingerprint}:{dataset_fp}"

    shap_error = ""
    if force_method in (None, "shap"):
        try:
            shap_matrix, transformed_names, _ = _compute_shap_matrix(bundle, X_eval)
            mapped_names = _map_transformed_to_original(transformed_names, bundle.feature_cols)
            shap_df = pd.DataFrame(shap_matrix, columns=mapped_names)
            # Sum SHAP contributions across one-hot columns belonging to the same original feature
            shap_agg = shap_df.T.groupby(level=0).sum().T
            mean_abs = shap_agg.abs().mean(axis=0).reset_index()
            mean_abs.columns = ["feature", "importance"]
            mean_abs = mean_abs.sort_values("importance", ascending=False).reset_index(drop=True)
            return GlobalExplanationResult(
                method_used="SHAP",
                importance_df=mean_abs,
                model_fingerprint=bundle.model_fingerprint,
                dataset_fingerprint=dataset_fp,
                cache_key=cache_key,
                shap_values_agg=shap_agg,
                X_sample_display=X_eval.reset_index(drop=True),
            )
        except Exception as exc:  # noqa: BLE001
            shap_error = f"SHAP unavailable ({exc})."

    # Fallback 2: Permutation importance (requires y_sample)
    perm_error = ""
    if y_sample is not None and force_method in (None, "permutation"):
        try:
            y_eval = y_sample.loc[X_eval.index]
            perm = permutation_importance(
                bundle.pipeline,
                X_eval,
                y_eval,
                n_repeats=5,
                random_state=RANDOM_STATE,
                scoring="f1",
            )
            perm_df = (
                pd.DataFrame(
                    {
                        "feature": bundle.feature_cols,
                        "importance": np.maximum(0.0, perm.importances_mean),
                    }
                )
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
            return GlobalExplanationResult(
                method_used="Permutation Importance (Fallback)",
                importance_df=perm_df,
                model_fingerprint=bundle.model_fingerprint,
                dataset_fingerprint=dataset_fp,
                cache_key=cache_key,
                fallback_reason=shap_error or "Fallback requested.",
            )
        except Exception as exc:  # noqa: BLE001
            perm_error = f"Permutation importance failed ({exc})."

    # Fallback 3: Model-native feature importance
    native_df = _native_feature_importance(bundle)
    if native_df is not None:
        return GlobalExplanationResult(
            method_used="Model-Native Importance (Fallback)",
            importance_df=native_df,
            model_fingerprint=bundle.model_fingerprint,
            dataset_fingerprint=dataset_fp,
            cache_key=cache_key,
            fallback_reason=" ".join(p for p in (shap_error, perm_error) if p),
        )

    raise RuntimeError(
        f"All explainability methods failed. {shap_error} {perm_error}".strip()
    )


def compute_local_explanation(
    bundle: TrainedModelBundle,
    record_df: pd.DataFrame,
) -> LocalExplanationResult:
    """Compute feature contributions for a single selected demonstration record."""
    single_row = record_df[bundle.feature_cols].iloc[[0]].copy()
    prob_arr = get_positive_probabilities(bundle.pipeline, single_row)
    pred_prob = round(float(prob_arr[0]), 4) if prob_arr is not None else None

    try:
        shap_matrix, transformed_names, base_value = _compute_shap_matrix(bundle, single_row)
        mapped_names = _map_transformed_to_original(transformed_names, bundle.feature_cols)
        contrib_series = (
            pd.Series(shap_matrix[0], index=mapped_names).groupby(level=0).sum()
        )
        contrib_df = pd.DataFrame(
            {
                "feature": contrib_series.index,
                "feature_value": [str(single_row.iloc[0][f]) for f in contrib_series.index],
                "contribution": contrib_series.values.round(4),
                "abs_contribution": np.abs(contrib_series.values).round(4),
            }
        ).sort_values("abs_contribution", ascending=False).reset_index(drop=True)

        return LocalExplanationResult(
            method_used="SHAP Local Explanation",
            contributions_df=contrib_df,
            predicted_probability=pred_prob,
            base_value=round(base_value, 4) if base_value is not None else None,
            model_fingerprint=bundle.model_fingerprint,
        )
    except Exception as exc:  # noqa: BLE001
        native_df = _native_feature_importance(bundle)
        if native_df is None:
            raise RuntimeError(f"Local explanation failed: {exc}") from exc
        fallback_df = native_df.rename(columns={"importance": "abs_contribution"}).copy()
        fallback_df["feature_value"] = [
            str(single_row.iloc[0][f]) for f in fallback_df["feature"]
        ]
        fallback_df["contribution"] = fallback_df["abs_contribution"]
        return LocalExplanationResult(
            method_used="Model-Native Importance (Local Fallback)",
            contributions_df=fallback_df[
                ["feature", "feature_value", "contribution", "abs_contribution"]
            ],
            predicted_probability=pred_prob,
            base_value=None,
            model_fingerprint=bundle.model_fingerprint,
            fallback_reason=f"SHAP local explanation unavailable ({exc}).",
        )
