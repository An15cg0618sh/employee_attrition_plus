"""Bounded, leakage-free hyperparameter optimization."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data_preprocessing import build_preprocessor
from src.model_evaluation import evaluate_classifier
from src.model_training import (
    SUPPORTED_MODEL_TYPES,
    TrainedModelBundle,
    compute_model_fingerprint,
    create_estimator,
)


def _get_param_space(model_type: str) -> dict[str, list[Any]]:
    """Return bounded hyperparameter search spaces."""
    if model_type == "random_forest":
        return {
            "classifier__n_estimators": [100, 150, 250],
            "classifier__max_depth": [6, 10, 14, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        }
    if model_type == "logistic_regression":
        return {
            "classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
        }
    if model_type == "decision_tree":
        return {
            "classifier__max_depth": [4, 6, 8, 12, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 3, 5, 10],
        }
    if model_type == "gradient_boosting":
        return {
            "classifier__n_estimators": [80, 120, 180],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
            "classifier__max_depth": [3, 4, 5],
        }
    raise ValueError(f"Optimization not configured for model_type '{model_type}'.")


def optimize_model_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: list[str],
    numerical_cols: list[str],
    categorical_cols: list[str],
    target_col: str,
    target_mapping: dict[Any, int],
    dataset_fingerprint: str,
    model_type: str = "random_forest",
    n_iter: int = 8,
    cv_folds: int = 3,
    random_state: int = RANDOM_STATE,
    version_tag: str = "optimized-v1",
    is_custom_session: bool = False,
) -> tuple[TrainedModelBundle, dict[str, Any]]:
    """Run bounded RandomizedSearchCV strictly on training data, then evaluate on X_test."""
    min_class_count = int(y_train.value_counts().min())
    effective_folds = max(2, min(cv_folds, min_class_count))
    if min_class_count < 2:
        raise ValueError("Cannot run cross-validated optimization with fewer than 2 samples in minority class.")

    scale_numeric = model_type == "logistic_regression"
    preprocessor = build_preprocessor(
        numerical_cols, categorical_cols, scale_numeric=scale_numeric
    )
    estimator = create_estimator(model_type, random_state=random_state, use_class_weight=True)
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])

    param_space = _get_param_space(model_type)
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_space,
        n_iter=max(1, min(int(n_iter), 20)),
        scoring="f1",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    best_pipeline = search.best_estimator_
    test_metrics = evaluate_classifier(best_pipeline, X_test, y_test)
    model_fp = compute_model_fingerprint(
        model_type, feature_cols, dataset_fingerprint, params=search.best_params_
    )

    bundle = TrainedModelBundle(
        model_id=f"{model_type}_opt_{model_fp[:8]}",
        model_name=f"{SUPPORTED_MODEL_TYPES.get(model_type, model_type)} (Optimized)",
        model_type=model_type,
        version_tag=version_tag,
        pipeline=best_pipeline,
        feature_cols=list(feature_cols),
        numerical_cols=list(numerical_cols),
        categorical_cols=list(categorical_cols),
        target_col=target_col,
        target_mapping=dict(target_mapping),
        train_size=int(len(X_train)),
        test_size=int(len(X_test)),
        random_state=random_state,
        dataset_fingerprint=dataset_fingerprint,
        model_fingerprint=model_fp,
        metrics=test_metrics,
        cv_metrics={
            "cv_f1_mean": round(float(search.best_score_), 4),
            "cv_folds": float(effective_folds),
        },
        is_custom_session=is_custom_session,
        is_optimized=True,
        best_params=dict(search.best_params_),
    )

    search_summary = {
        "best_cv_f1": round(float(search.best_score_), 4),
        "best_params": dict(search.best_params_),
        "n_iter": search.n_iter,
        "cv_folds": effective_folds,
    }
    return bundle, search_summary
