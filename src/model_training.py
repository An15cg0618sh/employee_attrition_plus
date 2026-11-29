"""Leakage-free baseline and custom model training pipelines."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import DEFAULT_CV_FOLDS, DEFAULT_TEST_SIZE, RANDOM_STATE
from src.data_ingestion import compute_dataframe_fingerprint
from src.data_preprocessing import (
    build_preprocessor,
    prepare_features_and_target,
    split_train_test,
)
from src.model_evaluation import EvaluationMetrics, evaluate_classifier
from src.schema_validation import infer_column_types


@dataclass
class TrainedModelBundle:
    """Self-contained trained model pipeline with metadata and evaluation results."""

    model_id: str
    model_name: str
    model_type: str
    version_tag: str
    pipeline: Pipeline
    feature_cols: list[str]
    numerical_cols: list[str]
    categorical_cols: list[str]
    target_col: str
    target_mapping: dict[Any, int]
    train_size: int
    test_size: int
    random_state: int
    dataset_fingerprint: str
    model_fingerprint: str
    metrics: EvaluationMetrics
    cv_metrics: dict[str, float] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    is_custom_session: bool = False
    is_optimized: bool = False
    best_params: dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return JSON-serializable metadata (no pickled model bytes)."""
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "version_tag": self.version_tag,
            "feature_cols": list(self.feature_cols),
            "numerical_cols": list(self.numerical_cols),
            "categorical_cols": list(self.categorical_cols),
            "target_col": self.target_col,
            "target_mapping": {str(k): int(v) for k, v in self.target_mapping.items()},
            "train_size": self.train_size,
            "test_size": self.test_size,
            "random_state": self.random_state,
            "dataset_fingerprint": self.dataset_fingerprint,
            "model_fingerprint": self.model_fingerprint,
            "metrics": self.metrics.to_dict(),
            "cv_metrics": dict(self.cv_metrics),
            "created_at": self.created_at,
            "is_custom_session": self.is_custom_session,
            "is_optimized": self.is_optimized,
            "best_params": {str(k): str(v) for k, v in self.best_params.items()},
        }


SUPPORTED_MODEL_TYPES: dict[str, str] = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "gradient_boosting": "Gradient Boosting",
}


def create_estimator(
    model_type: str,
    random_state: int = RANDOM_STATE,
    use_class_weight: bool = True,
) -> Any:
    """Instantiate a supported Scikit-learn classifier."""
    cw = "balanced" if use_class_weight else None
    if model_type == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=cw,
            random_state=random_state,
        )
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=random_state,
            n_jobs=-1,
        )
    if model_type == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            class_weight=cw,
            random_state=random_state,
        )
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            random_state=random_state,
        )
    raise ValueError(
        f"Unsupported model_type '{model_type}'. "
        f"Choose from: {', '.join(SUPPORTED_MODEL_TYPES.keys())}"
    )


def compute_model_fingerprint(
    model_type: str,
    feature_cols: list[str],
    dataset_fingerprint: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic fingerprint for a trained model configuration."""
    payload = (
        f"type={model_type}|features={','.join(feature_cols)}|"
        f"data={dataset_fingerprint}|params={sorted((params or {}).items())}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _run_training_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    random_state: int,
) -> dict[str, float]:
    """Run leakage-free stratified cross-validation strictly on the training split."""
    min_class_count = int(y_train.value_counts().min())
    effective_folds = min(cv_folds, min_class_count)
    if effective_folds < 2:
        return {}

    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    scoring = {"f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"}
    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise",
    )
    return {
        "cv_f1_mean": round(float(results["test_f1"].mean()), 4),
        "cv_roc_auc_mean": round(float(results["test_roc_auc"].mean()), 4),
        "cv_accuracy_mean": round(float(results["test_accuracy"].mean()), 4),
        "cv_folds": float(effective_folds),
    }


def train_model_pipeline(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_type: str = "random_forest",
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    use_class_weight: bool = True,
    version_tag: str = "baseline-v1",
    is_custom_session: bool = False,
) -> tuple[TrainedModelBundle, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train a leakage-free classification pipeline and evaluate on held-out test data."""
    X, y, target_mapping = prepare_features_and_target(df, feature_cols, target_col)
    dataset_fp = compute_dataframe_fingerprint(df)

    num_cols, cat_cols, _ = infer_column_types(X)
    scale_numeric = model_type == "logistic_regression"

    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=test_size, random_state=random_state, stratify=True
    )

    preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=scale_numeric)
    estimator = create_estimator(
        model_type, random_state=random_state, use_class_weight=use_class_weight
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])

    cv_metrics = _run_training_cv(pipeline, X_train, y_train, cv_folds, random_state)
    pipeline.fit(X_train, y_train)
    test_metrics = evaluate_classifier(pipeline, X_test, y_test)

    model_fp = compute_model_fingerprint(model_type, feature_cols, dataset_fp)
    bundle = TrainedModelBundle(
        model_id=f"{model_type}_{model_fp[:8]}",
        model_name=SUPPORTED_MODEL_TYPES.get(model_type, model_type),
        model_type=model_type,
        version_tag=version_tag,
        pipeline=pipeline,
        feature_cols=list(feature_cols),
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        target_col=target_col,
        target_mapping=target_mapping,
        train_size=int(len(X_train)),
        test_size=int(len(X_test)),
        random_state=random_state,
        dataset_fingerprint=dataset_fp,
        model_fingerprint=model_fp,
        metrics=test_metrics,
        cv_metrics=cv_metrics,
        is_custom_session=is_custom_session,
        is_optimized=False,
    )
    return bundle, X_train, X_test, y_train, y_test
