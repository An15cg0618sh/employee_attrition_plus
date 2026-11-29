"""Leakage-free preprocessing pipelines and train/test splitting utilities."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DEFAULT_TEST_SIZE, RANDOM_STATE
from src.schema_validation import validate_binary_target


def build_preprocessor(
    numerical_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer with imputation, scaling, and encoding."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numerical_cols:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), list(numerical_cols)))

    if categorical_cols:
        cat_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, list(categorical_cols)))

    if not transformers:
        raise ValueError("At least one numerical or categorical feature column is required.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_features_and_target(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series, dict[Any, int]]:
    """Extract features and binary-encoded target, dropping rows with missing target."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    missing_features = [c for c in feature_cols if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns: {', '.join(missing_features)}")

    validation = validate_binary_target(df[target_col], target_col)
    if not validation.is_valid:
        raise ValueError(validation.error_message)

    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df[list(feature_cols)].copy()
    y = clean_df[target_col].map(validation.mapping).astype(int)

    return X, y, validation.mapping


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = RANDOM_STATE,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform reproducible train/test split with safe stratification fallback."""
    if len(X) < 4:
        raise ValueError("Dataset must contain at least 4 labeled rows to split train/test.")

    use_stratify = None
    if stratify:
        class_counts = y.value_counts()
        if len(class_counts) >= 2 and int(class_counts.min()) >= 2:
            use_stratify = y

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=use_stratify,
    )
