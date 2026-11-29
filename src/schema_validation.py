"""Schema validation, column typing, and workflow eligibility checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.config import EXACT_IDENTIFIER_NAMES, IDENTIFIER_COLUMN_PATTERNS


@dataclass
class BinaryTargetValidation:
    """Validation result for a binary classification target column."""

    is_valid: bool
    target_column: str
    unique_values: list[Any] = field(default_factory=list)
    mapping: dict[Any, int] = field(default_factory=dict)
    missing_count: int = 0
    error_message: str = ""


@dataclass
class SchemaValidationReport:
    """Comprehensive schema and workflow eligibility report for a DataFrame."""

    is_valid_tabular: bool
    row_count: int
    col_count: int
    duplicate_columns: list[str] = field(default_factory=list)
    duplicate_row_count: int = 0
    missing_value_counts: dict[str, int] = field(default_factory=dict)
    numerical_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    identifier_columns_detected: list[str] = field(default_factory=list)
    incompatible_dtypes: dict[str, str] = field(default_factory=dict)
    is_labeled: bool = False
    target_column: str | None = None
    target_validation: BinaryTargetValidation | None = None
    missing_required_features: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    is_compatible_with_model: bool = False
    can_explore: bool = False
    can_predict: bool = False
    can_train: bool = False
    can_monitor: bool = False
    actionable_messages: list[str] = field(default_factory=list)


def is_identifier_column(col_name: str) -> bool:
    """Return True if column name resembles a personal or employee identifier."""
    normalized = str(col_name).strip().lower()
    if normalized in EXACT_IDENTIFIER_NAMES:
        return True
    return any(pattern in normalized for pattern in IDENTIFIER_COLUMN_PATTERNS)


def infer_column_types(
    df: pd.DataFrame,
    exclude_cols: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Classify DataFrame columns into numerical, categorical, and identifier lists."""
    excluded = set(exclude_cols or [])
    numerical: list[str] = []
    categorical: list[str] = []
    identifiers: list[str] = []

    for col in df.columns:
        if is_identifier_column(col):
            identifiers.append(col)
            if col in excluded:
                continue
        if col in excluded:
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            categorical.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numerical.append(col)
        else:
            categorical.append(col)

    return numerical, categorical, identifiers


def validate_binary_target(series: pd.Series, target_col: str) -> BinaryTargetValidation:
    """Validate that a target column represents a binary classification label."""
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    unique_vals = list(pd.unique(non_null))

    if len(unique_vals) == 0:
        return BinaryTargetValidation(
            is_valid=False,
            target_column=target_col,
            missing_count=missing_count,
            error_message=f"Target column '{target_col}' contains only missing values.",
        )

    if len(unique_vals) == 1:
        return BinaryTargetValidation(
            is_valid=False,
            target_column=target_col,
            unique_values=unique_vals,
            missing_count=missing_count,
            error_message=(
                f"Target column '{target_col}' has only 1 unique class ({unique_vals[0]!r}). "
                "Binary classification requires exactly 2 distinct classes."
            ),
        )

    if len(unique_vals) > 2:
        return BinaryTargetValidation(
            is_valid=False,
            target_column=target_col,
            unique_values=unique_vals[:10],
            missing_count=missing_count,
            error_message=(
                f"Target column '{target_col}' has {len(unique_vals)} unique values. "
                "Binary attrition classification requires exactly 2 distinct classes."
            ),
        )

    # Normalize common binary representations deterministically
    normalized_str = {str(v).strip().lower(): v for v in unique_vals}
    mapping: dict[Any, int] = {}

    if set(unique_vals) == {0, 1} or set(unique_vals) == {0.0, 1.0}:
        for v in unique_vals:
            mapping[v] = int(v)
    elif set(normalized_str.keys()) == {"yes", "no"}:
        mapping[normalized_str["no"]] = 0
        mapping[normalized_str["yes"]] = 1
    elif set(normalized_str.keys()) == {"true", "false"}:
        mapping[normalized_str["false"]] = 0
        mapping[normalized_str["true"]] = 1
    elif set(normalized_str.keys()) == {"stayed", "left"}:
        mapping[normalized_str["stayed"]] = 0
        mapping[normalized_str["left"]] = 1
    else:
        sorted_vals = sorted(unique_vals, key=lambda x: str(x))
        mapping[sorted_vals[0]] = 0
        mapping[sorted_vals[1]] = 1

    return BinaryTargetValidation(
        is_valid=True,
        target_column=target_col,
        unique_values=unique_vals,
        mapping=mapping,
        missing_count=missing_count,
    )


def validate_dataset_schema(
    df: pd.DataFrame | None,
    target_col: str | None = None,
    required_features: list[str] | None = None,
    expected_numerical: list[str] | None = None,
    duplicate_columns: list[str] | None = None,
) -> SchemaValidationReport:
    """Validate a DataFrame for EDA, prediction, training, and monitoring workflows."""
    if df is None or df.empty or df.shape[1] == 0:
        return SchemaValidationReport(
            is_valid_tabular=False,
            row_count=0,
            col_count=0,
            actionable_messages=["Dataset is empty or unreadable. Upload a valid non-empty CSV."],
        )

    dup_cols = list(duplicate_columns or [])
    dup_rows = int(df.duplicated().sum())
    missing_counts = {
        str(col): int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
    }

    exclude = [target_col] if (target_col and target_col in df.columns) else []
    num_cols, cat_cols, id_cols = infer_column_types(df, exclude_cols=exclude)

    messages: list[str] = []
    if dup_cols:
        messages.append(f"Duplicate column names detected: {', '.join(dup_cols)}.")
    if id_cols:
        messages.append(
            f"Identifier-like columns detected ({', '.join(id_cols)}). "
            "They are excluded from aggregate analytics and monitoring exports for privacy."
        )

    # Target validation
    is_labeled = bool(target_col and target_col in df.columns)
    target_val: BinaryTargetValidation | None = None
    if target_col and target_col not in df.columns:
        messages.append(
            f"Selected target column '{target_col}' is not present in this dataset. "
            "Treating dataset as unlabeled for exploration, prediction, or drift monitoring."
        )
    elif is_labeled and target_col is not None:
        target_val = validate_binary_target(df[target_col], target_col)
        if not target_val.is_valid:
            messages.append(target_val.error_message)
        elif target_val.missing_count > 0:
            messages.append(
                f"Target column '{target_col}' has {target_val.missing_count} missing values "
                "(those rows will be excluded during supervised training/evaluation)."
            )

    # Model schema compatibility
    missing_req: list[str] = []
    unexpected: list[str] = []
    incompatible_dtypes: dict[str, str] = {}
    is_model_compat = False

    if required_features is not None:
        req_set = set(required_features)
        col_set = set(df.columns)
        missing_req = [c for c in required_features if c not in col_set]
        allowed_set = req_set | ({target_col} if target_col else set())
        unexpected = [c for c in df.columns if c not in allowed_set]

        if expected_numerical:
            for col in expected_numerical:
                if col in df.columns:
                    coerced = pd.to_numeric(df[col], errors="coerce")
                    non_null_orig = int(df[col].notna().sum())
                    non_null_coerced = int(coerced.notna().sum())
                    if non_null_orig > 0 and non_null_coerced < non_null_orig:
                        bad_count = non_null_orig - non_null_coerced
                        incompatible_dtypes[col] = (
                            f"Expected numeric values in '{col}', found {bad_count} invalid non-numeric value(s)."
                        )

        is_model_compat = len(missing_req) == 0 and len(incompatible_dtypes) == 0 and len(dup_cols) == 0
        if missing_req:
            messages.append(
                f"Incompatible with selected model: missing required feature(s): {', '.join(missing_req)}."
            )
        if incompatible_dtypes:
            messages.extend(incompatible_dtypes.values())
        if unexpected:
            messages.append(
                f"Extra columns not used by the saved model will be ignored during prediction: "
                f"{', '.join(unexpected)}."
            )

    can_explore = len(dup_cols) == 0
    can_predict = is_model_compat
    can_train = bool(
        len(dup_cols) == 0
        and is_labeled
        and target_val is not None
        and target_val.is_valid
        and (len(num_cols) + len(cat_cols)) >= 1
    )
    can_monitor = len(dup_cols) == 0 and (required_features is None or is_model_compat)

    return SchemaValidationReport(
        is_valid_tabular=len(dup_cols) == 0,
        row_count=int(df.shape[0]),
        col_count=int(df.shape[1]),
        duplicate_columns=dup_cols,
        duplicate_row_count=dup_rows,
        missing_value_counts=missing_counts,
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
        identifier_columns_detected=id_cols,
        incompatible_dtypes=incompatible_dtypes,
        is_labeled=is_labeled,
        target_column=target_col if is_labeled else None,
        target_validation=target_val,
        missing_required_features=missing_req,
        unexpected_columns=unexpected,
        is_compatible_with_model=is_model_compat,
        can_explore=can_explore,
        can_predict=can_predict,
        can_train=can_train,
        can_monitor=can_monitor,
        actionable_messages=messages,
    )
