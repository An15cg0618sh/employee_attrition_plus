"""Tests for data ingestion and schema validation."""

from __future__ import annotations

import pandas as pd

from src.config import ORIGINAL_FEATURE_COLS, ORIGINAL_NUMERICAL_COLS, ORIGINAL_TARGET_COL
from src.data_ingestion import load_csv_bytes, load_original_dataset
from src.schema_validation import validate_dataset_schema


def test_load_original_dataset_success() -> None:
    res = load_original_dataset()
    assert res.success
    assert res.df is not None
    assert res.row_count == 11582
    assert res.col_count == 10
    assert ORIGINAL_TARGET_COL in res.df.columns


def test_empty_csv_rejected() -> None:
    res = load_csv_bytes(b"", source_name="empty.csv")
    assert not res.success
    assert any("empty" in e.lower() for e in res.errors)


def test_headers_only_csv_rejected() -> None:
    res = load_csv_bytes(b"a,b,c\n", source_name="headers_only.csv")
    assert not res.success
    assert any("0 data rows" in e.lower() for e in res.errors)


def test_duplicate_columns_detected() -> None:
    res = load_csv_bytes(b"a,b,a\n1,2,3\n4,5,6\n", source_name="dup.csv")
    assert res.success
    assert "a" in res.duplicate_columns
    schema = validate_dataset_schema(res.df, duplicate_columns=res.duplicate_columns)
    assert not schema.is_valid_tabular
    assert not schema.can_explore


def test_unlabeled_custom_csv_workflow_eligibility() -> None:
    df = pd.DataFrame(
        {
            "satisfaction_level": [0.5, 0.8],
            "last_evaluation": [0.6, 0.7],
            "number_project": [3, 4],
            "average_montly_hours": [160, 200],
            "time_spend_company": [3, 4],
            "Work_accident": [0, 1],
            "promotion_last_5years": [0, 0],
            "department": ["sales", "IT"],
            "salary": ["low", "medium"],
        }
    )
    schema = validate_dataset_schema(
        df,
        target_col=None,
        required_features=ORIGINAL_FEATURE_COLS,
        expected_numerical=ORIGINAL_NUMERICAL_COLS,
    )
    assert schema.can_explore
    assert schema.can_predict
    assert schema.can_monitor
    assert not schema.can_train
    assert not schema.is_labeled


def test_schema_mismatch_missing_columns() -> None:
    df = pd.DataFrame({"satisfaction_level": [0.5, 0.8], "department": ["sales", "IT"]})
    schema = validate_dataset_schema(
        df,
        target_col=None,
        required_features=ORIGINAL_FEATURE_COLS,
        expected_numerical=ORIGINAL_NUMERICAL_COLS,
    )
    assert schema.can_explore
    assert not schema.can_predict
    assert not schema.is_compatible_with_model
    assert len(schema.missing_required_features) > 0


def test_invalid_single_class_target() -> None:
    df = pd.DataFrame({"x": [1, 2, 3], "quit": [0, 0, 0]})
    schema = validate_dataset_schema(df, target_col="quit")
    assert schema.is_labeled
    assert schema.target_validation is not None
    assert not schema.target_validation.is_valid
    assert not schema.can_train


def test_duplicate_records_counted() -> None:
    df = pd.DataFrame({"x": [1, 1, 2], "y": ["a", "a", "b"]})
    schema = validate_dataset_schema(df)
    assert schema.duplicate_row_count == 1
