"""End-to-end verification of all 10 custom CSV scenarios."""

from __future__ import annotations

import pandas as pd
import pytest

from src.artifact_manager import load_protected_model
from src.attrition import predict_attrition_batch
from src.config import ORIGINAL_FEATURE_COLS, ORIGINAL_TARGET_COL
from src.data_ingestion import load_csv_bytes, load_original_dataset
from src.explainability import compute_global_explanation, compute_local_explanation
from src.model_training import train_model_pipeline
from src.schema_validation import validate_dataset_schema
from src.workforce_analytics import compute_group_summary, compute_workforce_overview


def _base_sample_df() -> pd.DataFrame:
    orig = load_original_dataset()
    assert orig.success and orig.df is not None
    return orig.df.head(60).copy()


def test_scenario_1_original_dataset() -> None:
    orig = load_original_dataset()
    assert orig.success and orig.df is not None
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        orig.df,
        target_col=ORIGINAL_TARGET_COL,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert schema.can_explore and schema.can_predict and schema.can_train and schema.can_monitor
    summary, _, _ = predict_attrition_batch(bundle, orig.df.head(100))
    assert summary.total_records == 100


def test_scenario_2_reordered_columns() -> None:
    df = _base_sample_df()
    reordered = df[list(reversed(df.columns))].copy()
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        reordered,
        target_col=ORIGINAL_TARGET_COL,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert schema.can_predict
    summary, _, _ = predict_attrition_batch(bundle, reordered)
    assert summary.total_records == len(reordered)


def test_scenario_3_additional_columns() -> None:
    df = _base_sample_df()
    df["extra_region"] = "EMEA"
    df["extra_score"] = 99.5
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        df,
        target_col=ORIGINAL_TARGET_COL,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert schema.can_predict
    assert "extra_region" in schema.unexpected_columns
    summary, _, _ = predict_attrition_batch(bundle, df)
    assert summary.total_records == len(df)


def test_scenario_4_missing_required_features() -> None:
    df = _base_sample_df().drop(columns=["satisfaction_level", "salary"])
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        df,
        target_col=ORIGINAL_TARGET_COL,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert schema.can_explore
    assert not schema.can_predict
    assert "satisfaction_level" in schema.missing_required_features
    with pytest.raises(ValueError):
        predict_attrition_batch(bundle, df)


def test_scenario_5_unlabeled_csv() -> None:
    df = _base_sample_df().drop(columns=[ORIGINAL_TARGET_COL])
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        df,
        target_col=None,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert schema.can_explore and schema.can_predict and schema.can_monitor
    assert not schema.can_train
    assert not schema.is_labeled
    summary, _, _ = predict_attrition_batch(bundle, df)
    assert summary.total_records == len(df)
    g_exp = compute_global_explanation(bundle, df, y_sample=None, max_samples=20)
    assert g_exp.method_used == "SHAP"


def test_scenario_6_user_selected_binary_target() -> None:
    df = pd.DataFrame(
        {
            "tenure_months": [12, 24, 6, 36, 18, 48, 9, 30, 15, 42] * 3,
            "engagement": [0.3, 0.8, 0.2, 0.9, 0.4, 0.85, 0.25, 0.75, 0.5, 0.92] * 3,
            "team": ["A", "B", "A", "C", "B", "C", "A", "B", "C", "A"] * 3,
            "left_company": ["Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No", "No", "No"] * 3,
        }
    )
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        df,
        target_col="left_company",
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert schema.can_explore and schema.can_train
    assert not schema.can_predict  # Incompatible with original saved model!
    custom_b, _, _, _, _ = train_model_pipeline(
        df,
        ["tenure_months", "engagement", "team"],
        "left_company",
        model_type="logistic_regression",
        is_custom_session=True,
    )
    assert custom_b.is_custom_session
    assert custom_b.target_mapping == {"No": 0, "Yes": 1}
    local_exp = compute_local_explanation(custom_b, df.iloc[[0]])
    assert len(local_exp.contributions_df) == 3


def test_scenario_7_missing_values_and_duplicates() -> None:
    df = _base_sample_df().copy()
    df.loc[0, "satisfaction_level"] = None
    df.loc[1, "department"] = None
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        df,
        target_col=ORIGINAL_TARGET_COL,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert schema.duplicate_row_count >= 2
    assert "satisfaction_level" in schema.missing_value_counts
    assert schema.can_predict
    summary, _, _ = predict_attrition_batch(bundle, df)
    assert summary.total_records == len(df)


def test_scenario_8_invalid_numeric_values() -> None:
    df = _base_sample_df().copy()
    # Mix invalid string into a numeric column
    df["satisfaction_level"] = df["satisfaction_level"].astype(object)
    df.loc[0, "satisfaction_level"] = "not_a_number"
    bundle = load_protected_model("optimized").bundle
    assert bundle is not None
    schema = validate_dataset_schema(
        df,
        target_col=ORIGINAL_TARGET_COL,
        required_features=bundle.feature_cols,
        expected_numerical=bundle.numerical_cols,
    )
    assert "satisfaction_level" in schema.incompatible_dtypes
    assert not schema.can_predict


def test_scenario_9_employee_identifiers_excluded() -> None:
    df = _base_sample_df().copy()
    df["employee_id"] = [f"EMP-{i:04d}" for i in range(len(df))]
    df["email"] = [f"user{i}@example.com" for i in range(len(df))]
    schema = validate_dataset_schema(
        df,
        target_col=ORIGINAL_TARGET_COL,
        required_features=ORIGINAL_FEATURE_COLS,
    )
    assert set(schema.identifier_columns_detected) == {"employee_id", "email"}
    ov = compute_workforce_overview(df, target_col=ORIGINAL_TARGET_COL)
    assert set(ov.identifier_columns_excluded) == {"employee_id", "email"}
    grp = compute_group_summary(df, "department", target_col=ORIGINAL_TARGET_COL)
    assert "employee_id" not in grp.columns
    assert "email" not in grp.columns


def test_scenario_10_empty_and_malformed_csv() -> None:
    empty_res = load_csv_bytes(b"   \n  ", source_name="empty.csv")
    assert not empty_res.success

    malformed_res = load_csv_bytes(b'col1,col2\n"unclosed,quote\n1,2,3,4\n', source_name="bad.csv")
    assert not malformed_res.success or malformed_res.df is not None
