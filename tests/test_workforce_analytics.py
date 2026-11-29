"""Tests for aggregate-only responsible workforce analytics."""

from __future__ import annotations

import pandas as pd

from src.workforce_analytics import (
    compute_group_summary,
    compute_numerical_comparison,
    compute_workforce_overview,
)


def test_identifier_columns_stripped_from_analytics() -> None:
    df = pd.DataFrame(
        {
            "employee_id": ["E001", "E002", "E003", "E004"],
            "email": ["a@x.com", "b@x.com", "c@x.com", "d@x.com"],
            "department": ["sales", "sales", "IT", "IT"],
            "satisfaction_level": [0.4, 0.8, 0.6, 0.9],
            "quit": [1, 0, 0, 0],
        }
    )
    ov = compute_workforce_overview(df, target_col="quit")
    assert ov.total_records == 4
    assert ov.attrition_count == 1
    assert set(ov.identifier_columns_excluded) == {"employee_id", "email"}

    grp = compute_group_summary(df, "department", target_col="quit", numeric_cols=["satisfaction_level"])
    assert "employee_id" not in grp.columns
    assert "email" not in grp.columns
    assert len(grp) == 2

    num_comp = compute_numerical_comparison(df, "satisfaction_level", target_col="quit")
    assert len(num_comp) == 2


def test_small_group_suppression_masks_rates() -> None:
    df = pd.DataFrame(
        {
            "department": ["sales"] * 6 + ["tiny_team"] * 2,
            "quit": [1, 0, 0, 0, 1, 0, 1, 0],
        }
    )
    grp = compute_group_summary(df, "department", target_col="quit", min_group_size=5)
    sales_row = grp[grp["department"] == "sales"].iloc[0]
    tiny_row = grp[grp["department"] == "tiny_team"].iloc[0]
    assert bool(sales_row["small_group_suppressed"]) is False
    assert sales_row["attrition_count"] == 2
    assert bool(tiny_row["small_group_suppressed"]) is True
    assert pd.isna(tiny_row["attrition_count"])
    assert pd.isna(tiny_row["attrition_rate_pct"])
