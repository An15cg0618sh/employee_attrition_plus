"""Aggregate-only responsible workforce analytics module."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import RESPONSIBLE_AI_NOTICE
from src.schema_validation import is_identifier_column, validate_binary_target


@dataclass
class WorkforceOverview:
    """Aggregate workforce summary statistics (no individual-level records)."""

    total_records: int
    attrition_rate: float | None
    attrition_count: int | None
    retained_count: int | None
    identifier_columns_excluded: list[str] = field(default_factory=list)
    notice: str = RESPONSIBLE_AI_NOTICE


def strip_identifier_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Remove identifier-like columns before running aggregate analytics."""
    id_cols = [c for c in df.columns if is_identifier_column(c)]
    clean_df = df.drop(columns=id_cols) if id_cols else df.copy()
    return clean_df, id_cols


def _normalized_binary_target(df: pd.DataFrame, target_col: str | None) -> pd.Series | None:
    if not target_col or target_col not in df.columns:
        return None
    val = validate_binary_target(df[target_col], target_col)
    if not val.is_valid:
        return None
    return df[target_col].map(val.mapping)


def compute_workforce_overview(
    df: pd.DataFrame,
    target_col: str | None = None,
) -> WorkforceOverview:
    """Compute aggregate headcount and attrition overview."""
    clean_df, id_cols = strip_identifier_columns(df)
    total = int(len(clean_df))
    y_norm = _normalized_binary_target(clean_df, target_col)

    if y_norm is not None:
        valid_y = y_norm.dropna()
        attr_count = int((valid_y == 1).sum())
        ret_count = int((valid_y == 0).sum())
        rate = round(float(attr_count / len(valid_y)), 4) if len(valid_y) > 0 else None
    else:
        attr_count = None
        ret_count = None
        rate = None

    return WorkforceOverview(
        total_records=total,
        attrition_rate=rate,
        attrition_count=attr_count,
        retained_count=ret_count,
        identifier_columns_excluded=id_cols,
    )


def compute_group_summary(
    df: pd.DataFrame,
    group_col: str,
    target_col: str | None = None,
    numeric_cols: list[str] | None = None,
    min_group_size: int = 5,
) -> pd.DataFrame:
    """Compute aggregate group-level statistics with small-group rate suppression."""
    clean_df, _ = strip_identifier_columns(df)
    if group_col not in clean_df.columns or clean_df.empty:
        return pd.DataFrame()

    work_df = clean_df.copy()
    work_df[group_col] = work_df[group_col].fillna("Missing").astype(str)

    y_norm = _normalized_binary_target(work_df, target_col)
    if y_norm is not None:
        work_df["_target_bin"] = y_norm

    grouped = work_df.groupby(group_col, dropna=False)
    summary = pd.DataFrame({"headcount": grouped.size()}).reset_index()
    summary["share_pct"] = (summary["headcount"] / len(work_df) * 100.0).round(2)
    summary["small_group_suppressed"] = summary["headcount"] < min_group_size

    if "_target_bin" in work_df.columns:
        attr_stats = grouped["_target_bin"].agg(["sum", "mean"]).reset_index()
        attr_stats.columns = [group_col, "attrition_count", "attrition_rate"]
        attr_stats["attrition_count"] = attr_stats["attrition_count"].fillna(0).astype(object)
        attr_stats["attrition_rate_pct"] = (attr_stats["attrition_rate"] * 100.0).round(2).astype(object)
        summary = summary.merge(
            attr_stats[[group_col, "attrition_count", "attrition_rate_pct"]],
            on=group_col,
            how="left",
        )
        mask = summary["small_group_suppressed"]
        summary.loc[mask, ["attrition_count", "attrition_rate_pct"]] = None

    if numeric_cols:
        for col in numeric_cols[:4]:
            if col in work_df.columns and col != target_col and pd.api.types.is_numeric_dtype(work_df[col]):
                means = grouped[col].mean().round(3).reset_index()
                means.columns = [group_col, f"mean_{col}"]
                summary = summary.merge(means, on=group_col, how="left")

    return summary.sort_values("headcount", ascending=False).reset_index(drop=True)


def compute_numerical_comparison(
    df: pd.DataFrame,
    num_col: str,
    target_col: str | None = None,
) -> pd.DataFrame:
    """Compute aggregate numerical summary overall and grouped by target if available."""
    clean_df, _ = strip_identifier_columns(df)
    if num_col not in clean_df.columns or not pd.api.types.is_numeric_dtype(clean_df[num_col]):
        return pd.DataFrame()

    y_norm = _normalized_binary_target(clean_df, target_col)
    if y_norm is None:
        stats = clean_df[num_col].describe().to_frame().T
        stats.insert(0, "group", "All")
        return stats.reset_index(drop=True)

    work_df = pd.DataFrame({"value": clean_df[num_col], "target": y_norm}).dropna(subset=["target"])
    work_df["group"] = work_df["target"].map({0: "Retained (0)", 1: "Attrited (1)"})
    grouped = work_df.groupby("group")["value"].agg(["count", "mean", "median", "std", "min", "max"])
    return grouped.round(4).reset_index()
