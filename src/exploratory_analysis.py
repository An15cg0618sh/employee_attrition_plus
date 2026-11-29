"""Exploratory data analysis helpers for arbitrary valid tabular datasets."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class DatasetSummary:
    """High-level summary of an uploaded or default tabular dataset."""

    row_count: int
    col_count: int
    duplicate_rows: int
    total_missing_cells: int
    missing_pct: float
    memory_mb: float
    missing_by_column: pd.DataFrame = field(default_factory=pd.DataFrame)
    numeric_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    categorical_summary: pd.DataFrame = field(default_factory=pd.DataFrame)


def compute_dataset_summary(
    df: pd.DataFrame,
    numerical_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> DatasetSummary:
    """Compute structural, missingness, and summary statistics for a DataFrame."""
    if df.empty:
        return DatasetSummary(
            row_count=0,
            col_count=int(df.shape[1]),
            duplicate_rows=0,
            total_missing_cells=0,
            missing_pct=0.0,
            memory_mb=0.0,
        )

    row_count, col_count = df.shape
    total_cells = row_count * col_count
    missing_series = df.isna().sum()
    total_missing = int(missing_series.sum())
    missing_pct = float(total_missing / total_cells * 100.0) if total_cells > 0 else 0.0
    duplicate_rows = int(df.duplicated().sum())
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))

    missing_df = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dt) for dt in df.dtypes],
            "missing_count": [int(missing_series[c]) for c in df.columns],
            "missing_pct": [round(float(missing_series[c]) / row_count * 100.0, 2) for c in df.columns],
            "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )

    if numerical_cols is None:
        numerical_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    if categorical_cols is None:
        categorical_cols = [c for c in df.columns if c not in numerical_cols]

    num_summary = pd.DataFrame()
    valid_num = [c for c in numerical_cols if c in df.columns]
    if valid_num:
        num_summary = df[valid_num].describe().T.reset_index().rename(columns={"index": "feature"})

    cat_rows: list[dict[str, object]] = []
    for col in categorical_cols:
        if col not in df.columns:
            continue
        vc = df[col].dropna().value_counts()
        top_val = str(vc.index[0]) if not vc.empty else "N/A"
        top_count = int(vc.iloc[0]) if not vc.empty else 0
        cat_rows.append(
            {
                "feature": col,
                "unique_categories": int(df[col].nunique(dropna=True)),
                "top_category": top_val,
                "top_count": top_count,
                "missing_count": int(df[col].isna().sum()),
            }
        )
    cat_summary = pd.DataFrame(cat_rows)

    return DatasetSummary(
        row_count=int(row_count),
        col_count=int(col_count),
        duplicate_rows=duplicate_rows,
        total_missing_cells=total_missing,
        missing_pct=round(missing_pct, 2),
        memory_mb=round(memory_mb, 3),
        missing_by_column=missing_df,
        numeric_summary=num_summary,
        categorical_summary=cat_summary,
    )


def compute_correlation_matrix(df: pd.DataFrame, numerical_cols: list[str]) -> pd.DataFrame:
    """Compute Pearson correlation matrix for available numerical columns."""
    valid_cols = [c for c in numerical_cols if c in df.columns]
    if len(valid_cols) < 2:
        return pd.DataFrame()
    return df[valid_cols].corr(numeric_only=True).round(4)


def compute_target_breakdown(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Return class counts and percentages for a target column."""
    if target_col not in df.columns or df.empty:
        return pd.DataFrame()
    counts = df[target_col].value_counts(dropna=False).reset_index()
    counts.columns = [target_col, "count"]
    counts["percentage"] = (counts["count"] / len(df) * 100.0).round(2)
    return counts
