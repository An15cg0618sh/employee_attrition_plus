"""Model monitoring, data drift detection, and aggregate-only persistence."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    CATEGORICAL_DRIFT_CRITICAL,
    CATEGORICAL_DRIFT_WARNING,
    CHI2_ALPHA,
    DUPLICATE_RATE_CRITICAL,
    DUPLICATE_RATE_WARNING,
    KS_ALPHA,
    MIN_MONITORING_ROWS,
    MISSING_RATE_CRITICAL,
    MISSING_RATE_WARNING,
    MONITORING_HISTORY_PATH,
    PSI_CRITICAL_THRESHOLD,
    PSI_WARNING_THRESHOLD,
    REFERENCE_PROFILE_PATH,
)
from src.data_ingestion import compute_dataframe_fingerprint
from src.model_evaluation import evaluate_classifier, get_positive_probabilities
from src.model_training import TrainedModelBundle
from src.schema_validation import is_identifier_column, validate_binary_target


@dataclass
class MonitoringReport:
    """Complete aggregate monitoring report for an incoming batch."""

    run_id: str
    timestamp: str
    status: str  # Healthy | Warning | Critical | Insufficient Data
    batch_fingerprint: str
    reference_fingerprint: str
    model_version: str
    row_count: int
    data_quality: dict[str, Any]
    numerical_drift: list[dict[str, Any]] = field(default_factory=list)
    categorical_drift: list[dict[str, Any]] = field(default_factory=list)
    prediction_summary: dict[str, Any] = field(default_factory=dict)
    delayed_performance: dict[str, Any] | None = None
    reasons: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Monitoring metrics reflect aggregate statistical shifts and data quality checks. "
        "Drift does NOT prove bias or causation."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "status": self.status,
            "batch_fingerprint": self.batch_fingerprint,
            "reference_fingerprint": self.reference_fingerprint,
            "model_version": self.model_version,
            "row_count": self.row_count,
            "data_quality": self.data_quality,
            "numerical_drift": self.numerical_drift,
            "categorical_drift": self.categorical_drift,
            "prediction_summary": self.prediction_summary,
            "delayed_performance": self.delayed_performance,
            "reasons": self.reasons,
            "disclaimer": self.disclaimer,
        }


def build_reference_profile(
    df: pd.DataFrame,
    feature_cols: list[str],
    numerical_cols: list[str],
    categorical_cols: list[str],
    target_col: str | None = None,
) -> dict[str, Any]:
    """Build an aggregate-only reference distribution profile (no raw rows or IDs)."""
    safe_features = [c for c in feature_cols if c in df.columns and not is_identifier_column(c)]
    fingerprint = compute_dataframe_fingerprint(df[safe_features])

    num_profiles: dict[str, Any] = {}
    for col in numerical_cols:
        if col not in df.columns or is_identifier_column(col):
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        # Use quantile bin edges for PSI and 100-point empirical quantile grid for KS
        quantiles = np.linspace(0, 1, 11)
        edges = np.unique(np.quantile(series, quantiles))
        if len(edges) < 2:
            edges = np.array([float(series.min()) - 0.5, float(series.max()) + 0.5])
        counts, _ = np.histogram(series, bins=edges)
        probs = (counts / max(1, int(counts.sum()))).tolist()
        emp_grid = np.quantile(series, np.linspace(0, 1, 101)).tolist()
        num_profiles[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "bin_edges": [float(e) for e in edges],
            "bin_probs": [float(p) for p in probs],
            "empirical_quantiles": [float(q) for q in emp_grid],
        }

    cat_profiles: dict[str, Any] = {}
    for col in categorical_cols:
        if col not in df.columns or is_identifier_column(col):
            continue
        series = df[col].dropna().astype(str)
        if series.empty:
            continue
        vc = series.value_counts(normalize=True)
        cat_profiles[col] = {
            "proportions": {str(k): float(v) for k, v in vc.items()},
            "count": int(len(series)),
        }

    return {
        "reference_fingerprint": fingerprint,
        "row_count": int(len(df)),
        "feature_cols": safe_features,
        "numerical_cols": [c for c in numerical_cols if c in num_profiles],
        "categorical_cols": [c for c in categorical_cols if c in cat_profiles],
        "target_col": target_col,
        "numerical": num_profiles,
        "categorical": cat_profiles,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def save_reference_profile(
    profile: dict[str, Any], path: Path = REFERENCE_PROFILE_PATH
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path


def load_reference_profile(path: Path = REFERENCE_PROFILE_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "numerical" in data and "categorical" in data:
            return data
    except Exception:  # noqa: BLE001
        return None
    return None


def compute_psi(expected_probs: list[float], actual_counts: np.ndarray) -> float:
    """Compute Population Stability Index with epsilon smoothing."""
    eps = 1e-6
    exp = np.clip(np.asarray(expected_probs, dtype=float), eps, None)
    exp = exp / exp.sum()
    total = max(1, int(actual_counts.sum()))
    act = np.clip(np.asarray(actual_counts, dtype=float) / total, eps, None)
    act = act / act.sum()
    return round(float(np.sum((act - exp) * np.log(act / exp))), 4)


def run_monitoring_check(
    batch_df: pd.DataFrame,
    reference_profile: dict[str, Any],
    bundle: TrainedModelBundle | None = None,
    target_col: str | None = None,
) -> MonitoringReport:
    """Run drift, data quality, prediction, and delayed performance monitoring."""
    timestamp = datetime.now(timezone.utc).isoformat()
    safe_cols = [c for c in batch_df.columns if not is_identifier_column(c)]
    batch_fp = compute_dataframe_fingerprint(batch_df[safe_cols]) if safe_cols else "empty"
    ref_fp = str(reference_profile.get("reference_fingerprint", "unknown"))
    model_ver = f"{bundle.model_name} ({bundle.version_tag})" if bundle else "None"
    run_id = f"{batch_fp[:10]}_{model_ver}"

    row_count = int(len(batch_df))
    reasons: list[str] = []

    req_features: list[str] = list(reference_profile.get("feature_cols", []))
    missing_features = [c for c in req_features if c not in batch_df.columns]
    dup_rows = int(batch_df.duplicated().sum())
    dup_rate = round(dup_rows / max(1, row_count), 4)

    relevant_cols = [c for c in req_features if c in batch_df.columns]
    if relevant_cols:
        total_cells = row_count * len(relevant_cols)
        missing_cells = int(batch_df[relevant_cols].isna().sum().sum())
        missing_rate = round(missing_cells / max(1, total_cells), 4)
    else:
        missing_cells = 0
        missing_rate = 1.0

    out_of_range_counts: dict[str, int] = {}
    invalid_numeric_counts: dict[str, int] = {}

    for col, prof in reference_profile.get("numerical", {}).items():
        if col not in batch_df.columns:
            continue
        raw_series = batch_df[col]
        coerced = pd.to_numeric(raw_series, errors="coerce")
        invalid_cnt = int(raw_series.notna().sum() - coerced.notna().sum())
        non_finite_cnt = int(np.isinf(coerced.dropna()).sum())
        if invalid_cnt + non_finite_cnt > 0:
            invalid_numeric_counts[col] = invalid_cnt + non_finite_cnt

        valid_vals = coerced.replace([np.inf, -np.inf], np.nan).dropna()
        oor = int(((valid_vals < prof["min"]) | (valid_vals > prof["max"])).sum())
        if oor > 0:
            out_of_range_counts[col] = oor

    data_quality = {
        "missing_features": missing_features,
        "missing_cells": missing_cells,
        "missing_rate": missing_rate,
        "duplicate_rows": dup_rows,
        "duplicate_rate": dup_rate,
        "invalid_numeric_counts": invalid_numeric_counts,
        "out_of_range_counts": out_of_range_counts,
    }

    if missing_features:
        reasons.append(f"Schema incompatible: missing features {', '.join(missing_features)}.")
        return MonitoringReport(
            run_id=run_id,
            timestamp=timestamp,
            status="Insufficient Data",
            batch_fingerprint=batch_fp,
            reference_fingerprint=ref_fp,
            model_version=model_ver,
            row_count=row_count,
            data_quality=data_quality,
            reasons=reasons,
        )

    if row_count < MIN_MONITORING_ROWS:
        reasons.append(
            f"Batch has {row_count} rows (< {MIN_MONITORING_ROWS} minimum for reliable drift tests)."
        )
        return MonitoringReport(
            run_id=run_id,
            timestamp=timestamp,
            status="Insufficient Data",
            batch_fingerprint=batch_fp,
            reference_fingerprint=ref_fp,
            model_version=model_ver,
            row_count=row_count,
            data_quality=data_quality,
            reasons=reasons,
        )

    # Numerical drift: PSI + KS test
    num_drift_rows: list[dict[str, Any]] = []
    max_psi = 0.0
    ks_drifted_cols: list[str] = []

    for col, prof in reference_profile.get("numerical", {}).items():
        if col not in batch_df.columns:
            continue
        series = pd.to_numeric(batch_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < 5:
            continue
        edges = np.asarray(prof["bin_edges"], dtype=float)
        # Extend outer edges to capture out-of-range values into boundary bins
        calc_edges = edges.copy()
        calc_edges[0] = -np.inf
        calc_edges[-1] = np.inf
        counts, _ = np.histogram(series, bins=calc_edges)
        psi_val = compute_psi(prof["bin_probs"], counts)
        max_psi = max(max_psi, psi_val)

        ref_grid = np.asarray(prof["empirical_quantiles"], dtype=float)
        ks_stat, ks_p = stats.ks_2samp(ref_grid, series.to_numpy(dtype=float))
        ks_drift = bool(ks_p < KS_ALPHA)
        if ks_drift:
            ks_drifted_cols.append(col)

        num_drift_rows.append(
            {
                "feature": col,
                "psi": psi_val,
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 6),
                "ks_drift": ks_drift,
                "ref_mean": round(float(prof["mean"]), 4),
                "batch_mean": round(float(series.mean()), 4),
            }
        )

    # Categorical drift: proportion delta, unseen/disappeared, conditional Chi-square
    cat_drift_rows: list[dict[str, Any]] = []
    max_cat_delta = 0.0
    unseen_total = 0

    for col, prof in reference_profile.get("categorical", {}).items():
        if col not in batch_df.columns:
            continue
        ref_props: dict[str, float] = prof["proportions"]
        series = batch_df[col].dropna().astype(str)
        if series.empty:
            continue
        cur_vc = series.value_counts()
        cur_props = (cur_vc / len(series)).to_dict()

        all_cats = sorted(set(ref_props.keys()) | set(cur_props.keys()))
        unseen = sorted(set(cur_props.keys()) - set(ref_props.keys()))
        disappeared = sorted(set(ref_props.keys()) - set(cur_props.keys()))
        unseen_total += len(unseen)

        l1_delta = round(
            0.5 * sum(abs(cur_props.get(c, 0.0) - ref_props.get(c, 0.0)) for c in all_cats), 4
        )
        max_cat_delta = max(max_cat_delta, l1_delta)

        # Conditional Chi-square only when expected counts >= 5 for all reference categories
        chi2_p: float | None = None
        chi2_note = "Skipped (expected count < 5)"
        ref_cats = list(ref_props.keys())
        expected_counts = np.array([ref_props[c] * len(series) for c in ref_cats], dtype=float)
        if len(ref_cats) >= 2 and np.all(expected_counts >= 5.0):
            observed_counts = np.array([float(cur_vc.get(c, 0)) for c in ref_cats], dtype=float)
            # Normalize expected to match observed sum of known categories
            if observed_counts.sum() > 0:
                scaled_expected = expected_counts * (observed_counts.sum() / expected_counts.sum())
                _, p_val = stats.chisquare(f_obs=observed_counts, f_exp=scaled_expected)
                chi2_p = round(float(p_val), 6)
                chi2_note = "Drifted" if chi2_p < CHI2_ALPHA else "Stable"

        cat_drift_rows.append(
            {
                "feature": col,
                "proportion_shift_tvd": l1_delta,
                "unseen_categories": unseen,
                "disappeared_categories": disappeared,
                "chi2_p_value": chi2_p,
                "chi2_status": chi2_note,
            }
        )

    # Prediction monitoring
    prediction_summary: dict[str, Any] = {}
    if bundle is not None and all(c in batch_df.columns for c in bundle.feature_cols):
        X_pred = batch_df[bundle.feature_cols].copy()
        y_prob = get_positive_probabilities(bundle.pipeline, X_pred)
        if y_prob is not None:
            y_pred = (y_prob >= 0.5).astype(int)
            hist_counts, _ = np.histogram(y_prob, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            prediction_summary = {
                "model_version": model_ver,
                "predicted_positive_rate": round(float(np.mean(y_pred == 1)), 4),
                "mean_probability": round(float(np.mean(y_prob)), 4),
                "probability_bins": [int(c) for c in hist_counts],
            }
        else:
            y_pred = np.asarray(bundle.pipeline.predict(X_pred), dtype=int)
            prediction_summary = {
                "model_version": model_ver,
                "predicted_positive_rate": round(float(np.mean(y_pred == 1)), 4),
                "mean_probability": None,
                "probability_bins": [],
            }

    # Delayed ground-truth performance
    delayed_perf: dict[str, Any] | None = None
    eff_target = target_col or reference_profile.get("target_col")
    if (
        bundle is not None
        and eff_target
        and eff_target in batch_df.columns
        and all(c in batch_df.columns for c in bundle.feature_cols)
    ):
        t_val = validate_binary_target(batch_df[eff_target], eff_target)
        if t_val.is_valid:
            labeled_df = batch_df.dropna(subset=[eff_target]).copy()
            y_true = labeled_df[eff_target].map(t_val.mapping).astype(int)
            eval_metrics = evaluate_classifier(bundle.pipeline, labeled_df[bundle.feature_cols], y_true)
            delayed_perf = eval_metrics.to_dict()

    # Status engine
    status = "Healthy"
    if (
        max_psi >= PSI_CRITICAL_THRESHOLD
        or max_cat_delta >= CATEGORICAL_DRIFT_CRITICAL
        or missing_rate >= MISSING_RATE_CRITICAL
        or dup_rate >= DUPLICATE_RATE_CRITICAL
    ):
        status = "Critical"
    elif (
        max_psi >= PSI_WARNING_THRESHOLD
        or max_cat_delta >= CATEGORICAL_DRIFT_WARNING
        or missing_rate >= MISSING_RATE_WARNING
        or dup_rate >= DUPLICATE_RATE_WARNING
        or unseen_total > 0
        or len(ks_drifted_cols) > 0
    ):
        status = "Warning"

    if max_psi >= PSI_WARNING_THRESHOLD:
        reasons.append(f"Numerical PSI reached {max_psi:.3f}.")
    if ks_drifted_cols:
        reasons.append(f"KS test detected distribution shift in: {', '.join(ks_drifted_cols)}.")
    if unseen_total > 0:
        reasons.append(f"Detected {unseen_total} unseen category value(s).")
    if missing_rate >= MISSING_RATE_WARNING:
        reasons.append(f"Missing cell rate is {missing_rate * 100:.1f}%.")
    if dup_rate >= DUPLICATE_RATE_WARNING:
        reasons.append(f"Duplicate row rate is {dup_rate * 100:.1f}%.")
    if not reasons:
        reasons.append("All monitored drift and data quality checks are within healthy thresholds.")

    return MonitoringReport(
        run_id=run_id,
        timestamp=timestamp,
        status=status,
        batch_fingerprint=batch_fp,
        reference_fingerprint=ref_fp,
        model_version=model_ver,
        row_count=row_count,
        data_quality=data_quality,
        numerical_drift=num_drift_rows,
        categorical_drift=cat_drift_rows,
        prediction_summary=prediction_summary,
        delayed_performance=delayed_perf,
        reasons=reasons,
    )


def load_monitoring_history(
    history_path: Path = MONITORING_HISTORY_PATH,
) -> tuple[list[dict[str, Any]], str | None]:
    """Load persisted aggregate monitoring runs, recovering safely from corruption."""
    if not history_path.exists():
        return [], None
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw, None
        raise ValueError("Monitoring history JSON is not a list.")
    except Exception as exc:  # noqa: BLE001
        backup = history_path.with_suffix(
            f".corrupt.{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}.json"
        )
        try:
            shutil.copy2(history_path, backup)
        except Exception:  # noqa: BLE001
            pass
        return [], f"Corrupted monitoring history detected ({exc}); backed up and isolated."


def save_monitoring_run(
    report: MonitoringReport,
    history_path: Path = MONITORING_HISTORY_PATH,
) -> tuple[list[dict[str, Any]], bool]:
    """Persist an aggregate monitoring run, preventing duplicate entries for the same run_id."""
    history, _ = load_monitoring_history(history_path)
    existing_ids = {item.get("run_id") for item in history}
    if report.run_id in existing_ids:
        return history, False

    history.append(report.to_dict())
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history, True


def export_monitoring_summary_csv(history: list[dict[str, Any]]) -> str:
    """Export aggregate-only monitoring history as CSV (zero employee identifiers or rows)."""
    if not history:
        return ""
    rows: list[dict[str, Any]] = []
    for entry in history:
        dq = entry.get("data_quality", {})
        pred = entry.get("prediction_summary", {})
        perf = entry.get("delayed_performance") or {}
        num_drifts = entry.get("numerical_drift", [])
        max_psi = max((d.get("psi", 0.0) for d in num_drifts), default=0.0)
        rows.append(
            {
                "run_id": entry.get("run_id", ""),
                "timestamp": entry.get("timestamp", ""),
                "status": entry.get("status", ""),
                "model_version": entry.get("model_version", ""),
                "row_count": entry.get("row_count", 0),
                "missing_rate": dq.get("missing_rate", 0.0),
                "duplicate_rate": dq.get("duplicate_rate", 0.0),
                "max_psi": max_psi,
                "predicted_positive_rate": pred.get("predicted_positive_rate", ""),
                "delayed_accuracy": perf.get("accuracy", ""),
                "delayed_f1": perf.get("f1", ""),
                "reasons": " | ".join(entry.get("reasons", [])),
            }
        )
    return pd.DataFrame(rows).to_csv(index=False)
