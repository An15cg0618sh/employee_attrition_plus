"""Tests for drift monitoring, status engine, corrupted persistence recovery, and aggregate exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.model_monitoring import (
    build_reference_profile,
    export_monitoring_summary_csv,
    load_monitoring_history,
    run_monitoring_check,
    save_monitoring_run,
)


def _make_ref_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "satisfaction_level": rng.uniform(0.3, 0.9, n),
            "department": rng.choice(["sales", "IT", "support"], n),
            "quit": rng.integers(0, 2, n),
        }
    )


def test_monitoring_healthy_and_drift_detection(tmp_path: Path) -> None:
    ref_df = _make_ref_df(200)
    profile = build_reference_profile(
        ref_df,
        ["satisfaction_level", "department"],
        ["satisfaction_level"],
        ["department"],
        target_col="quit",
    )

    # Healthy batch
    healthy_rep = run_monitoring_check(ref_df.copy(), profile)
    assert healthy_rep.status == "Healthy"

    # Drifted batch (shifted numeric + unseen category)
    drifted_df = _make_ref_df(100)
    drifted_df["satisfaction_level"] = 0.05
    drifted_df["department"] = "executive_new"
    drift_rep = run_monitoring_check(drifted_df, profile)
    assert drift_rep.status in ("Warning", "Critical")
    assert any("unseen" in r.lower() or "psi" in r.lower() for r in drift_rep.reasons)

    # Insufficient data (< 30 rows)
    small_rep = run_monitoring_check(ref_df.head(10), profile)
    assert small_rep.status == "Insufficient Data"


def test_monitoring_persistence_dedup_and_corruption_recovery(tmp_path: Path) -> None:
    hist_path = tmp_path / "monitoring_history.json"
    ref_df = _make_ref_df(100)
    profile = build_reference_profile(
        ref_df, ["satisfaction_level", "department"], ["satisfaction_level"], ["department"]
    )
    rep = run_monitoring_check(ref_df, profile)

    hist1, saved1 = save_monitoring_run(rep, history_path=hist_path)
    assert saved1 is True
    assert len(hist1) == 1

    # Duplicate run_id should not append
    hist2, saved2 = save_monitoring_run(rep, history_path=hist_path)
    assert saved2 is False
    assert len(hist2) == 1

    # Aggregate-only CSV export
    csv_out = export_monitoring_summary_csv(hist2)
    assert "run_id" in csv_out
    assert "employee_id" not in csv_out

    # Corrupted history recovery
    hist_path.write_text("{corrupt json!!!", encoding="utf-8")
    recovered, warn = load_monitoring_history(history_path=hist_path)
    assert recovered == []
    assert warn is not None and "corrupted" in warn.lower()
