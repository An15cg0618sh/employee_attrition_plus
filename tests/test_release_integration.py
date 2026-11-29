"""Cross-module release integration tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api import app, state
from src.artifact_manager import load_protected_model
from src.attrition import predict_attrition_batch
from src.config import ORIGINAL_TARGET_COL
from src.data_ingestion import load_csv_bytes, load_original_dataset
from src.explainability import compute_global_explanation
from src.model_monitoring import (
    export_monitoring_summary_csv,
    load_reference_profile,
    run_monitoring_check,
    save_monitoring_run,
)
from src.model_training import train_model_pipeline
from src.schema_validation import validate_dataset_schema
from src.workforce_analytics import compute_group_summary, compute_workforce_overview


def test_cross_module_original_prediction_and_explainability() -> None:
    orig = load_original_dataset()
    assert orig.success and orig.df is not None
    opt = load_protected_model("optimized").bundle
    assert opt is not None

    summary, y_pred, y_prob = predict_attrition_batch(opt, orig.df.head(50))
    assert summary.total_records == 50
    assert len(y_pred) == 50
    assert y_prob is not None

    g_shap = compute_global_explanation(opt, orig.df.head(30), max_samples=30)
    assert g_shap.method_used == "SHAP"
    g_native = compute_global_explanation(
        opt, orig.df.head(30), max_samples=30, force_method="native"
    )
    assert "Native" in g_native.method_used


def test_cross_module_custom_csv_isolation_and_analytics() -> None:
    raw_csv = (
        b"employee_id,email,engagement,hours,team,attrited\n"
        + b"\n".join(
            [
                f"E{i},e{i}@corp.com,{0.2 if i % 2 else 0.8},{160 + i},{'sales' if i % 3 else 'IT'},{i % 2}".encode()
                for i in range(40)
            ]
        )
    )
    ing = load_csv_bytes(raw_csv, source_name="custom_hr.csv")
    assert ing.success and ing.df is not None

    opt = load_protected_model("optimized").bundle
    assert opt is not None
    schema = validate_dataset_schema(
        ing.df,
        target_col="attrited",
        required_features=opt.feature_cols,
        expected_numerical=opt.numerical_cols,
    )
    assert schema.can_explore and schema.can_train
    assert not schema.can_predict

    ov = compute_workforce_overview(ing.df, target_col="attrited")
    assert set(ov.identifier_columns_excluded) == {"employee_id", "email"}
    grp = compute_group_summary(ing.df, "team", target_col="attrited")
    assert "employee_id" not in grp.columns
    assert "email" not in grp.columns

    custom_b, _, _, _, _ = train_model_pipeline(
        ing.df,
        ["engagement", "hours", "team"],
        "attrited",
        model_type="logistic_regression",
        is_custom_session=True,
    )
    assert custom_b.is_custom_session is True


def test_cross_module_monitoring_fingerprint_and_aggregate_export(tmp_path: Path) -> None:
    ref_prof = load_reference_profile()
    assert ref_prof is not None
    assert "reference_fingerprint" in ref_prof

    orig = load_original_dataset()
    assert orig.success and orig.df is not None
    opt = load_protected_model("optimized").bundle
    assert opt is not None

    rep = run_monitoring_check(orig.df.head(50), ref_prof, bundle=opt, target_col=ORIGINAL_TARGET_COL)
    hist_path = tmp_path / "mon_hist.json"
    hist, saved = save_monitoring_run(rep, history_path=hist_path)
    assert saved is True
    assert len(hist) == 1

    csv_out = export_monitoring_summary_csv(hist)
    lines = csv_out.strip().splitlines()
    assert len(lines) == 2  # 1 header + 1 aggregate summary row (no individual employee rows)
    assert "run_id" in lines[0]
    assert "satisfaction_level" not in lines[0]
    assert "employee_id" not in csv_out


def test_dataset_switching_invalidates_local_explanation() -> None:
    client = TestClient(app)
    r_orig = client.get("/api/overview")
    assert r_orig.status_code == 200
    orig_fp = r_orig.json()["dataset_fingerprint"]
    state.local_explanation = ("stale_key", 0, "stale")

    r_up = client.post(
        "/api/dataset/upload",
        files={"file": ("custom.csv", b"a,b\n1,2\n3,4\n", "text/csv")},
    )
    assert r_up.status_code == 200
    assert state.local_explanation is None

    r_rel = client.post("/api/dataset/reload")
    assert r_rel.status_code == 200
    assert r_rel.json()["dataset_fingerprint"] == orig_fp
    assert state.local_explanation is None
