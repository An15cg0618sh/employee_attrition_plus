"""FastAPI backend & frontend static serving verification tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api import app, state


def test_frontend_and_all_read_endpoints_respond_cleanly() -> None:
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Workforce Analytics" in r_root.text

    for endpoint in (
        "/api/health",
        "/api/overview",
        "/api/explorer",
        "/api/quality",
        "/api/models/comparison",
        "/api/analytics",
        "/api/monitoring/history",
        "/api/reports/summary",
    ):
        resp = client.get(endpoint)
        assert resp.status_code == 200, f"{endpoint} failed: {resp.text}"


def test_prediction_and_explainability_api_workflows() -> None:
    client = TestClient(app)
    r_batch = client.post("/api/predict/batch", json={"threshold": 0.5})
    assert r_batch.status_code == 200
    assert r_batch.json()["total_records"] == 11582

    r_single = client.get("/api/predict/sample-record/0")
    assert r_single.status_code == 200
    rec = r_single.json()["record"]

    r_pred = client.post("/api/predict/single", json={"record": rec, "threshold": 0.5})
    assert r_pred.status_code == 200
    assert r_pred.json()["predicted_label"] in (0, 1)

    r_glob = client.post("/api/explain/global", json={"max_samples": 50})
    assert r_glob.status_code == 200
    assert r_glob.json()["method_used"] == "SHAP"

    r_loc = client.post("/api/explain/local", json={"row_index": 0})
    assert r_loc.status_code == 200
    assert len(r_loc.json()["contributions"]) > 0


def test_custom_csv_upload_mismatch_and_reload() -> None:
    client = TestClient(app)
    r_up = client.post(
        "/api/dataset/upload",
        files={"file": ("mismatch.csv", b"col_a,col_b\n1,foo\n2,bar\n", "text/csv")},
    )
    assert r_up.status_code == 200
    body = r_up.json()
    assert body["readiness"]["can_explore"] is True
    assert body["readiness"]["can_predict"] is False

    # Reload original dataset to restore clean state
    r_rel = client.post("/api/dataset/reload")
    assert r_rel.status_code == 200
    assert r_rel.json()["snapshot"]["raw_rows"] == 11582
    assert state.active_dataset_fp is not None


def test_scoped_analytics_filters_consistent_across_endpoints() -> None:
    client = TestClient(app)
    client.post("/api/dataset/reload")

    r_exec = client.get("/api/dashboard/executive?department=sales&salary=low")
    r_exp = client.get("/api/explorer?department=sales&salary=low")
    r_ana = client.get("/api/analytics?department=sales&salary=low")
    r_qual = client.get("/api/quality?department=sales&salary=low")
    r_pred = client.post("/api/predict/batch", json={"threshold": 0.5, "department": "sales", "salary": "low"})
    r_shap = client.post("/api/explain/global", json={"max_samples": 50, "department": "sales", "salary": "low"})

    assert r_exec.status_code == 200
    assert r_exp.status_code == 200
    assert r_ana.status_code == 200
    assert r_qual.status_code == 200
    assert r_pred.status_code == 200
    assert r_shap.status_code == 200

    n_exec = r_exec.json()["kpis"]["total_employees"]
    n_exp = r_exp.json()["row_count"]
    n_ana = r_ana.json()["overview"]["total_records"]
    n_qual = r_qual.json()["row_count"]
    n_pred = r_pred.json()["total_records"]
    assert n_exec == n_exp == n_ana == n_qual == n_pred
    assert 0 < n_exec < 11582


def test_clear_latest_monitoring_report() -> None:
    client = TestClient(app)
    client.post("/api/dataset/reload")
    state.last_monitoring_report = {"dummy": True}

    r_del = client.delete("/api/monitoring/latest")
    assert r_del.status_code == 200
    assert r_del.json() == {"cleared": True}
    assert state.last_monitoring_report is None

    r_hist = client.get("/api/monitoring/history")
    assert r_hist.status_code == 200
    assert r_hist.json()["last_report"] is None
