# Task & Roadmap Tracker

## Completed & Verified Milestones

- [x] **Data Ingestion & Schema Validation** (`src/data_ingestion.py`, `src/schema_validation.py`): Encoding fallback, duplicate header checks, SHA-256 dataset fingerprinting, identifier stripping, workflow readiness flags.
- [x] **Leakage-Free ML & Hyperparameter Optimization** (`src/data_preprocessing.py`, `src/model_training.py`, `src/optimization.py`): Stratified `80/20` split, `ColumnTransformer`, `baseline-v1` (F1 `0.9378`, ROC-AUC `0.9822`), `optimized-v1` (F1 `0.9427`, ROC-AUC `0.9830`).
- [x] **Artifact Protection** (`src/artifact_manager.py`, `artifacts/model_registry.json`): SHA-256 integrity checks and session isolation for custom CSV models.
- [x] **SHAP Explainable AI** (`src/explainability.py`): Global & local SHAP (`TreeExplainer` / `LinearExplainer`) with deterministic Permutation and Model-Native fallbacks.
- [x] **Responsible Workforce Analytics** (`src/workforce_analytics.py`): Aggregate group summaries, numerical comparisons, and `n < 5` suppression.
- [x] **Model & Data Drift Monitoring** (`src/model_monitoring.py`): Reference profile, PSI, KS test, categorical drift, delayed ground-truth metrics, aggregate history JSON/CSV, and `DELETE /api/monitoring/latest` clear/reset support.
- [x] **Full-Stack React + FastAPI Rebuild** (`api.py`, `frontend/`): 11 typed views, Recharts visualizations, URL hash persistence across browser reloads, cross-tab filter persistence, and GFM Markdown rendering in Reports & Documentation.
- [x] **Automated Test & QA Suite** (`tests/`): 41 passing pytest tests, Ruff lint clean, TypeScript/Vite production build verified, live Playwright E2E checks passed.

---

## Current Verified Local State
- **Runtime Mode:** Verified local full-stack application (`uvicorn api:app --host 127.0.0.1 --port 8000` serving `frontend/dist/`).
- **Protected Baseline Hashes:**
  - `data/employee_data.csv`: `3B80230786B1FA3BD6F4C610119F7AFDB718872ED740305D14DF480B701FB8F3`
  - `artifacts/baseline_model.joblib`: `A8B708B98DB21564A1B2770BB5752903BB287B30B7D6E0DE94FF49B4AB5F6B32`
  - `artifacts/optimized_model.joblib`: `D95E4B6682466308468F82CCA3F6B2C7DE5D26E5ADD7EA09E9F9EC7182185E5B`

---

## Deferred / Future Roadmap
- [ ] **Containerization & Cloud Deployment:** Package FastAPI + built React bundle in Docker for managed cloud hosting (currently prepared/deferred, not live-deployed).
- [ ] **Multi-User Session Store:** Replace in-memory `AppState` singleton with per-user session/Redis storage if deployed for concurrent multi-tenant usage.
- [ ] **Scheduled Batch Monitoring Pipelines:** Optional cron/CI integration for automated batch drift checks while preserving human-in-the-loop retraining approval.
