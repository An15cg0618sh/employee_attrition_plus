# Engineering Memory & Key Decisions

## 1. Milestone Progression

| Milestone | Scope | Key Outcome |
|---|---|---|
| **M2.1 – M2.3** | Core Data & ML Foundations | Implemented safe CSV ingestion, schema/identifier validation, leakage-free `ColumnTransformer` pipelines, stratified splitting, and baseline Random Forest (`baseline-v1`). |
| **M2.4** | Hyperparameter Optimization & Comparison | Added bounded `RandomizedSearchCV` strictly on `X_train` (`optimized-v1`, F1 `0.9427`, ROC-AUC `0.9830`) and standardized multi-model comparison. |
| **M2.5** | SHAP Explainability & Fallbacks | Built global/local SHAP (`TreeExplainer` / `LinearExplainer`) with deterministic Permutation Importance and Model-Native fallbacks plus non-causation notices. |
| **M2.6** | Workforce Analytics & Privacy Guardrails | Added aggregate group breakdowns with automatic identifier stripping and small-cohort suppression (`n < 5`). |
| **M2.7** | Model & Data Drift Monitoring | Added `artifacts/reference_profile.json`, PSI, KS test, categorical drift, delayed ground-truth evaluation, and aggregate-only `monitoring_history.json` persistence. |
| **Post-M2.7 (Full-Stack Rebuild)** | FastAPI + React/TypeScript Migration | Replaced the prototype Streamlit UI with `api.py` (FastAPI) and a typed React 19 + Vite + Tailwind + Recharts dashboard across 11 views. |
| **Post-M2.7 (QA & UX Hardening)** | Cross-Tab State, Markdown, Reload & Monitoring UX | Added cross-tab `AnalyticsFilters` persistence, URL hash routing (`#overview`..`#reports-documentation`) surviving browser reloads, GFM Markdown rendering in Reports & Docs, and `DELETE /api/monitoring/latest` to clear the latest batch report cleanly. |

---

## 2. Key Architectural Trade-offs
1. **React + FastAPI over Streamlit:** Streamlit re-executed the entire script on every interaction and limited custom layout/chart control. Separating `api.py` (REST) from `frontend/` (React + TypeScript + Recharts) enables clean typing, instant tab switching, URL hash persistence, and automated FastAPI `TestClient` + Playwright verification.
2. **Hash Routing (`#slug`) over Server-Side Path Routing:** Using `#overview`..`#reports-documentation` lets `api.py` serve a single static `frontend/dist/index.html` cleanly without complex SPA rewrite rules while still supporting browser reload and Back/Forward history.
3. **Session-Isolated Custom Models:** Training on uploaded CSVs stores bundles in `AppState` memory rather than mutating `artifacts/*.joblib`, guaranteeing `baseline_model.joblib` and `optimized_model.joblib` SHA-256 hashes remain reproducible.
4. **Clearing Latest Report vs. Audit History:** `DELETE /api/monitoring/latest` clears `state.last_monitoring_report` for the active UI session while preserving `artifacts/monitoring/monitoring_history.json` so aggregate audit logs remain intact.
5. **No Auto-Retraining on Drift:** Drift alerts surface statistical evidence (`HEALTHY`, `WARNING`, `CRITICAL`) for human review rather than automatically retraining on unverified incoming batches.
