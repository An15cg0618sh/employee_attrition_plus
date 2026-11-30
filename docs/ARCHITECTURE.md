# System Architecture

## 1. Four-Layer Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1: Presentation (React 19 + TypeScript + Vite + Tailwind + Recharts)"]
        APP["App.tsx (Hash Routing, Shared Filters, ErrorBoundary)"]
        PAGES["11 Typed Page Views (Overview, Explorer, Quality, Modeling, Predict, XAI, Analytics, Monitoring, Reports)"]
        CLIENT["api/client.ts & types/api.ts"]
    end

    subgraph L2["Layer 2: Orchestration & API (api.py - FastAPI)"]
        ROUTES["25 REST Endpoints (/api/overview, /api/dashboard/executive, /api/models/*, /api/predict/*, /api/explain/*, /api/monitoring/*, /api/reports/*)"]
        STATE["AppState (Active Dataset, Target, Model Selection, Last Monitoring Report, Explain Cache)"]
    end

    subgraph L3["Layer 3: ML, Explainability & Analytics Engine (src/)"]
        DATA["data_ingestion.py · schema_validation.py · data_preprocessing.py · exploratory_analysis.py"]
        ML["model_training.py · optimization.py · model_evaluation.py · model_comparison.py · attrition.py"]
        XAI["explainability.py (SHAP Tree/Linear -> Permutation -> Native Fallback)"]
        GOV["workforce_analytics.py (n < 5 Suppression) · model_monitoring.py (PSI/KS/Chi2) · reporting.py"]
    end

    subgraph L4["Layer 4: Persistence & Protected Artifacts"]
        ORIG["data/employee_data.csv (SHA-256 Protected)"]
        MODELS["artifacts/baseline_model.joblib & optimized_model.joblib + model_registry.json"]
        MON["artifacts/reference_profile.json & artifacts/monitoring/monitoring_history.json"]
    end

    APP --> PAGES --> CLIENT
    CLIENT <-->|"HTTP JSON / Multipart CSV"| ROUTES
    ROUTES <--> STATE
    ROUTES --> DATA & ML & XAI & GOV
    DATA --> ORIG
    ML --> MODELS
    GOV --> MON
```

---

## 2. Module Responsibilities

| Layer / Module | Responsibility |
|---|---|
| `frontend/src/App.tsx` | URL hash routing (`#overview` .. `#reports-documentation`), `sessionStorage` tab & filter persistence, global active-filter banner |
| `frontend/src/pages/` | 11 React + TypeScript views (`OverviewPage`, `ExplorerAndQualityPages`, `ModelingPages`, `PredictionAndExplainPages`, `AnalyticsAndMonitoringPages`) |
| `frontend/src/api/client.ts` | Typed REST client for all `/api/*` endpoints |
| `api.py` | FastAPI REST backend, session state (`AppState`), `_apply_analytics_filters`, and static serving of `frontend/dist/` |
| `src/config.py` | Central paths, original schema constants, privacy patterns, monitoring thresholds (`MIN_MONITORING_ROWS=30`, `PSI_WARNING=0.10`, `PSI_CRITICAL=0.25`) |
| `src/data_ingestion.py` | Safe CSV byte/file loading, encoding fallback, duplicate header detection, SHA-256 fingerprinting |
| `src/schema_validation.py` | Column typing, identifier detection, binary target validation, workflow eligibility flags (`can_explore`, `can_predict`, `can_train`, `can_monitor`) |
| `src/data_preprocessing.py` | `ColumnTransformer` preprocessing pipelines and stratified train/test splitting |
| `src/exploratory_analysis.py` | Dataset summaries, missingness tables, correlation matrix, target breakdown |
| `src/model_training.py` | Leakage-free baseline training pipelines and `TrainedModelBundle` contract |
| `src/optimization.py` | Bounded `RandomizedSearchCV` strictly on `X_train`, evaluated on untouched `X_test` |
| `src/model_evaluation.py` | Standardized binary metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix) |
| `src/model_comparison.py` | Multi-model comparison table sorted by F1 and ROC-AUC |
| `src/attrition.py` | Aggregate batch scoring and single demonstration record prediction |
| `src/explainability.py` | SHAP global/local explanations with Permutation and Model-Native fallbacks |
| `src/workforce_analytics.py` | Aggregate-only group summaries and numerical comparisons with identifier stripping and `n < 5` suppression |
| `src/model_monitoring.py` | Reference profiling, PSI, KS test, categorical drift, delayed performance, aggregate persistence |
| `src/artifact_manager.py` | SHA-256 verified artifact loading/saving and custom session isolation |
| `src/reporting.py` | Markdown summary report generation |

---

## 3. End-to-End Data & Control Flows

1. **Ingestion & Validation:** `data_ingestion` loads `data/employee_data.csv` or an uploaded CSV into an `IngestionResult` with a deterministic `dataset_fingerprint`. `schema_validation` strips identifier columns and computes workflow eligibility flags.
2. **Training & Optimization:** `model_training` performs a stratified `80/20` train/test split (`random_state=42`) *before* fitting any `ColumnTransformer`, runs stratified CV on `X_train`, and evaluates on `X_test`. `optimization` searches hyperparameters strictly on `X_train`.
3. **Artifact Isolation:** Protected `baseline_model.joblib` (`baseline-v1`) and `optimized_model.joblib` (`optimized-v1`) are verified against `artifacts/model_registry.json` SHA-256 checksums. Custom CSV models remain strictly in `AppState` session memory and never overwrite disk artifacts.
4. **Explainability & Caching:** Global and local SHAP attributions cache by `model_fingerprint:dataset_fingerprint:filter_key`.
5. **Monitoring & Report Lifecycle:** `POST /api/monitoring/run` computes drift metrics on explicit batch submission, appends aggregate-only summaries to `artifacts/monitoring/monitoring_history.json`, and stores `state.last_monitoring_report` for UI display. `DELETE /api/monitoring/latest` clears the active session's latest report display without deleting persisted aggregate history.
