# Architecture Overview

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/config.py` | Central paths, original schema constants, privacy patterns, monitoring thresholds |
| `src/data_ingestion.py` | Safe CSV byte/file loading, encoding fallback, duplicate header detection, SHA-256 fingerprinting |
| `src/schema_validation.py` | Column typing, identifier detection, binary target validation, workflow eligibility flags |
| `src/data_preprocessing.py` | `ColumnTransformer` preprocessing pipelines and stratified train/test splitting |
| `src/exploratory_analysis.py` | Dataset summaries, missingness tables, correlation matrix, target breakdown |
| `src/model_training.py` | Leakage-free baseline training pipelines and `TrainedModelBundle` contract |
| `src/model_evaluation.py` | Standardized binary metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix) |
| `src/model_comparison.py` | Multi-model comparison table sorted by F1 and ROC-AUC |
| `src/optimization.py` | Bounded `RandomizedSearchCV` strictly on training split, evaluated on untouched test split |
| `src/attrition.py` | Aggregate batch scoring and single demonstration record prediction |
| `src/explainability.py` | SHAP global/local explanations with Permutation and Model-Native fallbacks |
| `src/workforce_analytics.py` | Aggregate-only group summaries and numerical comparisons with identifier stripping |
| `src/model_monitoring.py` | Reference profiling, PSI, KS test, categorical drift, delayed performance, aggregate persistence |
| `src/artifact_manager.py` | SHA-256 verified artifact loading/saving and custom session isolation |
| `src/reporting.py` | Markdown summary report generation |
| `api.py` | FastAPI REST backend, session state management, and static frontend serving |
| `frontend/` | Light-theme HTML/CSS/JS web dashboard (`index.html`, `styles.css`, `app.js`) |

## Data Flow

1. **Ingestion & Validation:** `data_ingestion` loads `data/employee_data.csv` or an uploaded CSV, producing an `IngestionResult` with a deterministic `dataset_fingerprint`. `schema_validation` classifies columns and determines workflow eligibility (`can_explore`, `can_predict`, `can_train`, `can_monitor`).
2. **Training & Optimization:** `model_training` splits data into train/test before any fitting, runs stratified CV on `X_train`, and evaluates on `X_test`. `optimization` searches hyperparameters strictly on `X_train`.
3. **Artifact Isolation:** Protected baseline and optimized artifacts live in `artifacts/` and are verified against `artifacts/model_registry.json` SHA-256 hashes. Custom CSV models remain in session memory.
4. **Explainability & Monitoring:** Explanations cache by `model_fingerprint:dataset_fingerprint`. Monitoring runs only on explicit user submission and persists aggregate-only statistics to `artifacts/monitoring/monitoring_history.json`.
