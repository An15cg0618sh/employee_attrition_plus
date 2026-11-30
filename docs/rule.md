# Engineering, Privacy & Responsible AI Rules

These rules are non-negotiable across all modules, endpoints, UI views, and tests:

## 1. Responsible AI & Non-Causation
- **Educational & Aggregate Decision-Support Only:** The system must never be used for automated hiring, firing, employee ranking, or punitive HR actions.
- **No Causal Claims:** Predictions and SHAP feature attributions reflect statistical associations learned from historical data, not causal proof. Non-causation notices must remain visible in Overview, Prediction Explorer, Explainable AI, Workforce Analytics, and Monitoring Reports.

## 2. Data Privacy & Cohort Protection
- **Identifier Stripping:** Columns matching `IDENTIFIER_COLUMN_PATTERNS` (`employee_id`, `email`, `name`, `ssn`, `phone`, etc.) or `EXACT_IDENTIFIER_NAMES` (`id`, `name`) in `src/config.py` are automatically excluded from modeling, predictions, and analytics.
- **Small-Group Suppression (`n < 5`):** Aggregate attrition rates and `department × salary` heatmap cells with fewer than `5` employees are masked to prevent re-identification.
- **Aggregate-Only Persistence & Exports:** `monitoring_history.json`, monitoring CSV exports, and summary reports store aggregate statistics only—never raw employee rows.

## 3. ML Rigor & Artifact Protection
- **Zero Data Leakage:** Always perform stratified train/test splitting *before* fitting `ColumnTransformer` preprocessors, running cross-validation, or executing `RandomizedSearchCV`.
- **Protected Baseline Artifacts:** Never overwrite `data/employee_data.csv`, `artifacts/baseline_model.joblib`, or `artifacts/optimized_model.joblib` during UI sessions, custom CSV uploads, or automated tests. Always verify SHA-256 integrity via `artifacts/model_registry.json`.
- **No Auto-Retraining on Drift:** Drift monitoring informs human operators; it must never silently retrain or promote models in the background.

## 4. Verification & Code Quality
- Every backend or frontend change must pass:
  - `cd frontend && npm run build` (`tsc -b && vite build`)
  - `python -m pytest -q`
  - `python -m ruff check .`
  - `python -m compileall -q src api.py tests`
  - `python -m pip check`
- Never claim a test, build, or UI flow passes without running it after the final edit and observing the actual output.
