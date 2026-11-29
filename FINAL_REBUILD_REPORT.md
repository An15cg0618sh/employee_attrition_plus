# FINAL REBUILD & ENGINEERING VERIFICATION REPORT

## 1. Repository Continuity and Git Findings

- **Git Repository State**: Local repository initialized with two branches: `main` (`135403f`, baseline original dataset checkpoint) and `rebuild` (`971b3d9`, full application rebuild, followed by gap-closure commit).
- **Remotes & Tags**: Zero configured remotes (`git remote -v` empty) and zero tags (`git tag` empty).
- **Origin of Rebuild**: Reconstructed from the external reference repository `https://github.com/shsarv/Machine-Learning-Projects/tree/028b32244cb688cb1beb0ca90754596aeef5e812/Predict%20Employee%20Turnover%20with%20scikitlearn` (`employee_data.csv`, `README.md`), because the workspace at the start of the session contained only `.agents/` and `skills-lock.json` with no prior `.git`, `src/`, `artifacts/`, or historical M2.6/M2.7 QA reports.
- **Missing Historical Evidence vs. Data Loss**: Historical M2.6/M2.7 checkpoints and prior accepted model artifacts are **missing historical evidence** (never present in this workspace), not confirmed data loss. The original dataset `data/employee_data.csv` and current protected artifacts remain intact and unmodified.

## 2. Baseline and Optimized Artifact Integrity Results

All protected files were hashed (SHA-256) and verified against `artifacts/model_registry.json` without overwriting or retraining:

| File | SHA-256 | Registry Status |
|---|---|---|
| `data/employee_data.csv` | `3B80230786B1FA3BD6F4C610119F7AFDB718872ED740305D14DF480B701FB8F3` | Original dataset preserved (11,582 × 10) |
| `artifacts/baseline_model.joblib` | `A8B708B98DB21564A1B2770BB5752903BB287B30B7D6E0DE94FF49B4AB5F6B32` | Verified (`baseline-v1`, F1: `0.9378`, ROC-AUC: `0.9822`) |
| `artifacts/optimized_model.joblib` | `D95E4B6682466308468F82CCA3F6B2C7DE5D26E5ADD7EA09E9F9EC7182185E5B` | Verified (`optimized-v1`, F1: `0.9427`, ROC-AUC: `0.9830`) |

Tampering, unregistered artifact loading, and custom-session-to-protected-slot saves are verified blocked in `tests/test_artifact_integrity.py`.

## 3. Custom CSV Scenario-by-Scenario Results (`tests/test_custom_csv_scenarios.py`)

| # | Scenario | Outcome | Verified Behavior |
|---|---|---|---|
| 1 | Original training dataset | PASS | `can_explore`, `can_predict`, `can_train`, `can_monitor` all True; batch scoring succeeds |
| 2 | Custom CSV with reordered columns | PASS | Column-order independent prediction via explicit `feature_cols` selection |
| 3 | Custom CSV with additional columns | PASS | Extra columns flagged in `unexpected_columns` and safely ignored during prediction |
| 4 | Custom CSV with missing required features | PASS | `can_explore=True`, `can_predict=False`, actionable missing-feature error; `predict_attrition_batch` raises `ValueError` |
| 5 | Unlabeled CSV | PASS | `can_explore`, `can_predict`, `can_monitor` True; `can_train=False`; global SHAP succeeds without labels |
| 6 | CSV with user-selected binary target | PASS | Normalizes `Yes/No` -> `{0, 1}`, blocks incompatible saved model (`can_predict=False`), trains isolated `is_custom_session=True` model |
| 7 | CSV with missing values and duplicates | PASS | Counts duplicates & missing values; imputes safely during prediction |
| 8 | CSV with invalid numeric values | PASS | Detects mixed non-numeric values (e.g. `"not_a_number"`), populates `incompatible_dtypes`, sets `can_predict=False` |
| 9 | CSV containing employee identifiers | PASS | Flags `employee_id`/`email`, excludes them from `compute_workforce_overview` and `compute_group_summary` |
| 10 | Empty CSV and malformed CSV | PASS | Empty/whitespace-only CSV rejected with clear error; malformed quotes handled without crash |

## 4. ML Pipeline and Explainability Verification

- **Leakage Prevention & Reproducibility**: `tests/test_preprocessing_and_training.py` verifies disjoint train/test indices and deterministic metrics/fingerprints (`random_state=42`).
- **Evaluation & Optimization**: `tests/test_evaluation_and_optimization.py` verifies single-class `y_test` handling (`roc_auc=None`, `pr_auc=None`, warning emitted) and bounded `RandomizedSearchCV` strictly on `X_train, y_train`.
- **Explainability**: `tests/test_explainability.py` verifies global & local SHAP with original feature-name mapping across one-hot encoded columns, non-causation disclaimers, and deterministic fallbacks to Permutation Importance and Model-Native Importance.

## 5. Monitoring and Privacy Verification

- `tests/test_monitoring.py` verifies `Healthy`, `Warning`/`Critical` drift (PSI + KS + unseen category), `Insufficient Data` (< 30 rows), duplicate `run_id` prevention, corrupted JSON backup/recovery, and aggregate-only CSV exports.
- `tests/test_workforce_analytics.py` verifies automatic stripping of identifier columns (`employee_id`, `email`, etc.).

## 6. AppTest Results (`tests/test_dashboard.py`)

- **3/3 AppTest cases passed**:
  - All 11 navigation pages render with zero `st.exception`.
  - Ordinary reruns preserve loaded `baseline_bundle` and `optimized_bundle` without retraining.
  - Prediction Explorer batch scoring and Explainable AI global SHAP buttons execute cleanly.

## 7. Real-Browser Results (Playwright Chromium, `channel="chrome"`)

Executed live against `python -m streamlit run app.py --server.headless true --server.port 8525 --browser.gatherUsageStats false` with **0 Streamlit exceptions** and **0 browser console/page errors**:

- `PASS: 01 Overview Dashboard`
- `PASS: 02 Dataset Explorer`
- `PASS: 03 Data Quality`
- `PASS: 04 Model Training`
- `PASS: 05 Model Evaluation`
- `PASS: 06 Model Comparison`
- `PASS: 07 Prediction Explorer (Aggregate Batch)`
- `PASS: 08 Explainable AI (Global & Local SHAP)`
- `PASS: 09 Workforce Analytics`
- `PASS: 10 Model Monitoring & Aggregate Export` (uploaded synthetic batch CSV, ran check, verified `Numerical Drift (PSI & KS Test)`, `Categorical Drift`, and `Monitoring History (Aggregate Only)` + download button)
- `PASS: 11 Reports & Documentation`
- `PASS: 11 Custom CSV Upload & Schema Mismatch Handling` (uploaded incompatible CSV in sidebar, verified `Incompatible` status on Overview Dashboard)

Screenshots saved in session scratch directory:
`C:\Users\anany\.gemini\antigravity\brain\86953af8-ee50-4751-ab4d-5412faafb0a2\scratch\screenshots\` (`01_overview.png` through `08_custom_csv_mismatch.png`).

## 8. Root Causes Discovered and Fixes Applied

1. **Mixed Invalid Numeric Values (`src/schema_validation.py`)**: `validate_dataset_schema` previously checked `non_null_coerced == 0`, which allowed columns with mixed valid numbers and invalid strings (e.g., `"not_a_number"`) to pass as `can_predict=True` and fail downstream in `SimpleImputer(strategy="median")`. Fixed to check `non_null_coerced < non_null_orig` and report the exact invalid count in `incompatible_dtypes`.
2. **Streamlit `st.dataframe` List Serialization & Deprecation (`app.py`)**: Formatted `unseen_categories` and `disappeared_categories` lists as comma-separated strings for clean Arrow serialization in `render_model_monitoring`, replaced `pd.io.common.StringIO` with `io.StringIO`, and migrated all 22 `use_container_width=True` calls to `width="stretch"` for Streamlit 1.51+ compatibility.

## 9. Final Pytest, Ruff, Compilation, and Dependency Results

- `python -m pytest -q`: **34 passed in 20.44s** (0 failed, 0 skipped, 0 errors).
- `python -m ruff check src/ app.py tests/`: **All checks passed!** (0 findings).
- `python -m compileall -q app.py src tests`: **Exited 0**.
- `python -m pip check`: **No broken requirements found.**

## 10. Remaining Limitations

- Historical M2.6/M2.7 artifacts and prior git commits were not present in the workspace at project start, so historical hash comparison against prior local runs is not possible.
- Hosted deployment (e.g., Streamlit Community Cloud / Cloud Run) was not executed; `DEPLOYMENT.md` documents local and container deployment honestly (including Vercel serverless incompatibility with stateful Streamlit WebSockets).
- Monitoring history persistence uses local filesystem JSON (`artifacts/monitoring/monitoring_history.json`), which requires persistent volume mounting on ephemeral container hosts.

## 11. Git Branch, Commit, and Release Readiness

- Active branch: `rebuild` (branched from `main` baseline `135403f`).
- All code, tests, protected artifacts, and documentation are committed locally with no push to remote.

## Final Verdict

**PASS WITH DOCUMENTED LIMITATIONS** — All 34 automated tests (including 10 custom CSV scenarios and `AppTest`), real-browser Playwright end-to-end verification across all 11 pages, Ruff lint checks, Python compilation, dependency checks, and artifact integrity checks passed after the final code edits; hosted deployment and historical pre-session artifact comparison remain documented limitations.
