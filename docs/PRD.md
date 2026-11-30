# Product Requirements Document (PRD)

**Product:** Employee Attrition Plus — Employee Attrition Prediction & Responsible Workforce Analytics with SHAP Explainable AI
**Version:** 2.0.0 (FastAPI + React rebuild)
**Status:** Verified local prototype. Container/cloud deployment is deferred (see [`task.md`](./task.md)).

---

## 1. The Problem, in Plain Words

When employees leave (**attrition**), teams lose knowledge and must rebuild. Leaders usually notice only *after* someone has gone.

Past data can reveal **patterns** — for example, groups with heavy workloads or low satisfaction leaving more often. But common attrition demos go wrong in four ways:

1. **Black box.** A score appears with no reason, so nobody can check it.
2. **Leakage.** The model accidentally "peeks" at test data, so results look better than they are.
3. **Exposure.** Individual-level data or identifiers leak into outputs.
4. **Fragility.** A slightly different CSV silently breaks the tool.

**This product** is an educational, privacy-conscious workforce analytics and ML prototype that:
- explains models with **SHAP** (a method that shows how much each input factor pushed a prediction up or down),
- prevents leakage by splitting data *before* preprocessing,
- shares **aggregate** insights and hides tiny groups,
- watches for **drift** (new data looking different from the data the model learned from),
- and checks what a CSV supports before letting you use it.

> **Hard boundary:** not a tool for hiring, firing, promotion, employee ranking, or punitive action.

---

## 2. Target Users

| Persona | Who they are | What they want | How the product serves them |
|---|---|---|---|
| **People / HR Analyst** *(primary)* | Studies workforce trends | See where attrition is higher without exposing individuals | Filtered aggregate views, ID stripping, small-group masking, data-quality checks |
| **ML / Data Engineer** | Owns model quality | Compare models, tune safely, understand drivers, detect drift | Four model types, bounded tuning, evaluation/comparison, SHAP, drift status |
| **Engineering Leader / Reviewer / Recruiter** | Evaluates the project | See rigor and responsible-AI thinking quickly | Clear docs, tests, typed full-stack code, explicit limits |
| **Student / Learner** | New to ML | Learn how attrition models and explainability work | Plain-language notices, visible metrics, SHAP views |

---

## 3. Product Goals

| # | Goal | Where it lives |
|---|---|---|
| G1 | Load and validate CSVs safely and report which workflows a file supports | `src/data_ingestion.py`, `src/schema_validation.py` |
| G2 | Train leakage-aware models and compare them honestly | `src/data_preprocessing.py`, `src/model_training.py`, `src/model_evaluation.py`, `src/model_comparison.py` |
| G3 | Offer bounded, reproducible hyperparameter tuning | `src/optimization.py` |
| G4 | Explain model behavior globally and per record | `src/explainability.py` |
| G5 | Provide aggregate analytics with privacy guardrails | `src/workforce_analytics.py` |
| G6 | Monitor drift and data quality on new batches | `src/model_monitoring.py` |
| G7 | Protect saved models and isolate user experiments | `src/artifact_manager.py`, `AppState` in `api.py` |
| G8 | Deliver everything in one navigable UI | `frontend/src/` |

---

## 4. Core User Journeys

| # | I want to… | The app… | Why it matters |
|---|---|---|---|
| J1 | Start quickly | Loads `data/employee_data.csv` and the saved `baseline-v1` / `optimized-v1` models | Zero setup for a first look |
| J2 | Use my own CSV | Validates encoding, duplicate headers, and the target column; shows which workflows are enabled (`can_explore`, `can_train`, `can_predict`, `can_monitor`) | A bad file is explained instead of crashing |
| J3 | See where attrition is higher | Overview and Workforce Analytics with Department / Salary filters that persist across tabs | Spots group patterns, hides tiny groups |
| J4 | Check data quality | Missing values, duplicate rows/columns, ID-column detection | Fix problems before trusting results |
| J5 | Train and tune a model | Trains in memory, then runs bounded tuning on the same split | Better settings without touching protected files |
| J6 | Compare models | Side-by-side metrics and confusion matrix | See trade-offs (e.g., false alarms vs. missed leavers) |
| J7 | Understand *why* | Global and local SHAP; falls back to permutation, then model-native importance | Trust and spot questionable reliance on features |
| J8 | Score data | Batch scoring with an adjustable threshold, or one demo record | See how threshold changes outcomes |
| J9 | Check new data | Upload a batch; compares to `reference_profile.json`; returns a status with reasons | Early warning the model may be stale |
| J10 | Export safely | Markdown model summary and aggregate monitoring CSV | Shareable without exposing individuals |

```mermaid
flowchart LR
    U1["Open app<br/>sample data + saved models"] --> U2["Check data quality<br/>and group analytics"]
    U2 --> U3["Train and compare models"]
    U3 --> U4["Optional: bounded tuning"]
    U4 --> U5["Explain with SHAP"]
    U5 --> U6["Upload new batch<br/>for drift check"]
    U6 --> U7["Review status, export aggregates"]
```

---

## 5. Functional Requirements

Each item reflects behavior in the code.

### 5.1 Data ingestion & validation
- **FR-1** Accept `data/employee_data.csv` (default) or an uploaded CSV via `POST /api/dataset/upload`. Decode as UTF-8-sig, then UTF-8, then Latin-1 (with a warning).
- **FR-2** Detect duplicate column headers; compute a deterministic dataset fingerprint.
- **FR-3** Let the user choose a binary target column or `(Unlabeled)`; reject non-binary targets for training.
- **FR-4** Report workflow eligibility flags: `can_explore`, `can_predict`, `can_train`, `can_monitor`.
- **FR-5** Flag identifier-like columns (e.g., `employee_id`, `email`, `name`, `ssn`) and exclude them from analytics and explorer output.

### 5.2 Modeling
- **FR-6** Supported models: Random Forest, Logistic Regression, Decision Tree, Gradient Boosting. Training requires at least 10 rows after filters and two target classes.
- **FR-7** Stratified train/test split (default 80/20, `random_state=42`; UI allows 10–40% test) *before* fitting preprocessing.
- **FR-8** Preprocessing in a `ColumnTransformer`: median imputation for numbers (plus scaling for Logistic Regression only); most-frequent imputation and one-hot encoding (unknown categories ignored) for categories.
- **FR-9** Stratified cross-validation on training data (default 5 folds; UI allows 2–10).
- **FR-10** Report accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, support, and warnings on the held-out test set.
- **FR-11** Class weighting is on by default and can be turned off.

### 5.3 Optimization
- **FR-12** User-triggered only, and only after training (so the same split is reused).
- **FR-13** `RandomizedSearchCV` scored on F1 over fixed per-model search spaces, on `X_train` only; evaluate once on `X_test`. UI limits: 2–15 candidates, 2–5 folds; folds are reduced if the minority class is small.
- **FR-14** Results of tuning the original dataset replace the in-memory `optimized` slot; custom-CSV results stay as session models.

### 5.4 Scoring
- **FR-15** Batch scoring with threshold 0.05–0.95 and risk bands; single-record demonstration scoring.

### 5.5 Explainability
- **FR-16** Global explanation with sampled rows (default 150, range 20–300) and local explanation for a chosen record index.
- **FR-17** Explainer by model: `TreeExplainer` for Random Forest / Decision Tree / Gradient Boosting; `LinearExplainer` for Logistic Regression.
- **FR-18** Fallback chain: SHAP → Permutation Importance (needs labels) → Model-Native Importance, with the reason shown.
- **FR-19** Cache global explanations by model fingerprint, dataset fingerprint, filters, and sample size.

### 5.6 Workforce analytics
- **FR-20** Department and Salary filters shared across views; persisted in browser `sessionStorage`; reset when the dataset fingerprint or target changes.
- **FR-21** Aggregate group summaries and numerical comparisons with ID stripping; attrition counts/rates hidden for groups smaller than 5.

### 5.7 Monitoring
- **FR-22** Compare an uploaded batch with `artifacts/reference_profile.json` (built from the active dataset if missing).
- **FR-23** Numeric drift via PSI (warning ≥ 0.10, critical ≥ 0.25) and a two-sample KS test (α = 0.05); categorical proportion shift (warning ≥ 0.10, critical ≥ 0.25), unseen categories, Chi-square (α = 0.05).
- **FR-24** Data quality: missing-cell rate and duplicate-row rate (warning ≥ 5%, critical ≥ 20%).
- **FR-25** Score the batch with the active model; compute delayed performance if valid labels are present.
- **FR-26** Status: **Healthy**, **Warning**, **Critical**, or **Insufficient Data** (fewer than 30 rows, or required features missing), always with reasons.
- **FR-27** Persist only aggregate summaries to `artifacts/monitoring/monitoring_history.json`; export as CSV; `DELETE /api/monitoring/latest` clears the displayed report but keeps history.
- **FR-28** Never retrain automatically on drift.

### 5.8 Integrity & reports
- **FR-29** Verify `baseline_model.joblib` and `optimized_model.joblib` against SHA-256 hashes in `model_registry.json`; refuse mismatched or corrupt files.
- **FR-30** Generate a Markdown model summary and let users browse `docs/*.md` in the app.

### 5.9 UI
- **FR-31** 11 views with URL-hash routing (e.g., `#model-monitoring`) that survives reload and Back/Forward.

---

## 6. Explainability, Privacy & Ethics Requirements

| ID | Requirement | Status |
|---|---|---|
| E-1 | Explanations describe model behavior, not human intent or causation | Notices across Overview, Prediction, Explainable AI, Analytics, Monitoring |
| E-2 | Explanation method and any fallback reason are shown | Implemented |
| E-3 | Monitoring history and exports are aggregate-only | Implemented |
| E-4 | ID-like columns excluded from analytics | Implemented (pattern-based, so unusual names may be missed) |
| E-5 | Small groups (< 5) do not show attrition rates | Implemented |
| E-6 | Saved models cannot be overwritten by the UI | No API route writes protected models |
| E-7 | Drift is never presented as proof of bias or causation | Stated in docs |
| E-8 | Authentication, HTTPS, and access control | **Not implemented**; the host must provide them |

> **Honest gap:** the single-record view (`/api/predict/single`, `/api/explain/local`) is a demonstration. Notices say not to use it for decisions, but nothing technically prevents misuse.

---

## 7. Non-Goals

- Hiring, firing, promotion, compensation, or any punitive recommendation.
- Employee ranking or individual adverse action.
- Causal inference or fairness certification.
- Multi-user accounts, authentication, or a database.
- Automated retraining or scheduled monitoring.
- Live cloud deployment (deferred).

---

## 8. Success Criteria (verifiable in the repo)

- `python -m pytest -q` passes (41 tests; build the frontend first, see below).
- `python -m ruff check .` passes.
- `cd frontend && npm run build` succeeds.
- Protected model hashes match `model_registry.json`.
- Monitoring history contains only aggregate fields.

Committed reference results (single split, `data/employee_data.csv`, 2,317 test rows):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `baseline-v1` | 0.9793 | 0.9731 | 0.9050 | 0.9378 | 0.9822 |
| `optimized-v1` | 0.9810 | 0.9837 | 0.9050 | 0.9427 | 0.9830 |

No target metric thresholds are defined in the repo; that is a product-owner decision.

---

## 9. Assumptions, Limitations & Open Questions

- **Single shared state.** `AppState` is one in-memory object per server process, so two simultaneous users would share datasets, models, and reports. Per-user sessions are on the roadmap.
- **Duplicates not removed.** The sample data has 9 exact duplicates (11,582 → 11,573); they are reported but not removed before splitting.
- **Test setup.** One test needs `frontend/dist/`, which is git-ignored; build the frontend before running pytest.
- **Version drift.** `requirements.txt` uses minimum versions (`>=`), and the committed `.joblib` files were saved with an older scikit-learn than a fresh install may use, which triggers an `InconsistentVersionWarning`.
- **Docs mismatches to fix:** `docs/MODEL_DOCUMENTATION.md` says 9,264 training rows (the registry says 9,265), and `docs/USER_GUIDE.md` mentions a save-confirmation box for protected artifacts that the UI/API does not provide.
- **E2E claims.** `docs/task.md` reports manual Playwright checks; no Playwright tests or dependency are in the repo.
- **No license file.** The intended license is undecided.
