# Product Requirements Document (PRD)

## 1. Problem Statement
HR and People Analytics teams often struggle to understand structural drivers of employee turnover using static spreadsheets, while off-the-shelf ML demos frequently suffer from data leakage, lack explainability, expose individual-level identifiers, or silently break when given custom CSV schemas.

**Employee Attrition Plus** solves this by providing an **educational, privacy-preserving, full-stack workforce analytics and ML decision-support prototype** that combines leakage-free Scikit-learn pipelines, SHAP explainability, aggregate workforce analytics, and batch drift monitoring behind a modern React + FastAPI interface.

> **Non-Goal / Hard Boundary:** This system is **not** an automated hiring, firing, employee-ranking, or punitive HR tool. It provides aggregate statistical insights and educational model demonstrations only.

---

## 2. Target Personas
1. **People Analytics / HR Analyst (Primary):** Explores department/salary attrition trends, inspects data quality, and reviews aggregate workforce summaries without viewing individual PII.
2. **ML / Data Science Engineer:** Trains and compares baseline vs. hyperparameter-optimized pipelines, inspects held-out metrics, runs SHAP attributions, and monitors incoming data batches for drift.
3. **Technical Recruiter / Reviewer / Student:** Evaluates end-to-end ML system design, responsible AI safeguards, clean frontend/backend separation, and automated test coverage.

---

## 3. Core Workflows

```mermaid
flowchart TD
    A["Load Original Dataset (data/employee_data.csv)<br/>or Upload Custom CSV"] --> B["Schema & Target Validation<br/>(can_explore, can_predict, can_train, can_monitor)"]
    B --> C["Exploratory & Workforce Analytics<br/>(Shared Department & Salary Filters, n < 5 Suppression)"]
    B --> D["Session-Isolated Training & Optimization<br/>(Stratified Split -> ColumnTransformer -> RandomizedSearchCV)"]
    D --> E["Evaluation, Comparison & Batch/Single Scoring"]
    E --> F["SHAP Explainable AI<br/>(Tree/Linear SHAP -> Permutation -> Native Fallback)"]
    B --> G["Batch Drift Monitoring<br/>(PSI, KS, Categorical Shift -> Aggregate History JSON/CSV)"]
```

### 3.1 Original Dataset vs. Custom CSV vs. Batch Monitoring
- **Original Dataset (`data/employee_data.csv`):** 11,582 rows, 10 columns (`quit` binary target). Supports all 11 views, pre-trained `baseline-v1` and `optimized-v1` models, and reference drift comparisons.
- **Custom CSV Upload (`/api/dataset/upload`):** Dynamically validates encoding, duplicate headers, binary target eligibility (`/api/dataset/target`), and schema compatibility (`can_explore`, `can_train`, `can_predict`, `can_monitor`). Training on a custom CSV stays strictly in session memory and never overwrites `artifacts/baseline_model.joblib` or `artifacts/optimized_model.joblib`.
- **Batch Drift Monitoring (`/api/monitoring/run`):** Accepts incoming batch CSVs (`>= 30` rows required for statistical drift tests), checks schema/missingness/duplicates/out-of-range values, computes PSI/KS/categorical drift against `artifacts/reference_profile.json`, scores predictions if compatible, computes delayed ground-truth metrics if target labels exist, and persists **aggregate-only** summaries to `artifacts/monitoring/monitoring_history.json`. Does **not** trigger automatic retraining on drift.

---

## 4. Functional Requirements
1. **11-View Dashboard with URL Hash Persistence:** Users can navigate across all 11 views, reload the browser without losing their active tab (`#overview`, `#workforce-analytics`, etc.), and use browser Back/Forward navigation.
2. **Cross-Tab Scoped Filter Persistence:** `Department` and `Salary Tier` filters persist across tab switches and page reloads, display a global active-filter banner with one-click reset, and automatically reset only when the active dataset fingerprint or target column changes.
3. **Leakage-Free ML & Optimization:** Stratified split prior to preprocessing; `RandomizedSearchCV` bounded strictly to `X_train`.
4. **SHAP Explainability with Fallbacks:** Global and local SHAP attributions with automatic deterministic fallback to Permutation Importance or Model-Native Importance.
5. **Interactive Report Management:** Users can export Model Summary Markdown (`.md`), export aggregate monitoring CSVs, and clear/delete the active session's **Latest Batch Report** (`DELETE /api/monitoring/latest`) without altering persisted aggregate audit history.

---

## 5. Non-Functional, Privacy & Responsible AI Requirements
- **Privacy Guardrails:** Identifier columns (`employee_id`, `email`, `name`, `ssn`, etc.) are stripped automatically; groups with `n < 5` are suppressed in aggregate attrition rate tables and heatmaps; exports contain aggregate metrics only.
- **Artifact Protection:** SHA-256 verification via `artifacts/model_registry.json`.
- **Non-Causation Messaging:** Responsible-use notices appear across overview, prediction, explainability, analytics, and monitoring views.
- **Deployment Scope:** Verified local prototype (FastAPI + built React bundle). Docker and multi-user cloud deployment are prepared/deferred.
