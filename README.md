# Employee Attrition Prediction & Responsible Workforce Analytics with SHAP Explainable AI

An end-to-end **educational and aggregate workforce decision-support prototype** built with **FastAPI**, **React + TypeScript + Vite + Tailwind CSS + Recharts**, **Scikit-learn**, and **SHAP**.

> **Responsible AI & Prototype Boundary:** This application is built strictly for **educational exploration and aggregate workforce decision-support**. Model predictions and SHAP explanations describe statistical associations learned from historical data and do **not** establish causation. It must **never** be used for automated hiring, firing, employee ranking, or punitive HR actions. The system runs as a **verified local full-stack application**; Docker/cloud deployment is deferred rather than live-deployed.

---

## Why This Project Matters (In 30 Seconds)

- **Leakage-Free ML Engineering:** Stratified train/test splits happen *before* any preprocessing (`ColumnTransformer`), cross-validation, or `RandomizedSearchCV` hyperparameter tuning.
- **Artifact & Data Integrity:** Baseline data (`data/employee_data.csv`) and saved models (`artifacts/baseline_model.joblib`, `artifacts/optimized_model.joblib`) are SHA-256 verified via `artifacts/model_registry.json`, while custom CSV uploads and session models stay isolated in memory.
- **Privacy-by-Design Analytics:** Identifier-like columns (`employee_id`, `email`, `name`, etc.) are automatically excluded from modeling/analytics, and small cohorts (`n < 5`) are masked in aggregate breakdowns.
- **Explainability & Drift Monitoring:** Global and local **SHAP** attributions (with deterministic Permutation and Model-Native fallbacks) pair with **PSI / KS / Chi-square** batch drift monitoring and aggregate-only JSON/CSV history.

---

## End-to-End Architecture & Data Flow

```mermaid
flowchart LR
    UI["React + TypeScript UI<br/>(11 Hash-Routed Views, Recharts, Tailwind)"]
    API["FastAPI Backend (api.py)<br/>Session State, Filter Slicing, REST Endpoints"]
    ML["Core Python Engine (src/)<br/>Ingestion · Schema · Pipelines · SHAP · Analytics · Drift"]
    STORE["Persistence & Artifacts<br/>data/employee_data.csv · joblib · model_registry.json · monitoring_history.json"]

    UI <-->|"JSON / CSV Upload / REST"| API
    API <-->|"Typed Orchestration"| ML
    ML <-->|"SHA-256 Verified Read & Aggregate Logs"| STORE
```

---

## Visual Walkthrough of the Live Application

### 1. Executive Overview Dashboard (`#overview`)
High-level KPIs, salary-tier lollipop chart, department attrition breakdown, monthly hours distribution, `department × salary` heatmap (with `n < 5` suppression), tenure bars, and interactive `Department` / `Salary Tier` filtering.

![Overview Dashboard](docs/screenshots/01-overview-dashboard.png)

### 2. Responsible Workforce Analytics (`#workforce-analytics`)
Aggregate cohort summaries, group attrition rates, and numerical distributions with automatic identifier stripping and small-group (`n < 5`) rate masking.

![Workforce Analytics](docs/screenshots/02-workforce-analytics.png)

### 3. Model Training, Evaluation & Comparison (`#model-training`, `#model-evaluation`, `#model-comparison`)
Side-by-side held-out comparison between **Random Forest (`baseline-v1`)** (Accuracy `0.9793`, F1 `0.9378`, ROC-AUC `0.9822`) and **Random Forest Optimized (`optimized-v1`)** (Accuracy `0.9810`, F1 `0.9427`, ROC-AUC `0.9830`), plus session-isolated custom training and bounded hyperparameter search.

![Model Comparison](docs/screenshots/03-model-comparison.png)

### 4. Explainable AI with SHAP (`#explainable-ai`)
Global feature attributions and local single-record SHAP contributions (`TreeExplainer` / `LinearExplainer`), with automatic Permutation Importance and Model-Native fallbacks and explicit non-causation notices.

![Explainable AI](docs/screenshots/04-explainable-ai.png)

### 5. Model & Data Drift Monitoring (`#model-monitoring`)
Batch CSV drift checks comparing incoming batches against `artifacts/reference_profile.json` using PSI, two-sample KS tests, categorical proportion shifts, prediction distribution summaries, delayed ground-truth metrics (when labeled), and a **Delete Report** control to clear the active session's latest report while keeping aggregate history intact.

![Model Monitoring](docs/screenshots/05-model-monitoring.png)

---

## All 11 Application Views

| # | View | Hash Route | Purpose |
|---|---|---|---|
| 1 | **Overview Dashboard** | `#overview` | Executive HR KPIs, charts, workflow readiness, and interactive filter drawer |
| 2 | **Dataset Explorer** | `#dataset-explorer` | Distributions, summary statistics, correlations, and target class balance |
| 3 | **Data Quality** | `#data-quality` | Missingness per column, duplicate rows/columns, and identifier detection |
| 4 | **Model Training** | `#model-training` | Session-isolated baseline training & bounded `RandomizedSearchCV` on `X_train` |
| 5 | **Model Evaluation** | `#model-evaluation` | Held-out test metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC) & confusion matrix |
| 6 | **Model Comparison** | `#model-comparison` | Side-by-side table and chart across baseline, optimized, and session models |
| 7 | **Prediction Explorer** | `#prediction-explorer` | Aggregate batch scoring and demonstration single-record prediction |
| 8 | **Explainable AI** | `#explainable-ai` | Global & local SHAP attributions with deterministic fallbacks |
| 9 | **Workforce Analytics** | `#workforce-analytics` | Aggregate group breakdowns and numerical comparisons (`n < 5` suppressed) |
| 10 | **Model Monitoring** | `#model-monitoring` | PSI / KS / categorical drift detection, latest report clear/delete, and aggregate history |
| 11 | **Reports & Documentation** | `#reports-documentation` | Rendered Markdown model summary report (`.md` export) and in-app `docs/` browser |

---

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pandas, NumPy, Scikit-learn, SciPy, SHAP, Joblib
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React, `react-markdown`, `remark-gfm`
- **Testing & Quality:** Pytest, FastAPI `TestClient`, Ruff, TypeScript (`tsc -b`), Playwright

---

## Quickstart (Local Setup)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

cd frontend
npm install
npm run build
cd ..

python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser (or run `npm run dev` inside `frontend/` for hot-reload development on `http://127.0.0.1:5173`, proxied to `/api` on port `8000`).

### Verification Commands

```powershell
cd frontend && npm run build
cd ..
python -m pytest -q
python -m ruff check .
python -m compileall -q src api.py tests
python -m pip check
```

---

## How to Explain This Project in an Interview

1. **Problem & Framing:** *"I built a responsible workforce attrition analytics and prediction prototype. Rather than treating attrition prediction as a black-box HR scoring tool, I framed it around aggregate workforce insights, explainability, and strict privacy guardrails."*
2. **ML Rigor:** *"To prevent data leakage, I split data with stratification before fitting any `ColumnTransformer` or running `RandomizedSearchCV`. I also protected baseline `joblib` artifacts with SHA-256 verification in `model_registry.json` while isolating custom CSV training in session state."*
3. **Full-Stack & Explainability:** *"I replaced a prototype UI with a typed React + TypeScript + Recharts frontend backed by FastAPI. It supports global and local SHAP explanations with deterministic fallbacks, cross-tab filter persistence, URL hash routing, and PSI/KS drift monitoring without auto-retraining on unverified batches."*

---

## Documentation Index

- [Product Requirements (PRD)](docs/PRD.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [UI/UX Design Spec](docs/design.md)
- [Engineering Memory & Decisions](docs/memory.md)
- [Engineering & Responsible AI Rules](docs/rule.md)
- [Task & Roadmap Tracker](docs/task.md)
- [Data Dictionary](docs/DATA_DICTIONARY.md) · [Model Documentation](docs/MODEL_DOCUMENTATION.md) · [Responsible AI](docs/RESPONSIBLE_AI.md) · [User Guide](docs/USER_GUIDE.md)
