# 📊 Employee Attrition Plus — See Why People Leave, Explained Like You're 10

**Employee Attrition Prediction & Responsible Workforce Analytics with SHAP Explainable AI**

Employee Attrition Plus studies past employee data to show which patterns go along with people leaving a company, then shows its reasoning instead of acting like a magic black box. It works with group-level insights and is built for learning and human review. It is never meant to judge, rank, or punish individual people.

Overview dashboard : <img width="1440" height="1337" alt="01-overview-dashboard" src="https://github.com/user-attachments/assets/6088474a-a89d-4649-9131-7e6755ba3a6f" />

Workforce analytics : <img width="1440" height="1836" alt="02-workforce-analytics" src="https://github.com/user-attachments/assets/bc1934f1-0caf-4ef8-a1cc-d4d8885debd8" />

Model comparison : <img width="1440" height="900" alt="03-model-comparison" src="https://github.com/user-attachments/assets/f8a685ce-fe97-4fa4-83a8-6d9cf609a04c" />

Explainable AI : <img width="1440" height="2080" alt="04-explainable-ai" src="https://github.com/user-attachments/assets/ee6146e3-aa0a-4986-ab58-13ab6d28b878" />

Model monitoring : <img width="1440" height="1686" alt="05-model-monitoring" src="https://github.com/user-attachments/assets/ec52cbbd-1329-49db-8a8c-2775b8

---

## 🧒 Explain It Like I'm 10 (or a First-Year Student)

Imagine a school club where some members quietly stop showing up. If leaders only notice after someone is gone, it's too late to help.

Now imagine the leaders kept last year's notes: members who were overloaded, bored, or never got to lead were the ones who left most. Seeing that pattern early lets leaders fix the club for everyone — fairer workloads, more chances to grow.

This project does that for a company, with three extra promises:

- **It shows its work.** Instead of "trust me," it shows which factors pushed the prediction up or down.
- **It protects people.** It shares group totals, hides tiny groups, and strips ID-like columns (names, emails, employee IDs).
- **It warns you when the world changes.** If new data looks different from what the model learned from, it raises a flag.

### Words you'll see (plain-English glossary)

| Word | Everyday meaning |
|---|---|
| **Attrition** | People leaving a job. In the data, column `quit`: `1` = left, `0` = stayed |
| **Machine-learning model** | A program that learns patterns from past examples (here: Random Forest, Logistic Regression, Decision Tree, Gradient Boosting) |
| **Prediction threshold** | The "how sure must I be?" cutoff for calling someone "likely to leave" (adjustable, `0.05`–`0.95`) |
| **SHAP (explainable AI)** | A method that gives every input factor a "push score": how much it nudged the model's answer up or down |
| **Hyperparameter tuning** | Trying several model "settings" to find a better combination. Here it is a small, bounded search you start yourself |
| **Data leakage** | Accidentally letting the model peek at the test answers. This project splits the data first to prevent that |
| **Drift monitoring** | Checking whether new data still looks like the data the model learned from. PSI and KS tests are two ways to measure "looks different" |
| **Aggregate-only privacy** | Sharing only group counts and rates, never one person's row. Groups with fewer than 5 people have their rates hidden |
| **SHA-256 checksum** | A file "fingerprint." If a saved model file changes, the fingerprint no longer matches, so the app refuses to load it |

> [!IMPORTANT]
> **Educational prototype.** Predictions and SHAP show statistical patterns, not causes. Never use this for hiring, firing, promotion, employee ranking, or any punitive action. See [Responsible AI & Privacy Safeguards](#-responsible-ai--privacy-safeguards).

---

## 🚧 The Problem → ✅ The Solution

```mermaid
flowchart LR
    subgraph WITHOUT["❌ Without early insight"]
        A1["People quietly feel<br/>overloaded or stuck"] --> A2["Nobody sees the pattern"]
        A2 --> A3["Employees leave"]
        A3 --> A4["Team learns too late<br/>and loses knowledge"]
    end
    subgraph WITH["✅ With Employee Attrition Plus"]
        B1["Historical workforce data"] --> B2["Models learn patterns<br/>SHAP explains them"]
        B2 --> B3["Dashboard shows where<br/>and why attrition is higher"]
        B3 --> B4["Humans review and improve<br/>workload, growth, support"]
    end
```

---

## 🔭 How It Works (End to End)

```mermaid
flowchart TD
    A["📂 Load data<br/>data/employee_data.csv or your own CSV"] --> B["✅ Validate<br/>encoding, duplicate headers, binary target,<br/>flag ID-like columns"]
    B --> C["📊 Explore and analyze<br/>Dataset Explorer, Data Quality,<br/>Workforce Analytics with small-group masking"]
    B --> D["✂️ Stratified 80/20 split<br/>done BEFORE any preprocessing"]
    D --> E["🤖 Train in a pipeline<br/>impute, scale, one-hot encode, classifier"]
    E --> F["🎛️ Optional bounded tuning<br/>RandomizedSearchCV on training data only"]
    E --> G["📏 Evaluate on untouched test set<br/>accuracy, precision, recall, F1, ROC-AUC, PR-AUC"]
    F --> G
    G --> H["🔍 Explain<br/>SHAP, else permutation importance,<br/>else model-native importance"]
    G --> I["🔮 Score<br/>batch scoring or one demo record"]
    B --> J["🛰️ Monitor<br/>upload a new batch, compare to<br/>reference_profile.json"]
    J --> K["🚦 Status<br/>Healthy / Warning / Critical / Insufficient Data"]
    K --> L["💾 Aggregate-only history<br/>artifacts/monitoring/"]
    C --> M["🖥️ React dashboard<br/>11 views served by FastAPI"]
    H --> M
    I --> M
    K --> M
```

---

## 🖼️ Visual Walkthrough

| Workforce Analytics — group attrition with small groups hidden | Model Comparison — baseline vs. optimized |
|---|---|
| ![Workforce analytics](docs/screenshots/02-workforce-analytics.png) | ![Model comparison](docs/screenshots/03-model-comparison.png) |

| Explainable AI — SHAP with fallbacks | Model Monitoring — drift on a new batch |
|---|---|
| ![Explainable AI](docs/screenshots/04-explainable-ai.png) | ![Model monitoring](docs/screenshots/05-model-monitoring.png) |

---

## ✨ Key Features at a Glance

| Area | What you get |
|---|---|
| **Safe data loading** | CSV encoding fallback (UTF-8 → Latin-1), duplicate-header detection, binary-target validation, dataset fingerprint, and flags that say which workflows (explore / train / predict / monitor) a file supports |
| **Leakage-aware ML** | Split first, then fit preprocessing; cross-validation and tuning use only training data; fixed seed `42` |
| **Four model types** | Random Forest, Logistic Regression, Decision Tree, Gradient Boosting (train your own in the UI) |
| **Bounded tuning** | `RandomizedSearchCV` scored on F1, 2–15 candidates, 2–5 folds, evaluated once on the held-out test set |
| **Explainability** | SHAP (`TreeExplainer` or `LinearExplainer`), global and per-record, with automatic fallback to permutation importance, then model-native importance |
| **Workforce analytics** | Department / salary views, shared filters that persist across tabs, small-group rate masking (default: fewer than 5 people) |
| **Drift monitoring** | PSI, KS test, categorical shift, Chi-square, missing/duplicate checks, delayed performance when real labels exist; needs at least 30 rows |
| **Artifact integrity** | Saved baseline/optimized models are verified against SHA-256 hashes in `artifacts/model_registry.json`; your custom models stay in memory |
| **Responsible AI** | Non-causation notices, ID-column stripping, aggregate-only monitoring history |
| **Quality checks** | 41 pytest tests, Ruff lint, TypeScript build |

### Verified model results (held-out test set, 2,317 rows)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (`baseline-v1`)** | 0.9793 | 0.9731 | 0.9050 | 0.9378 | 0.9822 |
| **Random Forest (`optimized-v1`)** | 0.9810 | 0.9837 | 0.9050 | 0.9427 | 0.9830 |

These numbers come from `artifacts/model_registry.json`. They are from one train/test split on the sample dataset, which has about 17% leavers. They have not been validated on any outside company's data, so treat them as a demo, not a promise.

---

## 🗺️ The 11 Views

| # | View (hash route) | What it's for |
|---|---|---|
| 1 | **Overview Dashboard** (`#overview`) | Headline KPIs, department/salary/tenure charts, shared filters |
| 2 | **Dataset Explorer** (`#dataset-explorer`) | Distributions, summary stats, correlations, class balance |
| 3 | **Data Quality** (`#data-quality`) | Missing values, duplicate rows/columns, ID-column detection |
| 4 | **Model Training** (`#model-training`) | Train a model and run bounded tuning (kept in memory) |
| 5 | **Model Evaluation** (`#model-evaluation`) | Test metrics and confusion matrix |
| 6 | **Model Comparison** (`#model-comparison`) | Baseline vs. optimized vs. your session models |
| 7 | **Prediction Explorer** (`#prediction-explorer`) | Batch scoring and one demo record |
| 8 | **Explainable AI** (`#explainable-ai`) | Global and local SHAP with fallbacks |
| 9 | **Workforce Analytics** (`#workforce-analytics`) | Aggregate group breakdowns |
| 10 | **Model Monitoring** (`#model-monitoring`) | Upload a batch, see drift status, view history, clear the latest report |
| 11 | **Reports & Documentation** (`#reports-documentation`) | Markdown model summary (export) and a `docs/` browser |

---

## 🚀 Quick Start

You need: **Python 3.10+** and **Node.js 18+** (the frontend build was verified here on Node 22).

### macOS / Linux

```bash
git clone https://github.com/An15cg0618sh/employee_attrition_plus.git
cd employee_attrition_plus
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### Windows (PowerShell)

```powershell
git clone https://github.com/An15cg0618sh/employee_attrition_plus.git
cd employee_attrition_plus
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cd frontend; npm install; npm run build; cd ..
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The app starts with the sample dataset and the saved baseline/optimized models, so there's nothing to configure.

**Hot-reload development:** run the API as above, then in a second terminal run `cd frontend && npm run dev` and open `http://127.0.0.1:5173` (Vite proxies `/api` to port `8000`).

### Run the checks

```bash
python -m pip install pytest httpx ruff   # not listed in requirements.txt
cd frontend && npm run build && cd ..    # build first: one test serves the built UI
python -m pytest -q                      # 41 tests
python -m ruff check .
```

> [!NOTE]
> `frontend/dist/` is git-ignored. On a fresh clone, `test_frontend_and_all_read_endpoints_respond_cleanly` fails with a 404 until you run `npm run build`.

---

## 🔒 Responsible AI & Privacy Safeguards

- **Aggregate-first.** Analytics and monitoring history store counts, rates, and drift statistics, not employee rows.
- **ID stripping.** Columns that look like identifiers (`employee_id`, `email`, `name`, `ssn`, and similar) are detected and excluded from analytics.
- **Small-group masking.** Attrition counts and rates for groups below the minimum size (default `5`) are hidden.
- **No causation claims.** SHAP shows what the model relied on, not why a person left.
- **No auto-retraining.** Drift flags are signals for a human to review, not triggers.
- **Protected models.** Saved models are hash-checked; your experiments never overwrite them.

### Honest limitations

- The sample dataset has 9 exact duplicate rows (11,582 → 11,573 unique). They are reported in Data Quality but not removed before the train/test split, so identical rows could land on both sides.
- A single-record prediction and SHAP view exists as a demonstration. Nothing technically stops someone misusing it, so add access controls before using real data.
- The app keeps one shared in-memory state per server process (no logins, no per-user sessions). Run it locally or single-user.
- No upload size limit is enforced.
- This is not a validated or legally compliant HR system.

---

## 📁 Project Map

```text
api.py                       FastAPI backend: 24 /api routes, in-memory AppState, serves frontend/dist
src/config.py                Paths, schema constants, privacy patterns, monitoring thresholds
src/data_ingestion.py        Safe CSV loading, encoding fallback, fingerprinting
src/schema_validation.py     Column typing, ID detection, target validation, can_* flags
src/data_preprocessing.py    ColumnTransformer + stratified split
src/model_training.py        Four model types, training pipeline, TrainedModelBundle
src/optimization.py          Bounded RandomizedSearchCV
src/model_evaluation.py      Metrics + confusion matrix
src/model_comparison.py      Comparison table
src/attrition.py             Batch and single-record scoring
src/explainability.py        SHAP + fallbacks
src/workforce_analytics.py   Aggregate analytics, ID stripping, small-group masking
src/model_monitoring.py      Reference profile, drift, status engine, history
src/artifact_manager.py      SHA-256 verified model loading
src/reporting.py             Markdown model summary
frontend/src/                React + TypeScript + Tailwind + Recharts UI (11 pages)
artifacts/                   baseline_model.joblib, optimized_model.joblib, model_registry.json, reference_profile.json
data/employee_data.csv       Sample dataset (11,582 rows, 10 columns)
tests/                       10 pytest files (41 tests)
docs/                        PRD, architecture, data dictionary, model docs, responsible AI, user guide, screenshots
```

---

## 💼 For Recruiters & Engineers

| Skill area | Evidence in the repo |
|---|---|
| **Applied ML rigor** | Split-before-preprocess pipelines, stratified CV, tuning confined to training data, fixed seeds, F1/ROC-AUC/PR-AUC reporting |
| **Explainable AI** | Tree and Linear SHAP, global + local views, deterministic fallback chain, cache key tied to model + dataset + filters |
| **Responsible AI** | ID stripping, small-group masking, aggregate-only history, non-causation notices, explicit non-goals |
| **MLOps thinking** | SHA-256 model registry, session isolation for custom models, PSI/KS/Chi-square drift status engine |
| **Full-stack engineering** | Typed REST API, React 19 + TypeScript SPA, hash routing, cross-tab filter persistence |
| **Quality** | 41 passing tests, clean Ruff run, documented design rules (`docs/rule.md`) |

> **30-second interview pitch:** *"I built a workforce attrition analytics prototype that treats prediction as an explainable, aggregate-level tool rather than a black-box HR score. I split data before preprocessing to prevent leakage, protected the saved models with SHA-256 checks, added SHAP with fallbacks, and built drift monitoring that flags changes without auto-retraining."*

---

## 📚 Documentation

[PRD](docs/PRD.md) · [Architecture](docs/ARCHITECTURE.md) · [Data Dictionary](docs/DATA_DICTIONARY.md) · [Model Documentation](docs/MODEL_DOCUMENTATION.md) · [Responsible AI](docs/RESPONSIBLE_AI.md) · [User Guide](docs/USER_GUIDE.md) · [Design](docs/design.md) · [Engineering memory](docs/memory.md) · [Rules](docs/rule.md) · [Roadmap](docs/task.md)

**Roadmap (from `docs/task.md`):** Docker packaging and cloud deployment · per-user session store · scheduled batch monitoring with human-approved retraining.

**License:** no license file is in the repository yet. Add one (for example MIT) if you want others to reuse the code.
