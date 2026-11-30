# System Architecture

**Short version:** a React single-page app talks to one FastAPI process (`api.py`). The API calls small, focused Python modules in `src/` for validation, modeling, SHAP, analytics, and monitoring. Saved models and monitoring files live on local disk. Everything an individual user does (uploads, custom models) stays in server memory.

---

## 1. Big Picture

```mermaid
flowchart TB
    subgraph L1["Layer 1: Presentation (frontend/)"]
        APP["App.tsx<br/>hash routing, shared filters,<br/>sessionStorage, ErrorBoundary"]
        PAGES["pages/ â€” 11 views<br/>Recharts + Tailwind"]
        CLIENT["api/client.ts + types/api.ts<br/>typed fetch to /api/*"]
        APP --> PAGES --> CLIENT
    end

    subgraph L2["Layer 2: API and session state (api.py)"]
        ROUTES["24 /api routes + GET /<br/>serves frontend/dist"]
        STATE["AppState singleton<br/>active dataset, target, models,<br/>last monitoring report, explain cache"]
        ROUTES <--> STATE
    end

    subgraph L3["Layer 3: Engine (src/)"]
        direction TB
        DATA["data_ingestion Â· schema_validation<br/>data_preprocessing Â· exploratory_analysis"]
        ML["model_training Â· optimization<br/>model_evaluation Â· model_comparison Â· attrition"]
        XAI["explainability<br/>SHAP â†’ Permutation â†’ Native"]
        GOV["workforce_analytics Â· model_monitoring<br/>reporting"]
        ART["artifact_manager<br/>SHA-256 checks"]
        CFG["config.py<br/>paths, thresholds, ID patterns"]
    end

    subgraph L4["Layer 4: Persistence (local disk)"]
        CSV["data/employee_data.csv"]
        MODELS["artifacts/baseline_model.joblib<br/>artifacts/optimized_model.joblib<br/>artifacts/model_registry.json"]
        REF["artifacts/reference_profile.json"]
        HIST["artifacts/monitoring/monitoring_history.json<br/>(git-ignored, created at runtime)"]
    end

    CLIENT <-->|"JSON, CSV multipart"| ROUTES
    ROUTES --> DATA
    ROUTES --> ML
    ROUTES --> XAI
    ROUTES --> GOV
    ML --> ART
    DATA --> CSV
    ART --> MODELS
    GOV --> REF
    GOV --> HIST
    CFG -.-> DATA
    CFG -.-> GOV
```

**Configuration boundary:** there are no environment variables. All paths and thresholds are constants in `src/config.py`; the port and host are command-line flags to `uvicorn`.

---

## 2. Module-by-Module Breakdown

| Module | Responsibility | Key facts |
|---|---|---|
| `api.py` (~1,026 lines) | FastAPI app, request models, `AppState`, filter slicing, static serving | 24 `/api` routes; CORS allows only `localhost:5173` / `127.0.0.1:5173` |
| `src/config.py` | Paths, schema constants, ID patterns, thresholds | `RANDOM_STATE=42`, `DEFAULT_TEST_SIZE=0.2`, `DEFAULT_CV_FOLDS=5`, `MIN_MONITORING_ROWS=30` |
| `src/data_ingestion.py` | Safe CSV loading, encoding fallback, fingerprinting | UTF-8-sig â†’ UTF-8 â†’ Latin-1 |
| `src/schema_validation.py` | Column typing, ID detection, binary-target check, `can_*` flags | Drives which UI actions are enabled |
| `src/data_preprocessing.py` | `ColumnTransformer` and stratified split | Scaling only for Logistic Regression |
| `src/model_training.py` | Four model types; `TrainedModelBundle` | Baseline RF: 200 trees, depth 12, leaf 2, balanced class weight |
| `src/optimization.py` | Bounded `RandomizedSearchCV` | Scored on F1; fixed per-model search spaces |
| `src/model_evaluation.py` | Metrics + confusion matrix | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC |
| `src/model_comparison.py` | Comparison table | Sorted by F1 and ROC-AUC |
| `src/attrition.py` | Batch and single-record scoring, risk bands | Aggregate batch + single demo record |
| `src/explainability.py` | Global/local SHAP and fallbacks | Tree vs. Linear explainer by model type |
| `src/workforce_analytics.py` | Aggregate summaries, ID stripping, small-group masking | Default minimum group size 5 |
| `src/model_monitoring.py` | Reference profile, PSI/KS/Chi-square, quality checks, status, history | Aggregate-only |
| `src/artifact_manager.py` | SHA-256 verified loading of protected models | Statuses: `loaded`, `missing`, `corrupt`, `integrity_mismatch` |
| `src/reporting.py` | Markdown model summary | Exportable as `.md` |
| `frontend/src/App.tsx` | Hash routing, filter persistence, banners | 11 hash slugs (`#overview` .. `#reports-documentation`) |
| `frontend/src/pages/` | `OverviewPage`, `ExplorerAndQualityPages`, `ModelingPages`, `PredictionAndExplainPages`, `AnalyticsAndMonitoringPages` | 11 views in 5 files |
| `tests/` | 10 files, 41 tests | Includes API tests via FastAPI `TestClient` |

---

## 3. End-to-End Flows

### 3.1 Startup and artifact trust

```mermaid
flowchart LR
    S["First API call"] --> I["AppState.ensure_initialized()"]
    I --> L1["Load baseline_model.joblib"]
    I --> L2["Load optimized_model.joblib"]
    L1 --> H{"SHA-256 matches<br/>model_registry.json?"}
    L2 --> H
    H -->|"yes"| OK["Model available"]
    H -->|"no / corrupt / missing"| NO["Model not loaded,<br/>status reported"]
    I --> D["Load data/employee_data.csv"]
    OK --> SEL["Default selection: optimized,<br/>else baseline"]
```

### 3.2 Training, tuning and evaluation

```mermaid
sequenceDiagram
    participant U as User
    participant A as api.py
    participant T as model_training and optimization
    U->>A: POST /api/models/train
    Note over U,A: features, model type, test size, folds
    A->>T: stratified split first, then pipeline fit
    T-->>A: bundle with CV and held-out test metrics
    A-->>U: stored in memory, disk artifacts untouched
    U->>A: POST /api/models/optimize
    Note over U,A: n_iter 2-15, folds 2-5
    A->>T: RandomizedSearchCV on X_train only, scoring F1
    T-->>A: best pipeline, evaluated once on X_test
    A-->>U: new model selected, custom CSV stays session-only
```

Search spaces (from `src/optimization.py`):

| Model | Searched parameters |
|---|---|
| Random Forest | `n_estimators` {100, 150, 250}, `max_depth` {6, 10, 14, None}, `min_samples_split` {2, 5, 10}, `min_samples_leaf` {1, 2, 4} |
| Logistic Regression | `C` {0.05, 0.1, 0.5, 1.0, 2.0, 5.0} |
| Decision Tree | `max_depth` {4, 6, 8, 12, None}, `min_samples_split` {2, 5, 10}, `min_samples_leaf` {1, 3, 5, 10} |
| Gradient Boosting | `n_estimators` {80, 120, 180}, `learning_rate` {0.03, 0.05, 0.1}, `max_depth` {3, 4, 5} |

### 3.3 Explainability

```mermaid
flowchart TD
    REQ["POST /api/explain/global or /local"] --> KEY{"Cached?<br/>model + dataset + filters + sample size"}
    KEY -->|"yes"| RET["Return cached result"]
    KEY -->|"no"| TYPE{"Model type"}
    TYPE -->|"Random Forest, Decision Tree,<br/>Gradient Boosting"| TREE["shap.TreeExplainer"]
    TYPE -->|"Logistic Regression"| LIN["shap.LinearExplainer"]
    TREE --> OK{"SHAP succeeded?"}
    LIN --> OK
    OK -->|"yes"| OUT["Result: method = SHAP"]
    OK -->|"no"| PERM{"Labels available?"}
    PERM -->|"yes"| P["Permutation Importance (Fallback)"]
    PERM -->|"no"| NAT["Model-Native Importance (Fallback)"]
    P --> OUT2["Result + fallback reason"]
    NAT --> OUT2
```

The global view samples 150 rows by default (UI allows `50â€“300`, backend allows `20â€“300`). The local view explains one record chosen by index.

### 3.4 Monitoring

```mermaid
flowchart TD
    UP["POST /api/monitoring/run<br/>batch CSV"] --> REF["Load or build reference_profile.json"]
    REF --> ING["Parse batch, apply filters"]
    ING --> CHK{"Required features present?"}
    CHK -->|"no"| IDS["Status: Insufficient Data"]
    CHK -->|"yes"| ROWS{"At least 30 rows?"}
    ROWS -->|"no"| IDS
    ROWS -->|"yes"| M["Numeric: PSI + KS<br/>Categorical: shift, unseen, Chi-square<br/>Quality: missing + duplicates<br/>Predictions: with active model<br/>Labels present: delayed metrics"]
    M --> ST["Status engine"]
    ST --> SAVE["Append aggregate summary to<br/>monitoring_history.json"]
    ST --> UI["Show report (DELETE /api/monitoring/latest clears display only)"]
```

| Signal | Warning | Critical |
|---|---|---|
| Max numeric PSI | â‰¥ 0.10 | â‰¥ 0.25 |
| Categorical proportion shift | â‰¥ 0.10 | â‰¥ 0.25 |
| Missing-cell rate | â‰¥ 5% | â‰¥ 20% |
| Duplicate-row rate | â‰¥ 5% | â‰¥ 20% |
| KS test significant (Î± = 0.05) or unseen category | Warning | â€” |

Drift is descriptive. It does not prove bias, error, or causation, and it never triggers retraining.

---

## 4. Design Choices & Trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **FastAPI + React SPA** | Typed, testable API; rich charts; clear separation of UI and ML | Two toolchains (Python and Node); a build step before running |
| **FastAPI serves the built UI** | One process and one port for local use | `frontend/dist/` must be built first; it is git-ignored |
| **In-memory `AppState` singleton** | Simple, fast, no database | Not safe for concurrent users; lost on restart |
| **Protected artifacts + SHA-256 registry** | Prevents silent model tampering or overwrite | Hash must be updated if models are regenerated (no script in the repo does this) |
| **Split before preprocessing** | Prevents leakage | Exact duplicate rows are not removed first, so they can straddle the split |
| **Bounded tuning on F1** | Predictable runtime; reproducible | Small search spaces may miss better settings |
| **SHAP with fallbacks** | The UI still explains something if SHAP fails | Fallback methods answer a slightly different question |
| **Aggregate-only monitoring history** | Privacy by design | Cannot re-inspect individual records later |
| **Local-file persistence** | No credentials or external services | Ephemeral on many hosts; history can be lost |
| **Minimum-version dependencies** (`>=`) | Easy install | Less reproducible; saved models may warn about scikit-learn version differences |

---

## 5. Privacy & Data Boundaries

```mermaid
flowchart LR
    subgraph MEM["Server memory only"]
        ROWS["Uploaded CSV rows"]
        SESS["Session-trained models"]
        IND["Single-record predictions and SHAP"]
        LAST["Latest monitoring report"]
    end
    subgraph DISK["Written to disk or downloadable"]
        AGG["Aggregate analytics"]
        HIST["monitoring_history.json and CSV export"]
        REFP["reference_profile.json"]
        MD["Markdown model summary"]
    end
    ROWS -->|"aggregate"| AGG
    ROWS -->|"summary statistics"| REFP
    ROWS -->|"drift metrics"| HIST
    IND -. "never persisted or exported" .-> DISK
```

- No route writes protected model files. `save_protected_model` exists in `src/artifact_manager.py` but nothing in `api.py` calls it.
- ID-like columns are detected by name pattern and excluded from analytics.
- The app has **no authentication, no HTTPS, and no upload size limit**. The host must provide access control.
- Uploaded and session-trained data live only until the server restarts.

---

## 6. ðŸŒ Where Hosting Fits

Today the repository supports **one verified mode**: run locally with `uvicorn`, serving the built React bundle. Docker and cloud hosting are explicitly deferred in [`task.md`](./task.md), and the repo has no Dockerfile or CI workflow.

```mermaid
flowchart LR
    DEV["Developer"] -->|"git push"| GH["GitHub<br/>source of truth"]
    GH -->|"clone"| HOST["Python host<br/>npm run build<br/>uvicorn api:app"]
    HOST --> DISK[("Local disk<br/>artifacts/")]
    USER["Browser"] -->|"HTTP(S) via host or proxy"| HOST
```

| Option | Fit | Notes |
|---|---|---|
| **Local / dedicated Python environment** | âœ… Verified | Build the frontend, run `uvicorn`. Best for single-user demos |
| **Container on a managed host** | âœ… Natural next step (deferred) | One image with Python + built `frontend/dist/`; mount a volume for `artifacts/monitoring/`; keep to one worker because state is in memory |
| **Vercel (frontend only)** | âš ï¸ Possible but needs changes | The UI calls relative `/api/*` URLs, and CORS only allows `localhost:5173`. You would need a rewrite/proxy to the backend and an updated CORS list |
| **Vercel (full app, serverless)** | âŒ Poor fit | The API relies on in-memory state, local file writes, and heavy libraries (SHAP, scikit-learn), which clash with stateless serverless functions |
| **GitHub** | âœ… Source hosting | No CI in the repo yet; a workflow would need Python and Node steps (build the frontend before pytest) |

None of the hosted options above has been tested for this repository.

### Commands

```bash
python -m pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
python -m uvicorn api:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/api/health
```

---

## 7. Testing & Quality

| Test file | Focus |
|---|---|
| `test_ingestion_and_schema.py` | CSV loading, validation, eligibility flags |
| `test_preprocessing_and_training.py` | Split, pipelines, training |
| `test_evaluation_and_optimization.py` | Metrics, comparison, tuning |
| `test_explainability.py` | SHAP and fallbacks |
| `test_workforce_analytics.py` | Aggregates and masking |
| `test_monitoring.py` | Drift, quality, status, history |
| `test_artifact_integrity.py` | Hash checks and isolation |
| `test_custom_csv_scenarios.py` | Custom uploads |
| `test_dashboard.py`, `test_release_integration.py` | API endpoints and release checks |

Verified in the audit: after `npm run build`, `python -m pytest -q` reports `41 passed`, and `python -m ruff check .` is clean. `pytest`, `httpx`, and `ruff` are not in `requirements.txt`.

---

## 8. Known Gaps & Backlog

- No Dockerfile, CI workflow, license file, or lock file for Python dependencies.
- `requirements.txt` has no upper bounds; committed `.joblib` files were saved with a different scikit-learn version than a fresh install may use, causing a warning.
- No script in the repo regenerates the protected baseline/optimized models.
- Exact duplicates (9 in the sample data) are reported but not removed before splitting.
- Single shared server state; no per-user sessions (on the roadmap).
- No upload size limit; no authentication.
- Playwright E2E browser scripts are not committed inside `tests/`.
- `docs/MODEL_DOCUMENTATION.md` (9,264 vs. 9,265 training rows) and `docs/USER_GUIDE.md` (save-confirmation box) disagree with the code.