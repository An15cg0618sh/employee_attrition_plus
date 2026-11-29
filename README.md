# Employee Attrition Prediction & Responsible Workforce Analytics with SHAP Explainable AI

An educational, modular, and responsible machine learning application built with **FastAPI**, **React + TypeScript + Vite + Tailwind CSS + Recharts**, **Scikit-learn**, and **SHAP**.

> **Responsible AI Notice:** This application is for educational and aggregate decision-support purposes only. Model predictions and SHAP explanations describe statistical associations learned from historical data and do **not** establish causation. Do not use this tool for automated employment decisions, employee ranking, or punitive actions.

## Key Capabilities

1. **Original Dataset & Custom CSV Support:** Preserves the original `data/employee_data.csv` (11,582 rows, 10 columns) while supporting arbitrary valid tabular CSV uploads with strict schema validation.
2. **Leakage-Free ML Pipelines:** Stratified train/test splitting, `ColumnTransformer` preprocessing (median/mode imputation, scaling for linear models, one-hot encoding), cross-validation strictly on training splits, and bounded `RandomizedSearchCV` optimization.
3. **Protected Model Artifacts:** Centralized `src/artifact_manager.py` with SHA-256 integrity verification (`artifacts/model_registry.json`), isolating baseline, optimized, and custom session models.
4. **SHAP Explainable AI with Deterministic Fallbacks:** Global and local feature attributions using SHAP (`TreeExplainer` / `LinearExplainer`), with automatic fallback to Permutation Importance and Model-Native Importance.
5. **Responsible Workforce Analytics:** Aggregate-only group summaries and distributions with automatic exclusion of identifier-like columns (`employee_id`, `email`, `name`, etc.) and small-group rate masking (`n < 5`).
6. **Model & Data Drift Monitoring:** Reference distribution profiles, Population Stability Index (PSI), two-sample KS tests, categorical proportion shift + conditional Chi-square, delayed ground-truth performance, and aggregate-only JSON/CSV persistence.
7. **Interactive 11-View Web Dashboard:** Served by FastAPI (`api.py`) and a light-theme responsive web UI (`frontend/`).

## Quickstart (Windows Local Setup)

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

Then open `http://127.0.0.1:8000` in your browser (or run `npm run dev` in `frontend/` for hot-reload dev mode at `http://127.0.0.1:5173`).

## Running Tests & Quality Checks

```powershell
python -m pytest -q
python -m ruff check .
python -m compileall -q .
python -m pip check
```

## Project Structure

- `api.py` — FastAPI REST backend & static frontend server
- `frontend/` — Light-theme HTML/CSS/JS web dashboard (`index.html`, `styles.css`, `app.js`)
- `src/` — Modular data, ML, explainability, analytics, monitoring, and artifact management modules
- `tests/` — Automated pytest suite (FastAPI `TestClient`, integration, and unit tests)
- `data/employee_data.csv` — Preserved original dataset
- `artifacts/` — Integrity-verified baseline/optimized model artifacts, registry, reference profile, and monitoring history
- `docs/` — Architecture, model, data dictionary, responsible AI, and user guide documentation
