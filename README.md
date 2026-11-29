# Employee Attrition Prediction & Responsible Workforce Analytics with SHAP Explainable AI

An educational, modular, and responsible machine learning application built with Python, Scikit-learn, SHAP, Plotly, and Streamlit.

> **Responsible AI Notice:** This application is for educational and aggregate decision-support purposes only. Model predictions and SHAP explanations describe statistical associations learned from historical data and do **not** establish causation. Do not use this tool for automated employment decisions, employee ranking, or punitive actions.

## Key Capabilities

1. **Original Dataset & Custom CSV Support:** Preserves the original `data/employee_data.csv` (11,582 rows, 10 columns) while supporting arbitrary valid tabular CSV uploads with strict schema validation.
2. **Leakage-Free ML Pipelines:** Stratified train/test splitting, `ColumnTransformer` preprocessing (median/mode imputation, scaling for linear models, one-hot encoding), cross-validation strictly on training splits, and bounded `RandomizedSearchCV` optimization.
3. **Protected Model Artifacts:** Centralized `src/artifact_manager.py` with SHA-256 integrity verification (`artifacts/model_registry.json`), isolating baseline, optimized, and custom session models.
4. **SHAP Explainable AI with Deterministic Fallbacks:** Global and local feature attributions using SHAP (`TreeExplainer` / `LinearExplainer`), with automatic fallback to Permutation Importance and Model-Native Importance.
5. **Responsible Workforce Analytics:** Aggregate-only group summaries and distributions with automatic exclusion of identifier-like columns (`employee_id`, `email`, `name`, etc.).
6. **Model & Data Drift Monitoring:** Reference distribution profiles, Population Stability Index (PSI), two-sample KS tests, categorical proportion shift + conditional Chi-square, delayed ground-truth performance, and aggregate-only JSON/CSV persistence.
7. **Interactive 11-Page Streamlit Dashboard:** Overview, Dataset Explorer, Data Quality, Model Training, Model Evaluation, Model Comparison, Prediction Explorer, Explainable AI, Workforce Analytics, Model Monitoring, and Reports & Documentation.

## Quickstart (Windows Local Setup)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Running Tests & Quality Checks

```powershell
python -m pytest -q
python -m ruff check src/ app.py tests/
python -m py_compile app.py src/*.py tests/*.py
python -m pip check
```

## Project Structure

- `app.py` — 11-page Streamlit dashboard
- `src/` — Modular data, ML, explainability, analytics, monitoring, and artifact management modules
- `tests/` — Automated pytest suite including `AppTest` UI verification
- `data/employee_data.csv` — Preserved original dataset
- `artifacts/` — Integrity-verified baseline/optimized model artifacts, registry, reference profile, and monitoring history
- `docs/` — Architecture, model, data dictionary, responsible AI, and user guide documentation
