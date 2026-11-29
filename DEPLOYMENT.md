# Deployment Guide

## Recommended Local & Containerized Execution

This application runs as a **FastAPI** backend (`api.py`) serving a static **HTML/CSS/JS** frontend (`frontend/`) backed by **Scikit-learn**, **SciPy**, and **SHAP** (`joblib` model artifacts and local JSON persistence).

Local startup:
```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Containerized Python hosting (Render, Railway, Google Cloud Run, Azure Container Apps, AWS ECS):
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

## Environment & Persistence Notes

- No API keys or secrets are required for core functionality.
- For multi-user cloud deployments, `artifacts/monitoring/monitoring_history.json` uses local filesystem storage; ephemeral container filesystems reset on redeploy unless mounted to persistent storage.
