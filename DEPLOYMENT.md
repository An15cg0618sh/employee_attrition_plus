# Deployment Guide

## Recommended Production Hosting

This application is a stateful **Streamlit** dashboard backed by **Scikit-learn**, **SciPy**, and **SHAP** (`joblib` model artifacts, local JSON persistence, and interactive WebSocket sessions).

Recommended hosting options:
1. **Streamlit Community Cloud** (direct GitHub integration with `app.py` and `requirements.txt`).
2. **Docker / Containerized Python Hosting** (Render, Railway, Google Cloud Run, Azure Container Apps, AWS ECS) running:
   ```bash
   streamlit run app.py --server.port 8501 --server.address 0.0.0.0
   ```

## Vercel Compatibility Note (Important)

**Vercel Serverless Functions do NOT natively support stateful Streamlit WebSocket servers or heavy Python ML/SHAP workloads.**

- Streamlit requires a persistent Python process and WebSocket connection, which conflicts with Vercel's stateless, short-lived serverless function execution model and bundle size limits.
- Do not attempt to deploy `app.py` directly as a Vercel serverless function.
- If you use Vercel for a static landing page, host the Streamlit application on a dedicated Python service (e.g., Streamlit Community Cloud or Cloud Run) and link to it.

## Environment & Persistence Notes

- No API keys or secrets are required for core functionality.
- For multi-user cloud deployments, note that `artifacts/monitoring/monitoring_history.json` uses local filesystem storage; ephemeral container filesystems reset on redeploy unless mounted to persistent storage.
