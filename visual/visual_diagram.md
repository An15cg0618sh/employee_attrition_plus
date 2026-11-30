# 🗺️ Visual Diagram — Code Map of Employee Attrition Plus

This diagram shows how the **dashboard** (React), the **API** (FastAPI), and the **Python engine** (`src/`) fit together. Each box maps to a real file in this repository.

**How to read it:** start at the *Workforce analyst* in the middle, follow the arrows into the dashboard, then through the API, and finally into the data, model, and monitoring modules.

| Color | Meaning |
|---|---|
| 🟦 Blue | Dashboard (React + TypeScript files in `frontend/src/`) |
| 🟧 Amber | Application API (`api.py`) |
| 🟩 Green | Data workflows (loading, validating, exploring, analytics) |
| 🟥 Rose | Model intelligence (preprocessing, training, tuning, evaluation, SHAP) |
| 🟪 Indigo | Artifacts, drift monitoring, and the source CSV |

![Code Map of Employee Attrition Plus](diagram%20%281%29.png)
