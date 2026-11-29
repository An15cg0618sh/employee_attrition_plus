# Responsible AI & Privacy Safeguards

## Intended Use

This application is designed strictly for **educational exploration, model behavior analysis, and aggregate workforce planning**.

## Prohibited Uses

- Automated employment decision-making (hiring, firing, promotion, compensation).
- Employee ranking, scoring lists, or individual adverse recommendations.
- Treating SHAP feature attributions or statistical drift as proof of real-world causation or bias.

## Technical Safeguards Implemented

1. **Identifier Detection & Stripping:** Columns matching common identifier patterns (`employee_id`, `emp_id`, `email`, `name`, `ssn`, etc.) are automatically flagged in `src/schema_validation.py` and excluded from aggregate workforce analytics and monitoring exports.
2. **Aggregate-Only Monitoring & Exports:** `src/model_monitoring.py` persists and exports only aggregate statistics (PSI, KS p-values, missingness rates, predicted positive rates). Individual records and employee IDs are never persisted or exported.
3. **Artifact Integrity & Isolation:** Protected baseline and optimized models are verified via SHA-256 hashes in `artifacts/model_registry.json`. Custom CSV models remain isolated in session memory and cannot overwrite protected artifacts.
4. **Non-Causation Disclaimers:** Displayed across Overview, Prediction Explorer, Explainable AI, Workforce Analytics, and Model Monitoring views.
