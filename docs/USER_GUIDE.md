# User Guide

## 1. Selecting a Dataset

Use the sidebar **Dataset Source** selector:
- **Original Dataset:** Loads `data/employee_data.csv` with `quit` selected as the target column.
- **Custom CSV Upload:** Upload any valid CSV. Select `(Unlabeled)` if your file has no target column, or choose a binary target column for supervised training and evaluation.

## 2. Exploring & Validating Data

- **Dataset Explorer:** Inspect row/column counts, missingness, numerical/categorical summaries, correlation heatmaps, and class balance.
- **Data Quality:** Review duplicate columns, duplicate rows, identifier warnings, and model schema compatibility notes.

## 3. Training, Optimization & Comparison

- **Model Training:** Choose features, algorithm, test split, and CV folds. Training runs strictly on the training split. Protected disk artifacts are never overwritten unless you explicitly check the confirmation box and click save.
- **Model Evaluation & Comparison:** View Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrix across baseline, optimized, and custom session models.

## 4. Prediction, Explainability & Analytics

- **Prediction Explorer:** Run aggregate batch scoring or test a single demonstration record.
- **Explainable AI:** Compute global SHAP feature importance (with Permutation and Model-Native fallbacks) and inspect local feature contributions for a selected demonstration record.
- **Workforce Analytics:** View aggregate department/group summaries and numerical distributions (identifier columns automatically excluded).

## 5. Model Monitoring

- Upload an incoming CSV batch and click **Run Monitoring Check** to evaluate PSI, KS drift, categorical shifts, data quality, and delayed performance (when ground truth is present).
- Download aggregate-only monitoring history as CSV.
