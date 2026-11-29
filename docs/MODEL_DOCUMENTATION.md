# Model Documentation

## Protected Artifacts

- **Baseline Model (`artifacts/baseline_model.joblib`)**: Random Forest Classifier (`n_estimators=200`, `max_depth=12`, `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=42`) trained on the 80% stratified training split of `data/employee_data.csv` (9,264 rows; 2,317 held-out test rows).
- **Optimized Model (`artifacts/optimized_model.joblib`)**: Random Forest Classifier tuned via bounded `RandomizedSearchCV` (`n_iter=8`, 3-fold stratified CV on training split only). Best parameters: `n_estimators=250`, `max_depth=14`, `min_samples_split=10`, `min_samples_leaf=1`.

## Held-Out Test Performance (`data/employee_data.csv`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Random Forest (`baseline-v1`) | 0.9793 | 0.9731 | 0.9050 | 0.9378 | 0.9822 | 0.9676 |
| Optimized Random Forest (`optimized-v1`) | 0.9810 | 0.9837 | 0.9050 | 0.9427 | 0.9830 | 0.9686 |

## Supported Algorithms for Session Training

- Random Forest (`random_forest`)
- Logistic Regression (`logistic_regression`, with `StandardScaler`)
- Decision Tree (`decision_tree`)
- Gradient Boosting (`gradient_boosting`)

## Preprocessing & Leakage Prevention

- Numeric features: `SimpleImputer(strategy="median")` (+ `StandardScaler()` for Logistic Regression).
- Categorical features: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
- All fitting, cross-validation, and hyperparameter search occur strictly on `X_train, y_train`.
