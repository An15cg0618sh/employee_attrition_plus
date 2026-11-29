# Data Dictionary (`data/employee_data.csv`)

The preserved original dataset contains **11,582 rows** and **10 columns**.

| Column | Type | Description | Notes |
|---|---|---|---|
| `satisfaction_level` | float64 | Self-reported employee satisfaction score (0.0–1.0) | No missing values |
| `last_evaluation` | float64 | Most recent performance evaluation score (0.0–1.0) | No missing values |
| `number_project` | int64 | Number of projects assigned | No missing values |
| `average_montly_hours` | int64 | Average monthly working hours | Original spelling `montly` preserved for compatibility |
| `time_spend_company` | int64 | Tenure at the company in years | No missing values |
| `Work_accident` | int64 | Whether a workplace accident occurred (`0` or `1`) | Binary indicator |
| `quit` | int64 | **Target variable**: `1` = left, `0` = stayed | 2,000 positive (`17.27%`), 9,582 negative (`82.73%`) |
| `promotion_last_5years` | float64 | Promotion received in the last 5 years (`0` or `1`) | 1 missing value in row 11581 |
| `department` | object | Department name (10 categories: `sales`, `technical`, `support`, `IT`, `RandD`, `product_mng`, `marketing`, `accounting`, `hr`, `management`) | 1 missing value in row 11581 |
| `salary` | object | Salary tier (`low`, `medium`, `high`) | 1 missing value in row 11581 |

## Population & Count Reconciliation

| Population Definition | Row Count | `quit == 1` Count | Attrition Rate | `salary == "low"` Count | `salary == "low"` Rate |
|---|---:|---:|---:|---:|---:|
| **Raw dataset** (`df`) | 11,582 | 2,000 | 17.27% (`17.3%`) | 5,583 | 21.17% (`21.2%`) |
| **Deduplicated dataset** (`df.drop_duplicates()`) | 11,573 | 1,991 | 17.20% (`17.2%`) | 5,575 | 21.06% (`21.1%`) |
| **Training-eligible rows** (non-null `quit`) | 11,582 | 2,000 | 17.27% | 9,265 train / 2,317 test | Stratified 80/20 split |
| **Workforce-analytics population** (raw, ID-stripped) | 11,582 | 2,000 | 17.27% | 5,583 | Missing values grouped as `"Missing"` |
