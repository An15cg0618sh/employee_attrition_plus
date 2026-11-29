"""Central configuration and constants for Employee Attrition Plus."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ORIGINAL_DATASET_PATH = DATA_DIR / "employee_data.csv"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
BASELINE_MODEL_PATH = ARTIFACTS_DIR / "baseline_model.joblib"
OPTIMIZED_MODEL_PATH = ARTIFACTS_DIR / "optimized_model.joblib"
MODEL_REGISTRY_PATH = ARTIFACTS_DIR / "model_registry.json"
REFERENCE_PROFILE_PATH = ARTIFACTS_DIR / "reference_profile.json"

MONITORING_DIR = ARTIFACTS_DIR / "monitoring"
MONITORING_HISTORY_PATH = MONITORING_DIR / "monitoring_history.json"

DOCS_DIR = ROOT_DIR / "docs"

# Original dataset schema
ORIGINAL_TARGET_COL = "quit"
ORIGINAL_NUMERICAL_COLS: list[str] = [
    "satisfaction_level",
    "last_evaluation",
    "number_project",
    "average_montly_hours",
    "time_spend_company",
    "Work_accident",
    "promotion_last_5years",
]
ORIGINAL_CATEGORICAL_COLS: list[str] = ["department", "salary"]
ORIGINAL_FEATURE_COLS: list[str] = ORIGINAL_NUMERICAL_COLS + ORIGINAL_CATEGORICAL_COLS

# Reproducibility and ML defaults
RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_FOLDS = 5

# Privacy / identifier detection patterns (case-insensitive substring or exact match)
IDENTIFIER_COLUMN_PATTERNS: tuple[str, ...] = (
    "employee_id",
    "emp_id",
    "empno",
    "employee_no",
    "employee_number",
    "staff_id",
    "user_id",
    "person_id",
    "ssn",
    "national_id",
    "email",
    "phone",
    "full_name",
    "first_name",
    "last_name",
    "employee_name",
)
EXACT_IDENTIFIER_NAMES: tuple[str, ...] = ("id", "name")

# Monitoring thresholds
MIN_MONITORING_ROWS = 30
PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
KS_ALPHA = 0.05
CHI2_ALPHA = 0.05
MISSING_RATE_WARNING = 0.05
MISSING_RATE_CRITICAL = 0.20
DUPLICATE_RATE_WARNING = 0.05
DUPLICATE_RATE_CRITICAL = 0.20
CATEGORICAL_DRIFT_WARNING = 0.10
CATEGORICAL_DRIFT_CRITICAL = 0.25

RESPONSIBLE_AI_NOTICE = (
    "Educational & aggregate decision-support only. Predictions and explanations describe "
    "statistical patterns learned by the model and do NOT establish causation. Do NOT use "
    "this tool for automated employment decisions, employee ranking, or punitive actions."
)
