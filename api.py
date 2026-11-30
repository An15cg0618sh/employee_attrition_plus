"""FastAPI backend serving the Employee Attrition & Responsible Workforce Analytics web app."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.artifact_manager import load_protected_model
from src.attrition import predict_attrition_batch, predict_single_record
from src.config import (
    DEFAULT_CV_FOLDS,
    DEFAULT_TEST_SIZE,
    DOCS_DIR,
    ORIGINAL_FEATURE_COLS,
    ORIGINAL_TARGET_COL,
    RANDOM_STATE,
    RESPONSIBLE_AI_NOTICE,
)
from src.data_ingestion import IngestionResult, load_csv_bytes, load_original_dataset
from src.explainability import compute_global_explanation, compute_local_explanation
from src.exploratory_analysis import (
    compute_correlation_matrix,
    compute_dataset_summary,
    compute_target_breakdown,
)
from src.model_comparison import compare_models
from src.model_monitoring import (
    build_reference_profile,
    export_monitoring_summary_csv,
    load_monitoring_history,
    load_reference_profile,
    run_monitoring_check,
    save_monitoring_run,
    save_reference_profile,
)
from src.model_training import SUPPORTED_MODEL_TYPES, TrainedModelBundle, train_model_pipeline
from src.optimization import optimize_model_pipeline
from src.reporting import generate_model_summary_markdown
from src.schema_validation import SchemaValidationReport, validate_dataset_schema
from src.workforce_analytics import (
    compute_group_summary,
    compute_numerical_comparison,
    compute_workforce_overview,
)

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"


def _json_safe(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaN/Inf to JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in val]
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if pd.isna(val):
        return None
    return val


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    return [{str(k): _json_safe(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _apply_analytics_filters(
    df: pd.DataFrame,
    department: str | None = None,
    salary: str | None = None,
) -> pd.DataFrame:
    """Safely filter a DataFrame by department/salary, ignoring unsupported columns."""
    filtered = df
    if department and department != "All" and "department" in filtered.columns:
        filtered = filtered[filtered["department"].astype(str) == department]
    if salary and salary != "All" and "salary" in filtered.columns:
        filtered = filtered[filtered["salary"].astype(str) == salary]
    return filtered


def _get_filter_options(df: pd.DataFrame) -> dict[str, list[str]]:
    depts = (
        sorted(df["department"].dropna().astype(str).unique().tolist())
        if "department" in df.columns
        else []
    )
    salaries = (
        sorted(df["salary"].dropna().astype(str).unique().tolist())
        if "salary" in df.columns
        else []
    )
    return {"departments": ["All", *depts], "salaries": ["All", *salaries]}


class AppState:
    """In-memory server state isolating protected artifacts from session models."""

    def __init__(self) -> None:
        self.dataset_source_mode: str = "Original Dataset"
        self.ingestion_result: IngestionResult | None = None
        self.active_dataset_fp: str | None = None
        self.target_column: str | None = ORIGINAL_TARGET_COL
        self.baseline_bundle: TrainedModelBundle | None = None
        self.optimized_bundle: TrainedModelBundle | None = None
        self.custom_bundles: dict[str, TrainedModelBundle] = {}
        self.selected_model_key: str = "optimized"
        self.last_train_split: tuple[Any, ...] | None = None
        self.global_explanations: dict[str, Any] = {}
        self.local_explanation: tuple[str, int, Any] | None = None
        self.last_monitoring_report: Any = None
        self._initialized: bool = False

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        base_res = load_protected_model("baseline")
        opt_res = load_protected_model("optimized")
        if base_res.bundle is not None:
            self.baseline_bundle = base_res.bundle
        if opt_res.bundle is not None:
            self.optimized_bundle = opt_res.bundle
        if opt_res.bundle is None and base_res.bundle is not None:
            self.selected_model_key = "baseline"

        orig = load_original_dataset()
        self.ingestion_result = orig
        if orig.success:
            self.active_dataset_fp = orig.dataset_fingerprint
        self._initialized = True

    def available_models(self) -> dict[str, TrainedModelBundle]:
        self.ensure_initialized()
        models: dict[str, TrainedModelBundle] = {}
        if self.baseline_bundle is not None:
            models["baseline"] = self.baseline_bundle
        if self.optimized_bundle is not None:
            models["optimized"] = self.optimized_bundle
        for k, b in self.custom_bundles.items():
            models[f"custom:{k}"] = b
        return models

    def active_model(self) -> TrainedModelBundle | None:
        models = self.available_models()
        if self.selected_model_key in models:
            return models[self.selected_model_key]
        return next(iter(models.values()), None)

    def active_df_and_schema(
        self,
    ) -> tuple[IngestionResult | None, pd.DataFrame | None, str | None, SchemaValidationReport | None]:
        self.ensure_initialized()
        ing = self.ingestion_result
        if ing is None or not ing.success or ing.df is None:
            return ing, None, None, None
        target_col = None if self.target_column in (None, "(Unlabeled)") else self.target_column
        model = self.active_model()
        schema = validate_dataset_schema(
            ing.df,
            target_col=target_col,
            required_features=model.feature_cols if model else None,
            expected_numerical=model.numerical_cols if model else None,
            duplicate_columns=ing.duplicate_columns,
        )
        return ing, ing.df, target_col, schema


state = AppState()
app = FastAPI(
    title="Employee Attrition & Responsible Workforce Analytics API",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (FRONTEND_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets")


class TargetUpdateRequest(BaseModel):
    target_column: str


class ModelSelectRequest(BaseModel):
    model_key: str


class TrainRequest(BaseModel):
    feature_cols: list[str]
    model_type: str = "random_forest"
    test_size: float = Field(default=DEFAULT_TEST_SIZE, ge=0.1, le=0.4)
    cv_folds: int = Field(default=DEFAULT_CV_FOLDS, ge=2, le=10)
    use_class_weight: bool = True
    department: str | None = None
    salary: str | None = None


class OptimizeRequest(BaseModel):
    n_iter: int = Field(default=6, ge=2, le=15)
    cv_folds: int = Field(default=3, ge=2, le=5)


class BatchPredictRequest(BaseModel):
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    department: str | None = None
    salary: str | None = None


class SinglePredictRequest(BaseModel):
    record: dict[str, Any]
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class GlobalExplainRequest(BaseModel):
    max_samples: int = Field(default=150, ge=20, le=300)
    department: str | None = None
    salary: str | None = None


class LocalExplainRequest(BaseModel):
    row_index: int = Field(default=0, ge=0)
    department: str | None = None
    salary: str | None = None


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    dist_index = FRONTEND_DIST_DIR / "index.html"
    if dist_index.exists():
        return FileResponse(dist_index)
    raise HTTPException(
        status_code=404,
        detail="React build not found. Run 'cd frontend && npm run build' or use Vite dev server.",
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    state.ensure_initialized()
    models = state.available_models()
    ing, _, target_col, _ = state.active_df_and_schema()
    return {
        "status": "ok",
        "dataset_loaded": bool(ing and ing.success),
        "dataset_name": ing.source_name if ing else None,
        "dataset_fingerprint": state.active_dataset_fp,
        "target_column": target_col or "(Unlabeled)",
        "selected_model_key": state.selected_model_key,
        "available_models": [
            {
                "key": k,
                "model_id": b.model_id,
                "model_name": b.model_name,
                "version_tag": b.version_tag,
                "is_custom_session": b.is_custom_session,
                "is_optimized": b.is_optimized,
            }
            for k, b in models.items()
        ],
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    ing, df, target_col, schema = state.active_df_and_schema()
    models = state.available_models()
    active = state.active_model()

    if df is None or schema is None or ing is None:
        return {
            "responsible_ai_notice": RESPONSIBLE_AI_NOTICE,
            "dataset_loaded": False,
            "errors": ing.errors if ing else ["No dataset loaded."],
        }

    overview = compute_workforce_overview(df, target_col=target_col)
    return {
        "responsible_ai_notice": RESPONSIBLE_AI_NOTICE,
        "dataset_loaded": True,
        "source_mode": state.dataset_source_mode,
        "source_name": ing.source_name,
        "columns": list(df.columns),
        "target_column": target_col or "(Unlabeled)",
        "dataset_fingerprint": state.active_dataset_fp,
        "snapshot": {
            "raw_rows": schema.row_count,
            "deduplicated_rows": schema.row_count - schema.duplicate_row_count,
            "duplicate_rows": schema.duplicate_row_count,
            "col_count": schema.col_count,
            "retained_count": overview.retained_count,
            "attrition_count": overview.attrition_count,
            "attrition_rate": overview.attrition_rate,
            "loaded_models_count": len(models),
        },
        "readiness": {
            "can_explore": schema.can_explore,
            "can_predict": schema.can_predict,
            "can_train": schema.can_train,
            "can_monitor": schema.can_monitor,
            "is_labeled": schema.is_labeled,
            "numerical_columns": schema.numerical_columns,
            "categorical_columns": schema.categorical_columns,
            "identifier_columns_detected": schema.identifier_columns_detected,
            "actionable_messages": schema.actionable_messages,
        },
        "active_model": active.to_metadata_dict() if active else None,
        "supported_model_types": SUPPORTED_MODEL_TYPES,
    }


@app.post("/api/dataset/reload")
def reload_original_dataset() -> dict[str, Any]:
    state.ensure_initialized()
    res = load_original_dataset()
    if not res.success:
        raise HTTPException(status_code=500, detail="; ".join(res.errors))
    state.dataset_source_mode = "Original Dataset"
    state.ingestion_result = res
    state.active_dataset_fp = res.dataset_fingerprint
    state.target_column = ORIGINAL_TARGET_COL
    state.local_explanation = None
    return get_overview()


@app.post("/api/dataset/upload")
async def upload_custom_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    state.ensure_initialized()
    raw_bytes = await file.read()
    res = load_csv_bytes(raw_bytes, source_name=file.filename or "uploaded.csv")
    if not res.success or res.df is None:
        raise HTTPException(status_code=400, detail="; ".join(res.errors))

    state.dataset_source_mode = "Custom CSV Upload"
    if res.dataset_fingerprint != state.active_dataset_fp:
        state.ingestion_result = res
        state.active_dataset_fp = res.dataset_fingerprint
        state.local_explanation = None
        if ORIGINAL_TARGET_COL in res.df.columns:
            state.target_column = ORIGINAL_TARGET_COL
        else:
            state.target_column = "(Unlabeled)"
    return get_overview()


@app.post("/api/dataset/target")
def set_target_column(req: TargetUpdateRequest) -> dict[str, Any]:
    _, df, _, _ = state.active_df_and_schema()
    if df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")
    if req.target_column != "(Unlabeled)" and req.target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{req.target_column}' not found.")
    state.target_column = req.target_column
    state.local_explanation = None
    return get_overview()


@app.get("/api/explorer")
def get_explorer(
    department: str | None = Query(default=None),
    salary: str | None = Query(default=None),
) -> dict[str, Any]:
    _, df, target_col, schema = state.active_df_and_schema()
    if df is None or schema is None:
        raise HTTPException(status_code=400, detail="No valid dataset loaded.")

    filter_options = _get_filter_options(df)
    filtered = _apply_analytics_filters(df, department=department, salary=salary)
    summary = compute_dataset_summary(filtered, schema.numerical_columns, schema.categorical_columns)
    corr = compute_correlation_matrix(filtered, schema.numerical_columns)
    target_breakdown = (
        _df_to_records(compute_target_breakdown(filtered, target_col))
        if (target_col and target_col in filtered.columns)
        else []
    )
    safe_cols = [c for c in filtered.columns if c not in schema.identifier_columns_detected]
    return {
        "row_count": summary.row_count,
        "col_count": summary.col_count,
        "duplicate_rows": summary.duplicate_rows,
        "total_missing_cells": summary.total_missing_cells,
        "missing_pct": summary.missing_pct,
        "target_column": target_col,
        "target_breakdown": target_breakdown,
        "numeric_summary": _df_to_records(summary.numeric_summary),
        "categorical_summary": _df_to_records(summary.categorical_summary),
        "correlation": {
            "columns": list(corr.columns),
            "matrix": _json_safe(corr.values.tolist()) if not corr.empty else [],
        },
        "preview_columns": safe_cols,
        "preview_rows": _df_to_records(filtered[safe_cols].head(20)),
        "filters": filter_options,
    }


@app.get("/api/quality")
def get_quality(
    department: str | None = Query(default=None),
    salary: str | None = Query(default=None),
) -> dict[str, Any]:
    _, df, target_col, schema = state.active_df_and_schema()
    if df is None or schema is None:
        raise HTTPException(status_code=400, detail="No valid dataset loaded.")
    filtered = _apply_analytics_filters(df, department=department, salary=salary)
    if filtered.empty:
        return {
            "row_count": 0,
            "duplicate_columns": schema.duplicate_columns,
            "duplicate_rows": 0,
            "identifier_columns_detected": schema.identifier_columns_detected,
            "missing_by_column": [],
            "actionable_messages": ["No rows match the active filter."],
            "is_valid_tabular": schema.is_valid_tabular,
        }
    summary = compute_dataset_summary(filtered, schema.numerical_columns, schema.categorical_columns)
    f_schema = validate_dataset_schema(
        filtered,
        target_col=target_col,
        duplicate_columns=schema.duplicate_columns,
    )
    return {
        "row_count": summary.row_count,
        "duplicate_columns": f_schema.duplicate_columns,
        "duplicate_rows": summary.duplicate_rows,
        "identifier_columns_detected": f_schema.identifier_columns_detected,
        "missing_by_column": _df_to_records(summary.missing_by_column),
        "actionable_messages": schema.actionable_messages,
        "is_valid_tabular": f_schema.is_valid_tabular,
    }


@app.post("/api/models/select")
def select_model(req: ModelSelectRequest) -> dict[str, Any]:
    models = state.available_models()
    if req.model_key not in models:
        raise HTTPException(status_code=404, detail=f"Model '{req.model_key}' not found.")
    state.selected_model_key = req.model_key
    state.local_explanation = None
    return get_overview()


@app.get("/api/models/comparison")
def get_model_comparison() -> dict[str, Any]:
    models = list(state.available_models().values())
    comp_df = compare_models(models)
    return {
        "models": _df_to_records(comp_df),
        "details": [b.to_metadata_dict() for b in models],
    }


@app.post("/api/models/train")
def train_model(req: TrainRequest) -> dict[str, Any]:
    _, df, target_col, schema = state.active_df_and_schema()
    if df is None or schema is None or not schema.can_train or target_col is None:
        raise HTTPException(
            status_code=400,
            detail="Training requires a valid labeled dataset with a binary target column.",
        )
    if not req.feature_cols:
        raise HTTPException(status_code=400, detail="Select at least one feature column.")

    is_filtered = bool(
        (req.department and req.department != "All")
        or (req.salary and req.salary != "All")
    )
    train_df = _apply_analytics_filters(df, department=req.department, salary=req.salary)
    if len(train_df) < 10:
        raise HTTPException(
            status_code=400,
            detail=f"Filtered dataset has only {len(train_df)} row(s). At least 10 rows are required for training.",
        )
    f_schema = validate_dataset_schema(train_df, target_col=target_col)
    if not f_schema.can_train:
        raise HTTPException(
            status_code=400,
            detail="Filtered slice does not have 2 valid target classes for binary training. Clear filters or widen selection.",
        )

    is_original = (
        not is_filtered
        and state.dataset_source_mode == "Original Dataset"
        and set(req.feature_cols) == set(ORIGINAL_FEATURE_COLS)
        and target_col == ORIGINAL_TARGET_COL
    )
    try:
        bundle, X_tr, X_te, y_tr, y_te = train_model_pipeline(
            df=train_df,
            feature_cols=req.feature_cols,
            target_col=target_col,
            model_type=req.model_type,
            test_size=req.test_size,
            cv_folds=req.cv_folds,
            random_state=RANDOM_STATE,
            use_class_weight=req.use_class_weight,
            version_tag=f"session-{req.model_type}",
            is_custom_session=not is_original,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    state.last_train_split = (bundle, X_tr, X_te, y_tr, y_te)
    if is_original:
        state.baseline_bundle = bundle
        state.selected_model_key = "baseline"
    else:
        state.custom_bundles[bundle.model_id] = bundle
        state.selected_model_key = f"custom:{bundle.model_id}"

    return {
        "message": f"Trained {bundle.model_name} (Test F1: {bundle.metrics.f1:.4f}). Protected disk artifacts untouched.",
        "model": bundle.to_metadata_dict(),
        "selected_model_key": state.selected_model_key,
    }


@app.post("/api/models/optimize")
def optimize_model(req: OptimizeRequest) -> dict[str, Any]:
    if state.last_train_split is None:
        raise HTTPException(
            status_code=400,
            detail="Train a baseline model first so the exact train/test split is preserved.",
        )
    base_b, X_tr, X_te, y_tr, y_te = state.last_train_split
    try:
        opt_b, summary = optimize_model_pipeline(
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            feature_cols=base_b.feature_cols,
            numerical_cols=base_b.numerical_cols,
            categorical_cols=base_b.categorical_cols,
            target_col=base_b.target_col,
            target_mapping=base_b.target_mapping,
            dataset_fingerprint=base_b.dataset_fingerprint,
            model_type=base_b.model_type,
            n_iter=req.n_iter,
            cv_folds=req.cv_folds,
            random_state=RANDOM_STATE,
            version_tag=f"opt-{base_b.model_type}",
            is_custom_session=base_b.is_custom_session,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not base_b.is_custom_session:
        state.optimized_bundle = opt_b
        state.selected_model_key = "optimized"
    else:
        state.custom_bundles[opt_b.model_id] = opt_b
        state.selected_model_key = f"custom:{opt_b.model_id}"

    return {
        "message": f"Optimization complete (Test F1: {opt_b.metrics.f1:.4f}).",
        "model": opt_b.to_metadata_dict(),
        "search_summary": _json_safe(summary),
        "selected_model_key": state.selected_model_key,
    }


@app.post("/api/predict/batch")
def predict_batch(req: BatchPredictRequest) -> dict[str, Any]:
    bundle = state.active_model()
    if bundle is None:
        raise HTTPException(status_code=400, detail="No active model loaded.")
    _, df, _, schema = state.active_df_and_schema()
    if df is None or schema is None or not schema.can_predict:
        raise HTTPException(
            status_code=400,
            detail="Current dataset is incompatible with the active model. "
            + (" ".join(schema.actionable_messages) if schema else ""),
        )
    filtered = _apply_analytics_filters(df, department=req.department, salary=req.salary)
    if filtered.empty:
        raise HTTPException(status_code=400, detail="No rows match the active filter.")
    summary, _, _ = predict_attrition_batch(bundle, filtered, threshold=req.threshold)
    return {
        "total_records": summary.total_records,
        "predicted_positive_count": summary.predicted_positive_count,
        "predicted_negative_count": summary.predicted_negative_count,
        "predicted_positive_rate": summary.predicted_positive_rate,
        "mean_probability": summary.mean_probability,
        "probability_bins": _df_to_records(summary.probability_bins),
        "model_version": summary.model_version,
        "notice": summary.notice,
    }


@app.get("/api/predict/sample-record/{row_index}")
def get_sample_record(
    row_index: int,
    department: str | None = Query(default=None),
    salary: str | None = Query(default=None),
) -> dict[str, Any]:
    bundle = state.active_model()
    if bundle is None:
        raise HTTPException(status_code=400, detail="No active model loaded.")
    _, df, _, _ = state.active_df_and_schema()
    if df is None or not all(c in df.columns for c in bundle.feature_cols):
        return {
            "record": {c: 0 for c in bundle.feature_cols},
            "options": {},
            "max_index": 0,
        }
    filtered = _apply_analytics_filters(df, department=department, salary=salary)
    source = filtered if not filtered.empty else df
    idx = max(0, min(row_index, len(source) - 1))
    record = {c: _json_safe(source[c].iloc[idx]) for c in bundle.feature_cols}
    options = {
        c: sorted(df[c].dropna().astype(str).unique().tolist())
        for c in bundle.categorical_cols
        if c in df.columns
    }
    return {"record": record, "options": options, "max_index": len(source) - 1}


@app.post("/api/predict/single")
def predict_single(req: SinglePredictRequest) -> dict[str, Any]:
    bundle = state.active_model()
    if bundle is None:
        raise HTTPException(status_code=400, detail="No active model loaded.")
    res = predict_single_record(bundle, req.record, threshold=req.threshold)
    return {
        "predicted_label": res.predicted_label,
        "predicted_probability": res.predicted_probability,
        "risk_band": res.risk_band,
        "threshold_used": res.threshold_used,
        "model_version": res.model_version,
        "notice": res.notice,
    }


@app.post("/api/explain/global")
def explain_global(req: GlobalExplainRequest) -> dict[str, Any]:
    bundle = state.active_model()
    _, df, target_col, schema = state.active_df_and_schema()
    if bundle is None or df is None or schema is None or not schema.can_predict:
        raise HTTPException(
            status_code=400,
            detail="Load a schema-compatible dataset and active model first.",
        )

    filtered = _apply_analytics_filters(df, department=req.department, salary=req.salary)
    if filtered.empty:
        raise HTTPException(status_code=400, detail="No rows match the active filter.")

    dept_key = req.department or "All"
    sal_key = req.salary or "All"
    cache_key = f"{bundle.model_fingerprint}:{state.active_dataset_fp}:{dept_key}:{sal_key}:{req.max_samples}"
    cached = state.global_explanations.get(cache_key)
    if cached is None:
        y_series = None
        if target_col and target_col in filtered.columns and schema.target_validation and schema.target_validation.is_valid:
            y_series = filtered[target_col].map(schema.target_validation.mapping)
        cached = compute_global_explanation(bundle, filtered, y_sample=y_series, max_samples=req.max_samples)
        state.global_explanations[cache_key] = cached

    return {
        "method_used": cached.method_used,
        "importance": _df_to_records(cached.importance_df),
        "fallback_reason": cached.fallback_reason,
        "disclaimer": cached.disclaimer,
        "cache_key": cached.cache_key,
    }


@app.post("/api/explain/local")
def explain_local(req: LocalExplainRequest) -> dict[str, Any]:
    bundle = state.active_model()
    _, df, _, schema = state.active_df_and_schema()
    if bundle is None or df is None or schema is None or not schema.can_predict:
        raise HTTPException(
            status_code=400,
            detail="Load a schema-compatible dataset and active model first.",
        )
    filtered = _apply_analytics_filters(df, department=req.department, salary=req.salary)
    if filtered.empty:
        raise HTTPException(status_code=400, detail="No rows match the active filter.")
    idx = max(0, min(req.row_index, len(filtered) - 1))
    res = compute_local_explanation(bundle, filtered.iloc[[idx]])
    cache_key = f"{bundle.model_fingerprint}:{state.active_dataset_fp}:{req.department or 'All'}:{req.salary or 'All'}"
    state.local_explanation = (cache_key, idx, res)
    return {
        "row_index": idx,
        "method_used": res.method_used,
        "predicted_probability": res.predicted_probability,
        "base_value": res.base_value,
        "contributions": _df_to_records(res.contributions_df),
        "fallback_reason": res.fallback_reason,
        "disclaimer": res.disclaimer,
    }


@app.get("/api/analytics")
def get_workforce_analytics(
    group_col: str | None = Query(default=None),
    num_col: str | None = Query(default=None),
    department: str | None = Query(default=None),
    salary: str | None = Query(default=None),
) -> dict[str, Any]:
    _, df, target_col, schema = state.active_df_and_schema()
    if df is None or schema is None:
        raise HTTPException(status_code=400, detail="No valid dataset loaded.")

    filter_options = _get_filter_options(df)
    filtered = _apply_analytics_filters(df, department=department, salary=salary)
    overview = compute_workforce_overview(filtered, target_col=target_col)
    sel_cat = group_col if (group_col in schema.categorical_columns) else (
        schema.categorical_columns[0] if schema.categorical_columns else None
    )
    sel_num = num_col if (num_col in schema.numerical_columns) else (
        schema.numerical_columns[0] if schema.numerical_columns else None
    )

    group_summary = (
        _df_to_records(
            compute_group_summary(
                filtered, sel_cat, target_col=target_col, numeric_cols=schema.numerical_columns
            )
        )
        if sel_cat
        else []
    )
    num_comparison = (
        _df_to_records(compute_numerical_comparison(filtered, sel_num, target_col=target_col))
        if sel_num
        else []
    )

    histogram_bins: list[dict[str, Any]] = []
    if sel_num and sel_num in filtered.columns:
        vals = pd.to_numeric(filtered[sel_num], errors="coerce").dropna()
        if not vals.empty:
            counts, edges = np.histogram(vals, bins=12)
            for i in range(len(counts)):
                histogram_bins.append(
                    {
                        "range": f"{edges[i]:.2f}–{edges[i + 1]:.2f}",
                        "count": int(counts[i]),
                    }
                )

    return {
        "notice": overview.notice,
        "filters": filter_options,
        "overview": {
            "total_records": overview.total_records,
            "retained_count": overview.retained_count,
            "attrition_count": overview.attrition_count,
            "attrition_rate": overview.attrition_rate,
            "duplicate_rows": int(filtered.duplicated().sum()),
            "identifier_columns_excluded": overview.identifier_columns_excluded,
        },
        "categorical_columns": schema.categorical_columns,
        "numerical_columns": schema.numerical_columns,
        "selected_group_col": sel_cat,
        "selected_num_col": sel_num,
        "group_summary": group_summary,
        "numerical_comparison": num_comparison,
        "histogram_bins": histogram_bins,
    }


@app.post("/api/monitoring/run")
async def run_monitoring(
    file: UploadFile = File(...),
    department: str | None = Query(default=None),
    salary: str | None = Query(default=None),
) -> dict[str, Any]:
    _, df, target_col, _ = state.active_df_and_schema()
    ref_profile = load_reference_profile()
    if ref_profile is None and df is not None:
        from src.schema_validation import infer_column_types

        num_c, cat_c, _ = infer_column_types(df, exclude_cols=[target_col] if target_col else [])
        ref_profile = build_reference_profile(df, num_c + cat_c, num_c, cat_c, target_col=target_col)
        save_reference_profile(ref_profile)

    if ref_profile is None:
        raise HTTPException(status_code=400, detail="No reference profile available.")

    raw_bytes = await file.read()
    ing = load_csv_bytes(raw_bytes, source_name=file.filename or "batch.csv")
    if not ing.success or ing.df is None:
        raise HTTPException(status_code=400, detail="; ".join(ing.errors))

    batch_df = _apply_analytics_filters(ing.df, department=department, salary=salary)
    report = run_monitoring_check(
        batch_df, ref_profile, bundle=state.active_model(), target_col=target_col
    )
    save_monitoring_run(report)
    state.last_monitoring_report = report
    return _json_safe(report.to_dict())


@app.get("/api/monitoring/history")
def get_monitoring_history() -> dict[str, Any]:
    ref_profile = load_reference_profile()
    history, warn = load_monitoring_history()
    return {
        "reference_fingerprint": ref_profile.get("reference_fingerprint") if ref_profile else None,
        "reference_rows": ref_profile.get("row_count") if ref_profile else None,
        "warning": warn,
        "history": _json_safe(history),
        "last_report": _json_safe(state.last_monitoring_report.to_dict())
        if state.last_monitoring_report
        else None,
    }


@app.delete("/api/monitoring/latest")
def clear_latest_monitoring_report() -> dict[str, Any]:
    """Clear the active session's latest batch report while preserving aggregate history."""
    state.last_monitoring_report = None
    return {"cleared": True}


@app.get("/api/monitoring/export", response_class=PlainTextResponse)
def export_monitoring_csv() -> PlainTextResponse:
    history, _ = load_monitoring_history()
    csv_text = export_monitoring_summary_csv(history)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="monitoring_summary.csv"'},
    )


@app.get("/api/reports/summary")
def get_reports_summary() -> dict[str, Any]:
    models = list(state.available_models().values())
    md_report = generate_model_summary_markdown(models)
    doc_files = sorted(p.name for p in DOCS_DIR.glob("*.md")) if DOCS_DIR.exists() else []
    return {
        "markdown": md_report,
        "docs": doc_files,
    }


@app.get("/api/reports/doc/{doc_name}")
def get_doc_content(doc_name: str) -> dict[str, str]:
    safe_name = Path(doc_name).name
    doc_path = DOCS_DIR / safe_name
    if not doc_path.exists() or doc_path.suffix.lower() != ".md":
        raise HTTPException(status_code=404, detail="Documentation file not found.")
    return {
        "name": safe_name,
        "content": doc_path.read_text(encoding="utf-8"),
    }


@app.get("/api/dashboard/executive")
def get_executive_dashboard(
    department: str | None = Query(default=None),
    salary: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return aggregate, privacy-safe executive HR dashboard datasets for the Overview."""
    from src.workforce_analytics import strip_identifier_columns

    _, df, target_col, schema = state.active_df_and_schema()
    if df is None or schema is None:
        raise HTTPException(status_code=400, detail="No valid dataset loaded.")

    clean_df, _ = strip_identifier_columns(df)
    filter_options = _get_filter_options(clean_df)
    filtered = _apply_analytics_filters(clean_df, department=department, salary=salary)

    ov = compute_workforce_overview(filtered, target_col=target_col)
    avg_hours = (
        round(float(pd.to_numeric(filtered["average_montly_hours"], errors="coerce").mean()), 1)
        if "average_montly_hours" in filtered.columns and not filtered.empty
        else None
    )
    avg_sat = (
        round(float(pd.to_numeric(filtered["satisfaction_level"], errors="coerce").mean()), 2)
        if "satisfaction_level" in filtered.columns and not filtered.empty
        else None
    )

    # 1. Attrition by Salary (lollipop)
    salary_lollipop: list[dict[str, Any]] = []
    if "salary" in filtered.columns:
        grp_sal = compute_group_summary(filtered, "salary", target_col=target_col)
        for row in _df_to_records(grp_sal):
            salary_lollipop.append(
                {
                    "label": row.get("salary", "Unknown"),
                    "count": row.get("attrition_count") if "attrition_count" in row else row.get("headcount", 0),
                    "headcount": row.get("headcount", 0),
                }
            )

    # 2. Attrition by Department (pie: top 4 + Other)
    dept_pie: list[dict[str, Any]] = []
    if "department" in filtered.columns:
        grp_dept = compute_group_summary(filtered, "department", target_col=target_col)
        dept_rows = _df_to_records(grp_dept)
        metric_key = "attrition_count" if (dept_rows and "attrition_count" in dept_rows[0]) else "headcount"
        sorted_depts = sorted(
            [r for r in dept_rows if r.get(metric_key) is not None],
            key=lambda r: float(r.get(metric_key, 0)) if isinstance(r.get(metric_key), (int, float)) else 0.0,
            reverse=True,
        )
        top_depts = sorted_depts[:4]
        other_sum = sum(int(r.get(metric_key) or 0) for r in sorted_depts[4:])
        for r in top_depts:
            dept_pie.append({"name": str(r["department"]), "value": int(r.get(metric_key) or 0)})
        if other_sum > 0:
            dept_pie.append({"name": "Other", "value": other_sum})

    # 3. Employees by Monthly Hours (histogram)
    hours_hist: list[dict[str, Any]] = []
    hist_col = "average_montly_hours" if "average_montly_hours" in filtered.columns else (
        schema.numerical_columns[0] if schema.numerical_columns else None
    )
    if hist_col and not filtered.empty:
        vals = pd.to_numeric(filtered[hist_col], errors="coerce").dropna()
        if not vals.empty:
            counts, edges = np.histogram(vals, bins=12)
            for i in range(len(counts)):
                hours_hist.append({"bin": f"{int(edges[i])}", "count": int(counts[i])})

    # 4. Department x Salary Heatmap Matrix (respecting n >= 5 suppression)
    heatmap_rows: list[dict[str, Any]] = []
    if (
        "department" in filtered.columns
        and "salary" in filtered.columns
        and target_col
        and target_col in filtered.columns
    ):
        from src.workforce_analytics import _normalized_binary_target

        y_norm = _normalized_binary_target(filtered, target_col)
        if y_norm is not None:
            work = filtered.copy()
            work["_y_bin"] = y_norm
            work = work.dropna(subset=["_y_bin"])
            work["department"] = work["department"].fillna("Missing").astype(str)
            work["salary"] = work["salary"].fillna("Missing").astype(str)
            ct_all = pd.crosstab(work["department"], work["salary"])
            ct_attr = pd.crosstab(
                work[work["_y_bin"] == 1]["department"],
                work[work["_y_bin"] == 1]["salary"],
            )
            for dept in sorted(ct_all.index.tolist())[:9]:
                row_obj: dict[str, Any] = {"department": dept}
                for sal in ("low", "medium", "high"):
                    n_cell = int(ct_all.loc[dept, sal]) if sal in ct_all.columns else 0
                    if n_cell < 5:
                        row_obj[sal] = None
                    else:
                        row_obj[sal] = (
                            int(ct_attr.loc[dept, sal])
                            if (dept in ct_attr.index and sal in ct_attr.columns)
                            else 0
                        )
                heatmap_rows.append(row_obj)

    # 5. Attrition by Tenure (time_spend_company horizontal bars)
    tenure_bars: list[dict[str, Any]] = []
    if "time_spend_company" in filtered.columns:
        grp_ten = compute_group_summary(filtered, "time_spend_company", target_col=target_col)
        for r in _df_to_records(grp_ten):
            val = r.get("attrition_count") if "attrition_count" in r else r.get("headcount")
            if val is not None:
                tenure_bars.append({"label": f"{r['time_spend_company']} yrs", "value": int(val)})
        tenure_bars.sort(key=lambda x: x["value"], reverse=True)

    # 6. Top 5 Departments: Retained vs Attrited Donut Rings
    dept_donuts: list[dict[str, Any]] = []
    if "department" in filtered.columns and target_col and target_col in filtered.columns:
        top5 = compute_group_summary(filtered, "department", target_col=target_col).head(5)
        for r in _df_to_records(top5):
            hc = int(r.get("headcount", 0))
            att = r.get("attrition_count")
            if att is not None:
                dept_donuts.append(
                    {
                        "name": str(r["department"]),
                        "total": hc,
                        "attrited": int(att),
                        "retained": max(0, hc - int(att)),
                    }
                )

    return {
        "filters": filter_options,
        "kpis": {
            "total_employees": ov.total_records,
            "active_employees": ov.retained_count,
            "total_attrition": ov.attrition_count,
            "attrition_rate": ov.attrition_rate,
            "avg_hours": avg_hours,
            "avg_satisfaction": avg_sat,
        },
        "salary_lollipop": salary_lollipop,
        "dept_pie": dept_pie,
        "hours_hist": hours_hist,
        "hours_hist_col": hist_col,
        "heatmap_rows": heatmap_rows,
        "tenure_bars": tenure_bars[:6],
        "dept_donuts": dept_donuts,
    }
