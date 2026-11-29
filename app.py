"""Employee Attrition Prediction & Responsible Workforce Analytics with SHAP Explainable AI."""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.artifact_manager import load_protected_model, save_protected_model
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
from src.data_ingestion import IngestionResult, load_csv_file, load_original_dataset
from src.explainability import compute_global_explanation, compute_local_explanation
from src.exploratory_analysis import (
    compute_correlation_matrix,
    compute_dataset_summary,
    compute_target_breakdown,
)
from src.model_comparison import compare_models
from src.model_evaluation import evaluate_classifier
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
from src.schema_validation import validate_dataset_schema
from src.workforce_analytics import (
    compute_group_summary,
    compute_numerical_comparison,
    compute_workforce_overview,
)

PAGES = [
    "Overview Dashboard",
    "Dataset Explorer",
    "Data Quality",
    "Model Training",
    "Model Evaluation",
    "Model Comparison",
    "Prediction Explorer",
    "Explainable AI",
    "Workforce Analytics",
    "Model Monitoring",
    "Reports & Documentation",
]

PALETTE_PRIMARY = "#1F6FEB"
PALETTE_ROSE = "#E879A9"
PALETTE_INDIGO = "#6366F1"
PALETTE_SKY = "#0EA5E9"
PALETTE_MUTED = "#64748B"
PALETTE_AMBER = "#D97706"
PALETTE_GREEN = "#16A34A"
PALETTE_RED = "#DC2626"
CHART_SEQUENCE = [PALETTE_PRIMARY, PALETTE_ROSE, PALETTE_INDIGO, PALETTE_SKY, PALETTE_MUTED]


def inject_custom_css() -> None:
    """Apply crisp, light-theme HR Analytics BI canvas, card, and typography styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F3F7FB;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }
        h1, h2, h3 {
            letter-spacing: -0.015em;
            color: #0F172A;
        }
        h1 { font-size: 1.8rem; font-weight: 700; margin-bottom: 0.2rem; }
        h2 { font-size: 1.2rem; font-weight: 650; margin-top: 1.25rem; margin-bottom: 0.5rem; }
        h3 { font-size: 1.02rem; font-weight: 650; margin-top: 1rem; margin-bottom: 0.4rem; }
        .page-subtitle {
            color: #475569;
            font-size: 0.94rem;
            margin-top: 0;
            margin-bottom: 1.15rem;
            line-height: 1.5;
        }
        .rai-callout {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #1F6FEB;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 1.25rem;
            color: #334155;
            font-size: 0.87rem;
            line-height: 1.45;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .rai-callout strong {
            color: #0F172A;
        }
        .status-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            text-transform: uppercase;
        }
        .status-healthy { background: #ECFDF5; color: #166534; border: 1px solid #BBF7D0; }
        .status-warning { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
        .status-critical { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
        .status-neutral { background: #EEF3F8; color: #334155; border: 1px solid #CBD5E1; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.72rem;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.65rem;
            color: #0F172A;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page title and concise purpose subtitle."""
    st.title(title)
    st.markdown(f'<p class="page-subtitle">{html.escape(subtitle)}</p>', unsafe_allow_html=True)


def render_responsible_notice(text: str = RESPONSIBLE_AI_NOTICE) -> None:
    """Render a calm, integrated Responsible AI & privacy notice."""
    st.markdown(
        f'<div class="rai-callout"><strong>Responsible Use:</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply clean, restrained chart styling for readability."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#0F172A", "size": 12},
        title={"font": {"size": 14, "color": "#0F172A"}, "x": 0.01},
        margin={"l": 20, "r": 20, "t": 46, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", zeroline=False)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1", zeroline=False)
    return fig


def init_session_state() -> None:
    """Initialize required session-state keys without triggering heavy work."""
    defaults: dict[str, Any] = {
        "dataset_source_mode": "Original Dataset",
        "ingestion_result": None,
        "active_dataset_fp": None,
        "target_column": ORIGINAL_TARGET_COL,
        "baseline_bundle": None,
        "optimized_bundle": None,
        "custom_bundles": {},
        "selected_model_key": "optimized",
        "last_train_split": None,
        "global_explanations": {},
        "local_explanation": None,
        "last_monitoring_report": None,
        "last_monitoring_error": None,
        "artifacts_initialized": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if not st.session_state["artifacts_initialized"]:
        base_res = load_protected_model("baseline")
        opt_res = load_protected_model("optimized")
        st.session_state["baseline_load_status"] = base_res
        st.session_state["optimized_load_status"] = opt_res
        if base_res.bundle is not None:
            st.session_state["baseline_bundle"] = base_res.bundle
        if opt_res.bundle is not None:
            st.session_state["optimized_bundle"] = opt_res.bundle
        if opt_res.bundle is None and base_res.bundle is not None:
            st.session_state["selected_model_key"] = "baseline"
        st.session_state["artifacts_initialized"] = True

    if st.session_state["ingestion_result"] is None:
        orig = load_original_dataset()
        st.session_state["ingestion_result"] = orig
        if orig.success:
            st.session_state["active_dataset_fp"] = orig.dataset_fingerprint


def get_available_models() -> dict[str, TrainedModelBundle]:
    """Return all currently loaded baseline, optimized, and custom session models."""
    models: dict[str, TrainedModelBundle] = {}
    if st.session_state.get("baseline_bundle") is not None:
        models["baseline"] = st.session_state["baseline_bundle"]
    if st.session_state.get("optimized_bundle") is not None:
        models["optimized"] = st.session_state["optimized_bundle"]
    for k, b in st.session_state.get("custom_bundles", {}).items():
        models[f"custom:{k}"] = b
    return models


def get_active_model() -> TrainedModelBundle | None:
    """Return the currently selected TrainedModelBundle or None."""
    models = get_available_models()
    key = st.session_state.get("selected_model_key")
    if key in models:
        return models[key]
    return next(iter(models.values()), None)


def render_sidebar() -> str:
    """Render navigation, dataset source selector, and active model selector."""
    with st.sidebar:
        st.header("Workforce Analytics")
        st.caption("Attrition Prediction & SHAP Explainability")
        page = st.radio("Navigation", PAGES, key="nav_page")

        st.divider()
        st.subheader("Active Dataset")
        source_mode = st.radio(
            "Dataset Source",
            ["Original Dataset", "Custom CSV Upload"],
            key="dataset_source_mode",
        )

        if source_mode == "Original Dataset":
            if st.button("Reload Original Dataset", width="stretch"):
                res = load_original_dataset()
                st.session_state["ingestion_result"] = res
                if res.success:
                    st.session_state["active_dataset_fp"] = res.dataset_fingerprint
                    st.session_state["target_column"] = ORIGINAL_TARGET_COL
                    st.session_state["local_explanation"] = None
        else:
            uploaded = st.file_uploader("Upload CSV file", type=["csv"], key="sidebar_csv_upload")
            if uploaded is not None:
                res = load_csv_file(uploaded)
                if res.success:
                    if res.dataset_fingerprint != st.session_state.get("active_dataset_fp"):
                        st.session_state["ingestion_result"] = res
                        st.session_state["active_dataset_fp"] = res.dataset_fingerprint
                        st.session_state["local_explanation"] = None
                        if ORIGINAL_TARGET_COL not in res.df.columns:
                            st.session_state["target_column"] = "(Unlabeled)"
                else:
                    for err in res.errors:
                        st.error(err)

        ing: IngestionResult | None = st.session_state.get("ingestion_result")
        if ing and ing.success and ing.df is not None:
            st.caption(f"Loaded: **{ing.source_name}** ({ing.row_count:,} rows × {ing.col_count} cols)")
            target_options = ["(Unlabeled)"] + list(ing.df.columns)
            current_target = st.session_state.get("target_column", "(Unlabeled)")
            if current_target not in target_options:
                current_target = "(Unlabeled)"
            st.session_state["target_column"] = st.selectbox(
                "Target Column",
                target_options,
                index=target_options.index(current_target),
                help="Select the binary attrition label column, or '(Unlabeled)' for unlabeled data.",
            )

        st.divider()
        st.subheader("Active Model")
        models = get_available_models()
        if models:
            keys = list(models.keys())
            cur_key = st.session_state.get("selected_model_key")
            idx = keys.index(cur_key) if cur_key in keys else 0
            st.session_state["selected_model_key"] = st.selectbox(
                "Select Model",
                keys,
                index=idx,
                format_func=lambda k: f"{models[k].model_name} [{models[k].version_tag}]",
            )
        else:
            st.warning("No trained models loaded. Train one in Model Training.")

    return page


def get_active_df_and_schema():
    """Return (IngestionResult, DataFrame, target_col_or_None, SchemaValidationReport)."""
    ing: IngestionResult | None = st.session_state.get("ingestion_result")
    if ing is None or not ing.success or ing.df is None:
        return ing, None, None, None

    target_sel = st.session_state.get("target_column")
    target_col = None if target_sel in (None, "(Unlabeled)") else target_sel

    active_model = get_active_model()
    req_features = active_model.feature_cols if active_model else None
    exp_num = active_model.numerical_cols if active_model else None

    schema = validate_dataset_schema(
        ing.df,
        target_col=target_col,
        required_features=req_features,
        expected_numerical=exp_num,
        duplicate_columns=ing.duplicate_columns,
    )
    return ing, ing.df, target_col, schema


def render_overview(df: pd.DataFrame | None, target_col: str | None, schema) -> None:
    render_page_header(
        "Overview Dashboard",
        "Dataset readiness, workflow eligibility, and active model performance at a glance.",
    )
    render_responsible_notice()

    if df is None or schema is None:
        st.error("No valid dataset loaded. Select or upload a valid CSV in the sidebar.")
        return

    models = get_available_models()
    active_model = get_active_model()

    overview = compute_workforce_overview(df, target_col=target_col)
    st.subheader("Workforce & Dataset Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Employees (Raw)", f"{overview.total_records:,}")
    c2.metric(
        "Active Employees",
        f"{overview.retained_count:,}" if overview.retained_count is not None else "Unlabeled",
    )
    c3.metric(
        "Total Attrition",
        f"{overview.attrition_count:,}" if overview.attrition_count is not None else "Unlabeled",
    )
    c4.metric(
        "Attrition Rate",
        f"{overview.attrition_rate * 100:.2f}%" if overview.attrition_rate is not None else f"{len(models)} Models",
    )
    st.caption(
        f"Raw rows: {schema.row_count:,} | Deduplicated: {schema.row_count - schema.duplicate_row_count:,} | "
        f"Loaded models: {len(models)} | Target: `{target_col}`." if target_col else
        f"Raw rows: {schema.row_count:,} | Deduplicated: {schema.row_count - schema.duplicate_row_count:,} | "
        f"Loaded models: {len(models)} | Dataset is currently unlabeled."
    )

    with st.container(border=True):
        st.subheader("Workflow Readiness")
        readiness_df = pd.DataFrame(
            [
                {
                    "Workflow": "Exploratory Analysis",
                    "Status": "Ready" if schema.can_explore else "Blocked",
                    "Scope": "Tabular summaries, correlations, and distributions",
                },
                {
                    "Workflow": "Saved Model Prediction",
                    "Status": "Ready" if schema.can_predict else "Incompatible",
                    "Scope": "Batch scoring & demonstration record prediction",
                },
                {
                    "Workflow": "Custom Model Training",
                    "Status": "Ready" if schema.can_train else "Needs Binary Label",
                    "Scope": "Session-isolated pipeline training on labeled data",
                },
                {
                    "Workflow": "Drift Monitoring",
                    "Status": "Ready" if schema.can_monitor else "Incompatible",
                    "Scope": "PSI, KS, categorical shift, and aggregate history",
                },
            ]
        )
        st.dataframe(readiness_df, width="stretch", hide_index=True)

    if schema.actionable_messages:
        with st.expander("Schema & Compatibility Notes", expanded=not schema.can_predict):
            for msg in schema.actionable_messages:
                st.write(f"- {msg}")

    if active_model:
        st.subheader(f"Active Model: {active_model.model_name} ({active_model.version_tag})")
        m = active_model.metrics
        perf_df = pd.DataFrame(
            [
                {
                    "Accuracy": f"{m.accuracy:.4f}",
                    "Precision": f"{m.precision:.4f}",
                    "Recall": f"{m.recall:.4f}",
                    "F1 Score": f"{m.f1:.4f}",
                    "ROC-AUC": f"{m.roc_auc:.4f}" if m.roc_auc is not None else "N/A",
                    "PR-AUC": f"{m.pr_auc:.4f}" if m.pr_auc is not None else "N/A",
                    "Test Support": f"{m.support:,}",
                }
            ]
        )
        st.dataframe(perf_df, width="stretch", hide_index=True)
        st.caption(
            f"Evaluated on {active_model.test_size:,} held-out test rows "
            f"(trained on {active_model.train_size:,} rows)."
        )


def render_dataset_explorer(df: pd.DataFrame | None, target_col: str | None, schema) -> None:
    render_page_header(
        "Dataset Explorer",
        "Inspect distributions, summary statistics, correlations, and class balance.",
    )
    if df is None or schema is None:
        st.warning("Upload or load a valid CSV dataset to explore.")
        return

    summary = compute_dataset_summary(df, schema.numerical_columns, schema.categorical_columns)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", f"{summary.row_count:,}")
    c2.metric("Columns", f"{summary.col_count}")
    c3.metric("Duplicate Rows", f"{summary.duplicate_rows:,}")
    c4.metric("Missing Cells", f"{summary.total_missing_cells:,} ({summary.missing_pct}%)")

    if target_col and target_col in df.columns:
        st.subheader(f"Target Distribution: {target_col}")
        t_df = compute_target_breakdown(df, target_col)
        t_df[target_col] = t_df[target_col].astype(str)
        fig = px.bar(
            t_df,
            x=target_col,
            y="count",
            text="percentage",
            title=f"Class Balance ({target_col})",
            color_discrete_sequence=[PALETTE_PRIMARY],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_plotly_fig(fig, height=320), width="stretch")

    col_num, col_cat = st.columns([3, 2])
    with col_num:
        st.subheader("Numerical Summary")
        if not summary.numeric_summary.empty:
            st.dataframe(summary.numeric_summary, width="stretch", hide_index=True)
        else:
            st.info("No numerical columns detected.")
    with col_cat:
        st.subheader("Categorical Summary")
        if not summary.categorical_summary.empty:
            st.dataframe(summary.categorical_summary, width="stretch", hide_index=True)
        else:
            st.info("No categorical columns detected.")

    corr = compute_correlation_matrix(df, schema.numerical_columns)
    if not corr.empty:
        st.subheader("Numerical Correlation Matrix")
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale=[[0.0, PALETTE_ROSE], [0.5, "#FFFFFF"], [1.0, PALETTE_PRIMARY]],
            zmin=-1,
            zmax=1,
            title="Pearson Correlation Across Numerical Features",
        )
        st.plotly_chart(style_plotly_fig(fig_corr, height=440), width="stretch")

    st.subheader("Sample Preview (First 20 Rows, Identifiers Hidden)")
    safe_cols = [c for c in df.columns if c not in schema.identifier_columns_detected]
    st.dataframe(df[safe_cols].head(20), width="stretch", hide_index=True)


def render_data_quality(df: pd.DataFrame | None, schema) -> None:
    render_page_header(
        "Data Quality",
        "Check column completeness, duplicate records, identifier flags, and model schema compatibility.",
    )
    if df is None or schema is None:
        st.warning("No dataset loaded.")
        return

    summary = compute_dataset_summary(df, schema.numerical_columns, schema.categorical_columns)
    c1, c2, c3 = st.columns(3)
    c1.metric("Duplicate Columns", len(schema.duplicate_columns))
    c2.metric("Duplicate Rows", f"{summary.duplicate_rows:,}")
    c3.metric("Identifier Columns Flagged", len(schema.identifier_columns_detected))

    st.subheader("Column-Level Completeness & Types")
    st.dataframe(summary.missing_by_column, width="stretch", hide_index=True)

    if schema.actionable_messages:
        st.subheader("Schema & Quality Findings")
        for msg in schema.actionable_messages:
            st.warning(msg)
    else:
        st.success("No structural schema issues detected.")


def render_model_training(df: pd.DataFrame | None, target_col: str | None, schema) -> None:
    render_page_header(
        "Model Training",
        "Train leakage-free classification pipelines and run bounded hyperparameter search on the training split.",
    )
    if df is None or schema is None:
        st.warning("Load a valid labeled dataset first.")
        return

    if not schema.can_train or target_col is None:
        st.error(
            "Training requires a valid binary target column. "
            "Select a binary target column in the sidebar to enable training."
        )
        return

    st.subheader("1. Feature & Split Configuration")
    available_features = [c for c in schema.numerical_columns + schema.categorical_columns if c != target_col]
    selected_features = st.multiselect(
        "Select Feature Columns",
        options=available_features,
        default=available_features,
    )

    col1, col2, col3 = st.columns(3)
    model_type = col1.selectbox(
        "Algorithm",
        list(SUPPORTED_MODEL_TYPES.keys()),
        format_func=lambda k: SUPPORTED_MODEL_TYPES[k],
    )
    test_size = col2.slider("Held-out Test Split", 0.1, 0.4, DEFAULT_TEST_SIZE, 0.05)
    cv_folds = col3.slider("Cross-Validation Folds (Train Only)", 2, 10, DEFAULT_CV_FOLDS, 1)
    use_cw = st.checkbox("Use balanced class weights", value=True)

    is_original = (
        st.session_state.get("dataset_source_mode") == "Original Dataset"
        and set(selected_features) == set(ORIGINAL_FEATURE_COLS)
        and target_col == ORIGINAL_TARGET_COL
    )

    st.subheader("2. Train Baseline Model")
    if st.button("Train Baseline Model", type="primary"):
        if not selected_features:
            st.error("Select at least one feature column.")
        else:
            with st.spinner("Training leakage-free pipeline on training split..."):
                try:
                    bundle, X_tr, X_te, y_tr, y_te = train_model_pipeline(
                        df=df,
                        feature_cols=selected_features,
                        target_col=target_col,
                        model_type=model_type,
                        test_size=test_size,
                        cv_folds=cv_folds,
                        random_state=RANDOM_STATE,
                        use_class_weight=use_cw,
                        version_tag=f"session-{model_type}",
                        is_custom_session=not is_original,
                    )
                    st.session_state["last_train_split"] = (bundle, X_tr, X_te, y_tr, y_te)
                    if is_original:
                        st.session_state["baseline_bundle"] = bundle
                        st.session_state["selected_model_key"] = "baseline"
                    else:
                        st.session_state["custom_bundles"][bundle.model_id] = bundle
                        st.session_state["selected_model_key"] = f"custom:{bundle.model_id}"
                    st.success(
                        f"Trained {bundle.model_name} (Held-out Test F1: {bundle.metrics.f1:.4f}). "
                        "Protected disk artifacts were not modified."
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Training failed: {exc}")

    st.divider()
    st.subheader("3. Bounded Hyperparameter Optimization")
    st.caption("RandomizedSearchCV runs strictly on X_train; X_test remains untouched until final evaluation.")
    n_iter = st.slider("Optimization Search Iterations", 3, 15, 6, 1)
    if st.button("Run Optimization on Training Split"):
        split_data = st.session_state.get("last_train_split")
        if split_data is None:
            st.warning("Train a baseline model above first so the exact train/test split is preserved.")
        else:
            base_b, X_tr, X_te, y_tr, y_te = split_data
            with st.spinner("Running bounded RandomizedSearchCV strictly on training data..."):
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
                        n_iter=n_iter,
                        cv_folds=min(cv_folds, 5),
                        random_state=RANDOM_STATE,
                        version_tag=f"opt-{base_b.model_type}",
                        is_custom_session=base_b.is_custom_session,
                    )
                    if not base_b.is_custom_session:
                        st.session_state["optimized_bundle"] = opt_b
                        st.session_state["selected_model_key"] = "optimized"
                    else:
                        st.session_state["custom_bundles"][opt_b.model_id] = opt_b
                        st.session_state["selected_model_key"] = f"custom:{opt_b.model_id}"
                    st.success(f"Optimization complete. Held-out Test F1: {opt_b.metrics.f1:.4f}")
                    st.json(summary)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Optimization failed: {exc}")

    if is_original:
        st.divider()
        st.subheader("4. Protected Artifact Persistence")
        confirm_overwrite = st.checkbox(
            "I confirm I want to overwrite the protected baseline/optimized model artifact on disk.",
            value=False,
        )
        c_a, c_b = st.columns(2)
        if c_a.button("Save Session Baseline to Protected Slot", disabled=not confirm_overwrite):
            b = st.session_state.get("baseline_bundle")
            if b is not None and not b.is_custom_session:
                path, h = save_protected_model(b, "baseline", overwrite=True)
                st.success(f"Saved baseline artifact ({path.name}, SHA256: {h[:12]}...).")
        if c_b.button("Save Session Optimized to Protected Slot", disabled=not confirm_overwrite):
            b = st.session_state.get("optimized_bundle")
            if b is not None and not b.is_custom_session:
                path, h = save_protected_model(b, "optimized", overwrite=True)
                st.success(f"Saved optimized artifact ({path.name}, SHA256: {h[:12]}...).")


def render_model_evaluation(df: pd.DataFrame | None, target_col: str | None) -> None:
    render_page_header(
        "Model Evaluation",
        "Inspect held-out classification metrics, confusion matrix, and optional dataset re-evaluation.",
    )
    bundle = get_active_model()
    if bundle is None:
        st.warning("No active model available. Train or load a model first.")
        return

    m = bundle.metrics
    st.subheader(f"Held-out Test Metrics: {bundle.model_name} ({bundle.version_tag})")
    metrics_table = pd.DataFrame(
        [
            {"Metric": "Accuracy", "Value": f"{m.accuracy:.4f}", "Notes": "Overall correct predictions"},
            {"Metric": "Precision", "Value": f"{m.precision:.4f}", "Notes": "Positive predictive value"},
            {"Metric": "Recall", "Value": f"{m.recall:.4f}", "Notes": "True positive rate (sensitivity)"},
            {"Metric": "F1 Score", "Value": f"{m.f1:.4f}", "Notes": "Harmonic mean of precision and recall"},
            {
                "Metric": "ROC-AUC",
                "Value": f"{m.roc_auc:.4f}" if m.roc_auc is not None else "N/A",
                "Notes": "Ranking discrimination across thresholds",
            },
            {
                "Metric": "PR-AUC",
                "Value": f"{m.pr_auc:.4f}" if m.pr_auc is not None else "N/A",
                "Notes": "Precision-recall area (informative under imbalance)",
            },
        ]
    )

    col_tbl, col_cm = st.columns([1, 1])
    with col_tbl:
        st.dataframe(metrics_table, width="stretch", hide_index=True)
        st.caption(
            f"Test support: {m.support:,} rows | Observed positive rate: {m.positive_rate_true * 100:.2f}% | "
            f"Predicted positive rate: {m.positive_rate_pred * 100:.2f}%."
        )
    with col_cm:
        cm_df = pd.DataFrame(
            m.confusion_matrix,
            index=["Actual 0 (Retained)", "Actual 1 (Attrited)"],
            columns=["Pred 0", "Pred 1"],
        )
        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            color_continuous_scale=[[0, "#F8FAFC"], [1, PALETTE_PRIMARY]],
            title="Confusion Matrix (Held-out Test Split)",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_cm, height=320), width="stretch")

    if df is not None and target_col and target_col in df.columns:
        if all(c in df.columns for c in bundle.feature_cols):
            st.divider()
            if st.button("Evaluate Active Model on Currently Loaded Dataset"):
                from src.data_preprocessing import prepare_features_and_target

                try:
                    X_cur, y_cur, _ = prepare_features_and_target(df, bundle.feature_cols, target_col)
                    cur_metrics = evaluate_classifier(bundle.pipeline, X_cur, y_cur)
                    st.json(cur_metrics.to_dict())
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Evaluation on current dataset failed: {exc}")


def render_model_comparison() -> None:
    render_page_header(
        "Model Comparison",
        "Compare baseline, optimized, and custom session models on consistent held-out metrics.",
    )
    models = list(get_available_models().values())
    if not models:
        st.info("No models loaded for comparison.")
        return

    comp_df = compare_models(models)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    melted = comp_df.melt(
        id_vars=["model_name", "version_tag"],
        value_vars=["accuracy", "precision", "recall", "f1"],
        var_name="metric",
        value_name="score",
    )
    fig = px.bar(
        melted,
        x="metric",
        y="score",
        color="model_name",
        barmode="group",
        title="Model Performance Comparison (Held-out Test Split)",
        color_discrete_sequence=CHART_SEQUENCE,
    )
    fig.update_yaxes(range=[0, 1.05])
    st.plotly_chart(style_plotly_fig(fig, height=380), width="stretch")


def render_prediction_explorer(df: pd.DataFrame | None, schema) -> None:
    render_page_header(
        "Prediction Explorer",
        "Score compatible batches in aggregate or inspect single demonstration records.",
    )
    render_responsible_notice(
        "Predictions are statistical estimates from historical patterns, not facts about an individual. "
        "Do not use scores for automated employment decisions or employee ranking."
    )

    bundle = get_active_model()
    if bundle is None:
        st.warning("No active model loaded.")
        return

    threshold = st.slider("Classification Threshold", 0.1, 0.9, 0.5, 0.05)

    tab_batch, tab_single = st.tabs(["Aggregate Batch Scoring", "Demonstration Record Explorer"])
    with tab_batch:
        if df is None or schema is None or not schema.can_predict:
            st.warning(
                "Current dataset is incompatible with the active model. "
                + (" ".join(schema.actionable_messages) if schema else "")
            )
        else:
            if st.button("Run Aggregate Batch Prediction", type="primary"):
                try:
                    summary, _, _ = predict_attrition_batch(bundle, df, threshold=threshold)
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Records Scored", f"{summary.total_records:,}")
                    b2.metric("Predicted Positive", f"{summary.predicted_positive_count:,}")
                    b3.metric("Predicted Positive Rate", f"{summary.predicted_positive_rate * 100:.2f}%")
                    b4.metric(
                        "Mean Score",
                        f"{summary.mean_probability:.4f}" if summary.mean_probability is not None else "N/A",
                    )
                    if not summary.probability_bins.empty:
                        fig = px.bar(
                            summary.probability_bins,
                            x="probability_range",
                            y="count",
                            title="Aggregate Probability Score Distribution",
                            color_discrete_sequence=[PALETTE_PRIMARY],
                        )
                        st.plotly_chart(style_plotly_fig(fig, height=320), width="stretch")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Batch prediction failed: {exc}")

    with tab_single:
        st.caption("Adjust feature values for a demonstration record to observe how model output responds.")
        if df is not None and all(c in df.columns for c in bundle.feature_cols):
            row_idx = st.number_input(
                "Sample Row Index (from loaded dataset)", min_value=0, max_value=max(0, len(df) - 1), value=0
            )
            sample_row = df[bundle.feature_cols].iloc[int(row_idx)].to_dict()
        else:
            sample_row = {c: 0 for c in bundle.feature_cols}

        with st.form("single_pred_form"):
            edited: dict[str, Any] = {}
            cols = st.columns(3)
            for idx, feat in enumerate(bundle.feature_cols):
                target_col_ui = cols[idx % 3]
                val = sample_row.get(feat)
                if feat in bundle.numerical_cols:
                    num_val = float(val) if pd.notna(val) else 0.0
                    edited[feat] = target_col_ui.number_input(feat, value=num_val)
                else:
                    if df is not None and feat in df.columns:
                        opts = sorted(df[feat].dropna().astype(str).unique().tolist()) or [str(val)]
                    else:
                        opts = [str(val)]
                    cur_s = str(val) if pd.notna(val) else opts[0]
                    if cur_s not in opts:
                        opts.append(cur_s)
                    edited[feat] = target_col_ui.selectbox(feat, opts, index=opts.index(cur_s))
            submitted = st.form_submit_button("Predict Demonstration Record")

        if submitted:
            res = predict_single_record(bundle, edited, threshold=threshold)
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Class", "1 (Attrition)" if res.predicted_label == 1 else "0 (Retained)")
            r2.metric(
                "Model Score",
                f"{res.predicted_probability:.4f}" if res.predicted_probability is not None else "N/A",
            )
            r3.metric("Statistical Band", res.risk_band)


def render_explainable_ai(df: pd.DataFrame | None, target_col: str | None, schema) -> None:
    render_page_header(
        "Explainable AI",
        "Inspect global feature attributions and local record contributions using SHAP with deterministic fallbacks.",
    )
    bundle = get_active_model()
    if bundle is None:
        st.warning("No active model loaded.")
        return
    if df is None or schema is None or not schema.can_predict:
        st.warning("Load a schema-compatible dataset to compute model explanations.")
        return

    cache_key = f"{bundle.model_fingerprint}:{st.session_state.get('active_dataset_fp')}"

    st.subheader("Global Feature Importance")
    max_samples = st.slider("Explanation Sample Size", 50, 300, 150, 50)
    if st.button("Compute Global Explanation", type="primary"):
        with st.spinner("Computing global feature attributions..."):
            y_series = None
            if target_col and target_col in df.columns and schema.target_validation and schema.target_validation.is_valid:
                y_series = df[target_col].map(schema.target_validation.mapping)
            res = compute_global_explanation(bundle, df, y_sample=y_series, max_samples=max_samples)
            st.session_state["global_explanations"][cache_key] = res

    global_res = st.session_state["global_explanations"].get(cache_key)
    if global_res is not None:
        render_responsible_notice(global_res.disclaimer)
        st.caption(f"Method used: **{global_res.method_used}**")
        if global_res.fallback_reason:
            st.warning(global_res.fallback_reason)
        ordered = global_res.importance_df.sort_values("importance", ascending=True)
        fig = px.bar(
            ordered,
            x="importance",
            y="feature",
            orientation="h",
            title=f"Global Feature Attribution ({global_res.method_used})",
            color_discrete_sequence=[PALETTE_PRIMARY],
        )
        st.plotly_chart(style_plotly_fig(fig, height=360), width="stretch")
        st.dataframe(global_res.importance_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Local Explanation (Selected Demonstration Record)")
    rec_idx = st.number_input("Demonstration Record Row Index", min_value=0, max_value=max(0, len(df) - 1), value=0)
    if st.button("Explain Selected Record"):
        with st.spinner("Computing local feature contributions..."):
            local_res = compute_local_explanation(bundle, df.iloc[[int(rec_idx)]])
            st.session_state["local_explanation"] = (cache_key, int(rec_idx), local_res)

    local_state = st.session_state.get("local_explanation")
    if local_state is not None and local_state[0] == cache_key:
        _, idx_shown, l_res = local_state
        st.caption(
            f"Row #{idx_shown} — Method: **{l_res.method_used}** | "
            f"Predicted Probability: **{l_res.predicted_probability}**"
        )
        if l_res.fallback_reason:
            st.warning(l_res.fallback_reason)
        colors = [
            PALETTE_ROSE if float(v) > 0 else PALETTE_PRIMARY
            for v in l_res.contributions_df["contribution"]
        ]
        fig_l = go.Figure(
            go.Bar(
                x=l_res.contributions_df["contribution"],
                y=l_res.contributions_df["feature"],
                orientation="h",
                marker_color=colors,
            )
        )
        fig_l.update_layout(
            title="Local Feature Contributions (Pink = pushes toward attrition, Blue = toward retention)",
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(style_plotly_fig(fig_l, height=360), width="stretch")
        st.dataframe(l_res.contributions_df, width="stretch", hide_index=True)


def render_workforce_analytics(df: pd.DataFrame | None, target_col: str | None, schema) -> None:
    render_page_header(
        "Workforce Analytics",
        "Explore aggregate workforce trends with automatic identifier stripping and small-group privacy suppression.",
    )
    render_responsible_notice()

    if df is None or schema is None:
        st.warning("Load a dataset to view aggregate workforce analytics.")
        return

    overview = compute_workforce_overview(df, target_col=target_col)
    if overview.identifier_columns_excluded:
        st.warning(
            f"Excluded identifier column(s) for privacy: {', '.join(overview.identifier_columns_excluded)}"
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Employees (Raw)", f"{overview.total_records:,}")
    c2.metric(
        "Active Employees (Raw)",
        f"{overview.retained_count:,}" if overview.retained_count is not None else "Unlabeled",
    )
    c3.metric(
        "Total Attrition (Raw)",
        f"{overview.attrition_count:,}" if overview.attrition_count is not None else "Unlabeled",
    )
    c4.metric(
        "Attrition Rate (Raw)",
        f"{overview.attrition_rate * 100:.2f}%" if overview.attrition_rate is not None else "Unlabeled",
    )
    st.caption(
        f"Denominator: {overview.total_records:,} raw rows "
        f"({schema.duplicate_row_count:,} exact duplicate rows). "
        "Groups with headcount < 5 have attrition counts/rates masked for privacy."
    )

    if schema.categorical_columns:
        st.subheader("Group Comparison")
        cat_col = st.selectbox("Group By Categorical Feature", schema.categorical_columns)
        grp_df = compute_group_summary(df, cat_col, target_col=target_col, numeric_cols=schema.numerical_columns)
        st.dataframe(grp_df, width="stretch", hide_index=True)
        y_metric = "attrition_rate_pct" if "attrition_rate_pct" in grp_df.columns else "headcount"
        plot_df = grp_df.dropna(subset=[y_metric])
        fig = px.bar(
            plot_df,
            x=cat_col,
            y=y_metric,
            title=f"Aggregate {y_metric.replace('_', ' ').title()} by {cat_col}",
            color_discrete_sequence=[PALETTE_PRIMARY],
        )
        st.plotly_chart(style_plotly_fig(fig, height=340), width="stretch")

    if schema.numerical_columns:
        st.subheader("Numerical Distribution")
        num_col = st.selectbox("Inspect Numerical Distribution", schema.numerical_columns)
        num_comp = compute_numerical_comparison(df, num_col, target_col=target_col)
        if not num_comp.empty:
            st.dataframe(num_comp, width="stretch", hide_index=True)
        fig_hist = px.histogram(
            df,
            x=num_col,
            color=target_col if (target_col and target_col in df.columns) else None,
            barmode="overlay",
            title=f"Distribution of {num_col}",
            color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_ROSE],
        )
        st.plotly_chart(style_plotly_fig(fig_hist, height=340), width="stretch")


def _status_badge_html(status: str) -> str:
    cls_map = {
        "Healthy": "status-healthy",
        "Warning": "status-warning",
        "Critical": "status-critical",
    }
    cls = cls_map.get(status, "status-neutral")
    return f'<span class="status-badge {cls}">{html.escape(status)}</span>'


def render_model_monitoring(df: pd.DataFrame | None, target_col: str | None) -> None:
    render_page_header(
        "Model Monitoring",
        "Detect data drift, schema shifts, quality regressions, and delayed performance changes on incoming batches.",
    )
    ref_profile = load_reference_profile()
    bundle = get_active_model()

    if ref_profile is None and df is not None:
        if st.button("Initialize Reference Profile from Active Dataset"):
            from src.schema_validation import infer_column_types

            num_c, cat_c, _ = infer_column_types(df, exclude_cols=[target_col] if target_col else [])
            feat_c = num_c + cat_c
            ref_profile = build_reference_profile(df, feat_c, num_c, cat_c, target_col=target_col)
            save_reference_profile(ref_profile)
            st.success("Reference profile initialized.")

    if ref_profile is None:
        st.warning("No reference profile found. Initialize one from the original dataset.")
        return

    st.caption(
        f"Reference Fingerprint: `{ref_profile['reference_fingerprint'][:16]}` | "
        f"Reference Rows: {ref_profile['row_count']:,}"
    )

    batch_file = st.file_uploader("Upload Incoming Batch CSV for Drift Monitoring", type=["csv"], key="mon_upload")
    if st.button("Run Monitoring Check", type="primary"):
        if batch_file is None:
            st.error("Please upload an incoming batch CSV first.")
        else:
            ing = load_csv_file(batch_file)
            if not ing.success or ing.df is None:
                st.session_state["last_monitoring_error"] = "; ".join(ing.errors)
            else:
                try:
                    report = run_monitoring_check(ing.df, ref_profile, bundle=bundle, target_col=target_col)
                    save_monitoring_run(report)
                    st.session_state["last_monitoring_report"] = report
                    st.session_state["last_monitoring_error"] = None
                except Exception as exc:  # noqa: BLE001
                    st.session_state["last_monitoring_error"] = str(exc)

    if st.session_state.get("last_monitoring_error"):
        st.error(f"Monitoring run failed (previous results preserved): {st.session_state['last_monitoring_error']}")

    report = st.session_state.get("last_monitoring_report")
    if report is not None:
        render_responsible_notice(report.disclaimer)
        st.markdown(f"**Batch Status:** {_status_badge_html(report.status)}", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", report.status)
        m2.metric("Batch Rows", f"{report.row_count:,}")
        m3.metric("Missing Rate", f"{report.data_quality['missing_rate'] * 100:.2f}%")
        m4.metric("Duplicate Rate", f"{report.data_quality['duplicate_rate'] * 100:.2f}%")
        for r in report.reasons:
            st.write(f"- {r}")
        if report.numerical_drift:
            st.subheader("Numerical Drift (PSI & KS Test)")
            st.dataframe(pd.DataFrame(report.numerical_drift), width="stretch", hide_index=True)
        if report.categorical_drift:
            st.subheader("Categorical Drift")
            cat_df = pd.DataFrame(report.categorical_drift).copy()
            for list_col in ("unseen_categories", "disappeared_categories"):
                if list_col in cat_df.columns:
                    cat_df[list_col] = cat_df[list_col].apply(
                        lambda v: ", ".join(map(str, v)) if isinstance(v, list) and v else "None"
                    )
            st.dataframe(cat_df, width="stretch", hide_index=True)
        if report.delayed_performance:
            st.subheader("Delayed Ground-Truth Performance")
            st.json(report.delayed_performance)

    st.divider()
    st.subheader("Monitoring History (Aggregate Only)")
    history, hist_warn = load_monitoring_history()
    if hist_warn:
        st.warning(hist_warn)
    if history:
        csv_data = export_monitoring_summary_csv(history)
        st.download_button(
            "Download Aggregate Monitoring CSV",
            data=csv_data,
            file_name="monitoring_summary.csv",
            mime="text/csv",
        )
        st.dataframe(pd.read_csv(io.StringIO(csv_data)), width="stretch", hide_index=True)
    else:
        st.info("No monitoring runs recorded yet.")


def render_reports_and_docs() -> None:
    render_page_header(
        "Reports & Documentation",
        "Export aggregate model summaries and browse system, data, and responsible-AI documentation.",
    )
    models = list(get_available_models().values())
    md_report = generate_model_summary_markdown(models)
    st.download_button(
        "Download Model Summary Report (.md)",
        data=md_report,
        file_name="model_summary_report.md",
        mime="text/markdown",
    )
    st.markdown(md_report)

    st.divider()
    st.subheader("Project Documentation")
    doc_files = sorted(DOCS_DIR.glob("*.md")) if DOCS_DIR.exists() else []
    if doc_files:
        selected_doc = st.selectbox("View Documentation File", doc_files, format_func=lambda p: p.name)
        st.markdown(Path(selected_doc).read_text(encoding="utf-8"))
    else:
        st.info("Documentation files will appear here once generated in docs/.")


def main() -> None:
    st.set_page_config(
        page_title="Employee Attrition & Responsible Workforce Analytics",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    init_session_state()
    page = render_sidebar()
    _, df, target_col, schema = get_active_df_and_schema()

    if page == "Overview Dashboard":
        render_overview(df, target_col, schema)
    elif page == "Dataset Explorer":
        render_dataset_explorer(df, target_col, schema)
    elif page == "Data Quality":
        render_data_quality(df, schema)
    elif page == "Model Training":
        render_model_training(df, target_col, schema)
    elif page == "Model Evaluation":
        render_model_evaluation(df, target_col)
    elif page == "Model Comparison":
        render_model_comparison()
    elif page == "Prediction Explorer":
        render_prediction_explorer(df, schema)
    elif page == "Explainable AI":
        render_explainable_ai(df, target_col, schema)
    elif page == "Workforce Analytics":
        render_workforce_analytics(df, target_col, schema)
    elif page == "Model Monitoring":
        render_model_monitoring(df, target_col)
    elif page == "Reports & Documentation":
        render_reports_and_docs()


if __name__ == "__main__":
    main()
