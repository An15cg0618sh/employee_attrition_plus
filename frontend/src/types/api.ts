export type PageId =
  | "Overview Dashboard"
  | "Dataset Explorer"
  | "Data Quality"
  | "Model Training"
  | "Model Evaluation"
  | "Model Comparison"
  | "Prediction Explorer"
  | "Explainable AI"
  | "Workforce Analytics"
  | "Model Monitoring"
  | "Reports & Documentation";

export const PAGES: PageId[] = [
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
];

export const PAGE_SLUGS: Record<PageId, string> = {
  "Overview Dashboard": "overview",
  "Dataset Explorer": "dataset-explorer",
  "Data Quality": "data-quality",
  "Model Training": "model-training",
  "Model Evaluation": "model-evaluation",
  "Model Comparison": "model-comparison",
  "Prediction Explorer": "prediction-explorer",
  "Explainable AI": "explainable-ai",
  "Workforce Analytics": "workforce-analytics",
  "Model Monitoring": "model-monitoring",
  "Reports & Documentation": "reports-documentation",
};

const SLUG_TO_PAGE: Record<string, PageId> = Object.fromEntries(
  Object.entries(PAGE_SLUGS).map(([page, slug]) => [slug, page as PageId])
);

export function pageFromHash(hash: string): PageId | null {
  const cleaned = hash.replace(/^#\/?/, "").trim().toLowerCase();
  if (!cleaned) return null;
  if (cleaned in SLUG_TO_PAGE) return SLUG_TO_PAGE[cleaned];
  const decoded = decodeURIComponent(cleaned);
  const matched = PAGES.find((p) => p.toLowerCase() === decoded);
  return matched ?? null;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number | null;
  pr_auc: number | null;
  confusion_matrix: number[][];
  support: number;
  positive_rate_true: number;
  positive_rate_pred: number;
  warnings: string[];
}

export interface ModelMetadata {
  model_id: string;
  model_name: string;
  model_type: string;
  version_tag: string;
  feature_cols: string[];
  numerical_cols: string[];
  categorical_cols: string[];
  target_col: string;
  train_size: number;
  test_size: number;
  metrics: ModelMetrics;
  is_custom_session: boolean;
  is_optimized: boolean;
}

export interface HealthModelItem {
  key: string;
  model_id: string;
  model_name: string;
  version_tag: string;
  is_custom_session: boolean;
  is_optimized: boolean;
}

export interface HealthResponse {
  status: string;
  dataset_loaded: boolean;
  dataset_name: string | null;
  dataset_fingerprint: string | null;
  target_column: string;
  selected_model_key: string;
  available_models: HealthModelItem[];
}

export interface OverviewResponse {
  responsible_ai_notice: string;
  dataset_loaded: boolean;
  source_mode?: string;
  source_name?: string;
  columns?: string[];
  target_column?: string;
  dataset_fingerprint?: string;
  errors?: string[];
  snapshot?: {
    raw_rows: number;
    deduplicated_rows: number;
    duplicate_rows: number;
    col_count: number;
    retained_count: number | null;
    attrition_count: number | null;
    attrition_rate: number | null;
    loaded_models_count: number;
  };
  readiness?: {
    can_explore: boolean;
    can_predict: boolean;
    can_train: boolean;
    can_monitor: boolean;
    is_labeled: boolean;
    numerical_columns: string[];
    categorical_columns: string[];
    identifier_columns_detected: string[];
    actionable_messages: string[];
  };
  active_model?: ModelMetadata | null;
  supported_model_types?: Record<string, string>;
}

export interface AnalyticsFilters {
  department: string;
  salary: string;
}

export interface ExplorerResponse {
  row_count: number;
  col_count: number;
  duplicate_rows: number;
  total_missing_cells: number;
  missing_pct: number;
  target_column: string | null;
  target_breakdown: Record<string, unknown>[];
  numeric_summary: Record<string, unknown>[];
  categorical_summary: Record<string, unknown>[];
  correlation: {
    columns: string[];
    matrix: (number | null)[][];
  };
  preview_columns: string[];
  preview_rows: Record<string, unknown>[];
  filters?: { departments: string[]; salaries: string[] };
}

export interface QualityResponse {
  row_count?: number;
  duplicate_columns: string[];
  duplicate_rows: number;
  identifier_columns_detected: string[];
  missing_by_column: Record<string, unknown>[];
  actionable_messages: string[];
  is_valid_tabular: boolean;
}

export interface ComparisonResponse {
  models: Record<string, unknown>[];
  details: ModelMetadata[];
}

export interface BatchPredictionResponse {
  total_records: number;
  predicted_positive_count: number;
  predicted_negative_count: number;
  predicted_positive_rate: number;
  mean_probability: number | null;
  probability_bins: { probability_range: string; count: number }[];
  model_version: string;
  notice: string;
}

export interface SampleRecordResponse {
  record: Record<string, string | number | null>;
  options: Record<string, string[]>;
  max_index: number;
}

export interface SinglePredictionResponse {
  predicted_label: number;
  predicted_probability: number | null;
  risk_band: string;
  threshold_used: number;
  model_version: string;
  notice: string;
}

export interface GlobalExplainResponse {
  method_used: string;
  importance: { feature: string; importance: number }[];
  fallback_reason: string;
  disclaimer: string;
  cache_key: string;
}

export interface LocalExplainResponse {
  row_index: number;
  method_used: string;
  predicted_probability: number | null;
  base_value: number | null;
  contributions: {
    feature: string;
    feature_value: string;
    contribution: number;
    abs_contribution: number;
  }[];
  fallback_reason: string;
  disclaimer: string;
}

export interface AnalyticsResponse {
  notice: string;
  filters?: { departments: string[]; salaries: string[] };
  overview: {
    total_records: number;
    retained_count: number | null;
    attrition_count: number | null;
    attrition_rate: number | null;
    duplicate_rows: number;
    identifier_columns_excluded: string[];
  };
  categorical_columns: string[];
  numerical_columns: string[];
  selected_group_col: string | null;
  selected_num_col: string | null;
  group_summary: Record<string, unknown>[];
  numerical_comparison: Record<string, unknown>[];
  histogram_bins: { range: string; count: number }[];
}

export interface MonitoringReport {
  run_id: string;
  timestamp: string;
  status: string;
  row_count: number;
  data_quality: {
    missing_rate: number;
    duplicate_rate: number;
  };
  numerical_drift: Record<string, unknown>[];
  categorical_drift: {
    feature: string;
    proportion_shift_tvd: number;
    unseen_categories: string[];
    disappeared_categories: string[];
    chi2_p_value: number | null;
    chi2_status: string;
  }[];
  prediction_summary?: {
    model_version?: string;
    predicted_positive_rate?: number;
    mean_probability?: number | null;
  };
  delayed_performance?: ModelMetrics | null;
  reasons: string[];
  disclaimer: string;
}

export interface MonitoringHistoryResponse {
  reference_fingerprint: string | null;
  reference_rows: number | null;
  warning: string | null;
  history: {
    run_id: string;
    timestamp: string;
    status: string;
    model_version: string;
    row_count: number;
    data_quality?: { missing_rate?: number; duplicate_rate?: number };
  }[];
  last_report: MonitoringReport | null;
}

export interface ReportsSummaryResponse {
  markdown: string;
  docs: string[];
}

export interface ExecutiveDashboardResponse {
  filters: {
    departments: string[];
    salaries: string[];
  };
  kpis: {
    total_employees: number;
    active_employees: number | null;
    total_attrition: number | null;
    attrition_rate: number | null;
    avg_hours: number | null;
    avg_satisfaction: number | null;
  };
  salary_lollipop: { label: string; count: number; headcount: number }[];
  dept_pie: { name: string; value: number }[];
  hours_hist: { bin: string; count: number }[];
  hours_hist_col: string | null;
  heatmap_rows: { department: string; low: number | null; medium: number | null; high: number | null }[];
  tenure_bars: { label: string; value: number }[];
  dept_donuts: { name: string; total: number; attrited: number; retained: number }[];
}
