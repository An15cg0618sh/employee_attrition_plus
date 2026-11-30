import type {
  AnalyticsResponse,
  BatchPredictionResponse,
  ComparisonResponse,
  ExplorerResponse,
  GlobalExplainResponse,
  HealthResponse,
  LocalExplainResponse,
  MonitoringHistoryResponse,
  MonitoringReport,
  OverviewResponse,
  QualityResponse,
  ReportsSummaryResponse,
  SampleRecordResponse,
  SinglePredictionResponse,
} from "../types/api";

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(url, options);
  const contentType = resp.headers.get("content-type") || "";
  const body = contentType.includes("application/json")
    ? await resp.json()
    : await resp.text();
  if (!resp.ok) {
    const detail =
      typeof body === "object" && body !== null && "detail" in body
        ? String((body as { detail: unknown }).detail)
        : String(body);
    throw new Error(detail || `HTTP ${resp.status}`);
  }
  return body as T;
}

function filterQuery(filters?: { department?: string; salary?: string }): string {
  const params = new URLSearchParams();
  if (filters?.department && filters.department !== "All") {
    params.set("department", filters.department);
  }
  if (filters?.salary && filters.salary !== "All") {
    params.set("salary", filters.salary);
  }
  const qs = params.toString();
  return qs ? `?${qs}` : "";
}

export const api = {
  getHealth: () => request<HealthResponse>("/api/health"),
  getOverview: () => request<OverviewResponse>("/api/overview"),
  reloadOriginal: () =>
    request<OverviewResponse>("/api/dataset/reload", { method: "POST" }),
  uploadCsv: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<OverviewResponse>("/api/dataset/upload", {
      method: "POST",
      body: fd,
    });
  },
  setTarget: (target_column: string) =>
    request<OverviewResponse>("/api/dataset/target", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_column }),
    }),
  selectModel: (model_key: string) =>
    request<OverviewResponse>("/api/models/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_key }),
    }),
  getExplorer: (filters?: { department?: string; salary?: string }) =>
    request<ExplorerResponse>(`/api/explorer${filterQuery(filters)}`),
  getQuality: (filters?: { department?: string; salary?: string }) =>
    request<QualityResponse>(`/api/quality${filterQuery(filters)}`),
  getComparison: () => request<ComparisonResponse>("/api/models/comparison"),
  trainModel: (payload: {
    feature_cols: string[];
    model_type: string;
    test_size: number;
    cv_folds: number;
    use_class_weight: boolean;
    department?: string;
    salary?: string;
  }) =>
    request<{ message: string }>("/api/models/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  optimizeModel: (payload: { n_iter: number; cv_folds: number }) =>
    request<{ message: string; search_summary: Record<string, unknown> }>(
      "/api/models/optimize",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),
  predictBatch: (
    threshold: number,
    filters?: { department?: string; salary?: string }
  ) =>
    request<BatchPredictionResponse>("/api/predict/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        threshold,
        department: filters?.department,
        salary: filters?.salary,
      }),
    }),
  getSampleRecord: (
    rowIndex: number,
    filters?: { department?: string; salary?: string }
  ) =>
    request<SampleRecordResponse>(
      `/api/predict/sample-record/${rowIndex}${filterQuery(filters)}`
    ),
  predictSingle: (record: Record<string, unknown>, threshold: number) =>
    request<SinglePredictionResponse>("/api/predict/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ record, threshold }),
    }),
  explainGlobal: (
    max_samples: number,
    filters?: { department?: string; salary?: string }
  ) =>
    request<GlobalExplainResponse>("/api/explain/global", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        max_samples,
        department: filters?.department,
        salary: filters?.salary,
      }),
    }),
  explainLocal: (
    row_index: number,
    filters?: { department?: string; salary?: string }
  ) =>
    request<LocalExplainResponse>("/api/explain/local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        row_index,
        department: filters?.department,
        salary: filters?.salary,
      }),
    }),
  getAnalytics: (
    groupCol?: string | null,
    numCol?: string | null,
    filters?: { department?: string; salary?: string }
  ) => {
    const params = new URLSearchParams();
    if (groupCol) params.set("group_col", groupCol);
    if (numCol) params.set("num_col", numCol);
    if (filters?.department && filters.department !== "All") {
      params.set("department", filters.department);
    }
    if (filters?.salary && filters.salary !== "All") {
      params.set("salary", filters.salary);
    }
    return request<AnalyticsResponse>(`/api/analytics?${params.toString()}`);
  },
  runMonitoring: (
    file: File,
    filters?: { department?: string; salary?: string }
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<MonitoringReport>(`/api/monitoring/run${filterQuery(filters)}`, {
      method: "POST",
      body: fd,
    });
  },
  getMonitoringHistory: () =>
    request<MonitoringHistoryResponse>("/api/monitoring/history"),
  clearLatestMonitoringReport: () =>
    request<{ cleared: boolean }>("/api/monitoring/latest", {
      method: "DELETE",
    }),
  getReportsSummary: () =>
    request<ReportsSummaryResponse>("/api/reports/summary"),
  getDocContent: (name: string) =>
    request<{ name: string; content: string }>(
      `/api/reports/doc/${encodeURIComponent(name)}`
    ),
  getExecutiveDashboard: (department?: string, salary?: string) => {
    const params = new URLSearchParams();
    if (department && department !== "All") params.set("department", department);
    if (salary && salary !== "All") params.set("salary", salary);
    return request<import("../types/api").ExecutiveDashboardResponse>(
      `/api/dashboard/executive?${params.toString()}`
    );
  },
};
