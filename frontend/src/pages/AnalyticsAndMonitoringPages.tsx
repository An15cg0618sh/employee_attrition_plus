import { useEffect, useRef, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import {
  ActiveFilterBar,
  AlertBanner,
  Card,
  DataTable,
  KpiCard,
  LoadingSkeleton,
  PageHeader,
  ResponsibleNotice,
  StatusBadge,
} from "../components/ui";
import type {
  AnalyticsFilters,
  AnalyticsResponse,
  MonitoringHistoryResponse,
  MonitoringReport,
  ReportsSummaryResponse,
} from "../types/api";

export function WorkforceAnalyticsPage({
  datasetFp,
  filters,
  onFiltersChange,
  onResetFilters,
}: {
  datasetFp?: string;
  filters: AnalyticsFilters;
  onFiltersChange: (next: AnalyticsFilters) => void;
  onResetFilters: () => void;
}) {
  const [groupCol, setGroupCol] = useState<string | null>(null);
  const [numCol, setNumCol] = useState<string | null>(null);
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setGroupCol(null);
    setNumCol(null);
  }, [datasetFp]);

  useEffect(() => {
    setErr(null);
    api
      .getAnalytics(groupCol, numCol, filters)
      .then(setData)
      .catch((e: Error) => setErr(e.message));
  }, [datasetFp, groupCol, numCol, filters.department, filters.salary]);

  if (err) return <AlertBanner tone="error">{err}</AlertBanner>;
  if (!data) return <LoadingSkeleton label="Loading workforce analytics..." />;

  const o = data.overview;
  const yMetric =
    data.group_summary[0] && "attrition_rate_pct" in data.group_summary[0]
      ? "attrition_rate_pct"
      : "headcount";
  const groupChartData = data.group_summary
    .filter((r) => r[yMetric] !== null && r[yMetric] !== undefined)
    .map((r) => ({
      name: String(r[data.selected_group_col || "group"] ?? ""),
      value: Number(r[yMetric] ?? 0),
    }));

  return (
    <>
      <PageHeader
        title="Workforce Analytics"
        subtitle="Explore aggregate workforce trends with automatic identifier stripping and small-group privacy suppression."
      />
      <ResponsibleNotice text={data.notice} />
      <ActiveFilterBar
        filters={filters}
        options={data.filters}
        onChange={onFiltersChange}
        onReset={onResetFilters}
      />
      {o.identifier_columns_excluded.length > 0 && (
        <AlertBanner tone="warning">
          Excluded identifier column(s) for privacy:{" "}
          {o.identifier_columns_excluded.join(", ")}
        </AlertBanner>
      )}

      <div className="mb-2 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Total Employees (Raw)" value={o.total_records.toLocaleString()} />
        <KpiCard
          label="Active Employees (Raw)"
          value={o.retained_count !== null ? o.retained_count.toLocaleString() : "Unlabeled"}
        />
        <KpiCard
          label="Total Attrition (Raw)"
          value={o.attrition_count !== null ? o.attrition_count.toLocaleString() : "Unlabeled"}
        />
        <KpiCard
          label="Attrition Rate (Raw)"
          value={o.attrition_rate !== null ? `${(o.attrition_rate * 100).toFixed(2)}%` : "Unlabeled"}
        />
      </div>
      <p className="mb-4 text-xs text-slate-500">
        Denominator: {o.total_records.toLocaleString()} raw rows (
        {o.duplicate_rows.toLocaleString()} exact duplicates). Groups with headcount &lt; 5 have
        attrition counts/rates masked for privacy.
      </p>

      <Card title="Group Comparison">
        <div className="mb-3 max-w-xs">
          <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="wa-group-col">
            Group By Categorical Feature
          </label>
          <select
            id="wa-group-col"
            value={data.selected_group_col || ""}
            onChange={(e) => setGroupCol(e.target.value)}
            className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-sm"
          >
            {data.categorical_columns.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
        <div className="mb-4 h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={groupChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: "#334155", fontSize: 11 }} />
              <YAxis tick={{ fill: "#64748B", fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="value" fill="#1F6FEB" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <DataTable rows={data.group_summary} />
      </Card>

      <Card title="Numerical Distribution">
        <div className="mb-3 max-w-xs">
          <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="wa-num-col">
            Inspect Numerical Feature
          </label>
          <select
            id="wa-num-col"
            value={data.selected_num_col || ""}
            onChange={(e) => setNumCol(e.target.value)}
            className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-sm"
          >
            {data.numerical_columns.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
        <div className="mb-4 h-60 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data.histogram_bins}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis dataKey="range" tick={{ fill: "#334155", fontSize: 10 }} />
              <YAxis tick={{ fill: "#64748B", fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="count" fill="#6366F1" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <DataTable rows={data.numerical_comparison} />
      </Card>
    </>
  );
}

export function ModelMonitoringPage({ filters }: { filters: AnalyticsFilters }) {
  const [histData, setHistData] = useState<MonitoringHistoryResponse | null>(null);
  const [report, setReport] = useState<MonitoringReport | null>(null);
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [clearing, setClearing] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadHist = () => {
    api
      .getMonitoringHistory()
      .then((res) => {
        setHistData(res);
        if (!report && res.last_report) setReport(res.last_report);
      })
      .catch((e: Error) => setErr(e.message));
  };

  useEffect(() => {
    loadHist();
  }, []);

  const handleRun = async () => {
    if (!batchFile) {
      setErr("Please select an incoming batch CSV file first.");
      return;
    }
    setErr(null);
    try {
      const rep = await api.runMonitoring(batchFile, filters);
      setReport(rep);
      loadHist();
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  const handleClearReport = async () => {
    setClearing(true);
    setErr(null);
    try {
      await api.clearLatestMonitoringReport();
      setReport(null);
      setBatchFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      const res = await api.getMonitoringHistory();
      setHistData(res);
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setClearing(false);
    }
  };

  const histRows = (histData?.history ?? []).map((h) => ({
    run_id: h.run_id,
    timestamp: h.timestamp,
    status: h.status,
    model_version: h.model_version,
    row_count: h.row_count,
    missing_rate: h.data_quality?.missing_rate,
    duplicate_rate: h.data_quality?.duplicate_rate,
  }));

  return (
    <>
      <PageHeader
        title="Model Monitoring"
        subtitle="Detect data drift, schema shifts, quality regressions, and delayed performance on incoming batches."
      />
      <Card title="Run Batch Drift Check">
        <p className="mb-3 text-xs text-slate-500">
          Reference Fingerprint:{" "}
          <code>{(histData?.reference_fingerprint || "").slice(0, 16)}</code> | Reference Rows:{" "}
          {histData?.reference_rows?.toLocaleString() || "N/A"}
        </p>
        <div className="mb-3">
          <input
            ref={fileInputRef}
            id="mon-file-input"
            type="file"
            accept=".csv"
            onChange={(e) => setBatchFile(e.target.files?.[0] ?? null)}
            className="text-xs text-slate-600"
          />
        </div>
        <button
          type="button"
          onClick={handleRun}
          className="rounded-md bg-accent-blue px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700"
        >
          Run Monitoring Check
        </button>
        {err && (
          <div className="mt-3">
            <AlertBanner tone="error">{err}</AlertBanner>
          </div>
        )}
      </Card>

      {report && (
        <Card
          title="Latest Batch Report"
          headerAction={
            <button
              id="btn-clear-monitoring-report"
              type="button"
              disabled={clearing}
              onClick={handleClearReport}
              className="rounded-md border border-red-200 bg-red-50 px-3 py-1 text-xs font-semibold text-red-700 transition hover:bg-red-100 disabled:opacity-50"
            >
              {clearing ? "Clearing..." : "Delete Report"}
            </button>
          }
        >
          <div className="mb-3">
            <StatusBadge status={report.status} />
          </div>
          <ResponsibleNotice text={report.disclaimer} />
          <div className="mb-4 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard label="Status" value={report.status} />
            <KpiCard label="Batch Rows" value={report.row_count.toLocaleString()} />
            <KpiCard
              label="Missing Rate"
              value={`${(report.data_quality.missing_rate * 100).toFixed(2)}%`}
            />
            <KpiCard
              label="Duplicate Rate"
              value={`${(report.data_quality.duplicate_rate * 100).toFixed(2)}%`}
            />
          </div>
          <ul className="mb-4 list-disc pl-5 text-sm text-slate-700">
            {report.reasons.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Numerical Drift (PSI &amp; KS Test)
          </h3>
          <DataTable rows={report.numerical_drift} />
          <h3 className="mb-2 mt-4 text-sm font-semibold text-slate-900">Categorical Drift</h3>
          <DataTable
            rows={report.categorical_drift.map((c) => ({
              ...c,
              unseen_categories: c.unseen_categories.join(", ") || "None",
              disappeared_categories: c.disappeared_categories.join(", ") || "None",
            }))}
          />
          {report.prediction_summary &&
            report.prediction_summary.predicted_positive_rate !== undefined && (
              <>
                <h3 className="mb-2 mt-4 text-sm font-semibold text-slate-900">
                  Prediction Distribution Summary
                </h3>
                <DataTable
                  rows={[
                    {
                      Model: report.prediction_summary.model_version ?? "N/A",
                      "Predicted Positive Rate": `${(
                        report.prediction_summary.predicted_positive_rate * 100
                      ).toFixed(2)}%`,
                      "Mean Score":
                        report.prediction_summary.mean_probability !== null &&
                        report.prediction_summary.mean_probability !== undefined
                          ? report.prediction_summary.mean_probability.toFixed(4)
                          : "N/A",
                    },
                  ]}
                />
              </>
            )}
          {report.delayed_performance && (
            <>
              <h3 className="mb-2 mt-4 text-sm font-semibold text-slate-900">
                Delayed Ground-Truth Performance
              </h3>
              <DataTable
                rows={[
                  {
                    Accuracy: report.delayed_performance.accuracy.toFixed(4),
                    Precision: report.delayed_performance.precision.toFixed(4),
                    Recall: report.delayed_performance.recall.toFixed(4),
                    "F1 Score": report.delayed_performance.f1.toFixed(4),
                    "ROC-AUC":
                      report.delayed_performance.roc_auc !== null
                        ? report.delayed_performance.roc_auc.toFixed(4)
                        : "N/A",
                    Support: report.delayed_performance.support,
                  },
                ]}
              />
            </>
          )}
        </Card>
      )}

      <Card title="Monitoring History (Aggregate Only)">
        <div className="mb-3">
          <a
            href="/api/monitoring/export"
            download="monitoring_summary.csv"
            className="inline-block rounded-md border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-subtle"
          >
            Download Aggregate Monitoring CSV
          </a>
        </div>
        <DataTable rows={histRows} />
      </Card>
    </>
  );
}

const markdownComponents: Components = {
  h1: ({ children }) => (
    <h1 className="mb-3 mt-1 border-b border-slate-200 pb-2 text-lg font-bold text-slate-900">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mb-2 mt-5 border-b border-slate-100 pb-1 text-base font-semibold text-slate-900">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mb-1.5 mt-4 text-sm font-semibold text-slate-800">{children}</h3>
  ),
  p: ({ children }) => (
    <p className="my-2 text-sm leading-relaxed text-slate-700">{children}</p>
  ),
  ul: ({ children }) => (
    <ul className="my-2 list-disc space-y-1 pl-5 text-sm text-slate-700">{children}</ul>
  ),
  ol: ({ children }) => (
    <ol className="my-2 list-decimal space-y-1 pl-5 text-sm text-slate-700">{children}</ol>
  ),
  li: ({ children }) => <li className="leading-relaxed">{children}</li>,
  blockquote: ({ children }) => (
    <blockquote className="my-3 border-l-4 border-brand-500 bg-subtle/60 px-3.5 py-2 text-sm italic text-slate-700">
      {children}
    </blockquote>
  ),
  table: ({ children }) => (
    <div className="my-3 overflow-x-auto rounded-md border border-slate-200">
      <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
        {children}
      </table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-subtle text-slate-700">{children}</thead>,
  th: ({ children }) => (
    <th className="whitespace-nowrap px-3 py-2 font-semibold text-slate-800">{children}</th>
  ),
  td: ({ children }) => (
    <td className="border-t border-slate-100 px-3 py-2 text-slate-700">{children}</td>
  ),
  pre: ({ children }) => (
    <pre className="my-3 overflow-x-auto rounded-md border border-slate-200 bg-slate-900 p-3.5 text-xs leading-relaxed text-slate-100 [&_code]:bg-transparent [&_code]:p-0 [&_code]:text-inherit">
      {children}
    </pre>
  ),
  code: ({ children }) => (
    <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-800">
      {children}
    </code>
  ),
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="font-medium text-brand-600 underline hover:text-brand-700"
    >
      {children}
    </a>
  ),
  hr: () => <hr className="my-4 border-slate-200" />,
};

function MarkdownView({ content }: { content: string }) {
  return (
    <div className="rounded-md border border-slate-200 bg-canvas p-5">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
        {content}
      </ReactMarkdown>
    </div>
  );
}

export function ReportsDocsPage() {
  const [summary, setSummary] = useState<ReportsSummaryResponse | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<string>("");
  const [docContent, setDocContent] = useState<string>("");

  useEffect(() => {
    api.getReportsSummary().then((res) => {
      setSummary(res);
      if (res.docs.length > 0) setSelectedDoc(res.docs[0]);
    });
  }, []);

  useEffect(() => {
    if (!selectedDoc) return;
    api.getDocContent(selectedDoc).then((d) => setDocContent(d.content));
  }, [selectedDoc]);

  if (!summary) return <LoadingSkeleton label="Loading reports and documentation..." />;

  return (
    <>
      <PageHeader
        title="Reports & Documentation"
        subtitle="Export aggregate model summaries and browse system, data, and responsible-AI documentation."
      />
      <Card title="Model Summary Report">
        <div className="mb-3">
          <button
            type="button"
            onClick={() => {
              const blob = new Blob([summary.markdown], {
                type: "text/markdown;charset=utf-8;",
              });
              const url = URL.createObjectURL(blob);
              const a = document.createElement("a");
              a.href = url;
              a.download = "model_summary_report.md";
              a.click();
              URL.revokeObjectURL(url);
            }}
            className="rounded-md border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-subtle"
          >
            Download Model Summary (.md)
          </button>
        </div>
        <MarkdownView content={summary.markdown} />
      </Card>
      <Card title="Project Documentation">
        <div className="mb-3 max-w-xs">
          <select
            value={selectedDoc}
            onChange={(e) => setSelectedDoc(e.target.value)}
            className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-sm"
          >
            {summary.docs.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </div>
        <MarkdownView content={docContent} />
      </Card>
    </>
  );
}
