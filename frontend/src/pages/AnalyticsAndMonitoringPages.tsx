import { useEffect, useState } from "react";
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
  AnalyticsResponse,
  MonitoringHistoryResponse,
  MonitoringReport,
  ReportsSummaryResponse,
} from "../types/api";

export function WorkforceAnalyticsPage({ datasetFp }: { datasetFp?: string }) {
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
      .getAnalytics(groupCol, numCol)
      .then(setData)
      .catch((e: Error) => setErr(e.message));
  }, [datasetFp, groupCol, numCol]);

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

export function ModelMonitoringPage() {
  const [histData, setHistData] = useState<MonitoringHistoryResponse | null>(null);
  const [report, setReport] = useState<MonitoringReport | null>(null);
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [err, setErr] = useState<string | null>(null);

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
      const rep = await api.runMonitoring(batchFile);
      setReport(rep);
      loadHist();
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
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
        <Card title="Latest Batch Report">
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
        <pre className="overflow-x-auto whitespace-pre-wrap rounded-md border border-slate-200 bg-canvas p-4 text-xs leading-relaxed text-slate-800">
          {summary.markdown}
        </pre>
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
        <pre className="overflow-x-auto whitespace-pre-wrap rounded-md border border-slate-200 bg-canvas p-4 text-xs leading-relaxed text-slate-800">
          {docContent}
        </pre>
      </Card>
    </>
  );
}
