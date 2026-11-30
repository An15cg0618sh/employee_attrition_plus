import { useEffect, useState } from "react";
import { Download, SlidersHorizontal } from "lucide-react";
import {
  Bar,
  BarChart,
  Cell,
  LabelList,
  Legend,
  Pie,
  PieChart,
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
  LoadingSkeleton,
  ResponsibleNotice,
} from "../components/ui";
import type {
  AnalyticsFilters,
  ExecutiveDashboardResponse,
  OverviewResponse,
} from "../types/api";

const PIE_COLORS = ["#1F6FEB", "#9D6BFF", "#E879A9", "#38BDF8", "#94A3B8"];
const LOLLIPOP_COLORS = ["#1F6FEB", "#8B5CF6", "#E879A9"];

function fmt(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
  return val.toFixed(digits);
}

function heatCellBg(val: number | null, maxVal: number): string {
  if (val === null) return "#F8FAFC";
  const ratio = maxVal > 0 ? Math.min(1, val / maxVal) : 0;
  // Soft lavender-pink (#F5E6F3) to rich plum (#9D4B8A) matching reference heatmap
  const r = Math.round(245 - ratio * 88);
  const g = Math.round(230 - ratio * 155);
  const b = Math.round(243 - ratio * 105);
  return `rgb(${r}, ${g}, ${b})`;
}

export function OverviewPage({
  overview,
  filters,
  onFiltersChange,
  onResetFilters,
}: {
  overview: OverviewResponse | null;
  filters: AnalyticsFilters;
  onFiltersChange: (next: AnalyticsFilters) => void;
  onResetFilters: () => void;
}) {
  const [exec, setExec] = useState<ExecutiveDashboardResponse | null>(null);
  const [showFilters, setShowFilters] = useState(false);

  useEffect(() => {
    if (!overview?.dataset_loaded) return;
    api
      .getExecutiveDashboard(filters.department, filters.salary)
      .then(setExec)
      .catch(() => {});
  }, [
    overview?.dataset_fingerprint,
    overview?.target_column,
    filters.department,
    filters.salary,
  ]);

  if (!overview) return <LoadingSkeleton label="Loading overview..." />;

  if (!overview.dataset_loaded || !overview.snapshot || !overview.readiness) {
    return (
      <>
        <h1 className="mb-3 text-2xl font-extrabold tracking-tight text-slate-900">
          HR ANALYTICS DASHBOARD
        </h1>
        <ResponsibleNotice text={overview.responsible_ai_notice} />
        <AlertBanner tone="error">
          No valid dataset loaded. Upload a valid CSV or reload the original dataset.
        </AlertBanner>
      </>
    );
  }

  const r = overview.readiness;
  const am = overview.active_model;

  const handleDownloadSummary = () => {
    if (!exec) return;
    const rows = [
      ["Metric", "Value"],
      ["Total Employees", String(exec.kpis.total_employees)],
      ["Active Employees", String(exec.kpis.active_employees ?? "Unlabeled")],
      ["Total Attrition", String(exec.kpis.total_attrition ?? "Unlabeled")],
      [
        "Attrition Rate",
        exec.kpis.attrition_rate !== null
          ? `${(exec.kpis.attrition_rate * 100).toFixed(2)}%`
          : "Unlabeled",
      ],
      ["Avg Monthly Hours", String(exec.kpis.avg_hours ?? "N/A")],
    ];
    const csv = rows.map((line) => line.join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "hr_analytics_summary.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const maxLollipop = Math.max(
    ...(exec?.salary_lollipop.map((d) => d.count) ?? [1]),
    1
  );
  const maxHist = Math.max(...(exec?.hours_hist.map((d) => d.count) ?? [1]), 1);
  const maxHeat = Math.max(
    ...(exec?.heatmap_rows.flatMap((row) => [
      row.low ?? 0,
      row.medium ?? 0,
      row.high ?? 0,
    ]) ?? [1]),
    1
  );

  const readinessRows = [
    {
      Workflow: "Exploratory Analysis",
      Status: r.can_explore ? "Ready" : "Blocked",
      Scope: "Tabular summaries & correlations",
    },
    {
      Workflow: "Saved Model Prediction",
      Status: r.can_predict ? "Ready" : "Incompatible",
      Scope: "Batch scoring & demonstration record",
    },
    {
      Workflow: "Custom Model Training",
      Status: r.can_train ? "Ready" : "Needs Binary Label",
      Scope: "Session-isolated pipeline training",
    },
    {
      Workflow: "Drift Monitoring",
      Status: r.can_monitor ? "Ready" : "Incompatible",
      Scope: "PSI, KS, categorical drift & history",
    },
  ];

  return (
    <div className="space-y-4">
      {/* Top Header Bar matching reference layout */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight text-slate-900">
            HR ANALYTICS DASHBOARD
          </h1>
          <p className="text-xs text-slate-500">
            Overview Dashboard · Raw rows: {overview.snapshot.raw_rows.toLocaleString()} |
            Deduplicated: {overview.snapshot.deduplicated_rows.toLocaleString()} | Target:{" "}
            <code>{overview.target_column}</code>
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowFilters((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-full border border-accent-blue bg-blue-50 px-4 py-1.5 text-xs font-semibold text-accent-blue hover:bg-blue-100"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Filter
          </button>
          <button
            type="button"
            onClick={handleDownloadSummary}
            className="inline-flex items-center gap-1.5 rounded-full border border-accent-blue bg-white px-4 py-1.5 text-xs font-semibold text-accent-blue hover:bg-blue-50"
          >
            <Download className="h-3.5 w-3.5" />
            Download
          </button>
        </div>
      </div>

      {(showFilters || filters.department !== "All" || filters.salary !== "All") && exec && (
        <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <label className="mr-2 text-xs font-semibold text-slate-600" htmlFor="ov-dept-filter">
                Department
              </label>
              <select
                id="ov-dept-filter"
                value={filters.department}
                onChange={(e) =>
                  onFiltersChange({ ...filters, department: e.target.value })
                }
                className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs"
              >
                {exec.filters.departments.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mr-2 text-xs font-semibold text-slate-600" htmlFor="ov-sal-filter">
                Salary Tier
              </label>
              <select
                id="ov-sal-filter"
                value={filters.salary}
                onChange={(e) => onFiltersChange({ ...filters, salary: e.target.value })}
                className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs"
              >
                {exec.filters.salaries.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>
          </div>
          {(filters.department !== "All" || filters.salary !== "All") && (
            <div className="flex items-center gap-2">
              <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-xs font-semibold text-accent-blue">
                Active:{" "}
                {[
                  filters.department !== "All" ? `Dept=${filters.department}` : null,
                  filters.salary !== "All" ? `Salary=${filters.salary}` : null,
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
              <button
                type="button"
                onClick={onResetFilters}
                className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-subtle"
              >
                Clear Filters
              </button>
            </div>
          )}
        </div>
      )}

      <ResponsibleNotice text={overview.responsible_ai_notice} />

      {/* Row 1: Unified 5-Metric KPI Strip (Left) + Salary Lollipop Card (Right) */}
      {exec && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="flex items-center rounded-xl border border-slate-200 bg-white px-5 py-5 shadow-sm lg:col-span-8">
            <div className="grid w-full grid-cols-2 gap-4 text-center sm:grid-cols-5">
              <div>
                <div className="text-xs font-semibold text-accent-blue">Total Employees</div>
                <div className="mt-1.5 text-2xl font-extrabold text-slate-900">
                  {exec.kpis.total_employees.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-xs font-semibold text-accent-blue">Active Employees</div>
                <div className="mt-1.5 text-2xl font-extrabold text-slate-900">
                  {exec.kpis.active_employees !== null
                    ? exec.kpis.active_employees.toLocaleString()
                    : "Unlabeled"}
                </div>
              </div>
              <div>
                <div className="text-xs font-semibold text-accent-blue">Total Attrition</div>
                <div className="mt-1.5 text-2xl font-extrabold text-slate-900">
                  {exec.kpis.total_attrition !== null
                    ? exec.kpis.total_attrition.toLocaleString()
                    : "Unlabeled"}
                </div>
              </div>
              <div>
                <div className="text-xs font-semibold text-accent-blue">Attrition Rate</div>
                <div className="mt-1.5 text-2xl font-extrabold text-slate-900">
                  {exec.kpis.attrition_rate !== null
                    ? `${(exec.kpis.attrition_rate * 100).toFixed(2)}%`
                    : "N/A"}
                </div>
              </div>
              <div>
                <div className="text-xs font-semibold text-accent-blue">Avg Monthly Hrs</div>
                <div className="mt-1.5 text-2xl font-extrabold text-slate-900">
                  {exec.kpis.avg_hours !== null ? exec.kpis.avg_hours : "N/A"}
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-sm lg:col-span-4">
            <h2 className="mb-3 text-center text-sm font-bold text-accent-blue">
              Attrition by Salary Tier
            </h2>
            {exec.salary_lollipop.length > 0 ? (
              <div className="space-y-3">
                {exec.salary_lollipop.map((item, idx) => {
                  const isSuppressed = item.count === null || item.count === undefined;
                  const pct = isSuppressed
                    ? 12
                    : Math.max(12, Math.round((item.count / maxLollipop) * 100));
                  const color = isSuppressed
                    ? "#94A3B8"
                    : LOLLIPOP_COLORS[idx % LOLLIPOP_COLORS.length];
                  return (
                    <div key={item.label} className="flex items-center gap-2.5">
                      <span className="w-14 text-right text-xs font-medium capitalize text-slate-600">
                        {item.label}
                      </span>
                      <div className="relative flex flex-1 items-center">
                        <div
                          className="h-2 rounded-full"
                          style={{ width: `${pct}%`, backgroundColor: color }}
                        />
                        <span
                          className="-ml-2 inline-flex h-6 min-w-[28px] items-center justify-center rounded-full px-1.5 text-[10px] font-bold text-white shadow-sm"
                          style={{ backgroundColor: color }}
                        >
                          {isSuppressed ? "n<5" : item.count}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-center text-xs text-slate-500">
                Salary tier column not present in this dataset.
              </p>
            )}
          </div>
        </div>
      )}

      {/* Row 2: Dept Pie | Monthly Hours Histogram | Dept x Salary Heatmap */}
      {exec && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-4">
            <h2 className="mb-2 text-center text-sm font-bold text-accent-blue">
              Attrition by Department
            </h2>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={exec.dept_pie}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="48%"
                    outerRadius={74}
                    label={({ percent }) => `${(percent * 100).toFixed(1)}%`}
                    labelLine={false}
                  >
                    {exec.dept_pie.map((_, idx) => (
                      <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-4">
            <h2 className="mb-2 text-center text-sm font-bold text-accent-blue">
              Employees by {exec.hours_hist_col || "Distribution"}
            </h2>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={exec.hours_hist} margin={{ top: 18, right: 6, left: -18, bottom: 0 }}>
                  <XAxis dataKey="bin" tick={{ fill: "#475569", fontSize: 10 }} />
                  <YAxis tick={{ fill: "#94A3B8", fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="count" radius={[3, 3, 0, 0]}>
                    <LabelList dataKey="count" position="top" fill="#334155" fontSize={9} />
                    {exec.hours_hist.map((entry, idx) => {
                      const ratio = entry.count / maxHist;
                      const fill = ratio > 0.85 ? "#1E3A8A" : ratio > 0.55 ? "#3B6FB6" : "#8BB8E8";
                      return <Cell key={idx} fill={fill} />;
                    })}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-4">
            <h2 className="mb-2 text-center text-sm font-bold text-accent-blue">
              Department × Salary Attrition Matrix
            </h2>
            {exec.heatmap_rows.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-xs">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1 pr-2 text-left font-semibold">Department</th>
                      <th className="px-2 py-1 text-center font-semibold">Low</th>
                      <th className="px-2 py-1 text-center font-semibold">Med</th>
                      <th className="px-2 py-1 text-center font-semibold">High</th>
                    </tr>
                  </thead>
                  <tbody>
                    {exec.heatmap_rows.map((row) => (
                      <tr key={row.department} className="border-t border-slate-100">
                        <td className="py-1 pr-2 font-medium text-slate-700">
                          {row.department}
                        </td>
                        {(["low", "medium", "high"] as const).map((sal) => {
                          const v = row[sal];
                          const bg = heatCellBg(v, maxHeat);
                          const isDark = v !== null && v / maxHeat > 0.55;
                          return (
                            <td
                              key={sal}
                              className="px-2 py-1 text-center font-semibold"
                              style={{
                                backgroundColor: bg,
                                color: isDark ? "#FFFFFF" : "#1E293B",
                              }}
                            >
                              {v === null ? "—" : v}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-slate-500">Heatmap requires department, salary, and target.</p>
            )}
          </div>
        </div>
      )}

      {/* Row 3: Tenure Horizontal Bars (Left) + Top 5 Dept Donut Rings (Right) */}
      {exec && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-4">
            <h2 className="mb-2 text-center text-sm font-bold text-accent-blue">
              Attrition by Tenure
            </h2>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={exec.tenure_bars}
                  layout="vertical"
                  margin={{ top: 4, right: 32, left: 10, bottom: 4 }}
                >
                  <XAxis type="number" hide />
                  <YAxis
                    type="category"
                    dataKey="label"
                    width={52}
                    tick={{ fill: "#334155", fontSize: 11 }}
                  />
                  <Tooltip />
                  <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                    <LabelList dataKey="value" position="right" fill="#334155" fontSize={11} />
                    {exec.tenure_bars.map((_, idx) => (
                      <Cell
                        key={idx}
                        fill={idx === 0 ? "#1E3A8A" : idx < 3 ? "#4A80B8" : "#93C5FD"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-8">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-bold text-accent-blue">
                Attrition by Department (Retained vs. Attrited)
              </h2>
              <div className="flex items-center gap-3 text-xs text-slate-600">
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-sm bg-accent-blue" /> Retained
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-sm bg-accent-rose" /> Attrited
                </span>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              {exec.dept_donuts.map((d) => {
                const ringData = [
                  { name: "Retained", value: d.retained },
                  { name: "Attrited", value: d.attrited },
                ];
                return (
                  <div key={d.name} className="flex flex-col items-center">
                    <div className="relative h-28 w-28">
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie
                            data={ringData}
                            dataKey="value"
                            innerRadius={28}
                            outerRadius={42}
                            startAngle={90}
                            endAngle={-270}
                          >
                            <Cell fill="#1F6FEB" />
                            <Cell fill="#E879A9" />
                          </Pie>
                          <Tooltip />
                        </PieChart>
                      </ResponsiveContainer>
                      <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs font-bold text-slate-800">
                        {d.attrited}
                      </div>
                    </div>
                    <span className="mt-1 text-center text-xs font-medium text-slate-700">
                      {d.name}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Row 4: Workflow Readiness & Active Model Snapshot */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Workflow Readiness">
          <DataTable rows={readinessRows} />
        </Card>

        {am ? (
          <Card title={`Active Model: ${am.model_name} (${am.version_tag})`}>
            <DataTable
              rows={[
                {
                  Accuracy: fmt(am.metrics.accuracy),
                  Precision: fmt(am.metrics.precision),
                  Recall: fmt(am.metrics.recall),
                  "F1 Score": fmt(am.metrics.f1),
                  "ROC-AUC": fmt(am.metrics.roc_auc),
                  "PR-AUC": fmt(am.metrics.pr_auc),
                  "Test Support": am.metrics.support,
                },
              ]}
            />
            <p className="mt-2 text-xs text-slate-500">
              Evaluated on {am.test_size.toLocaleString()} held-out test rows (trained on{" "}
              {am.train_size.toLocaleString()} rows).
            </p>
          </Card>
        ) : (
          <Card title="Active Model">
            <p className="text-sm text-slate-500">No trained model loaded.</p>
          </Card>
        )}
      </div>

      {r.actionable_messages.length > 0 && (
        <Card title="Schema & Compatibility Notes">
          {r.actionable_messages.map((msg, i) => (
            <AlertBanner key={i} tone="warning">
              {msg}
            </AlertBanner>
          ))}
        </Card>
      )}
    </div>
  );
}
