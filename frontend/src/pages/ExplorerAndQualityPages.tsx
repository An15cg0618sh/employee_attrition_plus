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
  ActiveFilterBar,
  AlertBanner,
  Card,
  DataTable,
  KpiCard,
  LoadingSkeleton,
  PageHeader,
} from "../components/ui";
import type { AnalyticsFilters, ExplorerResponse, QualityResponse } from "../types/api";

export function DatasetExplorerPage({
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
  const [data, setData] = useState<ExplorerResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setErr(null);
    api
      .getExplorer(filters)
      .then(setData)
      .catch((e: Error) => setErr(e.message));
  }, [datasetFp, filters.department, filters.salary]);

  if (err) return <AlertBanner tone="error">{err}</AlertBanner>;
  if (!data) return <LoadingSkeleton label="Loading dataset explorer..." />;

  const breakdownData = data.target_breakdown.map((row) => ({
    label: String(row[data.target_column || "target"] ?? "N/A"),
    count: Number(row.count ?? 0),
  }));

  return (
    <>
      <PageHeader
        title="Dataset Explorer"
        subtitle="Inspect distributions, summary statistics, correlations, and class balance."
      />
      <ActiveFilterBar
        filters={filters}
        options={data.filters}
        onChange={onFiltersChange}
        onReset={onResetFilters}
      />
      <div className="mb-4 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Raw Rows" value={data.row_count.toLocaleString()} />
        <KpiCard label="Columns" value={data.col_count} />
        <KpiCard label="Duplicate Rows" value={data.duplicate_rows.toLocaleString()} />
        <KpiCard
          label="Missing Cells"
          value={`${data.total_missing_cells.toLocaleString()} (${data.missing_pct}%)`}
        />
      </div>

      {breakdownData.length > 0 && (
        <Card title={`Class Balance (${data.target_column})`}>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={breakdownData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="label" tick={{ fill: "#334155", fontSize: 12 }} />
                <YAxis tick={{ fill: "#64748B", fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#1F6FEB" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Numerical Summary">
          <DataTable rows={data.numeric_summary} />
        </Card>
        <Card title="Categorical Summary">
          <DataTable rows={data.categorical_summary} />
        </Card>
      </div>

      <Card title="Sample Preview (First 20 Rows, Identifiers Hidden)">
        <DataTable rows={data.preview_rows} columns={data.preview_columns} />
      </Card>
    </>
  );
}

export function DataQualityPage({
  datasetFp,
  filters,
}: {
  datasetFp?: string;
  filters: AnalyticsFilters;
}) {
  const [data, setData] = useState<QualityResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setErr(null);
    api
      .getQuality(filters)
      .then(setData)
      .catch((e: Error) => setErr(e.message));
  }, [datasetFp, filters.department, filters.salary]);

  if (err) return <AlertBanner tone="error">{err}</AlertBanner>;
  if (!data) return <LoadingSkeleton label="Loading data quality checks..." />;

  return (
    <>
      <PageHeader
        title="Data Quality"
        subtitle="Check column completeness, duplicate records, identifier flags, and schema compatibility."
      />
      <div className="mb-4 grid grid-cols-1 gap-3.5 sm:grid-cols-3">
        <KpiCard label="Duplicate Columns" value={data.duplicate_columns.length} />
        <KpiCard label="Duplicate Rows" value={data.duplicate_rows.toLocaleString()} />
        <KpiCard
          label="Identifier Columns"
          value={data.identifier_columns_detected.length}
        />
      </div>

      <Card title="Column Completeness & Types">
        <DataTable rows={data.missing_by_column} />
      </Card>

      <Card title="Schema & Quality Findings">
        {data.actionable_messages.length > 0 ? (
          data.actionable_messages.map((m, i) => (
            <AlertBanner key={i} tone="warning">
              {m}
            </AlertBanner>
          ))
        ) : (
          <AlertBanner tone="success">No structural schema issues detected.</AlertBanner>
        )}
      </Card>
    </>
  );
}
