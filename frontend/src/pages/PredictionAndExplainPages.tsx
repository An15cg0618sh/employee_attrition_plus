import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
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
  PageHeader,
  ResponsibleNotice,
} from "../components/ui";
import type {
  AnalyticsFilters,
  BatchPredictionResponse,
  GlobalExplainResponse,
  LocalExplainResponse,
  OverviewResponse,
  SampleRecordResponse,
  SinglePredictionResponse,
} from "../types/api";

export function PredictionExplorerPage({
  overview,
  filters,
}: {
  overview: OverviewResponse | null;
  filters: AnalyticsFilters;
}) {
  const [threshold, setThreshold] = useState(0.5);
  const [batchRes, setBatchRes] = useState<BatchPredictionResponse | null>(null);
  const [sample, setSample] = useState<SampleRecordResponse | null>(null);
  const [formValues, setFormValues] = useState<Record<string, string | number>>({});
  const [singleRes, setSingleRes] = useState<SinglePredictionResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setBatchRes(null);
    if (!overview?.active_model) return;
    api
      .getSampleRecord(0, filters)
      .then((res) => {
        setSample(res);
        const init: Record<string, string | number> = {};
        Object.entries(res.record).forEach(([k, v]) => {
          init[k] = v ?? 0;
        });
        setFormValues(init);
      })
      .catch(() => {});
  }, [
    overview?.dataset_fingerprint,
    overview?.active_model?.model_id,
    filters.department,
    filters.salary,
  ]);

  if (!overview?.active_model) {
    return (
      <>
        <PageHeader
          title="Prediction Explorer"
          subtitle="Score compatible batches or demonstration records."
        />
        <AlertBanner tone="warning">No active model loaded.</AlertBanner>
      </>
    );
  }

  const canPredict = overview.readiness?.can_predict;

  const handleBatch = async () => {
    setErr(null);
    try {
      setBatchRes(await api.predictBatch(threshold, filters));
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  const handleSingle = async () => {
    setErr(null);
    try {
      setSingleRes(await api.predictSingle(formValues, threshold));
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <>
      <PageHeader
        title="Prediction Explorer"
        subtitle="Score compatible batches in aggregate or inspect single demonstration records."
      />
      <ResponsibleNotice text="Predictions are statistical estimates from historical patterns, not facts about an individual. Do not use scores for automated employment decisions." />
      {err && <AlertBanner tone="error">{err}</AlertBanner>}

      <Card title="Aggregate Batch Scoring">
        <div className="mb-3 max-w-xs">
          <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="pred-threshold">
            Classification Threshold
          </label>
          <input
            id="pred-threshold"
            type="number"
            min={0.1}
            max={0.9}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-sm"
          />
        </div>
        {canPredict ? (
          <button
            type="button"
            onClick={handleBatch}
            className="rounded-md bg-accent-blue px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700"
          >
            Run Aggregate Batch Prediction
          </button>
        ) : (
          <AlertBanner tone="warning">
            Current dataset is incompatible with the active model.
          </AlertBanner>
        )}

        {batchRes && (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
              <KpiCard label="Records Scored" value={batchRes.total_records.toLocaleString()} />
              <KpiCard
                label="Predicted Positive"
                value={batchRes.predicted_positive_count.toLocaleString()}
              />
              <KpiCard
                label="Predicted Positive Rate"
                value={`${(batchRes.predicted_positive_rate * 100).toFixed(2)}%`}
              />
              <KpiCard
                label="Mean Score"
                value={
                  batchRes.mean_probability !== null
                    ? batchRes.mean_probability.toFixed(4)
                    : "N/A"
                }
              />
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={batchRes.probability_bins}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="probability_range" tick={{ fill: "#334155", fontSize: 12 }} />
                  <YAxis tick={{ fill: "#64748B", fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#1F6FEB" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </Card>

      <Card title="Demonstration Record Explorer">
        {sample && (
          <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {Object.keys(sample.record).map((key) => {
              const opts = sample.options[key];
              return (
                <div key={key}>
                  <label className="mb-1 block text-xs font-semibold text-slate-600">{key}</label>
                  {opts ? (
                    <select
                      value={String(formValues[key] ?? opts[0])}
                      onChange={(e) => setFormValues({ ...formValues, [key]: e.target.value })}
                      className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-sm"
                    >
                      {opts.map((o) => (
                        <option key={o} value={o}>
                          {o}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      step="any"
                      value={Number(formValues[key] ?? 0)}
                      onChange={(e) =>
                        setFormValues({ ...formValues, [key]: Number(e.target.value) })
                      }
                      className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-sm"
                    />
                  )}
                </div>
              );
            })}
          </div>
        )}
        <button
          type="button"
          onClick={handleSingle}
          className="rounded-md border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-800 hover:bg-subtle"
        >
          Predict Demonstration Record
        </button>

        {singleRes && (
          <div className="mt-4 grid grid-cols-1 gap-3.5 sm:grid-cols-3">
            <KpiCard
              label="Predicted Class"
              value={singleRes.predicted_label === 1 ? "1 (Attrition)" : "0 (Retained)"}
            />
            <KpiCard
              label="Model Score"
              value={
                singleRes.predicted_probability !== null
                  ? singleRes.predicted_probability.toFixed(4)
                  : "N/A"
              }
            />
            <KpiCard label="Statistical Band" value={singleRes.risk_band} />
          </div>
        )}
      </Card>
    </>
  );
}

export function ExplainableAiPage({
  overview,
  filters,
}: {
  overview: OverviewResponse | null;
  filters: AnalyticsFilters;
}) {
  const [maxSamples, setMaxSamples] = useState(150);
  const [rowIndex, setRowIndex] = useState(0);
  const [globalRes, setGlobalRes] = useState<GlobalExplainResponse | null>(null);
  const [localRes, setLocalRes] = useState<LocalExplainResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setGlobalRes(null);
    setLocalRes(null);
  }, [
    overview?.dataset_fingerprint,
    overview?.active_model?.model_id,
    filters.department,
    filters.salary,
  ]);

  if (!overview?.readiness?.can_predict || !overview?.active_model) {
    return (
      <>
        <PageHeader title="Explainable AI" subtitle="SHAP global & local explanations." />
        <AlertBanner tone="warning">
          Load a schema-compatible dataset and active model first.
        </AlertBanner>
      </>
    );
  }

  const handleGlobal = async () => {
    setBusy(true);
    setErr(null);
    try {
      setGlobalRes(await api.explainGlobal(maxSamples, filters));
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleLocal = async () => {
    setBusy(true);
    setErr(null);
    try {
      setLocalRes(await api.explainLocal(rowIndex, filters));
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader
        title="Explainable AI"
        subtitle="Inspect global feature attributions and local record contributions using SHAP with deterministic fallbacks."
      />
      {err && <AlertBanner tone="error">{err}</AlertBanner>}

      <Card title="Global Feature Importance">
        <div className="mb-3 max-w-xs">
          <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="exp-samples">
            Sample Size
          </label>
          <input
            id="exp-samples"
            type="number"
            min={50}
            max={300}
            step={50}
            value={maxSamples}
            onChange={(e) => setMaxSamples(Number(e.target.value))}
            className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-sm"
          />
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={handleGlobal}
          className="rounded-md bg-accent-blue px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
        >
          Compute Global Explanation
        </button>

        {globalRes && (
          <div className="mt-4 space-y-4">
            <ResponsibleNotice text={globalRes.disclaimer} />
            <p className="text-xs text-slate-600">
              Method used: <strong>{globalRes.method_used}</strong>
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={globalRes.importance} layout="vertical" margin={{ left: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                  <XAxis type="number" tick={{ fill: "#64748B", fontSize: 12 }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={140}
                    tick={{ fill: "#334155", fontSize: 12 }}
                  />
                  <Tooltip />
                  <Bar dataKey="importance" fill="#1F6FEB" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <DataTable rows={globalRes.importance} />
          </div>
        )}
      </Card>

      <Card title="Local Explanation (Demonstration Record)">
        <div className="mb-3 max-w-xs">
          <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="exp-row">
            Row Index
          </label>
          <input
            id="exp-row"
            type="number"
            min={0}
            value={rowIndex}
            onChange={(e) => setRowIndex(Number(e.target.value))}
            className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-sm"
          />
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={handleLocal}
          className="rounded-md border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-800 hover:bg-subtle disabled:opacity-50"
        >
          Explain Selected Record
        </button>

        {localRes && (
          <div className="mt-4 space-y-4">
            <p className="text-xs text-slate-600">
              Row #{localRes.row_index} — Method: <strong>{localRes.method_used}</strong> |
              Predicted Probability:{" "}
              <strong>
                {localRes.predicted_probability !== null
                  ? localRes.predicted_probability.toFixed(4)
                  : "N/A"}
              </strong>
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={localRes.contributions} layout="vertical" margin={{ left: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                  <XAxis type="number" tick={{ fill: "#64748B", fontSize: 12 }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={140}
                    tick={{ fill: "#334155", fontSize: 12 }}
                  />
                  <ReferenceLine x={0} stroke="#CBD5E1" />
                  <Tooltip />
                  <Bar dataKey="contribution" radius={[0, 4, 4, 0]}>
                    {localRes.contributions.map((entry, idx) => (
                      <Cell
                        key={idx}
                        fill={entry.contribution > 0 ? "#E879A9" : "#1F6FEB"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <DataTable rows={localRes.contributions} />
          </div>
        )}
      </Card>
    </>
  );
}
