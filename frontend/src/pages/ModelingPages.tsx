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
  LoadingSkeleton,
  PageHeader,
} from "../components/ui";
import type {
  AnalyticsFilters,
  ComparisonResponse,
  OverviewResponse,
} from "../types/api";

export function ModelTrainingPage({
  overview,
  filters,
  onRefresh,
}: {
  overview: OverviewResponse | null;
  filters: AnalyticsFilters;
  onRefresh: () => Promise<void>;
}) {
  const [algo, setAlgo] = useState("random_forest");
  const [testSize, setTestSize] = useState(0.2);
  const [cvFolds, setCvFolds] = useState(5);
  const [nIter, setNIter] = useState(6);
  const [busy, setBusy] = useState(false);
  const [trainMsg, setTrainMsg] = useState<string | null>(null);
  const [optSummary, setOptSummary] = useState<Record<string, unknown> | null>(null);
  const [err, setErr] = useState<string | null>(null);

  if (!overview) return <LoadingSkeleton />;
  if (!overview.dataset_loaded || !overview.readiness?.can_train) {
    return (
      <>
        <PageHeader
          title="Model Training"
          subtitle="Train leakage-free pipelines on labeled data."
        />
        <AlertBanner tone="error">
          Training requires a valid binary target column. Select one in the sidebar.
        </AlertBanner>
      </>
    );
  }

  const features = [
    ...overview.readiness.numerical_columns,
    ...overview.readiness.categorical_columns,
  ].filter((c) => c !== overview.target_column);

  const handleTrain = async () => {
    setBusy(true);
    setErr(null);
    setTrainMsg(null);
    try {
      const res = await api.trainModel({
        feature_cols: features,
        model_type: algo,
        test_size: testSize,
        cv_folds: cvFolds,
        use_class_weight: true,
        department: filters.department,
        salary: filters.salary,
      });
      setTrainMsg(res.message);
      await onRefresh();
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleOptimize = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await api.optimizeModel({ n_iter: nIter, cv_folds: 3 });
      setOptSummary(res.search_summary);
      setTrainMsg(res.message);
      await onRefresh();
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader
        title="Model Training"
        subtitle="Train leakage-free pipelines and run bounded hyperparameter search strictly on the training split."
      />
      {err && <AlertBanner tone="error">{err}</AlertBanner>}
      {trainMsg && <AlertBanner tone="success">{trainMsg}</AlertBanner>}

      <Card title="1. Train Baseline Model">
        <div className="mb-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="train-algo">
              Algorithm
            </label>
            <select
              id="train-algo"
              value={algo}
              onChange={(e) => setAlgo(e.target.value)}
              className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-sm"
            >
              {Object.entries(overview.supported_model_types || {}).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="train-split">
              Test Split (0.1–0.4)
            </label>
            <input
              id="train-split"
              type="number"
              min={0.1}
              max={0.4}
              step={0.05}
              value={testSize}
              onChange={(e) => setTestSize(Number(e.target.value))}
              className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="train-cv">
              CV Folds (Train Only)
            </label>
            <input
              id="train-cv"
              type="number"
              min={2}
              max={10}
              step={1}
              value={cvFolds}
              onChange={(e) => setCvFolds(Number(e.target.value))}
              className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-sm"
            />
          </div>
        </div>
        <p className="mb-3 text-xs text-slate-500">
          Features ({features.length}): {features.join(", ")}
        </p>
        <button
          type="button"
          disabled={busy}
          onClick={handleTrain}
          className="rounded-md bg-accent-blue px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
        >
          {busy ? "Working..." : "Train Baseline Model"}
        </button>
      </Card>

      <Card title="2. Bounded Hyperparameter Optimization">
        <p className="mb-3 text-xs text-slate-500">
          RandomizedSearchCV runs strictly on X_train; protected disk artifacts are never overwritten.
        </p>
        <div className="mb-3 max-w-xs">
          <label className="mb-1 block text-xs font-semibold text-slate-600" htmlFor="opt-iter">
            Search Iterations
          </label>
          <input
            id="opt-iter"
            type="number"
            min={2}
            max={15}
            step={1}
            value={nIter}
            onChange={(e) => setNIter(Number(e.target.value))}
            className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-sm"
          />
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={handleOptimize}
          className="rounded-md border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-800 hover:bg-subtle disabled:opacity-50"
        >
          Run Optimization on Training Split
        </button>
        {optSummary && (
          <pre className="mt-3 overflow-x-auto rounded-md border border-slate-200 bg-canvas p-3 text-xs">
            {JSON.stringify(optSummary, null, 2)}
          </pre>
        )}
      </Card>
    </>
  );
}

export function ModelEvaluationPage({ overview }: { overview: OverviewResponse | null }) {
  const am = overview?.active_model;
  if (!am) {
    return (
      <>
        <PageHeader title="Model Evaluation" subtitle="Inspect held-out test metrics." />
        <AlertBanner tone="warning">No active model available.</AlertBanner>
      </>
    );
  }
  const m = am.metrics;
  const cm = m.confusion_matrix;
  const fmt = (v: number | null) => (v === null ? "N/A" : v.toFixed(4));

  return (
    <>
      <PageHeader
        title="Model Evaluation"
        subtitle={`Held-out test performance for ${am.model_name} (${am.version_tag}).`}
      />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Classification Metrics">
          <DataTable
            rows={[
              { Metric: "Accuracy", Value: fmt(m.accuracy) },
              { Metric: "Precision", Value: fmt(m.precision) },
              { Metric: "Recall", Value: fmt(m.recall) },
              { Metric: "F1 Score", Value: fmt(m.f1) },
              { Metric: "ROC-AUC", Value: fmt(m.roc_auc) },
              { Metric: "PR-AUC", Value: fmt(m.pr_auc) },
            ]}
          />
        </Card>
        <Card title={`Confusion Matrix (${m.support.toLocaleString()} Test Rows)`}>
          <DataTable
            rows={[
              { "Actual \\ Pred": "Actual 0 (Retained)", "Pred 0": cm[0][0], "Pred 1": cm[0][1] },
              { "Actual \\ Pred": "Actual 1 (Attrited)", "Pred 0": cm[1][0], "Pred 1": cm[1][1] },
            ]}
          />
        </Card>
      </div>
    </>
  );
}

export function ModelComparisonPage({ modelKey }: { modelKey?: string }) {
  const [data, setData] = useState<ComparisonResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api
      .getComparison()
      .then(setData)
      .catch((e: Error) => setErr(e.message));
  }, [modelKey]);

  if (err) return <AlertBanner tone="error">{err}</AlertBanner>;
  if (!data) return <LoadingSkeleton label="Loading model comparison..." />;

  const chartData = data.models.map((m) => ({
    name: `${String(m.model_name)} (${String(m.version_tag)})`,
    f1: Number(m.f1 ?? 0),
    roc_auc: Number(m.roc_auc ?? 0),
  }));

  return (
    <>
      <PageHeader
        title="Model Comparison"
        subtitle="Compare baseline, optimized, and custom session models on held-out metrics."
      />
      <Card title="Comparison Table">
        <DataTable rows={data.models} />
      </Card>
      <Card title="F1 & ROC-AUC Comparison">
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: "#334155", fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fill: "#64748B", fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="f1" name="F1 Score" fill="#1F6FEB" radius={[4, 4, 0, 0]} />
              <Bar dataKey="roc_auc" name="ROC-AUC" fill="#6366F1" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </>
  );
}
