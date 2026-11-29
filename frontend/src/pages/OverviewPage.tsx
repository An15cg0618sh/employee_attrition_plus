import {
  AlertBanner,
  Card,
  DataTable,
  KpiCard,
  LoadingSkeleton,
  PageHeader,
  ResponsibleNotice,
} from "../components/ui";
import type { OverviewResponse } from "../types/api";

function fmt(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
  return val.toFixed(digits);
}

export function OverviewPage({ overview }: { overview: OverviewResponse | null }) {
  if (!overview) return <LoadingSkeleton label="Loading overview..." />;

  if (!overview.dataset_loaded || !overview.snapshot || !overview.readiness) {
    return (
      <>
        <PageHeader
          title="Overview Dashboard"
          subtitle="Dataset readiness, workflow eligibility, and active model performance at a glance."
        />
        <ResponsibleNotice text={overview.responsible_ai_notice} />
        <AlertBanner tone="error">
          No valid dataset loaded. Upload a valid CSV or reload the original dataset.
        </AlertBanner>
      </>
    );
  }

  const s = overview.snapshot;
  const r = overview.readiness;
  const am = overview.active_model;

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
    <>
      <PageHeader
        title="Overview Dashboard"
        subtitle="Dataset readiness, workflow eligibility, and active model performance at a glance."
      />
      <ResponsibleNotice text={overview.responsible_ai_notice} />

      <div className="mb-2 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Total Employees (Raw)" value={s.raw_rows.toLocaleString()} />
        <KpiCard
          label="Active Employees"
          value={s.retained_count !== null ? s.retained_count.toLocaleString() : "Unlabeled"}
        />
        <KpiCard
          label="Total Attrition"
          value={s.attrition_count !== null ? s.attrition_count.toLocaleString() : "Unlabeled"}
        />
        <KpiCard
          label="Attrition Rate"
          value={
            s.attrition_rate !== null
              ? `${(s.attrition_rate * 100).toFixed(2)}%`
              : `${s.loaded_models_count} Models`
          }
        />
      </div>
      <p className="mb-4 text-xs text-slate-500">
        Raw rows: {s.raw_rows.toLocaleString()} | Deduplicated: {s.deduplicated_rows.toLocaleString()}{" "}
        | Loaded models: {s.loaded_models_count} | Target: <code>{overview.target_column}</code>
      </p>

      <Card title="Workflow Readiness">
        <DataTable rows={readinessRows} />
      </Card>

      {r.actionable_messages.length > 0 && (
        <Card title="Schema & Compatibility Notes">
          {r.actionable_messages.map((msg, i) => (
            <AlertBanner key={i} tone="warning">
              {msg}
            </AlertBanner>
          ))}
        </Card>
      )}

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
    </>
  );
}
