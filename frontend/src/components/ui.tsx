import React from "react";

export function PageHeader({
  title,
  subtitle,
}: {
  title: string;
  subtitle: string;
}) {
  return (
    <header className="mb-4">
      <h1 className="text-2xl font-bold tracking-tight text-slate-900">
        {title}
      </h1>
      <p className="mt-1 text-sm text-slate-600">{subtitle}</p>
    </header>
  );
}

export function ResponsibleNotice({ text }: { text: string }) {
  return (
    <div className="mb-5 rounded-lg border border-slate-200 border-l-4 border-l-accent-blue bg-white px-4 py-3 text-sm text-slate-700 shadow-sm">
      <span className="font-semibold text-slate-900">Responsible Use: </span>
      {text}
    </div>
  );
}

export function KpiCard({
  label,
  value,
}: {
  label: string;
  value: string | number;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-4 py-3.5 shadow-sm">
      <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
        {label}
      </div>
      <div className="mt-1 text-2xl font-bold text-slate-900">{value}</div>
    </div>
  );
}

export function Card({
  title,
  children,
  className = "",
}: {
  title?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`mb-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm ${className}`}
    >
      {title && (
        <h2 className="mb-3 text-base font-semibold text-slate-900">{title}</h2>
      )}
      {children}
    </section>
  );
}

export function AlertBanner({
  tone,
  children,
}: {
  tone: "warning" | "error" | "success";
  children: React.ReactNode;
}) {
  const styles =
    tone === "error"
      ? "border-red-200 bg-red-50 text-red-800"
      : tone === "warning"
        ? "border-amber-200 bg-amber-50 text-amber-900"
        : "border-emerald-200 bg-emerald-50 text-emerald-800";
  return (
    <div className={`mb-3 rounded-lg border px-3.5 py-2.5 text-sm ${styles}`}>
      {children}
    </div>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const s = status.toLowerCase();
  const cls =
    s === "healthy"
      ? "bg-emerald-50 text-emerald-800 border-emerald-200"
      : s === "warning"
        ? "bg-amber-50 text-amber-800 border-amber-200"
        : s === "critical"
          ? "bg-red-50 text-red-800 border-red-200"
          : "bg-slate-100 text-slate-700 border-slate-200";
  return (
    <span
      className={`inline-block rounded-full border px-2.5 py-0.5 text-xs font-bold uppercase tracking-wide ${cls}`}
    >
      {status}
    </span>
  );
}

export function DataTable({
  rows,
  columns,
}: {
  rows: Record<string, unknown>[];
  columns?: string[];
}) {
  if (!rows || rows.length === 0) {
    return <p className="text-sm text-slate-500">No rows to display.</p>;
  }
  const cols = columns || Object.keys(rows[0]);
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-left text-sm">
        <thead>
          <tr className="border-b border-slate-200 bg-canvas">
            {cols.map((c) => (
              <th
                key={c}
                className="whitespace-nowrap px-3 py-2 text-[11px] font-bold uppercase tracking-wider text-slate-500"
              >
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, idx) => (
            <tr
              key={idx}
              className="border-b border-slate-100 hover:bg-slate-50/70"
            >
              {cols.map((c) => {
                const v = r[c];
                const display =
                  typeof v === "boolean"
                    ? v
                      ? "Yes"
                      : "No"
                    : v === null || v === undefined
                      ? "—"
                      : String(v);
                return (
                  <td key={c} className="px-3 py-2 text-slate-800">
                    {display}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function LoadingSkeleton({ label = "Loading..." }: { label?: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500 shadow-sm">
      {label}
    </div>
  );
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { error: Error | null }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { error: null };
  }
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  render() {
    if (this.state.error) {
      return (
        <AlertBanner tone="error">
          Unexpected UI error: {this.state.error.message}
        </AlertBanner>
      );
    }
    return this.props.children;
  }
}
