import { PAGES, type HealthResponse, type OverviewResponse, type PageId } from "../types/api";

interface SidebarProps {
  currentPage: PageId;
  onNavigate: (page: PageId) => void;
  overview: OverviewResponse | null;
  health: HealthResponse | null;
  sourceMode: "Original Dataset" | "Custom CSV Upload";
  onSourceModeChange: (mode: "Original Dataset" | "Custom CSV Upload") => void;
  onReloadOriginal: () => void;
  onUploadCsv: (file: File) => void;
  onTargetChange: (col: string) => void;
  onModelChange: (key: string) => void;
}

export function Sidebar({
  currentPage,
  onNavigate,
  overview,
  health,
  sourceMode,
  onSourceModeChange,
  onReloadOriginal,
  onUploadCsv,
  onTargetChange,
  onModelChange,
}: SidebarProps) {
  const columns = overview?.columns ?? [];
  const targetOptions = ["(Unlabeled)", ...columns];

  return (
    <aside className="w-full shrink-0 border-b border-slate-200 bg-white px-4 py-5 lg:w-72 lg:border-b-0 lg:border-r">
      <div className="mb-3">
        <h2 className="text-lg font-bold tracking-tight text-slate-900">
          Workforce Analytics
        </h2>
        <p className="text-xs text-slate-500">Attrition Prediction &amp; SHAP XAI</p>
      </div>

      <nav className="flex flex-col gap-0.5" aria-label="Pages">
        {PAGES.map((page) => {
          const active = page === currentPage;
          return (
            <button
              key={page}
              type="button"
              data-page={page}
              onClick={() => onNavigate(page)}
              className={`nav-btn w-full rounded-md px-2.5 py-2 text-left text-sm transition ${
                active
                  ? "bg-blue-50 font-semibold text-accent-blue"
                  : "font-medium text-slate-600 hover:bg-subtle hover:text-slate-900"
              }`}
            >
              {page}
            </button>
          );
        })}
      </nav>

      <hr className="my-4 border-slate-200" />

      <section className="space-y-2.5">
        <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
          Active Dataset
        </h3>
        <div className="grid grid-cols-2 gap-1 rounded-md bg-subtle p-1">
          <button
            type="button"
            id="btn-src-original"
            onClick={() => {
              onSourceModeChange("Original Dataset");
              onReloadOriginal();
            }}
            className={`rounded px-2 py-1 text-xs font-medium transition ${
              sourceMode === "Original Dataset"
                ? "bg-white font-semibold text-slate-900 shadow-sm"
                : "text-slate-600"
            }`}
          >
            Original
          </button>
          <button
            type="button"
            id="btn-src-custom"
            onClick={() => onSourceModeChange("Custom CSV Upload")}
            className={`rounded px-2 py-1 text-xs font-medium transition ${
              sourceMode === "Custom CSV Upload"
                ? "bg-white font-semibold text-slate-900 shadow-sm"
                : "text-slate-600"
            }`}
          >
            Custom CSV
          </button>
        </div>

        {sourceMode === "Original Dataset" ? (
          <button
            type="button"
            id="btn-reload-original"
            onClick={onReloadOriginal}
            className="w-full rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-subtle"
          >
            Reload Original Dataset
          </button>
        ) : (
          <div>
            <label
              htmlFor="csv-file-input"
              className="mb-1 block text-xs font-semibold text-slate-600"
            >
              Upload CSV File
            </label>
            <input
              id="csv-file-input"
              type="file"
              accept=".csv"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onUploadCsv(f);
                e.target.value = "";
              }}
              className="w-full text-xs text-slate-600"
            />
          </div>
        )}

        {overview?.dataset_loaded && overview.snapshot && (
          <p id="dataset-meta" className="text-xs text-slate-500">
            Loaded: <span className="font-medium text-slate-700">{overview.source_name}</span> (
            {overview.snapshot.raw_rows.toLocaleString()} rows × {overview.snapshot.col_count} cols)
          </p>
        )}

        <div>
          <label
            htmlFor="target-select"
            className="mb-1 block text-xs font-semibold text-slate-600"
          >
            Target Column
          </label>
          <select
            id="target-select"
            value={overview?.target_column || "(Unlabeled)"}
            onChange={(e) => onTargetChange(e.target.value)}
            className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900"
          >
            {targetOptions.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
      </section>

      <hr className="my-4 border-slate-200" />

      <section className="space-y-2">
        <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
          Active Model
        </h3>
        <select
          id="model-select"
          aria-label="Select Model"
          value={health?.selected_model_key || ""}
          onChange={(e) => onModelChange(e.target.value)}
          className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900"
        >
          {(health?.available_models ?? []).map((m) => (
            <option key={m.key} value={m.key}>
              {m.model_name} [{m.version_tag}]
            </option>
          ))}
        </select>
      </section>
    </aside>
  );
}
