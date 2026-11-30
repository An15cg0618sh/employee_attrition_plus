import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import { Sidebar } from "./components/Sidebar";
import { AlertBanner, ErrorBoundary } from "./components/ui";
import {
  ModelMonitoringPage,
  ReportsDocsPage,
  WorkforceAnalyticsPage,
} from "./pages/AnalyticsAndMonitoringPages";
import {
  DataQualityPage,
  DatasetExplorerPage,
} from "./pages/ExplorerAndQualityPages";
import {
  ModelComparisonPage,
  ModelEvaluationPage,
  ModelTrainingPage,
} from "./pages/ModelingPages";
import { OverviewPage } from "./pages/OverviewPage";
import {
  ExplainableAiPage,
  PredictionExplorerPage,
} from "./pages/PredictionAndExplainPages";
import {
  PAGE_SLUGS,
  PAGES,
  pageFromHash,
  type AnalyticsFilters,
  type HealthResponse,
  type OverviewResponse,
  type PageId,
} from "./types/api";

const DEFAULT_FILTERS: AnalyticsFilters = { department: "All", salary: "All" };
const STORAGE_PAGE_KEY = "ea_active_page";
const STORAGE_FILTERS_KEY = "ea_analytics_filters";
const STORAGE_FP_KEY = "ea_last_dataset_fp";
const STORAGE_TARGET_KEY = "ea_last_target_col";

function readInitialPage(): PageId {
  const fromHash = pageFromHash(window.location.hash);
  if (fromHash) return fromHash;
  try {
    const stored = sessionStorage.getItem(STORAGE_PAGE_KEY);
    if (stored && (PAGES as string[]).includes(stored)) {
      return stored as PageId;
    }
  } catch {
    // Ignore storage access errors
  }
  return "Overview Dashboard";
}

function readInitialFilters(): AnalyticsFilters {
  try {
    const raw = sessionStorage.getItem(STORAGE_FILTERS_KEY);
    if (!raw) return DEFAULT_FILTERS;
    const parsed = JSON.parse(raw) as Partial<AnalyticsFilters>;
    return {
      department: typeof parsed.department === "string" && parsed.department ? parsed.department : "All",
      salary: typeof parsed.salary === "string" && parsed.salary ? parsed.salary : "All",
    };
  } catch {
    return DEFAULT_FILTERS;
  }
}

export function App() {
  const [currentPage, setCurrentPage] = useState<PageId>(readInitialPage);
  const [sourceMode, setSourceMode] = useState<
    "Original Dataset" | "Custom CSV Upload"
  >("Original Dataset");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [filters, setFilters] = useState<AnalyticsFilters>(readInitialFilters);
  const [globalErr, setGlobalErr] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [ov, hl] = await Promise.all([api.getOverview(), api.getHealth()]);
      setOverview(ov);
      setHealth(hl);
      if (ov.source_mode === "Custom CSV Upload") {
        setSourceMode("Custom CSV Upload");
      } else {
        setSourceMode("Original Dataset");
      }
      setGlobalErr(null);
    } catch (e: unknown) {
      setGlobalErr(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleReloadOriginal = async () => {
    try {
      await api.reloadOriginal();
      await refresh();
    } catch (e: unknown) {
      setGlobalErr(e instanceof Error ? e.message : String(e));
    }
  };

  const handleUploadCsv = async (file: File) => {
    try {
      await api.uploadCsv(file);
      await refresh();
    } catch (e: unknown) {
      setGlobalErr(e instanceof Error ? e.message : String(e));
    }
  };

  const handleTargetChange = async (col: string) => {
    try {
      await api.setTarget(col);
      await refresh();
    } catch (e: unknown) {
      setGlobalErr(e instanceof Error ? e.message : String(e));
    }
  };

  const handleModelChange = async (key: string) => {
    try {
      await api.selectModel(key);
      await refresh();
    } catch (e: unknown) {
      setGlobalErr(e instanceof Error ? e.message : String(e));
    }
  };

  const datasetFp = overview?.dataset_fingerprint;
  const targetCol = overview?.target_column;
  const modelKey = health?.selected_model_key;
  const filtersActive =
    filters.department !== "All" || filters.salary !== "All";
  const isArtifactOnlyTab =
    currentPage === "Model Evaluation" ||
    currentPage === "Model Comparison" ||
    currentPage === "Reports & Documentation";

  const handleNavigate = useCallback((page: PageId) => {
    setCurrentPage(page);
    try {
      sessionStorage.setItem(STORAGE_PAGE_KEY, page);
    } catch {
      // Ignore storage access errors
    }
    const targetHash = `#${PAGE_SLUGS[page]}`;
    if (window.location.hash !== targetHash) {
      window.location.hash = targetHash;
    }
  }, []);

  useEffect(() => {
    const targetHash = `#${PAGE_SLUGS[currentPage]}`;
    if (!pageFromHash(window.location.hash)) {
      window.history.replaceState(null, "", targetHash);
    }
    try {
      sessionStorage.setItem(STORAGE_PAGE_KEY, currentPage);
    } catch {
      // Ignore storage access errors
    }
  }, [currentPage]);

  useEffect(() => {
    const onHashChange = () => {
      const next = pageFromHash(window.location.hash) ?? "Overview Dashboard";
      setCurrentPage(next);
      try {
        sessionStorage.setItem(STORAGE_PAGE_KEY, next);
      } catch {
        // Ignore storage access errors
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_FILTERS_KEY, JSON.stringify(filters));
    } catch {
      // Ignore storage access errors
    }
  }, [filters]);

  useEffect(() => {
    if (!datasetFp || targetCol === undefined) return;
    try {
      const prevFp = sessionStorage.getItem(STORAGE_FP_KEY);
      const prevTarget = sessionStorage.getItem(STORAGE_TARGET_KEY);
      if (
        (prevFp !== null && prevFp !== datasetFp) ||
        (prevTarget !== null && prevTarget !== targetCol)
      ) {
        setFilters(DEFAULT_FILTERS);
      }
      sessionStorage.setItem(STORAGE_FP_KEY, datasetFp);
      sessionStorage.setItem(STORAGE_TARGET_KEY, targetCol);
    } catch {
      // Ignore storage access errors
    }
  }, [datasetFp, targetCol]);

  const resetFilters = useCallback(() => setFilters(DEFAULT_FILTERS), []);

  return (
    <div className="flex min-h-screen flex-col bg-canvas lg:flex-row">
      <Sidebar
        currentPage={currentPage}
        onNavigate={handleNavigate}
        overview={overview}
        health={health}
        sourceMode={sourceMode}
        onSourceModeChange={setSourceMode}
        onReloadOriginal={handleReloadOriginal}
        onUploadCsv={handleUploadCsv}
        onTargetChange={handleTargetChange}
        onModelChange={handleModelChange}
      />

      <main className="mx-auto w-full max-w-6xl flex-1 px-6 py-7 pb-14">
        {globalErr && <AlertBanner tone="error">{globalErr}</AlertBanner>}
        {filtersActive && (
          <div
            data-testid="global-filter-banner"
            className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-blue-200 bg-blue-50/90 px-4 py-2 text-xs text-slate-800"
          >
            <div>
              <span className="font-bold text-accent-blue">Active Filters: </span>
              <span>
                {[
                  filters.department !== "All"
                    ? `Department = ${filters.department}`
                    : null,
                  filters.salary !== "All" ? `Salary = ${filters.salary}` : null,
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
              {isArtifactOnlyTab && (
                <span className="ml-2 text-slate-500">
                  (Pre-trained model held-out metrics &amp; saved docs remain unfiltered.)
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={resetFilters}
              className="rounded-md border border-blue-200 bg-white px-2.5 py-1 font-semibold text-accent-blue hover:bg-blue-100"
            >
              Reset Filters
            </button>
          </div>
        )}
        <ErrorBoundary>
          {currentPage === "Overview Dashboard" && (
            <OverviewPage
              overview={overview}
              filters={filters}
              onFiltersChange={setFilters}
              onResetFilters={resetFilters}
            />
          )}
          {currentPage === "Dataset Explorer" && (
            <DatasetExplorerPage
              datasetFp={datasetFp}
              filters={filters}
              onFiltersChange={setFilters}
              onResetFilters={resetFilters}
            />
          )}
          {currentPage === "Data Quality" && (
            <DataQualityPage datasetFp={datasetFp} filters={filters} />
          )}
          {currentPage === "Model Training" && (
            <ModelTrainingPage
              overview={overview}
              filters={filters}
              onRefresh={refresh}
            />
          )}
          {currentPage === "Model Evaluation" && (
            <ModelEvaluationPage overview={overview} />
          )}
          {currentPage === "Model Comparison" && (
            <ModelComparisonPage modelKey={modelKey} />
          )}
          {currentPage === "Prediction Explorer" && (
            <PredictionExplorerPage overview={overview} filters={filters} />
          )}
          {currentPage === "Explainable AI" && (
            <ExplainableAiPage overview={overview} filters={filters} />
          )}
          {currentPage === "Workforce Analytics" && (
            <WorkforceAnalyticsPage
              datasetFp={datasetFp}
              filters={filters}
              onFiltersChange={setFilters}
              onResetFilters={resetFilters}
            />
          )}
          {currentPage === "Model Monitoring" && (
            <ModelMonitoringPage filters={filters} />
          )}
          {currentPage === "Reports & Documentation" && <ReportsDocsPage />}
        </ErrorBoundary>
      </main>
    </div>
  );
}
