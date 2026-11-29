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
import type { HealthResponse, OverviewResponse, PageId } from "./types/api";

export function App() {
  const [currentPage, setCurrentPage] = useState<PageId>("Overview Dashboard");
  const [sourceMode, setSourceMode] = useState<
    "Original Dataset" | "Custom CSV Upload"
  >("Original Dataset");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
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
  const modelKey = health?.selected_model_key;

  return (
    <div className="flex min-h-screen flex-col bg-canvas lg:flex-row">
      <Sidebar
        currentPage={currentPage}
        onNavigate={setCurrentPage}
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
        <ErrorBoundary>
          {currentPage === "Overview Dashboard" && (
            <OverviewPage overview={overview} />
          )}
          {currentPage === "Dataset Explorer" && (
            <DatasetExplorerPage datasetFp={datasetFp} />
          )}
          {currentPage === "Data Quality" && (
            <DataQualityPage datasetFp={datasetFp} />
          )}
          {currentPage === "Model Training" && (
            <ModelTrainingPage overview={overview} onRefresh={refresh} />
          )}
          {currentPage === "Model Evaluation" && (
            <ModelEvaluationPage overview={overview} />
          )}
          {currentPage === "Model Comparison" && (
            <ModelComparisonPage modelKey={modelKey} />
          )}
          {currentPage === "Prediction Explorer" && (
            <PredictionExplorerPage overview={overview} />
          )}
          {currentPage === "Explainable AI" && (
            <ExplainableAiPage overview={overview} />
          )}
          {currentPage === "Workforce Analytics" && (
            <WorkforceAnalyticsPage datasetFp={datasetFp} />
          )}
          {currentPage === "Model Monitoring" && <ModelMonitoringPage />}
          {currentPage === "Reports & Documentation" && <ReportsDocsPage />}
        </ErrorBoundary>
      </main>
    </div>
  );
}
