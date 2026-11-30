# UI / UX Design Specification

## 1. Visual System & Layout Philosophy
The frontend is built with **React 19 + TypeScript + Vite + Tailwind CSS + Recharts** (`frontend/src/`) using a clean, high-contrast light analytical theme:
- **Canvas & Surfaces:** Neutral light canvas (`bg-canvas`), crisp white cards (`rounded-xl border border-slate-200 bg-white shadow-sm`), and subtle table/hover headers (`bg-subtle`).
- **Semantic Palette:** Primary interactive accent `#1F6FEB` (`accent-blue`), secondary comparison `#6366F1` / `#9D6BFF`, rose/pink highlights `#E879A9` for attrition contrast, and semantic status badges (`HEALTHY`, `WARNING`, `CRITICAL`) for drift monitoring.
- **Typography & Markdown Rendering:** Clear hierarchical headings, tabular numerals on KPI cards (`toLocaleString()`), and rich GFM Markdown rendering (`react-markdown` + `remark-gfm`) in **Reports & Documentation** instead of raw monospace `<pre>` text.

---

## 2. Navigation & 11-View Information Architecture
A persistent left sidebar ([Sidebar.tsx](file:///c:/Users/anany/OneDrive/Desktop/Project/employee_attrition_plus/frontend/src/components/Sidebar.tsx)) provides:
1. **11 Page Links:** Synced bi-directionally with URL hash slugs (`PAGE_SLUGS` in [types/api.ts](file:///c:/Users/anany/OneDrive/Desktop/Project/employee_attrition_plus/frontend/src/types/api.ts)) and `sessionStorage` so browser reloads preserve the active view and Back/Forward navigation works naturally.
2. **Active Dataset Controls:** Switch between `Original` (`data/employee_data.csv`) and `Custom CSV` upload, plus `Target Column` selector.
3. **Active Model Selector:** Switch between `baseline-v1`, `optimized-v1`, and any session-trained custom model.

| View | Visual / Interactive Highlights |
|---|---|
| **Overview Dashboard** | 6 executive KPI cards, collapsible `Filter` drawer, CSV summary `Download`, salary lollipop chart, department pie, monthly hours histogram, `department × salary` heatmap, tenure bars, and department donut rings |
| **Dataset Explorer** | Dataset KPIs, target breakdown bar chart, numerical/categorical summary tables, correlation matrix, sample preview |
| **Data Quality** | Duplicate column/row counters, per-column missingness & dtype table, schema/identifier findings |
| **Model Training** | Algorithm selector, split/CV inputs, baseline trainer, and bounded `RandomizedSearchCV` runner |
| **Model Evaluation** | Held-out classification metrics table + 2×2 confusion matrix |
| **Model Comparison** | Multi-model metrics table + grouped F1 / ROC-AUC bar chart |
| **Prediction Explorer** | Threshold slider, aggregate batch prediction KPIs, and demonstration single-record scorer |
| **Explainable AI** | Global SHAP horizontal bar chart + local record contribution waterfall/bars + method badge (`SHAP` / fallback) |
| **Workforce Analytics** | Dynamic grouping column & numerical metric selectors, attrition/headcount chart, `n < 5` suppressed summary table |
| **Model Monitoring** | Reference fingerprint header, batch CSV uploader, **Latest Batch Report** card with **Delete Report** header action, drift tables, and **Monitoring History (Aggregate Only)** |
| **Reports & Documentation** | Rendered Model Summary Report + `.md` download + dropdown selector for `docs/*.md` |

---

## 3. Cross-Tab Filter Behavior
- `filters: AnalyticsFilters` (`{ department, salary }`) lives in [App.tsx](file:///c:/Users/anany/OneDrive/Desktop/Project/employee_attrition_plus/frontend/src/App.tsx) and persists in `sessionStorage`.
- When active, a **global active-filter banner** (`data-testid="global-filter-banner"`) appears at the top of `<main>` with a one-click **Reset Filters** button.
- **Data/Analytics tabs** (`Overview Dashboard`, `Dataset Explorer`, `Data Quality`, `Workforce Analytics`) automatically re-query with active filters.
- **Action tabs** (`Prediction Explorer`, `Explainable AI`, `Model Training`, `Model Monitoring`) pass active filters when triggered.
- **Artifact-only tabs** (`Model Evaluation`, `Model Comparison`, `Reports & Documentation`) remain unfiltered and display an explicit note in the banner.
- Filters reset automatically only when `dataset_fingerprint` or `target_column` actually changes.

---

## 4. Human-in-the-Loop & Responsible Messaging
- `ResponsibleNotice` banners appear on Overview, Prediction Explorer, Explainable AI, Workforce Analytics, and Monitoring Reports.
- Every prediction and SHAP output explicitly states that patterns are **statistical associations, not causal proof**, and must not drive automated employment actions.
