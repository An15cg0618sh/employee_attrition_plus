const PAGES = [
  "Overview Dashboard",
  "Dataset Explorer",
  "Data Quality",
  "Model Training",
  "Model Evaluation",
  "Model Comparison",
  "Prediction Explorer",
  "Explainable AI",
  "Workforce Analytics",
  "Model Monitoring",
  "Reports & Documentation",
];

const state = {
  currentPage: "Overview Dashboard",
  overview: null,
  health: null,
  lastTrainMessage: null,
  lastOptimizeSummary: null,
  lastBatchPrediction: null,
  lastSinglePrediction: null,
  lastGlobalExplain: null,
  lastLocalExplain: null,
  lastMonitoringReport: null,
  lastMonitoringError: null,
};

function esc(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  return Number(val).toFixed(digits);
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, options);
  const contentType = resp.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const msg = typeof data === "object" && data.detail ? data.detail : String(data);
    throw new Error(msg || `HTTP ${resp.status}`);
  }
  return data;
}

function renderNav() {
  const nav = document.getElementById("nav-list");
  nav.innerHTML = PAGES.map(
    (p) =>
      `<button type="button" class="nav-btn ${p === state.currentPage ? "active" : ""}" data-page="${esc(p)}">${esc(p)}</button>`
  ).join("");

  nav.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.currentPage = btn.dataset.page;
      renderNav();
      renderPage();
    });
  });
}

function renderTable(rows, columns = null) {
  if (!rows || rows.length === 0) {
    return `<p class="caption">No rows to display.</p>`;
  }
  const cols = columns || Object.keys(rows[0]);
  const thead = `<thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map(
      (r) =>
        `<tr>${cols
          .map((c) => {
            const v = r[c];
            if (typeof v === "boolean") return `<td>${v ? "Yes" : "No"}</td>`;
            if (v === null || v === undefined) return `<td>—</td>`;
            return `<td>${esc(v)}</td>`;
          })
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  return `<div class="table-wrap"><table class="data-table">${thead}${tbody}</table></div>`;
}

function renderHorizontalBarSvg(items, labelKey, valueKey, colorFn = null) {
  if (!items || items.length === 0) return "";
  const width = 620;
  const rowH = 30;
  const padL = 155;
  const padR = 60;
  const height = items.length * rowH + 24;
  const maxAbs = Math.max(...items.map((d) => Math.abs(Number(d[valueKey]) || 0)), 1e-6);
  const hasNeg = items.some((d) => Number(d[valueKey]) < 0);
  const zeroX = hasNeg ? padL + (width - padL - padR) / 2 : padL;
  const scale = (width - padL - padR) / (hasNeg ? 2 * maxAbs : maxAbs);

  const bars = items
    .map((d, i) => {
      const val = Number(d[valueKey]) || 0;
      const y = 12 + i * rowH;
      const barW = Math.max(2, Math.abs(val) * scale);
      const x = val >= 0 ? zeroX : zeroX - barW;
      const fill = colorFn ? colorFn(val, d) : "#1F6FEB";
      const valX = val >= 0 ? x + barW + 6 : x - 6;
      const anchor = val >= 0 ? "start" : "end";
      return `
        <text x="${padL - 8}" y="${y + 16}" text-anchor="end" font-size="11.5" fill="#334155">${esc(d[labelKey])}</text>
        <rect x="${x}" y="${y + 4}" width="${barW}" height="18" rx="3" fill="${fill}" />
        <text x="${valX}" y="${y + 16}" text-anchor="${anchor}" font-size="11" fill="#475569">${val.toFixed(4)}</text>
      `;
    })
    .join("");

  const axisLine = `<line x1="${zeroX}" y1="6" x2="${zeroX}" y2="${height - 8}" stroke="#CBD5E1" stroke-width="1" />`;
  return `<svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img">${axisLine}${bars}</svg>`;
}

function renderVerticalBarSvg(items, labelKey, valueKey, color = "#1F6FEB") {
  if (!items || items.length === 0) return "";
  const width = 620;
  const height = 240;
  const padL = 45;
  const padB = 46;
  const padT = 18;
  const chartW = width - padL - 20;
  const chartH = height - padB - padT;
  const maxVal = Math.max(...items.map((d) => Number(d[valueKey]) || 0), 1e-6);
  const step = chartW / items.length;
  const barW = Math.max(10, Math.min(44, step * 0.62));

  const bars = items
    .map((d, i) => {
      const val = Number(d[valueKey]) || 0;
      const barH = (val / maxVal) * chartH;
      const x = padL + i * step + (step - barW) / 2;
      const y = padT + chartH - barH;
      const lbl = String(d[labelKey]).slice(0, 12);
      return `
        <rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="3" fill="${color}" />
        <text x="${x + barW / 2}" y="${y - 4}" text-anchor="middle" font-size="10.5" fill="#475569">${Number.isInteger(val) ? val : val.toFixed(1)}</text>
        <text x="${x + barW / 2}" y="${height - 18}" text-anchor="middle" font-size="10.5" fill="#334155">${esc(lbl)}</text>
      `;
    })
    .join("");

  return `<svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img">
    <line x1="${padL}" y1="${padT + chartH}" x2="${width - 12}" y2="${padT + chartH}" stroke="#CBD5E1" />
    ${bars}
  </svg>`;
}

function syncSidebarControls() {
  const ov = state.overview;
  const hl = state.health;
  if (!ov) return;

  const isOrig = ov.source_mode === "Original Dataset";
  document.getElementById("btn-src-original").classList.toggle("active", isOrig);
  document.getElementById("btn-src-custom").classList.toggle("active", !isOrig);
  document.getElementById("original-controls").classList.toggle("hidden", !isOrig);
  document.getElementById("custom-controls").classList.toggle("hidden", isOrig);

  if (ov.dataset_loaded) {
    document.getElementById("dataset-meta").textContent =
      `Loaded: ${ov.source_name} (${ov.snapshot.raw_rows.toLocaleString()} rows × ${ov.snapshot.col_count} cols)`;
    const targetSel = document.getElementById("target-select");
    const opts = ["(Unlabeled)", ...(ov.columns || [])];
    targetSel.innerHTML = opts
      .map((c) => `<option value="${esc(c)}" ${c === ov.target_column ? "selected" : ""}>${esc(c)}</option>`)
      .join("");
  }

  if (hl && hl.available_models) {
    const modelSel = document.getElementById("model-select");
    modelSel.innerHTML = hl.available_models
      .map(
        (m) =>
          `<option value="${esc(m.key)}" ${m.key === hl.selected_model_key ? "selected" : ""}>${esc(m.model_name)} [${esc(m.version_tag)}]</option>`
      )
      .join("");
  }
}

async function refreshCoreState() {
  const [ov, hl] = await Promise.all([apiFetch("/api/overview"), apiFetch("/api/health")]);
  state.overview = ov;
  state.health = hl;
  syncSidebarControls();
}

function pageHeader(title, subtitle, notice = null) {
  const noticeHtml = notice
    ? `<div class="rai-callout"><strong>Responsible Use:</strong> ${esc(notice)}</div>`
    : "";
  return `
    <header class="page-header">
      <h1 class="page-title">${esc(title)}</h1>
      <p class="page-subtitle">${esc(subtitle)}</p>
    </header>
    ${noticeHtml}
  `;
}

function statusBadge(status) {
  const s = (status || "").toLowerCase();
  const cls = s === "healthy" ? "badge-healthy" : s === "warning" ? "badge-warning" : s === "critical" ? "badge-critical" : "badge-neutral";
  return `<span class="badge ${cls}">${esc(status)}</span>`;
}

async function renderOverview(el) {
  const ov = state.overview;
  if (!ov || !ov.dataset_loaded) {
    el.innerHTML =
      pageHeader("Overview Dashboard", "Dataset readiness and model overview.", ov?.responsible_ai_notice) +
      `<div class="alert alert-error">No valid dataset loaded. Upload a valid CSV or reload the original dataset.</div>`;
    return;
  }
  const s = ov.snapshot;
  const r = ov.readiness;
  const am = ov.active_model;

  const readinessRows = [
    { Workflow: "Exploratory Analysis", Status: r.can_explore ? "Ready" : "Blocked", Scope: "Tabular summaries & correlations" },
    { Workflow: "Saved Model Prediction", Status: r.can_predict ? "Ready" : "Incompatible", Scope: "Batch scoring & demonstration record" },
    { Workflow: "Custom Model Training", Status: r.can_train ? "Ready" : "Needs Binary Label", Scope: "Session-isolated pipeline training" },
    { Workflow: "Drift Monitoring", Status: r.can_monitor ? "Ready" : "Incompatible", Scope: "PSI, KS, categorical drift & history" },
  ];

  const modelCard = am
    ? `<div class="card">
        <h2 class="card-title">Active Model: ${esc(am.model_name)} (${esc(am.version_tag)})</h2>
        ${renderTable([
          {
            Accuracy: fmtNum(am.metrics.accuracy),
            Precision: fmtNum(am.metrics.precision),
            Recall: fmtNum(am.metrics.recall),
            "F1 Score": fmtNum(am.metrics.f1),
            "ROC-AUC": fmtNum(am.metrics.roc_auc),
            "PR-AUC": fmtNum(am.metrics.pr_auc),
            "Test Support": am.metrics.support,
          },
        ])}
        <p class="caption">Evaluated on ${am.test_size.toLocaleString()} held-out test rows (trained on ${am.train_size.toLocaleString()} rows).</p>
      </div>`
    : `<div class="card"><p class="caption">No trained model loaded.</p></div>`;

  const msgsHtml =
    r.actionable_messages && r.actionable_messages.length
      ? `<div class="card"><h2 class="card-title">Schema &amp; Compatibility Notes</h2>${r.actionable_messages
          .map((m) => `<div class="alert alert-warning">${esc(m)}</div>`)
          .join("")}</div>`
      : "";

  el.innerHTML =
    pageHeader(
      "Overview Dashboard",
      "Dataset readiness, workflow eligibility, and active model performance at a glance.",
      ov.responsible_ai_notice
    ) +
    `<div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Total Employees (Raw)</div><div class="kpi-value">${s.raw_rows.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Active Employees</div><div class="kpi-value">${s.retained_count !== null ? s.retained_count.toLocaleString() : "Unlabeled"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Total Attrition</div><div class="kpi-value">${s.attrition_count !== null ? s.attrition_count.toLocaleString() : "Unlabeled"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Attrition Rate</div><div class="kpi-value">${s.attrition_rate !== null ? (s.attrition_rate * 100).toFixed(2) + "%" : s.loaded_models_count + " Models"}</div></div>
    </div>
    <p class="caption">Raw rows: ${s.raw_rows.toLocaleString()} | Deduplicated: ${s.deduplicated_rows.toLocaleString()} | Loaded models: ${s.loaded_models_count} | Target: <code>${esc(ov.target_column)}</code></p>
    <div class="card"><h2 class="card-title">Workflow Readiness</h2>${renderTable(readinessRows)}</div>
    ${msgsHtml}
    ${modelCard}`;
}

async function renderDatasetExplorer(el) {
  const data = await apiFetch("/api/explorer");
  const targetCard =
    data.target_breakdown && data.target_breakdown.length
      ? `<div class="card"><h2 class="card-title">Class Balance (${esc(data.target_column)})</h2>${renderVerticalBarSvg(data.target_breakdown, data.target_column, "count", "#1F6FEB")}</div>`
      : "";

  el.innerHTML =
    pageHeader("Dataset Explorer", "Inspect distributions, summary statistics, correlations, and class balance.") +
    `<div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Raw Rows</div><div class="kpi-value">${data.row_count.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Columns</div><div class="kpi-value">${data.col_count}</div></div>
      <div class="kpi-card"><div class="kpi-label">Duplicate Rows</div><div class="kpi-value">${data.duplicate_rows.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Missing Cells</div><div class="kpi-value">${data.total_missing_cells.toLocaleString()} (${data.missing_pct}%)</div></div>
    </div>
    ${targetCard}
    <div class="grid-2">
      <div class="card"><h2 class="card-title">Numerical Summary</h2>${renderTable(data.numeric_summary)}</div>
      <div class="card"><h2 class="card-title">Categorical Summary</h2>${renderTable(data.categorical_summary)}</div>
    </div>
    <div class="card"><h2 class="card-title">Sample Preview (First 20 Rows, Identifiers Hidden)</h2>${renderTable(data.preview_rows, data.preview_columns)}</div>`;
}

async function renderDataQuality(el) {
  const data = await apiFetch("/api/quality");
  const msgs = data.actionable_messages.length
    ? data.actionable_messages.map((m) => `<div class="alert alert-warning">${esc(m)}</div>`).join("")
    : `<div class="alert alert-success">No structural schema issues detected.</div>`;

  el.innerHTML =
    pageHeader("Data Quality", "Check column completeness, duplicate records, identifier flags, and schema compatibility.") +
    `<div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Duplicate Columns</div><div class="kpi-value">${data.duplicate_columns.length}</div></div>
      <div class="kpi-card"><div class="kpi-label">Duplicate Rows</div><div class="kpi-value">${data.duplicate_rows.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Identifier Columns</div><div class="kpi-value">${data.identifier_columns_detected.length}</div></div>
    </div>
    <div class="card"><h2 class="card-title">Column Completeness &amp; Types</h2>${renderTable(data.missing_by_column)}</div>
    <div class="card"><h2 class="card-title">Schema &amp; Quality Findings</h2>${msgs}</div>`;
}

async function renderModelTraining(el) {
  const ov = state.overview;
  if (!ov || !ov.dataset_loaded || !ov.readiness.can_train) {
    el.innerHTML =
      pageHeader("Model Training", "Train leakage-free classification pipelines on labeled data.") +
      `<div class="alert alert-error">Training requires a valid binary target column. Select one in the sidebar.</div>`;
    return;
  }
  const features = [...ov.readiness.numerical_columns, ...ov.readiness.categorical_columns].filter(
    (c) => c !== ov.target_column
  );
  const algoOptions = Object.entries(ov.supported_model_types)
    .map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`)
    .join("");

  el.innerHTML =
    pageHeader("Model Training", "Train leakage-free pipelines and run bounded hyperparameter search strictly on the training split.") +
    `<div class="card">
      <h2 class="card-title">1. Train Baseline Model</h2>
      <div class="grid-3">
        <div>
          <label class="field-label" for="train-algo">Algorithm</label>
          <select id="train-algo" class="select-input">${algoOptions}</select>
        </div>
        <div>
          <label class="field-label" for="train-split">Test Split (0.1–0.4)</label>
          <input id="train-split" type="number" class="number-input" value="0.2" min="0.1" max="0.4" step="0.05" />
        </div>
        <div>
          <label class="field-label" for="train-cv">CV Folds (Train Only)</label>
          <input id="train-cv" type="number" class="number-input" value="5" min="2" max="10" step="1" />
        </div>
      </div>
      <p class="caption">Features (${features.length}): ${esc(features.join(", "))}</p>
      <button type="button" class="btn btn-primary" id="btn-train-model">Train Baseline Model</button>
      <div id="train-feedback" style="margin-top:0.75rem;">${state.lastTrainMessage ? `<div class="alert alert-success">${esc(state.lastTrainMessage)}</div>` : ""}</div>
    </div>
    <div class="card">
      <h2 class="card-title">2. Bounded Hyperparameter Optimization</h2>
      <p class="caption">RandomizedSearchCV runs strictly on X_train; protected disk artifacts are never overwritten.</p>
      <div style="max-width:240px;margin-bottom:0.75rem;">
        <label class="field-label" for="opt-iter">Search Iterations</label>
        <input id="opt-iter" type="number" class="number-input" value="6" min="2" max="15" step="1" />
      </div>
      <button type="button" class="btn btn-secondary" id="btn-optimize-model">Run Optimization on Training Split</button>
      <div id="opt-feedback" style="margin-top:0.75rem;">${state.lastOptimizeSummary ? `<pre class="doc-pre">${esc(JSON.stringify(state.lastOptimizeSummary, null, 2))}</pre>` : ""}</div>
    </div>`;

  document.getElementById("btn-train-model").addEventListener("click", async () => {
    const fb = document.getElementById("train-feedback");
    fb.innerHTML = `<p class="caption">Training pipeline...</p>`;
    try {
      const res = await apiFetch("/api/models/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          feature_cols: features,
          model_type: document.getElementById("train-algo").value,
          test_size: Number(document.getElementById("train-split").value),
          cv_folds: Number(document.getElementById("train-cv").value),
          use_class_weight: true,
        }),
      });
      state.lastTrainMessage = res.message;
      await refreshCoreState();
      fb.innerHTML = `<div class="alert alert-success">${esc(res.message)}</div>`;
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });

  document.getElementById("btn-optimize-model").addEventListener("click", async () => {
    const fb = document.getElementById("opt-feedback");
    fb.innerHTML = `<p class="caption">Running bounded RandomizedSearchCV...</p>`;
    try {
      const res = await apiFetch("/api/models/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n_iter: Number(document.getElementById("opt-iter").value),
          cv_folds: 3,
        }),
      });
      state.lastOptimizeSummary = res.search_summary;
      await refreshCoreState();
      fb.innerHTML = `<div class="alert alert-success">${esc(res.message)}</div><pre class="doc-pre">${esc(JSON.stringify(res.search_summary, null, 2))}</pre>`;
    } catch (err) {
      fb.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });
}

async function renderModelEvaluation(el) {
  const am = state.overview?.active_model;
  if (!am) {
    el.innerHTML = pageHeader("Model Evaluation", "Inspect held-out test metrics.") + `<div class="alert alert-warning">No active model available.</div>`;
    return;
  }
  const m = am.metrics;
  const cm = m.confusion_matrix;
  const metricsRows = [
    { Metric: "Accuracy", Value: fmtNum(m.accuracy) },
    { Metric: "Precision", Value: fmtNum(m.precision) },
    { Metric: "Recall", Value: fmtNum(m.recall) },
    { Metric: "F1 Score", Value: fmtNum(m.f1) },
    { Metric: "ROC-AUC", Value: fmtNum(m.roc_auc) },
    { Metric: "PR-AUC", Value: fmtNum(m.pr_auc) },
  ];
  const cmRows = [
    { "Actual \\ Pred": "Actual 0 (Retained)", "Pred 0": cm[0][0], "Pred 1": cm[0][1] },
    { "Actual \\ Pred": "Actual 1 (Attrited)", "Pred 0": cm[1][0], "Pred 1": cm[1][1] },
  ];
  el.innerHTML =
    pageHeader("Model Evaluation", `Held-out test performance for ${am.model_name} (${am.version_tag}).`) +
    `<div class="grid-2">
      <div class="card"><h2 class="card-title">Classification Metrics</h2>${renderTable(metricsRows)}</div>
      <div class="card"><h2 class="card-title">Confusion Matrix (${m.support.toLocaleString()} Test Rows)</h2>${renderTable(cmRows)}</div>
    </div>`;
}

async function renderModelComparison(el) {
  const data = await apiFetch("/api/models/comparison");
  const chartItems = data.models.map((m) => ({
    label: `${m.model_name} (${m.version_tag})`.slice(0, 22),
    f1: m.f1,
  }));
  el.innerHTML =
    pageHeader("Model Comparison", "Compare baseline, optimized, and custom session models on held-out metrics.") +
    `<div class="card"><h2 class="card-title">Comparison Table</h2>${renderTable(data.models)}</div>
    <div class="card"><h2 class="card-title">F1 Score Comparison</h2>${renderHorizontalBarSvg(chartItems, "label", "f1", () => "#1F6FEB")}</div>`;
}

async function renderPredictionExplorer(el) {
  const ov = state.overview;
  if (!ov?.active_model) {
    el.innerHTML = pageHeader("Prediction Explorer", "Score compatible batches or demonstration records.") + `<div class="alert alert-warning">No active model loaded.</div>`;
    return;
  }
  const canPred = ov.readiness?.can_predict;
  const batchSection = canPred
    ? `<button type="button" class="btn btn-primary" id="btn-run-batch">Run Aggregate Batch Prediction</button>
       <div id="batch-out" style="margin-top:0.85rem;"></div>`
    : `<div class="alert alert-warning">Current dataset is incompatible with the active model.</div>`;

  const sample = await apiFetch("/api/predict/sample-record/0");
  const fieldsHtml = Object.entries(sample.record)
    .map(([k, v]) => {
      if (sample.options && sample.options[k]) {
        const opts = sample.options[k].map((o) => `<option value="${esc(o)}" ${String(v) === o ? "selected" : ""}>${esc(o)}</option>`).join("");
        return `<div><label class="field-label">${esc(k)}</label><select class="select-input pred-field" data-key="${esc(k)}">${opts}</select></div>`;
      }
      return `<div><label class="field-label">${esc(k)}</label><input type="number" step="any" class="number-input pred-field" data-key="${esc(k)}" value="${esc(v ?? 0)}" /></div>`;
    })
    .join("");

  el.innerHTML =
    pageHeader(
      "Prediction Explorer",
      "Score compatible batches in aggregate or inspect single demonstration records.",
      "Predictions are statistical estimates from historical patterns, not facts about an individual. Do not use scores for automated employment decisions."
    ) +
    `<div class="card">
      <h2 class="card-title">Aggregate Batch Scoring</h2>
      <div style="max-width:220px;margin-bottom:0.75rem;">
        <label class="field-label" for="pred-threshold">Classification Threshold</label>
        <input id="pred-threshold" type="number" class="number-input" value="0.5" min="0.1" max="0.9" step="0.05" />
      </div>
      ${batchSection}
    </div>
    <div class="card">
      <h2 class="card-title">Demonstration Record Explorer</h2>
      <div class="grid-3" style="margin-bottom:0.85rem;">${fieldsHtml}</div>
      <button type="button" class="btn btn-secondary" id="btn-run-single">Predict Demonstration Record</button>
      <div id="single-out" style="margin-top:0.85rem;"></div>
    </div>`;

  const btnBatch = document.getElementById("btn-run-batch");
  if (btnBatch) {
    btnBatch.addEventListener("click", async () => {
      const out = document.getElementById("batch-out");
      try {
        const res = await apiFetch("/api/predict/batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ threshold: Number(document.getElementById("pred-threshold").value) }),
        });
        out.innerHTML = `
          <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">Records Scored</div><div class="kpi-value">${res.total_records.toLocaleString()}</div></div>
            <div class="kpi-card"><div class="kpi-label">Predicted Positive</div><div class="kpi-value">${res.predicted_positive_count.toLocaleString()}</div></div>
            <div class="kpi-card"><div class="kpi-label">Predicted Positive Rate</div><div class="kpi-value">${(res.predicted_positive_rate * 100).toFixed(2)}%</div></div>
            <div class="kpi-card"><div class="kpi-label">Mean Score</div><div class="kpi-value">${fmtNum(res.mean_probability)}</div></div>
          </div>
          ${renderVerticalBarSvg(res.probability_bins, "probability_range", "count", "#1F6FEB")}
        `;
      } catch (err) {
        out.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
      }
    });
  }

  document.getElementById("btn-run-single").addEventListener("click", async () => {
    const record = {};
    document.querySelectorAll(".pred-field").forEach((inp) => {
      record[inp.dataset.key] = inp.tagName === "SELECT" ? inp.value : Number(inp.value);
    });
    const out = document.getElementById("single-out");
    try {
      const res = await apiFetch("/api/predict/single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          record,
          threshold: Number(document.getElementById("pred-threshold").value),
        }),
      });
      out.innerHTML = `
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-label">Predicted Class</div><div class="kpi-value">${res.predicted_label === 1 ? "1 (Attrition)" : "0 (Retained)"}</div></div>
          <div class="kpi-card"><div class="kpi-label">Model Score</div><div class="kpi-value">${fmtNum(res.predicted_probability)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Statistical Band</div><div class="kpi-value" style="font-size:1.1rem;">${esc(res.risk_band)}</div></div>
        </div>`;
    } catch (err) {
      out.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });
}

async function renderExplainableAi(el) {
  const ov = state.overview;
  if (!ov?.readiness?.can_predict || !ov?.active_model) {
    el.innerHTML = pageHeader("Explainable AI", "SHAP global & local explanations.") + `<div class="alert alert-warning">Load a schema-compatible dataset and active model first.</div>`;
    return;
  }

  el.innerHTML =
    pageHeader("Explainable AI", "Inspect global feature attributions and local record contributions using SHAP with deterministic fallbacks.") +
    `<div class="card">
      <h2 class="card-title">Global Feature Importance</h2>
      <div style="max-width:220px;margin-bottom:0.75rem;">
        <label class="field-label" for="exp-samples">Sample Size</label>
        <input id="exp-samples" type="number" class="number-input" value="150" min="50" max="300" step="50" />
      </div>
      <button type="button" class="btn btn-primary" id="btn-global-exp">Compute Global Explanation</button>
      <div id="global-exp-out" style="margin-top:0.85rem;"></div>
    </div>
    <div class="card">
      <h2 class="card-title">Local Explanation (Demonstration Record)</h2>
      <div style="max-width:220px;margin-bottom:0.75rem;">
        <label class="field-label" for="exp-row">Row Index</label>
        <input id="exp-row" type="number" class="number-input" value="0" min="0" />
      </div>
      <button type="button" class="btn btn-secondary" id="btn-local-exp">Explain Selected Record</button>
      <div id="local-exp-out" style="margin-top:0.85rem;"></div>
    </div>`;

  document.getElementById("btn-global-exp").addEventListener("click", async () => {
    const out = document.getElementById("global-exp-out");
    out.innerHTML = `<p class="caption">Computing global attributions...</p>`;
    try {
      const res = await apiFetch("/api/explain/global", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_samples: Number(document.getElementById("exp-samples").value) }),
      });
      out.innerHTML = `
        <div class="rai-callout"><strong>Disclaimer:</strong> ${esc(res.disclaimer)}</div>
        <p class="caption">Method used: <strong>${esc(res.method_used)}</strong></p>
        ${renderHorizontalBarSvg(res.importance, "feature", "importance", () => "#1F6FEB")}
        ${renderTable(res.importance)}
      `;
    } catch (err) {
      out.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });

  document.getElementById("btn-local-exp").addEventListener("click", async () => {
    const out = document.getElementById("local-exp-out");
    out.innerHTML = `<p class="caption">Computing local feature contributions...</p>`;
    try {
      const res = await apiFetch("/api/explain/local", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ row_index: Number(document.getElementById("exp-row").value) }),
      });
      out.innerHTML = `
        <p class="caption">Row #${res.row_index} — Method: <strong>${esc(res.method_used)}</strong> | Predicted Probability: <strong>${fmtNum(res.predicted_probability)}</strong></p>
        ${renderHorizontalBarSvg(res.contributions, "feature", "contribution", (v) => (v > 0 ? "#E879A9" : "#1F6FEB"))}
        ${renderTable(res.contributions)}
      `;
    } catch (err) {
      out.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });
}

async function renderWorkforceAnalytics(el, groupCol = null, numCol = null) {
  const params = new URLSearchParams();
  if (groupCol) params.set("group_col", groupCol);
  if (numCol) params.set("num_col", numCol);
  const data = await apiFetch(`/api/analytics?${params.toString()}`);
  const o = data.overview;

  const idAlert =
    o.identifier_columns_excluded && o.identifier_columns_excluded.length
      ? `<div class="alert alert-warning">Excluded identifier column(s) for privacy: ${esc(o.identifier_columns_excluded.join(", "))}</div>`
      : "";

  const catOpts = data.categorical_columns
    .map((c) => `<option value="${esc(c)}" ${c === data.selected_group_col ? "selected" : ""}>${esc(c)}</option>`)
    .join("");
  const numOpts = data.numerical_columns
    .map((c) => `<option value="${esc(c)}" ${c === data.selected_num_col ? "selected" : ""}>${esc(c)}</option>`)
    .join("");

  const yMetric = data.group_summary[0] && "attrition_rate_pct" in data.group_summary[0] ? "attrition_rate_pct" : "headcount";
  const chartGroups = data.group_summary.filter((r) => r[yMetric] !== null && r[yMetric] !== undefined);

  el.innerHTML =
    pageHeader(
      "Workforce Analytics",
      "Explore aggregate workforce trends with automatic identifier stripping and small-group privacy suppression.",
      data.notice
    ) +
    idAlert +
    `<div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Total Employees (Raw)</div><div class="kpi-value">${o.total_records.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Active Employees (Raw)</div><div class="kpi-value">${o.retained_count !== null ? o.retained_count.toLocaleString() : "Unlabeled"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Total Attrition (Raw)</div><div class="kpi-value">${o.attrition_count !== null ? o.attrition_count.toLocaleString() : "Unlabeled"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Attrition Rate (Raw)</div><div class="kpi-value">${o.attrition_rate !== null ? (o.attrition_rate * 100).toFixed(2) + "%" : "Unlabeled"}</div></div>
    </div>
    <p class="caption">Denominator: ${o.total_records.toLocaleString()} raw rows (${o.duplicate_rows.toLocaleString()} exact duplicates). Groups with headcount &lt; 5 have attrition counts/rates masked for privacy.</p>
    <div class="card">
      <h2 class="card-title">Group Comparison</h2>
      <div style="max-width:260px;margin-bottom:0.75rem;">
        <label class="field-label" for="wa-group-col">Group By Categorical Feature</label>
        <select id="wa-group-col" class="select-input">${catOpts}</select>
      </div>
      ${renderVerticalBarSvg(chartGroups, data.selected_group_col, yMetric, "#1F6FEB")}
      ${renderTable(data.group_summary)}
    </div>
    <div class="card">
      <h2 class="card-title">Numerical Distribution</h2>
      <div style="max-width:260px;margin-bottom:0.75rem;">
        <label class="field-label" for="wa-num-col">Inspect Numerical Feature</label>
        <select id="wa-num-col" class="select-input">${numOpts}</select>
      </div>
      ${renderVerticalBarSvg(data.histogram_bins, "range", "count", "#6366F1")}
      ${renderTable(data.numerical_comparison)}
    </div>`;

  const gSel = document.getElementById("wa-group-col");
  const nSel = document.getElementById("wa-num-col");
  if (gSel) gSel.addEventListener("change", () => renderWorkforceAnalytics(el, gSel.value, nSel?.value));
  if (nSel) nSel.addEventListener("change", () => renderWorkforceAnalytics(el, gSel?.value, nSel.value));
}

async function renderModelMonitoring(el) {
  const histData = await apiFetch("/api/monitoring/history");
  const rep = state.lastMonitoringReport || histData.last_report;

  const repHtml = rep
    ? `<div class="card">
        <h2 class="card-title">Latest Batch Report ${statusBadge(rep.status)}</h2>
        <div class="rai-callout">${esc(rep.disclaimer)}</div>
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-label">Status</div><div class="kpi-value">${esc(rep.status)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Batch Rows</div><div class="kpi-value">${rep.row_count.toLocaleString()}</div></div>
          <div class="kpi-card"><div class="kpi-label">Missing Rate</div><div class="kpi-value">${(rep.data_quality.missing_rate * 100).toFixed(2)}%</div></div>
          <div class="kpi-card"><div class="kpi-label">Duplicate Rate</div><div class="kpi-value">${(rep.data_quality.duplicate_rate * 100).toFixed(2)}%</div></div>
        </div>
        <ul>${rep.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
        <h3 style="margin-top:1rem;">Numerical Drift (PSI &amp; KS Test)</h3>
        ${renderTable(rep.numerical_drift)}
        <h3 style="margin-top:1rem;">Categorical Drift</h3>
        ${renderTable(
          (rep.categorical_drift || []).map((c) => ({
            ...c,
            unseen_categories: (c.unseen_categories || []).join(", ") || "None",
            disappeared_categories: (c.disappeared_categories || []).join(", ") || "None",
          }))
        )}
      </div>`
    : "";

  const histRows = (histData.history || []).map((h) => ({
    run_id: h.run_id,
    timestamp: h.timestamp,
    status: h.status,
    model_version: h.model_version,
    row_count: h.row_count,
    missing_rate: h.data_quality?.missing_rate,
    duplicate_rate: h.data_quality?.duplicate_rate,
  }));

  el.innerHTML =
    pageHeader("Model Monitoring", "Detect data drift, schema shifts, quality regressions, and delayed performance on incoming batches.") +
    `<div class="card">
      <h2 class="card-title">Run Batch Drift Check</h2>
      <p class="caption">Reference Fingerprint: <code>${esc((histData.reference_fingerprint || "").slice(0, 16))}</code> | Reference Rows: ${histData.reference_rows?.toLocaleString() || "N/A"}</p>
      <input type="file" id="mon-file-input" accept=".csv" class="file-input" style="margin-bottom:0.75rem;" />
      <button type="button" class="btn btn-primary" id="btn-run-monitoring">Run Monitoring Check</button>
      <div id="mon-error" style="margin-top:0.75rem;">${state.lastMonitoringError ? `<div class="alert alert-error">${esc(state.lastMonitoringError)}</div>` : ""}</div>
    </div>
    ${repHtml}
    <div class="card">
      <h2 class="card-title">Monitoring History (Aggregate Only)</h2>
      <a class="btn btn-secondary" href="/api/monitoring/export" download="monitoring_summary.csv" style="margin-bottom:0.75rem;">Download Aggregate Monitoring CSV</a>
      ${renderTable(histRows)}
    </div>`;

  document.getElementById("btn-run-monitoring").addEventListener("click", async () => {
    const fileInp = document.getElementById("mon-file-input");
    if (!fileInp.files || fileInp.files.length === 0) {
      state.lastMonitoringError = "Please select an incoming batch CSV file first.";
      renderModelMonitoring(el);
      return;
    }
    const fd = new FormData();
    fd.append("file", fileInp.files[0]);
    try {
      state.lastMonitoringReport = await apiFetch("/api/monitoring/run", { method: "POST", body: fd });
      state.lastMonitoringError = null;
    } catch (err) {
      state.lastMonitoringError = err.message;
    }
    renderModelMonitoring(el);
  });
}

async function renderReportsAndDocs(el) {
  const data = await apiFetch("/api/reports/summary");
  const docOpts = data.docs.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
  el.innerHTML =
    pageHeader("Reports & Documentation", "Export aggregate model summaries and browse system, data, and responsible-AI documentation.") +
    `<div class="card">
      <h2 class="card-title">Model Summary Report</h2>
      <pre class="doc-pre">${esc(data.markdown)}</pre>
    </div>
    <div class="card">
      <h2 class="card-title">Project Documentation</h2>
      <div style="max-width:300px;margin-bottom:0.75rem;">
        <select id="doc-select" class="select-input">${docOpts}</select>
      </div>
      <pre class="doc-pre" id="doc-viewer">Loading...</pre>
    </div>`;

  const loadDoc = async (name) => {
    if (!name) return;
    const d = await apiFetch(`/api/reports/doc/${encodeURIComponent(name)}`);
    document.getElementById("doc-viewer").textContent = d.content;
  };
  const sel = document.getElementById("doc-select");
  if (sel && sel.value) await loadDoc(sel.value);
  if (sel) sel.addEventListener("change", () => loadDoc(sel.value));
}

async function renderPage() {
  const el = document.getElementById("main-content");
  try {
    if (state.currentPage === "Overview Dashboard") await renderOverview(el);
    else if (state.currentPage === "Dataset Explorer") await renderDatasetExplorer(el);
    else if (state.currentPage === "Data Quality") await renderDataQuality(el);
    else if (state.currentPage === "Model Training") await renderModelTraining(el);
    else if (state.currentPage === "Model Evaluation") await renderModelEvaluation(el);
    else if (state.currentPage === "Model Comparison") await renderModelComparison(el);
    else if (state.currentPage === "Prediction Explorer") await renderPredictionExplorer(el);
    else if (state.currentPage === "Explainable AI") await renderExplainableAi(el);
    else if (state.currentPage === "Workforce Analytics") await renderWorkforceAnalytics(el);
    else if (state.currentPage === "Model Monitoring") await renderModelMonitoring(el);
    else if (state.currentPage === "Reports & Documentation") await renderReportsAndDocs(el);
  } catch (err) {
    el.innerHTML = `<div class="alert alert-error">Error rendering view: ${esc(err.message)}</div>`;
  }
}

async function bootstrap() {
  renderNav();
  await refreshCoreState();
  await renderPage();

  document.getElementById("btn-src-original").addEventListener("click", async () => {
    await apiFetch("/api/dataset/reload", { method: "POST" });
    await refreshCoreState();
    await renderPage();
  });

  document.getElementById("btn-src-custom").addEventListener("click", () => {
    document.getElementById("btn-src-original").classList.remove("active");
    document.getElementById("btn-src-custom").classList.add("active");
    document.getElementById("original-controls").classList.add("hidden");
    document.getElementById("custom-controls").classList.remove("hidden");
  });

  document.getElementById("btn-reload-original").addEventListener("click", async () => {
    await apiFetch("/api/dataset/reload", { method: "POST" });
    await refreshCoreState();
    await renderPage();
  });

  document.getElementById("csv-file-input").addEventListener("change", async (e) => {
    if (!e.target.files || e.target.files.length === 0) return;
    const fd = new FormData();
    fd.append("file", e.target.files[0]);
    try {
      await apiFetch("/api/dataset/upload", { method: "POST", body: fd });
      await refreshCoreState();
      await renderPage();
    } catch (err) {
      document.getElementById("main-content").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });

  document.getElementById("target-select").addEventListener("change", async (e) => {
    await apiFetch("/api/dataset/target", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_column: e.target.value }),
    });
    await refreshCoreState();
    await renderPage();
  });

  document.getElementById("model-select").addEventListener("change", async (e) => {
    await apiFetch("/api/models/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_key: e.target.value }),
    });
    await refreshCoreState();
    await renderPage();
  });
}

bootstrap();
