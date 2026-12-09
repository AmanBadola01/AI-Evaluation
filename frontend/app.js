const state = {
  datasets: [],
  selectedDatasetId: null,
  datasetOffset: 0,
  datasetPageSize: 8,
};

const byId = (id) => document.getElementById(id);

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${response.status})`);
  }
  return response.json();
}

function setConnectionStatus(message, kind = "") {
  const status = byId("connection-status");
  status.textContent = message;
  status.className = `connection-status ${kind}`.trim();
}

function formatNumber(value) {
  return new Intl.NumberFormat().format(Number(value) || 0);
}

function formatMetric(value) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return Number.isInteger(value) ? String(value) : value.toFixed(3);
  }
  return String(value ?? "—");
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString();
}

function textCell(value, className = "") {
  const cell = document.createElement("td");
  if (className) cell.className = className;
  const text = document.createElement("span");
  text.className = "cell-text";
  text.textContent = value == null || value === "" ? "—" : String(value);
  cell.append(text);
  return cell;
}

function renderDatasetList() {
  const list = byId("dataset-list");
  list.replaceChildren();
  state.datasets.forEach((dataset) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "dataset-option";
    button.setAttribute("aria-current", String(dataset.id === state.selectedDatasetId));
    const title = document.createElement("span");
    title.className = "dataset-option-title";
    title.textContent = dataset.title;
    const meta = document.createElement("span");
    meta.className = "dataset-option-meta";
    meta.textContent = `${formatNumber(dataset.count)} records · ${dataset.file}`;
    button.append(title, meta);
    button.addEventListener("click", () => {
      state.selectedDatasetId = dataset.id;
      state.datasetOffset = 0;
      renderDatasetList();
      loadDatasetDetail();
    });
    list.append(button);
  });
}

function renderBreakdown(dataset) {
  const breakdown = document.createElement("div");
  breakdown.className = "breakdown";
  Object.entries(dataset.breakdown || {}).forEach(([label, count]) => {
    const item = document.createElement("span");
    item.textContent = `${label}: ${formatNumber(count)}`;
    breakdown.append(item);
  });
  return breakdown;
}

function renderDatasetTable(dataset, records, offset, limit) {
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const header = document.createElement("tr");
  const headings = dataset.kind === "traces"
    ? ["Trace", "Timestamp", "Model", "Prompt", "Response", "Latency"]
    : ["#", "Question", "Expected response", "Context"];
  headings.forEach((label) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    header.append(th);
  });
  thead.append(header);
  const tbody = document.createElement("tbody");

  if (!records.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = headings.length;
    cell.className = "empty-cell";
    cell.textContent = "This dataset has no records.";
    row.append(cell);
    tbody.append(row);
  }

  records.forEach((record, index) => {
    const row = document.createElement("tr");
    if (dataset.kind === "traces") {
      row.append(
        textCell(record.trace_id),
        textCell(formatDate(record.timestamp)),
        textCell(record.model),
        textCell(record.question, "long-text"),
        textCell(record.response, "long-text"),
        textCell(record.latency_ms == null ? "—" : `${formatMetric(record.latency_ms)} ms`),
      );
    } else {
      row.append(
        textCell(offset + index + 1),
        textCell(record.question, "long-text"),
        textCell(record.expected_output, "long-text"),
        textCell(record.context, "long-text"),
      );
    }
    tbody.append(row);
  });

  table.append(thead, tbody);
  wrap.append(table);

  const pager = document.createElement("div");
  pager.className = "pager";
  const range = document.createElement("span");
  const start = records.length ? offset + 1 : 0;
  const end = offset + records.length;
  range.textContent = `Showing ${formatNumber(start)}–${formatNumber(end)} of ${formatNumber(dataset.count)}`;
  const controls = document.createElement("div");
  controls.className = "pager-controls";
  const previous = document.createElement("button");
  previous.type = "button";
  previous.className = "quiet-button";
  previous.textContent = "Previous";
  previous.disabled = offset <= 0;
  previous.addEventListener("click", () => changeDatasetPage(-1));
  const next = document.createElement("button");
  next.type = "button";
  next.className = "quiet-button";
  next.textContent = "Next";
  next.disabled = offset + limit >= dataset.count;
  next.addEventListener("click", () => changeDatasetPage(1));
  controls.append(previous, next);
  pager.append(range, controls);
  wrap.append(pager);
  return wrap;
}

async function changeDatasetPage(direction) {
  state.datasetOffset = Math.max(0, state.datasetOffset + direction * state.datasetPageSize);
  await loadDatasetDetail();
}

async function loadDatasetDetail() {
  const panel = byId("dataset-detail");
  const dataset = state.datasets.find((item) => item.id === state.selectedDatasetId);
  if (!dataset) {
    panel.textContent = "No prepared datasets are available.";
    return;
  }
  panel.replaceChildren();
  const top = document.createElement("div");
  top.className = "detail-top";
  const copy = document.createElement("div");
  const title = document.createElement("h3");
  title.textContent = dataset.title;
  const description = document.createElement("p");
  description.textContent = dataset.description;
  copy.append(title, description);
  const badge = document.createElement("span");
  badge.className = "count-badge";
  badge.textContent = `${formatNumber(dataset.count)} records`;
  top.append(copy, badge);
  panel.append(top, renderBreakdown(dataset));

  try {
    const url = `/api/dashboard/datasets/${encodeURIComponent(dataset.id)}?offset=${state.datasetOffset}&limit=${state.datasetPageSize}`;
    const detail = await getJson(url);
    panel.append(renderDatasetTable(dataset, detail.records, state.datasetOffset, state.datasetPageSize));
  } catch (error) {
    const message = document.createElement("p");
    message.className = "muted";
    message.textContent = `Could not load dataset records: ${error.message}`;
    panel.append(message);
  }
}

async function loadRuns() {
  try {
    const result = await getJson("/api/dashboard/runs?limit=20");
    byId("run-count").textContent = formatNumber(result.count ?? (result.runs || []).length);
  } catch (error) {
    byId("run-count").textContent = "—";
  }
}

async function start() {
  try {
    const result = await getJson("/api/dashboard/datasets");
    state.datasets = result.datasets || [];
    const golden = state.datasets.find((item) => item.id === "golden-eval");
    const traces = state.datasets.find((item) => item.id === "seed-traces");
    byId("evaluation-count").textContent = golden ? formatNumber(golden.count) : "0";
    byId("trace-count").textContent = traces ? formatNumber(traces.count) : "0";
    state.selectedDatasetId = state.datasets[0]?.id || null;
    renderDatasetList();
    await loadDatasetDetail();
    setConnectionStatus("API connected", "is-connected");
  } catch (error) {
    setConnectionStatus(`Could not load workspace: ${error.message}`, "is-error");
    byId("dataset-detail").textContent = "Dataset information is unavailable.";
  }
  await loadRuns();
}

start();
