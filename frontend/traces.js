(() => {
  "use strict";

  // Shared helpers (getJson, byId, formatters) live in app.js, loaded first.
  if (typeof getJson !== "function" || typeof byId !== "function") {
    return;
  }

  const traceState = {
    rows: [],
    selectedTraceId: null,
    pageTokens: [null],
    pageIndex: 0,
    hasMore: false,
    pageSize: 20,
  };

  function formatLatency(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";
    if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
    return `${Math.round(value * 10) / 10} ms`;
  }

  function formatTokens(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";
    return formatNumber(Math.round(value));
  }

  function shortTraceId(traceId) {
    if (typeof traceId !== "string" || !traceId) return "—";
    if (traceId.length <= 18) return traceId;
    return `${traceId.slice(0, 10)}…${traceId.slice(-4)}`;
  }

  function truncateText(value, maxLength) {
    const text = value == null ? "" : String(value);
    if (text.length <= maxLength) return text;
    return `${text.slice(0, maxLength - 1)}…`;
  }

  function currentFilters() {
    return {
      search: byId("trace-search").value.trim(),
      status: byId("trace-status").value,
      minLatency: byId("trace-min-latency").value.trim(),
      spanType: byId("trace-span-type").value,
    };
  }

  function hasActiveFilters() {
    const filters = currentFilters();
    return Boolean(filters.search || filters.status || filters.minLatency || filters.spanType);
  }

  function buildTracesUrl(pageToken) {
    const filters = currentFilters();
    const params = new URLSearchParams({ limit: String(traceState.pageSize) });
    if (filters.search) params.set("search", filters.search);
    if (filters.status) params.set("status", filters.status);
    if (filters.minLatency) params.set("min_latency_ms", filters.minLatency);
    if (filters.spanType) params.set("span_type", filters.spanType);
    if (pageToken) params.set("page_token", pageToken);
    return `/api/dashboard/traces?${params.toString()}`;
  }

  function updatePager() {
    byId("trace-prev").disabled = traceState.pageIndex <= 0;
    byId("trace-next").disabled = !traceState.hasMore;
    const end = traceState.hasMore ? "" : " · end";
    byId("trace-page-note").textContent = `Page ${traceState.pageIndex + 1}${end}`;
  }

  function renderTraceRows() {
    const tbody = byId("trace-rows");
    tbody.replaceChildren();
    if (!traceState.rows.length) {
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 6;
      cell.className = "empty-cell";
      cell.textContent = hasActiveFilters()
        ? "No traces match these filters."
        : "No MLflow traces are recorded yet. Run an evaluation to generate traces.";
      row.append(cell);
      tbody.append(row);
      return;
    }

    traceState.rows.forEach((trace) => {
      const row = document.createElement("tr");
      row.className = "run-row";
      row.tabIndex = 0;
      row.setAttribute("role", "button");
      row.setAttribute("aria-selected", String(trace.trace_id === traceState.selectedTraceId));
      const name = document.createElement("td");
      name.className = "run-name";
      name.textContent = trace.name || shortTraceId(trace.trace_id);
      name.title = trace.trace_id || "";
      const status = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = `status-pill ${String(trace.status || "").toLowerCase()}`;
      pill.textContent = String(trace.status || "unknown").toLowerCase();
      status.append(pill);
      row.append(
        name,
        status,
        textCell(formatDate(trace.request_time)),
        textCell(formatLatency(trace.execution_time_ms)),
        textCell(trace.span_count ?? "—"),
        textCell(formatTokens(trace.total_tokens)),
      );
      row.addEventListener("click", () => selectTrace(trace.trace_id));
      row.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          selectTrace(trace.trace_id);
        }
      });
      tbody.append(row);
    });
  }

  function renderMetricCards(panel, entries) {
    const grid = document.createElement("div");
    grid.className = "metric-grid";
    entries.forEach(([label, value]) => {
      const card = document.createElement("div");
      card.className = "metric-card";
      const name = document.createElement("span");
      name.textContent = label;
      const amount = document.createElement("strong");
      amount.textContent = value;
      card.append(name, amount);
      grid.append(card);
    });
    panel.append(grid);
  }

  function renderDefinitionList(panel, heading, entries) {
    if (!entries.length) return;
    const title = document.createElement("h4");
    title.className = "detail-subhead";
    title.textContent = heading;
    const list = document.createElement("dl");
    list.className = "params";
    entries.forEach(([term, value]) => {
      const wrap = document.createElement("div");
      const name = document.createElement("dt");
      name.textContent = term;
      const data = document.createElement("dd");
      data.textContent = value;
      wrap.append(name, data);
      list.append(wrap);
    });
    panel.append(title, list);
  }

  function renderSpanItem(span) {
    const item = document.createElement("article");
    item.className = "span-item";
    const head = document.createElement("div");
    head.className = "span-head";
    const name = document.createElement("strong");
    name.textContent = span.name || span.span_id || "span";
    const meta = document.createElement("span");
    meta.className = "span-meta";
    const parts = [span.span_type, span.model, formatLatency(span.latency_ms)]
      .filter((part) => part && part !== "—");
    meta.textContent = parts.join(" · ") || "—";
    const pill = document.createElement("span");
    pill.className = `status-pill ${String(span.status || "").toLowerCase()}`;
    pill.textContent = String(span.status || "unknown").toLowerCase();
    head.append(name, meta, pill);
    item.append(head);

    const usage = span.usage || {};
    const usageParts = [];
    if (usage.total_tokens != null) usageParts.push(`${formatTokens(usage.total_tokens)} tokens`);
    if (usage.cost != null) usageParts.push(`cost ${formatMetric(usage.cost)}`);
    if (usageParts.length) {
      const usageLine = document.createElement("p");
      usageLine.className = "span-meta";
      usageLine.textContent = usageParts.join(" · ");
      item.append(usageLine);
    }

    [["Input", span.inputs], ["Output", span.outputs]].forEach(([label, payload]) => {
      if (payload == null || payload === "") return;
      const text = typeof payload === "string" ? payload : JSON.stringify(payload);
      const block = document.createElement("pre");
      block.className = "span-payload";
      block.textContent = `${label}: ${truncateText(text, 600)}`;
      item.append(block);
    });
    return item;
  }

  function renderTraceDetail(trace) {
    const panel = byId("trace-detail");
    panel.replaceChildren();
    if (!trace) {
      const note = document.createElement("p");
      note.className = "muted";
      note.textContent = "Select a trace to view its spans and timing.";
      panel.append(note);
      return;
    }

    const title = document.createElement("h3");
    title.textContent = trace.name || shortTraceId(trace.trace_id);
    title.title = trace.trace_id || "";
    panel.append(title);

    renderMetricCards(panel, [
      ["Latency", formatLatency(trace.execution_time_ms)],
      ["Spans", trace.span_count ?? "—"],
      ["Input tokens", formatTokens(trace.input_tokens)],
      ["Output tokens", formatTokens(trace.output_tokens)],
      ["Est. cost", trace.cost == null ? "—" : formatMetric(trace.cost)],
    ]);

    const metaEntries = [
      ["Trace ID", trace.trace_id || "—"],
      ["Status", String(trace.status || "—")],
      ["Started", formatDate(trace.request_time)],
    ];
    if (trace.request_preview) metaEntries.push(["Request", truncateText(trace.request_preview, 200)]);
    if (trace.response_preview) metaEntries.push(["Response", truncateText(trace.response_preview, 200)]);
    renderDefinitionList(panel, "Overview", metaEntries);

    const spans = trace.spans || [];
    if (spans.length) {
      const heading = document.createElement("h4");
      heading.className = "detail-subhead";
      heading.textContent = `Spans (${spans.length})`;
      panel.append(heading);
      spans.forEach((span) => panel.append(renderSpanItem(span)));
    }
  }

  async function selectTrace(traceId) {
    traceState.selectedTraceId = traceId;
    renderTraceRows();
    try {
      const trace = await getJson(`/api/dashboard/traces/${encodeURIComponent(traceId)}`);
      renderTraceDetail(trace);
    } catch (error) {
      byId("trace-detail").textContent = `Could not load trace details: ${error.message}`;
    }
  }

  async function loadTraces() {
    const tbody = byId("trace-rows");
    try {
      const token = traceState.pageTokens[traceState.pageIndex] || null;
      const result = await getJson(buildTracesUrl(token));
      traceState.rows = result.traces || [];
      traceState.hasMore = Boolean(result.next_page_token);
      if (result.next_page_token) {
        traceState.pageTokens[traceState.pageIndex + 1] = result.next_page_token;
      }
      traceState.selectedTraceId = traceState.rows[0]?.trace_id || null;
      renderTraceRows();
      updatePager();
      if (traceState.selectedTraceId) await selectTrace(traceState.selectedTraceId);
      else renderTraceDetail(null);
    } catch (error) {
      tbody.replaceChildren();
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 6;
      cell.className = "empty-cell";
      cell.textContent = `Could not load MLflow traces: ${error.message}`;
      row.append(cell);
      tbody.append(row);
      renderTraceDetail(null);
    }
  }

  function resetToFirstPage() {
    traceState.pageTokens = [null];
    traceState.pageIndex = 0;
    traceState.hasMore = false;
  }

  byId("trace-filters").addEventListener("submit", (event) => {
    event.preventDefault();
    resetToFirstPage();
    loadTraces();
  });
  byId("trace-prev").addEventListener("click", () => {
    if (traceState.pageIndex <= 0) return;
    traceState.pageIndex -= 1;
    loadTraces();
  });
  byId("trace-next").addEventListener("click", () => {
    if (!traceState.hasMore) return;
    traceState.pageIndex += 1;
    loadTraces();
  });

  loadTraces();
})();
