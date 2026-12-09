(() => {
  "use strict";

  // Shared helpers (getJson, byId, formatters) live in app.js, loaded first.
  if (typeof getJson !== "function" || typeof byId !== "function") {
    return;
  }

  const traceState = {
    rows: [],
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

  function questionPreview(trace) {
    const preview = trace.request_preview;
    if (typeof preview === "string" && preview.trim()) {
      try {
        const parsed = JSON.parse(preview);
        const question = parsed && typeof parsed.question === "string" ? parsed.question.trim() : "";
        if (question) return question;
      } catch {
        return preview.trim();
      }
    }
    return trace.name || shortTraceId(trace.trace_id);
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
      const name = document.createElement("td");
      name.className = "run-name";
      const question = questionPreview(trace);
      name.textContent = truncateText(question, 80);
      name.title = question;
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
      row.addEventListener("click", () => openTraceModal(trace.trace_id));
      row.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openTraceModal(trace.trace_id);
        }
      });
      tbody.append(row);
    });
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
      renderTraceRows();
      updatePager();
    } catch (error) {
      tbody.replaceChildren();
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 6;
      cell.className = "empty-cell";
      cell.textContent = `Could not load MLflow traces: ${error.message}`;
      row.append(cell);
      tbody.append(row);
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

  function rootSpanOf(spans) {
    const list = spans || [];
    return list.find((span) => !span.parent_id) || list[0] || null;
  }

  function spanText(payload) {
    if (payload == null || payload === "") return "";
    if (typeof payload === "string") return payload;
    try {
      return JSON.stringify(payload, null, 2);
    } catch {
      return String(payload);
    }
  }

  function outermostLlmUsage(spans) {
    const list = spans || [];
    const start = list.find((span) => !span.parent_id) || list[0];
    const queue = start ? [start] : [];
    const seen = new Set();
    while (queue.length) {
      const span = queue.shift();
      if (!span || seen.has(span.span_id)) continue;
      seen.add(span.span_id);
      const usage = span.usage || {};
      if (span.span_type === "LLM" && usage.total_tokens != null) return usage;
      list.forEach((child) => {
        if (child.parent_id && child.parent_id === span.span_id) queue.push(child);
      });
    }
    const fallback = list.map((span) => span.usage).find((usage) => usage && usage.total_tokens != null);
    return fallback || {};
  }

  function qaBlock(label, text) {
    const wrap = document.createElement("div");
    wrap.className = "qa-block";
    const caption = document.createElement("span");
    caption.className = "qa-label";
    caption.textContent = label;
    const block = document.createElement("pre");
    block.className = "span-payload";
    block.textContent = text || "—";
    wrap.append(caption, block);
    return wrap;
  }

  function modalSubhead(text) {
    const heading = document.createElement("h4");
    heading.className = "detail-subhead";
    heading.textContent = text;
    return heading;
  }

  function renderTraceModal(trace, latency) {
    const body = byId("trace-modal-body");
    body.replaceChildren();
    byId("trace-modal-title").textContent = truncateText(questionPreview(trace), 60);

    const spans = trace.spans || [];
    const root = rootSpanOf(spans);
    const rootInputs = (root && root.inputs) || {};
    const question = typeof rootInputs.question === "string" && rootInputs.question
      ? rootInputs.question : questionPreview(trace);
    const context = typeof rootInputs.context === "string" ? rootInputs.context : "";
    const actual = root ? spanText(root.outputs) : "";
    const entries = (trace.assessments || []).filter((entry) => entry && entry.name);
    const expected = entries.find((entry) => entry.name === "expected_response");
    const usage = outermostLlmUsage(spans);
    const model = (spans.find((span) => span.model) || {}).model || "—";

    const grid = document.createElement("div");
    grid.className = "metric-grid";
    grid.style.marginTop = "14px";
    [
      ["Latency", formatLatency(trace.execution_time_ms)],
      ["Input tokens", formatTokens(usage.input_tokens)],
      ["Output tokens", formatTokens(usage.output_tokens)],
      ["Total tokens", formatTokens(usage.total_tokens)],
      ["Est. cost", trace.cost == null ? "Not recorded" : formatMetric(trace.cost)],
      ["Spans", trace.span_count ?? spans.length],
    ].forEach(([label, value]) => {
      const card = document.createElement("div");
      card.className = "metric-card";
      const name = document.createElement("span");
      name.textContent = label;
      const amount = document.createElement("strong");
      amount.textContent = String(value);
      card.append(name, amount);
      grid.append(card);
    });
    body.append(grid);

    body.append(modalSubhead("Request"));
    const facts = document.createElement("dl");
    facts.className = "params";
    facts.style.marginTop = "6px";
    [
      ["Model", model],
      ["Status", String(trace.status || "—")],
      ["Started", formatDate(trace.request_time)],
      ["Trace ID", shortTraceId(trace.trace_id)],
    ].forEach(([term, value]) => {
      const wrap = document.createElement("div");
      const dt = document.createElement("dt");
      dt.textContent = term;
      const dd = document.createElement("dd");
      dd.textContent = value;
      if (term === "Trace ID") dd.title = trace.trace_id || "";
      wrap.append(dt, dd);
      facts.append(wrap);
    });
    body.append(facts);

    body.append(modalSubhead("Question & answer"));
    body.append(qaBlock("Question", question));
    if (context) body.append(qaBlock("Context", context));
    body.append(qaBlock("Expected answer", expected ? spanText(expected.value) : "Not recorded for this trace."));
    body.append(qaBlock("Actual answer", actual || "—"));
    renderTraceModalExtra(body, trace, latency, spans, entries);
  }

  function renderTraceModalExtra(body, trace, latency, spans, entries) {
    const judges = entries.filter((entry) => entry.name !== "expected_response");
    if (judges.length) {
      body.append(modalSubhead("Judge scores"));
      judges.forEach((entry) => {
        const line = document.createElement("div");
        line.className = "judge-line";
        const pill = document.createElement("span");
        const pass = entry.value === true || entry.value === 1;
        if (typeof entry.value === "boolean" || entry.value === 1 || entry.value === 0) {
          pill.className = `status-pill ${pass ? "ok" : "error"}`;
          pill.textContent = pass ? "pass" : "fail";
        } else {
          pill.className = "status-pill";
          pill.textContent = formatMetric(entry.value);
        }
        const name = document.createElement("strong");
        name.textContent = entry.name;
        line.append(name, pill);
        if (entry.rationale) {
          const why = document.createElement("span");
          why.className = "muted";
          why.textContent = String(entry.rationale);
          line.append(why);
        }
        body.append(line);
      });
    }

    body.append(modalSubhead("Latency context"));
    const contextLine = document.createElement("p");
    contextLine.className = "muted";
    contextLine.style.margin = "4px 0 0";
    if (latency && latency.p50 != null) {
      const parts = [`P50 ${formatLatency(latency.p50)}`];
      if (latency.p90 != null) parts.push(`P90 ${formatLatency(latency.p90)}`);
      if (latency.p95 != null) parts.push(`P95 ${formatLatency(latency.p95)}`);
      contextLine.textContent = `This call ${formatLatency(trace.execution_time_ms)} · Overall ${parts.join(" · ")} across ${formatNumber(latency.count || 0)} traces`;
    } else {
      contextLine.textContent = `This call ${formatLatency(trace.execution_time_ms)} · Overall percentiles unavailable.`;
    }
    body.append(contextLine);

    if (spans.length) {
      body.append(modalSubhead(`Spans (${spans.length})`));
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const header = document.createElement("tr");
      ["Span", "Type", "Model", "Latency"].forEach((label) => {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = label;
        header.append(th);
      });
      thead.append(header);
      const tbody = document.createElement("tbody");
      spans.forEach((span) => {
        const row = document.createElement("tr");
        const nameCell = document.createElement("td");
        nameCell.className = "run-name";
        nameCell.textContent = span.name || span.span_id || "span";
        row.append(
          nameCell,
          textCell(span.span_type || "—"),
          textCell(span.model || "—"),
          textCell(formatLatency(span.latency_ms)),
        );
        tbody.append(row);
      });
      table.append(thead, tbody);
      wrap.append(table);
      body.append(wrap);
    }
  }

  async function openTraceModal(traceId) {
    const overlay = byId("trace-modal");
    const body = byId("trace-modal-body");
    overlay.hidden = false;
    document.body.style.overflow = "hidden";
    byId("trace-modal-title").textContent = "Trace details";
    body.replaceChildren();
    const loading = document.createElement("p");
    loading.className = "muted";
    loading.textContent = "Loading trace…";
    body.append(loading);
    try {
      const [trace, latency] = await Promise.all([
        getJson(`/api/dashboard/traces/${encodeURIComponent(traceId)}`),
        getJson("/api/dashboard/latency").catch(() => null),
      ]);
      renderTraceModal(trace, latency);
    } catch (error) {
      body.replaceChildren();
      const note = document.createElement("p");
      note.className = "muted";
      note.textContent = `Could not load trace details: ${error.message}`;
      body.append(note);
    }
  }

  function closeTraceModal() {
    byId("trace-modal").hidden = true;
    document.body.style.overflow = "";
    byId("trace-modal-body").replaceChildren();
  }

  byId("trace-modal-close").addEventListener("click", closeTraceModal);
  byId("trace-modal").addEventListener("click", (event) => {
    if (event.target === byId("trace-modal")) closeTraceModal();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !byId("trace-modal").hidden) closeTraceModal();
  });

  loadTraces();
})();
