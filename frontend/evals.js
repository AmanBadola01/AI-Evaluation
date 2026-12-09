(() => {
  "use strict";

  // Shared helpers (getJson, byId, formatters) live in app.js, loaded first.
  if (typeof getJson !== "function" || typeof byId !== "function") {
    return;
  }

  function truncateText(value, maxLength) {
    const text = value == null ? "" : String(value);
    if (text.length <= maxLength) return text;
    return `${text.slice(0, maxLength - 1)}…`;
  }

  function payloadText(payload, maxLength) {
    if (payload == null || payload === "") return "—";
    if (typeof payload === "string") return truncateText(payload, maxLength);
    if (typeof payload === "object" && !Array.isArray(payload)) {
      const question = payload.question ?? payload.input;
      if (typeof question === "string" && question) return truncateText(question, maxLength);
    }
    try {
      return truncateText(JSON.stringify(payload), maxLength);
    } catch {
      return "—";
    }
  }

  function formatLatencyMs(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";
    return `${formatMetric(value)} ms`;
  }

  /* Latency overview card */

  async function loadLatency() {
    const big = byId("latency-p50");
    const note = byId("latency-note");
    try {
      const data = await getJson("/api/dashboard/latency");
      big.textContent = data.p50 == null ? "—" : `${formatMetric(data.p50)} ms`;
      const p90 = data.p90 == null ? "—" : `${formatMetric(data.p90)} ms`;
      const p95 = data.p95 == null ? "—" : `${formatMetric(data.p95)} ms`;
      note.textContent = `P90 ${p90} · P95 ${p95} · ${formatNumber(data.count || 0)} traces`;
    } catch (error) {
      big.textContent = "—";
      note.textContent = "Latency is unavailable.";
    }
  }

  /* Per-case results for the selected run */

  function assessmentCell(item) {
    const cell = document.createElement("td");
    if (item == null) {
      cell.textContent = "—";
      return cell;
    }
    const value = item.value;
    if (typeof value === "boolean") {
      const pill = document.createElement("span");
      pill.className = `status-pill ${value ? "ok" : "error"}`;
      pill.textContent = value ? "pass" : "fail";
      cell.append(pill);
    } else if (typeof value === "number") {
      cell.textContent = formatMetric(value);
    } else {
      cell.textContent = String(value ?? "—");
    }
    if (item.rationale) cell.title = String(item.rationale);
    return cell;
  }

  async function loadCases(run) {
    const panel = byId("run-cases");
    panel.replaceChildren();
    const title = document.createElement("h3");
    title.textContent = `Per-case results — ${run.run_name || run.run_id}`;
    panel.append(title);
    try {
      const url = `/api/dashboard/runs/${encodeURIComponent(run.run_id)}/cases?limit=100`;
      const result = await getJson(url);
      const scorers = result.scorers || [];
      if (scorers.length) {
        const line = document.createElement("p");
        line.className = "muted";
        line.textContent = `Judges: ${scorers.join(", ")}`;
        panel.append(line);
      }
      if (!result.cases.length) {
        const note = document.createElement("p");
        note.className = "muted";
        note.textContent = "This run has no recorded per-case traces.";
        panel.append(note);
        return;
      }
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const header = document.createElement("tr");
      ["Case", "Input", "Expected", "Output", ...scorers, "Latency"].forEach((label) => {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = label;
        header.append(th);
      });
      thead.append(header);
      const tbody = document.createElement("tbody");
      result.cases.forEach((item, index) => {
        const row = document.createElement("tr");
        row.append(
          textCell(item.name || `#${index + 1}`),
          textCell(payloadText(item.inputs, 120), "long-text"),
          textCell(payloadText(item.expected, 120), "long-text"),
          textCell(payloadText(item.outputs, 120), "long-text"),
        );
        scorers.forEach((name) => {
          const found = (item.assessments || []).find((entry) => entry.name === name);
          row.append(assessmentCell(found));
        });
        row.append(textCell(formatLatencyMs(item.latency_ms)));
        tbody.append(row);
      });
      table.append(thead, tbody);
      wrap.append(table);
      panel.append(wrap);
    } catch (error) {
      const note = document.createElement("p");
      note.className = "muted";
      note.textContent = `Could not load per-case results: ${error.message}`;
      panel.append(note);
    }
  }

  document.addEventListener("eval:run-selected", (event) => {
    if (event.detail) loadCases(event.detail);
  });

  /* Run comparison */

  async function populateCompareSelects() {
    const selects = [byId("compare-a"), byId("compare-b"), byId("compare-c")];
    try {
      const result = await getJson("/api/dashboard/runs?limit=50");
      const runs = result.runs || [];
      selects.forEach((select, index) => {
        select.replaceChildren();
        if (index === 2) {
          const none = document.createElement("option");
          none.value = "";
          none.textContent = "None";
          select.append(none);
        }
        runs.forEach((run) => {
          const option = document.createElement("option");
          option.value = run.run_id;
          option.textContent = `${run.run_name || run.run_id} · ${formatDate(run.start_time)}`;
          select.append(option);
        });
        if (runs[index]) select.value = runs[index].run_id;
      });
      return runs.length;
    } catch (error) {
      byId("compare-result").textContent = `Could not load runs: ${error.message}`;
      return 0;
    }
  }

  function renderCompareTable(data) {
    const box = byId("compare-result");
    box.replaceChildren();
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const header = document.createElement("tr");
    const corner = document.createElement("th");
    corner.scope = "col";
    corner.textContent = "";
    header.append(corner);
    data.runs.forEach((run) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = run.run_name || run.run_id;
      header.append(th);
    });
    thead.append(header);
    const tbody = document.createElement("tbody");
    function addRow(label, values) {
      const row = document.createElement("tr");
      const head = document.createElement("td");
      head.className = "run-name";
      head.textContent = label;
      row.append(head);
      values.forEach((value) => row.append(textCell(value)));
      tbody.append(row);
    }
    addRow("Status", data.runs.map((run) => run.status || "—"));
    addRow("Started", data.runs.map((run) => formatDate(run.start_time)));
    (data.metric_keys || []).forEach((key) => {
      addRow(key, data.runs.map((run) => {
        const value = (run.metrics || {})[key];
        return value == null ? "—" : formatMetric(value);
      }));
    });
    (data.param_keys || []).forEach((key) => {
      addRow(key, data.runs.map((run) => {
        const value = (run.params || {})[key];
        return value == null || value === "" ? "—" : truncateText(String(value), 60);
      }));
    });
    table.append(thead, tbody);
    wrap.append(table);
    box.append(wrap);
  }

  byId("compare-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const ids = [byId("compare-a").value, byId("compare-b").value, byId("compare-c").value]
      .filter(Boolean);
    const unique = [...new Set(ids)];
    const box = byId("compare-result");
    if (unique.length < 2) {
      box.textContent = "Select two or three different runs to compare.";
      return;
    }
    try {
      const params = new URLSearchParams();
      unique.slice(0, 3).forEach((id) => params.append("run_ids", id));
      renderCompareTable(await getJson(`/api/dashboard/compare?${params.toString()}`));
    } catch (error) {
      box.textContent = `Could not compare runs: ${error.message}`;
    }
  });

  loadLatency();
  populateCompareSelects();
})();
