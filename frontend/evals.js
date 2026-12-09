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
