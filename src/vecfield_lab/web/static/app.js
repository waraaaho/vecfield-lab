(function () {
  const $ = (id) => document.getElementById(id);
  const fieldSelect = $("field-select"), planeSelect = $("plane-select");
  const offsetSlider = $("offset-slider"), offsetVal = $("offset-val");
  const toggleFlows = $("toggle-flows"), toggleDiv = $("toggle-div");
  const canvas = $("field-canvas"), ctx = canvas.getContext("2d");
  const tbody = $("theorem-tbody"), summaryEl = $("suite-summary"), statusBadge = $("status-badge");
  let lastSlice = null;

  const toCanvas = (c, extent, size) => ((c + extent) / (2 * extent)) * size;

  function renderSlice(data) {
    lastSlice = data;
    const w = canvas.width, h = canvas.height, extent = data.extent;
    ctx.clearRect(0, 0, w, h);

    if (toggleDiv.checked && data.max_abs_div > 1e-6) {
      const cell = w / data.grid_n;
      for (const s of data.samples) {
        const cx = toCanvas(s.a, extent, w), cy = h - toCanvas(s.b, extent, h);
        const alpha = (Math.min(1, Math.abs(s.div) / data.max_abs_div) * 0.35).toFixed(3);
        ctx.fillStyle = s.div >= 0 ? `rgba(249, 115, 22, ${alpha})` : `rgba(56, 189, 248, ${alpha})`;
        ctx.fillRect(cx - cell * 0.5, cy - cell * 0.5, cell, cell);
      }
    }

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
    ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
    ctx.stroke();

    const maxMag = Math.max(data.max_mag, 1e-6);
    const arrowScale = (w / data.grid_n) * 0.42;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.5;
    for (const s of data.samples) {
      const mag2d = Math.hypot(s.va, s.vb);
      if (mag2d < 1e-6) continue;
      const x0 = toCanvas(s.a, extent, w), y0 = h - toCanvas(s.b, extent, h);
      const len = Math.max(4, (mag2d / maxMag) * arrowScale);
      const x1 = x0 + (s.va / mag2d) * len, y1 = y0 - (s.vb / mag2d) * len;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.fillStyle = "#7dd3fc";
      ctx.beginPath(); ctx.arc(x1, y1, 2, 0, Math.PI * 2); ctx.fill();
    }

    if (toggleFlows.checked) {
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 1.8;
      for (const line of data.streamlines) {
        if (line.length < 2) continue;
        ctx.beginPath();
        line.forEach((pt, idx) => {
          const px = toCanvas(pt[0], extent, w), py = h - toCanvas(pt[1], extent, h);
          idx === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
    }
    $("field-formula").textContent = data.field.formula;
    $("field-desc").textContent = data.field.description;
  }

  async function refreshSlice() {
    statusBadge.textContent = "Sampling slice...";
    const q = new URLSearchParams({ field: fieldSelect.value, plane: planeSelect.value, offset: offsetSlider.value, grid: "11" });
    renderSlice(await (await fetch(`/api/slice?${q}`)).json());
    statusBadge.textContent = "Ready";
  }

  async function refreshTheorems() {
    statusBadge.textContent = "Checking theorems...";
    summaryEl.textContent = "Computing...";
    const data = await (await fetch(`/api/theorems?field=${encodeURIComponent(fieldSelect.value)}`)).json();
    tbody.innerHTML = data.checks.map((r) => `
      <tr>
        <td>${r.theorem}</td>
        <td class="mono">${r.domain_name}</td>
        <td class="mono">${r.lhs_value.toFixed(4)}</td>
        <td class="mono">${r.rhs_value.toFixed(4)}</td>
        <td class="mono">${r.abs_error.toExponential(2)}</td>
        <td class="${r.passed ? "pill-pass" : "pill-fail"}">${r.passed ? "PASS" : "FAIL"}</td>
      </tr>`).join("");
    summaryEl.textContent = data.all_passed ? "All Checks Pass" : "Residual Exceeds Tolerance";
    statusBadge.textContent = "Ready";
  }

  async function init() {
    const catalog = await (await fetch("/api/catalog")).json();
    fieldSelect.innerHTML = catalog.vector_fields
      .map((f) => `<option value="${f.name}">${f.label} — ${f.formula}</option>`).join("");
    await refreshSlice();
    await refreshTheorems();
  }

  fieldSelect.addEventListener("change", () => { refreshSlice(); refreshTheorems(); });
  planeSelect.addEventListener("change", refreshSlice);
  offsetSlider.addEventListener("input", () => { offsetVal.textContent = Number(offsetSlider.value).toFixed(1); refreshSlice(); });
  toggleFlows.addEventListener("change", () => lastSlice && renderSlice(lastSlice));
  toggleDiv.addEventListener("change", () => lastSlice && renderSlice(lastSlice));
  $("run-theorems-btn").addEventListener("click", refreshTheorems);
  init();
})();
