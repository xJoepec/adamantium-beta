(function installLab(root, factory) {
  const create = factory(root.AdamantiumInstrument);
  if (typeof module === "object" && module.exports) module.exports = create;
  root.createAdamantiumLab = create;
}(typeof globalThis !== "undefined" ? globalThis : this, function labFactory(Instrument) {
  "use strict";

  const TAB_CONTEXT = {
    inspect: "Linked field inspection · click-drag either aperture to probe",
    monitor: "Selectable history · raw trace with exponential moving average",
    runs: "Immutable local run records · select, compare, resume, download",
    campaign: "Cartesian run database · serialized on the local accelerator",
  };
  const SERIES = {
    loss: { label: "loss", color: "#c9854a" },
    residual: { label: "residual", color: "#c8d4a4" },
    ms: { label: "step ms", color: "#9a9080" },
    primary_dB: { label: "primary dB", color: "#ede6d8" },
    Pin: { label: "incident flux", color: "#8a5a2e" },
  };

  function createAdamantiumLab(options) {
    const $ = options.$;
    const local = {
      tab: "inspect",
      materialLayer: "epsilon",
      fieldLayer: "field_abs",
      overlays: new Set(["ports", "probe"]),
      cursor: null,
      probe: null,
      probeTrace: null,
      dragging: false,
      dragCanvas: null,
      runs: [],
      selectedRun: null,
      compare: new Set(),
      runTimer: null,
      campaign: null,
      campaignPreview: [],
      campaignSort: { key: "index", direction: "asc" },
      campaignTimer: null,
      paintFrame: null,
    };

    function open() {
      return Boolean($("lab")?.open);
    }

    function schedulePaint() {
      if (local.paintFrame != null) return;
      local.paintFrame = requestAnimationFrame(() => {
        local.paintFrame = null;
        options.repaint();
      });
    }

    function normalize(values) {
      const flat = (values || []).flat().map(Number).filter(Number.isFinite);
      const lo = Math.min(...flat);
      const hi = Math.max(...flat);
      const range = hi - lo || 1;
      return (values || []).map((column) => column.map((value) => (Number(value) - lo) / range));
    }

    function materialColor(value) {
      return value > 0.35 ? [201, 133, 74] : [42, 36, 28];
    }

    function sensorColor(value) {
      const t = Math.max(0, Math.min(1, value));
      return [
        Math.round(28 + 168 * t),
        Math.round(24 + 68 * t),
        Math.round(20 + 54 * t),
      ];
    }

    function trustColor(value) {
      const t = Math.max(0, Math.min(1, value));
      return [
        Math.round(28 + 172 * t),
        Math.round(24 + 188 * t),
        Math.round(20 + 144 * t),
      ];
    }

    function phaseColor(value) {
      const t = Math.max(-1, Math.min(1, value));
      if (t < 0) {
        const q = t + 1;
        return [Math.round(109 - 81 * q), Math.round(100 - 76 * q), Math.round(88 - 68 * q)];
      }
      return [Math.round(28 + 173 * t), Math.round(24 + 109 * t), Math.round(20 + 54 * t)];
    }

    function activeProduct(job, side) {
      const key = side === "material" ? local.materialLayer : local.fieldLayer;
      return job?.fields?.[key] || null;
    }

    function updateLayerAvailability(job) {
      document.querySelectorAll("input[name='material-layer'], input[name='field-layer']").forEach((input) => {
        const product = job?.fields?.[input.value];
        input.disabled = !product?.available;
        input.closest("label").title = product?.available ? product.label : (product?.reason || "not available for this run");
      });
      const material = job?.fields?.[local.materialLayer];
      const field = job?.fields?.[local.fieldLayer];
      if (!material?.available) local.materialLayer = "epsilon";
      if (!field?.available) local.fieldLayer = "field_abs";
      const materialInput = document.querySelector(`input[name='material-layer'][value='${local.materialLayer}']`);
      const fieldInput = document.querySelector(`input[name='field-layer'][value='${local.fieldLayer}']`);
      if (materialInput) materialInput.checked = true;
      if (fieldInput) fieldInput.checked = true;
    }

    function transformPoint(canvas, job, xUm, yUm) {
      const transform = canvas._adamantiumTransform;
      const grid = job?.grid;
      if (!transform || !grid) return null;
      const maxX = grid.width_um - grid.dx_um;
      const maxY = grid.height_um - grid.dx_um;
      return {
        x: transform.x + (xUm / maxX) * transform.drawWidth,
        y: transform.y + transform.drawHeight - (yUm / maxY) * transform.drawHeight,
      };
    }

    function overlay(canvas, job) {
      if (!open() || local.tab !== "inspect" || !canvas._adamantiumTransform) return;
      const context = canvas.getContext("2d");
      const transform = canvas._adamantiumTransform;
      const grid = job.grid;
      context.save();
      context.lineWidth = 1;

      if (local.overlays.has("grid")) {
        context.strokeStyle = "rgba(237,230,216,.09)";
        const stride = Math.max(4, Math.ceil(Math.max(grid.nx, grid.ny) / 14));
        for (let index = stride; index < grid.nx; index += stride) {
          const x = transform.x + index / (grid.nx - 1) * transform.drawWidth;
          context.beginPath(); context.moveTo(x, transform.y); context.lineTo(x, transform.y + transform.drawHeight); context.stroke();
        }
        for (let index = stride; index < grid.ny; index += stride) {
          const y = transform.y + index / (grid.ny - 1) * transform.drawHeight;
          context.beginPath(); context.moveTo(transform.x, y); context.lineTo(transform.x + transform.drawWidth, y); context.stroke();
        }
      }

      if (local.overlays.has("pml")) {
        const xInset = grid.npml / (grid.nx - 1) * transform.drawWidth;
        const yInset = grid.npml / (grid.ny - 1) * transform.drawHeight;
        context.setLineDash([4, 4]);
        context.strokeStyle = "rgba(196,92,74,.65)";
        context.strokeRect(
          transform.x + xInset,
          transform.y + yInset,
          transform.drawWidth - 2 * xInset,
          transform.drawHeight - 2 * yInset,
        );
        context.setLineDash([]);
      }

      if (local.overlays.has("ports")) {
        context.strokeStyle = "rgba(200,212,164,.9)";
        context.lineWidth = 1.3;
        Object.values(job.ports || {}).forEach((port) => {
          let a;
          let b;
          if (port.axis === "x") {
            a = transformPoint(canvas, job, port.index * grid.dx_um, port.start * grid.dx_um);
            b = transformPoint(canvas, job, port.index * grid.dx_um, port.stop * grid.dx_um);
          } else {
            a = transformPoint(canvas, job, port.start * grid.dx_um, port.index * grid.dx_um);
            b = transformPoint(canvas, job, port.stop * grid.dx_um, port.index * grid.dx_um);
          }
          if (!a || !b) return;
          context.beginPath(); context.moveTo(a.x, a.y); context.lineTo(b.x, b.y); context.stroke();
        });
      }

      if (local.probe && local.overlays.has("probe")) {
        const a = transformPoint(canvas, job, local.probe.start[0], local.probe.start[1]);
        const b = transformPoint(canvas, job, local.probe.stop[0], local.probe.stop[1]);
        if (a && b) {
          context.strokeStyle = "rgba(237,230,216,.9)";
          context.setLineDash([2, 3]);
          context.beginPath(); context.moveTo(a.x, a.y); context.lineTo(b.x, b.y); context.stroke();
          context.setLineDash([]);
          context.fillStyle = "#c9854a";
          [a, b].forEach((point) => { context.beginPath(); context.arc(point.x, point.y, 2.4, 0, Math.PI * 2); context.fill(); });
        }
      }

      if (local.cursor) {
        const point = transformPoint(canvas, job, local.cursor.x, local.cursor.y);
        if (point) {
          context.strokeStyle = "rgba(237,230,216,.34)";
          context.beginPath(); context.moveTo(point.x - 5, point.y); context.lineTo(point.x + 5, point.y); context.moveTo(point.x, point.y - 5); context.lineTo(point.x, point.y + 5); context.stroke();
        }
      }
      context.restore();
    }

    function paint(job) {
      if (!open() || !job?.fields) return;
      updateLayerAvailability(job);
      const material = activeProduct(job, "material");
      const field = activeProduct(job, "field");
      if (material?.available && local.materialLayer !== "epsilon") {
        const values = ["sensor", "trust"].includes(local.materialLayer) ? normalize(material.values) : material.values;
        const color = local.materialLayer === "sensor" ? sensorColor : local.materialLayer === "trust" ? trustColor : materialColor;
        options.drawGrid($("mask"), values, color);
      }
      if (field?.available && local.fieldLayer === "field_phase") {
        options.drawGrid($("field"), field.values, phaseColor);
      }
      $("mask-meta").textContent = material?.available ? `${material.label} · ${material.unit}` : "ε / material";
      $("field-meta").textContent = field?.available ? `${field.label} · ${field.unit}` : "normalized field";
      overlay($("mask"), job);
      overlay($("field"), job);
      if (local.tab === "monitor") renderMonitor();
    }

    function eventPoint(canvas, event) {
      const job = options.getState().job;
      const transform = canvas._adamantiumTransform;
      if (!job?.grid || !transform) return null;
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      if (x < transform.x || x > transform.x + transform.drawWidth || y < transform.y || y > transform.y + transform.drawHeight) return null;
      const maxX = job.grid.width_um - job.grid.dx_um;
      const maxY = job.grid.height_um - job.grid.dx_um;
      return {
        x: (x - transform.x) / transform.drawWidth * maxX,
        y: (transform.y + transform.drawHeight - y) / transform.drawHeight * maxY,
      };
    }

    function updateCursor(canvas, event) {
      if (!open() || local.tab !== "inspect") return;
      const job = options.getState().job;
      const point = eventPoint(canvas, event);
      if (!point || !job?.fields) return;
      local.cursor = point;
      const material = Instrument.sampleField(activeProduct(job, "material")?.values, job.grid, point.x, point.y);
      const magnitude = Instrument.sampleField(job.fields.field_abs?.values, job.grid, point.x, point.y);
      const phase = Instrument.sampleField(job.fields.field_phase?.values, job.grid, point.x, point.y);
      $("cursor-xy").textContent = `${point.x.toFixed(3)} / ${point.y.toFixed(3)} µm`;
      $("cursor-ij").textContent = material ? `${material.i.toFixed(1)} / ${material.j.toFixed(1)}` : "—";
      $("cursor-value").textContent = material ? material.value.toPrecision(4) : "—";
      $("cursor-field").textContent = magnitude && phase ? `${magnitude.value.toPrecision(4)} / ${phase.value.toFixed(3)}π` : "—";
      if (local.dragging && local.probe) local.probe.stop = [point.x, point.y];
      schedulePaint();
    }

    async function requestProbe() {
      const run = options.getState().runId;
      if (!run || !local.probe) return;
      try {
        const response = await options.api("/api/v1/probe", {
          method: "POST",
          body: JSON.stringify({ run, start: local.probe.start, stop: local.probe.stop, samples: 160 }),
        });
        local.probeTrace = response.trace;
        $("probe-meta").textContent = `${response.trace.magnitude.length} samples · ${response.trace.s_um.at(-1).toFixed(3)} µm`;
        $("probe-export").disabled = false;
        drawProbeChart();
      } catch (error) {
        options.toast(error.message);
      }
    }

    function pointerDown(canvas, event) {
      if (!open() || local.tab !== "inspect" || event.button !== 0) return;
      const point = eventPoint(canvas, event);
      if (!point) return;
      local.dragging = true;
      local.dragCanvas = canvas;
      local.probe = { start: [point.x, point.y], stop: [point.x, point.y] };
      local.probeTrace = null;
      $("probe-export").disabled = true;
      canvas.setPointerCapture?.(event.pointerId);
      schedulePaint();
    }

    function pointerUp(canvas, event) {
      if (!local.dragging || local.dragCanvas !== canvas) return;
      updateCursor(canvas, event);
      local.dragging = false;
      canvas.releasePointerCapture?.(event.pointerId);
      requestProbe();
    }

    function drawTrace(canvas, series, color = "#c9854a") {
      const { context, width, height } = options.setupCanvas(canvas);
      context.clearRect(0, 0, width, height);
      context.strokeStyle = "rgba(237,230,216,.08)";
      context.strokeRect(0.5, 0.5, width - 1, height - 1);
      if (!series?.length) return;
      const values = series.map((row) => row[1]).filter(Number.isFinite);
      const lo = Math.min(...values);
      const hi = Math.max(...values);
      const range = hi - lo || 1;
      context.strokeStyle = color;
      context.lineWidth = 1.25;
      context.beginPath();
      series.forEach(([xValue, value], index) => {
        const x = series.length === 1 ? width / 2 : index / (series.length - 1) * (width - 8) + 4;
        const y = height - 4 - (value - lo) / range * (height - 8);
        if (index) context.lineTo(x, y); else context.moveTo(x, y);
      });
      context.stroke();
    }

    function drawProbeChart() {
      const trace = local.probeTrace;
      drawTrace($("probe-chart"), trace ? trace.s_um.map((distance, index) => [distance, trace.magnitude[index]]) : []);
    }

    function selectedSeries() {
      return Array.from(document.querySelectorAll("#monitor-series input:checked"), (input) => input.value);
    }

    function renderMonitor() {
      if (!open() || local.tab !== "monitor") return;
      const history = options.getState().hist || [];
      const keys = selectedSeries();
      const scale = $("monitor-scale").value;
      const windowSize = Number.parseInt($("monitor-ema").value, 10) || 1;
      const canvas = $("monitor-chart");
      const { context, width, height } = options.setupCanvas(canvas);
      context.clearRect(0, 0, width, height);
      context.strokeStyle = "rgba(237,230,216,.08)";
      context.strokeRect(0.5, 0.5, width - 1, height - 1);
      const legend = $("monitor-legend");
      legend.replaceChildren();
      let firstValues = [];
      keys.forEach((key, seriesIndex) => {
        const raw = Instrument.seriesFromHistory(history, key);
        if (!raw.length) return;
        let values = raw.map((row) => row[1]);
        if (!seriesIndex) firstValues = values;
        if (scale === "log") values = values.map((value) => Math.log10(Math.abs(value) + 1e-15));
        const smoothed = Instrument.ema(values, windowSize);
        const lo = Math.min(...values, ...smoothed);
        const hi = Math.max(...values, ...smoothed);
        const range = hi - lo || 1;
        context.strokeStyle = SERIES[key].color;
        context.globalAlpha = 0.28;
        context.beginPath();
        values.forEach((value, index) => {
          const x = values.length === 1 ? width / 2 : index / (values.length - 1) * (width - 8) + 4;
          const y = height - 4 - (value - lo) / range * (height - 8);
          if (index) context.lineTo(x, y); else context.moveTo(x, y);
        });
        context.stroke();
        context.globalAlpha = 1;
        context.beginPath();
        smoothed.forEach((value, index) => {
          const x = smoothed.length === 1 ? width / 2 : index / (smoothed.length - 1) * (width - 8) + 4;
          const y = height - 4 - (value - lo) / range * (height - 8);
          if (index) context.lineTo(x, y); else context.moveTo(x, y);
        });
        context.stroke();
        const item = document.createElement("span");
        const swatch = document.createElement("i");
        swatch.style.background = SERIES[key].color;
        item.append(swatch, SERIES[key].label);
        legend.append(item);
      });
      $("monitor-meta").textContent = history.length ? `${history.length} samples · EMA ${windowSize}` : "waiting for samples";
      $("monitor-stats").textContent = firstValues.length ? `μ ${Instrument.mean(firstValues).toPrecision(4)} · σ ${Instrument.standardDeviation(firstValues).toPrecision(3)}` : "μ — · σ —";
    }

    function download(filename, text, type) {
      const blob = new Blob([text], { type });
      const anchor = document.createElement("a");
      anchor.href = URL.createObjectURL(blob);
      anchor.download = filename;
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
    }

    function exportProbe() {
      if (!local.probeTrace) return;
      const rows = local.probeTrace.s_um.map((distance, index) => ({
        s_um: distance,
        x_um: local.probeTrace.x_um[index],
        y_um: local.probeTrace.y_um[index],
        magnitude: local.probeTrace.magnitude[index],
        phase_pi: local.probeTrace.phase[index],
      }));
      download("adamantium-probe.csv", Instrument.toCSV(rows, ["s_um", "x_um", "y_um", "magnitude", "phase_pi"]), "text/csv");
    }

    function exportMonitor() {
      const keys = selectedSeries();
      const history = options.getState().hist || [];
      download("adamantium-monitor.csv", Instrument.toCSV(history, ["step", ...keys]), "text/csv");
    }

    function setTab(tab) {
      local.tab = tab;
      document.querySelectorAll("[data-lab-tab]").forEach((button) => button.setAttribute("aria-selected", String(button.dataset.labTab === tab)));
      ["inspect", "monitor", "runs", "campaign"].forEach((name) => { $(`${name}-panel`).hidden = name !== tab; });
      $("lab-context").textContent = TAB_CONTEXT[tab];
      if (tab === "runs") refreshRuns();
      if (tab === "campaign") previewCampaign();
      if (tab === "monitor") renderMonitor();
      options.repaint();
    }

    function compact(value, digits = 3) {
      return Instrument.compactNumber(value, digits);
    }

    function renderRuns() {
      const body = $("run-rows");
      body.replaceChildren();
      if (!local.runs.length) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.colSpan = 8; cell.className = "empty-cell"; cell.textContent = "No run records loaded.";
        row.append(cell); body.append(row); return;
      }
      local.runs.forEach((run) => {
        const comparable = Instrument.isComparableRun(run);
        if (!comparable) local.compare.delete(run.id);
        const row = document.createElement("tr");
        row.dataset.run = run.id;
        row.classList.toggle("selected", local.selectedRun === run.id);
        row.classList.toggle("active", ["preparing", "running", "writing", "verifying"].includes(run.state));
        const compareCell = document.createElement("td");
        const compare = document.createElement("input");
        compare.type = "checkbox"; compare.checked = local.compare.has(run.id); compare.ariaLabel = `Compare ${run.id}`;
        compare.disabled = !comparable;
        compare.title = comparable ? "Add completed run to comparison" : "Comparison requires a completed run";
        compare.addEventListener("click", (event) => event.stopPropagation());
        compare.addEventListener("change", () => {
          if (compare.checked) {
            if (local.compare.size >= 2) { compare.checked = false; options.toast("Compare exactly two runs."); return; }
            local.compare.add(run.id);
          } else local.compare.delete(run.id);
          $("runs-compare").disabled = local.compare.size !== 2;
        });
        compareCell.append(compare);
        const values = [run.id.slice(-12), run.device, run.phase || run.state, compact(run.wavelength_um, 3), `${compact(run.primary_dB, 2)} dB`, compact(run.residual, 2), `${Math.round((run.progress || 0) * 100)}%`];
        row.append(compareCell);
        values.forEach((value) => { const cell = document.createElement("td"); cell.textContent = value; row.append(cell); });
        row.addEventListener("click", () => selectRun(run.id));
        body.append(row);
      });
      $("runs-compare").disabled = local.compare.size !== 2;
      $("runs-meta").textContent = `${local.runs.length} records · newest first`;
    }

    async function refreshRuns() {
      clearTimeout(local.runTimer);
      try {
        const response = await options.api("/api/v1/runs");
        local.runs = response.runs || [];
        renderRuns();
        if (Instrument.shouldHydrateRun(local.runs, local.selectedRun, $("artifact-list").dataset.run)) {
          await selectRun(local.selectedRun);
        }
      } catch (error) {
        $("runs-meta").textContent = error.message;
      }
      const hasActive = local.runs.some((run) => ["queued", "preparing", "running", "writing", "verifying"].includes(run.state));
      if (open() && local.tab === "runs" && hasActive) local.runTimer = setTimeout(refreshRuns, 1400);
    }

    async function loadArtifacts(runId) {
      const box = $("artifact-list");
      box.replaceChildren();
      delete box.dataset.run;
      try {
        const manifest = await options.api(`/api/v1/artifacts?run=${encodeURIComponent(runId)}`);
        box.dataset.run = runId;
        if (!manifest.items.length) {
          const empty = document.createElement("p"); empty.textContent = "No materialized artifacts."; box.append(empty); return;
        }
        manifest.items.forEach((item) => {
          const anchor = document.createElement("a");
          const label = document.createElement("span"); label.textContent = item.label;
          const size = document.createElement("span"); size.textContent = item.bytes < 1024 ? `${item.bytes} B` : `${(item.bytes / 1024).toFixed(1)} kB`;
          anchor.href = item.download_url; anchor.append(label, size); box.append(anchor);
        });
      } catch (error) {
        const empty = document.createElement("p"); empty.textContent = error.message; box.append(empty);
      }
    }

    async function selectRun(runId) {
      try {
        const job = await options.api(`/api/v1/status?run=${encodeURIComponent(runId)}`);
        local.selectedRun = runId;
        $("selected-run").textContent = runId;
        $("resume-run").disabled = !["done", "stopped"].includes(job.state) || !job.artifact?.restart;
        options.applyJob(job, false);
        renderRuns();
        await loadArtifacts(runId);
      } catch (error) {
        options.toast(error.message);
      }
    }

    function compareSelected() {
      const rows = Array.from(local.compare, (id) => local.runs.find((run) => run.id === id)).filter(Boolean);
      if (rows.length !== 2) return;
      const delta = Instrument.compareRuns(rows[0], rows[1]);
      const device = delta.same_device ? rows[0].device : `${rows[0].device}→${rows[1].device}`;
      $("compare-output").textContent = `${rows[0].id.slice(-8)} → ${rows[1].id.slice(-8)} · primary ${options.signed(delta.primary_dB, 2)} dB · residual Δ ${compact(delta.residual, 2)} · loss Δ ${compact(delta.loss, 3)} · duration Δ ${options.signed(delta.duration_ms, 0)} ms · ${device} · λ ${compact(rows[0].wavelength_um, 3)}→${compact(rows[1].wavelength_um, 3)} µm · n ${compact(rows[0].core_index, 2)}→${compact(rows[1].core_index, 2)} · ${delta.baseline_confidence}→${delta.candidate_confidence}`;
    }

    async function resumeSelected() {
      if (!local.selectedRun) return;
      try {
        const job = await options.api("/api/v1/resume", {
          method: "POST",
          body: JSON.stringify({
            run: local.selectedRun,
            additional_steps: Number.parseInt($("resume-steps").value, 10),
            verify: $("verify-run").checked,
          }),
        });
        options.applyJob(job, true);
        local.selectedRun = job.id;
        $("selected-run").textContent = job.id;
        $("resume-run").disabled = true;
        const artifacts = $("artifact-list");
        artifacts.replaceChildren();
        delete artifacts.dataset.run;
        const waiting = document.createElement("p");
        waiting.textContent = "Materializing child artifacts…";
        artifacts.append(waiting);
        options.toast(`Resumed as ${job.id.slice(-12)}.`);
        refreshRuns();
      } catch (error) {
        options.toast(error.message);
      }
    }

    function campaignInput() {
      return {
        devices: $("campaign-devices").value,
        wavelengths: $("campaign-wavelengths").value,
        coreIndices: $("campaign-indices").value,
        seeds: $("campaign-seeds").value,
        steps: Number.parseInt($("campaign-steps").value, 10),
      };
    }

    function renderCampaignRows(rows, preview = false) {
      const body = $("campaign-rows");
      body.replaceChildren();
      const ordered = preview
        ? rows
        : Instrument.sortCampaignRows(rows, local.campaignSort.key, local.campaignSort.direction);
      ordered.forEach((entry, index) => {
        const row = document.createElement("tr");
        const values = preview
          ? [index + 1, entry.device, compact(entry.wavelength, 3), compact(entry.n_core, 2), entry.seed, "preview", "—", "—", "—"]
          : [entry.index + 1, entry.device, compact(entry.wavelength_um, 3), compact(entry.core_index, 2), entry.seed, entry.phase || entry.state, entry.primary_dB == null ? "—" : `${compact(entry.primary_dB, 2)} dB`, compact(entry.residual, 2), entry.duration_ms == null ? "—" : `${compact(entry.duration_ms / 1000, 2)} s`];
        values.forEach((value) => { const cell = document.createElement("td"); cell.textContent = value; row.append(cell); });
        if (!preview && entry.run) row.addEventListener("click", () => selectRun(entry.run));
        body.append(row);
      });
    }

    function previewCampaign() {
      try {
        local.campaignPreview = Instrument.expandCampaignMatrix(campaignInput());
        renderCampaignRows(local.campaignPreview, true);
        $("campaign-summary").textContent = `${local.campaignPreview.length} cases · serialized local execution`;
        $("campaign-run").disabled = false;
      } catch (error) {
        local.campaignPreview = [];
        $("campaign-summary").textContent = error.message;
        $("campaign-run").disabled = true;
      }
    }

    function campaignPayload() {
      const input = campaignInput();
      const base = options.getRunPayload(true);
      return {
        ...base,
        devices: input.devices,
        wavelengths: input.wavelengths,
        core_indices: input.coreIndices,
        seeds: input.seeds,
        steps: input.steps,
      };
    }

    function renderCampaign(campaign) {
      local.campaign = campaign;
      renderCampaignRows(campaign.results || [], false);
      const counts = campaign.counts || {};
      $("campaign-summary").textContent = `${campaign.case_count} cases · ${counts.done || 0} done · ${counts.running || 0} active · ${counts.queued || 0} queued · ${counts.error || 0} error`;
      const terminal = ["done", "complete_with_errors", "stopped"].includes(campaign.state);
      $("campaign-stop").disabled = terminal;
      $("campaign-export").disabled = false;
      $("campaign-run").disabled = !terminal;
    }

    async function pollCampaign() {
      clearTimeout(local.campaignTimer);
      if (!local.campaign?.id) return;
      try {
        const campaign = await options.api(`/api/v1/campaign?campaign=${encodeURIComponent(local.campaign.id)}`);
        renderCampaign(campaign);
        if (!["done", "complete_with_errors", "stopped"].includes(campaign.state)) {
          local.campaignTimer = setTimeout(pollCampaign, 1100);
        }
      } catch (error) {
        $("campaign-summary").textContent = error.message;
      }
    }

    async function runCampaign() {
      try {
        previewCampaign();
        if (!local.campaignPreview.length) return;
        $("campaign-run").disabled = true;
        const campaign = await options.api("/api/v1/campaign", { method: "POST", body: JSON.stringify(campaignPayload()) });
        renderCampaign(campaign);
        pollCampaign();
      } catch (error) {
        $("campaign-run").disabled = false;
        options.toast(error.message);
      }
    }

    async function stopCampaign() {
      if (!local.campaign?.id) return;
      try {
        const campaign = await options.api("/api/v1/campaign", { method: "POST", body: JSON.stringify({ action: "stop", campaign: local.campaign.id }) });
        renderCampaign(campaign);
        pollCampaign();
      } catch (error) {
        options.toast(error.message);
      }
    }

    function exportCampaign() {
      if (!local.campaign) return;
      download(`${local.campaign.id}.json`, JSON.stringify(local.campaign, null, 2), "application/json");
      download(`${local.campaign.id}.csv`, Instrument.toCSV(local.campaign.results || [], ["index", "run", "device", "wavelength_um", "core_index", "seed", "state", "primary_dB", "loss", "residual", "duration_ms", "error"]), "text/csv");
    }

    function init() {
      if (!Instrument) throw new Error("Adamantium instrumentation library is unavailable");
      document.querySelectorAll("[data-lab-tab]").forEach((button) => {
        button.addEventListener("click", () => setTab(button.dataset.labTab));
        button.addEventListener("keydown", (event) => {
          if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
          const tabs = ["inspect", "monitor", "runs", "campaign"];
          const offset = event.key === "ArrowRight" ? 1 : -1;
          const next = tabs[(tabs.indexOf(local.tab) + offset + tabs.length) % tabs.length];
          setTab(next); $(`tab-${next}`).focus(); event.preventDefault();
        });
      });
      $("lab").addEventListener("toggle", () => {
        if (open()) $("verification").removeAttribute("open");
        else { clearTimeout(local.runTimer); local.cursor = null; }
        options.repaint();
      });
      $("lab-close").addEventListener("click", () => { $("lab").removeAttribute("open"); options.repaint(); });
      $("verification").addEventListener("toggle", () => { if ($("verification").open) $("lab").removeAttribute("open"); });
      document.querySelectorAll("input[name='material-layer']").forEach((input) => input.addEventListener("change", () => { local.materialLayer = input.value; options.repaint(); }));
      document.querySelectorAll("input[name='field-layer']").forEach((input) => input.addEventListener("change", () => { local.fieldLayer = input.value; options.repaint(); }));
      document.querySelectorAll("#view-overlays input").forEach((input) => input.addEventListener("change", () => { if (input.checked) local.overlays.add(input.value); else local.overlays.delete(input.value); options.repaint(); }));
      [$("mask"), $("field")].forEach((canvas) => {
        canvas.addEventListener("pointermove", (event) => updateCursor(canvas, event));
        canvas.addEventListener("pointerdown", (event) => pointerDown(canvas, event));
        canvas.addEventListener("pointerup", (event) => pointerUp(canvas, event));
        canvas.addEventListener("pointercancel", () => { local.dragging = false; });
      });
      $("probe-clear").addEventListener("click", () => { local.probe = null; local.probeTrace = null; $("probe-meta").textContent = "drag across an aperture"; $("probe-export").disabled = true; drawProbeChart(); options.repaint(); });
      $("probe-export").addEventListener("click", exportProbe);
      document.querySelectorAll("#monitor-series input").forEach((input) => input.addEventListener("change", renderMonitor));
      $("monitor-scale").addEventListener("change", renderMonitor);
      $("monitor-ema").addEventListener("change", renderMonitor);
      $("monitor-reset").addEventListener("click", renderMonitor);
      $("monitor-export").addEventListener("click", exportMonitor);
      $("runs-refresh").addEventListener("click", refreshRuns);
      $("runs-compare").addEventListener("click", compareSelected);
      $("resume-run").addEventListener("click", resumeSelected);
      ["campaign-devices", "campaign-wavelengths", "campaign-indices", "campaign-seeds", "campaign-steps"].forEach((id) => $(id).addEventListener("change", previewCampaign));
      $("campaign-preview").addEventListener("click", previewCampaign);
      $("campaign-run").addEventListener("click", runCampaign);
      $("campaign-stop").addEventListener("click", stopCampaign);
      $("campaign-export").addEventListener("click", exportCampaign);
      document.querySelectorAll("[data-campaign-sort]").forEach((button) => button.addEventListener("click", () => {
        const key = button.dataset.campaignSort;
        if (local.campaignSort.key === key) {
          local.campaignSort.direction = local.campaignSort.direction === "asc" ? "desc" : "asc";
        } else {
          local.campaignSort = { key, direction: key === "primary_dB" ? "desc" : "asc" };
        }
        document.querySelectorAll("[data-campaign-sort]").forEach((candidate) => {
          const active = candidate.dataset.campaignSort === local.campaignSort.key;
          candidate.closest("th").setAttribute("aria-sort", active ? (local.campaignSort.direction === "asc" ? "ascending" : "descending") : "none");
        });
        if (local.campaign) renderCampaignRows(local.campaign.results || [], false);
      }));
      setTab("inspect");
      previewCampaign();
    }

    return {
      close() {
        if (!open()) return false;
        $("lab").removeAttribute("open");
        options.repaint();
        return true;
      },
      init,
      paint,
      refreshCurrent() {
        if (open() && local.tab === "runs") refreshRuns();
        if (open() && local.tab === "campaign" && local.campaign) pollCampaign();
      },
    };
  }

  return createAdamantiumLab;
}));
