"use strict";

const $ = (id) => document.getElementById(id);

const DEVICES = [
  ["bend", "90° bend"],
  ["splitter", "1×2 split"],
  ["lens", "lens"],
  ["cloak", "cloak"],
];

const state = {
  device: "bend",
  job: null,
  runId: null,
  activeRunId: null,
  hist: [],
  busy: false,
  pollTimer: null,
  previewController: null,
  toastTimer: null,
};
let labController = null;

async function api(path, options = {}) {
  const { headers, ...request } = options;
  const response = await fetch(path, {
    cache: "no-store",
    ...request,
    headers: { "Content-Type": "application/json", ...(headers || {}) },
  });
  let body;
  try {
    body = await response.json();
  } catch {
    throw new Error(`Local solver returned HTTP ${response.status} without JSON.`);
  }
  if (!response.ok) throw new Error(body.error || `Local solver returned HTTP ${response.status}.`);
  return body;
}

function number(id, fallback) {
  const value = Number.parseFloat($(id).value);
  return Number.isFinite(value) ? value : fallback;
}

function integer(id, fallback) {
  const value = Number.parseInt($(id).value, 10);
  return Number.isFinite(value) ? value : fallback;
}

async function refreshBackend() {
  try {
    const backend = await api("/api/v1/backend");
    const chip = $("chip");
    const disclosure = window.AdamantiumInstrument.backendTooltip(backend);
    chip.querySelector("span").textContent = backend.label || backend.name;
    chip.title = disclosure;
    chip.setAttribute("aria-label", `Active compute backend: ${disclosure}`);
  } catch {
    $("chip").querySelector("span").textContent = "backend unavailable";
  }
}

function runPayload(forRun = false) {
  let points = Math.max(1, integer("spectrum-points", 5));
  if (points > 1 && points % 2 === 0) points += 1;
  $("spectrum-points").value = String(points);
  return {
    device: state.device,
    wavelength: number("lam", 1.55),
    n_core: number("ncore", 2.8),
    steps: Math.max(1, integer("steps", 16)),
    lr: 0.12,
    preview_interval: 2,
    verify: forRun && $("verify-run").checked,
    span_um: Math.max(0, number("span", 0.1)),
    spectrum_points: points,
    etch_bias_um: Math.max(0, number("etch-bias", 0.02)),
    index_delta: Math.max(0, number("index-delta", 0.02)),
    min_feature_um: Math.max(0, number("min-feature", 0.1)),
    crosscheck_jax: $("crosscheck").checked,
  };
}

function debounce(fn, delay = 260) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}

function renderDevices() {
  const segment = $("devices");
  segment.replaceChildren();
  DEVICES.forEach(([id, label], index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.title = `key ${index + 1}`;
    button.className = state.device === id ? "on" : "";
    button.setAttribute("aria-pressed", String(state.device === id));
    button.disabled = state.busy;
    button.addEventListener("click", () => {
      if (state.busy || state.device === id) return;
      state.device = id;
      renderDevices();
      preview();
    });
    segment.append(button);
  });
}

function setBusy(busy) {
  state.busy = busy;
  document.body.dataset.busy = String(busy);
  $("run").disabled = busy;
  $("stop").disabled = !busy;
  document.querySelectorAll(".control-bar > label input, .verification-menu input").forEach((input) => { input.disabled = busy; });
  renderDevices();
}

function toast(message) {
  clearTimeout(state.toastTimer);
  $("toast").textContent = message;
  $("toast").classList.add("show");
  state.toastTimer = setTimeout(() => $("toast").classList.remove("show"), 2400);
}

const previewCache = new Map();

async function preview() {
  if (state.busy) return;
  state.previewController?.abort();
  state.previewController = new AbortController();
  const payload = runPayload(false);
  const cacheKey = `${payload.device}|${payload.wavelength}|${payload.n_core}`;
  const cached = previewCache.get(cacheKey);
  if (cached) {
    state.job = cached;
    state.runId = cached.id;
    state.hist = [];
    paint(cached);
    return;
  }
  setSolveState("PREVIEW", "Solving the as-drawn waveguide.", "No inverse-design steps yet");
  try {
    const job = await api("/api/v1/preview", {
      method: "POST",
      body: JSON.stringify(payload),
      signal: state.previewController.signal,
    });
    previewCache.set(cacheKey, job);
    if (previewCache.size > 24) previewCache.delete(previewCache.keys().next().value);
    state.job = job;
    state.runId = job.id;
    state.hist = [];
    paint(job);
    refreshBackend();
  } catch (error) {
    if (error.name !== "AbortError") paintError(error);
  }
}

async function runDesign() {
  clearTimeout(state.pollTimer);
  state.hist = [];
  setBusy(true);
  $("verification").removeAttribute("open");
  setSolveState("QUEUED", "Reserving the local Metal stream.", "The as-drawn field remains visible while the run starts");
  try {
    const job = await api("/api/v1/run", {
      method: "POST",
      body: JSON.stringify(runPayload(true)),
    });
    state.job = job;
    state.runId = job.id;
    state.activeRunId = job.id;
    paint(job);
    poll(job.id);
  } catch (error) {
    state.activeRunId = null;
    setBusy(false);
    paintError(error);
  }
}

async function poll(runId = state.activeRunId) {
  if (!runId) return;
  const shouldPaint = () => window.AdamantiumInstrument.shouldPaintPolledRun(state.runId, runId);
  try {
    const job = await api(`/api/v1/status?run=${encodeURIComponent(runId)}`);
    if (shouldPaint()) {
      state.job = job;
      if (job.hist) state.hist = job.hist;
      paint(job);
    }
    if (["done", "error", "stopped"].includes(job.state)) {
      if (state.activeRunId === runId) {
        state.activeRunId = null;
        setBusy(false);
      }
      labController?.refreshCurrent();
      if (job.state === "done") {
        toast(job.verification ? "Design verified and evidence written." : "Design complete and artifacts written.");
      }
      return;
    }
    state.pollTimer = setTimeout(() => poll(runId), job.state === "verifying" ? 650 : 380);
  } catch (error) {
    if (shouldPaint()) setSolveState("RETRY", error.message, "Reconnecting to the local solver");
    state.pollTimer = setTimeout(() => poll(runId), 1000);
  }
}

async function stopDesign() {
  const runId = state.activeRunId;
  if (!runId) return;
  $("stop").disabled = true;
  setSolveState("STOPPING", "Stopping at the next solver boundary.", runId);
  try {
    await api("/api/v1/stop", {
      method: "POST",
      body: JSON.stringify({ run: runId }),
    });
  } catch (error) {
    paintError(error);
  }
}

function paint(job) {
  if (!job) return;
  paintSolve(job);
  if (!job.eps?.length || !job.field?.length) return;

  drawMask($("mask"), job.eps);
  drawField($("field"), job.field);
  drawSpark($("spark"), state.hist);
  const grid = job.grid;
  $("mask-meta").textContent = grid ? `${grid.nx}×${grid.ny} · ${Math.round(grid.dx_um * 1000)} nm` : "ε / material";
  $("field-meta").textContent = job.peak ? `peak ${format(job.peak, 3)}` : "normalized field";

  const ports = Object.entries(job.metrics || {}).filter(([, value]) => value && typeof value === "object");
  const [primaryName, primary] = ports[0] || [];
  setThroughput(primary?.dB);
  renderPorts(ports, job.metrics?.R);
  $("objective").textContent = job.loss == null ? "objective / waiting" : `loss ${signed(job.loss, 5)}`;

  const baseline = job.baseline?.[primaryName];
  if (baseline && primary) {
    const delta = primary.dB - baseline.dB;
    $("vs").textContent = `As-drawn ${signed(baseline.dB, 2)} dB · designed ${signed(primary.dB, 2)} dB · ${signed(delta, 2)} dB.`;
  } else {
    $("vs").textContent = job.notes || "As-drawn reference.";
  }
  $("exp").disabled = false;
  labController?.paint(job);
}

function paintSolve(job) {
  const residual = Number.isFinite(Number(job.residual)) ? Number(job.residual).toExponential(2) : "—";
  const timing = job.ms_step ? `${Math.round(job.ms_step)} ms/step` : "";
  const grid = job.grid ? `${job.grid.nx}×${job.grid.ny}` : "";
  const detail = [job.id || state.runId, grid, `r ${residual}`, timing].filter(Boolean).join(" · ");

  if (job.state === "preview") {
    setSolveState("AS-DRAWN", "Reference field solved. Adjust the device or run design.", detail);
  } else if (["queued", "preparing"].includes(job.state)) {
    setSolveState("PREPARING", "Establishing incident flux and numerical scale.", detail);
  } else if (job.state === "running") {
    const parts = [`Adjoint descent · step ${job.step || 0}/${job.spec?.steps || integer("steps", 16)} · β ${format(job.beta, 2)}`];
    const eta = Number(job.eta_seconds);
    if (Number.isFinite(eta) && eta > 0.5) parts.push(`~${eta >= 9.5 ? Math.round(eta) : eta.toFixed(1)} s left`);
    setSolveState("DESIGNING", `${parts.join(" · ")}.`, detail);
  } else if (job.state === "writing") {
    setSolveState("WRITING", "Fabricated geometry solved; writing restart and field artifacts.", detail);
  } else if (job.state === "verifying") {
    setSolveState("VERIFYING", "Sweeping wavelength and fabrication corners.", detail);
  } else if (job.state === "done" && job.verification?.summary) {
    const summary = job.verification.summary;
    setSolveState(
      summary.confidence.toUpperCase(),
      `${summary.cases} cases · worst ${signed(summary.worst_dB, 2)} dB · max residual ${Number(summary.max_residual).toExponential(2)}.`,
      detail,
    );
  } else if (job.state === "done") {
    setSolveState("DESIGNED", "Fabricated result and restart artifacts are ready.", detail);
  } else if (job.state === "stopped") {
    setSolveState("STOPPED", "Run stopped. The last materialized field is preserved.", detail);
  } else if (job.state === "error") {
    setSolveState("ERROR", job.error || "The local solve failed.", detail);
  }
}

function setSolveState(label, message, detail = "") {
  const pill = $("state");
  pill.textContent = label;
  pill.className = "state";
  if (["DESIGNING", "VERIFYING", "WRITING", "PREPARING", "QUEUED"].includes(label)) pill.classList.add("running");
  if (["VERIFIED", "DESIGNED"].includes(label)) pill.classList.add("verified");
  if (label === "ERROR") pill.classList.add("error");
  $("solve").textContent = message;
  $("solve").classList.toggle("error", label === "ERROR");
  $("solve-detail").textContent = detail;
}

function paintError(error) {
  setBusy(false);
  setSolveState("ERROR", error.message, "Check the local server and input values");
  toast(error.message);
}

function setThroughput(value) {
  const numberNode = document.createTextNode(Number.isFinite(Number(value)) ? signed(value, 2) : "—");
  const unit = document.createElement("small");
  unit.textContent = "dB";
  $("tdB").replaceChildren(numberNode, unit);
}

function renderPorts(ports, reflection) {
  const box = $("ports");
  box.replaceChildren();
  if (!ports.length) {
    const empty = document.createElement("p");
    empty.className = "note";
    empty.textContent = "No flux readings yet.";
    box.append(empty);
    return;
  }
  ports.forEach(([name, value]) => {
    const row = document.createElement("div");
    row.className = "port";
    const label = document.createElement("span");
    label.textContent = name;
    const reading = document.createElement("b");
    reading.textContent = `${signed(value.dB, 2)} dB  T=${format(value.T, 3)}`;
    row.append(label, reading);
    box.append(row);
  });
  if (Number.isFinite(Number(reflection))) {
    const row = document.createElement("div");
    row.className = "port dim";
    const label = document.createElement("span");
    label.textContent = "reflection";
    const reading = document.createElement("b");
    reading.textContent = `R=${(Number(reflection) * 100).toFixed(1)}%`;
    row.append(label, reading);
    box.append(row);
  }
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, canvas.clientWidth);
  const height = Math.max(1, canvas.clientHeight);
  const pixelWidth = Math.round(width * dpr);
  const pixelHeight = Math.round(height * dpr);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { context, width, height };
}

function drawGrid(canvas, data, color) {
  const { context, width, height } = setupCanvas(canvas);
  context.fillStyle = "#161410";
  context.fillRect(0, 0, width, height);
  if (!data?.length || !data[0]?.length) return;

  const nx = data.length;
  const ny = data[0].length;
  // reuse the offscreen buffer between polls; a fresh canvas per frame
  // forces an allocation and GPU upload every 380 ms
  let pixels = canvas._adamantiumBuffer;
  if (!pixels || pixels.width !== nx || pixels.height !== ny) {
    pixels = document.createElement("canvas");
    pixels.width = nx;
    pixels.height = ny;
    canvas._adamantiumBuffer = pixels;
    canvas._adamantiumImage = null;
  }
  const pixelContext = pixels.getContext("2d");
  const image = canvas._adamantiumImage || pixelContext.createImageData(nx, ny);
  canvas._adamantiumImage = image;
  for (let i = 0; i < nx; i += 1) {
    for (let j = 0; j < ny; j += 1) {
      const index = ((ny - j - 1) * nx + i) * 4;
      const rgb = color(Number(data[i][j]) || 0);
      image.data[index] = rgb[0];
      image.data[index + 1] = rgb[1];
      image.data[index + 2] = rgb[2];
      image.data[index + 3] = 255;
    }
  }
  pixelContext.putImageData(image, 0, 0);
  const scale = Math.min(width / nx, height / ny);
  const drawWidth = nx * scale;
  const drawHeight = ny * scale;
  const x = (width - drawWidth) / 2;
  const y = (height - drawHeight) / 2;
  canvas._adamantiumTransform = { x, y, drawWidth, drawHeight, nx, ny };
  context.imageSmoothingEnabled = false;
  context.drawImage(pixels, x, y, drawWidth, drawHeight);
}

function drawMask(canvas, eps) {
  drawGrid(canvas, eps, (value) => (value > 0.35 ? [201, 133, 74] : [42, 36, 28]));
}

function heat(value) {
  const t = Math.max(0, Math.min(1, value));
  const dark = [28, 24, 20];
  const resist = [201, 133, 74];
  const paper = [237, 230, 216];
  const a = t < 0.5 ? dark : resist;
  const b = t < 0.5 ? resist : paper;
  const q = t < 0.5 ? t * 2 : (t - 0.5) * 2;
  return a.map((channel, index) => Math.round(channel + (b[index] - channel) * q));
}

function drawField(canvas, field) {
  drawGrid(canvas, field, heat);
}

function drawSpark(canvas, history) {
  const { context, width, height } = setupCanvas(canvas);
  context.clearRect(0, 0, width, height);
  context.strokeStyle = "rgba(237,230,216,.08)";
  context.beginPath();
  context.moveTo(0, height - 4.5);
  context.lineTo(width, height - 4.5);
  context.stroke();
  const values = (history || [])
    .map((entry) => (typeof entry === "number" ? entry : entry?.loss))
    .filter((value) => Number.isFinite(value));
  if (!values.length) return;
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const range = hi - lo || 1;
  context.strokeStyle = "#c9854a";
  context.fillStyle = "#c9854a";
  context.lineWidth = 1.4;
  context.beginPath();
  values.forEach((value, index) => {
    const x = values.length === 1 ? width - 4 : (index / (values.length - 1)) * width;
    const y = height - 5 - ((value - lo) / range) * (height - 10);
    if (index) context.lineTo(x, y); else context.moveTo(x, y);
  });
  context.stroke();
  if (values.length === 1) {
    context.beginPath();
    context.arc(width - 4, height - 5, 2.2, 0, Math.PI * 2);
    context.fill();
    return;
  }
  // mark the best objective reached so far
  const bestIndex = values.indexOf(lo);
  const bx = (bestIndex / (values.length - 1)) * width;
  const by = height - 5 - ((values[bestIndex] - lo) / range) * (height - 10);
  context.beginPath();
  context.arc(Math.min(Math.max(bx, 4), width - 4), by, 2.4, 0, Math.PI * 2);
  context.fill();
}

function exportJob() {
  if (!state.job) return;
  const blob = new Blob([JSON.stringify(state.job, null, 2)], { type: "application/json" });
  const anchor = document.createElement("a");
  anchor.href = URL.createObjectURL(blob);
  anchor.download = `adamantium-${state.device}-${state.runId || "preview"}.json`;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
}

function format(value, digits = 2) {
  return value != null && Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
}

function signed(value, digits = 2) {
  if (value == null) return "—";
  const parsed = Number(value);
  return Number.isFinite(parsed) ? `${parsed > 0 ? "+" : ""}${parsed.toFixed(digits)}` : "—";
}

function init() {
  renderDevices();
  $("run").addEventListener("click", runDesign);
  $("stop").addEventListener("click", stopDesign);
  $("exp").addEventListener("click", exportJob);
  $("verify-run").addEventListener("change", () => {
    $("run").textContent = $("verify-run").checked ? "Run + verify" : "Run design";
  });
  labController = window.createAdamantiumLab({
    $,
    api,
    drawGrid,
    getRunPayload: runPayload,
    getState: () => state,
    setupCanvas,
    signed,
    toast,
    repaint: () => { if (state.job) paint(state.job); },
    applyJob: (job, follow = false) => {
      state.job = job;
      state.runId = job.id;
      state.hist = job.hist || [];
      if (follow) {
        state.activeRunId = job.id;
        setBusy(true);
      }
      paint(job);
      if (follow) poll(job.id);
    },
  });
  labController.init();
  const requestPreview = debounce(preview);
  ["lam", "ncore"].forEach((id) => $(id).addEventListener("change", requestPreview));
  $("run").title = "⌘⏎";
  $("stop").title = "Esc";
  window.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !state.busy) {
      event.preventDefault();
      runDesign();
    }
    const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName);
    if (!typing && !event.metaKey && !event.ctrlKey && !event.altKey && !state.busy) {
      const slot = Number.parseInt(event.key, 10) - 1;
      if (slot >= 0 && slot < DEVICES.length && DEVICES[slot][0] !== state.device) {
        state.device = DEVICES[slot][0];
        renderDevices();
        preview();
      }
    }
    if (event.key === "Escape") {
      if (labController.close()) return;
      if ($("verification").open) $("verification").removeAttribute("open");
      else if (state.busy) stopDesign();
    }
  });
  new ResizeObserver(() => {
    if (state.job?.eps) paint(state.job);
  }).observe($("workbench"));
  refreshBackend();
  preview();
}

init();
