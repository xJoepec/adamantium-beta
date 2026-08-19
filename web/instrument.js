(function installInstrument(root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.AdamantiumInstrument = api;
}(typeof globalThis !== "undefined" ? globalThis : this, function instrumentFactory() {
  "use strict";

  const DEVICES = new Set(["bend", "splitter", "lens", "cloak"]);

  function axis(value, cast, label) {
    const raw = Array.isArray(value) ? value : String(value ?? "").split(",");
    const values = [];
    raw.forEach((item) => {
      const text = typeof item === "string" ? item.trim() : item;
      if (text === "") return;
      const parsed = cast(text);
      if (typeof parsed === "number" && !Number.isFinite(parsed)) {
        throw new Error(`invalid ${label}: ${text}`);
      }
      if (!values.includes(parsed)) values.push(parsed);
    });
    if (!values.length) throw new Error(`${label} requires at least one value`);
    return values;
  }

  function expandCampaignMatrix(input, limit = 64) {
    const devices = axis(input.devices, String, "devices");
    devices.forEach((device) => {
      if (!DEVICES.has(device)) throw new Error(`unknown device: ${device}`);
    });
    const wavelengths = axis(input.wavelengths, Number, "wavelengths");
    const indices = axis(input.coreIndices, Number, "core indices");
    const seeds = axis(input.seeds, (value) => Number.parseInt(value, 10), "seeds");
    const steps = Number.parseInt(input.steps, 10);
    if (!Number.isInteger(steps) || steps < 1) throw new Error("steps must be positive");
    if (wavelengths.some((value) => value <= 0)) throw new Error("wavelengths must be positive");
    if (indices.some((value) => value < 1)) throw new Error("core indices must be at least one");
    const count = devices.length * wavelengths.length * indices.length * seeds.length;
    if (count > limit) throw new Error(`campaign expands to ${count} cases; limit is ${limit}`);
    const rows = [];
    devices.forEach((device) => {
      wavelengths.forEach((wavelength) => {
        indices.forEach((nCore) => {
          seeds.forEach((seed) => {
            rows.push({ device, wavelength, n_core: nCore, seed, steps });
          });
        });
      });
    });
    return rows;
  }

  function finiteNumber(value) {
    if (value == null || value === "") return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function numeric(values) {
    return (values || [])
      .map(finiteNumber)
      .filter((value) => value !== null);
  }

  function mean(values) {
    const clean = numeric(values);
    return clean.length ? clean.reduce((sum, value) => sum + value, 0) / clean.length : NaN;
  }

  function standardDeviation(values) {
    const clean = numeric(values);
    if (!clean.length) return NaN;
    const center = mean(clean);
    return Math.sqrt(clean.reduce((sum, value) => sum + ((value - center) ** 2), 0) / clean.length);
  }

  function ema(values, window = 8) {
    const clean = numeric(values);
    if (!clean.length) return [];
    const size = Math.max(1, Number.parseInt(window, 10) || 1);
    const alpha = 2 / (size + 1);
    const output = [clean[0]];
    for (let index = 1; index < clean.length; index += 1) {
      output.push(alpha * clean[index] + (1 - alpha) * output[index - 1]);
    }
    return output;
  }

  function seriesFromHistory(history, key) {
    const rows = [];
    (history || []).forEach((entry, index) => {
      const value = finiteNumber(entry?.[key]);
      if (value === null) return;
      const step = finiteNumber(entry?.step);
      rows.push([step === null ? index + 1 : step, value]);
    });
    return rows;
  }

  function difference(candidate, baseline) {
    const a = finiteNumber(baseline);
    const b = finiteNumber(candidate);
    return a !== null && b !== null ? b - a : null;
  }

  function compactNumber(value, digits = 3) {
    const number = finiteNumber(value);
    if (number === null) return "—";
    if (Math.abs(number) < 0.001 && number !== 0) return number.toExponential(2);
    return number.toFixed(digits);
  }

  function sortCampaignRows(rows, key, direction = "asc") {
    const factor = direction === "desc" ? -1 : 1;
    return (rows || [])
      .map((row, position) => ({ row, position }))
      .sort((left, right) => {
        const a = finiteNumber(left.row?.[key]);
        const b = finiteNumber(right.row?.[key]);
        if (a === null && b !== null) return 1;
        if (a !== null && b === null) return -1;
        if (a !== null && b !== null && a !== b) return factor * (a - b);
        if (a === null && b === null) {
          const aText = String(left.row?.[key] ?? "");
          const bText = String(right.row?.[key] ?? "");
          const compared = aText.localeCompare(bText);
          if (compared) return factor * compared;
        }
        return left.position - right.position;
      })
      .map(({ row }) => row);
  }

  function compareRuns(baseline, candidate) {
    return {
      baseline: baseline.id,
      candidate: candidate.id,
      primary_dB: difference(candidate.primary_dB, baseline.primary_dB),
      residual: difference(candidate.residual, baseline.residual),
      loss: difference(candidate.loss, baseline.loss),
      duration_ms: difference(candidate.duration_ms, baseline.duration_ms),
      wavelength_um: difference(candidate.wavelength_um, baseline.wavelength_um),
      core_index: difference(candidate.core_index, baseline.core_index),
      same_device: baseline.device === candidate.device,
      baseline_confidence: baseline.confidence || "designed",
      candidate_confidence: candidate.confidence || "designed",
    };
  }

  function isComparableRun(run) {
    return Boolean(run && run.state === "done");
  }

  function shouldHydrateRun(runs, selectedId, hydratedId) {
    if (!selectedId || selectedId === hydratedId) return false;
    const selected = (runs || []).find((run) => run.id === selectedId);
    return Boolean(selected && ["done", "stopped"].includes(selected.state));
  }

  function shouldPaintPolledRun(displayedId, polledId) {
    return !displayedId || displayedId === polledId;
  }

  function backendTooltip(backend) {
    const parts = [
      backend?.accelerator,
      backend?.memory,
      backend?.precision,
      backend?.execution,
    ].filter(Boolean);
    const cache = backend?.kernel_cache;
    if (cache) {
      parts.push(`kernel ${cache.metal_kernel}`);
      const count = Number(cache.solver_variants) || 0;
      parts.push(`${count} solver variant${count === 1 ? "" : "s"}`);
    }
    return parts.join(" · ");
  }

  function bilinear(values, i, j) {
    const i0 = Math.floor(i);
    const j0 = Math.floor(j);
    const i1 = Math.min(i0 + 1, values.length - 1);
    const j1 = Math.min(j0 + 1, values[0].length - 1);
    const ti = i - i0;
    const tj = j - j0;
    return (
      (1 - ti) * (1 - tj) * Number(values[i0][j0])
      + ti * (1 - tj) * Number(values[i1][j0])
      + (1 - ti) * tj * Number(values[i0][j1])
      + ti * tj * Number(values[i1][j1])
    );
  }

  function sampleField(values, grid, xUm, yUm) {
    if (!Array.isArray(values) || values.length < 2 || values[0].length < 2) return null;
    const maxX = Number(grid.width_um ?? grid.nx * grid.dx_um) - Number(grid.dx_um);
    const maxY = Number(grid.height_um ?? grid.ny * grid.dx_um) - Number(grid.dx_um);
    const x = Number(xUm);
    const y = Number(yUm);
    if (![x, y, maxX, maxY].every(Number.isFinite) || x < 0 || y < 0 || x > maxX || y > maxY) return null;
    const i = x / maxX * (values.length - 1);
    const j = y / maxY * (values[0].length - 1);
    return { i, j, value: bilinear(values, i, j) };
  }

  function csvCell(value) {
    if (value == null) return "";
    const text = String(value);
    return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  }

  function toCSV(rows, columns) {
    const lines = [columns.map(csvCell).join(",")];
    (rows || []).forEach((row) => {
      lines.push(columns.map((column) => csvCell(row[column])).join(","));
    });
    return `${lines.join("\n")}\n`;
  }

  return {
    backendTooltip,
    compactNumber,
    compareRuns,
    ema,
    expandCampaignMatrix,
    isComparableRun,
    mean,
    sampleField,
    seriesFromHistory,
    shouldHydrateRun,
    shouldPaintPolledRun,
    sortCampaignRows,
    standardDeviation,
    toCSV,
  };
}));
