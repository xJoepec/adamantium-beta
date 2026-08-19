const test = require("node:test");
const assert = require("node:assert/strict");
const instrument = require("../../web/instrument.js");

test("campaign matrix expands stable deduplicated axes", () => {
  const matrix = instrument.expandCampaignMatrix({
    devices: "lens,lens,bend",
    wavelengths: "1.55,1.31",
    coreIndices: "2.8",
    seeds: "0,1",
    steps: 3,
  });

  assert.equal(matrix.length, 8);
  assert.deepEqual(matrix[0], {
    device: "lens",
    wavelength: 1.55,
    n_core: 2.8,
    seed: 0,
    steps: 3,
  });
  assert.deepEqual(matrix.at(-1), {
    device: "bend",
    wavelength: 1.31,
    n_core: 2.8,
    seed: 1,
    steps: 3,
  });
});

test("campaign matrix rejects invalid and oversized axes", () => {
  assert.throws(
    () => instrument.expandCampaignMatrix({
      devices: "bend",
      wavelengths: Array.from({ length: 65 }, (_, index) => 1 + index / 100).join(","),
      coreIndices: "2.8",
      seeds: "0",
      steps: 1,
    }),
    /64/,
  );
  assert.throws(
    () => instrument.expandCampaignMatrix({
      devices: "bend,unknown",
      wavelengths: "1.55",
      coreIndices: "2.8",
      seeds: "0",
      steps: 1,
    }),
    /unknown device/,
  );
});

test("campaign results sort stably with missing values last", () => {
  const rows = [
    { index: 0, primary_dB: null },
    { index: 1, primary_dB: -1.2 },
    { index: 2, primary_dB: -3.4 },
  ];

  assert.deepEqual(
    instrument.sortCampaignRows(rows, "primary_dB", "desc").map((row) => row.index),
    [1, 2, 0],
  );
  assert.deepEqual(
    instrument.sortCampaignRows(rows, "primary_dB", "asc").map((row) => row.index),
    [2, 1, 0],
  );
  assert.deepEqual(rows.map((row) => row.index), [0, 1, 2]);
});

test("monitor transforms calculate statistics and exponential moving average", () => {
  assert.equal(instrument.mean([1, 2, 3]), 2);
  assert.equal(instrument.mean([null, "", 2]), 2);
  assert.ok(Math.abs(instrument.standardDeviation([1, 2, 3]) - 0.8164965809) < 1e-9);
  assert.deepEqual(
    instrument.ema([1, 3, 5], 2).map((value) => Number(value.toFixed(6))),
    [1, 2.333333, 4.111111],
  );
});

test("missing run metrics remain missing instead of becoming fake zeros", () => {
  const comparison = instrument.compareRuns(
    { id: "a", device: "bend", primary_dB: null, residual: null, loss: null },
    { id: "b", device: "bend", primary_dB: null, residual: null, loss: null },
  );

  assert.equal(comparison.primary_dB, null);
  assert.equal(comparison.residual, null);
  assert.equal(comparison.loss, null);
  assert.equal(comparison.duration_ms, null);
  assert.equal(instrument.compactNumber(null, 2), "—");
  assert.equal(instrument.compactNumber(8e-5, 2), "8.00e-5");
  assert.equal(instrument.compactNumber(0, 2), "0.00");
});

test("history series reads real monitor rows and skips missing values", () => {
  const history = [
    { step: 1, loss: 0.4, residual: 1e-3, ms: 12, primary_dB: -4, Pin: 1.1 },
    { step: 2, loss: 0.2, residual: 5e-4, ms: 10, primary_dB: -2, Pin: 1.0 },
    { step: 3, loss: 0.1 },
  ];

  assert.deepEqual(instrument.seriesFromHistory(history, "loss"), [[1, 0.4], [2, 0.2], [3, 0.1]]);
  assert.deepEqual(instrument.seriesFromHistory(history, "primary_dB"), [[1, -4], [2, -2]]);
});

test("run comparison reports signed deltas from the selected baseline", () => {
  const comparison = instrument.compareRuns(
    { id: "a", device: "bend", wavelength_um: 1.5, core_index: 2.5, primary_dB: -3, residual: 2e-4, loss: 0.4, duration_ms: 1000, confidence: "designed" },
    { id: "b", device: "bend", wavelength_um: 1.75, core_index: 3, primary_dB: -1.5, residual: 1e-4, loss: 0.2, duration_ms: 1250, confidence: "verified" },
  );

  assert.deepEqual(comparison, {
    baseline: "a",
    candidate: "b",
    primary_dB: 1.5,
    residual: -1e-4,
    loss: -0.2,
    duration_ms: 250,
    wavelength_um: 0.25,
    core_index: 0.5,
    same_device: true,
    baseline_confidence: "designed",
    candidate_confidence: "verified",
  });
});

test("only immutable completed runs can enter a comparison", () => {
  assert.equal(instrument.isComparableRun({ state: "done" }), true);
  assert.equal(instrument.isComparableRun({ state: "preview" }), false);
  assert.equal(instrument.isComparableRun({ state: "running" }), false);
  assert.equal(instrument.isComparableRun({ state: "stopped" }), false);
  assert.equal(instrument.isComparableRun(null), false);
});

test("a resumed selection hydrates once when its child becomes materialized", () => {
  const runs = [
    { id: "child", state: "done" },
    { id: "parent", state: "done" },
  ];

  assert.equal(instrument.shouldHydrateRun(runs, "child", "parent"), true);
  assert.equal(instrument.shouldHydrateRun(runs, "child", "child"), false);
  assert.equal(
    instrument.shouldHydrateRun([{ id: "child", state: "running" }], "child", null),
    false,
  );
});

test("background polling does not steal focus from a run selected for inspection", () => {
  assert.equal(instrument.shouldPaintPolledRun("active", "active"), true);
  assert.equal(instrument.shouldPaintPolledRun("historical", "active"), false);
  assert.equal(instrument.shouldPaintPolledRun(null, "active"), true);
});

test("accelerator telemetry becomes a concise truthful disclosure", () => {
  assert.equal(
    instrument.backendTooltip({
      accelerator: "Metal",
      memory: "unified",
      precision: "float32 / complex64",
      execution: "fused stencil",
      kernel_cache: { metal_kernel: "ready", solver_variants: 3 },
    }),
    "Metal · unified · float32 / complex64 · fused stencil · kernel ready · 3 solver variants",
  );
});

test("cursor sampling maps physical coordinates onto packed field cells", () => {
  const sample = instrument.sampleField(
    [[0, 1], [2, 3]],
    { nx: 2, ny: 2, dx_um: 0.1, width_um: 0.2, height_um: 0.2 },
    0.05,
    0.05,
  );

  assert.deepEqual(sample, { i: 0.5, j: 0.5, value: 1.5 });
});

test("CSV output quotes commas and emits stable columns", () => {
  const csv = instrument.toCSV(
    [{ run: "bend,one", state: "done", primary_dB: -1.25 }],
    ["run", "state", "primary_dB"],
  );

  assert.equal(csv, 'run,state,primary_dB\n"bend,one",done,-1.25\n');
});
