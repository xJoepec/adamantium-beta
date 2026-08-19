# LAVA-inspired feature lab design

Date: 2026-08-14  
Product: Adamantium beta  
Status: approved architecture

## Goal

Turn the existing local inverse-design workbench into a complete design,
inspection, campaign, and evidence instrument while preserving the restored
interface defined in [`docs/VISUAL_CONTRACT.md`](../../VISUAL_CONTRACT.md).
The default experience remains: choose a device, solve the as-drawn field, run
the design, and read throughput. Advanced capability is available on demand.

## Source ideas

The feature model adapts workflow principles from NASA LAVA rather than its
visual design:

- automate error-prone setup and post-processing;
- keep solver, restart, monitoring, probes, and exports in one reproducible run;
- treat parameter sweeps as first-class run databases;
- expose selectable history variables, ranges, log scaling, mean, standard
  deviation, and exponential moving averages;
- provide volume fields, slices/probes, diagnostics, and interoperable output;
- specialize execution for the available accelerator and make that choice
  observable.

Primary references:

- <https://www.nas.nasa.gov/LAVA/introduction/>
- <https://www.nas.nasa.gov/LAVA/utils_docs/tools/>
- <https://www.nas.nasa.gov/LAVA/utils_docs/database_running/>
- <https://www.nas.nasa.gov/LAVA/curv_docs/variables/>
- <https://www.nas.nasa.gov/LAVA/curv_docs/file_formats/>
- <https://www.nas.nasa.gov/LAVA/setup_docs/gpu_binaries/>

## Chosen interaction model

One `lab +` disclosure is added to the existing control rail beside `verify +`.
Opening it reveals a temporary full-width drawer between the controls and the
workbench. Closing it returns the page to the exact primary composition. The
drawer uses the current palette, one-pixel rules, typography, spacing rhythm,
and square controls.

The drawer has four compact modes. It must not become a card dashboard.

### Inspect

- Switch the left aperture among material epsilon, fabricated binary mask,
  residual/error sensor, and Trust Field when verification exists.
- Switch the right aperture among field magnitude and phase.
- Show a cursor probe with physical `x/y`, grid `i/j`, active scalar value,
  field magnitude, and phase.
- Add click-drag line probes with a small inline trace and CSV export.
- Overlay ports, PML boundary, grid, and probe geometry independently.
- Keep both canvases linked: a cursor or probe drawn in one appears in the
  corresponding physical position in the other.

### Monitor

- Plot loss, residual, step time, primary-port dB, and input flux from the run
  history.
- Allow multiple selected series, linear/log scale where valid, range reset,
  mean, standard deviation, and exponential moving average.
- Keep the existing objective spark as the at-a-glance default. The detailed
  monitor exists only in the opened drawer.

### Runs

- List all in-memory runs, including preview, queued, active, stopped, failed,
  designed, and verified states.
- Selecting a run rehydrates its available mask, field, ports, history, and
  artifact metadata into the existing workbench.
- Compare two completed runs by primary-port delta, loss delta, residual,
  runtime, wavelength, core index, device, and verification confidence.
- Surface restart, monitor, VTK, probe CSV, evidence, and verification files as
  explicit downloads.
- Resume a completed or stopped design from its saved density with a specified
  number of additional steps. A resumed run receives a new immutable run ID and
  records its parent ID.

### Campaign

- Build a Cartesian run matrix over wavelength, core index, seed, and device.
- Preview the expanded case count before submission and cap browser campaigns
  at 64 cases.
- Submit cases to the existing serialized accelerator execution queue so one
  MLX stream owns the device at a time.
- Show queued/running/done/error counts and a result table sortable by primary
  port, residual, and duration.
- Export the matrix and results as JSON and CSV.
- Provide the equivalent CLI command through `adamantium sweep` for longer or
  scripted campaigns.

## Backend architecture

### Run registry

`RunStore` gains ordered listing, immutable parent metadata, safe result
selection, and campaign membership. Snapshots remain deep copies. Large raw
arrays are stored in a private server-side payload and never duplicated into
every list response.

### Data products

Every materialized frame exposes a named field catalog:

- `epsilon`, `binary`, `sensor`, and optional `trust` scalar fields;
- `field_abs` and `field_phase` field products;
- grid dimensions, spacing, PML depth, ports, and units;
- monitor rows with loss, residual, time, port dB, and input flux.

Existing response keys remain available during beta for compatibility. New UI
code reads the field catalog.

### HTTP API

- `GET /api/v1/runs` returns compact ordered run summaries.
- `GET /api/v1/status?run=…` remains the detailed run response.
- `GET /api/v1/artifacts?run=…` returns a typed artifact manifest.
- `GET /api/v1/download?run=…&artifact=…` downloads only manifest-listed files
  below that run's directory.
- `POST /api/v1/probe` samples a line from a run's complex field and returns
  distance, coordinates, magnitude, and phase.
- `POST /api/v1/resume` creates a child run from a persisted density.
- `POST /api/v1/campaign` validates and expands a matrix, creates run records,
  and submits them to the serialized execution queue.
- `GET /api/v1/campaign?campaign=…` returns aggregate progress and results.

All endpoints return structured JSON errors. Path traversal, unknown artifact
names, missing fields, invalid line coordinates, oversized matrices, and
non-resumable runs are rejected before execution.

### Solver changes

`optimize_device` accepts an optional initial density. Fresh runs keep the
current seeded initialization. Resume runs load and validate the saved density,
then continue through the same MLX/JAX path without changing the solver's
numerical contract.

The MLX execution lock remains intentional: campaign cases queue instead of
contending for unified memory. Backend metadata reports MLX version, selected
device, dtype, kernel-cache state, grid signature, and warm/cold status where
available. No fake parallelism is presented to the user.

## CLI

`adamantium sweep` accepts comma-separated device, wavelength, core-index, and
seed axes plus the existing design and optional verification controls. It has a
`--dry-run` matrix preview, writes one campaign manifest, uses one directory per
case, and writes aggregate `results.json` and `results.csv` files. Direct
`adamantium bend`, `splitter`, `lens`, and `cloak` commands remain unchanged.

## Error and interruption behavior

- Stopping one run does not cancel unrelated queued campaign cases.
- A campaign can stop pending cases while preserving materialized cases.
- A failed case records its error and allows later cases to continue.
- Losing browser connectivity does not stop server-side work; the Runs tab
  reattaches by ID.
- Unavailable Trust Field or binary data produces a disabled layer option with
  a concise reason.
- Probe and monitor exports are generated from the selected immutable snapshot.

## Test strategy

Implementation follows red-green-refactor in these slices:

1. visual-contract and primary-surface regression tests;
2. run listing and safe artifact-manifest/download behavior;
3. field catalog and line-probe sampling;
4. resume initialization and parent lineage;
5. campaign matrix validation, expansion, isolation, and partial failure;
6. CLI sweep parsing, dry-run, and aggregate output;
7. frontend structure, keyboard semantics, progressive disclosure, and mobile
   layout;
8. live browser checks for previews, a short design, layer switching, probing,
   run selection, campaign dry-run, downloads, console errors, and responsive
   rendering.

The full Python suite, JavaScript syntax check, direct CLI smoke tests, API
smoke tests, and desktop/mobile browser verification are required before a
completion claim.

## Compatibility and limits

- The canonical workbench appearance is locked; only explicitly disclosed lab
  surfaces are added.
- Strict verification stays opt-in for both browser and CLI runs.
- Existing versioned endpoints and direct device commands remain valid.
- Campaign execution is local and serialized in beta; it is not a cluster
  scheduler.
- Adamantium remains a scalar 2D TM research instrument, not foundry sign-off.
