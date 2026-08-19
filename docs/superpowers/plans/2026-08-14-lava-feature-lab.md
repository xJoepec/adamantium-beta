# LAVA-Inspired Feature Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a progressively disclosed inspection, monitoring, run-database, restart, artifact, and campaign instrument to Adamantium beta without altering its locked primary workbench.

**Architecture:** Extend the existing `RunStore` and versioned local HTTP API with compact run summaries, named field products, safe artifacts, probes, resume lineage, and serialized campaign jobs. Add one `lab +` drawer whose controllers operate on the existing canvases and dock; add a CLI sweep runner over the same `DesignSpec` and `_design` path.

**Tech Stack:** Python 3.10+, NumPy, MLX/JAX solver paths, stdlib HTTP server, semantic HTML, CSS, browser JavaScript, pytest, Playwright browser checks.

**Spec:** `docs/superpowers/specs/2026-08-14-lava-feature-lab-design.md`

## Global Constraints

- Preserve every locked characteristic in `docs/VISUAL_CONTRACT.md`.
- Keep strict verification opt-in in the browser and CLI.
- Keep existing `/api/v1/preview`, `/run`, `/status`, `/stop`, direct device commands, and legacy response keys compatible.
- Serialize local accelerator execution through `EXECUTION_LOCK`.
- Reject paths outside manifest-listed artifacts below the selected run root.
- Browser campaigns contain at most 64 cases.
- No new runtime dependency is permitted.
- This workspace has no `.git` directory, so task-level commit steps are replaced by focused test checkpoints.

---

### Task 1: Lock the primary surface in tests and docs

**Files:**
- Modify: `README.md`
- Modify: `tests/test_frontend.py`
- Verify: `docs/VISUAL_CONTRACT.md`

**Interfaces:**
- Consumes: the current HTML parser test helper `Surface`.
- Produces: a regression contract that permits only one closed `lab` disclosure while retaining the existing masthead, control rail, two canvases, and dock.

- [ ] **Step 1: Write the failing style-lock regression**

```python
def test_locked_surface_adds_lab_only_as_progressive_disclosure():
    surface = Surface()
    surface.feed((Path("web") / "index.html").read_text())
    assert surface.tags_by_id["lab"] == "details"
    assert "open" not in surface.attributes_by_id["lab"]
    assert surface.tags_by_id["mask"] == "canvas"
    assert surface.tags_by_id["field"] == "canvas"
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_frontend.py::test_locked_surface_adds_lab_only_as_progressive_disclosure -q`

Expected: fail because `lab` is absent.

- [ ] **Step 3: Add the README lock notice and the closed semantic disclosure**

Add a prominent README sentence linking `docs/VISUAL_CONTRACT.md`; add `<details id="lab">` without changing the primary sections or their order.

- [ ] **Step 4: Verify GREEN**

Run: `pytest tests/test_frontend.py -q`

Expected: all frontend structure tests pass.

### Task 2: Named field products and physical probes

**Files:**
- Modify: `adamantium/serve.py`
- Modify: `adamantium/campaign.py`
- Modify: `tests/test_server.py`
- Modify: `tests/test_campaign.py`

**Interfaces:**
- Consumes: `_pack_eps`, `_pack_field`, `line_probe`, and a run's private complex field.
- Produces: `field_catalog(frame) -> dict`, `sample_packed_line(field, phase, grid, start, stop, samples) -> dict`, and `POST /api/v1/probe`.

- [ ] **Step 1: Write failing catalog and probe tests**

```python
def test_frame_exposes_named_field_catalog():
    frame = make_frame()
    assert set(frame["fields"]) >= {"epsilon", "field_abs", "field_phase"}
    assert frame["fields"]["field_abs"]["unit"] == "normalized"

def test_sample_packed_line_reports_physical_coordinates():
    probe = sample_packed_line([[0, 1], [2, 3]], [[0, 0], [0, 0]],
                               {"dx_um": 0.1}, [0, 0], [0.1, 0.1], 3)
    assert probe["x_um"] == [0.0, 0.05, 0.1]
    assert len(probe["magnitude"]) == 3
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_server.py -q`

Expected: fail because field catalog and sampler are absent.

- [ ] **Step 3: Implement the minimal catalog and sampler**

Keep existing top-level `eps`, `field`, and `phase`; add descriptors with labels, units, palette, availability, and the packed `values`. Validate finite coordinates, domain bounds, and `2 <= samples <= 512`.

- [ ] **Step 4: Route the probe endpoint and add optional binary/sensor/trust products**

The endpoint resolves one immutable run snapshot, samples `field_abs` and `field_phase`, and returns a typed trace. Final run frames attach fabricated binary and sensor; verified runs attach Trust Field.

- [ ] **Step 5: Verify GREEN**

Run: `pytest tests/test_server.py tests/test_campaign.py -q`

Expected: all focused tests pass.

### Task 3: Run database and safe artifact access

**Files:**
- Modify: `adamantium/serve.py`
- Modify: `tests/test_server.py`

**Interfaces:**
- Consumes: `RunStore.snapshot`, completed run `artifact` dictionaries.
- Produces: `RunStore.list() -> list[dict]`, `artifact_manifest(snapshot) -> dict`, `GET /api/v1/runs`, `GET /api/v1/artifacts`, and `GET /api/v1/download`.

- [ ] **Step 1: Write failing run-order and artifact-security tests**

```python
def test_run_store_lists_compact_newest_first():
    store = RunStore()
    first = store.create(DesignSpec(device="bend"))
    second = store.create(DesignSpec(device="lens"))
    assert [row["id"] for row in store.list()] == [second, first]
    assert "field" not in store.list()[0]

def test_artifact_manifest_rejects_unknown_and_outside_paths(tmp_path):
    snapshot = {"id": "r", "artifact": {"root": str(tmp_path),
                "vtk": str(tmp_path.parent / "outside.vtk")}}
    assert artifact_manifest(snapshot)["items"] == []
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_server.py -q`

Expected: fail because listing and artifact manifest do not exist.

- [ ] **Step 3: Implement compact summaries and manifests**

Summaries include ID, state, phase, timestamps, device, wavelength, core index, progress, primary dB, residual, duration, parent, and campaign. Manifest items include stable keys, labels, MIME types, and download URLs only for existing files whose resolved path is under the resolved run root.

- [ ] **Step 4: Implement GET routes and streamed downloads**

Return structured 400/404 errors for missing run, unknown key, non-file targets, and unsafe paths. Set `Content-Disposition: attachment` and exact content length.

- [ ] **Step 5: Verify GREEN**

Run: `pytest tests/test_server.py -q`

Expected: all server tests pass.

### Task 4: Restart/resume lineage

**Files:**
- Modify: `adamantium/run.py`
- Modify: `adamantium/serve.py`
- Modify: `tests/test_product.py`
- Modify: `tests/test_server.py`

**Interfaces:**
- Consumes: saved restart `rho`, `DesignSpec.from_dict`, the existing optimization callback.
- Produces: `optimize_device(..., initial_rho=None)`, `RunStore.create(spec, parent=None, campaign=None)`, and `POST /api/v1/resume`.

- [ ] **Step 1: Write failing initialization and lineage tests**

```python
def test_optimize_device_accepts_valid_initial_density(monkeypatch):
    result = optimize_device(device, steps=1, initial_rho=np.full(device.n_design, .7))
    assert result["rho"].shape == (device.n_design,)

def test_child_run_records_parent():
    parent = store.create(DesignSpec())
    child = store.create(DesignSpec(steps=2), parent=parent)
    assert store.snapshot(child)["parent"] == parent
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_product.py tests/test_server.py -q`

Expected: fail on missing `initial_rho` and `parent` parameters.

- [ ] **Step 3: Implement validated initial density**

Convert to a flat float array, require exact `device.n_design` length and finite values, clip to `[0, 1]`, and otherwise retain seeded initialization.

- [ ] **Step 4: Extract one reusable server run worker and add resume route**

The route requires a completed/stopped parent with a saved restart, creates a child `DesignSpec` with requested positive extra steps, and submits it through the same execution lock. It never mutates the parent.

- [ ] **Step 5: Verify GREEN**

Run: `pytest tests/test_product.py tests/test_server.py -q`

Expected: all focused tests pass.

### Task 5: Campaign matrix and aggregate results

**Files:**
- Create: `adamantium/matrix.py`
- Modify: `adamantium/serve.py`
- Create: `tests/test_matrix.py`
- Modify: `tests/test_server.py`

**Interfaces:**
- Produces: `expand_matrix(payload, limit=64) -> tuple[DesignSpec, ...]`, `CampaignStore.create(specs) -> str`, `CampaignStore.snapshot(id) -> dict`, `POST/GET /api/v1/campaign`.
- Consumes: canonical `DesignSpec`, `RunStore`, and reusable run submission worker.

- [ ] **Step 1: Write failing matrix tests**

```python
def test_expand_matrix_is_deterministic_cartesian_product():
    specs = expand_matrix({"devices": ["bend"], "wavelengths": [1.31, 1.55],
                           "core_indices": [2.8], "seeds": [0, 1], "steps": 2})
    assert [(s.wavelength_um, s.seed) for s in specs] == [
        (1.31, 0), (1.31, 1), (1.55, 0), (1.55, 1)]

def test_expand_matrix_rejects_more_than_limit():
    with pytest.raises(ValueError, match="64"):
        expand_matrix({"wavelengths": list(range(65))})
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_matrix.py -q`

Expected: import failure because `adamantium.matrix` is absent.

- [ ] **Step 3: Implement deterministic validation and expansion**

Accept arrays for device, wavelength, core index, and seed; reuse scalar design/fabrication/verification controls; deduplicate each axis while preserving order; validate through `DesignSpec`; reject zero or more than 64 products.

- [ ] **Step 4: Implement campaign registry and API**

Campaign snapshots include queued/running/done/error/stopped counts and compact child results. Submit each child using the same serialized worker; a failed case must not prevent later cases.

- [ ] **Step 5: Verify GREEN**

Run: `pytest tests/test_matrix.py tests/test_server.py -q`

Expected: all focused tests pass.

### Task 6: CLI sweep database

**Files:**
- Modify: `adamantium/__main__.py`
- Modify: `adamantium/matrix.py`
- Modify: `tests/test_product.py`
- Modify: `tests/test_matrix.py`

**Interfaces:**
- Consumes: `expand_matrix`, `_design`, comma-separated CLI axis values.
- Produces: `adamantium sweep`, campaign `manifest.json`, `results.json`, and `results.csv`.

- [ ] **Step 1: Write failing parser and dry-run tests**

```python
def test_sweep_parser_expands_axes_without_running():
    args = _parser().parse_args(["sweep", "--devices", "bend,lens",
                                 "--wavelengths", "1.31,1.55", "--dry-run"])
    assert args.command == "sweep"
    assert args.devices == "bend,lens"
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_product.py tests/test_matrix.py -q`

Expected: parser rejects `sweep`.

- [ ] **Step 3: Add parser and pure CSV/result helpers**

The parser exposes `--devices`, `--wavelengths`, `--core-indices`, `--seeds`, `--steps`, existing fabrication/verification controls, `--verify`, `--dry-run`, and `--outdir`. Helpers write deterministic aggregate records.

- [ ] **Step 4: Implement dry-run and sequential execution**

Dry-run prints normalized specs and performs no solve. Execution creates a timestamp/fingerprint campaign root, runs each spec through `_design`, continues after per-case errors, and writes aggregate outputs.

- [ ] **Step 5: Verify GREEN**

Run: `pytest tests/test_product.py tests/test_matrix.py -q && .venv/bin/adamantium sweep --devices bend,lens --wavelengths 1.31,1.55 --steps 1 --dry-run`

Expected: tests pass and dry-run reports four cases.

### Task 7: Locked lab drawer markup and styling

**Files:**
- Modify: `web/index.html`
- Modify: `web/styles.css`
- Modify: `tests/test_frontend.py`

**Interfaces:**
- Produces: `#lab`, `#lab-drawer`, tabs `inspect/monitor/runs/campaign`, layer controls, overlay controls, probe trace, monitor canvas, run table, comparison output, artifact list, campaign inputs, preview, and results table.
- Consumes: current visual tokens and disclosure behavior.

- [ ] **Step 1: Write failing semantic-structure tests**

```python
def test_lab_contains_four_instrument_modes():
    surface = parse_surface()
    for element in ("lab", "inspect-panel", "monitor-panel", "runs-panel",
                    "campaign-panel", "monitor-chart", "probe-chart"):
        assert element in surface.tags_by_id
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_frontend.py -q`

Expected: missing element assertions fail.

- [ ] **Step 3: Add semantic, closed-by-default markup**

Use buttons with `aria-selected`, fieldsets/legends for options, tables for run/campaign results, outputs for live probe values, and canvas alternatives. Do not move or wrap existing primary workbench sections.

- [ ] **Step 4: Add token-preserving drawer and overlay styles**

The drawer is a temporary grid row, bounded in height with internal overflow. At <=820px it becomes a normal-flow stacked surface. Use existing colors, square controls, fine borders, focus states, and reduced-motion behavior.

- [ ] **Step 5: Verify GREEN**

Run: `pytest tests/test_frontend.py -q`

Expected: all frontend structure tests pass.

### Task 8: Lab interaction controllers

**Files:**
- Modify: `web/app.js`
- Modify: `web/index.html`
- Modify: `web/styles.css`
- Modify: `tests/test_frontend.py`

**Interfaces:**
- Consumes: field catalog, run/campaign/artifact APIs, existing `paint`, canvas transforms, and run payload.
- Produces: tab state, layer rendering, linked cursor/probe overlay, monitor calculations, run selection/comparison, resume controls, artifact downloads, matrix preview/submission, and aggregate export.

- [ ] **Step 1: Write failing source-contract tests**

```python
def test_lab_client_uses_versioned_instrument_apis():
    source = (Path("web") / "app.js").read_text()
    for endpoint in ("/api/v1/runs", "/api/v1/artifacts", "/api/v1/probe",
                     "/api/v1/resume", "/api/v1/campaign"):
        assert endpoint in source
```

- [ ] **Step 2: Verify RED**

Run: `pytest tests/test_frontend.py -q`

Expected: endpoint assertions fail.

- [ ] **Step 3: Implement tab/layer/overlay state and rendering**

Split functions by concern inside the existing no-build script: `renderLabTabs`, `renderActiveLayers`, `renderOverlays`, `updateCursorProbe`, and `requestLineProbe`. Keep default `paint` output byte-for-byte equivalent when the lab is closed and defaults are selected.

- [ ] **Step 4: Implement monitor transforms**

Create pure `seriesFromHistory`, `mean`, `standardDeviation`, and `ema` functions; plot selected series with a shared normalized scale or log transform, show summary statistics, and provide reset/export actions.

- [ ] **Step 5: Implement runs, artifacts, comparison, and resume**

Poll compact runs only while the Runs tab is visible. Selecting a run calls status and repaints. Comparison requires two completed rows. Artifact links use server-provided URLs. Resume requires positive additional steps and then follows the new child run.

- [ ] **Step 6: Implement campaign matrix UI**

Parse comma-separated axes, calculate the Cartesian count locally, reject invalid/oversized matrices before submission, submit to the API, poll aggregate status, and export visible results to JSON/CSV.

- [ ] **Step 7: Verify GREEN and syntax**

Run: `pytest tests/test_frontend.py -q && node --check web/app.js`

Expected: tests pass and JavaScript parses successfully.

### Task 9: Full integration and visual verification

**Files:**
- Modify if required by observed defects: files from Tasks 1–8
- Test: entire project and live browser

**Interfaces:**
- Consumes: all completed tasks.
- Produces: fresh evidence that locked/default and opened/advanced workflows work.

- [ ] **Step 1: Run the complete automated suite**

Run: `.venv/bin/pytest && node --check web/app.js && .venv/bin/adamantium --help`

Expected: zero failures; help lists direct device commands and `sweep`.

- [ ] **Step 2: Run focused CLI and API smokes**

Run a one-step direct bend, a sweep dry-run, start the server, check backend and run listing, run a one-step browser design, request a probe, inspect artifacts, and verify an intentionally unsafe artifact request is rejected.

- [ ] **Step 3: Verify the locked default browser surface**

At 1440×900 and 390×844, confirm the closed drawer leaves the restored masthead, control rail, two apertures, and dock visually unchanged. Confirm no horizontal overflow and no console errors.

- [ ] **Step 4: Verify the advanced workflows**

Open each lab tab; switch layers/overlays; draw a probe; select and compare runs; inspect artifact links; preview a four-case campaign; verify keyboard focus and Escape closure; capture desktop and mobile screenshots.

- [ ] **Step 5: Re-run complete verification after any fixes**

Run: `.venv/bin/pytest && node --check web/app.js`

Expected: zero failures after the final edit.
