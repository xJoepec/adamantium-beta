def test_run_store_keeps_jobs_independent_and_cancellable():
    from adamantium.serve import RunStore
    from adamantium.specs import DesignSpec

    store = RunStore()
    first = store.create(DesignSpec(device="bend"))
    second = store.create(DesignSpec(device="lens"))
    store.update(first, state="running", step=3)
    store.update(second, state="preview", step=0)
    store.cancel(first)

    assert store.snapshot(first)["state"] == "running"
    assert store.snapshot(first)["step"] == 3
    assert store.should_stop(first) is True
    assert store.snapshot(second)["state"] == "preview"
    assert store.should_stop(second) is False


def test_web_root_supports_source_checkout_and_installed_wheel(tmp_path):
    """The console server must find its UI without an editable-install shim."""
    from adamantium.serve import find_web_root

    checkout = tmp_path / "checkout"
    package = checkout / "adamantium"
    source_web = checkout / "web"
    package.mkdir(parents=True)
    source_web.mkdir()
    (source_web / "index.html").write_text("source")

    assert find_web_root(package / "serve.py", tmp_path / "unused") == source_web

    installed_package = tmp_path / "lib" / "adamantium"
    installed_package.mkdir(parents=True)
    installed_web = tmp_path / "share" / "adamantium" / "web"
    installed_web.mkdir(parents=True)
    (installed_web / "index.html").write_text("installed")

    assert find_web_root(installed_package / "serve.py", tmp_path) == installed_web


def test_run_store_records_resume_and_campaign_lineage():
    """A child run must never overwrite or lose its provenance."""
    from adamantium.serve import RunStore
    from adamantium.specs import DesignSpec

    store = RunStore()
    parent = store.create(DesignSpec(device="bend"))
    child = store.create(
        DesignSpec(device="bend", steps=4),
        parent=parent,
        campaign="campaign-01",
    )

    assert store.snapshot(child)["parent"] == parent
    assert store.snapshot(child)["campaign"] == "campaign-01"
    assert store.snapshot(parent).get("parent") is None


def test_run_store_snapshots_do_not_expose_mutable_state():
    from adamantium.serve import RunStore
    from adamantium.specs import DesignSpec

    store = RunStore()
    run_id = store.create(DesignSpec())
    snapshot = store.snapshot(run_id)
    snapshot["state"] = "corrupted"

    assert store.snapshot(run_id)["state"] == "queued"


def test_run_store_lists_compact_summaries_newest_first():
    """Returning full frames would make run polling duplicate large field arrays."""
    from adamantium.serve import RunStore
    from adamantium.specs import DesignSpec

    store = RunStore()
    first = store.create(DesignSpec(device="bend"))
    store.update(first, field=[[1.0]], residual=1e-4)
    second = store.create(DesignSpec(device="lens", wavelength_um=1.31))
    store.update(
        second,
        state="done",
        phase="VERIFIED",
        created_at="2026-08-14T12:00:00+00:00",
        updated_at="2026-08-14T12:00:01.500000+00:00",
        verification={"summary": {"confidence": "verified"}},
    )

    rows = store.list()

    assert [row["id"] for row in rows] == [second, first]
    assert rows[0]["device"] == "lens"
    assert rows[0]["wavelength_um"] == 1.31
    assert rows[0]["duration_ms"] == 1500.0
    assert rows[0]["confidence"] == "verified"
    assert "field" not in rows[0]
    assert "field" not in rows[1]


def test_artifact_manifest_omits_files_outside_the_run_root(tmp_path):
    """A forged artifact path must never become a local-file download."""
    from adamantium.serve import artifact_manifest

    root = tmp_path / "run"
    root.mkdir()
    monitor = root / "adamantium.data.iter"
    monitor.write_text("# monitor\n")
    outside = tmp_path / "outside.vtk"
    outside.write_text("private\n")
    snapshot = {
        "id": "bend-safe",
        "artifact": {
            "root": str(root),
            "monitor": str(monitor),
            "vtk": str(outside),
        },
    }

    manifest = artifact_manifest(snapshot)

    assert [item["key"] for item in manifest["items"]] == ["monitor"]
    assert manifest["items"][0]["bytes"] == len("# monitor\n")
    assert manifest["items"][0]["download_url"].endswith(
        "run=bend-safe&artifact=monitor"
    )


def test_artifact_path_rejects_unknown_manifest_key(tmp_path):
    """Downloads must resolve through the generated manifest, never raw paths."""
    import pytest

    from adamantium.serve import artifact_path

    root = tmp_path / "run"
    root.mkdir()
    snapshot = {"id": "bend-safe", "artifact": {"root": str(root)}}

    with pytest.raises(KeyError, match="unknown artifact"):
        artifact_path(snapshot, "../../outside")


def test_resume_spec_uses_positive_additional_steps_without_mutating_parent():
    """Resume controls must produce a new run contract, not alter prior evidence."""
    from adamantium.serve import resume_spec
    from adamantium.specs import DesignSpec

    original = DesignSpec(device="splitter", wavelength_um=1.31, steps=16)
    snapshot = {
        "id": "splitter-parent",
        "state": "done",
        "spec": original.to_dict(),
        "artifact": {"restart": "placeholder"},
    }

    resumed = resume_spec(snapshot, {"additional_steps": 7})

    assert resumed.device == "splitter"
    assert resumed.wavelength_um == 1.31
    assert resumed.steps == 7
    assert original.steps == 16


def test_restart_density_reads_the_manifest_listed_density(tmp_path):
    """Resume must consume the exact saved rho rather than a fabricated default."""
    import numpy as np

    from adamantium.serve import load_restart_density

    root = tmp_path / "run"
    restart_dir = root / "restart"
    restart_dir.mkdir(parents=True)
    restart = restart_dir / "adamantium_restart.000003.npz"
    expected = np.array([0.1, 0.4, 0.9])
    np.savez(restart, rho=expected, step=3)
    snapshot = {
        "id": "bend-parent",
        "state": "done",
        "artifact": {"root": str(root), "restart": str(restart)},
    }

    actual = load_restart_density(snapshot)

    np.testing.assert_allclose(actual, expected)


def test_payload_contract_maps_ui_units_to_design_spec():
    from adamantium.serve import spec_from_payload

    spec = spec_from_payload(
        {
            "device": "splitter",
            "wavelength": 1.31,
            "n_core": 2.6,
            "steps": 30,
            "lr": 0.08,
            "preview_interval": 3,
            "span_um": 0.08,
            "spectrum_points": 7,
            "etch_bias_um": 0.03,
        }
    )

    assert spec.device == "splitter"
    assert spec.wavelength_um == 1.31
    assert spec.core_index == 2.6
    assert spec.learning_rate == 0.08
    assert spec.preview_interval == 3
    assert spec.verification.wavelengths(1.31)[0] == 1.27
    assert spec.fabrication.etch_bias_um == 0.03


def test_frame_exposes_geometry_needed_by_the_inspection_aperture():
    import numpy as np

    from adamantium.devices import bend
    from adamantium.serve import _frame

    device = bend(n=32, dx=0.08, npml=4)
    ez = np.ones(device.fixed.shape, dtype=complex) * (1 + 1j)
    frame = _frame(
        device,
        0,
        0.0,
        device.fixed,
        ez,
        {"out": {"T": 0.5, "dB": -3.01}, "Pin": 1.0},
        1e-5,
        2.0,
    )

    assert frame["grid"]["npml"] == 4
    assert frame["grid"]["width_um"] == 2.56
    assert frame["ports"]["in"]["axis"] == "x"
    assert frame["ports"]["out"]["sign"] == -1
    assert len(frame["phase"]) == len(frame["field"])
    assert set(frame["fields"]) >= {"epsilon", "field_abs", "field_phase"}
    assert frame["fields"]["field_abs"]["unit"] == "normalized"


def test_sample_packed_line_reports_physical_coordinates_and_interpolates():
    """Dropping bilinear sampling would make cursor traces jump by whole cells."""
    from adamantium.serve import sample_packed_line

    probe = sample_packed_line(
        [[0.0, 1.0], [2.0, 3.0]],
        [[0.0, 0.0], [0.0, 0.0]],
        {"nx": 2, "ny": 2, "dx_um": 0.1},
        [0.0, 0.0],
        [0.1, 0.1],
        3,
    )

    assert probe["x_um"] == [0.0, 0.05, 0.1]
    assert probe["y_um"] == [0.0, 0.05, 0.1]
    assert probe["magnitude"] == [0.0, 1.5, 3.0]
    assert probe["phase"] == [0.0, 0.0, 0.0]


def test_sample_packed_line_rejects_points_outside_the_domain():
    """Accepting outside coordinates would silently clamp invalid physical probes."""
    import pytest

    from adamantium.serve import sample_packed_line

    with pytest.raises(ValueError, match="domain"):
        sample_packed_line(
            [[0.0, 1.0], [2.0, 3.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            {"nx": 2, "ny": 2, "dx_um": 0.1},
            [-0.1, 0.0],
            [0.1, 0.1],
            3,
        )


def test_probe_from_snapshot_requires_a_materialized_field():
    """A queued run must not masquerade as probeable data."""
    import pytest

    from adamantium.serve import probe_from_snapshot

    with pytest.raises(ValueError, match="field"):
        probe_from_snapshot(
            {"id": "bend-queued", "state": "queued"},
            {"start": [0.0, 0.0], "stop": [0.1, 0.1], "samples": 3},
        )


def test_probe_uses_typed_field_catalog_when_solver_phase_is_a_label():
    """The solver-stage label must never be parsed as the complex field phase."""
    from adamantium.serve import probe_from_snapshot

    snapshot = {
        "id": "bend-preview",
        "state": "preview",
        "phase": "AS-DRAWN",
        "grid": {"nx": 2, "ny": 2, "dx_um": 0.1},
        "fields": {
            "field_abs": {"available": True, "values": [[0.0, 1.0], [2.0, 3.0]]},
            "field_phase": {"available": True, "values": [[0.0, 0.0], [0.0, 0.0]]},
        },
    }

    response = probe_from_snapshot(
        snapshot,
        {"start": [0.0, 0.0], "stop": [0.1, 0.1], "samples": 3},
    )

    assert response["trace"]["magnitude"] == [0.0, 1.5, 3.0]


def test_optional_inspection_fields_preserve_unavailable_reasons():
    """Missing verification data should disable Trust, not make the layer vanish."""
    from adamantium.serve import attach_optional_fields

    frame = {"fields": {}}
    attach_optional_fields(frame, binary=[[0, 1]], sensor=[[0.2, 0.8]])

    assert frame["fields"]["binary"]["available"] is True
    assert frame["fields"]["sensor"]["values"] == [[0.2, 0.8]]
    assert frame["fields"]["trust"]["available"] is False
    assert "verification" in frame["fields"]["trust"]["reason"]


def test_launch_campaign_registers_every_case_before_returning():
    """The browser must immediately receive stable IDs for the whole run database."""
    from adamantium.matrix import CampaignStore
    from adamantium.serve import launch_campaign

    campaigns = CampaignStore()
    materialized = {}

    def submitter(spec, **metadata):
        run_id = f"run-{len(materialized)}"
        materialized[run_id] = {
            "id": run_id,
            "state": "queued",
            "phase": "WAITING FOR METAL",
            "campaign": metadata["campaign"],
        }
        return run_id

    snapshot = launch_campaign(
        {
            "devices": ["bend", "lens"],
            "wavelengths": [1.31, 1.55],
            "core_indices": [2.8],
            "seeds": [0],
            "steps": 1,
        },
        campaign_store=campaigns,
        submitter=submitter,
        lookup=materialized.get,
    )

    assert snapshot["case_count"] == 4
    assert snapshot["counts"]["queued"] == 4
    assert [result["run"] for result in snapshot["results"]] == [
        "run-0",
        "run-1",
        "run-2",
        "run-3",
    ]
    assert {run["campaign"] for run in materialized.values()} == {snapshot["id"]}


def test_monitor_row_carries_solver_and_port_variables():
    """Dropping residual or flux would make detailed monitor series empty."""
    from adamantium.serve import monitor_row

    row = monitor_row(
        3,
        -0.25,
        {"out": {"T": 0.5, "dB": -3.01}, "Pin": 1.2},
        8e-5,
        14.5,
    )

    assert row == {
        "step": 3,
        "loss": -0.25,
        "residual": 8e-5,
        "ms": 14.5,
        "primary_dB": -3.01,
        "Pin": 1.2,
    }


def test_interactive_verification_is_opt_in():
    from adamantium.serve import verification_requested

    assert verification_requested({}) is False
    assert verification_requested({"verify": False}) is False
    assert verification_requested({"verify": True}) is True
