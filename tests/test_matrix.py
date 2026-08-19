import pytest


def test_expand_matrix_is_a_deterministic_cartesian_product():
    """Changing loop order would make campaign IDs and comparisons unstable."""
    from adamantium.matrix import expand_matrix

    specs = expand_matrix(
        {
            "devices": ["bend"],
            "wavelengths": [1.31, 1.55],
            "core_indices": [2.8],
            "seeds": [0, 1],
            "steps": 2,
        }
    )

    assert [
        (spec.device, spec.wavelength_um, spec.core_index, spec.seed)
        for spec in specs
    ] == [
        ("bend", 1.31, 2.8, 0),
        ("bend", 1.31, 2.8, 1),
        ("bend", 1.55, 2.8, 0),
        ("bend", 1.55, 2.8, 1),
    ]
    assert all(spec.steps == 2 for spec in specs)


def test_expand_matrix_deduplicates_axes_without_reordering():
    """Duplicate user values must not waste accelerator runs."""
    from adamantium.matrix import expand_matrix

    specs = expand_matrix(
        {
            "devices": ["lens", "lens", "bend"],
            "wavelengths": [1.55, 1.31, 1.55],
            "core_indices": [2.8],
            "seeds": [0],
            "steps": 1,
        }
    )

    assert [(spec.device, spec.wavelength_um) for spec in specs] == [
        ("lens", 1.55),
        ("lens", 1.31),
        ("bend", 1.55),
        ("bend", 1.31),
    ]


def test_expand_matrix_rejects_more_than_the_browser_limit():
    """An accidental huge matrix must fail before creating any run records."""
    from adamantium.matrix import expand_matrix

    with pytest.raises(ValueError, match="64"):
        expand_matrix(
            {
                "devices": ["bend"],
                "wavelengths": [1.0 + i / 100 for i in range(65)],
                "core_indices": [2.8],
                "seeds": [0],
            }
        )


def test_campaign_snapshot_aggregates_terminal_and_active_states():
    """Aggregate counts must reflect child runs rather than stale counters."""
    from adamantium.matrix import CampaignStore
    from adamantium.specs import DesignSpec

    store = CampaignStore()
    campaign = store.create(
        [DesignSpec(device="bend"), DesignSpec(device="lens")],
        verify=False,
    )
    store.attach(campaign, ["run-a", "run-b"])
    snapshots = {
        "run-a": {
            "id": "run-a",
            "state": "done",
            "phase": "DESIGNED",
            "created_at": "2026-08-14T12:00:00+00:00",
            "updated_at": "2026-08-14T12:00:01.250000+00:00",
            "metrics": {"out": {"dB": -1.2}},
            "residual": 1e-5,
        },
        "run-b": {
            "id": "run-b",
            "state": "running",
            "phase": "ADJOINT DESCENT",
            "progress": 0.5,
        },
    }

    summary = store.snapshot(campaign, snapshots.get)

    assert summary["counts"] == {
        "queued": 0,
        "running": 1,
        "done": 1,
        "error": 0,
        "stopped": 0,
    }
    assert summary["state"] == "running"
    assert summary["results"][0]["primary_dB"] == -1.2
    assert summary["results"][0]["duration_ms"] == 1250.0


def test_campaign_run_ids_are_isolated_from_caller_mutation():
    """Campaign cancellation must not expose its internal child registry."""
    from adamantium.matrix import CampaignStore
    from adamantium.specs import DesignSpec

    store = CampaignStore()
    campaign = store.create([DesignSpec(), DesignSpec(seed=1)])
    store.attach(campaign, ["run-a", "run-b"])

    exposed = store.run_ids(campaign)
    exposed.clear()

    assert store.run_ids(campaign) == ["run-a", "run-b"]


def test_write_matrix_results_creates_machine_readable_json_and_csv(tmp_path):
    """Aggregate evidence must remain useful outside the browser process."""
    import csv
    import json

    from adamantium.matrix import write_matrix_results
    from adamantium.specs import DesignSpec

    specs = (DesignSpec(device="bend", steps=1),)
    rows = [
        {
            "index": 0,
            "spec_id": specs[0].fingerprint,
            "device": "bend",
            "state": "done",
            "primary_dB": -1.25,
            "residual": 2e-5,
            "duration_ms": 812.5,
            "evidence": "runs/bend/evidence.json",
            "error": None,
        }
    ]

    paths = write_matrix_results(
        tmp_path,
        campaign_id="campaign-test",
        specs=specs,
        rows=rows,
        verify=False,
    )

    manifest = json.loads(paths["manifest"].read_text())
    results = json.loads(paths["json"].read_text())
    with paths["csv"].open(newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert manifest["case_count"] == 1
    assert results["results"][0]["primary_dB"] == -1.25
    assert csv_rows[0]["state"] == "done"
    assert csv_rows[0]["primary_dB"] == "-1.25"
    assert csv_rows[0]["duration_ms"] == "812.5"
