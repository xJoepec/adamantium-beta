import json
import numpy as np


def test_campaign_writes_adamantium_monitor_restart_and_manifest(tmp_path):
    from adamantium.campaign import Campaign
    from adamantium.specs import DesignSpec

    campaign = Campaign(tmp_path)
    spec = DesignSpec(device="bend", steps=3)
    manifest_path = campaign.write_manifest(spec)
    restart_path = campaign.save_restart(3, np.array([0.2, 0.8]), "bend")

    manifest = json.loads(manifest_path.read_text())
    assert campaign.iter_path.name == "adamantium.data.iter"
    assert restart_path.name == "adamantium_restart.000003.npz"
    assert campaign.load_restart()["step"] == 3
    assert manifest["product"] == "Adamantium"
    assert manifest["version"].endswith("b1")
    assert manifest["spec_id"] == spec.fingerprint
    assert manifest["spec"]["device"] == "bend"


def test_campaign_monitor_preserves_each_observed_solver_variable(tmp_path):
    """Persisted history must not replace every step with final-run metrics."""
    from adamantium.campaign import Campaign

    campaign = Campaign(tmp_path)
    campaign.append_monitor_row(
        {
            "step": 2,
            "loss": -0.25,
            "residual": 8e-5,
            "ms": 12.5,
            "primary_dB": -2.1,
            "Pin": 1.03,
        }
    )

    assert campaign.read_iter() == [
        {
            "step": 2,
            "loss": -0.25,
            "residual": 8e-5,
            "ms": 12.5,
            "T_dB": -2.1,
            "Pin": 1.03,
            "backend": __import__("adamantium.backend", fromlist=["info"]).info()["name"],
        }
    ]


def test_verification_evidence_keeps_dense_trust_field_out_of_json(tmp_path):
    from adamantium.run import write_verification

    report = {
        "summary": {"confidence": "verified", "cases": 1},
        "cases": [{"name": "nominal", "dB": -1.0, "residual": 1e-5}],
        "trust": np.ones((3, 4)),
    }
    path, evidence = write_verification(tmp_path, report)

    persisted = json.loads(path.read_text())
    assert persisted["trust_file"] == "trust.npy"
    assert "trust" not in persisted
    assert np.load(tmp_path / "trust.npy").shape == (3, 4)
    assert evidence == persisted


def test_design_evidence_materializes_portable_fields_and_summary(tmp_path):
    """CLI and browser runs must publish the same portable evidence contract."""
    from adamantium.run import write_design_evidence
    from adamantium.specs import DesignSpec

    spec = DesignSpec(device="bend", steps=2)
    result = {
        "eps_fab": np.arange(6, dtype=float).reshape(2, 3),
        "ez_fab": np.ones((2, 3), dtype=complex) * (1 + 2j),
        "binary": np.array([[0, 1, 0], [1, 1, 0]], dtype=float),
        "baseline": {"out": {"dB": -5.0}},
        "metrics": {"out": {"dB": -2.0}},
        "metrics_fab": {"out": {"dB": -2.5}},
        "residual_fab": 8e-5,
        "hist": [0.4, 0.2],
    }
    artifacts = {"root": str(tmp_path), "vtk": "volume/adamantium.vol.vtk"}

    path, evidence = write_design_evidence(
        tmp_path,
        spec,
        result,
        artifacts,
        verification={"summary": {"confidence": "verified"}},
    )

    assert path == tmp_path / "evidence.json"
    assert np.load(tmp_path / "eps.npy").shape == (2, 3)
    assert np.load(tmp_path / "field.npy").dtype.kind == "c"
    np.testing.assert_array_equal(np.load(tmp_path / "mask.npy"), result["binary"])
    assert json.loads(path.read_text()) == evidence
    assert evidence["product"] == "Adamantium"
    assert evidence["stage"] == "beta"
    assert evidence["spec_id"] == spec.fingerprint
    assert evidence["fabricated"]["out"]["dB"] == -2.5
    assert evidence["verification"]["summary"]["confidence"] == "verified"
