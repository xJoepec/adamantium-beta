import numpy as np
import pytest


def test_trust_field_weights_numerical_error_by_objective_sensitivity():
    from adamantium.sensor import trust_field

    truncation = np.array([[1.0, 0.5], [0.25, 0.0]])
    sensitivity = np.array([[0.0, 1.0], [0.5, 1.0]])

    trust = trust_field(truncation, sensitivity)

    assert np.allclose(trust, [[0.0, 1.0], [0.25, 0.0]])


def test_positive_etch_bias_expands_material_inside_design_region():
    from adamantium.verify import apply_etch_bias

    binary = np.zeros((5, 5), dtype=float)
    binary[2, 2] = 1.0
    mask = np.ones_like(binary, dtype=bool)

    expanded = apply_etch_bias(binary, mask, bias_um=0.1, dx=0.1)
    eroded = apply_etch_bias(expanded, mask, bias_um=-0.1, dx=0.1)

    assert int(expanded.sum()) == 5
    assert eroded[2, 2] == 1.0
    assert int(eroded.sum()) == 1


def test_verification_summary_reports_worst_case_and_confidence():
    from adamantium.verify import summarize_cases

    cases = [
        {"name": "nominal", "dB": -0.4, "residual": 4e-5},
        {"name": "etch−", "dB": -1.2, "residual": 8e-5},
        {"name": "index+", "dB": -0.8, "residual": 3e-4},
    ]

    summary = summarize_cases(cases, residual_limit=2e-4)

    assert summary["worst_case"] == "etch−"
    assert summary["worst_dB"] == -1.2
    assert summary["max_residual"] == 3e-4
    assert summary["confidence"] == "review"


def test_verify_design_runs_a_nominal_physics_case():
    from adamantium.devices import bend
    from adamantium.specs import FabricationSpec, VerificationSpec
    from adamantium.verify import verify_design

    device = bend(n=32, dx=0.08, npml=4)
    binary = np.zeros(device.mask.shape, dtype=float)
    report = verify_design(
        device,
        binary,
        fabrication=FabricationSpec(etch_bias_um=0.0, index_delta=0.0),
        verification=VerificationSpec(points=1, crosscheck_jax=False),
        include_trust=False,
    )

    assert len(report["cases"]) == 1
    assert report["cases"][0]["name"] == "nominal @ 1.550 µm"
    assert np.isfinite(report["cases"][0]["dB"])
    assert report["summary"]["cases"] == 1


def test_verification_case_solver_reuses_continuation_seed(monkeypatch):
    # exercises the Metal continuation path; mlx only installs on Apple silicon
    pytest.importorskip("mlx.core")

    from adamantium.devices import bend
    from adamantium import backend
    import adamantium.mlx_fdfd as mlx_fdfd
    from adamantium.verify import _solve_case

    device = bend(n=20, dx=0.1, npml=3)
    seed = np.ones_like(device.src)
    seen = {}

    monkeypatch.setattr(backend, "using_mlx", lambda: True)

    def fake_solve(eps, src, grid, x0=None):
        seen["x0"] = x0
        return np.zeros_like(src)

    monkeypatch.setattr(mlx_fdfd, "solve", fake_solve)
    _solve_case(device.fixed, device, seed)

    assert seen["x0"] is seed
