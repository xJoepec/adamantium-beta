import pytest


def test_design_spec_round_trips_with_stable_identity():
    from adamantium.specs import DesignSpec

    spec = DesignSpec(device="splitter", wavelength_um=1.55, steps=24, seed=7)
    restored = DesignSpec.from_dict(spec.to_dict())

    assert restored == spec
    assert restored.fingerprint == spec.fingerprint
    assert len(spec.fingerprint) == 12


def test_design_spec_rejects_an_unknown_device_and_invalid_steps():
    from adamantium.specs import DesignSpec

    with pytest.raises(ValueError, match="device"):
        DesignSpec(device="teleporter")
    with pytest.raises(ValueError, match="steps"):
        DesignSpec(steps=0)


def test_verification_wavelengths_are_symmetric_and_include_nominal():
    from adamantium.specs import VerificationSpec

    verify = VerificationSpec(span_um=0.10, points=5)

    assert verify.wavelengths(1.55) == (1.5, 1.525, 1.55, 1.575, 1.6)


def test_fabrication_uses_linear_axial_corners():
    from adamantium.specs import FabricationSpec

    fabrication = FabricationSpec(etch_bias_um=0.02, index_delta=0.03)

    assert fabrication.corners() == (
        {"name": "nominal", "etch_bias_um": 0.0, "index_delta": 0.0},
        {"name": "etch−", "etch_bias_um": -0.02, "index_delta": 0.0},
        {"name": "etch+", "etch_bias_um": 0.02, "index_delta": 0.0},
        {"name": "index−", "etch_bias_um": 0.0, "index_delta": -0.03},
        {"name": "index+", "etch_bias_um": 0.0, "index_delta": 0.03},
    )


def test_shared_builder_enforces_requested_minimum_feature_filter():
    from adamantium.run import build_from_spec
    from adamantium.specs import DesignSpec, FabricationSpec

    spec = DesignSpec(
        device="bend",
        fabrication=FabricationSpec(min_feature_um=0.44),
    )
    device = build_from_spec(spec)

    assert 2 * device.radius * device.grid.dx >= 0.44
