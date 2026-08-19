"""Closed-form anchors for the measurement and robustness layers.

Each test checks an identity that holds exactly in the continuum, with
tolerances set by grid truncation, not by tuning to the current output.
"""

from adamantium import _jaxcfg  # noqa: F401

import jax.numpy as jnp
import numpy as np

from adamantium.devices import bend, design_cases, design_etas, incident_power, metrics
from adamantium.fdfd import solve
from adamantium.opt import cone, eta_shift, filter_density, project


def test_straight_guide_conserves_flux():
    """Poynting flux through a lossless straight guide is constant in x."""
    d = bend(n=48, dx=0.06, npml=6)
    ez = np.asarray(solve(jnp.asarray(d.ref_fixed), jnp.asarray(d.src), d.grid))
    from adamantium.fdfd import flux_x

    w = d.grid.omega
    near = float(flux_x(jnp.asarray(ez), d.grid.npml + 6, w, d.grid.dx))
    far = float(flux_x(jnp.asarray(ez), d.grid.nx - d.grid.npml - 6, w, d.grid.dx))
    assert near > 0
    assert abs(far / near - 1.0) < 0.05


def test_straight_guide_has_unit_transmission_and_no_reflection():
    """A device whose ε equals its own reference must read T≈1, R≈0."""
    d = bend(n=48, dx=0.06, npml=6)
    d.fixed = d.ref_fixed.copy()
    # move the output port onto the through path
    d.out_ports = {"thru": ("x", d.grid.nx - d.grid.npml - 6, +1, 0, d.grid.ny)}
    ez = np.asarray(solve(jnp.asarray(d.fixed), jnp.asarray(d.src), d.grid))
    m = metrics(d, ez)
    assert abs(m["thru"]["T"] - 1.0) < 0.05
    assert m["R"] < 0.05


def test_projection_fields_are_nested():
    """Eroded ⊆ nominal ⊆ dilated, exactly, from tanh monotonicity."""
    rng = np.random.default_rng(3)
    rho = jnp.asarray(rng.random((24, 24)))
    filt = filter_density(rho, 2.2)
    dilated = np.asarray(project(filt, beta=16.0, eta=0.35))
    nominal = np.asarray(project(filt, beta=16.0, eta=0.5))
    eroded = np.asarray(project(filt, beta=16.0, eta=0.65))
    assert np.all(eroded <= nominal + 1e-12)
    assert np.all(nominal <= dilated + 1e-12)


def test_eta_shift_matches_verifier_morphology():
    """The threshold shift must model ceil(bias/dx) cells, never less."""
    # bias below one cell still erodes one full cell in verify.apply_etch_bias
    assert eta_shift(0.02, dx=0.055, radius=2.2) == eta_shift(0.055, dx=0.055, radius=2.2)
    assert eta_shift(0.0, dx=0.055, radius=2.2) == 0.0
    # two-cell bias shifts twice as far, up to the clip
    one = eta_shift(0.055, dx=0.055, radius=4.0)
    two = eta_shift(0.110, dx=0.055, radius=4.0)
    assert abs(two - 2.0 * one) < 1e-12


def test_design_cases_cover_band_and_corners():
    d = bend(n=40, dx=0.07, npml=5)
    cases = design_cases(d)
    lams = sorted({round(2 * np.pi / c["omega"], 6) for c in cases})
    assert len(lams) == 3
    assert abs(lams[0] - (1.55 - d.band_um / 2)) < 1e-9
    assert abs(lams[-1] - (1.55 + d.band_um / 2)) < 1e-9
    assert len(design_etas(d)) == 3
    assert all(c["p_inc"] > 0 for c in cases)


def test_incident_power_is_positive_and_cached():
    d = bend(n=40, dx=0.07, npml=5)
    first = incident_power(d)
    second = incident_power(d)
    assert first > 0
    assert first == second


def test_baseline_is_cached_and_safe_to_mutate():
    from adamantium.run import baseline

    d = bend(n=40, dx=0.07, npml=5)
    first = baseline(d)
    first[2]["Pin"] = -1.0
    second = baseline(d)
    assert second[2]["Pin"] != -1.0
    assert np.array_equal(first[0], second[0])


def test_filter_kernel_is_a_partition():
    k = np.asarray(cone(2.2))
    assert abs(k.sum() - 1.0) < 1e-12
    assert np.all(k >= 0)
