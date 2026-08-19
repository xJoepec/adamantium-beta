from adamantium import _jaxcfg  # noqa: F401

import numpy as np

from adamantium.devices import bend, fabricate, init_rho, solve_device
from adamantium.opt import cone, project


def test_filter_kernel():
    k = np.asarray(cone(2.0))
    assert abs(k.sum() - 1.0) < 1e-12


def test_project_ends():
    p = np.asarray(project(np.array([0.0, 1.0]), beta=30.0))
    assert p[0] < 0.05 and p[1] > 0.95


def test_bend_as_drawn_solves():
    d = bend(n=48, dx=0.06, npml=6)
    rho = init_rho(d, "full")
    eps, ez, met, rel = solve_device(d, rho, beta=20.0)
    assert rel < 1e-2
    assert "out" in met
    assert np.isfinite(met["out"]["dB"])


def test_fabricate_is_binary_in_design():
    d = bend(n=40, dx=0.07, npml=5)
    rho = init_rho(d, "half", seed=1)
    binary, eps, ez, met, rel = fabricate(d, rho)
    vals = set(np.unique(np.round(binary[d.mask], 5)))
    assert vals <= {0.0, 1.0}
