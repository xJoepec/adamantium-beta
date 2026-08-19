from adamantium import _jaxcfg  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np

from adamantium.fdfd import Grid, residual, solve


def test_point_source_solves():
    g = Grid(nx=24, ny=18, dx=0.07, wavelength=1.55, npml=5)
    eps = jnp.ones((g.nx, g.ny))
    src = jnp.zeros((g.nx, g.ny), dtype=jnp.complex128)
    src = src.at[g.npml + 3, g.ny // 2].set(-1j * g.omega)
    ez = solve(eps, src, g)
    rel = float(residual(ez, src, eps, g))
    assert rel < 3e-5
    mag = np.abs(np.asarray(ez))
    assert mag[g.npml + 3, g.ny // 2] > mag[-g.npml - 2, g.ny // 2]


def test_grad_exists():
    g = Grid(nx=20, ny=16, dx=0.08, wavelength=1.55, npml=4)
    eps = jnp.ones((g.nx, g.ny))
    src = jnp.zeros((g.nx, g.ny), dtype=jnp.complex128)
    src = src.at[g.npml + 3, g.ny // 2].set(-1j * g.omega)

    def loss(e):
        ez = solve(e, src, g)
        return -jnp.abs(ez[g.nx // 2, g.ny // 2]) ** 2

    gval = jax.grad(loss)(eps)
    assert np.isfinite(np.asarray(gval)).all()
