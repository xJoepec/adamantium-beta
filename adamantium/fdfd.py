"""2D TM FDFD. Ceviche-shaped: build a grid, solve Ez, read flux.

    (1/sx) ∂x(sx^{-1} ∂x Ez) + (1/sy) ∂y(sy^{-1} ∂y Ez) + ω² ε Ez = -iω J

e^{-iωt}, c = ε0 = μ0 = 1, ω = 2π/λ. CFS-PML. Outer walls PEC.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from adamantium import _jaxcfg  # noqa: F401

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab
import numpy as np

Array = jnp.ndarray


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    dx: float
    wavelength: float
    npml: int
    pml_m: int = 3
    pml_r0: float = 1e-12
    kappa_max: float = 2.0
    alpha_over_omega: float = 0.15

    @property
    def dy(self) -> float:
        return self.dx

    @property
    def omega(self) -> float:
        return 2.0 * np.pi / self.wavelength

    @property
    def lx(self) -> float:
        return self.nx * self.dx

    @property
    def ly(self) -> float:
        return self.ny * self.dx


def _stretch(coord, length, delta, omega, m, r0, kappa_max, alpha):
    coord = jnp.asarray(coord, dtype=jnp.float64)
    if delta <= 0:
        return jnp.ones_like(coord, dtype=jnp.complex128)
    sigma_max = -(m + 1.0) * jnp.log(r0) / (2.0 * delta)
    u = (jnp.clip(delta - coord, 0, delta) + jnp.clip(coord - (length - delta), 0, delta)) / delta
    return (1.0 + (kappa_max - 1.0) * u**m) + (sigma_max * u**m) / (alpha - 1j * omega)


def _pml(grid: Grid, omega):
    xs = (np.arange(grid.nx) + 0.5) * grid.dx
    ys = (np.arange(grid.ny) + 0.5) * grid.dx
    xf = np.arange(grid.nx + 1) * grid.dx
    yf = np.arange(grid.ny + 1) * grid.dx
    kw = dict(
        omega=omega,
        m=grid.pml_m,
        r0=grid.pml_r0,
        kappa_max=grid.kappa_max,
        alpha=grid.alpha_over_omega * omega,
    )
    dx = grid.dx
    sx_e = _stretch(xs, grid.lx, grid.npml * dx, **kw)[:, None]
    sy_e = _stretch(ys, grid.ly, grid.npml * dx, **kw)[None, :]
    sx_h = _stretch(xf, grid.lx, grid.npml * dx, **kw)[:, None]
    sy_h = _stretch(yf, grid.ly, grid.npml * dx, **kw)[None, :]
    ones = jnp.ones((grid.nx, grid.ny), dtype=jnp.complex128)
    return (
        sx_e * ones,
        sy_e * ones,
        sx_h * jnp.ones((grid.nx + 1, grid.ny), dtype=jnp.complex128),
        sy_h * jnp.ones((grid.nx, grid.ny + 1), dtype=jnp.complex128),
    )


def apply_A(ez, eps, grid: Grid, omega=None):
    w = grid.omega if omega is None else omega
    sx_e, sy_e, sx_h, sy_h = _pml(grid, w)
    dx = grid.dx
    fx = (jnp.pad(ez, ((1, 1), (0, 0)))[1:] - jnp.pad(ez, ((1, 1), (0, 0)))[:-1]) / (dx * sx_h)
    fy = (jnp.pad(ez, ((0, 0), (1, 1)))[:, 1:] - jnp.pad(ez, ((0, 0), (1, 1)))[:, :-1]) / (dx * sy_h)
    return (fx[1:] - fx[:-1]) / (dx * sx_e) + (fy[:, 1:] - fy[:, :-1]) / (dx * sy_e) + (w**2) * eps * ez


def _diag(eps, grid: Grid, omega):
    sx_e, sy_e, sx_h, sy_h = _pml(grid, omega)
    dx2 = grid.dx * grid.dx
    return (
        -(1.0 / sx_h[1:] + 1.0 / sx_h[:-1]) / (dx2 * sx_e)
        - (1.0 / sy_h[:, 1:] + 1.0 / sy_h[:, :-1]) / (dx2 * sy_e)
        + (omega**2) * eps
    )


@partial(jax.jit, static_argnames=("grid",))
def _solve_jax(eps, src, grid: Grid, omega=None, tol=1e-6, maxiter=2000):
    """Solve A(ε) Ez = src. src is already -iωJ. Differentiable."""
    w = grid.omega if omega is None else omega
    d = _diag(eps, grid, w)

    def a_op(v):
        return apply_A(v.reshape(eps.shape), eps, grid, w).reshape(-1)

    ez, _ = bicgstab(a_op, src.reshape(-1), M=lambda v: v / d.reshape(-1), tol=tol, atol=0.0, maxiter=maxiter)
    return ez.reshape(eps.shape)


def _is_jax_tracer(x) -> bool:
    try:
        from jax.core import Tracer

        return isinstance(x, Tracer)
    except Exception:
        return False


def solve(eps, src, grid: Grid, omega=None, tol=1e-6, maxiter=2000):
    """Solve on MLX/Metal when available. JAX tracers stay on the JAX path."""
    from adamantium.backend import using_mlx

    if using_mlx() and not _is_jax_tracer(eps):
        from adamantium.mlx_fdfd import solve as _solve_mlx

        return _solve_mlx(eps, src, grid, omega=omega)
    return _solve_jax(eps, src, grid, omega=omega, tol=tol, maxiter=maxiter)


def residual(ez, src, eps, grid: Grid, omega=None):
    from adamantium.backend import using_mlx

    if using_mlx():
        from adamantium.mlx_fdfd import residual as _res

        return _res(ez, src, eps, grid, omega=omega)
    w = grid.omega if omega is None else omega
    return jnp.linalg.norm(apply_A(ez, eps, grid, w) - src) / jnp.linalg.norm(src)


def flux_x(ez, i, omega, dx, sl=slice(None)):
    """Σ Im(Ez* ∂x Ez) / ω across column i. +x-going power is positive."""
    dez = (ez[i, sl] - ez[i - 1, sl]) / dx
    avg = 0.5 * (ez[i, sl] + ez[i - 1, sl])
    return jnp.sum(jnp.imag(jnp.conj(avg) * dez)) / omega


def flux_y(ez, j, omega, dx, sl=slice(None)):
    dez = (ez[sl, j] - ez[sl, j - 1]) / dx
    avg = 0.5 * (ez[sl, j] + ez[sl, j - 1])
    return jnp.sum(jnp.imag(jnp.conj(avg) * dez)) / omega


def db(ratio):
    return 10.0 * jnp.log10(jnp.maximum(ratio, 1e-16))
