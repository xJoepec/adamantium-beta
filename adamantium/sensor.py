"""LAVA-style error metric and adjoint sensitivity.

Cartesian LAVA flags cells with an on-the-fly error sensor and refines
the octree. We flag Yee cells where the 2nd-order Helmholtz residual
disagrees with a 4th-order interior stencil, plus |∇ε| in the design
region. The adjoint map is dT/dε, the EM analog of LAVA surface
shape sensitivity.
"""

from __future__ import annotations

import numpy as np

from adamantium.fdfd import Grid, apply_A


def apply_A4(ez, eps, grid: Grid, omega=None):
    """4th-order Laplacian in the interior, 2nd-order in a 2-cell halo."""
    w = grid.omega if omega is None else omega
    ez = np.asarray(ez)
    eps = np.asarray(eps, dtype=float)
    dx = grid.dx
    # 4th-order second derivative: (-f+2 + 16 f+1 - 30 f + 16 f-1 - f-2) / (12 h²)
    pad = np.pad(ez, ((2, 2), (2, 2)))
    dxx = (
        -pad[4:, 2:-2]
        + 16 * pad[3:-1, 2:-2]
        - 30 * pad[2:-2, 2:-2]
        + 16 * pad[1:-3, 2:-2]
        - pad[:-4, 2:-2]
    ) / (12 * dx * dx)
    dyy = (
        -pad[2:-2, 4:]
        + 16 * pad[2:-2, 3:-1]
        - 30 * pad[2:-2, 2:-2]
        + 16 * pad[2:-2, 1:-3]
        - pad[2:-2, :-4]
    ) / (12 * dx * dx)
    return dxx + dyy + (w**2) * eps * ez


def truncation_sensor(ez, eps, grid: Grid) -> np.ndarray:
    """|A4 Ez − A2 Ez|. Large where the 2nd-order operator is lying."""
    import jax.numpy as jnp

    a2 = np.asarray(apply_A(jnp.asarray(ez), jnp.asarray(eps), grid))
    a4 = apply_A4(ez, eps, grid)
    s = np.abs(a4 - a2)
    # ignore PML
    p = grid.npml + 2
    s[:p] = 0
    s[-p:] = 0
    s[:, :p] = 0
    s[:, -p:] = 0
    m = float(np.max(s)) or 1.0
    return s / m


def contrast_sensor(eps) -> np.ndarray:
    e = np.asarray(eps, dtype=float)
    gx = np.zeros_like(e)
    gy = np.zeros_like(e)
    gx[1:-1] = 0.5 * (e[2:] - e[:-2])
    gy[:, 1:-1] = 0.5 * (e[:, 2:] - e[:, :-2])
    mag = np.hypot(gx, gy)
    m = float(np.max(mag)) or 1.0
    return mag / m


def error_metric(ez, eps, grid: Grid) -> np.ndarray:
    """Blended sensor. Refine where the operator is inconsistent or ε jumps."""
    t = truncation_sensor(ez, eps, grid)
    c = contrast_sensor(eps)
    return np.clip(0.65 * t + 0.35 * c, 0, 1)


def refine_fraction(sensor, thresh=0.35) -> float:
    return float(np.mean(np.asarray(sensor) > thresh))


def trust_field(truncation, sensitivity) -> np.ndarray:
    """Goal-weighted local error, normalized for inspection and refinement."""
    weighted = np.abs(np.asarray(truncation)) * np.abs(np.asarray(sensitivity))
    peak = float(np.max(weighted)) if weighted.size else 0.0
    return weighted / peak if peak else np.zeros_like(weighted, dtype=float)


def sensitivity_map(device, eps, src=None) -> np.ndarray:
    """dT/dε on the grid. LAVA adjoint surface sensitivity analog."""
    import jax
    import jax.numpy as jnp

    from adamantium.devices import incident_power, read_flux
    from adamantium.fdfd import _solve_jax

    src = device.src if src is None else src
    eps0 = jnp.asarray(np.asarray(eps, dtype=float))
    src_j = jnp.asarray(src)
    port = next(iter(device.out_ports.values()))
    p_inc = incident_power(device)

    def t_of(e):
        ez = _solve_jax(e, src_j, device.grid)
        pout = read_flux(ez, device.grid, port)
        return pout / p_inc

    g = np.asarray(jax.grad(t_of)(eps0))
    a = np.abs(g)
    m = float(np.max(a)) or 1.0
    return a / m
