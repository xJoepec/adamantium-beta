"""Devices you would actually tape out a 2D mock of.

Each builder returns a Device: fixed ε (waveguides), a design mask,
a source, and port flux readers. Objectives are S-parameters in the
Piggott / Ceviche sense: transmitted power through a port, in dB
against the incident flux.
"""

from __future__ import annotations

from dataclasses import dataclass

from adamantium import _jaxcfg  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np

from adamantium.fdfd import Grid, db, flux_x, flux_y, residual, solve
from adamantium.opt import eta_shift, permittivity, snap

Array = jnp.ndarray


@dataclass
class Device:
    name: str
    grid: Grid
    mask: np.ndarray
    ij: np.ndarray
    fixed: np.ndarray
    src: np.ndarray
    lo: float
    hi: float
    radius: float
    in_port: tuple  # ("x"|"y", index, sign, i0, i1)
    out_ports: dict  # name -> ("x"|"y", index, sign, i0, i1)
    notes: str = ""
    ref_fixed: np.ndarray | None = None  # source structure alone; sets P_inc
    etch_bias_um: float = 0.02
    band_um: float = 0.10  # spectral span the design must hold

    @property
    def n_design(self) -> int:
        return int(self.mask.sum())

    @property
    def eta_delta(self) -> float:
        return eta_shift(self.etch_bias_um, self.grid.dx, self.radius)


_PINC_CACHE: dict[tuple, float] = {}


def incident_power(device: Device) -> float:
    """Incident flux at the input port, from one reference solve.

    The reference is the launch structure with nothing downstream, so
    the input-port flux has no reflected component. Transmission is
    always P_port / P_inc; the same-solve input flux only sets R.
    """
    key = (
        device.name,
        device.grid.nx,
        device.grid.ny,
        round(device.grid.dx, 12),
        round(device.grid.wavelength, 12),
        device.grid.npml,
        round(device.hi, 9),
    )
    if key not in _PINC_CACHE:
        ref = device.fixed if device.ref_fixed is None else device.ref_fixed
        ez = solve(jnp.asarray(np.asarray(ref, dtype=float)), jnp.asarray(device.src), device.grid)
        _PINC_CACHE[key] = float(read_flux(ez, device.grid, device.in_port))
    return _PINC_CACHE[key]


def _wg_x(eps, y0, y1, x0, x1, val):
    eps[x0:x1, y0:y1] = val


def _wg_y(eps, x0, x1, y0, y1, val):
    eps[x0:x1, y0:y1] = val


def _mode_src(grid: Grid, eps, i_src, omega):
    """Fundamental slab mode on a column, launched as -iωJ."""
    col = np.asarray(eps[i_src], dtype=np.float64)
    n = len(col)
    a = np.zeros((n, n), dtype=np.complex128)
    dy = grid.dx
    for j in range(n):
        a[j, j] = -2.0 / (dy * dy) + omega**2 * col[j]
        if j + 1 < n:
            a[j, j + 1] = 1.0 / (dy * dy)
        if j - 1 >= 0:
            a[j, j - 1] = 1.0 / (dy * dy)
    vals, vecs = np.linalg.eig(a)
    k = int(np.argmax(np.real(vals)))
    psi = np.real(vecs[:, k])
    if psi[int(np.argmax(np.abs(psi)))] < 0:
        psi = -psi
    psi = psi / np.linalg.norm(psi)
    j = np.zeros((grid.nx, grid.ny), dtype=np.complex128)
    j[i_src, :] = psi
    return -1j * omega * j


def read_flux(ez, grid: Grid, port, omega=None):
    axis, idx, sign, a, b = port
    w = grid.omega if omega is None else omega
    sl = slice(int(a), int(b))
    if axis == "x":
        return sign * flux_x(ez, idx, w, grid.dx, sl)
    return sign * flux_y(ez, idx, w, grid.dx, sl)


def metrics(device: Device, ez, pin=None):
    """Port readings against the incident flux of the reference solve.

    T = P_port / P_inc. Pin is the net same-solve input flux
    (incident minus reflected), so R = 1 − Pin / P_inc.
    """
    p_inc = incident_power(device)
    p_in = float(read_flux(ez, device.grid, device.in_port)) if pin is None else float(pin)
    out = {}
    for name, port in device.out_ports.items():
        p = float(read_flux(ez, device.grid, port))
        t = p / p_inc if p_inc > 0 else 0.0
        out[name] = {"P": p, "T": t, "dB": float(db(jnp.asarray(max(t, 1e-16))))}
    out["Pin"] = p_in
    out["Pinc"] = p_inc
    out["R"] = float(max(0.0, 1.0 - p_in / p_inc)) if p_inc > 0 else 0.0
    return out


def bend(n=64, dx=0.055, wavelength=1.55, npml=8, n_core=2.8, w_um=0.40):
    """Compact 90° waveguide bend. Output is downward."""
    grid = Grid(nx=n, ny=n, dx=dx, wavelength=wavelength, npml=npml)
    lo, hi = 1.0, n_core**2
    w = max(int(round(w_um / dx)), 3)
    mid = n // 2
    y0, y1 = mid - w // 2, mid - w // 2 + w
    x0, x1 = mid - w // 2, mid - w // 2 + w
    fixed = np.full((n, n), lo)
    # input from left into the corner
    _wg_x(fixed, y0, y1, 0, mid + w // 2, hi)
    # output down from the corner
    _wg_y(fixed, x0, x1, 0, mid + w // 2, hi)

    pad = npml + 2
    d0, d1 = mid - 10, mid + 10
    mask = np.zeros((n, n), dtype=bool)
    mask[max(d0, pad) : min(d1, n - pad), max(d0, pad) : min(d1, n - pad)] = True
    # keep waveguides outside the pad of the design box as fixed
    src = _mode_src(grid, fixed, npml + 3, grid.omega)
    ref_fixed = np.full((n, n), lo)
    _wg_x(ref_fixed, y0, y1, 0, n, hi)
    pad_w = 3
    return Device(
        name="bend",
        grid=grid,
        mask=mask,
        ij=np.argwhere(mask),
        fixed=fixed,
        src=src,
        lo=lo,
        hi=hi,
        radius=2.2,
        in_port=("x", npml + 6, +1, y0 - pad_w, y1 + pad_w),
        out_ports={"out": ("y", npml + 6, -1, x0 - pad_w, x1 + pad_w)},
        notes="90° waveguide bend. T is P_out over the incident flux.",
        ref_fixed=ref_fixed,
    )


def splitter(n=68, dx=0.055, wavelength=1.55, npml=8, n_core=2.8, w_um=0.40):
    """1×2 splitter. Two outputs, target −3 dB each."""
    grid = Grid(nx=n, ny=n, dx=dx, wavelength=wavelength, npml=npml)
    lo, hi = 1.0, n_core**2
    w = max(int(round(w_um / dx)), 3)
    mid = n // 2
    y_in0, y_in1 = mid - w // 2, mid - w // 2 + w
    y_up0 = int(0.68 * n) - w // 2
    y_dn0 = int(0.32 * n) - w // 2
    x_split = int(0.55 * n)
    fixed = np.full((n, n), lo)
    _wg_x(fixed, y_in0, y_in1, 0, x_split, hi)
    _wg_x(fixed, y_up0, y_up0 + w, x_split, n, hi)
    _wg_x(fixed, y_dn0, y_dn0 + w, x_split, n, hi)
    pad = npml + 2
    mask = np.zeros((n, n), dtype=bool)
    mask[int(0.38 * n) : int(0.62 * n), pad : n - pad] = True
    src = _mode_src(grid, fixed, npml + 3, grid.omega)
    ref_fixed = np.full((n, n), lo)
    _wg_x(ref_fixed, y_in0, y_in1, 0, n, hi)
    pad_w = 3
    return Device(
        name="splitter",
        grid=grid,
        mask=mask,
        ij=np.argwhere(mask),
        fixed=fixed,
        src=src,
        lo=lo,
        hi=hi,
        radius=2.2,
        in_port=("x", npml + 6, +1, y_in0 - pad_w, y_in1 + pad_w),
        out_ports={
            "up": ("x", n - npml - 6, +1, y_up0 - pad_w, y_up0 + w + pad_w),
            "down": ("x", n - npml - 6, +1, y_dn0 - pad_w, y_dn0 + w + pad_w),
        },
        notes="1×2 splitter. Ideal is −3 dB in each arm.",
        ref_fixed=ref_fixed,
    )


def wdm(n=72, dx=0.055, wavelengths=(1.31, 1.55), npml=8, n_core=2.6, w_um=0.40):
    """Two-λ router. Same geometry as splitter; two Helmholtz problems."""
    # geometry from splitter; caller runs two wavelengths
    d = splitter(n=n, dx=dx, wavelength=wavelengths[1], npml=npml, n_core=n_core, w_um=w_um)
    d.name = "wdm"
    d.notes = f"Route {wavelengths[0]} up and {wavelengths[1]} down."
    return d


def lens(n=64, dx=0.055, wavelength=1.55, npml=8, n_core=2.2, n_hi=None):
    n_hi = n_core if n_hi is None else n_hi
    grid = Grid(nx=n, ny=int(n * 0.65), dx=dx, wavelength=wavelength, npml=npml)
    lo, hi = 1.0, n_hi**2
    fixed = np.full((grid.nx, grid.ny), lo)
    pad = npml + 1
    mask = np.zeros((grid.nx, grid.ny), dtype=bool)
    mask[int(0.28 * grid.nx) : int(0.56 * grid.nx), pad : grid.ny - pad] = True
    y = np.arange(grid.ny)
    env = np.exp(-((y - grid.ny / 2) ** 2) / (2 * (0.18 * grid.ny) ** 2))
    src = np.zeros((grid.nx, grid.ny), dtype=np.complex128)
    src[npml + 3, :] = env
    src *= -1j * grid.omega
    return Device(
        name="lens",
        grid=grid,
        mask=mask,
        ij=np.argwhere(mask),
        fixed=fixed,
        src=src,
        lo=lo,
        hi=hi,
        radius=2.2,
        in_port=("x", npml + 5, +1, npml, grid.ny - npml),
        out_ports={"focus": ("x", int(0.72 * grid.nx), +1, npml, grid.ny - npml)},
        notes="Focusing slab. T is flux through a plane past the lens.",
        ref_fixed=np.full((grid.nx, grid.ny), lo),
    )


def cloak(n=72, dx=0.05, wavelength=1.55, npml=10, n_core=2.6, n_hi=None):
    n_hi = n_core if n_hi is None else n_hi
    grid = Grid(nx=n, ny=int(n * 0.72), dx=dx, wavelength=wavelength, npml=npml)
    lo, hi = 1.0, n_hi**2
    xs = (np.arange(grid.nx) + 0.5) * dx
    ys = (np.arange(grid.ny) + 0.5) * dx
    cx, cy = 0.46 * grid.lx, 0.50 * grid.ly
    r_obs, r_in, r_out = 0.26, 0.30, 0.88
    rr = (xs[:, None] - cx) ** 2 + (ys[None, :] - cy) ** 2
    pec = rr <= r_obs**2
    mask = (rr <= r_out**2) & (rr >= r_in**2)
    mask[: npml + 1] = False
    mask[-npml - 1 :] = False
    mask[:, : npml + 1] = False
    mask[:, -npml - 1 :] = False
    fixed = np.full((grid.nx, grid.ny), lo)
    fixed[pec] = 16.0
    y = np.arange(grid.ny)
    env = np.exp(-((y - grid.ny / 2) ** 2) / (2 * (0.16 * grid.ny) ** 2))
    src = np.zeros((grid.nx, grid.ny), dtype=np.complex128)
    src[npml + 3, :] = env
    src *= -1j * grid.omega
    return Device(
        name="cloak",
        grid=grid,
        mask=mask,
        ij=np.argwhere(mask),
        fixed=fixed,
        src=src,
        lo=lo,
        hi=hi,
        radius=2.2,
        in_port=("x", npml + 5, +1, npml, grid.ny - npml),
        out_ports={"down": ("x", int(0.80 * grid.nx), +1, npml, grid.ny - npml)},
        notes="Dielectric shell around a high-ε core. T is downstream flux / incident.",
        ref_fixed=np.full((grid.nx, grid.ny), lo),
    )


BUILDERS = {
    "bend": bend,
    "splitter": splitter,
    "wdm": wdm,
    "lens": lens,
    "cloak": cloak,
}


def init_rho(device: Device, kind="half", seed=0):
    rng = np.random.default_rng(seed)
    n = device.n_design
    if kind == "full":
        rho = np.ones(n)
    elif kind == "empty":
        rho = np.zeros(n)
    else:
        rho = np.full(n, 0.55)
    return np.clip(rho + 0.03 * rng.standard_normal(n), 0, 1)


def solve_device(device: Device, rho, beta=12.0):
    eps = permittivity(
        jnp.asarray(rho),
        jnp.asarray(device.mask),
        jnp.asarray(device.ij),
        device.radius,
        beta,
        device.lo,
        device.hi,
        jnp.asarray(device.fixed),
    )
    ez = solve(eps, jnp.asarray(device.src), device.grid)
    rel = float(residual(ez, jnp.asarray(device.src), eps, device.grid))
    return np.asarray(eps), np.asarray(ez), metrics(device, ez), rel


def design_etas(device: Device) -> tuple[float, ...]:
    """Projection thresholds for the dilated / nominal / eroded fields."""
    d = device.eta_delta
    if d <= 0:
        return (0.5,)
    return (0.5 - d, 0.5, 0.5 + d)


def design_wavelengths(device: Device) -> tuple[float, ...]:
    """Nominal plus band edges. WDM routes per-λ, so it keeps one."""
    lam0 = device.grid.wavelength
    if device.name == "wdm" or device.band_um <= 0:
        return (lam0,)
    h = device.band_um / 2.0
    return (lam0 - h, lam0, lam0 + h)


def _spectral_device(device: Device, wavelength: float) -> Device:
    import math

    d = BUILDERS[device.name](
        n=device.grid.nx,
        dx=device.grid.dx,
        wavelength=wavelength,
        npml=device.grid.npml,
        n_core=math.sqrt(device.hi),
    )
    d.radius = device.radius
    d.etch_bias_um = device.etch_bias_um
    return d


def design_cases(device: Device) -> list[dict]:
    """Every fabrication × spectral corner the optimizer must hold.

    Each case carries its own ω, launch current, and incident flux.
    """
    cases = []
    for lam in design_wavelengths(device):
        cd = device if lam == device.grid.wavelength else _spectral_device(device, lam)
        p_inc = incident_power(cd)
        for eta in design_etas(device):
            cases.append(
                {"omega": cd.grid.omega, "src": cd.src, "p_inc": p_inc, "eta": eta}
            )
    return cases


def _case_losses(device: Device, cases, rho, beta, per_field):
    """Evaluate per_field(ez, case) at every design case; return the list."""
    losses = []
    for case in cases:
        eps = permittivity(
            rho,
            jnp.asarray(device.mask),
            jnp.asarray(device.ij),
            device.radius,
            beta,
            device.lo,
            device.hi,
            jnp.asarray(device.fixed),
            eta=case["eta"],
        )
        ez = solve(eps, jnp.asarray(case["src"]), device.grid, omega=case["omega"])
        losses.append(per_field(ez, case))
    return losses


def soft_worst(losses, k=16.0):
    """Softmax-weighted worst case; every corner keeps a gradient."""
    stack = jnp.stack(losses)
    w = jax.nn.softmax(k * stack)
    return jnp.sum(w * stack)


def loss_transmission(device: Device):
    """Minimize the worst-corner −Σ P_port / P_inc."""
    cases = design_cases(device)

    def per_field(ez, case):
        acc = 0.0
        for port in device.out_ports.values():
            acc = acc + read_flux(ez, device.grid, port, omega=case["omega"])
        return -acc / case["p_inc"]

    def loss(rho, beta):
        worst = soft_worst(_case_losses(device, cases, rho, beta, per_field))
        from adamantium.opt import embed, filter_density, project

        rho_p = project(filter_density(embed(rho, jnp.asarray(device.mask), jnp.asarray(device.ij)), device.radius), beta)
        gray = jnp.mean(rho_p * (1 - rho_p) * jnp.asarray(device.mask))
        return worst + 0.02 * gray

    return loss


def loss_splitter(device: Device):
    """Minimize the worst-corner imbalance and leakage against P_inc."""
    cases = design_cases(device)

    def per_field(ez, case):
        ts = [
            read_flux(ez, device.grid, p, omega=case["omega"]) / case["p_inc"]
            for p in device.out_ports.values()
        ]
        return sum((t - 0.5) ** 2 for t in ts) + 0.15 * (1.0 - sum(ts)) ** 2

    def loss(rho, beta):
        return soft_worst(_case_losses(device, cases, rho, beta, per_field))

    return loss


def fabricate(device: Device, rho, beta=16.0):
    binary, eps = snap(
        rho,
        device.mask,
        device.ij,
        device.radius,
        beta,
        device.lo,
        device.hi,
        device.fixed,
    )
    ez = np.asarray(solve(jnp.asarray(eps), jnp.asarray(device.src), device.grid))
    rel = float(residual(jnp.asarray(ez), jnp.asarray(device.src), jnp.asarray(eps), device.grid))
    return binary, eps, ez, metrics(device, ez), rel
