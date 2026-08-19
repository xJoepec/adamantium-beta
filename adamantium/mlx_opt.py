"""Design loop on Metal: filter, project, Adam, flux objective."""

from __future__ import annotations

import time

import numpy as np
import mlx.core as mx

from adamantium.devices import Device
from adamantium.mlx_fdfd import C64, F32, to_mx, to_np

CACHE = {}


def cone(radius):
    r = max(int(np.ceil(radius)), 0)
    if r == 0:
        return mx.ones((1, 1), dtype=F32)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    k = np.clip(1.0 - np.sqrt(xx * xx + yy * yy) / max(radius, 1e-6), 0, 1)
    k = k / k.sum()
    return mx.array(k, dtype=F32)


def filter_density(rho, kernel):
    kh, kw = int(kernel.shape[0]), int(kernel.shape[1])
    ph, pw = kh // 2, kw // 2
    x = mx.pad(rho, ((ph, ph), (pw, pw)), mode="edge")[None, :, :, None]
    w = kernel[None, :, :, None]
    return mx.conv2d(x, w, padding=0)[0, :, :, 0]


def project(rho, beta, eta=0.5):
    b = mx.array(float(beta), dtype=F32)
    e = mx.array(float(eta), dtype=F32)
    num = mx.tanh(b * e) + mx.tanh(b * (rho - e))
    den = mx.tanh(b * e) + mx.tanh(b * (1.0 - e))
    return num / den


def embed(rho, mask, ij):
    out = mx.zeros(mask.shape, dtype=F32)
    return out.at[ij[:, 0], ij[:, 1]].add(rho)


def permittivity(rho, mask, ij, kernel, beta, lo, hi, fixed, eta=0.5):
    rho_p = project(filter_density(embed(rho, mask, ij), kernel), beta, eta)
    return mx.where(mask, lo + rho_p * (hi - lo), fixed)


def make_loss(device: Device):
    mask = to_mx(device.mask.astype(np.float32), F32)
    mask_b = mask > 0.5
    ij = mx.array(device.ij)
    fixed = to_mx(device.fixed, F32)
    src = to_mx(device.src, C64)
    kernel = cone(device.radius)
    lo, hi = float(device.lo), float(device.hi)
    grid = device.grid
    ports = list(device.out_ports.values())
    in_port = device.in_port
    splitter = device.name == "splitter"
    cache_key = (
        device.name,
        grid.nx,
        grid.ny,
        grid.dx,
        grid.wavelength,
        grid.npml,
    )
    state = CACHE.setdefault(cache_key, {})

    from adamantium.devices import design_cases
    from adamantium.mlx_fdfd import batched_solver

    cases = design_cases(device)
    omegas = tuple(case["omega"] for case in cases)
    srcs = mx.stack([to_mx(case["src"], C64) for case in cases])
    pincs = [float(case["p_inc"]) for case in cases]
    k_nom = next(
        k
        for k, case in enumerate(cases)
        if case["eta"] == 0.5 and case["omega"] == grid.omega
    )
    # solver-tolerance continuation: gradient accuracy needs grow as the
    # projection hardens, so the tolerance tightens in three tiers with β
    solve_loose, _ = batched_solver(grid, omegas, tol=1e-3, max_chunks=12)
    solve_mid, _ = batched_solver(grid, omegas, tol=5e-4, max_chunks=16)
    solve_tight, _ = batched_solver(grid, omegas, tol=2e-4, max_chunks=24)

    def _flux_b(ez_b, k, port, omega):
        # slices only: integer indexing would put a complex scatter in the VJP
        axis, idx, sign, a, b = port
        i, a, b = int(idx), int(a), int(b)
        if axis == "x":
            cur = ez_b[k : k + 1, i : i + 1, a:b]
            prev = ez_b[k : k + 1, i - 1 : i, a:b]
        else:
            cur = ez_b[k : k + 1, a:b, i : i + 1]
            prev = ez_b[k : k + 1, a:b, i - 1 : i]
        dez = (cur - prev) / grid.dx
        avg = 0.5 * (cur + prev)
        return float(sign) * mx.sum(mx.imag(mx.conjugate(avg) * dez)) / float(omega)

    def loss(rho, beta):
        filt = filter_density(embed(rho, mask_b, ij), kernel)
        eps_list = [
            mx.where(mask_b, lo + project(filt, beta, case["eta"]) * (hi - lo), fixed)
            for case in cases
        ]
        eps_b = mx.stack(eps_list)
        x0 = state.get("ezb", mx.zeros_like(srcs))
        b = float(beta)
        solve_b = solve_loose if b < 8.0 else (solve_mid if b < 12.0 else solve_tight)
        ez_b = solve_b(eps_b, srcs, mx.stop_gradient(x0))
        state["ezb"] = mx.stop_gradient(ez_b)
        state["ez"] = state["ezb"][k_nom]
        state["eps"] = mx.stop_gradient(eps_list[k_nom])
        corner_losses = []
        for k, case in enumerate(cases):
            ts = [_flux_b(ez_b, k, p, case["omega"]) / pincs[k] for p in ports]
            if splitter:
                imb = sum((t - 0.5) ** 2 for t in ts)
                corner_losses.append(imb + 0.15 * (1.0 - sum(ts)) ** 2)
            else:
                corner_losses.append(-sum(ts))
        stack = mx.stack(corner_losses)
        w = mx.softmax(16.0 * stack)
        worst = mx.sum(w * stack)
        if splitter:
            return worst
        rho_p = project(filt, beta)
        gray = mx.mean(rho_p * (1.0 - rho_p) * mask)
        return worst + 0.02 * gray

    loss.state = state
    return loss


def adam(
    device: Device,
    rho0,
    steps,
    lr=0.12,
    beta_start=2.0,
    beta_end=16.0,
    log=None,
    log_interval=1,
):
    loss_fn = make_loss(device)
    state = loss_fn.state
    vg = mx.value_and_grad(loss_fn)
    rho = to_mx(rho0, F32)
    m = mx.zeros_like(rho)
    v = mx.zeros_like(rho)
    hist = []
    t_last = time.perf_counter()
    ms = 0.0
    for t in range(1, steps + 1):
        beta = beta_end if steps == 1 else beta_start * (beta_end / beta_start) ** ((t - 1) / (steps - 1))
        val, g = vg(rho, float(beta))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh = m / (1 - 0.9**t)
        vh = v / (1 - 0.999**t)
        rho = mx.clip(rho - lr * mh / (mx.sqrt(vh) + 1e-8), 0, 1)
        mx.eval(rho, val)
        now = time.perf_counter()
        ms = (now - t_last) * 1e3
        t_last = now
        hist.append(float(to_np(val)))
        if log and (t % max(1, int(log_interval)) == 0 or t == steps):
            log(
                t,
                hist[-1],
                to_np(rho),
                to_np(state.get("eps", rho)),
                to_np(state.get("ez", rho)),
                float(beta),
                ms,
            )
    return to_np(rho), hist
