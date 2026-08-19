"""Metal FDFD: compiled Helmholtz matvec, BiCGSTAB, implicit adjoint.

The solve is a custom VJP. Gradients do one extra adjoint solve, not an
unrolled iteration tape. Field and permittivity live in unified memory.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import mlx.core as mx

from adamantium.fdfd import Grid

C64 = mx.complex64
F32 = mx.float32


def to_mx(a, dtype=None):
    if isinstance(a, mx.array):
        return a.astype(dtype) if dtype is not None else a
    return mx.array(np.asarray(a), dtype=dtype)


def to_np(a):
    if isinstance(a, np.ndarray):
        return a
    mx.eval(a)
    return np.array(a)


def _stretch(coord, length, delta, omega, m, r0, kappa_max, alpha):
    coord = to_mx(coord, F32)
    if delta <= 0:
        return mx.ones(coord.shape, dtype=C64)
    sigma_max = -(m + 1.0) * float(np.log(r0)) / (2.0 * delta)
    u = (mx.clip(delta - coord, 0, delta) + mx.clip(coord - (length - delta), 0, delta)) / delta
    sig = mx.array(sigma_max, dtype=F32) * (u**m)
    kap = 1.0 + (kappa_max - 1.0) * (u**m)
    den = mx.array(alpha, dtype=C64) - 1j * mx.array(omega, dtype=C64)
    return kap.astype(C64) + sig.astype(C64) / den


def pml(grid: Grid, omega: float):
    dx = grid.dx
    xs = (np.arange(grid.nx) + 0.5) * dx
    ys = (np.arange(grid.ny) + 0.5) * dx
    xf = np.arange(grid.nx + 1) * dx
    yf = np.arange(grid.ny + 1) * dx
    kw = dict(
        omega=omega,
        m=grid.pml_m,
        r0=grid.pml_r0,
        kappa_max=grid.kappa_max,
        alpha=grid.alpha_over_omega * omega,
    )
    sx_e = _stretch(xs, grid.lx, grid.npml * dx, **kw)[:, None]
    sy_e = _stretch(ys, grid.ly, grid.npml * dx, **kw)[None, :]
    sx_h = _stretch(xf, grid.lx, grid.npml * dx, **kw)[:, None]
    sy_h = _stretch(yf, grid.ly, grid.npml * dx, **kw)[None, :]
    ones = mx.ones((grid.nx, grid.ny), dtype=C64)
    return (
        sx_e * ones,
        sy_e * ones,
        sx_h * mx.ones((grid.nx + 1, grid.ny), dtype=C64),
        sy_h * mx.ones((grid.nx, grid.ny + 1), dtype=C64),
    )


@cache
def _helm_kernel():
    return mx.fast.metal_kernel(
        name="helmholtz_tm",
        input_names=["ez", "eps", "sx_e", "sy_e", "sx_h", "sy_h", "dxw2"],
        output_names=["out"],
        source="""
    uint i = thread_position_in_grid.x;
    uint j = thread_position_in_grid.y;
    uint nx = ez_shape[0];
    uint ny = ez_shape[1];
    if (i >= nx || j >= ny) return;
    uint p = i * ny + j;
    T zc = ez[p];
    T zl = i > 0 ? ez[(i - 1) * ny + j] : T(0);
    T zr = i + 1 < nx ? ez[(i + 1) * ny + j] : T(0);
    T zd = j > 0 ? ez[i * ny + (j - 1)] : T(0);
    T zu = j + 1 < ny ? ez[i * ny + (j + 1)] : T(0);
    T sxe = sx_e[p];
    T sye = sy_e[p];
    T sh_l = sx_h[i * ny + j];
    T sh_r = sx_h[(i + 1) * ny + j];
    T sv_d = sy_h[i * (ny + 1) + j];
    T sv_u = sy_h[i * (ny + 1) + (j + 1)];
    T dxc = T(dxw2[0]);
    T w2c = T(dxw2[1]);
    T fl = (zc - zl) / (dxc * sh_l);
    T fr = (zr - zc) / (dxc * sh_r);
    T fd = (zc - zd) / (dxc * sv_d);
    T fu = (zu - zc) / (dxc * sv_u);
    T L = (fr - fl) / (dxc * sxe) + (fu - fd) / (dxc * sye);
    out[p] = L + w2c * T(eps[p]) * zc;
""",
    )


def make_apply(grid: Grid, omega: float):
    sx_e, sy_e, sx_h, sy_h = pml(grid, omega)
    dx = float(grid.dx)
    w2 = float(omega * omega)
    nx, ny = grid.nx, grid.ny
    dxw2 = mx.array([dx, w2], dtype=F32)
    helm = _helm_kernel()

    def apply_A(ez, eps):
        return helm(
            inputs=[ez, eps.astype(C64), sx_e, sy_e, sx_h, sy_h, dxw2],
            output_shapes=[ez.shape],
            output_dtypes=[ez.dtype],
            template=[("T", ez.dtype)],
            grid=(nx, ny, 1),
            threadgroup=(8, 8, 1),
        )[0]

    @mx.compile
    def apply_A_safe(ez, eps):
        ez_x = mx.pad(ez, ((1, 1), (0, 0)))
        fx = (ez_x[1:] - ez_x[:-1]) / (dx * sx_h)
        lx = (fx[1:] - fx[:-1]) / (dx * sx_e)
        ez_y = mx.pad(ez, ((0, 0), (1, 1)))
        fy = (ez_y[:, 1:] - ez_y[:, :-1]) / (dx * sy_h)
        ly = (fy[:, 1:] - fy[:, :-1]) / (dx * sy_e)
        return lx + ly + w2 * eps * ez

    @mx.compile
    def diag(eps):
        dx2 = dx * dx
        return (
            -(1.0 / sx_h[1:] + 1.0 / sx_h[:-1]) / (dx2 * sx_e)
            - (1.0 / sy_h[:, 1:] + 1.0 / sy_h[:, :-1]) / (dx2 * sy_e)
            + w2 * eps
        )

    # Prefer the fused Metal stencil; fall back if the kernel cannot bind T.
    try:
        z = mx.zeros((nx, ny), dtype=C64)
        e = mx.ones((nx, ny), dtype=F32)
        mx.eval(apply_A(z, e))
        return apply_A, diag
    except Exception:
        return apply_A_safe, diag


@cache
def _helm_kernel_batched():
    return mx.fast.metal_kernel(
        name="helmholtz_tm_batched",
        input_names=["ez", "eps", "sx_e", "sy_e", "sx_h", "sy_h", "w2", "dxs"],
        output_names=["out"],
        source="""
    uint i = thread_position_in_grid.x;
    uint j = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    uint nx = ez_shape[1];
    uint ny = ez_shape[2];
    if (i >= nx || j >= ny) return;
    uint p = (b * nx + i) * ny + j;
    T zc = ez[p];
    T zl = i > 0 ? ez[(b * nx + i - 1) * ny + j] : T(0);
    T zr = i + 1 < nx ? ez[(b * nx + i + 1) * ny + j] : T(0);
    T zd = j > 0 ? ez[p - 1] : T(0);
    T zu = j + 1 < ny ? ez[p + 1] : T(0);
    T sxe = sx_e[p];
    T sye = sy_e[p];
    T sh_l = sx_h[(b * (nx + 1) + i) * ny + j];
    T sh_r = sx_h[(b * (nx + 1) + i + 1) * ny + j];
    T sv_d = sy_h[(b * nx + i) * (ny + 1) + j];
    T sv_u = sy_h[(b * nx + i) * (ny + 1) + j + 1];
    T dxc = T(dxs[0]);
    T w2c = T(w2[b]);
    T fl = (zc - zl) / (dxc * sh_l);
    T fr = (zr - zc) / (dxc * sh_r);
    T fd = (zc - zd) / (dxc * sv_d);
    T fu = (zu - zc) / (dxc * sv_u);
    T L = (fr - fl) / (dxc * sxe) + (fu - fd) / (dxc * sye);
    out[p] = L + w2c * T(eps[p]) * zc;
""",
    )


def make_apply_batched(grid: Grid, omegas: tuple):
    """Helmholtz matvec over a batch of (ω, PML) problems in one dispatch."""
    parts = [pml(grid, w) for w in omegas]
    sx_e = mx.stack([p[0] for p in parts])
    sy_e = mx.stack([p[1] for p in parts])
    sx_h = mx.stack([p[2] for p in parts])
    sy_h = mx.stack([p[3] for p in parts])
    w2 = mx.array([float(w * w) for w in omegas], dtype=F32)
    dx = float(grid.dx)
    dxs = mx.array([dx], dtype=F32)
    nx, ny, nb = grid.nx, grid.ny, len(omegas)
    helm = _helm_kernel_batched()

    def apply_A(ez, eps):
        return helm(
            inputs=[ez, eps.astype(C64), sx_e, sy_e, sx_h, sy_h, w2, dxs],
            output_shapes=[ez.shape],
            output_dtypes=[ez.dtype],
            template=[("T", ez.dtype)],
            grid=(nx, ny, nb),
            threadgroup=(8, 8, 1),
        )[0]

    w2c = w2.astype(C64)[:, None, None]

    @mx.compile
    def apply_A_safe(ez, eps):
        ez_x = mx.pad(ez, ((0, 0), (1, 1), (0, 0)))
        fx = (ez_x[:, 1:] - ez_x[:, :-1]) / (dx * sx_h)
        lx = (fx[:, 1:] - fx[:, :-1]) / (dx * sx_e)
        ez_y = mx.pad(ez, ((0, 0), (0, 0), (1, 1)))
        fy = (ez_y[:, :, 1:] - ez_y[:, :, :-1]) / (dx * sy_h)
        ly = (fy[:, :, 1:] - fy[:, :, :-1]) / (dx * sy_e)
        return lx + ly + w2c * eps * ez

    @mx.compile
    def diag(eps):
        dx2 = dx * dx
        return (
            -(1.0 / sx_h[:, 1:] + 1.0 / sx_h[:, :-1]) / (dx2 * sx_e)
            - (1.0 / sy_h[:, :, 1:] + 1.0 / sy_h[:, :, :-1]) / (dx2 * sy_e)
            + w2c * eps
        )

    try:
        z = mx.zeros((nb, nx, ny), dtype=C64)
        e = mx.ones((nb, nx, ny), dtype=F32)
        ref = apply_A_safe(z + 1.0, e)
        got = apply_A(z + 1.0, e)
        mx.eval(ref, got)
        if float(to_np(_bnorm(ref - got)).max()) > 1e-3:
            raise RuntimeError("batched stencil mismatch")
        return apply_A, diag
    except Exception:
        return apply_A_safe, diag


def _bdot(a, b):
    return mx.sum(mx.conjugate(a) * b, axis=(1, 2), keepdims=True)


def _bnorm(a):
    return mx.sqrt(mx.maximum(mx.real(_bdot(a, a)), 1e-30))


def _bicgstab_steps_batched(apply, x, r, rhat, p, v, rho, alpha, omega, invdiag, nsteps):
    for _ in range(nsteps):
        rho_n = _bdot(rhat, r)
        beta = rho_n * alpha / (rho * omega + 1e-20)
        p = r + beta * (p - omega * v)
        y = invdiag * p
        v = apply(y)
        alpha = rho_n / (_bdot(rhat, v) + 1e-20)
        s = r - alpha * v
        z = invdiag * s
        t = apply(z)
        omega = _bdot(t, s) / (_bdot(t, t) + 1e-20)
        x = x + alpha * y + omega * z
        r = s - omega * t
        rho = rho_n
    return x, r, rhat, p, v, rho, alpha, omega


def make_solver_batched(
    grid: Grid,
    omegas: tuple,
    *,
    tol: float = 1e-5,
    max_chunks: int = 64,
):
    """Batched BiCGSTAB with an implicit batched adjoint VJP."""
    apply_A, diag = make_apply_batched(grid, omegas)
    w2 = mx.array([float(w * w) for w in omegas], dtype=F32)[:, None, None]
    nb = len(omegas)
    chunk_size = 32

    def _ones():
        return mx.ones((nb, 1, 1), dtype=C64)

    @mx.compile
    def chunk(x, r, rhat, p, v, rho, alpha, omega, eps, invdiag):
        return _bicgstab_steps_batched(
            lambda z: apply_A(z, eps), x, r, rhat, p, v, rho, alpha, omega, invdiag, chunk_size
        )

    @mx.compile
    def chunk_adjoint(x, r, rhat, p, v, rho, alpha, omega, eps, invdiag):
        return _bicgstab_steps_batched(
            lambda z: mx.conjugate(apply_A(mx.conjugate(z), eps)),
            x, r, rhat, p, v, rho, alpha, omega, invdiag, chunk_size,
        )

    def solve_loop(eps, src, x0, *, adjoint=False):
        apply = (
            (lambda z: mx.conjugate(apply_A(mx.conjugate(z), eps)))
            if adjoint
            else (lambda z: apply_A(z, eps))
        )
        step = chunk_adjoint if adjoint else chunk
        x = x0
        r = src - apply(x)
        rhat = r
        rho, alpha, omega = _ones(), _ones(), _ones()
        v = mx.zeros_like(src)
        p = mx.zeros_like(src)
        bnorm = _bnorm(src)
        diagonal = diag(eps)
        if adjoint:
            diagonal = mx.conjugate(diagonal)
        invdiag = 1.0 / (diagonal + 1e-12)
        best_x, best = x, 1e9
        for _ in range(max_chunks):
            x, r, rhat, p, v, rho, alpha, omega = step(
                x, r, rhat, p, v, rho, alpha, omega, eps, invdiag
            )
            mx.eval(x, r)
            res = float(to_np(mx.max(_bnorm(r) / (bnorm + 1e-30))))
            if res < best and np.isfinite(res):
                best, best_x = res, x
            if res < tol:
                return x
            if not np.isfinite(res):
                x = best_x
                r = src - apply(x)
                rhat = r
                rho, alpha, omega = _ones(), _ones(), _ones()
                v = mx.zeros_like(src)
                p = mx.zeros_like(src)
        return best_x

    # measured dead end, do not revisit: warm-starting the adjoint solve
    # from the previous step's rescaled λ saved no wall clock and cost
    # 0.2 dB of verified worst corner on the 16-step bend
    @mx.custom_function
    def solve_ez(eps, src, x0):
        return solve_loop(eps, src, x0)

    @solve_ez.vjp
    def solve_ez_vjp(primals, cot, ez):
        eps, src, x0 = primals
        lam = solve_loop(eps, cot, mx.zeros_like(cot), adjoint=True)
        deps = -mx.real(mx.conjugate(lam) * w2 * ez)
        return deps, mx.zeros_like(src), mx.zeros_like(x0)

    return solve_ez, apply_A


_BATCH_SOLVERS = {}


def batched_solver(grid: Grid, omegas, *, tol: float = 2e-4, max_chunks: int = 24):
    key = (
        grid.nx, grid.ny, grid.dx, grid.npml, grid.pml_m, grid.kappa_max,
        tuple(float(w) for w in omegas), float(tol), int(max_chunks),
    )
    if key not in _BATCH_SOLVERS:
        _BATCH_SOLVERS[key] = make_solver_batched(
            grid, tuple(float(w) for w in omegas), tol=tol, max_chunks=max_chunks
        )
    return _BATCH_SOLVERS[key]


def _dot(a, b):
    return mx.sum(mx.conjugate(a) * b)


def _norm(a):
    return mx.sqrt(mx.maximum(mx.real(_dot(a, a)), 1e-30))


def _bicgstab_steps(apply, x, r, rhat, p, v, rho, alpha, omega, invdiag, nsteps):
    for _ in range(nsteps):
        rho_n = _dot(rhat, r)
        den = rho * omega
        beta = rho_n * alpha / (den + 1e-20)
        p = r + beta * (p - omega * v)
        y = invdiag * p
        v = apply(y)
        rhatv = _dot(rhat, v)
        alpha = rho_n / (rhatv + 1e-20)
        s = r - alpha * v
        z = invdiag * s
        t = apply(z)
        tt = _dot(t, t)
        omega = _dot(t, s) / (tt + 1e-20)
        x = x + alpha * y + omega * z
        r = s - omega * t
        rho = rho_n
    return x, r, rhat, p, v, rho, alpha, omega


def bicgstab(apply, b, x0, invdiag, tol=1e-5, maxiter=640):
    """BiCGSTAB. Residual checked every 16 steps so Metal stays busy."""
    x = x0
    r = b - apply(x)
    rhat = r
    rho = mx.array(1 + 0j, dtype=C64)
    alpha = mx.array(1 + 0j, dtype=C64)
    omega = mx.array(1 + 0j, dtype=C64)
    v = mx.zeros_like(b)
    p = mx.zeros_like(b)
    bnorm = _norm(b)
    chunk = 16
    best_x, best = x, 1e9
    for _ in range(max(1, maxiter // chunk)):
        x, r, rhat, p, v, rho, alpha, omega = _bicgstab_steps(
            apply, x, r, rhat, p, v, rho, alpha, omega, invdiag, chunk
        )
        mx.eval(x, r)
        res = float(to_np(_norm(r) / (bnorm + 1e-30)))
        if res < best and np.isfinite(res):
            best, best_x = res, x
        if res < tol:
            return x
        if not np.isfinite(res):
            rhat = b - apply(best_x)
            x, r, p, v = best_x, rhat, mx.zeros_like(b), mx.zeros_like(b)
            rho = alpha = omega = mx.array(1 + 0j, dtype=C64)
    return best_x


def make_solver(
    grid: Grid,
    omega: float,
    *,
    tol: float = 1e-5,
    max_chunks: int = 64,
):
    apply_A, diag = make_apply(grid, omega)
    w2 = float(omega * omega)
    chunk_size = 32

    @mx.compile
    def chunk(x, r, rhat, p, v, rho, alpha, omega, eps, invdiag):
        def apply(z):
            return apply_A(z, eps)

        return _bicgstab_steps(
            apply,
            x,
            r,
            rhat,
            p,
            v,
            rho,
            alpha,
            omega,
            invdiag,
            chunk_size,
        )

    @mx.compile
    def chunk_adjoint(
        x, r, rhat, p, v, rho, alpha, omega, eps, invdiag
    ):
        def apply(z):
            return mx.conjugate(apply_A(mx.conjugate(z), eps))

        return _bicgstab_steps(
            apply,
            x,
            r,
            rhat,
            p,
            v,
            rho,
            alpha,
            omega,
            invdiag,
            chunk_size,
        )

    def solve_loop(eps, src, x0, *, adjoint=False):
        apply = (
            (lambda z: mx.conjugate(apply_A(mx.conjugate(z), eps)))
            if adjoint
            else (lambda z: apply_A(z, eps))
        )
        step = chunk_adjoint if adjoint else chunk
        x = x0
        r = src - apply(x)
        rhat = r
        rho = mx.array(1 + 0j, dtype=C64)
        alpha = mx.array(1 + 0j, dtype=C64)
        omega = mx.array(1 + 0j, dtype=C64)
        v = mx.zeros_like(src)
        p = mx.zeros_like(src)
        bnorm = _norm(src)
        diagonal = diag(eps)
        if adjoint:
            diagonal = mx.conjugate(diagonal)
        invdiag = 1.0 / (diagonal + 1e-12)
        best_x, best = x, 1e9
        for _ in range(max_chunks):
            x, r, rhat, p, v, rho, alpha, omega = step(
                x, r, rhat, p, v, rho, alpha, omega, eps, invdiag
            )
            mx.eval(x, r)
            res = float(to_np(_norm(r) / (bnorm + 1e-30)))
            if res < best and np.isfinite(res):
                best, best_x = res, x
            if res < tol:
                return x
            if not np.isfinite(res):
                x = best_x
                r = src - apply(x)
                rhat = r
                rho = mx.array(1 + 0j, dtype=C64)
                alpha = mx.array(1 + 0j, dtype=C64)
                omega = mx.array(1 + 0j, dtype=C64)
                v = mx.zeros_like(src)
                p = mx.zeros_like(src)
        return best_x

    @mx.custom_function
    def solve_ez(eps, src, x0):
        return solve_loop(eps, src, x0)

    @solve_ez.vjp
    def solve_ez_vjp(primals, cot, ez):
        eps, src, x0 = primals
        lam = solve_loop(eps, cot, mx.zeros_like(cot), adjoint=True)
        deps = -mx.real(mx.conjugate(lam) * w2 * ez)
        return deps, mx.zeros_like(src), mx.zeros_like(x0)

    return solve_ez, apply_A


_SOLVERS = {}


def cache_info() -> dict:
    """Expose truthful process-local compilation telemetry to the workbench."""
    return {
        "metal_kernel": (
            "ready" if _helm_kernel.cache_info().currsize else "cold"
        ),
        "solver_variants": len(_SOLVERS),
    }


def _solver(
    grid: Grid,
    omega: float,
    *,
    tol: float = 1e-5,
    max_chunks: int = 64,
):
    key = (
        grid.nx,
        grid.ny,
        grid.dx,
        grid.npml,
        float(omega),
        grid.pml_m,
        grid.kappa_max,
        float(tol),
        int(max_chunks),
    )
    if key not in _SOLVERS:
        _SOLVERS[key] = make_solver(
            grid,
            omega,
            tol=tol,
            max_chunks=max_chunks,
        )
    return _SOLVERS[key]


def solve_mx(
    eps,
    src,
    grid: Grid,
    omega=None,
    x0=None,
    *,
    tol: float = 1e-5,
    max_chunks: int = 64,
):
    w = grid.omega if omega is None else float(omega)
    eps_m = to_mx(eps, F32)
    src_m = to_mx(src, C64)
    if x0 is None:
        x0 = mx.zeros_like(src_m)
    else:
        x0 = to_mx(x0, C64)
    solve_ez, _ = _solver(grid, w, tol=tol, max_chunks=max_chunks)
    ez = solve_ez(eps_m, src_m, x0)
    return ez


def solve(eps, src, grid: Grid, omega=None, x0=None):
    return to_np(solve_mx(eps, src, grid, omega=omega, x0=x0))


def residual(ez, src, eps, grid: Grid, omega=None):
    w = grid.omega if omega is None else float(omega)
    _, apply_A = _solver(grid, w)
    ax = apply_A(to_mx(ez, C64), to_mx(eps, F32))
    b = to_mx(src, C64)
    return float(to_np(_norm(ax - b) / (_norm(b) + 1e-30)))


def flux_x(ez, i, omega, dx, sl=slice(None)):
    ez = to_mx(ez, C64)
    dez = (ez[i, sl] - ez[i - 1, sl]) / dx
    avg = 0.5 * (ez[i, sl] + ez[i - 1, sl])
    return mx.sum(mx.imag(mx.conjugate(avg) * dez)) / omega


def flux_y(ez, j, omega, dx, sl=slice(None)):
    ez = to_mx(ez, C64)
    dez = (ez[sl, j] - ez[sl, j - 1]) / dx
    avg = 0.5 * (ez[sl, j] + ez[sl, j - 1])
    return mx.sum(mx.imag(mx.conjugate(avg) * dez)) / omega
