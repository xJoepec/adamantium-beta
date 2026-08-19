"""Cold/hot Metal versus JAX benchmark on one Helmholtz problem."""

from __future__ import annotations

import json
import platform
import time

import numpy as np

from adamantium import __version__
from adamantium.devices import bend


def summarize(samples) -> dict[str, float | int]:
    values = np.asarray(tuple(samples), dtype=float)
    if values.size == 0:
        raise ValueError("at least one timing sample is required")
    return {
        "samples": int(values.size),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(np.min(values)),
    }


def _jax_run(eps, src, grid, samples):
    import jax.numpy as jnp

    from adamantium.fdfd import _solve_jax

    e = jnp.asarray(eps)
    s = jnp.asarray(src)
    started = time.perf_counter()
    field = _solve_jax(e, s, grid)
    field.block_until_ready()
    cold_ms = (time.perf_counter() - started) * 1e3
    timings = []
    for _ in range(samples):
        started = time.perf_counter()
        field = _solve_jax(e, s, grid)
        field.block_until_ready()
        timings.append((time.perf_counter() - started) * 1e3)
    return np.asarray(field), cold_ms, timings


def _mlx_run(eps, src, grid, samples):
    import mlx.core as mx

    from adamantium.mlx_fdfd import residual, solve_mx, to_np

    started = time.perf_counter()
    field = solve_mx(eps, src, grid)
    mx.eval(field)
    cold_ms = (time.perf_counter() - started) * 1e3
    timings = []
    for _ in range(samples):
        started = time.perf_counter()
        field = solve_mx(eps, src, grid)
        mx.eval(field)
        timings.append((time.perf_counter() - started) * 1e3)
    field_np = to_np(field)
    return field_np, cold_ms, timings, residual(field_np, src, eps, grid)


def benchmark(*, samples: int = 7, size: int = 64) -> dict:
    if samples < 1:
        raise ValueError("samples must be positive")
    if size < 24:
        raise ValueError("size must be at least 24")
    from adamantium.backend import info
    from adamantium.fdfd import residual as residual_any

    device = bend(n=size)
    jax_field, jax_cold, jax_timings = _jax_run(
        device.fixed, device.src, device.grid, samples
    )
    mlx_field, mlx_cold, mlx_timings, mlx_residual = _mlx_run(
        device.fixed, device.src, device.grid, samples
    )
    jax_summary = summarize(jax_timings)
    mlx_summary = summarize(mlx_timings)
    difference = np.linalg.norm(mlx_field - jax_field) / max(
        np.linalg.norm(jax_field), 1e-30
    )
    return {
        "product": "Adamantium",
        "stage": "beta",
        "version": __version__,
        "system": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "backend": info()["label"],
        },
        "problem": {
            "device": device.name,
            "grid": [device.grid.nx, device.grid.ny],
            "unknowns": device.grid.nx * device.grid.ny,
        },
        "jax": {
            "cold_ms": jax_cold,
            **jax_summary,
            "residual": float(
                residual_any(jax_field, device.src, device.fixed, device.grid)
            ),
        },
        "mlx": {
            "cold_ms": mlx_cold,
            **mlx_summary,
            "residual": mlx_residual,
        },
        "speedup": jax_summary["median_ms"] / mlx_summary["median_ms"],
        "field_relative_delta": float(difference),
    }


def main(*, samples: int = 7, size: int = 64, as_json: bool = False):
    try:
        report = benchmark(samples=samples, size=size)
    except Exception as exc:
        print(f"Adamantium benchmark failed: {exc}")
        return 1
    if as_json:
        print(json.dumps(report, indent=2))
        return 0
    print(
        f"Adamantium β · {report['problem']['grid'][0]}×"
        f"{report['problem']['grid'][1]} Helmholtz · "
        f"{report['system']['backend']}"
    )
    print("backend       cold       p50       p95       residual")
    for label in ("jax", "mlx"):
        row = report[label]
        print(
            f"{label.upper():<8} {row['cold_ms']:9.1f} "
            f"{row['median_ms']:9.1f} {row['p95_ms']:9.1f} "
            f"{row['residual']:12.2e}"
        )
    print(
        f"hot speedup {report['speedup']:.2f}× · "
        f"field delta {report['field_relative_delta']:.2e}"
    )
    return 0
