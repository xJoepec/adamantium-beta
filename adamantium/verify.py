"""Fabrication and numerical verification primitives."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from adamantium.devices import BUILDERS, Device, metrics
from adamantium.fdfd import residual, solve
from adamantium.opt import _morph
from adamantium.specs import FabricationSpec, VerificationSpec


def apply_etch_bias(binary, mask, bias_um: float, dx: float) -> np.ndarray:
    """Apply a signed material bias using a circular pixel morphology."""
    material = (np.asarray(binary) >= 0.5).astype(float)
    design = np.asarray(mask, dtype=bool)
    if not bias_um:
        return np.where(design, material, 0.0)
    radius = max(1, int(math.ceil(abs(float(bias_um)) / float(dx))))
    operation = "dilate" if bias_um > 0 else "erode"
    biased = _morph(material, radius, operation)
    return np.where(design, biased, 0.0)


def summarize_cases(
    cases: Iterable[dict], residual_limit: float = 2e-4
) -> dict[str, float | str | int]:
    rows = list(cases)
    if not rows:
        raise ValueError("at least one verification case is required")
    worst = min(rows, key=lambda row: float(row["dB"]))
    max_residual = max(float(row["residual"]) for row in rows)
    return {
        "cases": len(rows),
        "worst_case": str(worst["name"]),
        "worst_dB": float(worst["dB"]),
        "max_residual": max_residual,
        "confidence": "verified" if max_residual <= residual_limit else "review",
    }


def _case_device(device: Device, wavelength_um: float, index_delta: float) -> Device:
    if device.name == "wdm":
        raise ValueError("WDM verification requires an explicit wavelength routing spec")
    builder = BUILDERS[device.name]
    return builder(
        n=device.grid.nx,
        dx=device.grid.dx,
        wavelength=wavelength_um,
        npml=device.grid.npml,
        n_core=max(1.0, math.sqrt(device.hi) + index_delta),
    )


def _case_eps(device: Device, binary: np.ndarray) -> np.ndarray:
    eps = np.array(device.fixed, dtype=float, copy=True)
    eps[device.mask] = device.lo + binary[device.mask] * (device.hi - device.lo)
    return eps


def _solve_case(eps: np.ndarray, device: Device, x0=None) -> np.ndarray:
    """Solve a verification case, continuing from the prior Metal field."""
    from adamantium.backend import using_mlx

    if using_mlx():
        from adamantium.mlx_fdfd import solve as solve_mlx

        return np.asarray(
            solve_mlx(eps, device.src, device.grid, x0=x0)
        )
    return np.asarray(solve(eps, device.src, device.grid))


def verify_design(
    device: Device,
    binary,
    fabrication: FabricationSpec | None = None,
    verification: VerificationSpec | None = None,
    *,
    include_trust: bool = True,
) -> dict:
    """Evaluate spectral and fabrication corners for a fabricated design."""
    fabrication = fabrication or FabricationSpec()
    verification = verification or VerificationSpec()
    binary = np.asarray(binary, dtype=float)
    rows: list[dict] = []
    nominal_state = None
    continuation_seed = None

    for wavelength in verification.wavelengths(device.grid.wavelength):
        for corner in fabrication.corners():
            case_device = _case_device(
                device, wavelength, float(corner["index_delta"])
            )
            biased = apply_etch_bias(
                binary,
                case_device.mask,
                float(corner["etch_bias_um"]),
                case_device.grid.dx,
            )
            eps = _case_eps(case_device, biased)
            ez = _solve_case(eps, case_device, continuation_seed)
            continuation_seed = ez
            met = metrics(case_device, ez)
            rel = float(residual(ez, case_device.src, eps, case_device.grid))
            port_name = next(iter(case_device.out_ports))
            port = met[port_name]
            row = {
                "name": f"{corner['name']} @ {wavelength:.3f} µm",
                "corner": corner["name"],
                "wavelength": wavelength,
                "port": port_name,
                "T": float(port["T"]),
                "dB": float(port["dB"]),
                "residual": rel,
            }
            rows.append(row)
            if corner["name"] == "nominal" and wavelength == device.grid.wavelength:
                nominal_state = (case_device, eps, ez)

    report: dict = {
        "cases": rows,
        "spectrum": [row for row in rows if row["corner"] == "nominal"],
        "summary": summarize_cases(rows, verification.residual_limit),
    }

    if include_trust:
        if nominal_state is None:
            nominal_state = (device, _case_eps(device, binary), None)
            nominal_state = (
                nominal_state[0],
                nominal_state[1],
                _solve_case(nominal_state[1], device),
            )
        nominal_device, nominal_eps, nominal_ez = nominal_state
        from adamantium.sensor import (
            refine_fraction,
            sensitivity_map,
            truncation_sensor,
            trust_field,
        )

        truncation = truncation_sensor(
            nominal_ez, nominal_eps, nominal_device.grid
        )
        sensitivity = sensitivity_map(nominal_device, nominal_eps)
        trust = trust_field(truncation, sensitivity)
        report["trust"] = trust
        report["refine_fraction"] = refine_fraction(trust)

    if verification.crosscheck_jax and nominal_state is not None:
        import jax.numpy as jnp

        from adamantium.fdfd import _solve_jax

        nominal_device, nominal_eps, _ = nominal_state
        jax_ez = np.asarray(
            _solve_jax(
                jnp.asarray(nominal_eps),
                jnp.asarray(nominal_device.src),
                nominal_device.grid,
            )
        )
        jax_metrics = metrics(nominal_device, jax_ez)
        port_name = next(iter(nominal_device.out_ports))
        mlx_nominal = next(
            row
            for row in rows
            if row["corner"] == "nominal"
            and row["wavelength"] == device.grid.wavelength
        )
        report["crosscheck"] = {
            "backend": "jax",
            "dB": float(jax_metrics[port_name]["dB"]),
            "delta_dB": float(jax_metrics[port_name]["dB"] - mlx_nominal["dB"]),
        }

    return report
