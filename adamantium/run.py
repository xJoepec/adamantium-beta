"""One entry point: build a device, optimize, fabricate, report."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from adamantium.devices import (
    BUILDERS,
    Device,
    fabricate,
    init_rho,
    loss_splitter,
    loss_transmission,
    solve_device,
)
from adamantium.opt import adam


def build(name: str, **kw) -> Device:
    if name not in BUILDERS:
        raise KeyError(name)
    ppw = kw.pop("ppw", None)
    n_core = kw.get("n_core")
    wavelength = kw.get("wavelength")
    if ppw and n_core and wavelength:
        from adamantium.campaign import auto_dx

        dx = auto_dx(wavelength, n_core, ppw)
        # keep the physical box of the default device, change resolution
        proto = BUILDERS[name](**{k: v for k, v in kw.items() if v is not None and k != "n"})
        n = int(round(proto.grid.lx / dx))
        n = max(40, min(n, 128))
        kw["n"] = n
        kw["dx"] = proto.grid.lx / n
    return BUILDERS[name](**{k: v for k, v in kw.items() if v is not None})


def build_from_spec(spec) -> Device:
    """Build one device with the fabrication contract applied to its filter."""
    device = build(
        spec.device,
        wavelength=spec.wavelength_um,
        n_core=spec.core_index,
    )
    requested_radius = spec.fabrication.min_feature_um / (
        2.0 * device.grid.dx
    )
    device.radius = max(device.radius, requested_radius)
    device.etch_bias_um = spec.fabrication.etch_bias_um
    return device


_BASELINE_CACHE: dict[tuple, tuple] = {}


def baseline(device: Device):
    """Solve the as-drawn waveguides with an empty design region.

    The empty-region solve depends only on the fixed structure, so it
    is cached; previews and repeat runs skip a full FDFD solve.
    """
    key = (
        device.name,
        device.grid.nx,
        device.grid.ny,
        round(device.grid.dx, 12),
        round(device.grid.wavelength, 12),
        device.grid.npml,
        round(device.hi, 9),
        round(device.lo, 9),
    )
    if key not in _BASELINE_CACHE:
        rho = np.zeros(device.n_design)
        _BASELINE_CACHE[key] = solve_device(device, rho, beta=40.0)
    eps, ez, met, rel = _BASELINE_CACHE[key]
    return eps, ez, deepcopy(met), rel


def loss_for(device: Device):
    if device.name == "splitter":
        return loss_splitter(device)
    return loss_transmission(device)


def monitor_row(step, loss, metrics, residual, ms=0.0) -> dict:
    """Normalize one live solver sample for UI and persisted monitors."""
    primary = next(
        (
            value
            for value in metrics.values()
            if isinstance(value, dict) and "dB" in value
        ),
        None,
    )
    return {
        "step": int(step),
        "loss": None if loss is None else float(loss),
        "residual": float(residual),
        "ms": float(ms),
        "primary_dB": float(primary["dB"]) if primary else None,
        "Pin": float(metrics["Pin"]) if "Pin" in metrics else None,
    }


def starting_density(device: Device, seed=0, initial_rho=None) -> np.ndarray:
    """Return a validated fresh or restart density for one device topology."""
    if initial_rho is None:
        return np.asarray(init_rho(device, "half", seed), dtype=float)
    rho = np.asarray(initial_rho, dtype=float).reshape(-1)
    if rho.size != device.n_design:
        raise ValueError(
            f"restart has {rho.size} values; device requires "
            f"{device.n_design} design variables"
        )
    if not np.all(np.isfinite(rho)):
        raise ValueError("restart density must contain only finite values")
    return np.clip(rho, 0.0, 1.0)


def optimize_device(
    device: Device,
    steps=20,
    lr=0.12,
    seed=0,
    on_step=None,
    preview_interval=1,
    initial_rho=None,
):
    from adamantium.backend import using_mlx
    from adamantium.devices import metrics

    rho0 = starting_density(device, seed=seed, initial_rho=initial_rho)
    eps0, ez0, m0, r0 = solve_device(device, rho0, beta=2.0)
    if on_step:
        # no objective has been evaluated yet; 0.0 here would plant a
        # false point at the head of every objective trace
        on_step(0, None, rho0, eps0, ez0, m0, r0, 2.0, 0.0)

    if using_mlx():
        from adamantium.mlx_fdfd import residual as mlx_residual
        from adamantium.mlx_opt import adam as adam_mlx

        # measured dead end, do not revisit: a 5/8-resolution warm-start
        # stage (prolonged density, full or partial fine re-anneal) gave
        # better nominal but cost 0.6-0.9 dB of verified worst corner on
        # the 16-step bend; a true half grid stalls Jacobi-BiCGSTAB near
        # residual 0.4 because the operator turns indefinite below ~6
        # points per material wavelength
        def log_mlx(t, val, rho, eps, ez, beta, ms):
            if on_step is None:
                return
            met = metrics(device, ez)
            rel = mlx_residual(ez, device.src, eps, device.grid)
            on_step(t, val, rho, eps, ez, met, rel, beta, ms)

        rho, hist = adam_mlx(
            device,
            rho0,
            steps,
            lr=lr,
            log=log_mlx,
            log_interval=preview_interval,
        )
    else:
        def log(t, val, rho, beta):
            if on_step is None:
                return
            if t % max(1, int(preview_interval)) and t != steps:
                return
            eps, ez, met, rel = solve_device(device, rho, beta=beta)
            on_step(t, val, rho, eps, ez, met, rel, beta, 0.0)

        rho, hist = adam(loss_for(device), rho0, steps, lr=lr, log=log)
    eps, ez, met, rel = solve_device(device, rho, beta=16.0)
    binary, eps_f, ez_f, met_f, rel_f = fabricate(device, rho, beta=16.0)
    pack = {
        "rho": rho,
        "hist": hist,
        "eps": eps,
        "ez": ez,
        "metrics": met,
        "residual": rel,
        "binary": binary,
        "eps_fab": eps_f,
        "ez_fab": ez_f,
        "metrics_fab": met_f,
        "residual_fab": rel_f,
        "baseline": baseline(device)[2],
    }
    return pack


def write_verification(root, report: dict):
    """Write compact verification JSON and its dense Trust Field sidecar."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    evidence = deepcopy(report)
    trust = evidence.pop("trust", None)
    if trust is not None:
        np.save(root / "trust.npy", np.asarray(trust))
        evidence["trust_file"] = "trust.npy"
    path = root / "verification.json"
    path.write_text(json.dumps(evidence, indent=2, default=float) + "\n")
    return path, evidence


def write_design_evidence(
    root,
    spec,
    result: dict,
    artifacts: dict,
    *,
    verification: dict | None = None,
):
    """Materialize the portable field bundle shared by CLI and browser runs."""
    from adamantium import __version__

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "eps.npy", result["eps_fab"])
    np.save(root / "field.npy", result["ez_fab"])
    np.save(root / "mask.npy", result["binary"])
    evidence = {
        "product": "Adamantium",
        "stage": "beta",
        "version": __version__,
        "spec_id": spec.fingerprint,
        "spec": spec.to_dict(),
        "baseline": result["baseline"],
        "optimized": result["metrics"],
        "fabricated": result["metrics_fab"],
        "residual": result["residual_fab"],
        "objective": result["hist"],
        "verification": verification,
        "artifacts": deepcopy(artifacts),
    }
    path = root / "evidence.json"
    path.write_text(json.dumps(evidence, indent=2, default=float) + "\n")
    return path, json.loads(path.read_text())


def write_campaign(
    device: Device,
    result: dict,
    root="run",
    spec=None,
    monitor_rows=None,
):
    from adamantium.campaign import Campaign, default_probes, vtk_image, write_probe_csv
    from adamantium.sensor import error_metric, refine_fraction

    camp = Campaign(root)
    if spec is not None:
        camp.write_manifest(spec)
    ez = result["ez_fab"]
    eps = result["eps_fab"]
    camp.write_case(
        {
            "device": device.name,
            "nx": device.grid.nx,
            "ny": device.grid.ny,
            "dx": device.grid.dx,
            "wavelength": device.grid.wavelength,
            "backend": __import__("adamantium.backend", fromlist=["info"]).info(),
            "fabricated": result["metrics_fab"],
            "residual": result["residual_fab"],
        }
    )
    rows = monitor_rows or [
        monitor_row(
            index,
            loss,
            result["metrics_fab"],
            result["residual_fab"],
        )
        for index, loss in enumerate(result["hist"], start=1)
    ]
    for row in rows:
        camp.append_monitor_row(row)
    restart_path = camp.save_restart(
        len(result["hist"]), result["rho"], device.name, eps=eps
    )
    sensor = error_metric(ez, eps, device.grid)
    vtk_image(
        camp.volume / "adamantium.vol.vtk",
        device.grid,
        {"eps": eps, "Ez": ez, "sensor": sensor, "mask": result["binary"]},
    )
    probes = default_probes(device, ez)
    for pr in probes:
        write_probe_csv(camp.probes_dir / f"{pr['name']}.csv", pr)
    return {
        "root": str(camp.root),
        "refine_frac": refine_fraction(sensor),
        "sensor": sensor,
        "probes": probes,
        "monitor": camp.read_iter(),
        "monitor_path": str(camp.iter_path),
        "restart": str(restart_path),
        "vtk": str(camp.volume / "adamantium.vol.vtk"),
    }
