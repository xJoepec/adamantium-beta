"""LAVA-style campaign layout: monitor, restart, volume, probes.

LAVA writes monitor/*.iter, restart dumps, volume CGNS, and line probes.
We do the same jobs in Maxwell: a run directory you can restart, plot,
and open in ParaView.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import platform
from pathlib import Path

import numpy as np

from adamantium.backend import info
from adamantium.fdfd import Grid


class Campaign:
    def __init__(self, root: Path | str = "run"):
        self.root = Path(root)
        self.monitor = self.root / "monitor"
        self.restart = self.root / "restart"
        self.volume = self.root / "volume"
        self.probes_dir = self.root / "probes"
        for p in (self.monitor, self.restart, self.volume, self.probes_dir):
            p.mkdir(parents=True, exist_ok=True)
        self.iter_path = self.monitor / "adamantium.data.iter"
        if not self.iter_path.exists():
            self.iter_path.write_text(
                "# step  loss  residual  ms  T_dB  Pin  backend\n"
            )

    def append_iter(self, step, loss, residual, ms, metrics, extra=""):
        ports = [v for v in metrics.values() if isinstance(v, dict) and "dB" in v]
        tdb = ports[0]["dB"] if ports else float("nan")
        pin = metrics.get("Pin", float("nan"))
        self.append_monitor_row(
            {
                "step": step,
                "loss": loss,
                "residual": residual,
                "ms": ms,
                "primary_dB": tdb,
                "Pin": pin,
                "backend": info()["name"],
            },
            extra=extra,
        )

    def append_monitor_row(self, row: dict, extra=""):
        """Append one observed monitor sample without replacing its metrics."""
        backend = row.get("backend") or info()["name"]
        primary = row.get("primary_dB")
        pin = row.get("Pin")
        line = (
            f"{int(row['step']):6d}  "
            f"{float('nan') if row['loss'] is None else float(row['loss']): >13.6e}  "
            f"{float(row['residual']): .4e}  {float(row.get('ms', 0.0)):8.1f}  "
            f"{float('nan') if primary is None else float(primary):8.3f}  "
            f"{float('nan') if pin is None else float(pin): .4e}  {backend}"
            f"{' ' + extra if extra else ''}\n"
        )
        with self.iter_path.open("a") as f:
            f.write(line)

    def read_iter(self) -> list[dict]:
        rows = []
        for line in self.iter_path.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            rows.append(
                {
                    "step": int(p[0]),
                    "loss": float(p[1]),
                    "residual": float(p[2]),
                    "ms": float(p[3]),
                    "T_dB": float(p[4]),
                    "Pin": float(p[5]),
                    "backend": p[6] if len(p) > 6 else "",
                }
            )
        return rows

    def save_restart(self, step, rho, device_name, **meta):
        path = self.restart / f"adamantium_restart.{int(step):06d}.npz"
        np.savez(path, step=step, rho=np.asarray(rho), device=device_name, **{k: np.asarray(v) if not isinstance(v, str) else v for k, v in meta.items()})
        latest = self.restart / "latest.npz"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(path.name)
        return path

    def load_restart(self, path=None):
        path = Path(path) if path else self.restart / "latest.npz"
        if not path.exists():
            return None
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}

    def write_case(self, deck: dict):
        p = self.root / "case.json"
        p.write_text(json.dumps(deck, indent=2, default=float))
        return p

    def write_manifest(self, spec, **extra):
        from adamantium import __version__

        manifest = {
            "product": "Adamantium",
            "version": __version__,
            "stage": "beta",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "spec_id": spec.fingerprint,
            "spec": spec.to_dict(),
            "compute": {
                "backend": info(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            **extra,
        }
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, default=float))
        return path


def auto_dx(wavelength: float, n_max: float, ppw: float = 16.0) -> float:
    """LAVA-style target cell size from a points-per-wavelength request."""
    return float(wavelength) / (float(ppw) * max(float(n_max), 1.0))


def vtk_image(path: Path, grid: Grid, fields: dict[str, np.ndarray]):
    """Write a rectilinear VTK image ParaView can open."""
    path = Path(path)
    nx, ny = grid.nx, grid.ny
    dx = grid.dx
    lines = [
        "# vtk DataFile Version 3.0",
        "Adamantium volume",
        "ASCII",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {nx} {ny} 1",
        "ORIGIN 0 0 0",
        f"SPACING {dx} {dx} {dx}",
        f"POINT_DATA {nx * ny}",
    ]
    for name, arr in fields.items():
        a = np.asarray(arr)
        if np.iscomplexobj(a):
            mag = np.abs(a).T.ravel(order="C")
            re = np.real(a).T.ravel(order="C")
            im = np.imag(a).T.ravel(order="C")
            lines += _vtk_scalar(f"{name}_abs", mag)
            lines += _vtk_scalar(f"{name}_re", re)
            lines += _vtk_scalar(f"{name}_im", im)
        else:
            lines += _vtk_scalar(name, np.asarray(a, dtype=float).T.ravel(order="C"))
    path.write_text("\n".join(lines) + "\n")
    return path


def _vtk_scalar(name, flat):
    out = [f"SCALARS {name} float 1", "LOOKUP_TABLE default"]
    out.extend(f"{float(v):.8e}" for v in flat)
    return out


def line_probe(ez, grid: Grid, x0, y0, x1, y1, n=80) -> dict:
    """Sample |Ez| and arg(Ez) along a line. LAVA plotLineProbe analog."""
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    ez = np.asarray(ez)
    ix = np.clip((xs / grid.dx).astype(int), 0, grid.nx - 1)
    iy = np.clip((ys / grid.dx).astype(int), 0, grid.ny - 1)
    samp = ez[ix, iy]
    s = np.hypot(xs - x0, ys - y0)
    return {
        "s": s.tolist(),
        "x": xs.tolist(),
        "y": ys.tolist(),
        "abs": np.abs(samp).tolist(),
        "phase": np.angle(samp).tolist(),
    }


def default_probes(device, ez) -> list[dict]:
    """One line along each waveguide port, plus a domain diagonal."""
    g = device.grid
    dx = g.dx
    out = []
    for name, port in {"in": device.in_port, **device.out_ports}.items():
        axis, idx, _sign, a, b = port
        mid = 0.5 * (a + b) * dx
        if axis == "x":
            x = idx * dx
            pr = line_probe(ez, g, x, a * dx, x, b * dx)
        else:
            y = idx * dx
            pr = line_probe(ez, g, a * dx, y, b * dx, y)
        pr["name"] = name
        out.append(pr)
    return out


def write_probe_csv(path: Path, probe: dict):
    path = Path(path)
    with path.open("w") as f:
        f.write("s,x,y,abs,phase\n")
        for i in range(len(probe["s"])):
            f.write(
                f"{probe['s'][i]:.8e},{probe['x'][i]:.8e},{probe['y'][i]:.8e},"
                f"{probe['abs'][i]:.8e},{probe['phase'][i]:.8e}\n"
            )
    return path
