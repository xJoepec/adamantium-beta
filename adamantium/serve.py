"""Local design bench. python -m adamantium serve"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import mimetypes
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse
from uuid import uuid4

import numpy as np

from adamantium import __version__
from adamantium.backend import info
from adamantium.matrix import CampaignStore, expand_matrix, run_duration_ms
from adamantium.run import (
    baseline,
    build_from_spec,
    monitor_row,
    optimize_device,
    write_design_evidence,
)
from adamantium.specs import DesignSpec, FabricationSpec, VerificationSpec

def find_web_root(package_file=__file__, prefix=sys.prefix) -> Path:
    """Locate workbench assets in a checkout or an installed wheel."""
    candidates = (
        Path(package_file).resolve().parent.parent / "web",
        Path(prefix).resolve() / "share" / "adamantium" / "web",
    )
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate
    raise RuntimeError("Adamantium web assets are missing from this installation")


WEB = find_web_root()


class RunStore:
    """Thread-safe local run registry with isolated cancellation state."""

    def __init__(self):
        self._runs: dict[str, dict] = {}
        self._active: str | None = None
        self._lock = threading.RLock()

    def create(
        self,
        spec: DesignSpec,
        *,
        parent: str | None = None,
        campaign: str | None = None,
    ) -> str:
        run_id = f"{spec.device}-{spec.fingerprint}-{uuid4().hex[:6]}"
        with self._lock:
            self._runs[run_id] = {
                "id": run_id,
                "state": "queued",
                "step": 0,
                "stop": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "spec": spec.to_dict(),
                "hist": [],
                "parent": parent,
                "campaign": campaign,
            }
            self._active = run_id
        return run_id

    def update(self, run_id: str, **values) -> None:
        with self._lock:
            values.setdefault("updated_at", datetime.now(timezone.utc).isoformat())
            self._runs[run_id].update(values)

    def list(self) -> list[dict]:
        """Return compact newest-first rows safe for frequent UI polling."""
        with self._lock:
            runs = reversed(tuple(self._runs.values()))
            rows = []
            for run in runs:
                spec = run.get("spec", {})
                primary = next(
                    (
                        value
                        for value in run.get("metrics", {}).values()
                        if isinstance(value, dict) and "dB" in value
                    ),
                    None,
                )
                verification = run.get("verification") or {}
                confidence = (verification.get("summary") or {}).get(
                    "confidence"
                )
                if confidence is None and run.get("state") == "done":
                    confidence = (
                        "verified"
                        if run.get("phase") == "VERIFIED"
                        else "designed"
                    )
                rows.append(
                    {
                        "id": run["id"],
                        "state": run.get("state", "queued"),
                        "phase": run.get("phase", "QUEUED"),
                        "created_at": run.get("created_at"),
                        "updated_at": run.get("updated_at", run.get("created_at")),
                        "device": spec.get("device"),
                        "wavelength_um": spec.get("wavelength_um"),
                        "core_index": spec.get("core_index"),
                        "steps": spec.get("steps"),
                        "step": run.get("step", 0),
                        "progress": run.get("progress", 0.0),
                        "primary_dB": primary.get("dB") if primary else None,
                        "loss": run.get("loss"),
                        "residual": run.get("residual"),
                        "ms_step": run.get("ms_step"),
                        "duration_ms": run_duration_ms(run),
                        "confidence": confidence,
                        "parent": run.get("parent"),
                        "campaign": run.get("campaign"),
                        "error": run.get("error"),
                    }
                )
            return deepcopy(rows)

    def snapshot(self, run_id: str | None = None) -> dict:
        with self._lock:
            target = run_id or self._active
            if target is None or target not in self._runs:
                return {"state": "idle"}
            return deepcopy(self._runs[target])

    def cancel(self, run_id: str | None = None) -> None:
        with self._lock:
            target = run_id or self._active
            if target in self._runs:
                self._runs[target]["stop"] = True

    def should_stop(self, run_id: str) -> bool:
        with self._lock:
            return bool(self._runs.get(run_id, {}).get("stop"))


RUNS = RunStore()
CAMPAIGNS = CampaignStore()
EXECUTION_LOCK = threading.Lock()


def _safe_artifact(root: Path, candidate) -> Path | None:
    if not candidate:
        return None
    try:
        path = Path(candidate).resolve()
        if not path.is_file() or not path.is_relative_to(root):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return path


def artifact_manifest(snapshot: dict) -> dict:
    """Build the only allow-list accepted by the artifact download route."""
    artifact = snapshot.get("artifact") or {}
    root_value = artifact.get("root")
    if not root_value:
        return {"run": snapshot.get("id"), "items": []}
    try:
        root = Path(root_value).resolve()
    except (OSError, RuntimeError, ValueError):
        return {"run": snapshot.get("id"), "items": []}
    if not root.is_dir():
        return {"run": snapshot.get("id"), "items": []}

    candidates = [
        ("vtk", "ParaView volume", artifact.get("vtk")),
        ("monitor", "iteration monitor", artifact.get("monitor")),
        ("restart", "restart density", artifact.get("restart")),
        ("verification", "verification evidence", artifact.get("verification")),
        ("manifest", "run manifest", root / "manifest.json"),
        ("case", "solver case", root / "case.json"),
        ("evidence", "design evidence", root / "evidence.json"),
        ("epsilon", "fabricated permittivity", root / "eps.npy"),
        ("field", "complex field", root / "field.npy"),
        ("mask", "fabricated mask", root / "mask.npy"),
    ]
    probes = root / "probes"
    if probes.is_dir():
        for path in sorted(probes.glob("*.csv")):
            candidates.append((f"probe-{path.stem}", f"{path.stem} probe", path))

    items = []
    for key, label, candidate in candidates:
        path = _safe_artifact(root, candidate)
        if path is None:
            continue
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        items.append(
            {
                "key": key,
                "label": label,
                "filename": path.name,
                "bytes": path.stat().st_size,
                "mime": mime,
                "download_url": (
                    f"/api/v1/download?run={quote(str(snapshot.get('id', '')))}"
                    f"&artifact={quote(key)}"
                ),
            }
        )
    return {"run": snapshot.get("id"), "items": items}


def artifact_path(snapshot: dict, key: str) -> tuple[Path, dict]:
    manifest = artifact_manifest(snapshot)
    item = next((row for row in manifest["items"] if row["key"] == key), None)
    if item is None:
        raise KeyError("unknown artifact")
    root = Path(snapshot["artifact"]["root"]).resolve()
    candidates = {
        row["key"]: row for row in manifest["items"]
    }
    selected = candidates[key]
    # The filename is safe only after manifest construction proved containment.
    matches = [path for path in root.rglob(selected["filename"]) if path.is_file()]
    for path in matches:
        resolved = path.resolve()
        if resolved.is_relative_to(root):
            return resolved, selected
    raise KeyError("unknown artifact")


def resume_spec(snapshot: dict, body: dict) -> DesignSpec:
    """Create an immutable child contract for additional optimization steps."""
    if snapshot.get("state") not in {"done", "stopped"}:
        raise ValueError("only completed or stopped runs can be resumed")
    if not (snapshot.get("artifact") or {}).get("restart"):
        raise ValueError("run does not have a restart artifact")
    try:
        additional_steps = int(body.get("additional_steps", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("additional_steps must be a positive integer") from exc
    if not 1 <= additional_steps <= 5000:
        raise ValueError("additional_steps must be between 1 and 5000")
    try:
        original = DesignSpec.from_dict(snapshot["spec"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("run does not contain a valid design spec") from exc
    try:
        learning_rate = float(
            body.get("learning_rate", original.learning_rate)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("learning_rate must be positive") from exc
    return replace(
        original,
        steps=additional_steps,
        learning_rate=learning_rate,
    )


def load_restart_density(snapshot: dict) -> np.ndarray:
    """Load rho only through the safe artifact manifest boundary."""
    try:
        path, _ = artifact_path(snapshot, "restart")
    except KeyError as exc:
        raise ValueError("run does not have a readable restart artifact") from exc
    try:
        with np.load(path, allow_pickle=False) as data:
            if "rho" not in data:
                raise ValueError("restart artifact does not contain rho")
            rho = np.asarray(data["rho"], dtype=float).reshape(-1).copy()
    except OSError as exc:
        raise ValueError("restart artifact could not be read") from exc
    if not np.all(np.isfinite(rho)):
        raise ValueError("restart density must contain only finite values")
    return rho


DEVICES = [
    {
        "id": "bend",
        "label": "90° bend",
        "eyebrow": "ROUTING",
        "blurb": "Turn a guided mode through a compact corner with minimum insertion loss.",
    },
    {
        "id": "splitter",
        "label": "1×2 splitter",
        "eyebrow": "BALANCE",
        "blurb": "Divide incident power evenly; the ideal target is −3.01 dB per arm.",
    },
    {
        "id": "lens",
        "label": "planar lens",
        "eyebrow": "FOCUSING",
        "blurb": "Shape a free-space wavefront and maximize downstream flux.",
    },
    {
        "id": "cloak",
        "label": "dielectric cloak",
        "eyebrow": "SCATTERING",
        "blurb": "Recover downstream power around a high-permittivity obstacle.",
    },
]


def spec_from_payload(body: dict) -> DesignSpec:
    """Normalize the browser/HTTP payload into the canonical run contract."""
    return DesignSpec(
        device=str(body.get("device", "bend")),
        wavelength_um=float(body.get("wavelength", 1.55)),
        core_index=float(body.get("n_core", 2.8)),
        steps=int(body.get("steps", 24)),
        learning_rate=float(body.get("lr", 0.12)),
        seed=int(body.get("seed", 0)),
        preview_interval=int(body.get("preview_interval", 2)),
        fabrication=FabricationSpec(
            min_feature_um=float(body.get("min_feature_um", 0.10)),
            etch_bias_um=float(body.get("etch_bias_um", 0.02)),
            index_delta=float(body.get("index_delta", 0.02)),
        ),
        verification=VerificationSpec(
            span_um=float(body.get("span_um", 0.10)),
            points=int(body.get("spectrum_points", 5)),
            residual_limit=float(body.get("residual_limit", 2e-4)),
            crosscheck_jax=bool(body.get("crosscheck_jax", True)),
        ),
    )


def verification_requested(body: dict) -> bool:
    """Interactive runs stay fast unless strict verification is selected."""
    return body.get("verify") is True


def _down(a, n=80):
    a = np.asarray(a)
    sx = max(1, a.shape[0] // n)
    sy = max(1, a.shape[1] // n)
    return a[::sx, ::sy]


def _pack_eps(eps, lo, hi):
    x = (np.asarray(eps) - lo) / max(hi - lo, 1e-9)
    return np.clip(x, 0, 1).tolist()


def _pack_field(ez):
    values = np.asarray(ez)
    mag = np.abs(values)
    m = float(np.max(mag)) or 1.0
    phase = np.angle(values) / np.pi
    return (mag / m).tolist(), phase.tolist(), m


def _pack_port(port):
    axis, index, sign, start, stop = port
    return {
        "axis": axis,
        "index": int(index),
        "sign": int(sign),
        "start": int(start),
        "stop": int(stop),
    }


def _field_product(label, unit, palette, values, *, available=True, reason=""):
    """Describe one inspectable scalar product without breaking legacy keys."""
    return {
        "label": label,
        "unit": unit,
        "palette": palette,
        "available": bool(available),
        "reason": reason,
        "values": values if available else None,
    }


def attach_optional_fields(frame, *, binary=None, sensor=None, trust=None):
    """Attach stable layer descriptors, including useful unavailable states."""
    fields = frame.setdefault("fields", {})

    def packed(value):
        return _down(np.asarray(value, dtype=float)).tolist()

    fields["binary"] = _field_product(
        "fabricated mask",
        "binary",
        "material",
        packed(binary) if binary is not None else None,
        available=binary is not None,
        reason="" if binary is not None else "available after a completed design",
    )
    fields["sensor"] = _field_product(
        "residual sensor",
        "relative",
        "sensor",
        packed(sensor) if sensor is not None else None,
        available=sensor is not None,
        reason="" if sensor is not None else "available after a completed design",
    )
    fields["trust"] = _field_product(
        "Trust Field",
        "goal-weighted",
        "trust",
        packed(trust) if trust is not None else None,
        available=trust is not None,
        reason="" if trust is not None else "available after strict verification",
    )
    return frame


def _bilinear(values: np.ndarray, x_index: float, y_index: float) -> float:
    x0 = int(np.floor(x_index))
    y0 = int(np.floor(y_index))
    x1 = min(x0 + 1, values.shape[0] - 1)
    y1 = min(y0 + 1, values.shape[1] - 1)
    tx = x_index - x0
    ty = y_index - y0
    return float(
        (1 - tx) * (1 - ty) * values[x0, y0]
        + tx * (1 - ty) * values[x1, y0]
        + (1 - tx) * ty * values[x0, y1]
        + tx * ty * values[x1, y1]
    )


def sample_packed_line(field, phase, grid, start, stop, samples=96):
    """Sample packed browser fields along a physical line in micrometres."""
    magnitude = np.asarray(field, dtype=float)
    phase_values = np.asarray(phase, dtype=float)
    if magnitude.ndim != 2 or magnitude.shape != phase_values.shape:
        raise ValueError("field and phase must be matching 2D arrays")
    if magnitude.shape[0] < 2 or magnitude.shape[1] < 2:
        raise ValueError("field must contain at least a 2×2 grid")
    try:
        start_xy = np.asarray(start, dtype=float)
        stop_xy = np.asarray(stop, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("probe endpoints must be numeric x/y pairs") from exc
    if start_xy.shape != (2,) or stop_xy.shape != (2,):
        raise ValueError("probe endpoints must be x/y pairs")
    if not np.all(np.isfinite(start_xy)) or not np.all(np.isfinite(stop_xy)):
        raise ValueError("probe endpoints must be finite")
    samples = int(samples)
    if not 2 <= samples <= 512:
        raise ValueError("probe samples must be between 2 and 512")

    dx = float(grid.get("dx_um", 0.0))
    if dx <= 0:
        raise ValueError("grid spacing must be positive")
    grid_nx = int(grid.get("nx", magnitude.shape[0]))
    grid_ny = int(grid.get("ny", magnitude.shape[1]))
    max_x = float(grid.get("width_um", grid_nx * dx)) - dx
    max_y = float(grid.get("height_um", grid_ny * dx)) - dx
    if max_x <= 0 or max_y <= 0:
        raise ValueError("grid domain must be positive")
    endpoints = np.vstack((start_xy, stop_xy))
    if (
        np.any(endpoints < 0)
        or np.any(endpoints[:, 0] > max_x)
        or np.any(endpoints[:, 1] > max_y)
    ):
        raise ValueError("probe endpoints must lie inside the grid domain")

    xs = np.linspace(start_xy[0], stop_xy[0], samples)
    ys = np.linspace(start_xy[1], stop_xy[1], samples)
    xi = xs / max_x * (magnitude.shape[0] - 1)
    yi = ys / max_y * (magnitude.shape[1] - 1)
    sampled_magnitude = [
        _bilinear(magnitude, float(x), float(y)) for x, y in zip(xi, yi)
    ]
    sampled_phase = [
        _bilinear(phase_values, float(x), float(y)) for x, y in zip(xi, yi)
    ]
    distance = np.hypot(xs - xs[0], ys - ys[0])
    return {
        "s_um": distance.tolist(),
        "x_um": xs.tolist(),
        "y_um": ys.tolist(),
        "magnitude": sampled_magnitude,
        "phase": sampled_phase,
        "phase_unit": "π rad",
    }


def probe_from_snapshot(snapshot: dict, body: dict) -> dict:
    """Validate one immutable run snapshot and produce a physical probe."""
    fields = snapshot.get("fields") or {}
    magnitude = (fields.get("field_abs") or {}).get("values")
    phase = (fields.get("field_phase") or {}).get("values")
    if magnitude is None:
        magnitude = snapshot.get("field")
    if phase is None and isinstance(snapshot.get("phase"), list):
        phase = snapshot["phase"]
    if magnitude is None or phase is None:
        raise ValueError("run does not have a materialized field")
    trace = sample_packed_line(
        magnitude,
        phase,
        snapshot.get("grid", {}),
        body.get("start"),
        body.get("stop"),
        body.get("samples", 96),
    )
    return {"run": snapshot.get("id"), "trace": trace}


def _frame(device, step, loss, eps, ez, met, rel, beta, extra=None):
    mag, phase, peak = _pack_field(_down(ez))
    packed_eps = _pack_eps(_down(eps), device.lo, device.hi)
    body = {
        "step": step,
        "loss": loss,
        "beta": beta,
        "residual": rel,
        "metrics": met,
        "eps": packed_eps,
        "field": mag,
        "phase": phase,
        "fields": {
            "epsilon": _field_product(
                "material", "normalized", "material", packed_eps
            ),
            "field_abs": _field_product(
                "|Ez|", "normalized", "field", mag
            ),
            "field_phase": _field_product(
                "phase", "π rad", "phase", phase
            ),
        },
        "peak": peak,
        "nx": int(np.asarray(eps).shape[0]),
        "ny": int(np.asarray(eps).shape[1]),
        "dx": device.grid.dx,
        "wavelength": device.grid.wavelength,
        "device": device.name,
        "notes": device.notes,
        "backend": info(),
        "grid": {
            "nx": device.grid.nx,
            "ny": device.grid.ny,
            "dx_um": device.grid.dx,
            "width_um": device.grid.lx,
            "height_um": device.grid.ly,
            "npml": device.grid.npml,
        },
        "ports": {
            "in": _pack_port(device.in_port),
            **{
                name: _pack_port(port)
                for name, port in device.out_ports.items()
            },
        },
    }
    if extra:
        body.update(extra)
    return attach_optional_fields(body)


def submit_run(
    spec: DesignSpec,
    *,
    should_verify: bool = False,
    initial_rho=None,
    parent: str | None = None,
    campaign: str | None = None,
) -> str:
    """Create and asynchronously execute one serialized local design run."""
    run_id = RUNS.create(spec, parent=parent, campaign=campaign)
    RUNS.update(run_id, state="queued", phase="WAITING FOR METAL")

    def work():
        try:
            with EXECUTION_LOCK:
                if RUNS.should_stop(run_id):
                    RUNS.update(run_id, state="stopped", phase="CANCELLED")
                    return
                RUNS.update(run_id, state="preparing", phase="PRIMAL")
                device = build_from_spec(spec)
                empty = baseline(device)
                history = []

                def on_step(t, val, rho, eps, ez, met, rel, beta, ms=0.0):
                    if RUNS.should_stop(run_id):
                        raise KeyboardInterrupt
                    frame = _frame(device, t, val, eps, ez, met, rel, beta)
                    frame["state"] = "running"
                    frame["phase"] = "ADJOINT DESCENT"
                    frame["baseline"] = empty[2]
                    frame["ms_step"] = ms
                    frame["progress"] = t / spec.steps
                    frame["eta_seconds"] = max(
                        0.0, (spec.steps - t) * ms / 1e3
                    )
                    history.append(monitor_row(t, val, met, rel, ms))
                    frame["hist"] = history[-240:]
                    RUNS.update(run_id, **frame)

                result = optimize_device(
                    device,
                    steps=spec.steps,
                    lr=spec.learning_rate,
                    seed=spec.seed,
                    on_step=on_step,
                    preview_interval=spec.preview_interval,
                    initial_rho=initial_rho,
                )
                frame = _frame(
                    device,
                    spec.steps,
                    result["hist"][-1] if result["hist"] else 0.0,
                    result["eps_fab"],
                    result["ez_fab"],
                    result["metrics_fab"],
                    result["residual_fab"],
                    16.0,
                )
                frame["state"] = "verifying" if should_verify else "writing"
                frame["phase"] = (
                    "ROBUSTNESS ENVELOPE"
                    if should_verify
                    else "WRITING ARTIFACTS"
                )
                frame["progress"] = 1.0
                frame["baseline"] = result["baseline"]
                frame["metrics_opt"] = result["metrics"]
                final_row = monitor_row(
                    spec.steps,
                    result["hist"][-1] if result["hist"] else 0.0,
                    result["metrics_fab"],
                    result["residual_fab"],
                    history[-1]["ms"] if history else 0.0,
                )
                if history and history[-1]["step"] == spec.steps:
                    history[-1] = final_row
                else:
                    history.append(final_row)
                frame["hist"] = history[-240:]
                frame["binary"] = _down(result["binary"]).tolist()
                from adamantium.sensor import error_metric

                sensor = error_metric(
                    result["ez_fab"], result["eps_fab"], device.grid
                )
                attach_optional_fields(
                    frame, binary=result["binary"], sensor=sensor
                )
                RUNS.update(run_id, **frame)

                from adamantium.run import write_campaign

                artifact = write_campaign(
                    device,
                    result,
                    root=Path("runs") / run_id,
                    spec=spec,
                    monitor_rows=history,
                )
                artifact_summary = {
                    "root": artifact["root"],
                    "vtk": artifact["vtk"],
                    "monitor": artifact["monitor_path"],
                    "restart": artifact["restart"],
                    "refine_fraction": artifact["refine_frac"],
                }
                verification_evidence = None
                completion = {
                    "state": "done",
                    "phase": "DESIGNED",
                    "artifact": artifact_summary,
                }
                if should_verify:
                    from adamantium.run import write_verification
                    from adamantium.verify import verify_design

                    verification = verify_design(
                        device,
                        result["binary"],
                        fabrication=spec.fabrication,
                        verification=spec.verification,
                    )
                    verification_path, verification_evidence = write_verification(
                        artifact["root"], verification
                    )
                    artifact_summary["verification"] = str(verification_path)
                    if isinstance(verification.get("trust"), np.ndarray):
                        trust = verification["trust"]
                        verification["trust"] = _down(trust).tolist()
                        attach_optional_fields(
                            frame,
                            binary=result["binary"],
                            sensor=sensor,
                            trust=trust,
                        )
                    completion.update(
                        phase="VERIFIED",
                        verification=verification,
                        fields=frame["fields"],
                    )
                write_design_evidence(
                    artifact["root"],
                    spec,
                    result,
                    artifact_summary,
                    verification=verification_evidence,
                )
                RUNS.update(run_id, **completion)
        except KeyboardInterrupt:
            RUNS.update(run_id, state="stopped", phase="CANCELLED")
        except Exception as exc:
            RUNS.update(run_id, state="error", phase="FAILED", error=str(exc))

    threading.Thread(target=work, daemon=True).start()
    return run_id


def launch_campaign(
    body: dict,
    *,
    campaign_store=None,
    submitter=None,
    lookup=None,
) -> dict:
    """Expand, register, and submit one complete local run matrix."""
    store = campaign_store or CAMPAIGNS
    submit = submitter or submit_run
    run_lookup = lookup or RUNS.snapshot
    specs = expand_matrix(body, limit=64)
    should_verify = verification_requested(body)
    campaign_id = store.create(specs, verify=should_verify)
    run_ids = [
        submit(
            spec,
            should_verify=should_verify,
            campaign=campaign_id,
        )
        for spec in specs
    ]
    store.attach(campaign_id, run_ids)
    return store.snapshot(campaign_id, run_lookup)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def log_message(self, fmt, *args):
        print("[adamantium]", args[0] if args else fmt)

    def _json(self, code, obj):
        data = json.dumps(obj, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path in {"/api/runs", "/api/v1/runs"}:
            return self._json(200, {"runs": RUNS.list()})
        if path in {"/api/campaign", "/api/v1/campaign"}:
            campaign_id = query.get("campaign", [None])[0]
            try:
                snapshot = CAMPAIGNS.snapshot(campaign_id, RUNS.snapshot)
            except KeyError:
                return self._json(
                    404, {"state": "error", "error": "campaign not found"}
                )
            return self._json(200, snapshot)
        if path in {"/api/status", "/api/v1/status"}:
            return self._json(200, RUNS.snapshot(query.get("run", [None])[0]))
        if path in {"/api/artifacts", "/api/v1/artifacts"}:
            run_id = query.get("run", [None])[0]
            snapshot = RUNS.snapshot(run_id)
            if not run_id or snapshot.get("id") != run_id:
                return self._json(404, {"state": "error", "error": "run not found"})
            return self._json(200, artifact_manifest(snapshot))
        if path in {"/api/download", "/api/v1/download"}:
            run_id = query.get("run", [None])[0]
            key = query.get("artifact", [None])[0]
            snapshot = RUNS.snapshot(run_id)
            if not run_id or snapshot.get("id") != run_id:
                return self._json(404, {"state": "error", "error": "run not found"})
            try:
                selected, item = artifact_path(snapshot, key or "")
            except KeyError as exc:
                return self._json(404, {"state": "error", "error": str(exc.args[0])})
            self.send_response(200)
            self.send_header("Content-Type", item["mime"])
            self.send_header(
                "Content-Disposition", f'attachment; filename="{item["filename"]}"'
            )
            self.send_header("Content-Length", str(item["bytes"]))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with selected.open("rb") as source:
                while chunk := source.read(64 * 1024):
                    self.wfile.write(chunk)
            return None
        if path in {"/api/backend", "/api/v1/backend"}:
            return self._json(200, info())
        if path in {"/api/devices", "/api/v1/devices"}:
            return self._json(200, {"devices": DEVICES})
        if path in {"/api/meta", "/api/v1/meta"}:
            return self._json(
                200,
                {
                    "product": "Adamantium",
                    "stage": "beta",
                    "version": __version__,
                    "backend": info(),
                    "capabilities": [
                        "implicit adjoint",
                        "fabrication corners",
                        "spectral verification",
                        "trust field",
                        "restart artifacts",
                        "run databases",
                        "physical probes",
                    ],
                    "devices": DEVICES,
                },
            )
        if path == "/":
            self.path = "/index.html"
        return SimpleHTTPRequestHandler.do_GET(self)

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError as exc:
            return self._json(400, {"state": "error", "error": str(exc)})
        if path in {"/api/preview", "/api/v1/preview"}:
            return self._preview(body)
        if path in {"/api/run", "/api/v1/run"}:
            return self._run(body)
        if path in {"/api/campaign", "/api/v1/campaign"}:
            if body.get("action") == "stop":
                campaign_id = body.get("campaign")
                try:
                    for run_id in CAMPAIGNS.run_ids(campaign_id):
                        if RUNS.snapshot(run_id).get("state") == "queued":
                            RUNS.cancel(run_id)
                    return self._json(
                        200,
                        CAMPAIGNS.snapshot(campaign_id, RUNS.snapshot),
                    )
                except KeyError:
                    return self._json(
                        404,
                        {"state": "error", "error": "campaign not found"},
                    )
            try:
                return self._json(202, launch_campaign(body))
            except (TypeError, ValueError) as exc:
                return self._json(
                    400, {"state": "error", "error": str(exc)}
                )
        if path in {"/api/resume", "/api/v1/resume"}:
            parent_id = body.get("run")
            parent = RUNS.snapshot(parent_id)
            if not parent_id or parent.get("id") != parent_id:
                return self._json(
                    404, {"state": "error", "error": "run not found"}
                )
            try:
                spec = resume_spec(parent, body)
                rho = load_restart_density(parent)
                run_id = submit_run(
                    spec,
                    should_verify=verification_requested(body),
                    initial_rho=rho,
                    parent=parent_id,
                )
            except (TypeError, ValueError) as exc:
                return self._json(
                    400, {"state": "error", "error": str(exc)}
                )
            return self._json(202, RUNS.snapshot(run_id))
        if path in {"/api/stop", "/api/v1/stop"}:
            RUNS.cancel(body.get("run"))
            return self._json(200, {"ok": True})
        if path in {"/api/probe", "/api/v1/probe"}:
            snapshot = RUNS.snapshot(body.get("run"))
            try:
                return self._json(200, probe_from_snapshot(snapshot, body))
            except (TypeError, ValueError) as exc:
                return self._json(400, {"state": "error", "error": str(exc)})
        return self._json(404, {"error": "not found"})

    def _preview(self, body):
        try:
            spec = spec_from_payload(body)
            run_id = RUNS.create(spec)
            RUNS.update(run_id, state="preparing", phase="PRIMAL")
            device = build_from_spec(spec)
            eps, ez, met, rel = baseline(device)
        except Exception as e:
            return self._json(400, {"state": "error", "error": str(e)})
        frame = _frame(
            device,
            0,
            0.0,
            eps,
            ez,
            met,
            rel,
            2.0,
            extra={"state": "preview", "phase": "AS-DRAWN"},
        )
        RUNS.update(run_id, **frame)
        return self._json(200, RUNS.snapshot(run_id))

    def _run(self, body):
        try:
            spec = spec_from_payload(body)
        except (TypeError, ValueError) as exc:
            return self._json(400, {"state": "error", "error": str(exc)})
        run_id = submit_run(spec, should_verify=verification_requested(body))
        return self._json(202, RUNS.snapshot(run_id))


def main(host="127.0.0.1", port=8765):
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"Adamantium beta workbench  http://{host}:{port}")
    httpd.serve_forever()
