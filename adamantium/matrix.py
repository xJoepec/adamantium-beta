"""Deterministic local run matrices and aggregate campaign state."""

from __future__ import annotations

from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import threading
from typing import Callable
from uuid import uuid4

from adamantium.specs import DesignSpec, FabricationSpec, VerificationSpec


def run_duration_ms(run: dict) -> float | None:
    """Return end-to-end duration for a terminal run snapshot."""
    if run.get("state") not in {"done", "error", "stopped"}:
        return None
    try:
        started = datetime.fromisoformat(
            run["created_at"].replace("Z", "+00:00")
        )
        finished = datetime.fromisoformat(
            run.get("updated_at", run["created_at"]).replace("Z", "+00:00")
        )
    except (KeyError, TypeError, ValueError):
        return None
    return max(0.0, (finished - started).total_seconds() * 1000)


def _axis(payload, plural, singular, default, cast):
    raw = payload.get(plural, payload.get(singular, [default]))
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    elif not isinstance(raw, (list, tuple)):
        raw = [raw]
    if not raw:
        raise ValueError(f"{plural} must contain at least one value")
    values = []
    for item in raw:
        try:
            value = cast(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid value in {plural}: {item!r}") from exc
        if value not in values:
            values.append(value)
    return values


def expand_matrix(payload: dict, limit: int = 64) -> tuple[DesignSpec, ...]:
    """Expand normalized axes in stable device/wavelength/index/seed order."""
    devices = _axis(payload, "devices", "device", "bend", str)
    wavelengths = _axis(
        payload, "wavelengths", "wavelength", 1.55, float
    )
    core_indices = _axis(
        payload, "core_indices", "n_core", 2.8, float
    )
    seeds = _axis(payload, "seeds", "seed", 0, int)
    count = len(devices) * len(wavelengths) * len(core_indices) * len(seeds)
    if count > int(limit):
        raise ValueError(f"campaign expands to {count} cases; limit is {limit}")

    fabrication = FabricationSpec(
        min_feature_um=float(payload.get("min_feature_um", 0.10)),
        etch_bias_um=float(payload.get("etch_bias_um", 0.02)),
        index_delta=float(payload.get("index_delta", 0.02)),
    )
    verification = VerificationSpec(
        span_um=float(payload.get("span_um", 0.10)),
        points=int(payload.get("spectrum_points", 5)),
        residual_limit=float(payload.get("residual_limit", 2e-4)),
        crosscheck_jax=bool(payload.get("crosscheck_jax", True)),
    )
    common = {
        "steps": int(payload.get("steps", 16)),
        "learning_rate": float(
            payload.get("learning_rate", payload.get("lr", 0.12))
        ),
        "preview_interval": int(payload.get("preview_interval", 2)),
        "fabrication": fabrication,
        "verification": verification,
    }
    return tuple(
        DesignSpec(
            device=device,
            wavelength_um=wavelength,
            core_index=core_index,
            seed=seed,
            **common,
        )
        for device, wavelength, core_index, seed in product(
            devices, wavelengths, core_indices, seeds
        )
    )


def matrix_fingerprint(specs) -> str:
    payload = json.dumps(
        [spec.to_dict() for spec in specs],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def write_matrix_results(
    root,
    *,
    campaign_id: str,
    specs,
    rows,
    verify: bool,
) -> dict[str, Path]:
    """Persist one reproducible run database and its flat comparison table."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    specs = tuple(specs)
    rows = list(rows)
    manifest = {
        "product": "Adamantium",
        "stage": "beta",
        "campaign": campaign_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "verify": bool(verify),
        "case_count": len(specs),
        "matrix_id": matrix_fingerprint(specs),
        "specs": [spec.to_dict() for spec in specs],
    }
    results = {
        "product": "Adamantium",
        "stage": "beta",
        "campaign": campaign_id,
        "case_count": len(rows),
        "results": rows,
    }
    manifest_path = root / "manifest.json"
    json_path = root / "results.json"
    csv_path = root / "results.csv"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    json_path.write_text(json.dumps(results, indent=2, default=float) + "\n")
    fields = [
        "index",
        "spec_id",
        "device",
        "wavelength_um",
        "core_index",
        "seed",
        "state",
        "primary_dB",
        "loss",
        "residual",
        "duration_ms",
        "evidence",
        "error",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return {"manifest": manifest_path, "json": json_path, "csv": csv_path}


class CampaignStore:
    """Thread-safe campaign registry whose counts derive from child runs."""

    def __init__(self):
        self._campaigns: dict[str, dict] = {}
        self._lock = threading.RLock()

    def create(self, specs, *, verify=False) -> str:
        specs = tuple(specs)
        if not specs:
            raise ValueError("campaign requires at least one case")
        campaign_id = f"campaign-{uuid4().hex[:10]}"
        with self._lock:
            self._campaigns[campaign_id] = {
                "id": campaign_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "verify": bool(verify),
                "specs": [spec.to_dict() for spec in specs],
                "runs": [],
            }
        return campaign_id

    def attach(self, campaign_id: str, run_ids) -> None:
        run_ids = list(run_ids)
        with self._lock:
            campaign = self._campaigns.get(campaign_id)
            if campaign is None:
                raise KeyError("campaign not found")
            if len(run_ids) != len(campaign["specs"]):
                raise ValueError("campaign run count must match case count")
            campaign["runs"] = run_ids

    def get(self, campaign_id: str) -> dict | None:
        with self._lock:
            campaign = self._campaigns.get(campaign_id)
            return deepcopy(campaign) if campaign is not None else None

    def run_ids(self, campaign_id: str) -> list[str]:
        campaign = self.get(campaign_id)
        if campaign is None:
            raise KeyError("campaign not found")
        return list(campaign["runs"])

    def snapshot(
        self,
        campaign_id: str,
        lookup: Callable[[str], dict | None],
    ) -> dict:
        campaign = self.get(campaign_id)
        if campaign is None:
            raise KeyError("campaign not found")
        states = {key: 0 for key in ("queued", "running", "done", "error", "stopped")}
        results = []
        for index, spec in enumerate(campaign["specs"]):
            run_id = campaign["runs"][index] if index < len(campaign["runs"]) else None
            run = (lookup(run_id) if run_id else None) or {"state": "queued"}
            raw_state = run.get("state", "queued")
            if raw_state in {"preparing", "running", "writing", "verifying", "preview"}:
                state = "running"
            elif raw_state in states:
                state = raw_state
            else:
                state = "queued"
            states[state] += 1
            primary = next(
                (
                    value
                    for value in run.get("metrics", {}).values()
                    if isinstance(value, dict) and "dB" in value
                ),
                None,
            )
            results.append(
                {
                    "index": index,
                    "run": run_id,
                    "state": raw_state,
                    "phase": run.get("phase", "QUEUED"),
                    "device": spec["device"],
                    "wavelength_um": spec["wavelength_um"],
                    "core_index": spec["core_index"],
                    "seed": spec["seed"],
                    "progress": run.get("progress", 0.0),
                    "duration_ms": run_duration_ms(run),
                    "primary_dB": primary.get("dB") if primary else None,
                    "loss": run.get("loss"),
                    "residual": run.get("residual"),
                    "error": run.get("error"),
                }
            )
        if states["running"]:
            aggregate = "running"
        elif states["queued"]:
            aggregate = "queued"
        elif states["error"]:
            aggregate = "complete_with_errors"
        elif states["stopped"] and not states["done"]:
            aggregate = "stopped"
        else:
            aggregate = "done"
        return {
            "id": campaign["id"],
            "created_at": campaign["created_at"],
            "verify": campaign["verify"],
            "case_count": len(campaign["specs"]),
            "state": aggregate,
            "counts": states,
            "results": results,
        }
