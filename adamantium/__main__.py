"""Adamantium command-line instrument."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from adamantium import __version__
from adamantium.run import (
    build_from_spec,
    monitor_row,
    optimize_device,
    write_campaign,
    write_design_evidence,
    write_verification,
)
from adamantium.specs import DesignSpec, FabricationSpec, VerificationSpec


def _spec_from_args(args: argparse.Namespace) -> DesignSpec:
    return DesignSpec(
        device=args.device,
        wavelength_um=args.wavelength,
        core_index=args.core_index,
        steps=args.steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        preview_interval=args.preview_every,
        fabrication=FabricationSpec(
            min_feature_um=args.minimum_feature,
            etch_bias_um=args.etch_bias,
            index_delta=args.index_delta,
        ),
        verification=VerificationSpec(
            span_um=args.bandwidth,
            points=args.spectral_points,
            residual_limit=args.residual_limit,
            crosscheck_jax=args.jax_crosscheck,
        ),
    )


def _design(spec: DesignSpec, outdir: Path, *, verify: bool = False) -> int:
    from adamantium.backend import info

    device = build_from_spec(spec)
    run_root = outdir / f"{spec.device}-{spec.fingerprint}"
    print(
        f"Adamantium β  {spec.fingerprint}  {info()['label']}\n"
        f"{device.name}  {device.grid.nx}×{device.grid.ny}  "
        f"{device.n_design:,} design variables",
        flush=True,
    )

    monitor = []

    def log(step, loss, _rho, _eps, _ez, metrics, residual, beta, ms=0.0):
        monitor.append(monitor_row(step, loss, metrics, residual, ms))
        ports = {
            name: round(value["dB"], 3)
            for name, value in metrics.items()
            if isinstance(value, dict)
        }
        shown = f"{'n/a':>9}" if loss is None else f"{loss:+.6f}"
        print(
            f"{step:03d}/{spec.steps:03d}  loss {shown}  "
            f"ports {ports}  r {residual:.2e}  β {beta:.2f}  {ms:.0f} ms",
            flush=True,
        )

    result = optimize_device(
        device,
        steps=spec.steps,
        lr=spec.learning_rate,
        seed=spec.seed,
        on_step=log,
        preview_interval=spec.preview_interval,
    )
    artifact = write_campaign(
        device,
        result,
        root=run_root,
        spec=spec,
        monitor_rows=monitor,
    )

    verification = None
    if verify:
        from adamantium.verify import verify_design

        print("verify  spectral × fabrication envelope", flush=True)
        _, verification = write_verification(
            run_root,
            verify_design(
                device,
                result["binary"],
                fabrication=spec.fabrication,
                verification=spec.verification,
            ),
        )

    evidence_path, _ = write_design_evidence(
        run_root,
        spec,
        result,
        {
            "root": artifact["root"],
            "vtk": artifact["vtk"],
            "monitor": artifact["monitor_path"],
            "restart": artifact["restart"],
        },
        verification=verification,
    )
    confidence = (
        verification["summary"]["confidence"] if verification else "designed"
    )
    print(
        f"{confidence.upper()}  residual {result['residual_fab']:.2e}  "
        f"evidence {evidence_path}",
        flush=True,
    )
    return 0


def _matrix_payload_from_args(args: argparse.Namespace) -> dict:
    return {
        "devices": args.devices,
        "wavelengths": args.wavelengths,
        "core_indices": args.core_indices,
        "seeds": args.seeds,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "preview_interval": args.preview_every,
        "min_feature_um": args.minimum_feature,
        "span_um": args.bandwidth,
        "spectrum_points": args.spectral_points,
        "etch_bias_um": args.etch_bias,
        "index_delta": args.index_delta,
        "residual_limit": args.residual_limit,
        "crosscheck_jax": args.jax_crosscheck,
    }


def _sweep(args: argparse.Namespace) -> int:
    from adamantium.matrix import (
        expand_matrix,
        matrix_fingerprint,
        write_matrix_results,
    )

    specs = expand_matrix(
        _matrix_payload_from_args(args), limit=args.max_cases
    )
    matrix_id = matrix_fingerprint(specs)
    campaign_id = f"campaign-{matrix_id}"
    if args.dry_run:
        print(
            json.dumps(
                {
                    "product": "Adamantium",
                    "stage": "beta",
                    "campaign": campaign_id,
                    "case_count": len(specs),
                    "verify": bool(args.verify),
                    "cases": [spec.to_dict() for spec in specs],
                },
                indent=2,
            )
        )
        return 0

    root = args.outdir / campaign_id
    run_root = root / "runs"
    rows = []
    write_matrix_results(
        root,
        campaign_id=campaign_id,
        specs=specs,
        rows=rows,
        verify=args.verify,
    )
    print(
        f"Adamantium β sweep  {campaign_id}  {len(specs)} cases",
        flush=True,
    )
    for index, spec in enumerate(specs):
        evidence_path = run_root / f"{spec.device}-{spec.fingerprint}" / "evidence.json"
        row = {
            "index": index,
            "spec_id": spec.fingerprint,
            "device": spec.device,
            "wavelength_um": spec.wavelength_um,
            "core_index": spec.core_index,
            "seed": spec.seed,
            "state": "error",
            "primary_dB": None,
            "loss": None,
            "residual": None,
            "duration_ms": None,
            "evidence": str(evidence_path),
            "error": None,
        }
        started = time.perf_counter()
        try:
            _design(spec, run_root, verify=args.verify)
            evidence = json.loads(evidence_path.read_text())
            primary = next(
                (
                    value
                    for value in evidence.get("fabricated", {}).values()
                    if isinstance(value, dict) and "dB" in value
                ),
                None,
            )
            objective = evidence.get("objective") or []
            row.update(
                state="done",
                primary_dB=primary.get("dB") if primary else None,
                loss=objective[-1] if objective else None,
                residual=evidence.get("residual"),
            )
        except Exception as exc:
            row["error"] = str(exc)
            print(
                f"case {index + 1}/{len(specs)} failed: {exc}",
                flush=True,
            )
        row["duration_ms"] = (time.perf_counter() - started) * 1000
        rows.append(row)
        write_matrix_results(
            root,
            campaign_id=campaign_id,
            specs=specs,
            rows=rows,
            verify=args.verify,
        )
    failures = sum(row["state"] == "error" for row in rows)
    print(
        f"SWEEP {len(rows) - failures}/{len(rows)} complete  results {root / 'results.json'}",
        flush=True,
    )
    return 1 if failures else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adamantium",
        description="Adamantium β · inverse photonic design on Apple silicon",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"Adamantium {__version__} beta",
    )
    commands = parser.add_subparsers(dest="command")

    serve = commands.add_parser("serve", help="open the local design workbench")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    bench = commands.add_parser(
        "bench", help="measure cold/hot solver latency and numerical parity"
    )
    bench.add_argument("--samples", type=int, default=7)
    bench.add_argument("--size", type=int, default=64)
    bench.add_argument("--json", action="store_true")

    sweep = commands.add_parser(
        "sweep", help="run a reproducible local parameter database"
    )
    sweep.add_argument("--devices", default="bend", metavar="CSV")
    sweep.add_argument("--wavelengths", default="1.55", metavar="CSV")
    sweep.add_argument("--core-indices", default="2.8", metavar="CSV")
    sweep.add_argument("--seeds", default="0", metavar="CSV")
    sweep.add_argument("--steps", type=int, default=16)
    sweep.add_argument("--learning-rate", type=float, default=0.12)
    sweep.add_argument("--preview-every", type=int, default=2)
    sweep.add_argument("--minimum-feature", type=float, default=0.10, metavar="µM")
    sweep.add_argument("--verify", action="store_true")
    sweep.add_argument("--bandwidth", type=float, default=0.10, metavar="µM")
    sweep.add_argument("--spectral-points", type=int, default=5, metavar="N")
    sweep.add_argument("--etch-bias", type=float, default=0.02, metavar="µM")
    sweep.add_argument("--index-delta", type=float, default=0.02, metavar="N")
    sweep.add_argument("--residual-limit", type=float, default=2e-4)
    sweep.add_argument(
        "--no-jax-crosscheck",
        action="store_false",
        dest="jax_crosscheck",
        help="skip independent nominal JAX solves during verification",
    )
    sweep.add_argument("--dry-run", action="store_true")
    sweep.add_argument("--max-cases", type=int, default=512)
    sweep.add_argument("--outdir", type=Path, default=Path("out"))

    device_help = {
        "bend": "optimize a compact 90° waveguide bend",
        "splitter": "optimize a balanced 1×2 splitter",
        "lens": "optimize a planar focusing lens",
        "cloak": "optimize a dielectric cloak",
    }
    for device, help_text in device_help.items():
        command = commands.add_parser(device, help=help_text)
        command.set_defaults(device=device)
        command.add_argument("--steps", type=int, default=16)
        command.add_argument("--learning-rate", type=float, default=0.12)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--preview-every", type=int, default=2)
        command.add_argument("--wavelength", type=float, default=1.55, metavar="µM")
        command.add_argument("--core-index", type=float, default=2.8, metavar="N")
        command.add_argument("--minimum-feature", type=float, default=0.10, metavar="µM")
        command.add_argument("--verify", action="store_true")
        command.add_argument("--bandwidth", type=float, default=0.10, metavar="µM")
        command.add_argument("--spectral-points", type=int, default=5, metavar="N")
        command.add_argument("--etch-bias", type=float, default=0.02, metavar="µM")
        command.add_argument("--index-delta", type=float, default=0.02, metavar="N")
        command.add_argument("--residual-limit", type=float, default=2e-4)
        command.add_argument(
            "--no-jax-crosscheck",
            action="store_false",
            dest="jax_crosscheck",
            help="skip the independent nominal JAX solve",
        )
        command.add_argument("--outdir", type=Path, default=Path("out"))
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    command = args.command or "serve"
    if command == "serve":
        from adamantium.serve import main as serve

        return serve(
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8765),
        )
    if command == "bench":
        from adamantium.bench import main as bench

        return bench(samples=args.samples, size=args.size, as_json=args.json)
    if command == "sweep":
        try:
            return _sweep(args)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        spec = _spec_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    return _design(spec, args.outdir, verify=args.verify)


if __name__ == "__main__":
    raise SystemExit(main())
