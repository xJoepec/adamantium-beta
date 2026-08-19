"""Render the README charts from a real design, verification and benchmark.

Nothing here is illustrative. The convergence trace is the optimizer's own
per-step callback, the corner panel is the 25-case verification envelope, and
the speed panel is adamantium.bench on this machine. Colors follow the locked
workbench palette in docs/VISUAL_CONTRACT.md.

    python scripts/make_charts.py --steps 16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BG = "#161410"
PANEL = "#1c1914"
INK = "#ede6d8"
MUTE = "#9a9080"
DIM = "#6d6458"
LINE = "#3a342c"
RESIST = "#c9854a"
OK = "#c8d4a4"
BAD = "#c45c4a"

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": LINE,
        "axes.labelcolor": MUTE,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "grid.color": LINE,
        "font.family": "monospace",
        "font.monospace": ["Menlo", "DejaVu Sans Mono"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    }
)


def _style(ax):
    ax.grid(True, lw=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)


def design_evidence(trace, cases, worst, out: Path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))

    steps = [t[0] for t in trace]
    dbs = [t[1] for t in trace]
    left.plot(steps, dbs, color=RESIST, lw=1.8, marker="o", ms=3.2, label="nominal, as designed")
    left.axhline(worst, color=BAD, lw=1.0, ls="--", label=f"verified worst corner  {worst:.2f} dB")
    left.annotate(
        f"{dbs[-1]:.2f} dB",
        xy=(steps[-1], dbs[-1]),
        xytext=(-4, 9),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=8.5,
    )
    left.set_title("convergence")
    left.set_xlabel("optimization step")
    left.set_ylabel("throughput (dB)")
    left.margins(y=0.14)
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncols=2,
        frameon=False,
        fontsize=7.5,
        labelcolor=MUTE,
    )
    _style(left)

    styles = {
        "nominal": (INK, "-", 2.0),
        "etch−": (RESIST, "-", 1.3),
        "etch+": (OK, "-", 1.3),
        "index−": (MUTE, "--", 1.2),
        "index+": (DIM, ":", 1.4),
    }
    for corner, (color, ls, lw) in styles.items():
        rows = sorted(
            (c for c in cases if c["corner"] == corner), key=lambda c: c["wavelength"]
        )
        if not rows:
            continue
        right.plot(
            [r["wavelength"] for r in rows],
            [r["dB"] for r in rows],
            color=color,
            ls=ls,
            lw=lw,
            marker="o",
            ms=3.0,
            label=corner,
        )
    low = min(cases, key=lambda c: c["dB"])
    right.plot(
        [low["wavelength"]],
        [low["dB"]],
        marker="o",
        ms=9,
        mfc="none",
        mec=BAD,
        mew=1.5,
        zorder=5,
    )
    right.annotate(
        f"worst  {low['dB']:.2f} dB",
        xy=(low["wavelength"], low["dB"]),
        xytext=(-16, 1),
        textcoords="offset points",
        ha="right",
        color=BAD,
        fontsize=8,
    )
    right.set_title(f"fabrication and spectral envelope  ·  {len(cases)} cases")
    right.set_xlabel("wavelength (µm)")
    right.set_ylabel("throughput (dB)")
    right.margins(y=0.18)
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncols=5,
        frameon=False,
        fontsize=7.5,
        labelcolor=MUTE,
    )
    _style(right)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def speed(bench, phases, out: Path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))

    labels = ["cold", "p50", "p95"]
    jax_vals = [bench["jax"]["cold_ms"], bench["jax"]["median_ms"], bench["jax"]["p95_ms"]]
    mlx_vals = [bench["mlx"]["cold_ms"], bench["mlx"]["median_ms"], bench["mlx"]["p95_ms"]]
    y = np.arange(len(labels))
    left.barh(y - 0.19, jax_vals, height=0.34, color=DIM, label="JAX (CPU reference)")
    left.barh(y + 0.19, mlx_vals, height=0.34, color=RESIST, label="MLX (Metal)")
    ceiling = max(jax_vals + mlx_vals)
    for i, (j, m) in enumerate(zip(jax_vals, mlx_vals)):
        left.text(j + ceiling * 0.02, i - 0.19, f"{j:.0f}", va="center", fontsize=7.5, color=MUTE)
        left.text(m + ceiling * 0.02, i + 0.19, f"{m:.0f}", va="center", fontsize=7.5, color=INK)
    left.set_yticks(y, labels)
    left.set_xlim(0, ceiling * 1.16)
    left.set_xlabel("one 64×64 Helmholtz solve (ms)")
    left.set_title(
        f"solver  ·  {bench['speedup']:.2f}× hot  ·  fields agree to {bench['field_relative_delta']:.1e}"
    )
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncols=2,
        frameon=False,
        fontsize=7.5,
        labelcolor=MUTE,
    )
    _style(left)

    total = sum(v for _, v in phases)
    colors = [RESIST, DIM, MUTE]
    start_x = 0.0
    for (name, value), color in zip(phases, colors):
        right.barh([0], [value], left=[start_x], height=0.42, color=color, label=f"{name}   {value:.1f} s")
        start_x += value
    right.set_yticks([])
    right.set_ylim(-0.45, 0.45)
    right.set_xlim(0, total * 1.04)
    right.set_xlabel("wall clock (s)")
    right.set_title(f"one command, start to verified evidence  ·  {total:.1f} s")
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncols=2,
        frameon=False,
        fontsize=7.5,
        labelcolor=MUTE,
    )
    _style(right)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--outdir", default="docs/assets")
    args = parser.parse_args()

    from adamantium.bench import benchmark
    from adamantium.devices import bend
    from adamantium.run import optimize_device
    from adamantium.specs import FabricationSpec, VerificationSpec
    from adamantium.verify import verify_design

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # benchmark first: measuring the solver right after a full design run
    # reports a throttled machine rather than the solver
    print("benchmarking ...", flush=True)
    bench = benchmark()

    device = bend()
    trace: list[tuple[int, float]] = []

    def on_step(step, _loss, _rho, _eps, _ez, met, _residual, _beta, _ms=0.0):
        port = met[next(k for k in met if k not in ("Pin", "Pinc", "R"))]
        trace.append((int(step), float(port["dB"])))

    print(f"designing {device.name} for {args.steps} steps ...", flush=True)
    t0 = time.perf_counter()
    result = optimize_device(device, steps=args.steps, on_step=on_step, preview_interval=1)
    design_s = time.perf_counter() - t0

    print("verifying 25 corners ...", flush=True)
    t0 = time.perf_counter()
    report = verify_design(
        device, result["binary"], FabricationSpec(), VerificationSpec()
    )
    verify_s = time.perf_counter() - t0
    cases = report["cases"]
    worst = float(report["summary"]["worst_dB"])
    print(f"  worst {worst:.3f} dB at {report['summary']['worst_case']}", flush=True)

    design_evidence(trace, cases, worst, outdir / "design-evidence.png")
    print(f"wrote {outdir / 'design-evidence.png'}")

    speed(
        bench,
        [("design, 16 steps", design_s), ("verify, 25 corners + JAX cross-check", verify_s)],
        outdir / "speed.png",
    )
    print(f"wrote {outdir / 'speed.png'}")
    print(
        f"  jax p50 {bench['jax']['median_ms']:.1f} ms  "
        f"mlx p50 {bench['mlx']['median_ms']:.1f} ms  "
        f"speedup {bench['speedup']:.2f}×"
    )
    print(f"  design {design_s:.1f} s  verify {verify_s:.1f} s  total {design_s + verify_s:.1f} s")


if __name__ == "__main__":
    main()
