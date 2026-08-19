"""Render the README demo GIF from a real optimization run.

Frames come from the optimizer's own per-step callback, so the animation is
recorded evidence rather than an illustration. Colors follow the locked
workbench palette in docs/VISUAL_CONTRACT.md and reuse the exact colormaps
web/app.js draws with: material is a 0.35 threshold on normalized epsilon,
and |Ez| runs dark -> resist -> paper.

    python scripts/make_demo_gif.py --steps 24 --out docs/assets/adamantium-bend.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (22, 20, 16)          # --bg      #161410
PANEL = (28, 25, 20)       # --panel   #1c1914
INK = (237, 230, 216)      # --ink     #ede6d8
MUTE = (154, 144, 128)     # --mute    #9a9080
DIM = (109, 100, 88)       # --dim     #6d6458
LINE = (58, 52, 44)        # --line    #3a342c
RESIST = np.array([201, 133, 74])       # --resist #c9854a
MASK_DARK = np.array([42, 36, 28])      # web/app.js drawMask
HEAT_DARK = np.array([28, 24, 20])      # web/app.js heat()
PAPER = np.array([237, 230, 216])

MENLO = "/System/Library/Fonts/Menlo.ttc"


def _font(size, index=0):
    try:
        return ImageFont.truetype(MENLO, size, index=index)
    except OSError:
        return ImageFont.load_default()


def _np(x):
    return np.asarray(np.array(x, copy=False), dtype=np.float64)


def heat(t):
    """web/app.js heat(): dark -> resist below 0.5, resist -> paper above."""
    t = np.clip(t, 0.0, 1.0)
    low = t < 0.5
    q = np.where(low, t * 2.0, (t - 0.5) * 2.0)[..., None]
    a = np.where(low[..., None], HEAT_DARK, RESIST)
    b = np.where(low[..., None], RESIST, PAPER)
    return np.round(a + (b - a) * q)


def _to_image(rgb, scale):
    """Grid is (nx, ny) with j increasing upward; images are row-major top-down."""
    img = rgb.transpose(1, 0, 2)[::-1]
    nx, ny = rgb.shape[0], rgb.shape[1]
    return Image.fromarray(img.astype(np.uint8)).resize(
        (nx * scale, ny * scale), Image.NEAREST
    )


def mask_image(eps_norm, scale):
    rgb = np.where(eps_norm[..., None] > 0.35, RESIST, MASK_DARK)
    return _to_image(rgb, scale)


def field_image(mag_norm, scale):
    return _to_image(heat(mag_norm), scale)


def compose(frame, total_steps, scale=5, size=64):
    ap = size * scale
    margin = 24
    gap = 16
    width = margin * 2 + ap * 2 + gap
    height = 72 + ap + 68

    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    title = _font(13, index=1)
    label = _font(10)
    value = _font(12)

    draw.text((margin, 14), "ADAMANTIUM β", font=title, fill=INK)
    draw.text(
        (width - margin, 15),
        frame["header"],
        font=label,
        fill=DIM,
        anchor="ra",
    )
    draw.line([(margin, 40), (width - margin, 40)], fill=LINE)

    draw.text((margin, 52), "MASK", font=label, fill=MUTE)
    draw.text((margin + ap + gap, 52), "|Ez|", font=label, fill=MUTE)
    draw.text(
        (width - margin, 52),
        f"step {frame['step']:02d}/{total_steps:02d}",
        font=label,
        fill=MUTE,
        anchor="ra",
    )

    canvas.paste(frame["mask"], (margin, 72))
    canvas.paste(frame["field"], (margin + ap + gap, 72))
    draw.rectangle([margin, 72, margin + ap, 72 + ap], outline=LINE)
    draw.rectangle(
        [margin + ap + gap, 72, margin + ap * 2 + gap, 72 + ap], outline=LINE
    )

    dock = 72 + ap + 18
    draw.line([(margin, dock - 8), (width - margin, dock - 8)], fill=LINE)

    draw.text((margin, dock), "THROUGHPUT", font=label, fill=DIM)
    draw.text((margin, dock + 15), f"{frame['db']:+.2f} dB", font=value, fill=INK)

    mid = margin + ap * 0.62
    draw.text((mid, dock), "REFLECTION", font=label, fill=DIM)
    draw.text((mid, dock + 15), f"{frame['r'] * 100:.1f} %", font=value, fill=MUTE)

    right = margin + ap + gap
    draw.text((right, dock), "SOLVE", font=label, fill=DIM)
    draw.text(
        (right, dock + 15),
        f"β {frame['beta']:>5.1f}   r {frame['residual']:.1e}",
        font=value,
        fill=MUTE,
    )

    # quiet progress rule in the resist accent
    span = width - margin * 2
    done = int(span * frame["step"] / max(total_steps, 1))
    draw.line([(margin, height - 10), (width - margin, height - 10)], fill=LINE)
    if done:
        draw.line(
            [(margin, height - 10), (margin + done, height - 10)],
            fill=tuple(int(c) for c in RESIST),
        )
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--scale", type=int, default=5)
    parser.add_argument("--ms", type=int, default=180)
    parser.add_argument("--out", default="docs/assets/adamantium-bend.gif")
    args = parser.parse_args()

    from adamantium.devices import bend
    from adamantium.run import optimize_device

    device = bend()
    size = device.grid.nx
    frames = []
    header = (
        f"{device.name}  ·  {device.grid.nx}×{device.grid.ny}"
        f"  ·  λ {device.grid.wavelength:.2f} µm"
    )

    def on_step(step, loss, _rho, eps, ez, met, residual, beta, ms=0.0):
        eps_n = np.clip(
            (_np(eps) - device.lo) / max(device.hi - device.lo, 1e-9), 0, 1
        )
        mag = np.abs(np.array(ez, copy=False))
        peak = float(np.max(mag)) or 1.0
        out = met[next(k for k in met if k not in ("Pin", "Pinc", "R"))]
        frames.append(
            {
                "step": int(step),
                "header": header,
                "mask": mask_image(eps_n, args.scale),
                "field": field_image(mag / peak, args.scale),
                "db": float(out["dB"]),
                "r": float(met.get("R", 0.0)),
                "beta": float(beta),
                "residual": float(residual),
            }
        )
        print(f"  frame {step:02d}/{args.steps}  {out['dB']:+.2f} dB", flush=True)

    print(f"running {device.name} for {args.steps} steps ...", flush=True)
    optimize_device(device, steps=args.steps, on_step=on_step, preview_interval=1)

    images = [compose(f, args.steps, scale=args.scale, size=size) for f in frames]
    # hold the converged design so the loop reads as a result, not a flicker
    durations = [args.ms] * len(images)
    durations[0] = 900
    durations[-1] = 2200

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantized = [im.quantize(colors=128, method=Image.MEDIANCUT) for im in images]
    quantized[0].save(
        out,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    kb = out.stat().st_size / 1024
    print(f"wrote {out}  ({len(images)} frames, {kb:.0f} KB)")


if __name__ == "__main__":
    main()
