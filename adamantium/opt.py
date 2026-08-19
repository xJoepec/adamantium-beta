"""Density filter, tanh projection, Adam, fabrication snap.

This is the Sigmund / Ceviche parameterization: ρ → cone filter →
Heaviside projection → ε. After descent the density is thresholded
and small islands are dropped.
"""

from __future__ import annotations

from collections import deque

from adamantium import _jaxcfg  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np

Array = jnp.ndarray


def cone(radius):
    r = max(int(np.ceil(radius)), 0)
    if r == 0:
        return jnp.ones((1, 1))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    k = np.clip(1.0 - np.sqrt(xx * xx + yy * yy) / radius, 0, 1)
    return jnp.asarray(k / k.sum())


def filter_density(rho, radius):
    k = cone(radius)
    x = rho[None, None].astype(jnp.float64)
    w = k[None, None].astype(jnp.float64)
    ph, pw = k.shape[0] // 2, k.shape[1] // 2
    padded = jnp.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="edge")
    return jax.lax.conv_general_dilated(
        padded, w, (1, 1), "VALID", dimension_numbers=("NCHW", "OIHW", "NCHW")
    )[0, 0]


def project(rho, beta, eta=0.5):
    num = jnp.tanh(beta * eta) + jnp.tanh(beta * (rho - eta))
    den = jnp.tanh(beta * eta) + jnp.tanh(beta * (1.0 - eta))
    return num / den


def to_eps(rho, lo, hi):
    return lo + rho * (hi - lo)


def eta_shift(etch_bias_um, dx, radius):
    """Projection-threshold shift matching the verifier's etch morphology.

    verify.apply_etch_bias erodes/dilates by ceil(bias/dx) whole cells.
    A cone filter of radius R spreads an edge over ~2R cells, so a
    threshold shift of r_px/(2R) moves the boundary by the same r_px.
    """
    bias = abs(float(etch_bias_um))
    if bias == 0.0:
        return 0.0
    r_px = max(1.0, float(np.ceil(bias / float(dx))))
    return float(np.clip(r_px / (2.0 * max(float(radius), 1e-6)), 0.0, 0.35))


def embed(rho, mask, ij):
    out = jnp.zeros(mask.shape, dtype=rho.dtype)
    return out.at[ij[:, 0], ij[:, 1]].set(rho)


def permittivity(rho, mask, ij, radius, beta, lo, hi, fixed, eta=0.5):
    full = embed(rho, mask, ij)
    rho_p = project(filter_density(full, radius), beta, eta)
    return jnp.where(mask, to_eps(rho_p, lo, hi), fixed)


def adam(loss_fn, rho0, steps, lr=0.12, beta_start=2.0, beta_end=16.0, log=None):
    rho = jnp.asarray(rho0, dtype=jnp.float64)
    m = jnp.zeros_like(rho)
    v = jnp.zeros_like(rho)
    vg = jax.jit(jax.value_and_grad(lambda r, b: loss_fn(r, b)))
    hist = []
    for t in range(1, steps + 1):
        b = beta_end if steps == 1 else beta_start * (beta_end / beta_start) ** ((t - 1) / (steps - 1))
        val, g = vg(rho, float(b))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        rho = jnp.clip(rho - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8), 0, 1)
        hist.append(float(val))
        if log:
            log(t, float(val), np.asarray(rho), float(b))
    return np.asarray(rho), hist


def _disk(r):
    return [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if i * i + j * j <= r * r]


def _morph(img, r, op):
    if r <= 0:
        return img.copy()
    offs = _disk(r)
    h, w = img.shape
    out = np.empty_like(img)
    fill = 1.0 if op == "erode" else 0.0
    for i in range(h):
        for j in range(w):
            acc = 1.0 if op == "erode" else 0.0
            for di, dj in offs:
                ii, jj = i + di, j + dj
                val = img[ii, jj] if 0 <= ii < h and 0 <= jj < w else fill
                acc = min(acc, val) if op == "erode" else max(acc, val)
            out[i, j] = acc
    return out


def snap(rho, mask, ij, radius, beta, lo, hi, fixed, min_px=1):
    """Threshold, open/close, drop specks. Returns (binary, eps)."""
    full = np.zeros(mask.shape)
    full[mask] = np.asarray(rho)
    rho_p = np.asarray(project(filter_density(jnp.asarray(full), radius), beta))
    binary = (rho_p >= 0.5).astype(np.float64)
    binary = np.where(mask, binary, 0.0)
    if min_px:
        binary = _morph(_morph(binary, min_px, "erode"), min_px, "dilate")
        binary = _morph(_morph(binary, min_px, "dilate"), min_px, "erode")
        binary = np.where(mask, binary, 0.0)
    labels = np.zeros(mask.shape, dtype=np.int32)
    n = 0
    h, w = mask.shape
    for i in range(h):
        for j in range(w):
            if binary[i, j] < 0.5 or labels[i, j]:
                continue
            n += 1
            q = deque([(i, j)])
            labels[i, j] = n
            while q:
                a, b = q.popleft()
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    aa, bb = a + da, b + db
                    if 0 <= aa < h and 0 <= bb < w and binary[aa, bb] >= 0.5 and labels[aa, bb] == 0:
                        labels[aa, bb] = n
                        q.append((aa, bb))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.zeros_like(binary)
    for k in range(1, n + 1):
        if sizes[k] >= 4:
            keep[labels == k] = 1.0
    binary = np.where(mask, keep, 0.0)
    eps = np.array(fixed, dtype=np.float64, copy=True)
    eps[mask] = to_eps(binary[mask], lo, hi)
    return binary, eps
