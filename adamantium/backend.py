"""Pick a compute backend. MLX/Metal on Apple, JAX otherwise."""

from __future__ import annotations

import os
import sys

_CACHE = None


def _probe_mlx():
    try:
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        a = mx.ones((8, 8))
        mx.eval(a @ a)
        device = str(mx.default_device())
        return True, {
            "name": "mlx",
            "label": f"MLX {mx.__version__} · {device}",
            "framework_version": mx.__version__,
            "device": device,
            "accelerator": "Metal",
            "memory": "unified",
            "precision": "float32 / complex64",
            "execution": (
                "fused Metal stencil · Jacobi-preconditioned compiled "
                "BiCGSTAB · breakdown recovery · implicit adjoint"
            ),
        }
    except Exception:
        return False, None


def _jax_info(label="JAX"):
    try:
        import jax

        device = str(jax.devices()[0])
        version = jax.__version__
    except Exception:
        device = "unavailable"
        version = "unknown"
    return {
        "name": "jax",
        "label": label,
        "framework_version": version,
        "device": device,
        "accelerator": "XLA",
        "memory": "host/device managed",
        "precision": "float64 / complex128",
        "execution": "JIT BiCGSTAB · independent differentiable reference",
    }


def _probe():
    forced = os.environ.get("ADAMANTIUM_BACKEND", "auto").lower()
    if forced == "jax":
        return _jax_info("JAX (forced)")
    ok, record = _probe_mlx()
    if forced == "mlx":
        if not ok:
            raise RuntimeError(
                "ADAMANTIUM_BACKEND=mlx but Metal MLX failed to start"
            )
        return record
    if ok:
        return record
    return _jax_info()


def info():
    global _CACHE
    if _CACHE is None:
        _CACHE = _probe()
    record = dict(_CACHE)
    if record["name"] == "mlx":
        module = sys.modules.get("adamantium.mlx_fdfd")
        record["kernel_cache"] = (
            module.cache_info()
            if module is not None
            else {"metal_kernel": "cold", "solver_variants": 0}
        )
    return record


def using_mlx() -> bool:
    return info()["name"] == "mlx"
