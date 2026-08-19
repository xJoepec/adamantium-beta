from adamantium.backend import info, using_mlx


def test_backend_reports():
    i = info()
    assert i["name"] in {"mlx", "jax"}
    assert i["label"]
    assert i["precision"]
    assert i["execution"]
    if i["name"] == "mlx":
        assert i["accelerator"] == "Metal"
        assert i["memory"] == "unified"
        assert i["framework_version"]
        assert i["device"]
        assert set(i["kernel_cache"]) == {"metal_kernel", "solver_variants"}


def test_mlx_solve_converges():
    if not using_mlx():
        return
    import numpy as np

    from adamantium.devices import bend
    from adamantium.mlx_fdfd import residual, solve

    d = bend(n=40, dx=0.07, npml=5)
    ez = solve(d.fixed, d.src, d.grid)
    rel = residual(ez, d.src, d.fixed, d.grid)
    assert rel < 5e-3
    assert np.isfinite(ez).all()


def test_mlx_default_design_grid_meets_verification_residual():
    if not using_mlx():
        return
    from adamantium.devices import bend
    from adamantium.mlx_fdfd import residual, solve

    device = bend()
    ez = solve(device.fixed, device.src, device.grid)

    assert residual(ez, device.src, device.fixed, device.grid) < 5e-4


def test_mlx_grad_finite():
    if not using_mlx():
        return
    import mlx.core as mx
    import numpy as np

    from adamantium.devices import bend
    from adamantium.mlx_opt import make_loss

    d = bend(n=40, dx=0.07, npml=5)
    loss = make_loss(d)
    rho = mx.array(np.full(d.n_design, 0.5), dtype=mx.float32)
    val, g = mx.value_and_grad(loss)(rho, 4.0)
    mx.eval(val, g)
    assert np.isfinite(float(np.array(val)))
    assert np.isfinite(np.array(g)).all()


def test_mlx_warm_starts_are_isolated_by_device_shape():
    if not using_mlx():
        return
    import numpy as np

    from adamantium.devices import bend, splitter
    from adamantium.mlx_opt import adam

    first = bend(n=32, dx=0.08, npml=4)
    second = splitter(n=36, dx=0.08, npml=4)
    rho_first, _ = adam(first, np.full(first.n_design, 0.5), steps=1)
    rho_second, _ = adam(second, np.full(second.n_design, 0.5), steps=1)

    assert rho_first.shape == (first.n_design,)
    assert rho_second.shape == (second.n_design,)


def test_mlx_preview_logging_can_be_decimated_without_losing_final_step():
    if not using_mlx():
        return
    import numpy as np

    from adamantium.devices import bend
    from adamantium.mlx_opt import adam

    device = bend(n=28, dx=0.09, npml=4)
    seen = []
    adam(
        device,
        np.full(device.n_design, 0.5),
        steps=3,
        log=lambda step, *_: seen.append(step),
        log_interval=2,
    )

    assert seen == [2, 3]


def test_mlx_continuation_keeps_the_fabricated_solve_converged():
    """A resumed high-contrast mask must not outrun the iterative solver."""
    if not using_mlx():
        return
    from adamantium.devices import bend, fabricate, init_rho
    from adamantium.mlx_opt import CACHE, adam

    device = bend()
    CACHE.clear()
    first, _ = adam(device, init_rho(device, "half", 0), steps=1)
    continued, _ = adam(device, first, steps=1)
    _, _, _, _, residual = fabricate(device, continued, beta=16.0)

    assert residual < 2e-4


def test_metal_stencil_is_compiled_once_and_reused():
    if not using_mlx():
        return
    from adamantium.mlx_fdfd import _helm_kernel

    assert _helm_kernel() is _helm_kernel()


def test_mlx_cache_telemetry_tracks_compiled_solver_variants():
    if not using_mlx():
        return
    from adamantium.devices import bend
    from adamantium.mlx_fdfd import cache_info, solve

    before = cache_info()
    device = bend(n=31, dx=0.08, npml=4)
    solve(device.fixed, device.src, device.grid)
    after = cache_info()

    assert after["metal_kernel"] == "ready"
    assert after["solver_variants"] >= before["solver_variants"]
