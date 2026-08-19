import subprocess
import sys


def test_adamantium_is_the_canonical_beta_package():
    import adamantium

    assert adamantium.__title__ == "Adamantium"
    assert adamantium.__version__ == "0.3.0b1"


def test_module_help_uses_adamantium_command_surface():
    result = subprocess.run(
        [sys.executable, "-m", "adamantium", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "Adamantium" in result.stdout
    assert "serve" in result.stdout
    assert "bench" in result.stdout
    assert "bend" in result.stdout
    assert "splitter" in result.stdout


def test_backend_override_uses_canonical_product_name(monkeypatch):
    import adamantium.backend as backend

    monkeypatch.setenv("ADAMANTIUM_BACKEND", "jax")
    monkeypatch.setattr(backend, "_CACHE", None)

    assert backend.info()["name"] == "jax"


def test_design_cli_maps_controls_to_the_canonical_spec():
    from adamantium.__main__ import _parser, _spec_from_args

    args = _parser().parse_args(
        [
            "splitter",
            "--steps",
            "7",
            "--wavelength",
            "1.31",
            "--core-index",
            "2.6",
            "--bandwidth",
            "0.08",
            "--spectral-points",
            "3",
            "--etch-bias",
            "0.01",
            "--no-jax-crosscheck",
        ]
    )
    spec = _spec_from_args(args)

    assert spec.device == "splitter"
    assert spec.steps == 7
    assert spec.wavelength_um == 1.31
    assert spec.core_index == 2.6
    assert spec.verification.span_um == 0.08
    assert spec.verification.points == 3
    assert spec.fabrication.etch_bias_um == 0.01
    assert spec.verification.crosscheck_jax is False


def test_direct_device_command_keeps_strict_verification_opt_in():
    from adamantium.__main__ import _parser

    args = _parser().parse_args(["bend", "--steps", "3"])

    assert args.device == "bend"
    assert args.steps == 3
    assert args.verify is False


def test_cli_exposes_beta_version_and_benchmark_controls():
    from adamantium.__main__ import _parser

    parser = _parser()
    version = subprocess.run(
        [sys.executable, "-m", "adamantium", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    args = parser.parse_args(["bench", "--samples", "3", "--size", "40", "--json"])

    assert version.returncode == 0
    assert "Adamantium" in version.stdout
    assert "beta" in version.stdout.lower()
    assert (args.samples, args.size, args.json) == (3, 40, True)


def test_starting_density_accepts_and_clips_a_valid_restart():
    """Ignoring the restart vector would make resume silently begin from scratch."""
    import numpy as np

    from adamantium.devices import bend
    from adamantium.run import starting_density

    device = bend(n=32, dx=0.08, npml=4)
    restart = np.linspace(-0.2, 1.2, device.n_design)

    actual = starting_density(device, seed=19, initial_rho=restart)

    assert actual.shape == (device.n_design,)
    assert actual.min() == 0.0
    assert actual.max() == 1.0
    assert actual[device.n_design // 2] != 0.5


def test_starting_density_rejects_the_wrong_design_shape():
    """A restart from another topology must fail before entering the solver."""
    import numpy as np
    import pytest

    from adamantium.devices import bend
    from adamantium.run import starting_density

    device = bend(n=32, dx=0.08, npml=4)

    with pytest.raises(ValueError, match="design variables"):
        starting_density(device, seed=0, initial_rho=np.zeros(device.n_design - 1))


def test_sweep_parser_exposes_matrix_axes_and_dry_run():
    """Losing the sweep command would strand run databases in the browser."""
    from adamantium.__main__ import _parser

    args = _parser().parse_args(
        [
            "sweep",
            "--devices",
            "bend,lens",
            "--wavelengths",
            "1.31,1.55",
            "--core-indices",
            "2.6,2.8",
            "--seeds",
            "0,1",
            "--steps",
            "3",
            "--dry-run",
        ]
    )

    assert args.command == "sweep"
    assert args.devices == "bend,lens"
    assert args.wavelengths == "1.31,1.55"
    assert args.core_indices == "2.6,2.8"
    assert args.seeds == "0,1"
    assert args.steps == 3
    assert args.dry_run is True


def test_sweep_dry_run_prints_normalized_cases_without_solving(tmp_path):
    """Dry-run must inspect a matrix without creating solver artifacts."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "adamantium",
            "sweep",
            "--devices",
            "bend,lens",
            "--wavelengths",
            "1.31,1.55",
            "--steps",
            "1",
            "--dry-run",
            "--outdir",
            str(tmp_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    payload = __import__("json").loads(result.stdout)
    assert payload["product"] == "Adamantium"
    assert payload["case_count"] == 4
    assert payload["cases"][0]["device"] == "bend"
    assert payload["cases"][-1]["device"] == "lens"
    assert list(tmp_path.iterdir()) == []
