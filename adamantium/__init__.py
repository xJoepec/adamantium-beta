"""Adamantium: Apple-silicon-native inverse photonic design."""

from adamantium import _jaxcfg  # noqa: F401
from adamantium.fdfd import Grid, db, residual, solve
from adamantium.run import baseline, build, optimize_device

__title__ = "Adamantium"
__version__ = "0.3.0b1"

__all__ = [
    "Grid",
    "__title__",
    "__version__",
    "baseline",
    "build",
    "db",
    "optimize_device",
    "residual",
    "solve",
]
