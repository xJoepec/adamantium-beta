"""Serializable contracts shared by the CLI, engine, artifacts, and UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any


@dataclass(frozen=True, slots=True)
class FabricationSpec:
    min_feature_um: float = 0.10
    etch_bias_um: float = 0.02
    index_delta: float = 0.02

    def __post_init__(self) -> None:
        for name in ("min_feature_um", "etch_bias_um", "index_delta"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")

    def corners(self) -> tuple[dict[str, float | str], ...]:
        """Return nominal plus axial corners; cost grows linearly by parameter."""
        corners: list[dict[str, float | str]] = [
            {"name": "nominal", "etch_bias_um": 0.0, "index_delta": 0.0}
        ]
        if self.etch_bias_um:
            corners.extend(
                (
                    {
                        "name": "etch−",
                        "etch_bias_um": -self.etch_bias_um,
                        "index_delta": 0.0,
                    },
                    {
                        "name": "etch+",
                        "etch_bias_um": self.etch_bias_um,
                        "index_delta": 0.0,
                    },
                )
            )
        if self.index_delta:
            corners.extend(
                (
                    {
                        "name": "index−",
                        "etch_bias_um": 0.0,
                        "index_delta": -self.index_delta,
                    },
                    {
                        "name": "index+",
                        "etch_bias_um": 0.0,
                        "index_delta": self.index_delta,
                    },
                )
            )
        return tuple(corners)


@dataclass(frozen=True, slots=True)
class VerificationSpec:
    span_um: float = 0.10
    points: int = 5
    residual_limit: float = 2e-4
    crosscheck_jax: bool = True

    def __post_init__(self) -> None:
        if self.span_um < 0:
            raise ValueError("span_um must be non-negative")
        if self.points < 1 or (self.points > 1 and self.points % 2 == 0):
            raise ValueError("points must be one or an odd integer")
        if self.residual_limit <= 0:
            raise ValueError("residual_limit must be positive")

    def wavelengths(self, nominal_um: float) -> tuple[float, ...]:
        if self.points == 1:
            return (float(nominal_um),)
        lo = nominal_um - self.span_um / 2
        step = self.span_um / (self.points - 1)
        return tuple(round(lo + i * step, 12) for i in range(self.points))


@dataclass(frozen=True, slots=True)
class DesignSpec:
    device: str = "bend"
    wavelength_um: float = 1.55
    core_index: float = 2.8
    steps: int = 24
    learning_rate: float = 0.12
    seed: int = 0
    preview_interval: int = 2
    fabrication: FabricationSpec = field(default_factory=FabricationSpec)
    verification: VerificationSpec = field(default_factory=VerificationSpec)

    def __post_init__(self) -> None:
        if self.device not in {"bend", "splitter", "wdm", "lens", "cloak"}:
            raise ValueError(f"unknown device: {self.device}")
        if self.wavelength_um <= 0:
            raise ValueError("wavelength_um must be positive")
        if self.core_index < 1:
            raise ValueError("core_index must be at least one")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.preview_interval < 1:
            raise ValueError("preview_interval must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DesignSpec":
        data = dict(value)
        if isinstance(data.get("fabrication"), dict):
            data["fabrication"] = FabricationSpec(**data["fabrication"])
        if isinstance(data.get("verification"), dict):
            data["verification"] = VerificationSpec(**data["verification"])
        return cls(**data)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:12]
