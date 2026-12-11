"""Causal shock pulses and named crisis scenarios."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Pulse:
    """Gamma-shaped pulse starting at ``start``; its integral is the change.

    ``price``, ``collateral`` and ``dealer`` are integrated proportional-rate shocks (-0.40
    gives roughly a factor exp(-0.40)); ``stress`` is an additive impulse.
    Calling the pulse returns the instantaneous (price, collateral, stress, dealer) rates.
    """

    start: float
    scale: float = 0.08
    price: float = 0.0
    collateral: float = 0.0
    stress: float = 0.0
    dealer: float = 0.0

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.start, self.price, self.collateral, self.stress, self.dealer))):
            raise ValueError("Pulse values must be finite.")
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        if self.stress < 0.0:
            raise ValueError("stress shocks must be non-negative.")

    def __call__(self, t: float) -> tuple[float, float, float, float]:
        u = t - self.start
        if u <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        density = u * math.exp(-u / self.scale) / self.scale**2
        return (self.price * density, self.collateral * density,
                self.stress * density, self.dealer * density)


# Integrated shock sizes at severity 1.0: (price, collateral, stress, dealer).
SCENARIOS: dict[str, tuple[float, float, float, float]] = {
    "risk_asset_crash": (-0.40, 0.0, 0.0, 0.0),
    "dollar_funding_shortage": (0.0, 0.0, 0.30, 0.0),
    "dealer_crisis": (0.0, 0.0, 0.0, -0.35),
    "collateral_shock": (0.0, -0.25, 0.0, 0.0),
    "broad_crisis": (-0.40, -0.15, 0.30, -0.35),
}


def scenario_pulse(name: str, severity: float = 1.0, start: float = 0.75) -> Pulse:
    """Named scenario scaled linearly by ``severity``."""

    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario {name!r}; choose from {sorted(SCENARIOS)}.")
    if not math.isfinite(severity) or severity < 0.0:
        raise ValueError("severity must be finite and non-negative.")
    price, collateral, stress, dealer = SCENARIOS[name]
    return Pulse(start, price=price * severity, collateral=collateral * severity,
                 stress=stress * severity, dealer=dealer * severity)
