"""Time-dependent exogenous shocks applied to the financial system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import math


@dataclass(frozen=True, slots=True)
class ShockInput:
    """Instantaneous external contributions to selected state derivatives."""

    risk_asset_price_rate: float = 0.0
    collateral_value_rate: float = 0.0
    dealer_capacity_rate: float = 0.0
    dollar_funding_stress_rate: float = 0.0

    def __post_init__(self) -> None:
        """Reject non-finite shock rates."""

        for name, value in self.as_dict().items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

    def __add__(self, other: ShockInput) -> ShockInput:
        """Combine two simultaneous shock inputs."""

        if not isinstance(other, ShockInput):
            return NotImplemented

        return ShockInput(
            risk_asset_price_rate=(
                self.risk_asset_price_rate
                + other.risk_asset_price_rate
            ),
            collateral_value_rate=(
                self.collateral_value_rate
                + other.collateral_value_rate
            ),
            dealer_capacity_rate=(
                self.dealer_capacity_rate
                + other.dealer_capacity_rate
            ),
            dollar_funding_stress_rate=(
                self.dollar_funding_stress_rate
                + other.dollar_funding_stress_rate
            ),
        )

    def as_dict(self) -> dict[str, float]:
        """Return shock rates as a name-to-value mapping."""

        return {
            "risk_asset_price_rate":
                self.risk_asset_price_rate,
            "collateral_value_rate":
                self.collateral_value_rate,
            "dealer_capacity_rate":
                self.dealer_capacity_rate,
            "dollar_funding_stress_rate":
                self.dollar_funding_stress_rate,
        }


class ShockProfile(Protocol):
    """Interface implemented by time-dependent shock profiles."""

    def __call__(self, time: float) -> ShockInput:
        """Return the external derivative input at the supplied time."""


@dataclass(frozen=True, slots=True)
class NoShock:
    """Shock profile that contributes no external disturbance."""

    def __call__(self, time: float) -> ShockInput:
        del time
        return ShockInput()


@dataclass(frozen=True, slots=True)
class CausalShockPulse:
    """Smooth causal pulse beginning at a specified simulation time.

    The pulse follows a normalized gamma-shaped profile:

        density(u) = u * exp(-u / tau) / tau**2

    for elapsed time ``u >= 0``.

    Its integral is one. For risk assets, collateral, and dealer capacity,
    the configured values represent integrated proportional-rate shocks.
    For example, -0.40 produces an isolated multiplicative factor close to
    exp(-0.40), rather than subtracting 0.40 directly from the state.

    Dollar-funding stress remains an additive integrated impulse because its
    inactive reference level is zero.
    """

    start_time: float
    time_scale: float

    risk_asset_price_change: float = 0.0
    collateral_value_change: float = 0.0
    dealer_capacity_change: float = 0.0
    dollar_funding_stress_change: float = 0.0

    def __post_init__(self) -> None:
        """Validate pulse timing and integrated shock magnitudes."""

        if not math.isfinite(self.start_time):
            raise ValueError("start_time must be finite.")

        if (
            not math.isfinite(self.time_scale)
            or self.time_scale <= 0.0
        ):
            raise ValueError(
                "time_scale must be finite and greater than zero."
            )

        changes = {
            "risk_asset_price_change":
                self.risk_asset_price_change,
            "collateral_value_change":
                self.collateral_value_change,
            "dealer_capacity_change":
                self.dealer_capacity_change,
            "dollar_funding_stress_change":
                self.dollar_funding_stress_change,
        }

        for name, value in changes.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

    def __call__(self, time: float) -> ShockInput:
        """Evaluate the instantaneous shock rate."""

        if not math.isfinite(time):
            raise ValueError("Shock evaluation time must be finite.")

        elapsed_time = time - self.start_time

        if elapsed_time <= 0.0:
            return ShockInput()

        density = (
            elapsed_time
            * math.exp(-elapsed_time / self.time_scale)
            / self.time_scale**2
        )

        return ShockInput(
            risk_asset_price_rate=(
                self.risk_asset_price_change * density
            ),
            collateral_value_rate=(
                self.collateral_value_change * density
            ),
            dealer_capacity_rate=(
                self.dealer_capacity_change * density
            ),
            dollar_funding_stress_rate=(
                self.dollar_funding_stress_change * density
            ),
        )


@dataclass(frozen=True, slots=True)
class CompositeShock:
    """Combination of multiple independently timed shock profiles."""

    profiles: tuple[ShockProfile, ...]

    def __call__(self, time: float) -> ShockInput:
        """Sum every active shock contribution at the supplied time."""

        total = ShockInput()

        for profile in self.profiles:
            total = total + profile(time)

        return total
