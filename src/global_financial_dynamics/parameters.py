"""Parameter definitions for the global financial dynamics model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar

import math


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Fixed coefficients for the initial dollar-credit subsystem.

    Simulation time will initially be measured in years. Adjustment speeds
    therefore have units of inverse years. State-dependent sensitivities are
    dimensionless unless stated otherwise.

    The initial values are illustrative rather than empirically calibrated.
    Their purpose is to produce economically interpretable behaviour before
    historical calibration begins.
    """

    # Federal Reserve policy
    fed_policy_target: float = 0.04
    fed_policy_adjustment_speed: float = 2.0

    # Treasury market
    treasury_term_premium: float = 0.002
    treasury_adjustment_speed: float = 6.0

    # Risk assets
    risk_asset_baseline_growth: float = 0.04
    risk_asset_rate_sensitivity: float = 2.0
    risk_asset_stress_sensitivity: float = 1.5

    # Collateral
    collateral_adjustment_speed: float = 8.0

    # Leverage
    target_leverage: float = 1.0
    leverage_adjustment_speed: float = 1.5
    leverage_stress_sensitivity: float = 2.0

    # Dollar funding stress
    funding_stress_decay_speed: float = 3.0
    funding_stress_leverage_sensitivity: float = 2.0
    funding_stress_collateral_sensitivity: float = 4.0
    funding_stress_dealer_sensitivity: float = 3.0

    # Dealer balance-sheet capacity
    dealer_capacity_recovery_speed: float = 2.0
    dealer_capacity_stress_sensitivity: float = 1.5

    # Federal Reserve liquidity support
    fed_support_activation_threshold: float = 0.20
    fed_support_response_speed: float = 5.0
    fed_support_decay_speed: float = 2.0
    fed_support_effectiveness: float = 4.0

    STRICTLY_POSITIVE_FIELDS: ClassVar[tuple[str, ...]] = (
        "fed_policy_adjustment_speed",
        "treasury_adjustment_speed",
        "collateral_adjustment_speed",
        "leverage_adjustment_speed",
        "funding_stress_decay_speed",
        "dealer_capacity_recovery_speed",
        "fed_support_response_speed",
        "fed_support_decay_speed",
    )

    NONNEGATIVE_FIELDS: ClassVar[tuple[str, ...]] = (
        "risk_asset_rate_sensitivity",
        "risk_asset_stress_sensitivity",
        "target_leverage",
        "leverage_stress_sensitivity",
        "funding_stress_leverage_sensitivity",
        "funding_stress_collateral_sensitivity",
        "funding_stress_dealer_sensitivity",
        "dealer_capacity_stress_sensitivity",
        "fed_support_activation_threshold",
        "fed_support_effectiveness",
    )

    def __post_init__(self) -> None:
        """Reject non-finite or physically invalid parameter values."""

        for name, value in self.as_dict().items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        for name in self.STRICTLY_POSITIVE_FIELDS:
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be greater than zero.")

        for name in self.NONNEGATIVE_FIELDS:
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must not be negative.")

    def as_dict(self) -> dict[str, float]:
        """Return the parameters as a name-to-value mapping."""

        return asdict(self)
