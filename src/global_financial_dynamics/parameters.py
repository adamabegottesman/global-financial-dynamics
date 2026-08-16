"""Parameter definitions for the global financial dynamics model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar

import math


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Fixed coefficients for the initial dollar-credit subsystem.

    Simulation time is measured in years. Adjustment speeds therefore have
    units of inverse years.

    The initial values are illustrative rather than empirically calibrated.
    They are chosen to produce interpretable local stability and nonlinear
    crisis behaviour.
    """

    # Federal Reserve policy
    fed_policy_target: float = 0.04
    fed_policy_adjustment_speed: float = 2.0

    # Treasury market
    treasury_term_premium: float = 0.002
    treasury_adjustment_speed: float = 6.0

    # Risk assets
    risk_asset_recovery_speed: float = 0.8
    risk_asset_rate_sensitivity: float = 2.0
    risk_asset_stress_sensitivity: float = 0.8

    # Collateral
    collateral_adjustment_speed: float = 8.0
    collateral_stress_threshold: float = 0.85

    # Leverage
    target_leverage: float = 1.0
    leverage_adjustment_speed: float = 1.5
    leverage_stress_sensitivity: float = 2.0
    leverage_stress_threshold: float = 1.05

    # Collateral financing constraint
    collateral_financing_headroom: float = 0.10
    forced_deleveraging_speed: float = 12.0
    risk_asset_forced_sale_sensitivity: float = 0.8

    # Dollar funding stress
    funding_stress_decay_speed: float = 4.0
    funding_stress_leverage_sensitivity: float = 2.0
    funding_stress_collateral_sensitivity: float = 4.0
    funding_stress_dealer_sensitivity: float = 3.0

    # Dealer balance-sheet capacity
    dealer_capacity_recovery_speed: float = 2.0
    dealer_capacity_stress_sensitivity: float = 1.0
    dealer_stress_threshold: float = 0.80

    # Federal Reserve liquidity support
    fed_support_activation_threshold: float = 0.20
    fed_support_response_speed: float = 5.0
    fed_support_decay_speed: float = 2.0
    fed_support_effectiveness: float = 8.0
    fed_support_dealer_effectiveness: float = 5.0

    STRICTLY_POSITIVE_FIELDS: ClassVar[tuple[str, ...]] = (
        "fed_policy_adjustment_speed",
        "treasury_adjustment_speed",
        "risk_asset_recovery_speed",
        "collateral_adjustment_speed",
        "leverage_adjustment_speed",
        "forced_deleveraging_speed",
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
        "leverage_stress_threshold",
        "collateral_financing_headroom",
        "risk_asset_forced_sale_sensitivity",
        "collateral_stress_threshold",
        "funding_stress_leverage_sensitivity",
        "funding_stress_collateral_sensitivity",
        "funding_stress_dealer_sensitivity",
        "dealer_capacity_stress_sensitivity",
        "dealer_stress_threshold",
        "fed_support_activation_threshold",
        "fed_support_effectiveness",
        "fed_support_dealer_effectiveness",
    )

    def __post_init__(self) -> None:
        """Reject non-finite or economically invalid parameter values."""

        for name, value in self.as_dict().items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        for name in self.STRICTLY_POSITIVE_FIELDS:
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be greater than zero.")

        for name in self.NONNEGATIVE_FIELDS:
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must not be negative.")

        if self.leverage_stress_threshold < self.target_leverage:
            raise ValueError(
                "leverage_stress_threshold must be greater than or "
                "equal to target_leverage."
            )

        for name in (
            "collateral_stress_threshold",
            "dealer_stress_threshold",
        ):
            value = getattr(self, name)

            if value > 1.0:
                raise ValueError(f"{name} must not exceed one.")

    def as_dict(self) -> dict[str, float]:
        """Return the parameters as a name-to-value mapping."""

        return asdict(self)
