"""State definitions for the global financial dynamics model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Iterable

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FinancialState:
    """State of the initial dollar-credit subsystem.

    Rates are represented as annual decimal fractions. For example, 0.04
    represents 4%.

    Normalized quantities use 1.0 as their reference level. ``global_leverage``
    is currently interpreted as the normalized stock of leveraged exposure /
    financing in use, rather than a literal debt-to-equity ratio. Funding
    stress and liquidity support use 0.0 as their inactive reference level.
    """

    fed_policy_rate: float
    treasury_yield: float
    risk_asset_price: float
    collateral_value: float
    global_leverage: float
    dollar_funding_stress: float
    dealer_capacity: float
    fed_liquidity_support: float

    NAMES: ClassVar[tuple[str, ...]] = (
        "fed_policy_rate",
        "treasury_yield",
        "risk_asset_price",
        "collateral_value",
        "global_leverage",
        "dollar_funding_stress",
        "dealer_capacity",
        "fed_liquidity_support",
    )

    def __post_init__(self) -> None:
        """Validate that the state contains physically meaningful values."""

        values = self.to_array()

        if not np.all(np.isfinite(values)):
            raise ValueError("All financial state values must be finite.")

        strictly_positive = {
            "risk_asset_price": self.risk_asset_price,
            "collateral_value": self.collateral_value,
            "dealer_capacity": self.dealer_capacity,
        }

        for name, value in strictly_positive.items():
            if value <= 0.0:
                raise ValueError(f"{name} must be greater than zero.")

        nonnegative = {
            "global_leverage": self.global_leverage,
            "dollar_funding_stress": self.dollar_funding_stress,
            "fed_liquidity_support": self.fed_liquidity_support,
        }

        for name, value in nonnegative.items():
            if value < 0.0:
                raise ValueError(f"{name} must not be negative.")

    def to_array(self) -> FloatArray:
        """Convert the named state into SciPy-compatible vector form."""

        return np.array(
            [
                self.fed_policy_rate,
                self.treasury_yield,
                self.risk_asset_price,
                self.collateral_value,
                self.global_leverage,
                self.dollar_funding_stress,
                self.dealer_capacity,
                self.fed_liquidity_support,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_array(cls, values: Iterable[float]) -> FinancialState:
        """Construct a named state from a SciPy-compatible vector."""

        array = np.asarray(tuple(values), dtype=np.float64)

        expected_shape = (len(cls.NAMES),)
        if array.shape != expected_shape:
            raise ValueError(
                f"Expected state vector shape {expected_shape}, "
                f"received {array.shape}."
            )

        return cls(*(float(value) for value in array))

    def as_dict(self) -> dict[str, float]:
        """Return the state as a name-to-value mapping."""

        return dict(zip(self.NAMES, self.to_array(), strict=True))
