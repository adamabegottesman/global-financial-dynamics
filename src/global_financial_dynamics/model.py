"""Lean dollar-funding crisis model: six states, seventeen parameters.

Time is in years. Every state is normalised so that 1.0 (or 0.0 for stress
and support) is the undisturbed reference level.

States
------
P  risk-asset price
C  collateral value (marks to P with a lag, so haircuts trail prices)
L  leveraged exposure in use
S  dollar-funding stress
D  dealer balance-sheet capacity
F  central-bank liquidity support (normalised; zero when inactive)

Causal loop: a price or dealer shock weakens collateral and dealers, which
raises funding stress S; stress cuts desired leverage, and leverage above the
collateral-backed ceiling is sold off (forced deleveraging), which pushes
price down again. Support F switches on once S passes a threshold and
accelerates the decay of S.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

STATE_NAMES = ("price", "collateral", "leverage", "stress", "dealer", "support")
EQUILIBRIUM = (1.0, 1.0, 1.0, 0.0, 1.0, 0.0)

# Lag of liquidity support behind stress (years). Fixed: only the product of
# gain and effectiveness is identifiable, so one free parameter is enough.
SUPPORT_LAG = 0.5


@dataclass(frozen=True, slots=True)
class Params:
    """Model coefficients (illustrative, not empirically calibrated)."""

    # risk-asset price
    price_recovery: float = 0.8
    price_stress_sensitivity: float = 0.8
    forced_sale_sensitivity: float = 0.8
    # collateral-backed financing ceiling on leverage
    collateral_speed: float = 8.0
    financing_headroom: float = 0.10
    forced_deleveraging_speed: float = 12.0
    # voluntary leverage
    leverage_speed: float = 1.5
    leverage_stress_sensitivity: float = 2.0
    # funding stress
    stress_decay: float = 4.0
    collateral_threshold: float = 0.85
    collateral_sensitivity: float = 4.0
    dealer_threshold: float = 0.80
    dealer_sensitivity: float = 3.0
    # dealer capacity
    dealer_recovery: float = 2.0
    dealer_stress_sensitivity: float = 1.0
    # central-bank support (set effectiveness to 0 to switch it off)
    support_threshold: float = 0.20
    support_effectiveness: float = 20.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{f.name} must be finite and non-negative.")
        for name in ("price_recovery", "collateral_speed", "forced_deleveraging_speed",
                     "leverage_speed", "stress_decay", "dealer_recovery"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive.")
        if self.collateral_threshold > 1.0 or self.dealer_threshold > 1.0:
            raise ValueError("Stress thresholds must not exceed one.")


def rhs(t: float, y, p: Params, shock=None) -> list[float]:
    """Time derivative of (P, C, L, S, D, F).

    ``shock(t)`` returns shock rates (price, collateral, stress, dealer).
    The equations keep P, D > 0 and L, S, F >= 0 on their own as long as the
    stress shock is non-negative; the clamps only guard solver stages.
    """

    # Solver stages can step slightly outside the valid domain; clamp locally.
    price = max(y[0], 1e-12)
    collateral = max(y[1], 1e-12)
    leverage = max(y[2], 0.0)
    stress = max(y[3], 0.0)
    dealer = max(y[4], 1e-12)
    support = max(y[5], 0.0)
    price_rate, collateral_rate, stress_rate, dealer_rate = (
        shock(t) if shock else (0.0, 0.0, 0.0, 0.0)
    )

    ceiling = (1.0 + p.financing_headroom) * collateral
    forced = p.forced_deleveraging_speed * max(leverage - ceiling, 0.0)

    d_price = price * (
        p.price_recovery * (1.0 - price)
        - p.price_stress_sensitivity * stress
        - p.forced_sale_sensitivity * forced
        + price_rate
    )
    d_collateral = p.collateral_speed * (price - collateral) + collateral * collateral_rate
    d_leverage = (
        p.leverage_speed
        * (dealer * math.exp(-p.leverage_stress_sensitivity * stress) - leverage)
        - forced
    )
    creation = (
        p.collateral_sensitivity * max(p.collateral_threshold - collateral, 0.0)
        + p.dealer_sensitivity * max(p.dealer_threshold - dealer, 0.0)
    )
    d_stress = (
        creation
        - (p.stress_decay + p.support_effectiveness * support) * stress
        + stress_rate
    )
    d_dealer = (
        p.dealer_recovery * (1.0 - dealer)
        - p.dealer_stress_sensitivity * stress * dealer
        + dealer * dealer_rate
    )
    d_support = (max(stress - p.support_threshold, 0.0) - support) / SUPPORT_LAG
    return [d_price, d_collateral, d_leverage, d_stress, d_dealer, d_support]


@dataclass(frozen=True, slots=True)
class Result:
    """Sampled trajectory: ``y`` has shape (6, n_times)."""

    t: FloatArray
    y: FloatArray

    def series(self, name: str) -> FloatArray:
        return self.y[STATE_NAMES.index(name)]

    def summary(self) -> dict[str, float]:
        """Headline crisis metrics."""

        return {
            "peak_stress": float(self.series("stress").max()),
            "min_price": float(self.series("price").min()),
            "min_leverage": float(self.series("leverage").min()),
            "min_dealer": float(self.series("dealer").min()),
            "peak_support": float(self.series("support").max()),
        }


def simulate(
    params: Params,
    shock=None,
    *,
    end_time: float = 4.0,
    samples: int = 401,
    initial=EQUILIBRIUM,
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> Result:
    """Integrate from ``initial`` (default: equilibrium) to ``end_time``."""

    from scipy.integrate import solve_ivp

    if end_time <= 0.0 or samples < 2:
        raise ValueError("end_time must be positive and samples >= 2.")
    t_eval = np.linspace(0.0, end_time, samples)
    sol = solve_ivp(
        rhs, (0.0, end_time), list(initial), t_eval=t_eval,
        args=(params, shock), rtol=rtol, atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    return Result(sol.t, sol.y)


class Stepper:
    """Fixed-step RK4 integrator for interactive use."""

    def __init__(self, params: Params | None = None, dt: float = 0.005):
        if dt <= 0.0:
            raise ValueError("dt must be positive.")
        self.params = params or Params()
        self.dt = dt
        self.shocks: list = []
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self.y = list(EQUILIBRIUM)
        self.shocks.clear()

    def _shock(self, t: float):
        return tuple(map(sum, zip(*(s(t) for s in self.shocks)))) if self.shocks else (0.0, 0.0, 0.0, 0.0)

    def step(self, n: int = 1) -> list[float]:
        p, h = self.params, self.dt
        for _ in range(n):
            t, y = self.t, self.y
            k1 = rhs(t, y, p, self._shock)
            k2 = rhs(t + h / 2, [a + h / 2 * b for a, b in zip(y, k1)], p, self._shock)
            k3 = rhs(t + h / 2, [a + h / 2 * b for a, b in zip(y, k2)], p, self._shock)
            k4 = rhs(t + h, [a + h * b for a, b in zip(y, k3)], p, self._shock)
            self.y = [a + h / 6 * (b + 2 * c + 2 * d + e)
                      for a, b, c, d, e in zip(y, k1, k2, k3, k4)]
            for i in (2, 3, 5):  # leverage, stress, support stay non-negative
                self.y[i] = max(self.y[i], 0.0)
            self.t += h
        return self.y
