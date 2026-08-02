"""Fixed-step simulation engine for interactive financial modelling."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from global_financial_dynamics.dynamics import financial_dynamics
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.shocks import (
    CausalShockPulse,
    CompositeShock,
    ShockProfile,
)
from global_financial_dynamics.simulation import SimulationResult
from global_financial_dynamics.state import FinancialState, FloatArray


_MINIMUM_POSITIVE_VALUE = 1e-12
_BOUNDARY_TOLERANCE = 1e-8

_STRICTLY_POSITIVE_STATE_NAMES = (
    "risk_asset_price",
    "collateral_value",
    "dealer_capacity",
)

_NONNEGATIVE_STATE_NAMES = (
    "global_leverage",
    "dollar_funding_stress",
    "fed_liquidity_support",
)


def _validate_step_size(step_size: float) -> float:
    """Validate and normalize a fixed integration timestep."""

    value = float(step_size)

    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            "The integration timestep must be finite and positive."
        )

    return value


def _project_completed_state(
    state_vector: FloatArray,
) -> FloatArray:
    """Project tiny numerical boundary errors into the valid domain.

    Materially negative final values are treated as evidence that the
    timestep is too large or the configured shock is physically invalid.
    """

    projected = np.asarray(
        state_vector,
        dtype=np.float64,
    ).copy()

    expected_shape = (len(FinancialState.NAMES),)

    if projected.shape != expected_shape:
        raise ValueError(
            f"Expected state vector shape {expected_shape}, "
            f"received {projected.shape}."
        )

    if not np.all(np.isfinite(projected)):
        raise RuntimeError(
            "The real-time integrator produced a non-finite state."
        )

    for name in _STRICTLY_POSITIVE_STATE_NAMES:
        index = FinancialState.NAMES.index(name)
        value = projected[index]

        if value < -_BOUNDARY_TOLERANCE:
            raise RuntimeError(
                f"{name} became materially negative. "
                "Reduce the timestep or shock magnitude."
            )

        projected[index] = max(
            value,
            _MINIMUM_POSITIVE_VALUE,
        )

    for name in _NONNEGATIVE_STATE_NAMES:
        index = FinancialState.NAMES.index(name)
        value = projected[index]

        if value < -_BOUNDARY_TOLERANCE:
            raise RuntimeError(
                f"{name} became materially negative. "
                "Reduce the timestep or shock magnitude."
            )

        projected[index] = max(value, 0.0)

    return FinancialState.from_array(
        projected
    ).to_array()


@dataclass(slots=True)
class RealtimeSimulator:
    """Advance the financial model incrementally using fixed-step RK4."""

    initial_state: FinancialState
    parameters: ModelParameters
    timestep: float = 0.0025
    start_time: float = 0.0

    _current_time: float = field(
        init=False,
        repr=False,
    )

    _state_vector: FloatArray = field(
        init=False,
        repr=False,
    )

    _shock_profiles: list[ShockProfile] = field(
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Initialize the mutable real-time simulation state."""

        self.timestep = _validate_step_size(
            self.timestep
        )

        if not math.isfinite(self.start_time):
            raise ValueError(
                "The simulation start time must be finite."
            )

        self._current_time = float(
            self.start_time
        )

        self._state_vector = (
            self.initial_state.to_array()
        )

        self._shock_profiles = []

    @property
    def current_time(self) -> float:
        """Return the current simulation time."""

        return self._current_time

    @property
    def current_state(self) -> FinancialState:
        """Return the current state in named form."""

        return FinancialState.from_array(
            self._state_vector
        )

    @property
    def active_shock_count(self) -> int:
        """Return the number of registered shock profiles."""

        return len(self._shock_profiles)

    def set_parameters(
        self,
        parameters: ModelParameters,
    ) -> None:
        """Replace the parameters used by future integration steps."""

        self.parameters = parameters

    def add_shock_profile(
        self,
        shock_profile: ShockProfile,
    ) -> None:
        """Register an externally constructed shock profile."""

        self._shock_profiles.append(
            shock_profile
        )

    def trigger_shock(
        self,
        *,
        time_scale: float,
        delay: float = 0.0,
        risk_asset_price_change: float = 0.0,
        collateral_value_change: float = 0.0,
        dealer_capacity_change: float = 0.0,
        dollar_funding_stress_change: float = 0.0,
    ) -> CausalShockPulse:
        """Create and register a shock relative to the current time."""

        if not math.isfinite(delay) or delay < 0.0:
            raise ValueError(
                "Shock delay must be finite and nonnegative."
            )

        shock = CausalShockPulse(
            start_time=(
                self._current_time
                + delay
            ),
            time_scale=time_scale,
            risk_asset_price_change=(
                risk_asset_price_change
            ),
            collateral_value_change=(
                collateral_value_change
            ),
            dealer_capacity_change=(
                dealer_capacity_change
            ),
            dollar_funding_stress_change=(
                dollar_funding_stress_change
            ),
        )

        self.add_shock_profile(shock)

        return shock

    def clear_shocks(self) -> None:
        """Remove all registered shock profiles."""

        self._shock_profiles.clear()

    def reset(
        self,
        *,
        clear_shocks: bool = True,
    ) -> FinancialState:
        """Restore the initial time and state."""

        self._current_time = float(
            self.start_time
        )

        self._state_vector = (
            self.initial_state.to_array()
        )

        if clear_shocks:
            self.clear_shocks()

        return self.current_state

    def _combined_shock_profile(
        self,
    ) -> ShockProfile | None:
        """Return the currently registered shocks as one profile."""

        if not self._shock_profiles:
            return None

        return CompositeShock(
            tuple(self._shock_profiles)
        )

    def step(
        self,
        step_size: float | None = None,
    ) -> FinancialState:
        """Advance the simulation by one RK4 timestep."""

        delta_time = (
            self.timestep
            if step_size is None
            else _validate_step_size(step_size)
        )

        time = self._current_time
        state = self._state_vector
        shock_profile = (
            self._combined_shock_profile()
        )

        first_slope = financial_dynamics(
            time,
            state,
            self.parameters,
            shock_profile,
        )

        second_slope = financial_dynamics(
            time + 0.5 * delta_time,
            state + 0.5 * delta_time * first_slope,
            self.parameters,
            shock_profile,
        )

        third_slope = financial_dynamics(
            time + 0.5 * delta_time,
            state + 0.5 * delta_time * second_slope,
            self.parameters,
            shock_profile,
        )

        fourth_slope = financial_dynamics(
            time + delta_time,
            state + delta_time * third_slope,
            self.parameters,
            shock_profile,
        )

        next_state = state + (
            delta_time
            / 6.0
        ) * (
            first_slope
            + 2.0 * second_slope
            + 2.0 * third_slope
            + fourth_slope
        )

        self._state_vector = (
            _project_completed_state(
                next_state
            )
        )

        self._current_time = (
            time + delta_time
        )

        return self.current_state

    def run_steps(
        self,
        step_count: int,
        *,
        step_size: float | None = None,
    ) -> SimulationResult:
        """Advance repeatedly and record every completed state."""

        if (
            not isinstance(step_count, int)
            or isinstance(step_count, bool)
            or step_count < 0
        ):
            raise ValueError(
                "step_count must be a nonnegative integer."
            )

        times = np.empty(
            step_count + 1,
            dtype=np.float64,
        )

        states = np.empty(
            (
                len(FinancialState.NAMES),
                step_count + 1,
            ),
            dtype=np.float64,
        )

        times[0] = self._current_time
        states[:, 0] = self._state_vector

        for index in range(1, step_count + 1):
            self.step(step_size)

            times[index] = self._current_time
            states[:, index] = self._state_vector

        return SimulationResult(
            time=times,
            state=states,
        )
