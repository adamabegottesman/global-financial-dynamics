"""Numerical simulation interface for the financial dynamics model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from global_financial_dynamics.dynamics import financial_dynamics
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.state import FinancialState


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Numerical result returned by a financial-system simulation."""

    time: FloatArray
    state: FloatArray

    def __post_init__(self) -> None:
        """Validate the dimensions of the stored simulation output."""

        if self.time.ndim != 1:
            raise ValueError("Simulation time must be one-dimensional.")

        expected_shape = (
            len(FinancialState.NAMES),
            self.time.size,
        )

        if self.state.shape != expected_shape:
            raise ValueError(
                f"Expected state history shape {expected_shape}, "
                f"received {self.state.shape}."
            )

        if not np.all(np.isfinite(self.time)):
            raise ValueError("Simulation time must contain finite values.")

        if not np.all(np.isfinite(self.state)):
            raise ValueError("Simulation state must contain finite values.")

    def series(self, name: str) -> FloatArray:
        """Return the simulated history for one named state variable."""

        try:
            index = FinancialState.NAMES.index(name)
        except ValueError as error:
            raise KeyError(f"Unknown state variable: {name}") from error

        return self.state[index]

    def initial_state(self) -> FinancialState:
        """Return the first simulated state in named form."""

        return FinancialState.from_array(self.state[:, 0])

    def final_state(self) -> FinancialState:
        """Return the final simulated state in named form."""

        return FinancialState.from_array(self.state[:, -1])


def simulate(
    initial_state: FinancialState,
    parameters: ModelParameters,
    *,
    start_time: float = 0.0,
    end_time: float = 5.0,
    sample_count: int = 501,
    relative_tolerance: float = 1e-8,
    absolute_tolerance: float = 1e-10,
) -> SimulationResult:
    """Integrate the financial-system dynamics over time.

    Simulation time is currently measured in years.

    Parameters
    ----------
    initial_state:
        State at the beginning of the simulation.
    parameters:
        Fixed coefficients used by the differential equations.
    start_time:
        Initial simulation time.
    end_time:
        Final simulation time.
    sample_count:
        Number of evenly spaced output samples.
    relative_tolerance:
        Relative numerical integration tolerance.
    absolute_tolerance:
        Absolute numerical integration tolerance.
    """

    if not np.isfinite(start_time) or not np.isfinite(end_time):
        raise ValueError("Simulation times must be finite.")

    if end_time <= start_time:
        raise ValueError("end_time must be greater than start_time.")

    if sample_count < 2:
        raise ValueError("sample_count must be at least two.")

    if relative_tolerance <= 0.0:
        raise ValueError("relative_tolerance must be greater than zero.")

    if absolute_tolerance <= 0.0:
        raise ValueError("absolute_tolerance must be greater than zero.")

    evaluation_times = np.linspace(
        start_time,
        end_time,
        sample_count,
        dtype=np.float64,
    )

    solution = solve_ivp(
        fun=lambda time, state: financial_dynamics(
            time,
            state,
            parameters,
        ),
        t_span=(start_time, end_time),
        y0=initial_state.to_array(),
        t_eval=evaluation_times,
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    )

    if not solution.success:
        raise RuntimeError(
            f"Financial simulation failed: {solution.message}"
        )

    return SimulationResult(
        time=np.asarray(solution.t, dtype=np.float64),
        state=np.asarray(solution.y, dtype=np.float64),
    )
