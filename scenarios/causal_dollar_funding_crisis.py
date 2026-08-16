"""Simulate a dollar-funding crisis arriving in an equilibrium system."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.shocks import (
    CausalShockPulse,
    NAMED_SHOCK_SCENARIOS,
)
from global_financial_dynamics.simulation import SimulationResult, simulate
from global_financial_dynamics.state import FinancialState


SHOCK_START_TIME = 0.75
SHOCK_SCENARIO_KEY = "broad_systemic_crisis"
SHOCK_SEVERITY = 1.25
SIMULATION_END_TIME = 6.0

OUTPUT_DIRECTORY = Path("figures")
OUTPUT_FILE = (
    OUTPUT_DIRECTORY
    / "causal_dollar_funding_crisis.png"
)


def make_crisis_shock() -> CausalShockPulse:
    """Create a systemic preset strong enough to activate Fed support."""

    scenario = NAMED_SHOCK_SCENARIOS[
        SHOCK_SCENARIO_KEY
    ]

    return CausalShockPulse(
        start_time=SHOCK_START_TIME,
        **scenario.trigger_arguments(
            SHOCK_SEVERITY
        ),
    )


def validate_crisis_response(
    result: SimulationResult,
    equilibrium: FinancialState,
    parameters: ModelParameters,
) -> None:
    """Verify the intended causal ordering and recovery behaviour."""

    pre_shock_mask = result.time < (
        SHOCK_START_TIME - 0.05
    )

    equilibrium_history = np.repeat(
        equilibrium.to_array()[:, np.newaxis],
        np.count_nonzero(pre_shock_mask),
        axis=1,
    )

    np.testing.assert_allclose(
        result.state[:, pre_shock_mask],
        equilibrium_history,
        atol=1e-6,
    )

    stress = result.series(
        "dollar_funding_stress"
    )

    support = result.series(
        "fed_liquidity_support"
    )

    leverage = result.series(
        "global_leverage"
    )

    if np.max(stress) <= (
        parameters.fed_support_activation_threshold
    ):
        raise RuntimeError(
            "Funding stress did not cross the Fed response threshold."
        )

    if np.max(support) <= 0.0:
        raise RuntimeError(
            "Fed liquidity support was not activated."
        )

    stress_peak_time = result.time[
        int(np.argmax(stress))
    ]

    support_peak_time = result.time[
        int(np.argmax(support))
    ]

    if support_peak_time <= stress_peak_time:
        raise RuntimeError(
            "Fed support should peak after funding stress."
        )

    if np.min(leverage) >= 0.90:
        raise RuntimeError(
            "The crisis did not produce meaningful deleveraging."
        )

    if stress[-1] >= 0.01:
        raise RuntimeError(
            "Funding stress did not sufficiently dissipate."
        )


def print_summary(
    result: SimulationResult,
) -> None:
    """Print the main crisis timings and extrema."""

    series_names = (
        "risk_asset_price",
        "collateral_value",
        "global_leverage",
        "dealer_capacity",
        "dollar_funding_stress",
        "fed_liquidity_support",
    )

    print("Causal dollar-funding crisis")
    print("----------------------------")
    print(
        f"Shock begins:          "
        f"{SHOCK_START_TIME:.3f} years"
    )
    print(
        f"Shock preset:          "
        f"{NAMED_SHOCK_SCENARIOS[SHOCK_SCENARIO_KEY].label}"
    )
    print(
        f"Shock severity:        "
        f"{SHOCK_SEVERITY:.2f}×"
    )

    for name in series_names:
        values = result.series(name)

        if name in (
            "dollar_funding_stress",
            "fed_liquidity_support",
        ):
            index = int(np.argmax(values))
            label = "peak"
        else:
            index = int(np.argmin(values))
            label = "minimum"

        print(
            f"{name:23s} {label}: "
            f"{values[index]:.4f} "
            f"at year {result.time[index]:.3f}"
        )

    print(
        "Final funding stress:  "
        f"{result.series('dollar_funding_stress')[-1]:.6f}"
    )


def plot_crisis(
    result: SimulationResult,
) -> None:
    """Plot balance sheets separately from stress and policy response."""

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11.0, 8.0),
        sharex=True,
    )

    balance_axis = axes[0]
    response_axis = axes[1]

    balance_axis.plot(
        result.time,
        result.series("risk_asset_price"),
        label="Risk asset price",
        linewidth=2.0,
    )

    balance_axis.plot(
        result.time,
        result.series("collateral_value"),
        label="Collateral value",
        linewidth=2.0,
    )

    balance_axis.plot(
        result.time,
        result.series("global_leverage"),
        label="Global leverage",
        linewidth=2.0,
    )

    balance_axis.plot(
        result.time,
        result.series("dealer_capacity"),
        label="Dealer capacity",
        linewidth=2.0,
    )

    balance_axis.axhline(
        1.0,
        linewidth=1.0,
        linestyle="--",
        label="Reference level",
    )

    response_axis.plot(
        result.time,
        result.series("dollar_funding_stress"),
        label="Dollar funding stress",
        linewidth=2.0,
    )

    response_axis.plot(
        result.time,
        result.series("fed_liquidity_support"),
        label="Fed liquidity support",
        linewidth=2.0,
    )

    for axis in axes:
        axis.axvline(
            SHOCK_START_TIME,
            linewidth=1.5,
            linestyle=":",
            label="External shock begins",
        )

        axis.grid(
            True,
            alpha=0.3,
        )

        axis.legend(
            loc="best",
        )

    balance_axis.set_title(
        "Causal Dollar-Funding Crisis"
    )

    balance_axis.set_ylabel(
        "Normalized balance-sheet level"
    )

    response_axis.set_ylabel(
        "Stress and policy intensity"
    )

    response_axis.set_xlabel(
        "Simulation time (years)"
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_FILE,
        dpi=160,
    )

    plt.close(figure)

    print(f"Plot saved to: {OUTPUT_FILE}")


def main() -> None:
    """Run the causal crisis simulation."""

    parameters = ModelParameters()

    equilibrium = make_equilibrium_state(
        parameters
    )

    shock = make_crisis_shock()

    result = simulate(
        equilibrium,
        parameters,
        shock_profile=shock,
        end_time=SIMULATION_END_TIME,
        sample_count=1801,
    )

    validate_crisis_response(
        result,
        equilibrium,
        parameters,
    )

    print_summary(result)
    plot_crisis(result)


if __name__ == "__main__":
    main()
