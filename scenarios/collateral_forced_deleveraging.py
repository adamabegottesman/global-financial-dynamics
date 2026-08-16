"""Demonstrate collateral-triggered forced deleveraging in isolation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from global_financial_dynamics.dynamics import maximum_financeable_leverage
from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.shocks import (
    CausalShockPulse,
    NAMED_SHOCK_SCENARIOS,
)
from global_financial_dynamics.simulation import SimulationResult, simulate
from global_financial_dynamics.state import FinancialState


SHOCK_START_TIME = 0.75
SHOCK_SCENARIO_KEY = "collateral_shock"
SHOCK_SEVERITY = 1.4
SIMULATION_END_TIME = 3.0

OUTPUT_DIRECTORY = Path("figures")
OUTPUT_FILE = (
    OUTPUT_DIRECTORY
    / "collateral_forced_deleveraging.png"
)


def make_collateral_shock() -> CausalShockPulse:
    """Create a pure exogenous collateral impairment."""

    scenario = NAMED_SHOCK_SCENARIOS[
        SHOCK_SCENARIO_KEY
    ]

    return CausalShockPulse(
        start_time=SHOCK_START_TIME,
        **scenario.trigger_arguments(SHOCK_SEVERITY),
    )


def financing_limit_history(
    result: SimulationResult,
    parameters: ModelParameters,
) -> np.ndarray:
    """Evaluate the algebraic collateral financing limit over time."""

    return np.array(
        [
            maximum_financeable_leverage(
                FinancialState.from_array(result.state[:, index]),
                parameters,
            )
            for index in range(result.time.size)
        ],
        dtype=np.float64,
    )


def validate_forced_deleveraging(
    result: SimulationResult,
    equilibrium: FinancialState,
    parameters: ModelParameters,
) -> None:
    """Verify that the collateral-only shock activates the new loop."""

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

    collateral = result.series("collateral_value")
    leverage = result.series("global_leverage")
    risk_assets = result.series("risk_asset_price")
    stress = result.series("dollar_funding_stress")
    financing_limit = financing_limit_history(
        result,
        parameters,
    )

    if np.min(collateral) >= 0.90:
        raise RuntimeError(
            "Collateral shock was too weak to test the financing constraint."
        )

    if np.max(leverage - financing_limit) <= 0.0:
        raise RuntimeError(
            "Collateral loss never made existing leverage infeasible."
        )

    if np.min(leverage) >= equilibrium.global_leverage:
        raise RuntimeError(
            "Financing-constraint breach did not force deleveraging."
        )

    if np.min(risk_assets) >= equilibrium.risk_asset_price:
        raise RuntimeError(
            "Forced deleveraging did not create risk-asset sale pressure."
        )

    if np.max(stress) > 1e-3:
        raise RuntimeError(
            "This isolated experiment should not require a direct funding shock."
        )


def print_summary(
    result: SimulationResult,
    parameters: ModelParameters,
) -> None:
    """Print the main extrema from the financing-constraint experiment."""

    financing_limit = financing_limit_history(
        result,
        parameters,
    )

    print("Collateral-triggered forced deleveraging")
    print("-----------------------------------------")
    print(f"Shock begins:             {SHOCK_START_TIME:.3f} years")
    scenario = NAMED_SHOCK_SCENARIOS[SHOCK_SCENARIO_KEY]

    print(
        "Shock severity:             "
        f"{SHOCK_SEVERITY:.2f}×"
    )
    print(
        "Effective collateral impulse: "
        f"{scenario.collateral_value_change * SHOCK_SEVERITY:.2f}"
    )
    print(
        "Minimum collateral:        "
        f"{np.min(result.series('collateral_value')):.4f}"
    )
    print(
        "Minimum financing limit:   "
        f"{np.min(financing_limit):.4f}"
    )
    print(
        "Maximum constraint breach: "
        f"{np.max(result.series('global_leverage') - financing_limit):.4f}"
    )
    print(
        "Minimum leverage:          "
        f"{np.min(result.series('global_leverage')):.4f}"
    )
    print(
        "Minimum risk-asset price:  "
        f"{np.min(result.series('risk_asset_price')):.4f}"
    )


def plot_experiment(
    result: SimulationResult,
    parameters: ModelParameters,
) -> None:
    """Plot collateral, financing limit, leverage, and asset feedback."""

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    financing_limit = financing_limit_history(
        result,
        parameters,
    )

    figure, axis = plt.subplots(
        figsize=(11.0, 6.5),
    )

    axis.plot(
        result.time,
        result.series("collateral_value"),
        linewidth=2.5,
        label="Collateral value",
    )
    axis.plot(
        result.time,
        financing_limit,
        linewidth=2.5,
        linestyle="--",
        label="Collateral financing limit",
    )
    axis.plot(
        result.time,
        result.series("global_leverage"),
        linewidth=2.5,
        label="Global leverage",
    )
    axis.plot(
        result.time,
        result.series("risk_asset_price"),
        linewidth=2.5,
        label="Risk asset price",
    )

    axis.axhline(
        1.0,
        linewidth=1.5,
        linestyle=":",
        label="Reference level",
    )
    axis.axvline(
        SHOCK_START_TIME,
        linewidth=1.5,
        linestyle=":",
        label="External collateral shock begins",
    )

    axis.set_title(
        "Collateral Constraint and Forced Deleveraging"
    )
    axis.set_xlabel("Simulation time (years)")
    axis.set_ylabel("Normalized level")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")

    figure.tight_layout()
    figure.savefig(OUTPUT_FILE, dpi=160)
    plt.close(figure)

    print(f"Plot saved to: {OUTPUT_FILE}")


def main() -> None:
    """Run the collateral financing-constraint experiment."""

    parameters = ModelParameters()
    equilibrium = make_equilibrium_state(parameters)

    result = simulate(
        equilibrium,
        parameters,
        shock_profile=make_collateral_shock(),
        end_time=SIMULATION_END_TIME,
        sample_count=1201,
    )

    validate_forced_deleveraging(
        result,
        equilibrium,
        parameters,
    )
    print_summary(result, parameters)
    plot_experiment(result, parameters)


if __name__ == "__main__":
    main()
