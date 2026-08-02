"""Simulate a severe dollar-funding and collateral shock."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.simulation import SimulationResult, simulate
from global_financial_dynamics.state import FinancialState


OUTPUT_DIRECTORY = Path("figures")
OUTPUT_FILE = OUTPUT_DIRECTORY / "dollar_funding_crisis.png"


def make_crisis_state(
    parameters: ModelParameters,
) -> FinancialState:
    """Create an illustrative post-shock financial state."""

    equilibrium = make_equilibrium_state(parameters)

    return FinancialState(
        **{
            **equilibrium.as_dict(),
            "risk_asset_price": 0.70,
            "collateral_value": 0.65,
            "global_leverage": 1.30,
            "dollar_funding_stress": 0.15,
            "dealer_capacity": 0.60,
        }
    )


def print_summary(result: SimulationResult) -> None:
    """Print the main crisis and recovery metrics."""

    stress = result.series("dollar_funding_stress")
    support = result.series("fed_liquidity_support")
    leverage = result.series("global_leverage")
    risk_assets = result.series("risk_asset_price")
    dealer_capacity = result.series("dealer_capacity")

    stress_peak_index = int(np.argmax(stress))
    support_peak_index = int(np.argmax(support))
    leverage_trough_index = int(np.argmin(leverage))

    print("Dollar-funding crisis summary")
    print("-----------------------------")
    print(
        "Peak funding stress: "
        f"{stress[stress_peak_index]:.4f} "
        f"at year {result.time[stress_peak_index]:.3f}"
    )
    print(
        "Peak Fed support:    "
        f"{support[support_peak_index]:.4f} "
        f"at year {result.time[support_peak_index]:.3f}"
    )
    print(
        "Minimum leverage:    "
        f"{leverage[leverage_trough_index]:.4f} "
        f"at year {result.time[leverage_trough_index]:.3f}"
    )
    print(
        "Final risk assets:   "
        f"{risk_assets[-1]:.4f}"
    )
    print(
        "Final dealer capacity: "
        f"{dealer_capacity[-1]:.4f}"
    )
    print(
        "Final funding stress: "
        f"{stress[-1]:.6f}"
    )


def validate_crisis_response(result: SimulationResult) -> None:
    """Verify that the simulated crisis has the intended behaviour."""

    stress = result.series("dollar_funding_stress")
    support = result.series("fed_liquidity_support")
    leverage = result.series("global_leverage")
    dealer_capacity = result.series("dealer_capacity")

    if np.max(stress) <= 0.20:
        raise RuntimeError(
            "The crisis did not cross the Fed support threshold."
        )

    if np.max(support) <= 0.0:
        raise RuntimeError(
            "Fed liquidity support was not activated."
        )

    if np.min(leverage) >= leverage[0]:
        raise RuntimeError(
            "Leverage did not contract during the crisis."
        )

    if stress[-1] >= 0.01:
        raise RuntimeError(
            "Funding stress did not sufficiently dissipate."
        )

    if dealer_capacity[-1] <= 0.95:
        raise RuntimeError(
            "Dealer capacity did not recover sufficiently."
        )


def plot_crisis(result: SimulationResult) -> None:
    """Plot balance-sheet adjustment and crisis-response variables."""

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    figure, balance_axis = plt.subplots(figsize=(11.0, 6.5))
    response_axis = balance_axis.twinx()

    balance_lines = [
        balance_axis.plot(
            result.time,
            result.series("risk_asset_price"),
            label="Risk asset price",
            linewidth=2.0,
        )[0],
        balance_axis.plot(
            result.time,
            result.series("collateral_value"),
            label="Collateral value",
            linewidth=2.0,
        )[0],
        balance_axis.plot(
            result.time,
            result.series("global_leverage"),
            label="Global leverage",
            linewidth=2.0,
        )[0],
        balance_axis.plot(
            result.time,
            result.series("dealer_capacity"),
            label="Dealer capacity",
            linewidth=2.0,
        )[0],
    ]

    response_lines = [
        response_axis.plot(
            result.time,
            result.series("dollar_funding_stress"),
            label="Dollar funding stress",
            linewidth=2.0,
            linestyle="--",
        )[0],
        response_axis.plot(
            result.time,
            result.series("fed_liquidity_support"),
            label="Fed liquidity support",
            linewidth=2.0,
            linestyle=":",
        )[0],
    ]

    balance_axis.axhline(
        1.0,
        linewidth=1.0,
        linestyle="--",
        label="Reference level",
    )

    balance_axis.set_title(
        "Illustrative Dollar-Funding Crisis and Recovery"
    )
    balance_axis.set_xlabel("Simulation time (years)")
    balance_axis.set_ylabel("Normalized balance-sheet level")
    response_axis.set_ylabel("Stress and policy-response intensity")

    balance_axis.grid(True, alpha=0.3)

    all_lines = balance_lines + response_lines
    balance_axis.legend(
        all_lines,
        [line.get_label() for line in all_lines],
        loc="best",
    )

    figure.tight_layout()
    figure.savefig(OUTPUT_FILE, dpi=160)
    plt.close(figure)

    print(f"Plot saved to: {OUTPUT_FILE}")


def main() -> None:
    """Run and report the illustrative crisis simulation."""

    parameters = ModelParameters()
    initial_state = make_crisis_state(parameters)

    result = simulate(
        initial_state,
        parameters,
        end_time=5.0,
        sample_count=1001,
    )

    validate_crisis_response(result)
    print_summary(result)
    plot_crisis(result)


if __name__ == "__main__":
    main()
