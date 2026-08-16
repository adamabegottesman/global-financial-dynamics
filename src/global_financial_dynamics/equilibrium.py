"""Reference equilibrium definitions for the financial model."""

from __future__ import annotations

from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.state import FinancialState


def make_equilibrium_state(
    parameters: ModelParameters | None = None,
) -> FinancialState:
    """Create the reference state implied by the model parameters.

    The initial model uses normalized values of 1.0 for asset prices,
    collateral, leveraged exposure, and dealer capacity.

    Dollar funding stress and Federal Reserve liquidity support are zero in
    equilibrium because no funding disruption is present.
    """

    active_parameters = parameters or ModelParameters()

    return FinancialState(
        fed_policy_rate=active_parameters.fed_policy_target,
        treasury_yield=(
            active_parameters.fed_policy_target
            + active_parameters.treasury_term_premium
        ),
        risk_asset_price=1.0,
        collateral_value=1.0,
        global_leverage=active_parameters.target_leverage,
        dollar_funding_stress=0.0,
        dealer_capacity=1.0,
        fed_liquidity_support=0.0,
    )
