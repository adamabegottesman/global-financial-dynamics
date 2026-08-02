"""Differential equations for the initial dollar-credit subsystem."""

from __future__ import annotations

import numpy as np

from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.state import FinancialState, FloatArray


def _positive_part(value: float) -> float:
    """Return the positive part of a scalar value."""

    return max(value, 0.0)


def financial_dynamics(
    time: float,
    state_vector: FloatArray,
    parameters: ModelParameters,
) -> FloatArray:
    """Calculate the instantaneous derivative of the financial state.

    Parameters
    ----------
    time:
        Simulation time in years. The initial autonomous model does not yet
        use time directly, but SciPy requires it in the function signature.
    state_vector:
        Current financial state in vector form.
    parameters:
        Fixed model coefficients.

    Returns
    -------
    FloatArray
        Derivatives in the same order as ``FinancialState.NAMES``.
    """

    del time

    state = FinancialState.from_array(state_vector)

    equilibrium_treasury_yield = (
        parameters.fed_policy_target
        + parameters.treasury_term_premium
    )

    fed_policy_rate_change = (
        parameters.fed_policy_adjustment_speed
        * (
            parameters.fed_policy_target
            - state.fed_policy_rate
        )
    )

    treasury_yield_target = (
        state.fed_policy_rate
        + parameters.treasury_term_premium
    )

    treasury_yield_change = (
        parameters.treasury_adjustment_speed
        * (
            treasury_yield_target
            - state.treasury_yield
        )
    )

    excess_treasury_yield = (
        state.treasury_yield
        - equilibrium_treasury_yield
    )

    risk_asset_return = (
        parameters.risk_asset_baseline_growth
        * (1.0 - state.risk_asset_price)
        - parameters.risk_asset_rate_sensitivity
        * excess_treasury_yield
        - parameters.risk_asset_stress_sensitivity
        * state.dollar_funding_stress
    )

    risk_asset_price_change = (
        state.risk_asset_price
        * risk_asset_return
    )

    collateral_value_change = (
        parameters.collateral_adjustment_speed
        * (
            state.risk_asset_price
            - state.collateral_value
        )
    )

    desired_leverage = (
        parameters.target_leverage
        * state.dealer_capacity
        * np.exp(
            -parameters.leverage_stress_sensitivity
            * state.dollar_funding_stress
        )
    )

    global_leverage_change = (
        parameters.leverage_adjustment_speed
        * (
            desired_leverage
            - state.global_leverage
        )
    )

    excess_leverage = _positive_part(
        state.global_leverage
        - parameters.target_leverage
    )

    collateral_shortfall = _positive_part(
        1.0 - state.collateral_value
    )

    dealer_capacity_shortfall = _positive_part(
        1.0 - state.dealer_capacity
    )

    funding_stress_creation = (
        parameters.funding_stress_leverage_sensitivity
        * excess_leverage
        + parameters.funding_stress_collateral_sensitivity
        * collateral_shortfall
        + parameters.funding_stress_dealer_sensitivity
        * dealer_capacity_shortfall
    )

    effective_stress_decay = (
        parameters.funding_stress_decay_speed
        + parameters.fed_support_effectiveness
        * state.fed_liquidity_support
    )

    dollar_funding_stress_change = (
        funding_stress_creation
        - effective_stress_decay
        * state.dollar_funding_stress
    )

    dealer_capacity_change = (
        parameters.dealer_capacity_recovery_speed
        * (1.0 - state.dealer_capacity)
        - parameters.dealer_capacity_stress_sensitivity
        * state.dollar_funding_stress
        * state.dealer_capacity
    )

    support_activation = _positive_part(
        state.dollar_funding_stress
        - parameters.fed_support_activation_threshold
    )

    fed_liquidity_support_change = (
        parameters.fed_support_response_speed
        * support_activation
        - parameters.fed_support_decay_speed
        * state.fed_liquidity_support
    )

    return np.array(
        [
            fed_policy_rate_change,
            treasury_yield_change,
            risk_asset_price_change,
            collateral_value_change,
            global_leverage_change,
            dollar_funding_stress_change,
            dealer_capacity_change,
            fed_liquidity_support_change,
        ],
        dtype=np.float64,
    )
