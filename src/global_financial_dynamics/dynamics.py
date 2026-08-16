"""Differential equations for the initial dollar-credit subsystem."""

from __future__ import annotations

import numpy as np

from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.shocks import ShockInput, ShockProfile
from global_financial_dynamics.state import FinancialState, FloatArray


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

_MINIMUM_POSITIVE_VALUE = 1e-12


def _positive_part(value: float) -> float:
    """Return the positive part of a scalar value."""

    return max(value, 0.0)


def _project_state_vector(
    state_vector: FloatArray,
) -> FloatArray:
    """Project an internal solver state into the valid domain."""

    projected = np.asarray(
        state_vector,
        dtype=np.float64,
    ).copy()

    for name in _STRICTLY_POSITIVE_STATE_NAMES:
        index = FinancialState.NAMES.index(name)
        projected[index] = max(
            projected[index],
            _MINIMUM_POSITIVE_VALUE,
        )

    for name in _NONNEGATIVE_STATE_NAMES:
        index = FinancialState.NAMES.index(name)
        projected[index] = max(
            projected[index],
            0.0,
        )

    return projected


def _enforce_boundary_derivatives(
    raw_state_vector: FloatArray,
    derivative: FloatArray,
) -> FloatArray:
    """Prevent constrained states from moving farther outside bounds."""

    corrected = derivative.copy()

    constrained_names = (
        *_STRICTLY_POSITIVE_STATE_NAMES,
        *_NONNEGATIVE_STATE_NAMES,
    )

    for name in constrained_names:
        index = FinancialState.NAMES.index(name)

        if raw_state_vector[index] <= 0.0:
            corrected[index] = max(
                corrected[index],
                0.0,
            )

    return corrected


def maximum_financeable_leverage(
    state: FinancialState,
    parameters: ModelParameters,
) -> float:
    """Return the collateral-backed ceiling on leveraged exposure.

    ``global_leverage`` is a normalized stock of leveraged exposure in use.
    At the reference state, collateral provides a configurable amount of
    financing headroom above that exposure. As collateral loses value, the
    amount of exposure that can remain financed falls proportionally.
    """

    return (
        parameters.target_leverage
        * (1.0 + parameters.collateral_financing_headroom)
        * state.collateral_value
    )


def financial_dynamics(
    time: float,
    state_vector: FloatArray,
    parameters: ModelParameters,
    shock_profile: ShockProfile | None = None,
) -> FloatArray:
    """Calculate the instantaneous derivative of the financial state.

    Endogenous balance-sheet dynamics and optional exogenous shock inputs
    are evaluated independently and then combined.
    """

    raw_state_vector = np.asarray(
        state_vector,
        dtype=np.float64,
    )

    projected_state_vector = _project_state_vector(
        raw_state_vector
    )

    state = FinancialState.from_array(
        projected_state_vector
    )

    external_input = (
        shock_profile(time)
        if shock_profile is not None
        else ShockInput()
    )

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

    financing_leverage_limit = maximum_financeable_leverage(
        state,
        parameters,
    )

    financing_constraint_breach = _positive_part(
        state.global_leverage
        - financing_leverage_limit
    )

    forced_deleveraging_rate = (
        parameters.forced_deleveraging_speed
        * financing_constraint_breach
    )

    risk_asset_return = (
        parameters.risk_asset_recovery_speed
        * (1.0 - state.risk_asset_price)
        - parameters.risk_asset_rate_sensitivity
        * excess_treasury_yield
        - parameters.risk_asset_stress_sensitivity
        * state.dollar_funding_stress
        - parameters.risk_asset_forced_sale_sensitivity
        * forced_deleveraging_rate
    )

    risk_asset_price_change = (
        state.risk_asset_price
        * (
            risk_asset_return
            + external_input.risk_asset_price_rate
        )
    )

    collateral_value_change = (
        parameters.collateral_adjustment_speed
        * (
            state.risk_asset_price
            - state.collateral_value
        )
        + state.collateral_value
        * external_input.collateral_value_rate
    )

    desired_leverage = (
        parameters.target_leverage
        * state.dealer_capacity
        * np.exp(
            -parameters.leverage_stress_sensitivity
            * state.dollar_funding_stress
        )
    )

    voluntary_leverage_change = (
        parameters.leverage_adjustment_speed
        * (
            desired_leverage
            - state.global_leverage
        )
    )

    global_leverage_change = (
        voluntary_leverage_change
        - forced_deleveraging_rate
    )

    excess_leverage = _positive_part(
        state.global_leverage
        - parameters.leverage_stress_threshold
    )

    collateral_shortfall = _positive_part(
        parameters.collateral_stress_threshold
        - state.collateral_value
    )

    dealer_capacity_shortfall = _positive_part(
        parameters.dealer_stress_threshold
        - state.dealer_capacity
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
        + external_input.dollar_funding_stress_rate
    )

    unused_dealer_capacity = _positive_part(
        1.0 - state.dealer_capacity
    )

    dealer_capacity_change = (
        parameters.dealer_capacity_recovery_speed
        * (1.0 - state.dealer_capacity)
        - parameters.dealer_capacity_stress_sensitivity
        * state.dollar_funding_stress
        * state.dealer_capacity
        + parameters.fed_support_dealer_effectiveness
        * state.fed_liquidity_support
        * unused_dealer_capacity
        + state.dealer_capacity
        * external_input.dealer_capacity_rate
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

    derivative = np.array(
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

    return _enforce_boundary_derivatives(
        raw_state_vector,
        derivative,
    )
