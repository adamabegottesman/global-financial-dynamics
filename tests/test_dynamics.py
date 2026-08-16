"""Tests for the initial dollar-credit differential equations."""

import unittest

import numpy as np

from global_financial_dynamics.dynamics import (
    financial_dynamics,
    maximum_financeable_leverage,
)
from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.shocks import CausalShockPulse
from global_financial_dynamics.state import FinancialState


class FinancialDynamicsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = ModelParameters()
        self.equilibrium = make_equilibrium_state(
            self.parameters
        )

    def derivative(
        self,
        state: FinancialState,
    ) -> np.ndarray:
        return financial_dynamics(
            0.0,
            state.to_array(),
            self.parameters,
        )

    def state_with(
        self,
        **changes: float,
    ) -> FinancialState:
        values = {
            **self.equilibrium.as_dict(),
            **changes,
        }

        return FinancialState(**values)

    def test_equilibrium_has_zero_derivative(self) -> None:
        derivative = self.derivative(
            self.equilibrium
        )

        np.testing.assert_allclose(
            derivative,
            np.zeros_like(derivative),
            atol=1e-12,
        )

    def test_policy_rate_moves_toward_target(self) -> None:
        state = self.state_with(
            fed_policy_rate=0.06
        )

        derivative = self.derivative(state)

        index = FinancialState.NAMES.index(
            "fed_policy_rate"
        )

        self.assertLess(
            derivative[index],
            0.0,
        )

    def test_equilibrium_has_financing_headroom(self) -> None:
        financing_limit = maximum_financeable_leverage(
            self.equilibrium,
            self.parameters,
        )

        self.assertGreater(
            financing_limit,
            self.equilibrium.global_leverage,
        )

    def test_small_collateral_decline_stays_inside_financing_headroom(
        self,
    ) -> None:
        state = self.state_with(
            collateral_value=0.95,
        )

        derivative = self.derivative(state)
        leverage_index = FinancialState.NAMES.index(
            "global_leverage"
        )

        self.assertAlmostEqual(
            derivative[leverage_index],
            0.0,
        )

    def test_collateral_breach_forces_deleveraging(self) -> None:
        state = self.state_with(
            collateral_value=0.80,
        )

        derivative = self.derivative(state)
        leverage_index = FinancialState.NAMES.index(
            "global_leverage"
        )

        self.assertLess(
            derivative[leverage_index],
            0.0,
        )

    def test_forced_deleveraging_creates_asset_sale_pressure(self) -> None:
        constrained_state = self.state_with(
            collateral_value=0.80,
        )
        unconstrained_state = self.state_with(
            collateral_value=1.0,
        )

        risk_index = FinancialState.NAMES.index(
            "risk_asset_price"
        )

        constrained_change = self.derivative(
            constrained_state
        )[risk_index]
        unconstrained_change = self.derivative(
            unconstrained_state
        )[risk_index]

        self.assertLess(
            constrained_change,
            unconstrained_change,
        )

    def test_small_asset_decline_recovers(self) -> None:
        state = self.state_with(
            risk_asset_price=0.98
        )

        derivative = self.derivative(state)

        index = FinancialState.NAMES.index(
            "risk_asset_price"
        )

        self.assertGreater(
            derivative[index],
            0.0,
        )

    def test_small_collateral_decline_does_not_create_stress(
        self,
    ) -> None:
        state = self.state_with(
            collateral_value=0.90
        )

        derivative = self.derivative(state)

        index = FinancialState.NAMES.index(
            "dollar_funding_stress"
        )

        self.assertEqual(
            derivative[index],
            0.0,
        )

    def test_severe_collateral_shortfall_creates_stress(
        self,
    ) -> None:
        state = self.state_with(
            collateral_value=0.80
        )

        derivative = self.derivative(state)

        index = FinancialState.NAMES.index(
            "dollar_funding_stress"
        )

        self.assertGreater(
            derivative[index],
            0.0,
        )

    def test_funding_stress_reduces_dealer_capacity(
        self,
    ) -> None:
        state = self.state_with(
            dollar_funding_stress=0.30
        )

        derivative = self.derivative(state)

        index = FinancialState.NAMES.index(
            "dealer_capacity"
        )

        self.assertLess(
            derivative[index],
            0.0,
        )

    def test_stress_above_threshold_activates_fed_support(
        self,
    ) -> None:
        state = self.state_with(
            dollar_funding_stress=0.30
        )

        derivative = self.derivative(state)

        index = FinancialState.NAMES.index(
            "fed_liquidity_support"
        )

        self.assertGreater(
            derivative[index],
            0.0,
        )

    def test_fed_support_accelerates_stress_decay(
        self,
    ) -> None:
        unsupported_state = self.state_with(
            dollar_funding_stress=0.10,
        )

        supported_state = self.state_with(
            dollar_funding_stress=0.10,
            fed_liquidity_support=0.50,
        )

        index = FinancialState.NAMES.index(
            "dollar_funding_stress"
        )

        unsupported_change = self.derivative(
            unsupported_state
        )[index]

        supported_change = self.derivative(
            supported_state
        )[index]

        self.assertLess(
            supported_change,
            unsupported_change,
        )

    def test_fed_support_improves_dealer_recovery(
        self,
    ) -> None:
        unsupported_state = self.state_with(
            dollar_funding_stress=0.30,
            dealer_capacity=0.70,
        )

        supported_state = self.state_with(
            dollar_funding_stress=0.30,
            dealer_capacity=0.70,
            fed_liquidity_support=0.50,
        )

        index = FinancialState.NAMES.index(
            "dealer_capacity"
        )

        unsupported_change = self.derivative(
            unsupported_state
        )[index]

        supported_change = self.derivative(
            supported_state
        )[index]

        self.assertGreater(
            supported_change,
            unsupported_change,
        )

    def test_internal_negative_support_trial_is_tolerated(
        self,
    ) -> None:
        state_vector = self.equilibrium.to_array()

        support_index = FinancialState.NAMES.index(
            "fed_liquidity_support"
        )

        state_vector[support_index] = -1e-12

        derivative = financial_dynamics(
            0.0,
            state_vector,
            self.parameters,
        )

        self.assertTrue(
            np.all(np.isfinite(derivative))
        )

        self.assertGreaterEqual(
            derivative[support_index],
            0.0,
        )

    def test_shock_input_changes_selected_derivatives(
        self,
    ) -> None:
        shock = CausalShockPulse(
            start_time=0.0,
            time_scale=0.1,
            risk_asset_price_change=-0.30,
            dealer_capacity_change=-0.20,
            dollar_funding_stress_change=0.15,
        )

        derivative = financial_dynamics(
            0.1,
            self.equilibrium.to_array(),
            self.parameters,
            shock,
        )

        risk_index = FinancialState.NAMES.index(
            "risk_asset_price"
        )

        dealer_index = FinancialState.NAMES.index(
            "dealer_capacity"
        )

        stress_index = FinancialState.NAMES.index(
            "dollar_funding_stress"
        )

        self.assertLess(
            derivative[risk_index],
            0.0,
        )

        self.assertLess(
            derivative[dealer_index],
            0.0,
        )

        self.assertGreater(
            derivative[stress_index],
            0.0,
        )

    def test_future_shock_does_not_change_current_derivative(
        self,
    ) -> None:
        shock = CausalShockPulse(
            start_time=1.0,
            time_scale=0.1,
            risk_asset_price_change=-0.30,
        )

        derivative = financial_dynamics(
            0.5,
            self.equilibrium.to_array(),
            self.parameters,
            shock,
        )

        np.testing.assert_allclose(
            derivative,
            np.zeros_like(derivative),
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
