"""Tests for the initial dollar-credit differential equations."""

import unittest

import numpy as np

from global_financial_dynamics.dynamics import financial_dynamics
from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.state import FinancialState


class FinancialDynamicsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = ModelParameters()
        self.equilibrium = make_equilibrium_state(self.parameters)

    def derivative(self, state: FinancialState) -> np.ndarray:
        return financial_dynamics(
            0.0,
            state.to_array(),
            self.parameters,
        )

    def state_with(self, **changes: float) -> FinancialState:
        values = {
            **self.equilibrium.as_dict(),
            **changes,
        }

        return FinancialState(**values)

    def test_equilibrium_has_zero_derivative(self) -> None:
        derivative = self.derivative(self.equilibrium)

        np.testing.assert_allclose(
            derivative,
            np.zeros_like(derivative),
            atol=1e-12,
        )

    def test_policy_rate_moves_toward_target(self) -> None:
        state = self.state_with(fed_policy_rate=0.06)
        derivative = self.derivative(state)

        self.assertLess(
            derivative[
                FinancialState.NAMES.index("fed_policy_rate")
            ],
            0.0,
        )

    def test_small_asset_decline_recovers(self) -> None:
        state = self.state_with(risk_asset_price=0.98)
        derivative = self.derivative(state)

        self.assertGreater(
            derivative[
                FinancialState.NAMES.index("risk_asset_price")
            ],
            0.0,
        )

    def test_small_collateral_decline_does_not_create_stress(
        self,
    ) -> None:
        state = self.state_with(collateral_value=0.90)
        derivative = self.derivative(state)

        self.assertEqual(
            derivative[
                FinancialState.NAMES.index(
                    "dollar_funding_stress"
                )
            ],
            0.0,
        )

    def test_severe_collateral_shortfall_creates_stress(
        self,
    ) -> None:
        state = self.state_with(collateral_value=0.80)
        derivative = self.derivative(state)

        self.assertGreater(
            derivative[
                FinancialState.NAMES.index(
                    "dollar_funding_stress"
                )
            ],
            0.0,
        )

    def test_funding_stress_reduces_dealer_capacity(self) -> None:
        state = self.state_with(dollar_funding_stress=0.30)
        derivative = self.derivative(state)

        self.assertLess(
            derivative[
                FinancialState.NAMES.index("dealer_capacity")
            ],
            0.0,
        )

    def test_stress_above_threshold_activates_fed_support(
        self,
    ) -> None:
        state = self.state_with(dollar_funding_stress=0.30)
        derivative = self.derivative(state)

        self.assertGreater(
            derivative[
                FinancialState.NAMES.index(
                    "fed_liquidity_support"
                )
            ],
            0.0,
        )

    def test_fed_support_accelerates_stress_decay(self) -> None:
        unsupported_state = self.state_with(
            dollar_funding_stress=0.10,
        )

        supported_state = self.state_with(
            dollar_funding_stress=0.10,
            fed_liquidity_support=0.50,
        )

        stress_index = FinancialState.NAMES.index(
            "dollar_funding_stress"
        )

        unsupported_change = self.derivative(
            unsupported_state
        )[stress_index]

        supported_change = self.derivative(
            supported_state
        )[stress_index]

        self.assertLess(
            supported_change,
            unsupported_change,
        )

    def test_fed_support_improves_dealer_recovery(self) -> None:
        unsupported_state = self.state_with(
            dollar_funding_stress=0.30,
            dealer_capacity=0.70,
        )

        supported_state = self.state_with(
            dollar_funding_stress=0.30,
            dealer_capacity=0.70,
            fed_liquidity_support=0.50,
        )

        dealer_index = FinancialState.NAMES.index(
            "dealer_capacity"
        )

        unsupported_change = self.derivative(
            unsupported_state
        )[dealer_index]

        supported_change = self.derivative(
            supported_state
        )[dealer_index]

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

        self.assertTrue(np.all(np.isfinite(derivative)))
        self.assertGreaterEqual(
            derivative[support_index],
            0.0,
        )

        
if __name__ == "__main__":
    unittest.main()
