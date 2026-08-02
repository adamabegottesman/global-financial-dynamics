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

    def test_equilibrium_has_zero_derivative(self) -> None:
        derivative = self.derivative(self.equilibrium)

        np.testing.assert_allclose(
            derivative,
            np.zeros_like(derivative),
            atol=1e-12,
        )

    def test_policy_rate_moves_toward_target(self) -> None:
        state = FinancialState(
            **{
                **self.equilibrium.as_dict(),
                "fed_policy_rate": 0.06,
            }
        )

        derivative = self.derivative(state)

        self.assertLess(derivative[0], 0.0)

    def test_collateral_shortfall_creates_funding_stress(self) -> None:
        state = FinancialState(
            **{
                **self.equilibrium.as_dict(),
                "collateral_value": 0.8,
            }
        )

        derivative = self.derivative(state)

        stress_index = FinancialState.NAMES.index(
            "dollar_funding_stress"
        )
        self.assertGreater(derivative[stress_index], 0.0)

    def test_funding_stress_reduces_dealer_capacity(self) -> None:
        state = FinancialState(
            **{
                **self.equilibrium.as_dict(),
                "dollar_funding_stress": 0.3,
            }
        )

        derivative = self.derivative(state)

        dealer_index = FinancialState.NAMES.index(
            "dealer_capacity"
        )
        self.assertLess(derivative[dealer_index], 0.0)

    def test_stress_above_threshold_activates_fed_support(self) -> None:
        state = FinancialState(
            **{
                **self.equilibrium.as_dict(),
                "dollar_funding_stress": 0.3,
            }
        )

        derivative = self.derivative(state)

        support_index = FinancialState.NAMES.index(
            "fed_liquidity_support"
        )
        self.assertGreater(derivative[support_index], 0.0)

    def test_fed_support_accelerates_stress_decay(self) -> None:
        unsupported_state = FinancialState(
            **{
                **self.equilibrium.as_dict(),
                "dollar_funding_stress": 0.1,
            }
        )

        supported_state = FinancialState(
            **{
                **unsupported_state.as_dict(),
                "fed_liquidity_support": 0.5,
            }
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

        self.assertLess(supported_change, unsupported_change)


if __name__ == "__main__":
    unittest.main()
