"""Tests for the model reference equilibrium."""

import unittest

from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters


class EquilibriumTests(unittest.TestCase):
    def test_default_equilibrium_uses_default_parameters(self) -> None:
        parameters = ModelParameters()
        state = make_equilibrium_state()

        self.assertEqual(
            state.fed_policy_rate,
            parameters.fed_policy_target,
        )
        self.assertEqual(
            state.treasury_yield,
            parameters.fed_policy_target
            + parameters.treasury_term_premium,
        )
        self.assertEqual(
            state.global_leverage,
            parameters.target_leverage,
        )

    def test_custom_parameters_change_equilibrium(self) -> None:
        parameters = ModelParameters(
            fed_policy_target=0.025,
            treasury_term_premium=0.004,
            target_leverage=1.4,
            leverage_stress_threshold=1.5,
        )

        state = make_equilibrium_state(parameters)

        self.assertEqual(state.fed_policy_rate, 0.025)
        self.assertEqual(state.treasury_yield, 0.029)
        self.assertEqual(state.global_leverage, 1.4)

    def test_equilibrium_has_no_active_crisis_response(self) -> None:
        state = make_equilibrium_state()

        self.assertEqual(state.dollar_funding_stress, 0.0)
        self.assertEqual(state.fed_liquidity_support, 0.0)

    def test_normalized_equilibrium_values_are_unity(self) -> None:
        state = make_equilibrium_state()

        self.assertEqual(state.risk_asset_price, 1.0)
        self.assertEqual(state.collateral_value, 1.0)
        self.assertEqual(state.dealer_capacity, 1.0)


if __name__ == "__main__":
    unittest.main()
