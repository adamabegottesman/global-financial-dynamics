"""Tests for the financial state representation."""

import unittest

import numpy as np

from global_financial_dynamics.state import FinancialState


class FinancialStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = FinancialState(
            fed_policy_rate=0.04,
            treasury_yield=0.042,
            risk_asset_price=1.0,
            collateral_value=1.0,
            global_leverage=1.0,
            dollar_funding_stress=0.0,
            dealer_capacity=1.0,
            fed_liquidity_support=0.0,
        )

    def test_array_round_trip(self) -> None:
        reconstructed = FinancialState.from_array(self.state.to_array())
        self.assertEqual(reconstructed, self.state)

    def test_state_vector_has_expected_length(self) -> None:
        self.assertEqual(self.state.to_array().shape, (8,))

    def test_array_uses_float64(self) -> None:
        self.assertEqual(self.state.to_array().dtype, np.float64)

    def test_invalid_vector_shape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FinancialState.from_array([1.0, 2.0])

    def test_negative_funding_stress_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FinancialState(
                fed_policy_rate=0.04,
                treasury_yield=0.042,
                risk_asset_price=1.0,
                collateral_value=1.0,
                global_leverage=1.0,
                dollar_funding_stress=-0.1,
                dealer_capacity=1.0,
                fed_liquidity_support=0.0,
            )


if __name__ == "__main__":
    unittest.main()
