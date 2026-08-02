"""Tests for the financial-system simulation interface."""

import unittest

import numpy as np

from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.shocks import CausalShockPulse
from global_financial_dynamics.simulation import simulate
from global_financial_dynamics.state import FinancialState


class SimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = ModelParameters()
        self.equilibrium = make_equilibrium_state(
            self.parameters
        )

    def test_equilibrium_remains_constant(self) -> None:
        result = simulate(
            self.equilibrium,
            self.parameters,
            end_time=2.0,
            sample_count=101,
        )

        expected = np.repeat(
            self.equilibrium.to_array()[:, np.newaxis],
            result.time.size,
            axis=1,
        )

        np.testing.assert_allclose(
            result.state,
            expected,
            atol=1e-10,
        )

    def test_result_contains_requested_number_of_samples(
        self,
    ) -> None:
        result = simulate(
            self.equilibrium,
            self.parameters,
            end_time=1.0,
            sample_count=51,
        )

        self.assertEqual(
            result.time.shape,
            (51,),
        )

        self.assertEqual(
            result.state.shape,
            (
                len(FinancialState.NAMES),
                51,
            ),
        )

    def test_named_series_matches_state_index(self) -> None:
        result = simulate(
            self.equilibrium,
            self.parameters,
            end_time=1.0,
            sample_count=11,
        )

        risk_asset_index = FinancialState.NAMES.index(
            "risk_asset_price"
        )

        np.testing.assert_array_equal(
            result.series("risk_asset_price"),
            result.state[risk_asset_index],
        )

    def test_initial_and_final_states_are_available(
        self,
    ) -> None:
        result = simulate(
            self.equilibrium,
            self.parameters,
            end_time=1.0,
            sample_count=11,
        )

        self.assertEqual(
            result.initial_state(),
            self.equilibrium,
        )

        self.assertEqual(
            result.final_state(),
            self.equilibrium,
        )

    def test_unknown_series_name_is_rejected(self) -> None:
        result = simulate(
            self.equilibrium,
            self.parameters,
            end_time=1.0,
            sample_count=11,
        )

        with self.assertRaises(KeyError):
            result.series("unknown_state")

    def test_invalid_time_range_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(
                self.equilibrium,
                self.parameters,
                start_time=1.0,
                end_time=1.0,
            )

    def test_invalid_sample_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(
                self.equilibrium,
                self.parameters,
                sample_count=1,
            )

    def test_future_shock_leaves_pre_shock_state_unchanged(
        self,
    ) -> None:
        shock = CausalShockPulse(
            start_time=1.0,
            time_scale=0.1,
            risk_asset_price_change=-0.30,
        )

        result = simulate(
            self.equilibrium,
            self.parameters,
            shock_profile=shock,
            end_time=0.5,
            sample_count=51,
        )

        expected = np.repeat(
            self.equilibrium.to_array()[:, np.newaxis],
            result.time.size,
            axis=1,
        )

        np.testing.assert_allclose(
            result.state,
            expected,
            atol=1e-10,
        )

    def test_shock_produces_dynamic_departure_from_equilibrium(
        self,
    ) -> None:
        shock = CausalShockPulse(
            start_time=0.5,
            time_scale=0.1,
            risk_asset_price_change=-0.30,
            dealer_capacity_change=-0.25,
            dollar_funding_stress_change=0.15,
        )

        result = simulate(
            self.equilibrium,
            self.parameters,
            shock_profile=shock,
            end_time=3.0,
            sample_count=601,
        )

        self.assertLess(
            np.min(
                result.series("risk_asset_price")
            ),
            0.90,
        )

        self.assertLess(
            np.min(
                result.series("dealer_capacity")
            ),
            0.90,
        )

        self.assertGreater(
            np.max(
                result.series(
                    "dollar_funding_stress"
                )
            ),
            0.05,
        )


if __name__ == "__main__":
    unittest.main()
