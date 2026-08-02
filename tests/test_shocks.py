"""Tests for time-dependent exogenous shock profiles."""

import unittest

import numpy as np

from global_financial_dynamics.shocks import (
    CausalShockPulse,
    CompositeShock,
    NoShock,
    ShockInput,
)


class ShockProfileTests(unittest.TestCase):
    def test_no_shock_returns_zero_input(self) -> None:
        shock = NoShock()

        self.assertEqual(shock(4.0), ShockInput())

    def test_causal_pulse_is_zero_before_start(self) -> None:
        shock = CausalShockPulse(
            start_time=1.0,
            time_scale=0.1,
            risk_asset_price_change=-0.3,
        )

        self.assertEqual(shock(0.5), ShockInput())
        self.assertEqual(shock(1.0), ShockInput())

        self.assertLess(
            shock(1.1).risk_asset_price_rate,
            0.0,
        )

    def test_pulse_integrates_to_requested_change(self) -> None:
        shock = CausalShockPulse(
            start_time=1.0,
            time_scale=0.2,
            risk_asset_price_change=-0.30,
            dollar_funding_stress_change=0.15,
        )

        time = np.linspace(0.0, 6.0, 30001)

        risk_rate = np.array(
            [
                shock(sample).risk_asset_price_rate
                for sample in time
            ]
        )

        stress_rate = np.array(
            [
                shock(sample).dollar_funding_stress_rate
                for sample in time
            ]
        )

        time_steps = np.diff(time)

        integrated_risk_change = np.sum(
            0.5
            * (risk_rate[:-1] + risk_rate[1:])
            * time_steps
        )

        integrated_stress_change = np.sum(
            0.5
            * (stress_rate[:-1] + stress_rate[1:])
            * time_steps
        )

        self.assertAlmostEqual(
            integrated_risk_change,
            -0.30,
            places=4,
        )

        self.assertAlmostEqual(
            integrated_stress_change,
            0.15,
            places=4,
        )

    def test_composite_shock_sums_profiles(self) -> None:
        first = CausalShockPulse(
            start_time=0.0,
            time_scale=0.2,
            risk_asset_price_change=-0.2,
        )

        second = CausalShockPulse(
            start_time=0.0,
            time_scale=0.2,
            dollar_funding_stress_change=0.1,
        )

        combined = CompositeShock((first, second))

        time = 0.2
        combined_input = combined(time)

        self.assertEqual(
            combined_input.risk_asset_price_rate,
            first(time).risk_asset_price_rate,
        )

        self.assertEqual(
            combined_input.dollar_funding_stress_rate,
            second(time).dollar_funding_stress_rate,
        )

    def test_invalid_time_scale_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CausalShockPulse(
                start_time=1.0,
                time_scale=0.0,
            )


if __name__ == "__main__":
    unittest.main()
