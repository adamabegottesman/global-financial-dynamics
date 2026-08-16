"""Tests for time-dependent exogenous shock profiles."""

import unittest

import numpy as np

from global_financial_dynamics.shocks import (
    CausalShockPulse,
    CompositeShock,
    NAMED_SHOCK_SCENARIOS,
    NoShock,
    ShockInput,
    ShockScenario,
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

    def test_named_scenarios_cover_current_shock_channels(self) -> None:
        self.assertEqual(
            tuple(NAMED_SHOCK_SCENARIOS),
            (
                "risk_asset_crash",
                "dollar_funding_shortage",
                "dealer_balance_sheet_crisis",
                "collateral_shock",
                "broad_systemic_crisis",
            ),
        )

    def test_broad_systemic_preset_preserves_existing_crisis(self) -> None:
        scenario = NAMED_SHOCK_SCENARIOS[
            "broad_systemic_crisis"
        ]

        self.assertEqual(
            scenario.trigger_arguments(),
            {
                "time_scale": 0.08,
                "risk_asset_price_change": -0.40,
                "collateral_value_change": -0.15,
                "dealer_capacity_change": -0.35,
                "dollar_funding_stress_change": 0.30,
            },
        )

    def test_single_origin_presets_leave_propagation_endogenous(self) -> None:
        risk_crash = NAMED_SHOCK_SCENARIOS[
            "risk_asset_crash"
        ]
        funding_shortage = NAMED_SHOCK_SCENARIOS[
            "dollar_funding_shortage"
        ]
        dealer_crisis = NAMED_SHOCK_SCENARIOS[
            "dealer_balance_sheet_crisis"
        ]
        collateral_shock = NAMED_SHOCK_SCENARIOS[
            "collateral_shock"
        ]

        self.assertLess(risk_crash.risk_asset_price_change, 0.0)
        self.assertEqual(risk_crash.collateral_value_change, 0.0)
        self.assertEqual(risk_crash.dealer_capacity_change, 0.0)
        self.assertEqual(risk_crash.dollar_funding_stress_change, 0.0)

        self.assertGreater(
            funding_shortage.dollar_funding_stress_change,
            0.0,
        )
        self.assertEqual(funding_shortage.risk_asset_price_change, 0.0)
        self.assertLess(dealer_crisis.dealer_capacity_change, 0.0)
        self.assertLess(collateral_shock.collateral_value_change, 0.0)

    def test_scenario_severity_scales_magnitude_not_timescale(self) -> None:
        scenario = NAMED_SHOCK_SCENARIOS[
            "broad_systemic_crisis"
        ]
        scaled = scenario.trigger_arguments(1.5)

        self.assertEqual(scaled["time_scale"], 0.08)
        self.assertAlmostEqual(
            scaled["risk_asset_price_change"],
            -0.60,
        )
        self.assertAlmostEqual(
            scaled["dollar_funding_stress_change"],
            0.45,
        )

    def test_invalid_named_scenario_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ShockScenario(
                label="",
                time_scale=0.08,
            )

        with self.assertRaises(ValueError):
            ShockScenario(
                label="Bad timescale",
                time_scale=0.0,
            )


if __name__ == "__main__":
    unittest.main()
