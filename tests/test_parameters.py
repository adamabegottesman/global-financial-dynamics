"""Tests for the model parameter definitions."""

import unittest

from global_financial_dynamics.parameters import ModelParameters


class ModelParametersTests(unittest.TestCase):
    def test_default_parameters_are_valid(self) -> None:
        parameters = ModelParameters()

        self.assertGreater(
            parameters.risk_asset_recovery_speed,
            0.0,
        )
        self.assertGreaterEqual(
            parameters.leverage_stress_threshold,
            parameters.target_leverage,
        )
        self.assertLessEqual(
            parameters.collateral_stress_threshold,
            1.0,
        )
        self.assertLessEqual(
            parameters.dealer_stress_threshold,
            1.0,
        )

    def test_parameters_can_be_overridden(self) -> None:
        parameters = ModelParameters(
            fed_policy_target=0.03,
            target_leverage=1.25,
            leverage_stress_threshold=1.35,
        )

        self.assertEqual(parameters.fed_policy_target, 0.03)
        self.assertEqual(parameters.target_leverage, 1.25)
        self.assertEqual(
            parameters.leverage_stress_threshold,
            1.35,
        )

    def test_nonpositive_adjustment_speed_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(treasury_adjustment_speed=0.0)

    def test_negative_sensitivity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(fed_support_effectiveness=-1.0)

    def test_leverage_threshold_below_target_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(
                target_leverage=1.0,
                leverage_stress_threshold=0.9,
            )

    def test_normalized_threshold_above_one_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(collateral_stress_threshold=1.1)

        with self.assertRaises(ValueError):
            ModelParameters(dealer_stress_threshold=1.1)

    def test_negative_financing_headroom_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(collateral_financing_headroom=-0.01)

    def test_nonpositive_forced_deleveraging_speed_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(forced_deleveraging_speed=0.0)

    def test_parameters_can_be_exported_as_dictionary(self) -> None:
        parameters = ModelParameters()
        values = parameters.as_dict()

        self.assertEqual(
            values["fed_policy_target"],
            parameters.fed_policy_target,
        )
        self.assertEqual(
            values["target_leverage"],
            parameters.target_leverage,
        )


if __name__ == "__main__":
    unittest.main()
