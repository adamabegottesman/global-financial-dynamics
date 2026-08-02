"""Tests for the model parameter definitions."""

import unittest

from global_financial_dynamics.parameters import ModelParameters


class ModelParametersTests(unittest.TestCase):
    def test_default_parameters_are_valid(self) -> None:
        parameters = ModelParameters()

        self.assertGreater(parameters.fed_policy_adjustment_speed, 0.0)
        self.assertGreater(parameters.treasury_adjustment_speed, 0.0)
        self.assertGreaterEqual(
            parameters.fed_support_activation_threshold,
            0.0,
        )

    def test_parameters_can_be_overridden(self) -> None:
        parameters = ModelParameters(
            fed_policy_target=0.03,
            target_leverage=1.25,
        )

        self.assertEqual(parameters.fed_policy_target, 0.03)
        self.assertEqual(parameters.target_leverage, 1.25)

    def test_nonpositive_adjustment_speed_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(treasury_adjustment_speed=0.0)

    def test_negative_sensitivity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(fed_support_effectiveness=-1.0)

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
