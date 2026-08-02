"""Tests for the fixed-step real-time simulation engine."""

import unittest

import numpy as np

from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.realtime import RealtimeSimulator
from global_financial_dynamics.shocks import CausalShockPulse
from global_financial_dynamics.simulation import simulate
from global_financial_dynamics.state import FinancialState


class RealtimeSimulatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = ModelParameters()

        self.equilibrium = make_equilibrium_state(
            self.parameters
        )

    def test_equilibrium_remains_constant(self) -> None:
        simulator = RealtimeSimulator(
            self.equilibrium,
            self.parameters,
            timestep=0.01,
        )

        result = simulator.run_steps(500)

        expected = np.repeat(
            self.equilibrium.to_array()[:, np.newaxis],
            result.time.size,
            axis=1,
        )

        np.testing.assert_allclose(
            result.state,
            expected,
            atol=1e-12,
        )

    def test_single_step_advances_time(self) -> None:
        simulator = RealtimeSimulator(
            self.equilibrium,
            self.parameters,
            timestep=0.025,
        )

        returned_state = simulator.step()

        self.assertAlmostEqual(
            simulator.current_time,
            0.025,
        )

        self.assertEqual(
            returned_state,
            simulator.current_state,
        )

    def test_triggered_shock_changes_the_system(self) -> None:
        simulator = RealtimeSimulator(
            self.equilibrium,
            self.parameters,
            timestep=0.0025,
        )

        simulator.trigger_shock(
            time_scale=0.08,
            delay=0.25,
            risk_asset_price_change=-0.40,
            collateral_value_change=-0.15,
            dealer_capacity_change=-0.35,
            dollar_funding_stress_change=0.30,
        )

        result = simulator.run_steps(800)

        self.assertEqual(
            simulator.active_shock_count,
            1,
        )

        self.assertLess(
            np.min(
                result.series("risk_asset_price")
            ),
            0.80,
        )

        self.assertGreater(
            np.max(
                result.series(
                    "dollar_funding_stress"
                )
            ),
            0.15,
        )

    def test_reset_restores_initial_conditions(self) -> None:
        simulator = RealtimeSimulator(
            self.equilibrium,
            self.parameters,
            timestep=0.005,
        )

        simulator.trigger_shock(
            time_scale=0.08,
            risk_asset_price_change=-0.30,
            dollar_funding_stress_change=0.20,
        )

        simulator.run_steps(200)
        simulator.reset()

        self.assertEqual(
            simulator.current_state,
            self.equilibrium,
        )

        self.assertEqual(
            simulator.current_time,
            0.0,
        )

        self.assertEqual(
            simulator.active_shock_count,
            0,
        )

    def test_parameters_can_change_while_running(self) -> None:
        simulator = RealtimeSimulator(
            self.equilibrium,
            self.parameters,
            timestep=0.01,
        )

        changed_parameters = ModelParameters(
            fed_policy_target=0.03,
        )

        simulator.set_parameters(
            changed_parameters
        )

        updated_state = simulator.step()

        self.assertLess(
            updated_state.fed_policy_rate,
            self.equilibrium.fed_policy_rate,
        )

    def test_rk4_matches_reference_solver(self) -> None:
        shock = CausalShockPulse(
            start_time=0.50,
            time_scale=0.08,
            risk_asset_price_change=-0.40,
            collateral_value_change=-0.15,
            dealer_capacity_change=-0.35,
            dollar_funding_stress_change=0.30,
        )

        reference = simulate(
            self.equilibrium,
            self.parameters,
            shock_profile=shock,
            end_time=3.0,
            sample_count=1201,
        )

        realtime = RealtimeSimulator(
            self.equilibrium,
            self.parameters,
            timestep=0.0025,
        )

        realtime.add_shock_profile(shock)

        incremental = realtime.run_steps(1200)

        np.testing.assert_allclose(
            incremental.time,
            reference.time,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            incremental.state,
            reference.state,
            rtol=2e-3,
            atol=2e-4,
        )

    def test_invalid_timestep_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RealtimeSimulator(
                self.equilibrium,
                self.parameters,
                timestep=0.0,
            )

        simulator = RealtimeSimulator(
            self.equilibrium,
            self.parameters,
        )

        with self.assertRaises(ValueError):
            simulator.step(-0.1)


if __name__ == "__main__":
    unittest.main()
