import math
import unittest

from global_financial_dynamics import SCENARIOS, Pulse, scenario_pulse


class PulseTest(unittest.TestCase):
    def test_causal(self):
        pulse = Pulse(1.0, price=-0.4, stress=0.3)
        self.assertEqual(pulse(0.5), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(pulse(1.0), (0.0, 0.0, 0.0, 0.0))

    def test_integral_equals_configured_change(self):
        pulse = Pulse(0.5, scale=0.08, price=-0.4, collateral=-0.15, stress=0.3, dealer=-0.35)
        dt, total = 1e-4, [0.0] * 4
        for i in range(int(3.0 / dt)):
            for k, rate in enumerate(pulse(i * dt + dt / 2)):
                total[k] += rate * dt
        for got, want in zip(total, (-0.4, -0.15, 0.3, -0.35)):
            self.assertAlmostEqual(got, want, places=3)

    def test_validation(self):
        for bad in (dict(scale=0.0), dict(price=math.inf), dict(stress=-0.1)):
            with self.assertRaises(ValueError):
                Pulse(0.0, **bad)

    def test_scenarios_scale_linearly(self):
        for name, (price, collateral, stress, dealer) in SCENARIOS.items():
            p = scenario_pulse(name, 2.0)
            self.assertEqual((p.price, p.collateral, p.stress, p.dealer),
                             (2 * price, 2 * collateral, 2 * stress, 2 * dealer))

    def test_unknown_scenario_and_bad_severity(self):
        with self.assertRaises(KeyError):
            scenario_pulse("nope")
        with self.assertRaises(ValueError):
            scenario_pulse("broad_crisis", -1.0)


if __name__ == "__main__":
    unittest.main()
