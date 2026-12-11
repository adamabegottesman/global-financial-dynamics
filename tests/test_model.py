import json
import math
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from global_financial_dynamics import (
    EQUILIBRIUM, SCENARIOS, STATE_NAMES, Params, Pulse, Stepper, rhs,
    scenario_pulse, simulate,
)

GOLDEN = Path(__file__).with_name("golden_old_model.json")
# Old fed support was stored as 2.5x the normalised support state used here.
OLD_SUPPORT_SCALE = 2.5
OLD_NAMES = {"dealer_balance_sheet_crisis": "dealer_crisis",
             "broad_systemic_crisis": "broad_crisis"}


class ParamsTest(unittest.TestCase):
    def test_defaults_valid(self):
        Params()

    def test_rejects_bad_values(self):
        for bad in (dict(stress_decay=0.0), dict(leverage_speed=-1.0),
                    dict(financing_headroom=math.nan), dict(dealer_threshold=1.2)):
            with self.assertRaises(ValueError):
                Params(**bad)


class EquilibriumTest(unittest.TestCase):
    def test_fixed_point(self):
        self.assertTrue(np.allclose(rhs(0.0, EQUILIBRIUM, Params()), 0.0))

    def test_stays_at_equilibrium(self):
        r = simulate(Params(), end_time=3.0)
        self.assertTrue(np.allclose(r.y, np.array(EQUILIBRIUM)[:, None], atol=1e-8))

    def test_recovers_after_shock(self):
        r = simulate(Params(), scenario_pulse("broad_crisis"), end_time=12.0)
        self.assertTrue(np.allclose(r.y[:, -1], EQUILIBRIUM, atol=0.02))


class BoundsTest(unittest.TestCase):
    def test_state_domain_under_extreme_shock(self):
        for name in SCENARIOS:
            r = simulate(Params(), scenario_pulse(name, 5.0), end_time=4.0)
            for state in ("price", "collateral", "dealer"):
                self.assertGreater(r.series(state).min(), 0.0, (name, state))
            for state in ("leverage", "stress", "support"):
                self.assertGreaterEqual(r.series(state).min(), -1e-9, (name, state))


class MechanismTest(unittest.TestCase):
    def test_severity_is_monotone(self):
        stress = [simulate(Params(), scenario_pulse("risk_asset_crash", s)).summary()["peak_stress"]
                  for s in (0.5, 1.0, 2.0, 3.0)]
        self.assertEqual(stress, sorted(stress))

    def test_forced_deleveraging_needs_collateral_breach(self):
        quiet = simulate(Params(), scenario_pulse("risk_asset_crash", 0.2)).summary()
        self.assertGreater(quiet["min_leverage"], 0.97)
        crash = simulate(Params(), scenario_pulse("risk_asset_crash", 1.0)).summary()
        self.assertLess(crash["min_leverage"], 0.8)

    def test_support_reduces_peak_stress(self):
        shock = scenario_pulse("risk_asset_crash", 3.0)
        on = simulate(Params(), shock).summary()
        off = simulate(replace(Params(), support_effectiveness=0.0), shock).summary()
        self.assertGreater(on["peak_support"], 0.0)
        self.assertLess(on["peak_stress"], off["peak_stress"])

    def test_support_inactive_below_threshold(self):
        s = simulate(Params(), scenario_pulse("dollar_funding_shortage", 0.5)).summary()
        self.assertEqual(s["peak_support"], 0.0)


class StepperTest(unittest.TestCase):
    def test_matches_adaptive_solver(self):
        shock = scenario_pulse("broad_crisis", 1.0)
        ref = simulate(Params(), shock, end_time=2.0, rtol=1e-10, atol=1e-12)
        stepper = Stepper(Params(), dt=0.0025)
        stepper.shocks.append(shock)
        stepper.step(800)
        self.assertAlmostEqual(stepper.t, 2.0, places=9)
        self.assertTrue(np.allclose(stepper.y, ref.y[:, -1], atol=2e-3))

    def test_reset(self):
        s = Stepper(); s.shocks.append(Pulse(0.0, price=-0.4)); s.step(50); s.reset()
        self.assertEqual((s.t, s.y, s.shocks), (0.0, list(EQUILIBRIUM), []))


class RegressionTest(unittest.TestCase):
    """New model against the 33-parameter model it replaces (commit dbb88ff)."""

    TOLERANCE = 0.06

    def test_crisis_metrics_match_old_model(self):
        for g in json.loads(GOLDEN.read_text()):
            name = OLD_NAMES.get(g["scenario"], g["scenario"])
            new = simulate(Params(), scenario_pulse(name, g["severity"])).summary()
            new["peak_support"] *= OLD_SUPPORT_SCALE
            for key in ("peak_stress", "min_price", "min_leverage", "min_dealer", "peak_support"):
                self.assertAlmostEqual(new[key], g[key], delta=self.TOLERANCE,
                                       msg=f"{name} sev={g['severity']} {key}")


class SanityTest(unittest.TestCase):
    def test_state_names(self):
        self.assertEqual(len(STATE_NAMES), len(EQUILIBRIUM))


if __name__ == "__main__":
    unittest.main()
