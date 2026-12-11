# MACRO: lean global financial dynamics

A small dynamical-system model of dollar-funding stress: how a price,
collateral or dealer shock turns into forced deleveraging and funding stress,
and when central-bank liquidity support switches on. Six states, seventeen
parameters, time in years. The values are illustrative, not calibrated.

| State | Meaning | Reference |
|---|---|---|
| `price` | risk-asset price | 1 |
| `collateral` | collateral value, marks to price with a lag | 1 |
| `leverage` | leveraged exposure in use | 1 |
| `stress` | dollar-funding stress | 0 |
| `dealer` | dealer balance-sheet capacity | 1 |
| `support` | central-bank liquidity support (normalised) | 0 |

Loop: price or dealer shock → collateral and dealers weaken → stress rises →
desired leverage falls, and leverage above the collateral-backed ceiling is
force-sold → price falls further. Support switches on above a stress threshold
and speeds the decay of stress. Set `support_effectiveness=0` to switch it off.

## Use

    pip install -e .
    python scenarios/run.py broad_crisis --severity 1.5   # metrics + figures/*.png
    python apps/demo.py                                    # interactive: shock buttons, parameter sliders
    PYTHONPATH=src python -m unittest discover -s tests

```python
from global_financial_dynamics import Params, scenario_pulse, simulate
result = simulate(Params(), scenario_pulse("risk_asset_crash", severity=1.5))
print(result.summary())
```

Scenarios: `risk_asset_crash`, `dollar_funding_shortage`, `dealer_crisis`,
`collateral_shock`, `broad_crisis`.

## Layout

- `src/global_financial_dynamics/model.py`: parameters, equations, `simulate`, `Stepper`
- `src/global_financial_dynamics/shocks.py`: gamma-shaped causal pulse and named scenarios
- `tests/golden_old_model.json`: crisis metrics from the previous 8-state, 33-parameter
  model (commit `dbb88ff`), used by the regression test (tolerance 0.06)

## What was removed, and why

A one-at-a-time sensitivity test showed these had no measurable effect on the
crisis metrics: the Fed policy rate and Treasury yield states with their 7
parameters (nothing shocks rates), the leverage-excess channel into stress,
the Fed-support effect on dealer capacity, and the redundant support gain.
Support (kept) only activates once stress passes its threshold, so test it at
severity 1.5 or higher. Planned later stages (euro area, China, Japan, energy,
demographics) were dropped from scope until the core earns them.
