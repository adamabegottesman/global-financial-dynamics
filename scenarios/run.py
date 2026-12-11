"""Run a named crisis scenario: print headline metrics and save a figure.

    python scenarios/run.py broad_crisis --severity 1.5
    python scenarios/run.py risk_asset_crash --no-support
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt

from global_financial_dynamics import SCENARIOS, Params, scenario_pulse, simulate

PANELS = (
    ("Risk-asset price and collateral", ("price", "collateral")),
    ("Leverage", ("leverage",)),
    ("Funding stress and central-bank support", ("stress", "support")),
    ("Dealer capacity", ("dealer",)),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--severity", type=float, default=1.0)
    parser.add_argument("--end", type=float, default=4.0, help="years")
    parser.add_argument("--no-support", action="store_true",
                        help="switch central-bank liquidity support off")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()

    params = Params()
    if args.no_support:
        params = replace(params, support_effectiveness=0.0)
    result = simulate(params, scenario_pulse(args.scenario, args.severity),
                      end_time=args.end)

    print(f"{args.scenario}  severity={args.severity}  "
          f"support={'off' if args.no_support else 'on'}")
    for name, value in result.summary().items():
        print(f"  {name:14s} {value:7.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (title, names) in zip(axes.flat, PANELS):
        for name in names:
            ax.plot(result.t, result.series(name), label=name)
        ax.set(title=title)
        ax.grid(alpha=0.3)
        ax.legend()
    for ax in axes[1]:
        ax.set_xlabel("Time (years)")
    fig.suptitle(f"{args.scenario} (severity {args.severity})")
    fig.tight_layout()
    args.out.mkdir(exist_ok=True)
    path = args.out / f"{args.scenario}.png"
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
