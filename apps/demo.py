"""Interactive simulation with clickable controls.

Buttons trigger a shock now or pause/reset; sliders set the shock severity and
change the three most influential parameters live. Keyboard shortcuts also
work: 1-5 shocks, space pause, r reset, q quit.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

from global_financial_dynamics import (
    STATE_NAMES, Params, Stepper, scenario_pulse,
)

HISTORY = 1500          # samples kept
STEPS_PER_FRAME = 4     # RK4 steps of 5 ms model time each
SHOCKS = (                       # (button label, scenario)
    ("Risk crash", "risk_asset_crash"),
    ("Funding shortage", "dollar_funding_shortage"),
    ("Dealer crisis", "dealer_crisis"),
    ("Collateral", "collateral_shock"),
    ("Broad crisis", "broad_crisis"),
)
KEYS = {str(i + 1): name for i, (_, name) in enumerate(SHOCKS)}
GROUPS = (("price", "collateral", "leverage"), ("stress", "support"), ("dealer",))
# (parameter field, slider label, minimum, maximum)
TUNABLE = (
    ("support_effectiveness", "Support effectiveness (0 = off)", 0.0, 40.0),
    ("stress_decay", "Stress decay", 1.0, 10.0),
    ("dealer_threshold", "Dealer stress threshold", 0.5, 1.0),
)


class Demo:
    def __init__(self) -> None:
        self.base = Params()
        self.stepper = Stepper(self.base)
        self.running = True
        self.times: deque[float] = deque(maxlen=HISTORY)
        self.hist = {n: deque(maxlen=HISTORY) for n in STATE_NAMES}

        self.fig, self.axes = plt.subplots(len(GROUPS), 1, figsize=(11, 9), sharex=True)
        self.fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.34, hspace=0.12)
        self.lines = {}
        for ax, names in zip(self.axes, GROUPS):
            for n in names:
                (self.lines[n],) = ax.plot([], [], label=n)
            ax.legend(loc="upper left")
            ax.grid(alpha=0.3)
        self.axes[-1].set_xlabel("Model time (years)")

        # Widgets must be kept as attributes, or they are garbage-collected.
        self.buttons = []
        width, gap = 0.125, 0.0125
        labels = [(label, (lambda _e, n=name: self.trigger(n))) for label, name in SHOCKS]
        labels += [("Pause", self.toggle_pause), ("Reset", lambda _e: self.reset())]
        for i, (label, callback) in enumerate(labels):
            ax = self.fig.add_axes([0.07 + i * (width + gap), 0.235, width, 0.05])
            button = Button(ax, label)
            button.on_clicked(callback)
            self.buttons.append(button)
        self.pause_button = self.buttons[-2]

        self.severity = Slider(self.fig.add_axes([0.30, 0.175, 0.62, 0.025]),
                               "Shock severity", 0.25, 3.0, valinit=1.0, valstep=0.05)
        self.sliders = {}
        for i, (field, label, low, high) in enumerate(TUNABLE):
            slider = Slider(self.fig.add_axes([0.30, 0.135 - i * 0.04, 0.62, 0.025]),
                            label, low, high, valinit=getattr(self.base, field))
            slider.on_changed(self.on_param_change)
            self.sliders[field] = slider

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.note = ""
        self.anim = FuncAnimation(self.fig, self.update, interval=30,
                                  cache_frame_data=False)
        self.update_title()

    def update_title(self, note: str | None = None) -> None:
        if note is not None:
            self.note = note
        state = "running" if self.running else "paused"
        self.fig.suptitle(f"{state}   {self.note}")

    def trigger(self, scenario: str) -> None:
        pulse = scenario_pulse(scenario, self.severity.val, self.stepper.t)
        self.stepper.shocks.append(pulse)
        self.update_title(f"shock: {scenario} x{self.severity.val:.2f}")

    def on_param_change(self, _value) -> None:
        self.stepper.params = replace(
            self.base, **{field: s.val for field, s in self.sliders.items()})

    def toggle_pause(self, _event=None) -> None:
        self.running = not self.running
        self.pause_button.label.set_text("Resume" if not self.running else "Pause")
        self.update_title()

    def reset(self) -> None:
        self.stepper.reset()
        self.times.clear()
        for d in self.hist.values():
            d.clear()
        self.update_title("reset")

    def on_key(self, event) -> None:
        if event.key in KEYS:
            self.trigger(KEYS[event.key])
        elif event.key == " ":
            self.toggle_pause()
        elif event.key == "r":
            self.reset()
        elif event.key == "q":
            plt.close(self.fig)

    def update(self, _frame):
        if self.running:
            for _ in range(STEPS_PER_FRAME):
                self.stepper.step()
                self.times.append(self.stepper.t)
                for n, v in zip(STATE_NAMES, self.stepper.y):
                    self.hist[n].append(v)
        for n, line in self.lines.items():
            line.set_data(self.times, self.hist[n])
        if self.times:
            for ax in self.axes:
                ax.set_xlim(self.times[0], max(self.times[-1], self.times[0] + 1))
                ax.relim()
                ax.autoscale_view(scalex=False)
        return list(self.lines.values())


if __name__ == "__main__":
    demo = Demo()  # keep a reference, or the animation is garbage-collected
    plt.show()
