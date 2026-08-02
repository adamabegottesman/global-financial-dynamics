"""Interactive Matplotlib prototype for the financial dynamics model."""

from __future__ import annotations

from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

# Reserve plain S for triggering shocks while retaining Ctrl+S to save.
mpl.rcParams["keymap.save"] = ["ctrl+s"]

from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.realtime import RealtimeSimulator
from global_financial_dynamics.state import FinancialState


DEFAULT_TIMESTEP = 0.0025
DEFAULT_STEPS_PER_FRAME = 4
DEFAULT_SHOCK_SEVERITY = 1.0
DISPLAY_WINDOW_YEARS = 5.0
MAX_HISTORY_SAMPLES = 6000

BALANCE_STATE_NAMES = (
    "risk_asset_price",
    "collateral_value",
    "global_leverage",
    "dealer_capacity",
)

RESPONSE_STATE_NAMES = (
    "dollar_funding_stress",
    "fed_liquidity_support",
)

DISPLAY_LABELS = {
    "risk_asset_price": "Risk asset price",
    "collateral_value": "Collateral value",
    "global_leverage": "Global leverage",
    "dealer_capacity": "Dealer capacity",
    "dollar_funding_stress": "Dollar funding stress",
    "fed_liquidity_support": "Fed liquidity support",
}


class RealtimeFinancialDemo:
    """Coordinate the real-time engine and animated Matplotlib display."""

    def __init__(self) -> None:
        self.parameters = ModelParameters()
        self.equilibrium = make_equilibrium_state(
            self.parameters
        )

        self.simulator = RealtimeSimulator(
            initial_state=self.equilibrium,
            parameters=self.parameters,
            timestep=DEFAULT_TIMESTEP,
        )

        self.running = True
        self.steps_per_frame = DEFAULT_STEPS_PER_FRAME
        self.shock_severity = DEFAULT_SHOCK_SEVERITY
        self.error_message = ""

        self.time_history: deque[float] = deque(
            maxlen=MAX_HISTORY_SAMPLES
        )

        self.state_history: dict[
            str,
            deque[float],
        ] = {
            name: deque(maxlen=MAX_HISTORY_SAMPLES)
            for name in FinancialState.NAMES
        }

        self.shock_markers = []

        self.figure, axes = plt.subplots(
            nrows=2,
            ncols=1,
            figsize=(12.0, 8.0),
            sharex=True,
            constrained_layout=False,
        )

        self.figure.subplots_adjust(
            left=0.08,
            right=0.97,
            top=0.94,
            bottom=0.16,
            hspace=0.12,
        )

        self.balance_axis = axes[0]
        self.response_axis = axes[1]

        manager = self.figure.canvas.manager
        if manager is not None:
            manager.set_window_title(
                "Global Financial Dynamics"
            )

        self.balance_lines = {
            name: self.balance_axis.plot(
                [],
                [],
                linewidth=3.0,
                label=DISPLAY_LABELS[name],
            )[0]
            for name in BALANCE_STATE_NAMES
        }

        self.response_lines = {
            name: self.response_axis.plot(
                [],
                [],
                linewidth=3.0,
                label=DISPLAY_LABELS[name],
            )[0]
            for name in RESPONSE_STATE_NAMES
        }

        self.balance_axis.axhline(
            1.0,
            linewidth=2.0,
            linestyle="--",
            label="Reference level",
        )

        self.balance_axis.set_title(
            "Real-Time Global Financial Dynamics Prototype"
        )

        self.balance_axis.set_ylabel(
            "Normalized balance-sheet level"
        )

        self.response_axis.set_ylabel(
            "Stress and policy intensity"
        )

        self.response_axis.set_xlabel(
            "Simulation time (years)"
        )

        self.balance_axis.legend(
            loc="best",
            fontsize=16,
        )

        self.response_axis.legend(
            loc="best",
            fontsize=16,
        )

        self.balance_axis.grid(True, alpha=0.3)
        self.response_axis.grid(True, alpha=0.3)

        severity_axis = self.figure.add_axes(
            [0.16, 0.075, 0.32, 0.03]
        )

        self.severity_slider = Slider(
            ax=severity_axis,
            label="Shock severity",
            valmin=0.25,
            valmax=2.0,
            valinit=DEFAULT_SHOCK_SEVERITY,
            valstep=0.05,
        )

        self.severity_slider.on_changed(
            self.on_severity_change
        )

        self.status_text = self.figure.text(
            0.01,
            0.01,
            "",
            ha="left",
            va="bottom",
        )

        self.controls_text = self.figure.text(
            0.99,
            0.01,
            (
                "Space: pause/resume   "
                "S: trigger crisis   "
                "R: reset   "
                "↑/↓: speed   "
                "Q: quit"
            ),
            ha="right",
            va="bottom",
        )

        self.figure.canvas.mpl_connect(
            "key_press_event",
            self.on_key_press,
        )

        self._record_current_state()
        self._refresh_plot()

        self.animation = FuncAnimation(
            self.figure,
            self.update,
            interval=33,
            blit=False,
            cache_frame_data=False,
        )

    def _record_current_state(self) -> None:
        """Append the current simulator state to the visible history."""

        state = self.simulator.current_state

        self.time_history.append(
            self.simulator.current_time
        )

        for name, value in state.as_dict().items():
            self.state_history[name].append(value)

    def _add_shock_markers(self, time: float) -> None:
        """Mark a newly triggered shock on both graph panels."""

        self.shock_markers.extend(
            [
                self.balance_axis.axvline(
                    time,
                    linewidth=2.0,
                    linestyle=":",
                ),
                self.response_axis.axvline(
                    time,
                    linewidth=2.0,
                    linestyle=":",
                ),
            ]
        )

    def _clear_shock_markers(self) -> None:
        """Remove shock markers from the graph."""

        for marker in self.shock_markers:
            marker.remove()

        self.shock_markers.clear()

    def trigger_crisis(self) -> None:
        """Inject a severity-scaled systemic crisis."""

        shock_time = self.simulator.current_time
        severity = self.shock_severity

        self.simulator.trigger_shock(
            time_scale=0.08,
            risk_asset_price_change=-0.40 * severity,
            collateral_value_change=-0.15 * severity,
            dealer_capacity_change=-0.35 * severity,
            dollar_funding_stress_change=0.30 * severity,
        )

        self._add_shock_markers(shock_time)

    def on_severity_change(self, value: float) -> None:
        """Update the size applied to future shock triggers."""

        self.shock_severity = float(value)
        self._refresh_plot()
        self.figure.canvas.draw_idle()

    def reset(self) -> None:
        """Return the simulator and graph to equilibrium."""

        self.simulator.reset()
        self.error_message = ""

        self.time_history.clear()

        for history in self.state_history.values():
            history.clear()

        self._clear_shock_markers()
        self._record_current_state()
        self._refresh_plot()

    def _refresh_plot(self) -> None:
        """Update plotted data, limits, and status information."""

        time_values = list(self.time_history)

        for name, line in self.balance_lines.items():
            line.set_data(
                time_values,
                list(self.state_history[name]),
            )

        for name, line in self.response_lines.items():
            line.set_data(
                time_values,
                list(self.state_history[name]),
            )

        current_time = self.simulator.current_time

        if current_time <= DISPLAY_WINDOW_YEARS:
            minimum_time = 0.0
            maximum_time = DISPLAY_WINDOW_YEARS
        else:
            minimum_time = (
                current_time - DISPLAY_WINDOW_YEARS
            )
            maximum_time = current_time

        self.balance_axis.set_xlim(
            minimum_time,
            maximum_time,
        )

        balance_values = [
            value
            for name in BALANCE_STATE_NAMES
            for value in self.state_history[name]
        ]

        if balance_values:
            minimum_balance = min(balance_values)
            maximum_balance = max(balance_values)

            self.balance_axis.set_ylim(
                max(0.0, minimum_balance - 0.05),
                max(1.05, maximum_balance + 0.05),
            )

        response_values = [
            value
            for name in RESPONSE_STATE_NAMES
            for value in self.state_history[name]
        ]

        maximum_response = (
            max(response_values)
            if response_values
            else 0.0
        )

        self.response_axis.set_ylim(
            -0.01,
            max(0.30, maximum_response * 1.15),
        )

        running_state = (
            "RUNNING"
            if self.running
            else "PAUSED"
        )

        status = (
            f"{running_state}   "
            f"t = {current_time:.3f} years   "
            f"speed = {self.steps_per_frame} "
            f"steps/frame   "
            f"severity = {self.shock_severity:.2f}×   "
            f"shocks = {self.simulator.active_shock_count}"
        )

        if self.error_message:
            status += f"   ERROR: {self.error_message}"

        self.status_text.set_text(status)

    def update(self, _frame_index: int):
        """Advance the simulator and redraw the graph."""

        if self.running and not self.error_message:
            try:
                for _ in range(self.steps_per_frame):
                    self.simulator.step()

                self._record_current_state()

            except RuntimeError as error:
                self.running = False
                self.error_message = str(error)

        self._refresh_plot()

        return (
            *self.balance_lines.values(),
            *self.response_lines.values(),
            self.status_text,
        )

    def on_key_press(self, event) -> None:
        """Respond to keyboard controls."""

        if event.key == " ":
            self.running = not self.running

        elif event.key in {"s", "S"}:
            self.trigger_crisis()

        elif event.key in {"r", "R"}:
            self.reset()

        elif event.key == "up":
            self.steps_per_frame = min(
                self.steps_per_frame + 1,
                100,
            )

        elif event.key == "down":
            self.steps_per_frame = max(
                self.steps_per_frame - 1,
                1,
            )

        elif event.key in {"q", "Q", "escape"}:
            plt.close(self.figure)

        self._refresh_plot()
        self.figure.canvas.draw_idle()

    def show(self) -> None:
        """Open the interactive Matplotlib window."""

        plt.show()


def main() -> None:
    """Launch the real-time financial dynamics prototype."""

    demo = RealtimeFinancialDemo()
    demo.show()


if __name__ == "__main__":
    main()
