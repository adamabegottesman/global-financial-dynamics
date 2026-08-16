"""Interactive Matplotlib prototype for the financial dynamics model."""

from __future__ import annotations

from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

# Reserve plain S for triggering shocks while retaining Ctrl+S to save.
mpl.rcParams["keymap.save"] = ["ctrl+s"]

from global_financial_dynamics.dynamics import maximum_financeable_leverage
from global_financial_dynamics.equilibrium import make_equilibrium_state
from global_financial_dynamics.parameters import ModelParameters
from global_financial_dynamics.realtime import RealtimeSimulator
from global_financial_dynamics.shocks import (
    NAMED_SHOCK_SCENARIOS,
    ShockScenario,
)
from global_financial_dynamics.state import FinancialState


DEFAULT_TIMESTEP = 0.0025
DEFAULT_STEPS_PER_FRAME = 4
DEFAULT_SHOCK_SEVERITY = 1.0
DEFAULT_SHOCK_SCENARIO_KEY = "broad_systemic_crisis"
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

SHOCK_BUTTON_LABELS = {
    "risk_asset_crash": "Risk-asset crash",
    "dollar_funding_shortage": "Dollar-funding shortage",
    "dealer_balance_sheet_crisis": "Dealer / bank crisis",
    "collateral_shock": "Collateral / haircut shock",
    "broad_systemic_crisis": "Broad systemic crisis",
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
        self.shock_configuration_label = (
            NAMED_SHOCK_SCENARIOS[
                DEFAULT_SHOCK_SCENARIO_KEY
            ].label
        )
        self._loading_shock_preset = False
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

        self.financing_limit_history: deque[float] = deque(
            maxlen=MAX_HISTORY_SAMPLES
        )

        self.shock_markers = []

        self.figure, axes = plt.subplots(
            nrows=2,
            ncols=1,
            figsize=(14.5, 8.5),
            sharex=True,
            constrained_layout=False,
        )

        self.figure.subplots_adjust(
            left=0.07,
            right=0.69,
            top=0.94,
            bottom=0.11,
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

        self.financing_limit_line = self.balance_axis.plot(
            [],
            [],
            linewidth=2.0,
            linestyle="--",
            label="Collateral financing limit",
        )[0]

        self.balance_axis.axhline(
            1.0,
            linewidth=2.0,
            linestyle=":",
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

        self._create_shock_controls()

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
                "S: trigger configured shock   "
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

    def _create_shock_controls(self) -> None:
        """Build a compact preset-and-advanced shock control panel."""

        default_scenario = NAMED_SHOCK_SCENARIOS[
            DEFAULT_SHOCK_SCENARIO_KEY
        ]

        self.figure.text(
            0.735,
            0.94,
            "Shock generator",
            fontsize=14,
            fontweight="bold",
            ha="left",
            va="top",
        )

        self.figure.text(
            0.735,
            0.905,
            (
                "Presets load exogenous inputs.\n"
                "Severity scales only the next trigger."
            ),
            fontsize=9,
            ha="left",
            va="top",
        )

        button_y_positions = (
            0.845,
            0.800,
            0.755,
            0.710,
            0.665,
        )

        self.scenario_buttons: dict[str, Button] = {}

        for scenario_key, y_position in zip(
            NAMED_SHOCK_SCENARIOS,
            button_y_positions,
            strict=True,
        ):
            button_axis = self.figure.add_axes(
                [0.735, y_position, 0.23, 0.032]
            )

            button = Button(
                button_axis,
                SHOCK_BUTTON_LABELS[scenario_key],
            )
            button.label.set_fontsize(9)
            button.on_clicked(
                lambda _event, key=scenario_key: (
                    self.load_shock_scenario(key)
                )
            )
            self.scenario_buttons[scenario_key] = button

        self.shock_config_text = self.figure.text(
            0.735,
            0.625,
            "",
            fontsize=10,
            ha="left",
            va="top",
        )

        severity_axis = self.figure.add_axes(
            [0.805, 0.555, 0.145, 0.026]
        )
        risk_asset_axis = self.figure.add_axes(
            [0.805, 0.480, 0.145, 0.026]
        )
        collateral_axis = self.figure.add_axes(
            [0.805, 0.405, 0.145, 0.026]
        )
        dealer_axis = self.figure.add_axes(
            [0.805, 0.330, 0.145, 0.026]
        )
        funding_axis = self.figure.add_axes(
            [0.805, 0.255, 0.145, 0.026]
        )
        time_scale_axis = self.figure.add_axes(
            [0.805, 0.180, 0.145, 0.026]
        )

        self.severity_slider = Slider(
            ax=severity_axis,
            label="Severity",
            valmin=0.25,
            valmax=2.0,
            valinit=DEFAULT_SHOCK_SEVERITY,
            valstep=0.05,
        )

        self.risk_asset_slider = Slider(
            ax=risk_asset_axis,
            label="Risk asset (prop.)",
            valmin=-1.0,
            valmax=0.0,
            valinit=default_scenario.risk_asset_price_change,
            valstep=0.05,
        )

        self.collateral_slider = Slider(
            ax=collateral_axis,
            label="Collateral (prop.)",
            valmin=-0.75,
            valmax=0.0,
            valinit=default_scenario.collateral_value_change,
            valstep=0.05,
        )

        self.dealer_slider = Slider(
            ax=dealer_axis,
            label="Dealer cap. (prop.)",
            valmin=-1.0,
            valmax=0.0,
            valinit=default_scenario.dealer_capacity_change,
            valstep=0.05,
        )

        self.funding_slider = Slider(
            ax=funding_axis,
            label="Funding stress (add.)",
            valmin=0.0,
            valmax=0.80,
            valinit=(
                default_scenario.dollar_funding_stress_change
            ),
            valstep=0.05,
        )

        self.time_scale_slider = Slider(
            ax=time_scale_axis,
            label="Timescale (yr)",
            valmin=0.02,
            valmax=0.30,
            valinit=default_scenario.time_scale,
            valstep=0.01,
        )

        for slider in (
            self.severity_slider,
            self.risk_asset_slider,
            self.collateral_slider,
            self.dealer_slider,
            self.funding_slider,
            self.time_scale_slider,
        ):
            slider.label.set_fontsize(9)
            slider.valtext.set_fontsize(9)

        self.severity_slider.on_changed(
            self.on_severity_change
        )

        for slider in (
            self.risk_asset_slider,
            self.collateral_slider,
            self.dealer_slider,
            self.funding_slider,
            self.time_scale_slider,
        ):
            slider.on_changed(
                self.on_shock_component_change
            )

    def _record_current_state(self) -> None:
        """Append the current simulator state to the visible history."""

        state = self.simulator.current_state

        self.time_history.append(
            self.simulator.current_time
        )

        for name, value in state.as_dict().items():
            self.state_history[name].append(value)

        self.financing_limit_history.append(
            maximum_financeable_leverage(
                state,
                self.parameters,
            )
        )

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

    def _current_shock_scenario(self) -> ShockScenario:
        """Read the advanced controls as one validated shock composition."""

        return ShockScenario(
            label=self.shock_configuration_label,
            time_scale=float(self.time_scale_slider.val),
            risk_asset_price_change=float(
                self.risk_asset_slider.val
            ),
            collateral_value_change=float(
                self.collateral_slider.val
            ),
            dealer_capacity_change=float(
                self.dealer_slider.val
            ),
            dollar_funding_stress_change=float(
                self.funding_slider.val
            ),
        )

    def trigger_configured_shock(self) -> None:
        """Inject the currently configured exogenous disturbance."""

        shock_time = self.simulator.current_time
        scenario = self._current_shock_scenario()

        self.simulator.trigger_shock(
            **scenario.trigger_arguments(
                self.shock_severity
            )
        )

        self._add_shock_markers(shock_time)

    def trigger_crisis(self) -> None:
        """Backward-compatible alias for the configured shock trigger."""

        self.trigger_configured_shock()

    def load_shock_scenario(self, scenario_key: str) -> None:
        """Populate the advanced controls from a named shock preset."""

        scenario = NAMED_SHOCK_SCENARIOS[scenario_key]
        self._loading_shock_preset = True

        try:
            self.risk_asset_slider.set_val(
                scenario.risk_asset_price_change
            )
            self.collateral_slider.set_val(
                scenario.collateral_value_change
            )
            self.dealer_slider.set_val(
                scenario.dealer_capacity_change
            )
            self.funding_slider.set_val(
                scenario.dollar_funding_stress_change
            )
            self.time_scale_slider.set_val(
                scenario.time_scale
            )
        finally:
            self._loading_shock_preset = False

        self.shock_configuration_label = scenario.label
        self._refresh_plot()
        self.figure.canvas.draw_idle()

    def on_severity_change(self, value: float) -> None:
        """Update the overall multiplier applied to future shock triggers."""

        self.shock_severity = float(value)
        self._refresh_plot()
        self.figure.canvas.draw_idle()

    def on_shock_component_change(self, _value: float) -> None:
        """Mark manually edited preset components as a custom composition."""

        if self._loading_shock_preset:
            return

        self.shock_configuration_label = "Custom"
        self._refresh_plot()
        self.figure.canvas.draw_idle()

    def reset(self) -> None:
        """Return the simulator and graph to equilibrium."""

        self.simulator.reset()
        self.error_message = ""

        self.time_history.clear()

        for history in self.state_history.values():
            history.clear()

        self.financing_limit_history.clear()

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

        self.financing_limit_line.set_data(
            time_values,
            list(self.financing_limit_history),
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
        balance_values.extend(
            self.financing_limit_history
        )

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
        self.shock_config_text.set_text(
            f"Current composition: {self.shock_configuration_label}"
        )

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
            self.financing_limit_line,
            *self.response_lines.values(),
            self.status_text,
            self.shock_config_text,
        )

    def on_key_press(self, event) -> None:
        """Respond to keyboard controls."""

        if event.key == " ":
            self.running = not self.running

        elif event.key in {"s", "S"}:
            self.trigger_configured_shock()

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
