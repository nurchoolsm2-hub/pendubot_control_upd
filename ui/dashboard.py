"""Widget frontend components and callbacks for interface.ipynb.

The notebook only constructs this view. Notebook execution, settings validation
and scenario replay are delegated to ui.backend.
"""
from html import escape
from pathlib import Path
import traceback

import ipywidgets as widgets
from IPython.display import HTML, Image

from .animations import animation_items, scenario_labels
from .backend import PROJECT_ROOT, RunSettings, apply_scenarios, execution_rows, run_debugging


def _text(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return "" if value is None else str(value)


def _table(rows, columns):
    head = "".join(f"<th>{escape(label)}</th>" for _, label in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(_text(row.get(key)))}</td>" for key, _ in columns) + "</tr>"
                   for row in rows)
    return HTML("""<style>
    .pendubot-results {border-collapse:collapse;width:100%;font:13px system-ui,sans-serif;}
    .pendubot-results th,.pendubot-results td {padding:8px 10px;border-bottom:1px solid #dbe3ed;text-align:left;white-space:nowrap;}
    .pendubot-results th {background:#eef4fa;color:#173653;}
    </style>""" + f'<div style="overflow-x:auto"><table class="pendubot-results"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


class AnimationPanel:
    """Scenario/controller/mode selector, reusable in either notebook."""

    def __init__(self, experiment=None):
        self.experiment = experiment
        self._updating_selection = False
        self.scenario = widgets.Dropdown(description="Scenario:", value="fine_velocity_kick",
            options=[(label, key) for key, (label, _) in scenario_labels(experiment).items()],
            layout=widgets.Layout(width="440px"), style={"description_width": "90px"})
        self.controller = widgets.Dropdown(description="Controller:", value="both",
            options=[("Both controllers", "both"), ("iLQR", "ilqr"), ("DDP", "ddp")],
            layout=widgets.Layout(width="300px"), style={"description_width": "90px"})
        self.mode = widgets.Dropdown(description="Execution:", value="feedback",
            options=[("Feedback", "feedback"), ("Open loop", "open_loop")],
            layout=widgets.Layout(width="300px"), style={"description_width": "90px"})
        self.button = widgets.Button(description="Refresh animations", icon="refresh", button_style="info")
        self.output = widgets.Output()
        self.widget = widgets.VBox([
            widgets.HTML("<p>Choose a recorded run to update the animation below. "
                         "Use <strong>Refresh animations</strong> to restart the selected playback. "
                         "Playback does not rerun optimization.</p>"),
            self.scenario, self.controller, self.mode, self.button, self.output])
        self.button.on_click(self.show)
        for selector in (self.scenario, self.controller, self.mode):
            selector.observe(self._selection_changed, names="value")
        self.set_enabled(experiment is not None)

    def set_enabled(self, enabled):
        for field in (self.scenario, self.controller, self.mode, self.button):
            field.disabled = not enabled

    def set_experiment(self, experiment):
        self._updating_selection = True
        try:
            self.experiment = experiment
            value = self.scenario.value
            self.scenario.options = [(label, key) for key, (label, _) in scenario_labels(experiment).items()]
            self.scenario.value = value
            self.set_enabled(True)
        finally:
            self._updating_selection = False

    def _selection_changed(self, change):
        if (not self._updating_selection and self.experiment is not None
                and not change["owner"].disabled):
            self.show()

    def show(self, _=None):
        # append_display_data stores displays in this trait; clear it explicitly
        # so old iframes cannot accumulate when the selection changes.
        self.output.outputs = ()
        if self.experiment is None:
            self.output.append_display_data(HTML("<p>Run the experiments first.</p>"))
            return
        for item in animation_items(self.experiment, self.controller.value, self.scenario.value, self.mode.value):
            self.output.append_display_data(item)


class PendubotDashboard:
    def __init__(self, project_dir=PROJECT_ROOT):
        self.project_dir = Path(project_dir).resolve()
        self.last_run = None
        self.busy = False
        self._ignore_changes = True
        self.fields = {}
        defaults = RunSettings()
        self.initial_fields = self._state_fields(defaults.initial_state)
        self.perturbed_fields = self._state_fields(defaults.perturbed_state)
        self.kick_fields = [self._float("delta dq1 (rad/s):", defaults.velocity_kick[0]),
                            self._float("delta dq2 (rad/s):", defaults.velocity_kick[1])]
        self.fields["kick_time"] = self._float("Kick time (s):", defaults.kick_time)
        self.fields["dt"] = self._float("Control interval (s):", defaults.dt)
        self.fields["horizon"] = self._integer("Planning steps:", defaults.horizon)
        self.fields["max_iterations"] = self._integer("Max. attempts:", defaults.max_iterations)
        self.fields["hold_seconds"] = self._float("Upright hold (s):", defaults.hold_seconds)
        self.fields["fine_substeps"] = self._integer("Fine substeps:", defaults.fine_substeps)
        self.fields["seed"] = self._integer("Random seed:", defaults.seed, minimum=0)
        self.parameter_widgets = [*self.initial_fields, *self.perturbed_fields, *self.kick_fields, *self.fields.values()]
        self.run_button = widgets.Button(description="Run debugging", button_style="primary", icon="play",
                                         layout=widgets.Layout(width="180px"))
        self.apply_button = widgets.Button(description="Apply scenario edits", icon="refresh", disabled=True,
                                           layout=widgets.Layout(width="200px"))
        self.reset_button = widgets.Button(description="Reset fields", icon="undo")
        self.status = widgets.HTML()
        self.summary = widgets.HTML("<p>No run yet. Edit the settings and click <strong>Run debugging</strong>.</p>")
        self.animation_panel = AnimationPanel()
        self.convergence_output = widgets.Output()
        self.comparison_output = widgets.Output()
        self.log_output = widgets.Output(layout=widgets.Layout(max_height="360px", overflow="auto"))
        self.convergence_output.append_display_data(HTML("<p>The convergence plot appears after a run.</p>"))
        self.comparison_output.append_display_data(HTML("<p>Optimization and execution tables appear after a run.</p>"))
        self.tabs = widgets.Tab(children=[self.animation_panel.widget, self.convergence_output,
                                         self.comparison_output, self.log_output])
        for index, label in enumerate(("Animations", "Convergence", "Comparison", "Run log")):
            self.tabs.set_title(index, label)
        self.widget = widgets.VBox([
            widgets.HTML("""<div style="padding:18px 22px;background:#102f4a;color:white;border-radius:12px">
            <h2 style="margin:0;color:white">Pendubot control lab</h2>
            <p style="margin:6px 0 0">Run iLQR and DDP, test disturbances, and compare the results.</p></div>"""),
            self._parameter_panel(),
            widgets.HBox([self.run_button, self.apply_button, self.reset_button],
                         layout=widgets.Layout(flex_flow="row wrap", gap="8px", margin="12px 0")),
            self.status, self.summary, self.tabs,
        ], layout=widgets.Layout(width="100%", max_width="1100px"))
        self.run_button.on_click(self.run)
        self.apply_button.on_click(self.apply)
        self.reset_button.on_click(self.reset)
        for field in self.parameter_widgets:
            field.observe(self._parameters_changed, names="value")
        self._ignore_changes = False
        self._parameters_changed()

    @staticmethod
    def _float(label, value):
        return widgets.FloatText(description=label, value=value,
            layout=widgets.Layout(width="280px"), style={"description_width": "155px"})

    @staticmethod
    def _integer(label, value, minimum=1):
        return widgets.BoundedIntText(description=label, value=value, min=minimum, max=100000,
            layout=widgets.Layout(width="280px"), style={"description_width": "155px"})

    def _state_fields(self, values):
        return [self._float(label, value) for label, value in zip(
            ("q1 (rad):", "q2 relative (rad):", "dq1 (rad/s):", "dq2 relative (rad/s):"), values)]

    @staticmethod
    def _grid(fields):
        return widgets.GridBox(fields, layout=widgets.Layout(
            grid_template_columns="repeat(auto-fit, minmax(280px, 1fr))", grid_gap="8px"))

    def _parameter_panel(self):
        states = widgets.VBox([
            widgets.HTML("<p><strong>Planned initial state</strong> — used to compute both optimal plans. The goal remains [pi, 0, 0, 0].</p>"),
            self._grid(self.initial_fields),
            widgets.HTML("<p><strong>Actual initial state for the initial-perturbation scenario</strong> — these are absolute state values.</p>"),
            self._grid(self.perturbed_fields),
        ])
        kick = widgets.VBox([
            widgets.HTML("<p>Instantly add these joint-velocity changes at the chosen time. Joint angles remain continuous. "
                         "q2 and dq2 are relative to the first link.</p>"),
            self._grid([*self.kick_fields, self.fields["kick_time"]]),
            widgets.HTML("<p>Kick time must be a multiple of the control interval and fall within the maneuver or upright hold.</p>"),
        ])
        run = widgets.VBox([
            self._grid([field for key, field in self.fields.items() if key != "kick_time"]),
            widgets.HTML("<p>Planning duration = steps × control interval. The motor torque is held constant between control updates. "
                         "Fine substeps improve simulation accuracy. Changing the planned start or planning settings requires a new optimization.</p>"),
        ])
        panel = widgets.Accordion(children=[states, kick, run], selected_index=0)
        for index, label in enumerate(("Starting states", "Velocity disturbance", "Run settings")):
            panel.set_title(index, label)
        return panel

    def settings(self):
        return RunSettings(initial_state=tuple(w.value for w in self.initial_fields),
            perturbed_state=tuple(w.value for w in self.perturbed_fields),
            velocity_kick=tuple(w.value for w in self.kick_fields),
            **{key: field.value for key, field in self.fields.items()})

    def _status(self, message, color="#173653"):
        self.status.value = f'<p style="padding:8px 12px;background:#f0f5fa;border-radius:6px;color:{color}">{escape(message)}</p>'

    def _parameters_changed(self, _=None):
        if self._ignore_changes or self.busy:
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            self.apply_button.disabled = True
            self._status(str(exc), "#a33a12")
            return
        duration = settings.horizon * settings.dt
        if self.last_run is None:
            self._status(f"Ready. Planned maneuver: {duration:g} s; upright hold: {settings.hold_seconds:g} s.")
        elif settings == self.last_run.settings:
            self.apply_button.disabled = True
            self._status("Results match the current settings. Choose a run in the animation selector.")
        elif settings.planning_signature == self.last_run.settings.planning_signature:
            self.apply_button.disabled = False
            self._status("Scenario settings edited. Click Apply scenario edits to update the simulations using the existing plans.", "#8a5400")
        else:
            self.apply_button.disabled = True
            self._status("Planning settings edited. Click Run debugging to compute new plans. Displayed results are from the previous run.", "#8a5400")

    def _progress(self, message):
        self.log_output.append_stdout(str(message) + "\n")
        self._status(str(message))

    def _set_busy(self, busy):
        self.busy = busy
        for field in [*self.parameter_widgets, self.run_button, self.apply_button, self.reset_button]:
            field.disabled = busy
        self.animation_panel.set_enabled(not busy and self.last_run is not None)

    def _execute(self, scenario_only):
        if self.busy:
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            self._status(str(exc), "#a33a12")
            return
        if scenario_only and self.last_run is None:
            self._status("Run debugging first to compute the plans.", "#a33a12")
            return
        self._set_busy(True)
        self.log_output.clear_output()
        try:
            if scenario_only:
                result = apply_scenarios(self.last_run, settings, self._progress)
            else:
                result = run_debugging(settings, self.project_dir, self._progress)
            self.last_run = result
            self._render_results()
        except Exception as exc:
            self._status(f"Run stopped: {exc}", "#a33a12")
            self.log_output.append_stderr(traceback.format_exc())
            return
        finally:
            self._set_busy(False)
            self.apply_button.disabled = True
        self._parameters_changed()

    def run(self, _=None):
        self._execute(scenario_only=False)

    def apply(self, _=None):
        self._execute(scenario_only=True)

    def _render_results(self):
        run = self.last_run
        experiment = run.experiment
        self.animation_panel.set_experiment(experiment)
        self.animation_panel.show()
        self.convergence_output.clear_output(wait=True)
        self.convergence_output.append_display_data(HTML("<p>Objective versus accepted trajectory updates for every initial control guess.</p>"))
        self.convergence_output.append_display_data(Image(filename=str(run.output_dir / "convergence.png")))
        rows = execution_rows(experiment)
        self.comparison_output.clear_output(wait=True)
        self.comparison_output.append_display_data(HTML("<h3>Optimization attempts</h3>"))
        self.comparison_output.append_display_data(_table(experiment.attempts, [
            ("method", "Method"), ("initial_guess", "Initial guess"), ("objective", "Objective"),
            ("iterations", "Attempts"), ("solve_seconds", "Solve (s)"), ("setup_seconds", "Setup (s)"),
            ("peak_torque", "Peak (N m)"), ("converged", "Converged"), ("status", "Stopping reason")]))
        self.comparison_output.append_display_data(HTML("<h3>Scenario execution</h3>"))
        self.comparison_output.append_display_data(_table(rows, [
            ("method", "Method"), ("scenario", "Scenario"), ("mode", "Execution"),
            ("swingup_success", "Swing-up"), ("stabilization_success", f"{run.settings.hold_seconds:g} s hold"),
            ("terminal_state_error", "Error at arrival"), ("peak_torque", "Peak (N m)"), ("failure", "Failure")]))
        feedback_rows = [r for r in rows if r["mode"] == "feedback"]
        success = sum(r["success"] for r in feedback_rows)
        settings = run.settings
        self.summary.value = (
            f"<p><strong>Latest completed run:</strong> {success}/{len(feedback_rows)} feedback cases passed; "
            f"maneuver {settings.horizon * settings.dt:g} s + hold {settings.hold_seconds:g} s. "
            f"Kick {escape(str(settings.velocity_kick))} rad/s at {settings.kick_time:g} s.</p>"
            f"<p style='overflow-wrap:anywhere'>Saved tables, plots and settings: {escape(str(run.output_dir))}</p>")

    def reset(self, _=None):
        defaults = RunSettings()
        self._ignore_changes = True
        try:
            for fields, values in ((self.initial_fields, defaults.initial_state),
                                   (self.perturbed_fields, defaults.perturbed_state),
                                   (self.kick_fields, defaults.velocity_kick)):
                for widget, value in zip(fields, values):
                    widget.value = value
            for name, field in self.fields.items():
                field.value = getattr(defaults, name)
        finally:
            self._ignore_changes = False
        self._parameters_changed()


def create_dashboard(project_dir=PROJECT_ROOT):
    return PendubotDashboard(project_dir)
