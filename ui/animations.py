"""Playback helpers shared by the frontend and debugging notebook."""
from html import escape

import numpy as np
from IPython.display import HTML

from src.evaluation import default_scenarios
from src.simulator import animate


def scenario_labels(experiment=None):
    settings = getattr(experiment, "scenario_settings", None) or default_scenarios()
    initial = settings["fine_initial_perturbation"]["x0"]
    kick = settings["fine_velocity_kick"]
    fine = settings["fine_nominal"]["substeps"]
    vector = np.asarray(kick["velocity_kick"]).tolist()
    return {
        "discrete_nominal": ("Nominal - optimizer integration", "No added disturbance; one RK4 step per control interval."),
        "fine_nominal": ("Nominal - fine integration", f"No added disturbance; {fine} RK4 substeps per held torque."),
        "fine_initial_perturbation": ("Initial state perturbation",
            f"Actual starting state [q1, q2, dq1, dq2] = {np.asarray(initial).tolist()} (rad, rad/s)."),
        "fine_velocity_kick": (f"Velocity kick at {kick['kick_time']:g} s",
            f"At {kick['kick_time']:g} s, joint velocities change by {vector} rad/s; angles remain continuous."),
    }


def animation_items(experiment, controller="both", scenario="fine_velocity_kick", mode="feedback"):
    """Return display objects, truncating failed runs before their first NaN."""
    if controller not in ("both", "ilqr", "ddp") or mode not in ("feedback", "open_loop"):
        raise ValueError("Unknown controller or execution mode")
    labels = scenario_labels(experiment)
    if scenario not in labels:
        raise ValueError("Unknown scenario")
    items = [HTML(f"<p>{escape(labels[scenario][1])} "
                  "Both execution modes use local upright LQR after the planned maneuver.</p>")]
    for method in (("ilqr", "ddp") if controller == "both" else (controller,)):
        key = method, scenario, mode
        items.append(HTML(f"<h3>{method.upper()} - {escape(labels[scenario][0])} - {mode.replace('_', ' ')}</h3>"))
        if key not in experiment.simulations:
            items.append(HTML("<p>No successful optimization run is available for this controller. See the run log.</p>"))
            continue
        sim = experiment.simulations[key]
        states, controls = np.asarray(sim.states), np.asarray(sim.controls)
        bad_x = np.flatnonzero(~np.isfinite(states).all(axis=1))
        bad_u = np.flatnonzero(~np.isfinite(controls))
        frames = min(int(bad_x[0]) if len(bad_x) else len(states),
                     (int(bad_u[0]) if len(bad_u) else len(controls)) + 1)
        if frames < 2:
            items.append(HTML("<p>Too few valid samples to animate.</p>"))
            continue
        end = (frames - 1) * sim.dt
        if sim.failure or frames < len(states):
            reason = sim.failure or "nonfinite samples"
            items.append(HTML(f"<p><strong>Run stopped:</strong> {escape(reason)}. Showing valid samples through {end:.2f} s.</p>"))
        else:
            items.append(HTML(f"<p>Complete recorded run: {end:.2f} s.</p>"))
        torque_samples = controls[:frames - 1].copy()

        def torque(t, state, values=torque_samples, dt=sim.dt):
            return float(values[min(max(round(t / dt), 0), len(values) - 1)])

        items.append(animate(experiment.model, states[:frames], sim.dt, torque=torque))
    return items
