"""Reproducible DDP/iLQR experiments and saved analysis.

Run from the project root: python -m src.evaluation --output outputs
All attempts, including nonconverged and unsuccessful ones, are retained.
"""
import argparse
import csv
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
import platform

import jax
import numpy as np
import scipy

from .controllers import DDPController, ILQRController, QuadraticCost, SolverOptions
from .metrics import SuccessCriteria, trajectory_metrics
from .model import PendubotModel
from .policy import LocalLQR, simulate_closed_loop


def initial_control_sequences(options, seed=7):
    """Shared deterministic guesses; random seed is recorded in the report."""
    t = np.arange(options.horizon) * options.dt
    rng = np.random.default_rng(seed)
    window = min(15, options.horizon)
    noise = np.convolve(rng.normal(0., 2., options.horizon), np.ones(window) / window, mode="same")
    return {"zero": np.zeros(options.horizon),
            "sine": 5. * np.sin(2 * np.pi * .5 * t), "random_smoothed": noise}


def check_model(model=None, dt=0.002, seconds=5.):
    """All four rest equilibria and an unforced energy-conservation check."""
    model = PendubotModel() if model is None else model
    residuals = []
    for q1 in (0., np.pi):
        for q2 in (0., np.pi):
            residuals.append(float(np.max(np.abs(model.dynamics(np.array([q1, q2, 0., 0.]), 0.)))))
    step = jax.jit(lambda x: model.discrete_dynamics(x, 0., dt))
    x = np.array([.7, -.4, .2, -.1])
    energy0 = float(model.energy(x))
    max_drift = 0.
    for _ in range(round(seconds / dt)):
        x = step(x)
        max_drift = max(max_drift, abs(float(model.energy(x)) - energy0))
    return dict(max_equilibrium_residual=max(residuals),
                max_energy_drift_joules=max_drift,
                relative_energy_drift=max_drift / max(1., abs(energy0)),
                unforced_seconds=seconds, integration_dt=dt)


@dataclass
class ExperimentResults:
    model: PendubotModel
    options: SolverOptions
    cost: QuadraticCost
    criteria: SuccessCriteria
    seed: int
    attempts: list
    solutions: dict
    simulations: dict
    model_checks: dict
    initial_state: np.ndarray = field(default_factory=lambda: np.zeros(4))
    scenario_settings: dict = field(default_factory=dict)


def default_scenarios(initial_state=None, duration=6., dt=.02):
    """Scenario inputs shared by the notebooks, command line and UI."""
    initial = np.zeros(4) if initial_state is None else np.asarray(initial_state, dtype=float)
    kick_time = 2. if duration > 2. else (round(duration / dt) // 2) * dt
    return {
        "discrete_nominal": dict(substeps=1),
        "fine_nominal": dict(substeps=10),
        "fine_initial_perturbation": dict(substeps=10, x0=initial + [.02, -.02, 0., 0.]),
        "fine_velocity_kick": dict(substeps=10, velocity_kick=np.array([.5, -.5]), kick_time=kick_time),
    }


def execute_scenarios(model, solutions, scenarios, criteria, progress=print):
    """Execute fixed plans in both modes; this function never reoptimizes them."""
    simulations = {}
    for method in ("ilqr", "ddp"):
        if (method, "best") not in solutions:
            continue
        best = solutions[(method, "best")]
        lqr = LocalLQR(model, best.dt)
        for name, kwargs in scenarios.items():
            for feedback in (False, True):
                mode = "feedback" if feedback else "open_loop"
                progress(f"Executing {method} / {name} / {mode} ...")
                simulations[(method, name, mode)] = simulate_closed_loop(
                    model, best, feedback=feedback, local_lqr=lqr,
                    hold_seconds=criteria.stabilization_seconds, **kwargs)
    return simulations


def run_experiments(model=None, cost=None, options=None, criteria=None, seed=7, progress=print,
                    *, initial_state=None, scenarios=None):
    model = PendubotModel() if model is None else model
    cost = QuadraticCost() if cost is None else cost
    options = SolverOptions() if options is None else options
    criteria = SuccessCriteria() if criteria is None else criteria
    initial = np.array(np.zeros(4) if initial_state is None else initial_state, dtype=float, copy=True)
    if initial.shape != (4,) or not np.isfinite(initial).all():
        raise ValueError("initial_state must contain four finite joint-state values")
    scenarios = default_scenarios(initial, options.horizon * options.dt, options.dt) if scenarios is None else scenarios
    required = set(default_scenarios())
    if set(scenarios) != required:
        raise ValueError("scenarios must contain the four standard execution scenarios")
    attempts, solutions, simulations = [], {}, {}
    guesses = initial_control_sequences(options, seed)
    for method, cls in (("ilqr", ILQRController), ("ddp", DDPController)):
        optimizer = cls(model, cost, options)
        candidates = []
        for guess_name, controls in guesses.items():
            progress(f"Optimizing {method} / {guess_name} ...")
            try:
                result = optimizer.solve(initial, controls.copy())
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                attempts.append(dict(method=method, initial_guess=guess_name, status=str(exc),
                                     converged=False, swingup_success=False, error=True))
                continue
            m = trajectory_metrics(result.states, result.controls, result.dt, criteria=criteria)
            attempts.append(dict(method=method, initial_guess=guess_name, objective=result.objective,
                                 iterations=result.iterations, setup_seconds=result.setup_seconds,
                                 solve_seconds=result.solve_seconds, converged=result.converged,
                                 status=result.status, error=False, **m))
            solutions[(method, guess_name)] = result
            candidates.append((not m["swingup_success"], result.objective, guess_name))
            progress(f"  J={result.objective:.6g}, iterations={result.iterations}, "
                     f"swingup={m['swingup_success']}, {result.status}")
        if not candidates:
            continue
        # A matched, deliberately insufficient budget documents a failed attempt.
        # It is separate from the main comparison and is never selected for execution.
        diagnostic = cls(model, cost, replace(options, max_iterations=10)).solve(initial, guesses["zero"])
        diagnostic_metrics = trajectory_metrics(diagnostic.states, diagnostic.controls, diagnostic.dt, criteria=criteria)
        attempts.append(dict(method=method, initial_guess="zero_budget10_diagnostic", objective=diagnostic.objective,
                             iterations=diagnostic.iterations, setup_seconds=diagnostic.setup_seconds,
                             solve_seconds=diagnostic.solve_seconds, converged=diagnostic.converged,
                             status=diagnostic.status, error=False, **diagnostic_metrics))
        solutions[(method, "zero_budget10_diagnostic")] = diagnostic
        # Prefer physically successful plans; disclose which seed was selected.
        _, _, best_guess = min(candidates)
        best = solutions[(method, best_guess)]
        solutions[(method, "best")] = best
    simulations = execute_scenarios(model, solutions, scenarios, criteria, progress)
    model_checks = check_model(model)
    for method in ("ilqr", "ddp"):
        if (method, "best") not in solutions:
            continue
        best = solutions[(method, "best")]
        step = jax.jit(jax.vmap(lambda x, u: model.discrete_dynamics(x, u, options.dt)))
        defect = np.asarray(step(best.states[:-1], best.controls)) - best.states[1:]
        replay = simulations[(method, "discrete_nominal", "feedback")]
        model_checks[f"{method}_max_one_step_defect"] = float(np.max(np.abs(defect)))
        model_checks[f"{method}_max_discrete_feedback_replay_error"] = float(
            np.max(np.abs(replay.states[:options.horizon + 1] - best.states)))
    return ExperimentResults(model, options, cost, criteria, seed, attempts, solutions,
                             simulations, model_checks, initial, scenarios)


def _serializable(value):
    if isinstance(value, dict):
        return {str(k): _serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _serializable(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(_serializable(rows))


def save_results(experiment, output="outputs"):
    """Save raw arrays, tables, convergence/history figures, animations and report."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    execution_rows = []
    for (method, scenario, mode), sim in experiment.simulations.items():
        row = dict(method=method, scenario=scenario, mode=mode, failure=sim.failure,
                   **trajectory_metrics(sim.states, sim.controls, sim.dt, sim.planned_steps, experiment.criteria))
        execution_rows.append(row)
        np.savez_compressed(out / f"{method}_{scenario}_{mode}.npz", times=sim.times,
                            states=sim.states, controls=sim.controls)
    for (method, guess), result in experiment.solutions.items():
        np.savez_compressed(out / f"{method}_{guess}_plan.npz", states=result.states,
                            controls=result.controls, gains=result.gains, feedforward=result.feedforward,
                            cost_history=result.cost_history, dt=result.dt)
        _write_csv(out / f"{method}_{guess}_iterations.csv", result.iteration_log)
    _write_csv(out / "optimization.csv", experiment.attempts)
    _write_csv(out / "execution.csv", execution_rows)
    metadata = dict(model=asdict(experiment.model), options=asdict(experiment.options),
                    initial_state=experiment.initial_state, scenarios=experiment.scenario_settings,
                    cost=asdict(experiment.cost), criteria=asdict(experiment.criteria), random_seed=experiment.seed,
                    model_checks=experiment.model_checks,
                    versions=dict(python=platform.python_version(), jax=jax.__version__,
                                  numpy=np.__version__, scipy=scipy.__version__),
                    optimization=experiment.attempts, execution=execution_rows)
    (out / "results.json").write_text(json.dumps(_serializable(metadata), indent=2, allow_nan=False), encoding="utf-8")
    _plot_results(experiment, out)
    _save_animations(experiment, out)
    _write_report(experiment, execution_rows, out)
    return out


def _plot_results(experiment, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for (method, guess), result in experiment.solutions.items():
        if guess != "best":
            ax.semilogy(np.arange(len(result.cost_history)), result.cost_history, label=f"{method.upper()} / {guess}")
    ax.set(xlabel="Accepted optimization updates", ylabel="Objective J", title="All initial control sequences")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.savefig(out / "convergence.png", dpi=160)
    plt.close(fig)
    for method in ("ilqr", "ddp"):
        if (method, "best") not in experiment.solutions:
            continue
        fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, layout="constrained")
        for column, mode in enumerate(("open_loop", "feedback")):
            sim = experiment.simulations[(method, "fine_nominal", mode)]
            axes[0, column].plot(sim.times, sim.states[:, 0], label="q1")
            axes[0, column].plot(sim.times, sim.states[:, 1], label="q2")
            axes[1, column].plot(sim.times, sim.states[:, 2], label="dq1")
            axes[1, column].plot(sim.times, sim.states[:, 3], label="dq2")
            axes[2, column].step(sim.times[:-1], sim.controls, where="post", label="Shoulder")
            axes[0, column].axhline(np.pi, color="grey", alpha=.4)
            for row, label in enumerate(("Angle (rad)", "Speed (rad/s)", "Torque (N m)")):
                ax = axes[row, column]
                ax.set_ylabel(label)
                ax.axvline(experiment.options.horizon * experiment.options.dt, color="black", alpha=.4, label="LQR handoff")
                ax.grid(alpha=.25)
                ax.legend(fontsize=8, ncol=2)
            axes[0, column].set_title(mode.replace("_", " ") + (" (diverged)" if sim.failure else ""))
            axes[-1, column].set_xlabel("Time (s)")
        fig.suptitle(f"{method.upper()}: fine integration, nominal initial state; separate vertical scales")
        fig.savefig(out / f"{method}_histories.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for (method, scenario, mode), sim in experiment.simulations.items():
        if scenario not in ("fine_initial_perturbation", "fine_velocity_kick") or mode != "feedback":
            continue
        errors = (sim.states[:, :2] - [np.pi, 0.] + np.pi) % (2 * np.pi) - np.pi
        ax.semilogy(sim.times, np.maximum(1e-12, np.linalg.norm(errors, axis=1)), label=f"{method} / {scenario}")
    ax.set(xlabel="Time (s)", ylabel="Joint-angle error norm (rad)", title="Perturbed feedback execution")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.savefig(out / "perturbations.png", dpi=160)
    plt.close(fig)


def _save_animations(experiment, out):
    template = (Path(__file__).resolve().parents[1] / "ui" / "ani_ui.html").read_text(encoding="utf-8")
    for method in ("ilqr", "ddp"):
        key = (method, "fine_nominal", "feedback")
        if key not in experiment.simulations:
            continue
        sim = experiment.simulations[key]
        if not np.isfinite(sim.states).all():
            continue
        torques = np.r_[sim.controls, sim.controls[-1]]
        data = dict(angles=sim.states[:, :2].tolist(), lengths=[experiment.model.l1, experiment.model.l2],
                    dt=sim.dt, torques=torques.tolist())
        (out / f"{method}_animation.html").write_text(template.replace("__TRAJECTORY__", json.dumps(data)), encoding="utf-8")


def _write_report(experiment, execution_rows, out):
    scenarios = experiment.scenario_settings or default_scenarios(experiment.initial_state)
    kick = scenarios["fine_velocity_kick"]
    perturbed = scenarios["fine_initial_perturbation"]
    fine_substeps = scenarios["fine_nominal"]["substeps"]
    lines = ["# Pendubot DDP and iLQR: measured results", "",
             f"The initial state is {np.asarray(experiment.initial_state).tolist()}; "
             f"the goal is {experiment.cost.goal.tolist()}. Only shoulder torque is applied.", "",
             f"Horizon: {experiment.options.horizon * experiment.options.dt:g} s; dt={experiment.options.dt:g} s; "
             f"random seed={experiment.seed}. Parameters and library versions are in results.json.", "",
             "Q=" + str(np.diag(experiment.cost.Q).tolist()) + ", QN=" + str(np.diag(experiment.cost.QN).tolist())
             + f", r={experiment.cost.r:g}. The running cost is scaled by dt/2 and the terminal cost by 1/2.", "",
             "The six-second default horizon allows energy injection and deceleration. Terminal weights prioritize arrival "
             "with low velocity; the positive torque penalty trades effort against tracking. These choices are empirical, "
             "with identical settings for both methods. Torque is unconstrained and peak demand must be checked for real hardware.", "",
             "## Optimization attempts", "",
             "Both methods receive the same zero, sinusoidal, and smoothed random guesses. "
             "Setup time includes first-use compilation and initial rollout; solve time excludes that setup and includes final gain computation. "
             "Later guesses reuse compiled functions. Iterations include rejected backward/line-search attempts. "
             "The objective uses unwrapped joint angles exactly as in the brief. "
             "The zero_budget10_diagnostic rows deliberately stop after ten attempts to show the effect of insufficient "
             "optimization budget; they are excluded from selection and the main three-seed comparison.", "",
             "| Method | Guess | J | Iterations | Setup s | Solve s | Terminal error | Peak N m | Converged | Swing-up |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in experiment.attempts:
        if row.get("error"):
            lines.append(f"| {row['method']} | {row['initial_guess']} | failed: {row['status']} | | | | | | False | False |")
            continue
        lines.append(f"| {row['method']} | {row['initial_guess']} | {row['objective']:.6f} | {row['iterations']} | "
                     f"{row['setup_seconds']:.3f} | {row['solve_seconds']:.3f} | {row['terminal_state_error']:.5g} | "
                     f"{row['peak_torque']:.3f} | {row['converged']} | {row['swingup_success']} |")
    lines += ["", "A converged solver can terminate at an unsuccessful local optimum. No failed attempt is discarded. "
              "Full stopping reasons and iteration traces are in the CSV and JSON files.", "", "![Convergence](convergence.png)", "",
              "## Execution and stabilization", "",
              f"Success requires both links' absolute vertical errors <= {experiment.criteria.angle_tolerance:g} rad and "
              f"both links' absolute angular speeds <= {experiment.criteria.speed_tolerance:g} rad/s at the planned endpoint, "
              f"then at every sampled state for an additional {experiment.criteria.stabilization_seconds:g} s. "
              "The second link's absolute angle is q1+q2 and its absolute speed is dq1+dq2. "
              "Reported terminal-state error is the Euclidean norm of wrapped joint-angle errors and joint velocities. "
              f"Metrics are checked at sampling instants; fine integration uses {fine_substeps} RK4 substeps per held torque.", "",
              "The selected plan for each method prioritizes nominal swing-up success, then objective. "
              "Both open-loop and feedback executions use local infinite-horizon LQR after the maneuver. "
              f"The perturbed initial state is {np.asarray(perturbed['x0']).tolist()}; "
              f"the velocity kick is {np.asarray(kick['velocity_kick']).tolist()} rad/s at t={kick['kick_time']:g} s. "
              "These two perturbations are tested separately. There is no replanning or hidden control saturation.", "",
              "Even discrete-model open-loop replay can amplify machine-roundoff differences between compiler contexts "
              "during several seconds near the unstable upright. The model-validation section records one-step defects "
              "and full feedback-replay agreement. Finer integration adds a further numerical perturbation. "
              "Diverged runs are retained; missing values after divergence are unavailable, and peak torque is the maximum "
              "observed before failure. Left/right history panels use separate vertical scales so failure excursions do "
              "not obscure the successful feedback trajectory.", "",
              f"| Method | Scenario | Execution | Swing-up | {experiment.criteria.stabilization_seconds:g} s hold | Error at T | Peak N m |",
              "|---|---|---|---|---|---:|---:|"]
    for row in execution_rows:
        lines.append(f"| {row['method']} | {row['scenario']} | {row['mode']} | {row['swingup_success']} | "
                     f"{row['stabilization_success']} | {row['terminal_state_error']:.5g} | {row['peak_torque']:.3f} |")
    lines += ["", "![iLQR histories](ilqr_histories.png)", "", "![DDP histories](ddp_histories.png)", "",
              "![Perturbed feedback](perturbations.png)", "", "## Interpretation", ""]
    for method in ("ilqr", "ddp"):
        rows = [r for r in experiment.attempts if r["method"] == method and not r.get("error")
                and "diagnostic" not in r["initial_guess"]]
        if rows:
            successes = sum(r["swingup_success"] for r in rows)
            best = experiment.solutions[(method, "best")]
            selected = next(name for (m, name), sol in experiment.solutions.items()
                            if m == method and name != "best" and sol is best)
            lines.append(f"- {method.upper()}: {successes}/{len(rows)} initial guesses reached the swing-up criterion. "
                         f"Selected guess: {selected}; selected J={best.objective:.6f}.")
    paired = []
    for guess in ("zero", "sine", "random_smoothed"):
        pair = {r["method"]: r for r in experiment.attempts
                if r["initial_guess"] == guess and not r.get("error")}
        if "ilqr" in pair and "ddp" in pair:
            paired.append(pair)
    if paired:
        delta = max(abs(p["ilqr"]["objective"] - p["ddp"]["objective"]) for p in paired)
        ilqr_time = sum(p["ilqr"]["solve_seconds"] for p in paired)
        ddp_time = sum(p["ddp"]["solve_seconds"] for p in paired)
        lines += ["", f"Across matched initial guesses the largest objective difference is {delta:.3g}. "
                  f"Total warmed optimization time is {ilqr_time:.3f} s for iLQR and {ddp_time:.3f} s for DDP. "
                  "These are measured times on this machine, not general algorithmic guarantees."]
        if delta < 1e-5:
            lines.append("The extra DDP curvature did not produce a material objective improvement in these runs. "
                         + ("DDP required more warmed computation time." if ddp_time > ilqr_time
                            else "DDP required less warmed computation time."))
    failures = [f"{r['method']}/{r['initial_guess']} ({r['status']})" for r in experiment.attempts
                if not r.get("swingup_success", False) or not r.get("converged", False)]
    lines += ["", "Attempts that failed physical arrival or did not meet numerical convergence: "
              + ("; ".join(failures) if failures else "none in this experiment") + ".", "",
              "DDP retains curvature of the nonlinear discrete dynamics; this can change the local optimization path "
              "and requires additional derivative work. Compare each matched seed above before attributing a benefit to "
              "those terms. Neither algorithm guarantees a global optimum or recovery from arbitrary disturbances. "
              "The soft terminal penalty does not impose exact arrival. The perturbed execution table provides the "
              "physical success evidence, independently of objective reduction.", "", "## Model validation", "",
              "```json", json.dumps(experiment.model_checks, indent=2), "```", "",
              "## Reproduce", "", "From the project root, install requirements.txt, then run:", "",
              "```text", "python -m pytest -q", "python -m src.evaluation --output outputs", "```", "",
              "Open debugging.ipynb for interactive execution and outputs/*_animation.html for standalone animations. "
              "See IMPLEMENTATION.md for equations, sign conventions, architecture, and limitations."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    experiment = run_experiments(options=SolverOptions(max_iterations=args.iterations), seed=args.seed)
    out = save_results(experiment, args.output)
    print(f"Saved results to {out.resolve()}")


if __name__ == "__main__":
    main()
