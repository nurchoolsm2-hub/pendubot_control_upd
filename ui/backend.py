"""Notebook runner and editable scenario settings for the Pendubot frontend.

Scientific optimizers stay in src/. All notebook orchestration lives in ui/.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import nbformat
import numpy as np
from IPython.utils.capture import capture_output

from src.controllers import SolverOptions
from src.evaluation import execute_scenarios, save_results
from src.metrics import SuccessCriteria, trajectory_metrics
from .runtime import refresh_core_modules


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPUTE_TAG = "pendubot-compute"


@dataclass(frozen=True)
class RunSettings:
    initial_state: tuple = (0., 0., 0., 0.)
    perturbed_state: tuple = (.02, -.02, 0., 0.)
    velocity_kick: tuple = (.5, -.5)
    kick_time: float = 2.
    dt: float = .02
    horizon: int = 300
    max_iterations: int = 1500
    hold_seconds: float = SuccessCriteria().stabilization_seconds
    fine_substeps: int = 10
    seed: int = 7

    def __post_init__(self):
        for name, size in (("initial_state", 4), ("perturbed_state", 4), ("velocity_kick", 2)):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"{name.replace('_', ' ')} needs {size} finite values")
            object.__setattr__(self, name, tuple(float(v) for v in value))
        SolverOptions(dt=self.dt, horizon=self.horizon, max_iterations=self.max_iterations)
        SuccessCriteria(stabilization_seconds=self.hold_seconds)
        if isinstance(self.fine_substeps, bool) or not isinstance(self.fine_substeps, (int, np.integer)) or self.fine_substeps < 1:
            raise ValueError("Fine integration substeps must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("Random seed must be a nonnegative integer")
        total = self.horizon * self.dt + np.ceil(self.hold_seconds / self.dt - 1e-10) * self.dt
        if not np.isfinite(self.kick_time) or not 0 <= self.kick_time < total:
            raise ValueError(f"Kick time must be between 0 and {total:g} seconds (end excluded)")
        grid_time = round(self.kick_time / self.dt) * self.dt
        if not np.isclose(grid_time, self.kick_time, atol=1e-10, rtol=0):
            raise ValueError(f"Kick time must be a multiple of the control interval ({self.dt:g} s)")

    @property
    def planning_signature(self):
        return self.initial_state, self.dt, self.horizon, self.max_iterations, self.seed

    @property
    def options(self):
        return SolverOptions(dt=self.dt, horizon=self.horizon, max_iterations=self.max_iterations)

    @property
    def criteria(self):
        return SuccessCriteria(stabilization_seconds=self.hold_seconds)

    @property
    def scenarios(self):
        return {
            "discrete_nominal": dict(substeps=1),
            "fine_nominal": dict(substeps=self.fine_substeps),
            "fine_initial_perturbation": dict(substeps=self.fine_substeps, x0=np.array(self.perturbed_state)),
            "fine_velocity_kick": dict(substeps=self.fine_substeps,
                                       velocity_kick=np.array(self.velocity_kick), kick_time=self.kick_time),
        }


@dataclass
class DebuggingRun:
    experiment: object
    output_dir: Path
    settings: RunSettings
    executed_cells: int


def refresh_runtime():
    """Refresh imported model/algorithm references before notebook execution."""
    modules = refresh_core_modules()
    global SolverOptions, SuccessCriteria, execute_scenarios, save_results, trajectory_metrics
    SolverOptions = modules["src.controllers"].SolverOptions
    SuccessCriteria = modules["src.metrics"].SuccessCriteria
    execute_scenarios = modules["src.evaluation"].execute_scenarios
    save_results = modules["src.evaluation"].save_results
    trajectory_metrics = modules["src.metrics"].trajectory_metrics
    return modules


def run_debugging(settings, project_dir=PROJECT_ROOT, progress=print):
    """Execute debugging.ipynb's tagged computation cells using UI settings.

    Notebook display cells are rendered by the frontend instead. The notebook
    retains the same computation path when run independently with Run All.
    """
    modules = refresh_runtime()
    progress(f"Loaded current model: {modules['src.model'].__file__}")
    project_dir = Path(project_dir).resolve()
    notebook_path = project_dir / "debugging.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    cells = [(i, c) for i, c in enumerate(notebook.cells)
             if c.cell_type == "code" and COMPUTE_TAG in c.metadata.get("tags", [])]
    if len(cells) != 3:
        raise ValueError("debugging.ipynb needs its three tagged setup, settings and experiment cells")
    output = project_dir / "outputs" / "interface"
    namespace = {
        "__name__": "pendubot_debugging",
        "_interface_config": dict(options=settings.options, criteria=settings.criteria,
                                  initial_state=np.array(settings.initial_state), scenarios=settings.scenarios,
                                  seed=settings.seed, output_dir=output, progress=progress),
    }
    for index, cell in cells:
        progress(f"Running debugging.ipynb cell {index + 1} ...")
        with capture_output() as captured:
            exec(compile(cell.source, f"{notebook_path.name}:cell-{index + 1}", "exec"), namespace)
        if captured.stdout.strip():
            progress(captured.stdout.strip())
        if captured.stderr.strip():
            progress(captured.stderr.strip())
    experiment = namespace["experiment"]
    if not any((method, "best") in experiment.solutions for method in ("ilqr", "ddp")):
        raise RuntimeError("No finite plan was found. Review the run log and try different planning settings.")
    _save_settings(output, settings)
    return DebuggingRun(experiment, output, settings, len(cells))


def apply_scenarios(previous, settings, progress=print):
    """Re-execute edited disturbances using the existing optimized trajectories."""
    if settings.planning_signature != previous.settings.planning_signature:
        raise ValueError("Planning settings changed. Use Run debugging to compute new plans first.")
    old = previous.experiment
    simulations = execute_scenarios(old.model, old.solutions, settings.scenarios, settings.criteria, progress)
    experiment = replace(old, criteria=settings.criteria, simulations=simulations,
                         scenario_settings=settings.scenarios)
    progress("Saving updated scenario results ...")
    output = save_results(experiment, previous.output_dir)
    _save_settings(output, settings)
    return DebuggingRun(experiment, output, settings, previous.executed_cells)


def _save_settings(output, settings):
    import json
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / "ui_settings.json").write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")


def execution_rows(experiment):
    return [dict(method=method, scenario=scenario, mode=mode, failure=sim.failure,
                 **trajectory_metrics(sim.states, sim.controls, sim.dt, sim.planned_steps, experiment.criteria))
            for (method, scenario, mode), sim in experiment.simulations.items()]
