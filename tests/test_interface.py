"""Configuration propagation and playback checks for the notebook frontend."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import pytest
from IPython.display import IFrame

from src.controllers import QuadraticCost
from src.evaluation import ExperimentResults
from src.model import PendubotModel
from ui import animations, backend
from ui.backend import DebuggingRun, RunSettings


@pytest.mark.parametrize("kwargs", [
    dict(initial_state=(0., 0.)), dict(perturbed_state=(0., 0., float("nan"), 0.)),
    dict(velocity_kick=(1.,)), dict(kick_time=2.01), dict(kick_time=16.),
    dict(hold_seconds=0.), dict(fine_substeps=0), dict(seed=-1),
])
def test_settings_reject_invalid_scenario_inputs(kwargs):
    with pytest.raises(ValueError):
        RunSettings(**kwargs)


def test_kick_during_upright_hold_is_preserved():
    settings = RunSettings(kick_time=8.)
    assert settings.scenarios["fine_velocity_kick"]["kick_time"] == 8.
    np.testing.assert_array_equal(settings.scenarios["fine_velocity_kick"]["velocity_kick"], [.5, -.5])


def test_runner_executes_real_debugging_cells_with_ui_overrides(tmp_path, monkeypatch):
    import src.evaluation as evaluation
    import tests.main as main_tests

    notebook = Path(__file__).resolve().parents[1] / "debugging.ipynb"
    (tmp_path / notebook.name).write_bytes(notebook.read_bytes())
    received = {}
    expected = SimpleNamespace(solutions={("ilqr", "best"): object()})

    def optimize(**kwargs):
        received.update(kwargs)
        return expected

    def save(experiment, output):
        assert experiment is expected
        Path(output).mkdir(parents=True, exist_ok=True)
        return Path(output)

    monkeypatch.setattr(main_tests, "run_tests", lambda name: None)
    monkeypatch.setattr(evaluation, "check_model", lambda model: {})
    monkeypatch.setattr(evaluation, "run_experiments", optimize)
    monkeypatch.setattr(evaluation, "save_results", save)
    monkeypatch.setattr(backend, "refresh_runtime", lambda: {"src.model": SimpleNamespace(__file__="model.py")})
    settings = RunSettings(initial_state=(.1, 0., .2, 0.), perturbed_state=(.12, -.01, .2, 0.),
                           velocity_kick=(-.8, .3), kick_time=3., hold_seconds=2., fine_substeps=4, seed=11)
    run = backend.run_debugging(settings, tmp_path, progress=lambda _: None)
    assert run.experiment is expected
    assert run.executed_cells == 3
    np.testing.assert_array_equal(received["initial_state"], settings.initial_state)
    np.testing.assert_array_equal(received["scenarios"]["fine_initial_perturbation"]["x0"], settings.perturbed_state)
    np.testing.assert_array_equal(received["scenarios"]["fine_velocity_kick"]["velocity_kick"], settings.velocity_kick)
    assert received["scenarios"]["fine_velocity_kick"]["kick_time"] == 3.
    assert received["criteria"].stabilization_seconds == 2.
    assert received["options"].horizon == settings.horizon
    assert received["seed"] == 11
    assert (run.output_dir / "ui_settings.json").exists()


def test_apply_scenarios_reuses_plans_and_preserves_previous_run(tmp_path, monkeypatch):
    settings = RunSettings()
    solutions = {("ilqr", "best"): object(), ("ddp", "best"): object()}
    old = ExperimentResults(PendubotModel(), settings.options, QuadraticCost(), settings.criteria,
        settings.seed, [], solutions, {"previous": object()}, {}, np.zeros(4), settings.scenarios)
    previous = DebuggingRun(old, tmp_path, settings, 3)
    received = {}

    def replay(model, plans, scenarios, criteria, progress):
        assert plans is solutions
        received.update(scenarios=scenarios, criteria=criteria)
        return {"updated": object()}

    monkeypatch.setattr(backend, "execute_scenarios", replay)
    monkeypatch.setattr(backend, "save_results", lambda experiment, path: path)
    changed = replace(settings, velocity_kick=(1., -.25), kick_time=4., hold_seconds=3.)
    result = backend.apply_scenarios(previous, changed, progress=lambda _: None)
    assert result.experiment.solutions is solutions
    assert "previous" in old.simulations and "updated" in result.experiment.simulations
    assert received["scenarios"]["fine_velocity_kick"]["kick_time"] == 4.
    assert received["criteria"].stabilization_seconds == 3.
    with pytest.raises(ValueError, match="Planning settings changed"):
        backend.apply_scenarios(previous, replace(changed, initial_state=(.1, 0., 0., 0.)))


def test_failed_playback_truncates_nans_and_uses_recorded_torques(monkeypatch):
    settings = RunSettings(velocity_kick=(1., -.2), kick_time=4.)
    simulation = SimpleNamespace(states=np.array([[0., 0., 0., 0.], [.1, .2, 0., 0.], [np.nan] * 4]),
                                 controls=np.array([1.5, 2.5]), dt=.02, failure="integration diverged")
    experiment = SimpleNamespace(model=PendubotModel(), scenario_settings=settings.scenarios,
                                 simulations={("ilqr", "fine_velocity_kick", "open_loop"): simulation})
    observed = {}

    def render(model, states, dt, torque):
        observed["states"] = states
        observed["torques"] = [torque(i * dt, x) for i, x in enumerate(states)]
        return IFrame("about:blank", width="100%", height=540)

    monkeypatch.setattr(animations, "animate", render)
    items = animations.animation_items(experiment, "ilqr", "fine_velocity_kick", "open_loop")
    assert any("4 s" in getattr(item, "data", "") for item in items)
    assert any("Run stopped" in getattr(item, "data", "") for item in items)
    np.testing.assert_array_equal(observed["states"], simulation.states[:2])
    np.testing.assert_array_equal(observed["torques"], [1.5, 1.5])


def test_notebook_frontend_contains_no_workflow_implementation():
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(root / "interface.ipynb", as_version=4)
    cells = [c for c in notebook.cells if c.cell_type == "code"]
    assert len(cells) == 1
    assert "from ui.runtime import create_dashboard" in cells[0].source
    assert "run_experiments(" not in cells[0].source


def test_runtime_recovers_model_cached_without_energy():
    """Reproduce an older notebook class while the updated source is on disk."""
    import ast
    import src.model as model_module
    import src.evaluation as evaluation

    tree = ast.parse(Path(model_module.__file__).read_text(encoding="utf-8"))
    model_class = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    model_class.body = [node for node in model_class.body
                        if not isinstance(node, ast.FunctionDef) or node.name != "energy"]
    namespace = {"__name__": "src.model"}
    exec(compile(tree, "cached-old-model.py", "exec"), namespace)
    legacy = namespace["PendubotModel"]
    with pytest.raises(AttributeError, match="energy"):
        evaluation.check_model(legacy(), seconds=.02)
    previous_model, previous_evaluation_model = model_module.PendubotModel, evaluation.PendubotModel
    model_module.PendubotModel = evaluation.PendubotModel = legacy
    try:
        modules = backend.refresh_runtime()
        fresh = modules["src.model"].PendubotModel()
        assert callable(fresh.energy)
        assert evaluation.PendubotModel is type(fresh)
        assert backend.SolverOptions is modules["src.controllers"].SolverOptions
        result = evaluation.check_model(fresh, seconds=.1)
        assert result["relative_energy_drift"] < 1e-8
    finally:
        # Keep later tests usable even if recovery itself fails.
        if model_module.PendubotModel is legacy:
            model_module.PendubotModel = previous_model
        if evaluation.PendubotModel is legacy:
            evaluation.PendubotModel = previous_evaluation_model


def test_runtime_reports_an_import_from_another_project_copy(monkeypatch, tmp_path):
    import src.model as model_module
    from ui.runtime import refresh_core_modules

    monkeypatch.setattr(model_module, "__file__", str(tmp_path / "model.py"))
    with pytest.raises(RuntimeError, match="another project copy"):
        refresh_core_modules()
