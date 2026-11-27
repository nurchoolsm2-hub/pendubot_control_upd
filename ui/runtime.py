"""Load the current project code in long-lived notebook kernels.

Python caches imported classes. Invalidate those references in dependency order
before constructing a new frontend or starting another debugging run.
"""
import importlib
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_MODULES = (
    "src.model", "src.controllers", "src.metrics", "src.policy",
    "src.evaluation", "src.simulator",
)


def _load_current(name):
    expected = (PROJECT_ROOT / Path(*name.split("."))).with_suffix(".py").resolve()
    module = importlib.import_module(name)
    actual = Path(module.__file__).resolve()
    if actual != expected:
        raise RuntimeError(
            f"The kernel imported {name} from another project copy: {actual}. "
            f"Open {PROJECT_ROOT / 'interface.ipynb'}, restart its kernel, and Run All. "
            f"Expected source: {expected}")
    return importlib.reload(module)


def refresh_core_modules():
    """Refresh both model classes and modules that imported those classes."""
    importlib.invalidate_caches()
    modules = {name: _load_current(name) for name in CORE_MODULES}
    # Refresh the pre-run test's model reference when it is already imported.
    for name in ("tests.model", "tests.main"):
        if name in sys.modules:
            _load_current(name)
    model = modules["src.model"].PendubotModel
    missing = [name for name in ("dynamics", "discrete_dynamics", "energy")
               if not callable(getattr(model, name, None))]
    if missing:
        source = modules["src.model"].__file__
        raise RuntimeError(
            f"PendubotModel in {source} is missing {', '.join(missing)}. "
            "Use the updated src/model.py from this project.")
    return modules


def create_dashboard(project_dir=PROJECT_ROOT):
    """Frontend entry point; rerunning the notebook cell loads current UI code."""
    refresh_core_modules()
    for name in ("ui.animations", "ui.backend", "ui.dashboard"):
        _load_current(name)
    return sys.modules["ui.dashboard"].create_dashboard(project_dir)
