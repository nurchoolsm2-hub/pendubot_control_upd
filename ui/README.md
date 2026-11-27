# Notebook control panel

Open `interface.ipynb` from the project folder and run its frontend cell. Edit
the fields and click **Run debugging**. The first run includes JAX compilation.
The log tab shows progress; the result tabs show the completed run.

- **Starting states**: planned initial state for optimization, and the actual
  initial state used only in the initial-perturbation scenario. Angles are in
  radians and velocities in rad/s. The second joint is relative to the first.
- **Velocity disturbance**: the two joint-velocity increments and kick time.
  Time must be on the control sampling grid. A kick can occur during the maneuver
  or the subsequent upright hold. This is an instantaneous state disturbance.
- **Run settings**: sampling interval, number of planning steps, optimization
  budget, upright hold duration, fine integration substeps, and random seed.
- **Apply scenario edits**: replay the existing plans after changing the
  perturbed initial state, kick vector/time, hold duration, or fine substeps.
  Changing planning settings or the planned starting state requires a new run.
- **Animations**: select any of the four scenarios, either method or both, and
  feedback or open loop. Failed runs show their finite prefix and failure reason.
- **Convergence/Comparison**: all initial guesses, numerical convergence,
  physical success, peak torque, and execution results.

The original model reference is retained below the control panel. Results are
saved to `outputs/interface/`, preserving the original `outputs/` comparison.
`ui_settings.json` and `results.json` record the settings actually used. Editing
fields does not alter displayed results until a run or replay completes.

The frontend refreshes the project imports when its cell is rerun, and the runner
refreshes model and algorithm imports before debugging. This prevents an older
cached `PendubotModel` from hiding newly added methods such as `energy`. The run
log records the model's actual source file. If another project copy is imported,
the error identifies that file and asks for a kernel restart in the correct folder.

The frontend notebook imports `create_dashboard()` and displays its widget.
All UI implementation stays in this folder:

- `dashboard.py`: fields, controls, status/log display, plot/table rendering, and
  the shared animation selector.
- `backend.py`: settings validation, execution of the three tagged computation
  cells in `debugging.ipynb`, scenario-only replay, and settings persistence.
- `animations.py`: dynamic scenario descriptions and recorded-torque playback.
- `runtime.py`: current-source loading, dependency refresh, and model API checks.

The scientific model, optimizers, metrics, and parameterized experiment functions
remain in `src/`. No optimizer is copied into the frontend. Running
`debugging.ipynb` directly still works with project defaults; the frontend supplies
overrides to those same notebook computation cells. The animation selector in
the debugging notebook also imports its implementation from `ui/`.
