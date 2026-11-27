# Pendubot Control: iLQR vs. DDP

Swing up and stabilize a two-link pendubot using **one motor at the base joint**.
This project implements iterative Linear Quadratic Regulator (**iLQR**) and full
Differential Dynamic Programming (**DDP**), compares their optimization results,
and tests their feedback policies under disturbances.

The notebook dashboard lets you edit scenario parameters, run both optimizers,
inspect convergence, and play the resulting animations.

![Pendubot system diagram](ui/schematics/Pendubot.png)

## What is included

- A differentiable pendubot model with constant-input RK4 discretization.
- Full DDP with second derivatives of the **discrete dynamics**; iLQR uses the
  same optimizer with those dynamics-curvature terms omitted.
- Backward recursion, adaptive regularization, forward rollout, and line search.
- Matched comparisons using the same dynamics, objective, initial guesses, and
  stopping tolerances.
- Sampled trajectory feedback followed by local upright LQR stabilization.
- Nominal, initial-state perturbation, and velocity-kick execution scenarios.
- A notebook frontend with its UI logic and runner contained in [`ui/`](ui/).
- Saved reports, numerical data, convergence plots, and standalone animations.

## Quick start

Use a Python environment with the packages in [`requirements.txt`](requirements.txt).
Python 3.11 or newer is recommended. The implementation has been exercised on
Windows with Python 3.14 and CPU JAX.

```bash
git clone https://github.com/nurchoolsm2-hub/pendubot_control_upd.git
cd pendubot_control_upd
python -m venv .venv
```

Install dependencies and register the notebook kernel using the commands for
your operating system.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name pendubot --display-name "Pendubot"
```

**macOS / Linux**

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name pendubot --display-name "Pendubot"
```

Open the repository folder in your notebook environment, such as VS Code or
Jupyter, and select the **Pendubot** kernel. Run notebooks from the repository
root so the `src` and `ui` packages can be imported.

### Use the dashboard

1. Open [`interface.ipynb`](interface.ipynb) and run its frontend cell.
2. Edit **Starting states**, **Velocity disturbance**, or **Run settings**.
3. Click **Run debugging**. The dashboard executes the computation cells in
   [`debugging.ipynb`](debugging.ipynb) and saves the completed experiment.
4. Use the **Animations**, **Convergence**, **Comparison**, and **Run log** tabs.
5. In the animation selector, choose the scenario, iLQR/DDP/both, and feedback or
   open-loop playback. The display updates automatically and replaces the previous
   animations. Click **Refresh animations** to restart the current selection.

The first run includes JAX compilation and takes longer. JAX double precision
is enabled for derivative calculations and unstable upright trajectories.

After editing a disturbance, the perturbed starting state, hold duration, or
fine integration substeps, click **Apply scenario edits** to reuse the optimized
plans. A changed planned starting state, sampling interval, planning horizon,
optimization budget, or random seed requires **Run debugging** again.
Selecting a different animation replays an existing result.

GitHub provides a static notebook preview. Live controls require a running local
kernel. For animation playback without a notebook, clone or download the
repository and open an exported HTML animation in your browser.

### Run the analysis notebook or command line

You can also open [`debugging.ipynb`](debugging.ipynb) and run all cells directly.
It contains model checks, optimization, comparison tables, plots, and the shared
animation selector.

With the project environment activated, run the complete experiment or tests:

```bash
python -m src.evaluation --output outputs
python -m pytest -q
```

To change the command-line optimization budget or random seed:

```bash
python -m src.evaluation --output outputs --iterations 1500 --seed 7
```

On Windows, you can use `.\.venv\Scripts\python.exe` instead of `python` without
activating the environment. On macOS/Linux, use `.venv/bin/python`.

## Model and default experiment

The state is `x = [q1, q2, dq1, dq2]`. The first angle is measured from the
downward vertical; the second angle is relative to the first link. Angles use
radians and angular velocities use rad/s. Only the shoulder torque is commanded;
the generalized force is `[u, 0]` and the elbow remains unactuated.

| Parameter | Default |
|---|---|
| Initial state | `[0, 0, 0, 0]` |
| Upright target | `[pi, 0, 0, 0]` |
| Link masses and lengths | Both masses 1 kg; both lengths 1 m |
| Gravity | 9.81 m/s² |
| Control interval | 0.02 s, or 50 Hz |
| Planning horizon | 300 steps, or 6 s |
| Upright stabilization period | 10 s, configurable in the dashboard |
| Running state weights `Q` | `diag(1, 1, 0.1, 0.1)` |
| Terminal state weights `QN` | `diag(1000, 1000, 100, 100)` |
| Torque weight `r` | 0.01 |
| Main optimization budget | 1,500 attempts |
| Objective / control-correction tolerances | `1e-8` / `1e-5` |
| Random seed | 7 |

Both methods minimize the same quadratic running and terminal objective. The
running cost is multiplied by `dt/2` and the terminal cost by `1/2`. Optimization
uses unwrapped joint-angle errors; physical success metrics and execution
feedback account for equivalent angle windings.

The terminal penalty is soft, and torque is unconstrained. A small objective
does not by itself establish successful swing-up or stabilization.

## Comparing iLQR and DDP

Each method receives the same three initial torque guesses:

| Guess | Definition |
|---|---|
| `zero` | Zero torque at every planning step |
| `sine` | A 5 N·m sine wave at 0.5 Hz |
| `random_smoothed` | Gaussian samples with standard deviation 2 N·m before a 15-sample moving average |

The optimizers update these sequences freely. Compare matched guesses, such as
`iLQR / zero` against `DDP / zero`. Two additional
`zero_budget10_diagnostic` runs deliberately stop after ten attempts to document
incomplete optimization; they are separate from the main comparison.

The full optimization table reports **objective value, attempt count, setup time,
solve time, terminal-state error, and peak torque**. Solve time excludes initial
setup/compilation. Attempt counts include rejected backward or line-search
attempts; the convergence plot counts accepted trajectory updates.

The checked-in example reaches approximately `J = 5.175306` with both methods and
a nominal peak torque of approximately `26.97 N·m`. The extra DDP curvature did
not produce a meaningful objective improvement in those runs and required more
computation overall. This is an experimental result for the recorded settings;
timings and optimization behavior can vary with the configuration and machine.

![Example convergence comparison](outputs/interface/convergence.png)

See the [saved comparison report](outputs/interface/report.md) and
[full optimization table](outputs/interface/optimization.csv) for all attempts.
The full table includes the per-guess terminal error, which is omitted from the
dashboard's optimization table.

## Execution scenarios and success criteria

The selected plan for each method is executed in four scenarios, using both
open-loop playback and trajectory feedback: **16 execution runs** in total.
The two disturbances below are tested separately in the main comparison.

| Scenario | Default execution |
|---|---|
| `discrete_nominal` | No added disturbance; the same 0.02 s RK4 map used by the optimizer |
| `fine_nominal` | No added disturbance; ten 0.002 s RK4 substeps per control interval |
| `fine_initial_perturbation` | Fine integration, starting from `[0.02, -0.02, 0, 0]` |
| `fine_velocity_kick` | Fine integration, adding `[0.5, -0.5]` rad/s to joint velocities at 2 s |

Fine integration keeps the commanded torque constant for every substep. The
controller continues to update at 50 Hz. Both execution modes switch to local
upright LQR after the planned maneuver.

The dashboard exposes the actual perturbed starting state, both velocity-kick
components, and kick time. A kick may occur during the maneuver or the upright
hold, at an exact control sampling instant. It changes joint velocities while
leaving angles continuous; it is not a Cartesian force or an applied torque
pulse with a specified point of application.

Successful swing-up requires each link's absolute vertical error to be at most
**0.05 rad** and each link's absolute angular speed to be at most **0.10 rad/s**
at the planned endpoint. Successful stabilization requires those bounds at every
sample throughout the configured hold. The second link's absolute angle is
`q1 + q2` and its absolute angular speed is `dq1 + dq2`.

The animation selector labels the settings of the completed run. Failed
executions display the finite portion of the trajectory and the failure reason.

## Saved results

Dashboard runs write to [`outputs/interface/`](outputs/interface/). Standalone
debugging-notebook and command-line runs default to [`outputs/`](outputs/).

| Output | Contents |
|---|---|
| `report.md` | Comparison, interpretation, model checks, and execution outcomes |
| `optimization.csv` | All requested optimization metrics for every initial guess |
| `execution.csv` | Scenario success, terminal error, torque, and failure information |
| `results.json` | Experiment settings, versions, metrics, and model-validation results |
| `ui_settings.json` | Dashboard input settings; dashboard runs only |
| `*_iterations.csv` | Accepted and rejected optimization attempts |
| `*_plan.npz` | Nominal states, torques, gains, and objective history |
| Other `.npz` files | Recorded execution states, times, and motor torques |
| `.png` figures | Convergence, state/torque histories, and perturbation responses |
| `ilqr_animation.html`, `ddp_animation.html` | Standalone nominal fine-integration feedback animations |

Use the notebook selector for perturbed and open-loop animations. The exported
HTML animations show the nominal feedback scenario and should be opened locally
in a browser.

## Repository guide

| Location | Responsibility |
|---|---|
| [`interface.ipynb`](interface.ipynb) | Thin dashboard frontend |
| [`debugging.ipynb`](debugging.ipynb) | Executable experiment and analysis workflow |
| [`ui/`](ui/) | Widgets, callbacks, notebook runner, input validation, import refresh, and playback |
| [`src/model.py`](src/model.py) | Continuous dynamics, differentiable RK4 map, and mechanical energy |
| [`src/controllers.py`](src/controllers.py) | Shared iLQR/full-DDP optimizer |
| [`src/policy.py`](src/policy.py) | Sampled feedback, constant-torque execution, and terminal LQR |
| [`src/evaluation.py`](src/evaluation.py) | Initial guesses, matched experiments, scenario execution, plots, and exports |
| [`src/metrics.py`](src/metrics.py) | Physical success definitions and performance metrics |
| [`tests/`](tests/) | Model, derivative, optimization, feedback, and frontend regression checks |
| [`theoretical_analysis/`](theoretical_analysis/) | Model derivations |

Read [`IMPLEMENTATION.md`](IMPLEMENTATION.md) for the equations and numerical
conventions, or [`ui/README.md`](ui/README.md) for the frontend/backend structure.

## Troubleshooting

- **Missing imports or widget support:** install `requirements.txt` into the
  selected notebook kernel's environment, then restart that kernel.
- **An older model is loaded, or an `energy` method is missing:** reopen
  `interface.ipynb`, restart the kernel, and rerun its frontend cell. The frontend
  refreshes project imports, and the run log records the actual model source.
- **Another project copy is imported:** open this repository as the notebook
  working folder and restart the kernel. Avoid mixing imports from multiple
  extracted copies of the project.
- **Invalid kick time:** choose a multiple of the control interval that falls
  within the maneuver plus the configured hold duration.
- **A simulation fails:** inspect the execution table and run log. Physical
  success and numerical optimizer convergence are reported separately.
