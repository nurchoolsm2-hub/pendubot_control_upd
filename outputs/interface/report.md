# Pendubot DDP and iLQR: measured results

The initial state is [0.0, 0.0, 0.0, 0.0]; the goal is [3.141592653589793, 0.0, 0.0, 0.0]. Only shoulder torque is applied.

Horizon: 6 s; dt=0.02 s; random seed=7. Parameters and library versions are in results.json.

Q=[1.0, 1.0, 0.1, 0.1], QN=[1000.0, 1000.0, 100.0, 100.0], r=0.01. The running cost is scaled by dt/2 and the terminal cost by 1/2.

The six-second default horizon allows energy injection and deceleration. Terminal weights prioritize arrival with low velocity; the positive torque penalty trades effort against tracking. These choices are empirical, with identical settings for both methods. Torque is unconstrained and peak demand must be checked for real hardware.

## Optimization attempts

Both methods receive the same zero, sinusoidal, and smoothed random guesses. Setup time includes first-use compilation and initial rollout; solve time excludes that setup and includes final gain computation. Later guesses reuse compiled functions. Iterations include rejected backward/line-search attempts. The objective uses unwrapped joint angles exactly as in the brief. The zero_budget10_diagnostic rows deliberately stop after ten attempts to show the effect of insufficient optimization budget; they are excluded from selection and the main three-seed comparison.

| Method | Guess | J | Iterations | Setup s | Solve s | Terminal error | Peak N m | Converged | Swing-up |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| ilqr | zero | 5.175306 | 774 | 1.085 | 2.221 | 3.5851e-07 | 26.969 | True | True |
| ilqr | sine | 5.175306 | 583 | 0.005 | 1.935 | 3.5851e-07 | 26.969 | True | True |
| ilqr | random_smoothed | 5.175306 | 838 | 0.004 | 4.609 | 3.5851e-07 | 26.969 | True | True |
| ilqr | zero_budget10_diagnostic | 24.741609 | 10 | 1.793 | 0.059 | 0.11804 | 23.944 | False | False |
| ddp | zero | 5.175306 | 1181 | 3.024 | 4.513 | 3.5898e-07 | 26.969 | True | True |
| ddp | sine | 5.175306 | 1033 | 0.006 | 4.048 | 3.5851e-07 | 26.969 | True | True |
| ddp | random_smoothed | 5.175306 | 926 | 0.006 | 4.462 | 3.5851e-07 | 26.969 | True | True |
| ddp | zero_budget10_diagnostic | 806.519629 | 10 | 2.434 | 0.031 | 1.433 | 21.688 | False | False |

A converged solver can terminate at an unsuccessful local optimum. No failed attempt is discarded. Full stopping reasons and iteration traces are in the CSV and JSON files.

![Convergence](convergence.png)

## Execution and stabilization

Success requires both links' absolute vertical errors <= 0.05 rad and both links' absolute angular speeds <= 0.1 rad/s at the planned endpoint, then at every sampled state for an additional 10 s. The second link's absolute angle is q1+q2 and its absolute speed is dq1+dq2. Reported terminal-state error is the Euclidean norm of wrapped joint-angle errors and joint velocities. Metrics are checked at sampling instants; fine integration uses 10 RK4 substeps per held torque.

The selected plan for each method prioritizes nominal swing-up success, then objective. Both open-loop and feedback executions use local infinite-horizon LQR after the maneuver. The perturbed initial state is [0.02, -0.02, 0.0, 0.0]; the velocity kick is [0.5, -0.5] rad/s at t=2 s. These two perturbations are tested separately. There is no replanning or hidden control saturation.

Even discrete-model open-loop replay can amplify machine-roundoff differences between compiler contexts during several seconds near the unstable upright. The model-validation section records one-step defects and full feedback-replay agreement. Finer integration adds a further numerical perturbation. Diverged runs are retained; missing values after divergence are unavailable, and peak torque is the maximum observed before failure. Left/right history panels use separate vertical scales so failure excursions do not obscure the successful feedback trajectory.

| Method | Scenario | Execution | Swing-up | 10 s hold | Error at T | Peak N m |
|---|---|---|---|---|---:|---:|
| ilqr | discrete_nominal | open_loop | True | True | 3.5851e-07 | 26.969 |
| ilqr | discrete_nominal | feedback | True | True | 3.5851e-07 | 26.969 |
| ilqr | fine_nominal | open_loop | False | False | 11.06 | 63576.884 |
| ilqr | fine_nominal | feedback | True | True | 3.586e-07 | 26.969 |
| ilqr | fine_initial_perturbation | open_loop | False | False | 13.191 | 47779.407 |
| ilqr | fine_initial_perturbation | feedback | True | True | 3.591e-07 | 27.092 |
| ilqr | fine_velocity_kick | open_loop | False | False | 8.418 | 44842.462 |
| ilqr | fine_velocity_kick | feedback | True | True | 2.0085e-05 | 26.969 |
| ddp | discrete_nominal | open_loop | True | True | 3.5851e-07 | 26.969 |
| ddp | discrete_nominal | feedback | True | True | 3.5851e-07 | 26.969 |
| ddp | fine_nominal | open_loop | False | False | 11.06 | 55523.885 |
| ddp | fine_nominal | feedback | True | True | 3.586e-07 | 26.969 |
| ddp | fine_initial_perturbation | open_loop | False | False | 13.196 | 47398.113 |
| ddp | fine_initial_perturbation | feedback | True | True | 3.5254e-07 | 27.111 |
| ddp | fine_velocity_kick | open_loop | False | False | 8.4239 | 47799.405 |
| ddp | fine_velocity_kick | feedback | True | True | 2.0084e-05 | 26.969 |

![iLQR histories](ilqr_histories.png)

![DDP histories](ddp_histories.png)

![Perturbed feedback](perturbations.png)

## Interpretation

- ILQR: 3/3 initial guesses reached the swing-up criterion. Selected guess: random_smoothed; selected J=5.175306.
- DDP: 3/3 initial guesses reached the swing-up criterion. Selected guess: random_smoothed; selected J=5.175306.

Across matched initial guesses the largest objective difference is 7.47e-11. Total warmed optimization time is 8.766 s for iLQR and 13.023 s for DDP. These are measured times on this machine, not general algorithmic guarantees.
The extra DDP curvature did not produce a material objective improvement in these runs. DDP required more warmed computation time.

Attempts that failed physical arrival or did not meet numerical convergence: ilqr/zero_budget10_diagnostic (maximum iterations reached); ddp/zero_budget10_diagnostic (maximum iterations reached).

DDP retains curvature of the nonlinear discrete dynamics; this can change the local optimization path and requires additional derivative work. Compare each matched seed above before attributing a benefit to those terms. Neither algorithm guarantees a global optimum or recovery from arbitrary disturbances. The soft terminal penalty does not impose exact arrival. The perturbed execution table provides the physical success evidence, independently of objective reduction.

## Model validation

```json
{
  "max_equilibrium_residual": 3.60413552989066e-15,
  "max_energy_drift_joules": 5.293543381412746e-10,
  "relative_energy_drift": 3.328637336940984e-11,
  "unforced_seconds": 5.0,
  "integration_dt": 0.002,
  "ilqr_max_one_step_defect": 8.881784197001252e-16,
  "ilqr_max_discrete_feedback_replay_error": 0.0,
  "ddp_max_one_step_defect": 4.440892098500626e-16,
  "ddp_max_discrete_feedback_replay_error": 0.0
}
```

## Reproduce

From the project root, install requirements.txt, then run:

```text
python -m pytest -q
python -m src.evaluation --output outputs
```

Open debugging.ipynb for interactive execution and outputs/*_animation.html for standalone animations. See IMPLEMENTATION.md for equations, sign conventions, architecture, and limitations.
