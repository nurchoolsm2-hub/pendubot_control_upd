# Pendubot swing-up: implementation and execution

Open `interface.ipynb` for the control panel, or `debugging.ipynb` for the full
analysis notebook. From the project root, use a Python
environment with `requirements.txt` installed. Python 3.11 or newer is recommended.

Run the frontend cell in `interface.ipynb`, edit the fields, and click **Run
debugging**. It executes the debugging notebook's tagged computation cells and
shows animation selectors, convergence, comparison tables and a run log. All UI
logic lives in `ui/`; see `ui/README.md`. **Apply scenario edits** replays changed
disturbances using the existing plans. UI results are saved to `outputs/interface/`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name pendubot --display-name "Pendubot"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m src.evaluation --output outputs
```

Select the Pendubot kernel in the notebook. The command-line evaluation produces
the same experiments without requiring a notebook. JAX uses double precision;
the controller module enables `jax_enable_x64` for second derivatives and long
unstable rollouts. On first use, numerical functions are compiled. The saved
results distinguish setup/compilation time from warmed solve time. No network
access is required after installing dependencies.

## Files and responsibilities

- `src/model.py`: existing continuous dynamics, plus differentiable constant-torque
  RK4 discretization and mechanical energy.
- `src/controllers.py`: quadratic objective, solver options, complete iLQR and full
  DDP, optimization histories, and final-trajectory feedback gains.
- `src/policy.py`: sampled trajectory feedback, terminal local LQR, and simulation
  with the torque held constant for a whole sampling interval.
- `src/metrics.py`: physical swing-up and configurable hold criteria, effort, peak
  torque, settling time, and terminal error.
- `src/evaluation.py`: matched initial guesses, optimization comparison, nominal
  and perturbed execution, model checks, figures, data, HTML animations and report.
- `debugging.ipynb`: complete interactive experiment and animation workflow.
- `interface.ipynb`: thin frontend; `ui/dashboard.py`, `ui/backend.py` and
  `ui/animations.py` implement the controls, notebook runner and playback.
- `tests/test_control.py`, `pytest.ini`: derivative, optimization, success-criteria,
  replay and stabilization checks, alongside the original model test.
- `tests/main.py`: replaces the unnecessary external `path` dependency with the
  standard-library `pathlib.Path` so the existing notebook test launcher works.

The original continuous equations and legacy animation demonstration are retained.
`src/solver.py` is retained for its existing callback integration behavior. Use
`simulate_closed_loop` for the sampled-control validation: the legacy solver
reevaluates a callback at intermediate RK4 stages and is a different execution
model. `robot.py`, `interface.ipynb` and the UI files need no changes.

## Model and actuator

Let x = [q1, q2, dq1, dq2], with q1 measured from the downward vertical and q2 the
second link angle relative to the first. The shoulder motor exerts torque between
the fixed support and the first link. Its virtual work is u*dq1, with no torque at
the inter-link joint, so the generalized force is [u, 0]. A relative q2 coordinate
does not create an additional actuator. This differs from an elbow motor, whose
work would depend on the relative joint displacement.

For ri = li/2 and Ii = mi*li^2/12, define

```text
a = I1 + m1*r1^2 + m2*l1^2
b = m2*l1*r2
d = I2 + m2*r2^2

M11 = a + d + 2*b*cos(q2), M12 = M21 = d + b*cos(q2), M22 = d
c1 = -b*sin(q2)*(2*dq1*dq2 + dq2^2)
c2 =  b*sin(q2)*dq1^2
G2 = m2*g*r2*sin(q1 + q2)
G1 = (m1*r1 + m2*l1)*g*sin(q1) + G2

M*ddq + c + G = [u, 0]
xdot = [dq1, dq2, inverse(M)*([u,0] - c - G)]
```

The existing explicit inverse uses determinant a*d - b^2*cos(q2)^2. The supplied
uniform-link parameters are m1=m2=1 kg, l1=l2=1 m and g=9.81 m/s^2.

Mechanical energy is E = 0.5*dq.T*M*dq + U, where

```text
U = -(m1*r1 + m2*l1)*g*cos(q1) - m2*g*r2*cos(q1+q2).
```

All combinations q1,q2 in {0,pi}, with zero velocities and zero input, are rest
equilibria. The evaluation verifies them and measures unforced energy drift.

The RK4 map F(x,u) uses k1=f(x,u), k2=f(x+dt*k1/2,u),
k3=f(x+dt*k2/2,u), k4=f(x+dt*k3,u) and
F=x+dt*(k1+2*k2+2*k3+k4)/6. The same scalar u is used at all stages.

## Objective and numerical choices

The default initial state is [0,0,0,0], goal [pi,0,0,0], dt=0.02 s and N=300,
giving a six-second maneuver. The stabilization duration follows `SuccessCriteria`
and can be edited in the frontend; the current default is ten seconds.

```text
g(x,u) = dt/2 * ((x-goal).T Q (x-goal) + r*u^2)
h(x)   = 1/2 * (x-goal).T QN (x-goal)
Q      = diag(1,1,0.1,0.1)
QN     = diag(1000,1000,100,100)
r      = 0.01
```

The horizon gives time to inject energy, swing up, and decelerate. The terminal
weights strongly favor arriving with low velocity. The positive torque penalty
keeps effort in the tradeoff. These are empirical choices, used identically for
both methods. The terminal penalty is soft and does not force exact arrival.
Torque is unconstrained, as in the brief; its measured peak is reported. The
objective uses the unwrapped state difference exactly as specified, so reaching
a different 2*pi winding has a different objective. Physical metrics and execution
feedback identify equivalent angle windings.

The default maximum is 1500 backward/line-search attempts. Early 300-attempt trials
reached upright but had not generally converged numerically, which motivated the
larger budget. The saved ten-attempt diagnostics deliberately demonstrate the
consequences of stopping too early and are not used to select a controller.

## Full DDP recursion and the iLQR difference

At a nominal (xbar,ubar), let A=F_x, B=F_u, v=V_x at the next stage, and P=V_xx.
Using H for the local action-value function, the derivatives are

```text
Hx  = gx + A.T*v
Hu  = gu + B.T*v
Hxx = gxx + A.T*P*A + sum_i v[i]*F[i]_xx
Hux = gux + B.T*P*A + sum_i v[i]*F[i]_ux
Huu = guu + B.T*P*B + sum_i v[i]*F[i]_uu
```

Full DDP retains all three summations. iLQR drops those summations and uses the
same remaining code. JAX differentiates the **complete discrete RK4 map** with
respect to z=[x,u], yielding F_z with shape (4,5) and F_zz with shape (4,5,5).
F_uu need not vanish for RK4 even though the continuous equations are affine in u.

For a scalar control, regularize D=Huu+lambda and require it to be finite and
positive. If any stage fails, increase lambda by a factor of ten and restart the
whole backward pass. The initialized regularization is 1e-6 and maximum is 1e12.
For a valid pass,

```text
k = Hu/D
K = Hux/D
du = -alpha*k - K*dx

Vx  = Hx - K.T*Hu - Hux.T*k + K.T*Huu*k
Vxx = Hxx - K.T*Hux - Hux.T*K + K.T*Huu*K
```

The terminal conditions are v=QN*(xN-goal), P=QN. Hessians are symmetrized to
remove numerical asymmetry. Value propagation substitutes the regularized policy
into the original, unregularized action-value quadratic. Both algorithms follow
the positive-gain, negative-feedback sign convention of the brief.

Forward trials use alpha in [1,1/2,...,1/128]. A step is accepted only when it has
finite rollout and positive actual reduction exceeding 1e-4 of its positive
predicted reduction. Regularization then decreases by a factor of five, down to
1e-9. Rejected trials preserve the last accepted trajectory and cost. The
iteration CSV records accepted and rejected attempts and regularization.

Convergence requires a small normalized control correction (default 1e-5), or a
small objective reduction together with that small correction. The correction is
max(abs(k)/(1+abs(ubar))). The correction-only check is applied at low
regularization so that a large artificial lambda cannot by itself declare
convergence. Relative objective tolerance is 1e-8. Budget and regularization exits
are recorded as nonconvergence. Final gains are recomputed about the final
accepted trajectory; gains from the preceding iteration are never used for
execution.

## Closed-loop execution and success

At sample k, open-loop execution uses ubar[k]; trajectory feedback uses
ubar[k]-K[k]*(x-xbar[k]). The feedforward optimization correction k is not applied
again during execution. Between samples the input is constant, including every
RK4 stage and every finer-integration substep.

After the maneuver, both execution modes switch to infinite-horizon discrete LQR
around [pi,0,0,0]. Its gain comes from the discrete algebraic Riccati equation for
the upright linearization, with Qlocal=diag(100,100,10,10), rlocal=0.01, and running
weights multiplied by dt. Its closed-loop discrete eigenvalues are checked to be
inside the unit circle. This controller has a local basin of attraction; a failed
open-loop maneuver may enter the tail far outside that basin and diverge.

Successful swing-up means that, at T, both links' absolute angle errors are at most
0.05 rad and both links' absolute angular speeds are at most 0.10 rad/s. The second
link's absolute angle is q1+q2 and speed is dq1+dq2. Successful stabilization means
the same bounds hold at every sampled state from T to the end of the configured
hold, including endpoints.
Success requires both tests. A low cost or solver convergence alone is insufficient.
Terminal-state error is the Euclidean norm of wrapped joint-angle errors and joint
velocities; its components mix units and are also reported separately.

The comparison uses three shared guesses: zero torque, a 5 N m sinusoid at 0.5 Hz,
and smoothed Gaussian noise with standard deviation 2 N m before a 15-sample moving
average. Random seed is 7. Best-plan selection first prioritizes physical arrival,
then objective, and the selected guess is disclosed. Additional matched
ten-attempt zero-input diagnostics are saved separately.

With the default scenario settings, each selected method runs open-loop and feedback execution with:

1. The optimizer's discrete map, one RK4 step per 0.02 s sample.
2. Finer integration, ten 0.002 s substeps per held torque.
3. Finer integration and an initial perturbation [0.02,-0.02,0,0].
4. Finer integration and a velocity kick [0.5,-0.5] rad/s at t=2 s.

Each run includes the configured duration of terminal LQR. The two perturbation scenarios are
separate in the comparison; the automated regression additionally combines them.
The kick is applied once before measuring state at the specified sample. Execution
failures are retained, with a reason and NaNs for the unavailable remainder.
Metrics certify the sampled trajectory, not every instant between samples.

## Result files and interpretation

`outputs/report.md` contains the measured comparison, physical success table,
state/torque histories, convergence plots, unsuccessful cases and model checks.
The CSV tables and per-iteration traces support further analysis. NPZ files retain
plans, feedback gains and execution trajectories. `results.json` records all
parameters, versions, timings and seeds. The standalone HTML animations show
swing-up and the configured stabilization period using recorded torques.

The two algorithms solve a nonlinear, nonconvex problem and need not select the
same local optimum. Extra DDP curvature is not a guarantee of fewer iterations,
lower computation time, smaller torque, or robustness. See the measured paired
initial-guess results rather than comparing only the selected plans. Torque limits,
measurement noise, motor dynamics and model uncertainty are not modeled; no
real-hardware stability or global recovery claim is made.
