"""Sampled trajectory feedback, terminal LQR, and zero-order-hold execution.

Call simulate_closed_loop for validated execution. Unlike solver.solve_trajectory,
it measures the state once per sample and holds that torque at every RK4 stage.
TrajectoryPolicy(t, x) is also a pure torque callback for displays/legacy callers.
"""
from dataclasses import dataclass

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_discrete_are

from .metrics import state_error


class LocalLQR:
    """Discrete infinite-horizon LQR around the upright equilibrium."""

    def __init__(self, model, dt=0.02, Q=None, r=0.01, goal=None):
        self.goal = np.array([np.pi, 0., 0., 0.] if goal is None else goal, dtype=float)
        Q = np.diag([100., 100., 10., 10.]) if Q is None else np.asarray(Q, dtype=float)
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(r) or r <= 0:
            raise ValueError("dt and r must be positive and finite")
        if self.goal.shape != (4,) or not np.isfinite(self.goal).all():
            raise ValueError("goal must have shape (4,) and finite entries")
        if Q.shape != (4, 4) or not np.allclose(Q, Q.T) or np.linalg.eigvalsh(Q).min() <= 0:
            raise ValueError("LQR Q must be symmetric positive definite")
        if not np.allclose(model.dynamics(self.goal, 0.), 0., atol=1e-10):
            raise ValueError("LQR goal must be a zero-torque equilibrium")
        discrete = lambda z: model.discrete_dynamics(z[:4], z[4], dt)
        derivative = np.asarray(jax.jacfwd(discrete)(jnp.array([*self.goal, 0.])))
        A, B = derivative[:, :4], derivative[:, 4:]
        R = np.array([[dt * r]])
        P = solve_discrete_are(A, B, dt * Q, R)
        self.gain = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A).reshape(4)
        self.eigenvalues = np.linalg.eigvals(A - B @ self.gain[None, :])
        if np.max(np.abs(self.eigenvalues)) >= 1:
            raise RuntimeError("Terminal LQR is not locally stabilizing")

    def __call__(self, state):
        return float(-self.gain @ state_error(state, self.goal))


class TrajectoryPolicy:
    def __init__(self, result, local_lqr, feedback=True):
        self.result, self.local_lqr, self.feedback = result, local_lqr, bool(feedback)

    def at_step(self, step, state):
        r = self.result
        if step >= len(r.controls):
            return self.local_lqr(state)
        if step < 0:
            raise ValueError("step must be nonnegative")
        correction = r.gains[step] @ state_error(state, r.states[step]) if self.feedback else 0.
        return float(r.controls[step] - correction)

    def __call__(self, t, state):
        if not np.isfinite(t) or t < 0:
            raise ValueError("time must be nonnegative and finite")
        return self.at_step(int(np.floor(t / self.result.dt + 1e-9)), state)


@dataclass
class SimulationResult:
    times: np.ndarray
    states: np.ndarray
    controls: np.ndarray
    dt: float
    planned_steps: int
    substeps: int
    feedback: bool
    failure: str | None = None


def simulate_closed_loop(model, result, *, feedback=True, x0=None, hold_seconds=5.,
                         substeps=1, velocity_kick=None, kick_time=2., local_lqr=None):
    """Execute nominal inputs or trajectory feedback, then local LQR.

    substeps=1 reproduces the optimizer's discrete map; substeps=10 validates
    against continuous dynamics at dt/10. Torque remains constant for all substeps.
    A velocity kick adds [delta_dq1, delta_dq2] once at the specified sample.
    Failed executions are returned with NaNs and a failure reason for evaluation.
    """
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    if not np.isfinite(hold_seconds) or hold_seconds < 0:
        raise ValueError("hold_seconds must be nonnegative and finite")
    dt, n = result.dt, len(result.controls)
    count = n + int(np.ceil(hold_seconds / dt - 1e-10))
    initial = np.array(result.states[0] if x0 is None else x0, dtype=float, copy=True)
    if initial.shape != (4,) or not np.isfinite(initial).all():
        raise ValueError("x0 must be a finite state of shape (4,)")
    kick_step, kick = -1, np.zeros(2)
    if velocity_kick is not None:
        kick = np.asarray(velocity_kick, dtype=float)
        if kick.shape != (2,) or not np.isfinite(kick).all():
            raise ValueError("velocity_kick must have two finite components")
        if not np.isfinite(kick_time) or kick_time < 0 or kick_time >= count * dt:
            raise ValueError("kick_time must fall inside the simulation")
        kick_step = int(round(kick_time / dt))
        if not np.isclose(kick_step * dt, kick_time, atol=1e-10, rtol=0):
            raise ValueError("kick_time must be an exact sampling instant")
    local_lqr = LocalLQR(model, dt) if local_lqr is None else local_lqr
    policy = TrajectoryPolicy(result, local_lqr, feedback)

    @jax.jit
    def integrate(state, torque):
        return jax.lax.fori_loop(0, substeps,
                                lambda _, x: model.discrete_dynamics(x, torque, dt / substeps), state)

    states, controls = np.full((count + 1, 4), np.nan), np.full(count, np.nan)
    states[0] = initial
    failure = None
    for i in range(count):
        if i == kick_step:
            states[i, 2:] += kick
        controls[i] = policy.at_step(i, states[i])
        states[i + 1] = np.asarray(integrate(states[i], controls[i]))
        if not np.isfinite(states[i + 1]).all() or np.max(np.abs(states[i + 1])) > 1e6:
            failure = f"integration diverged at sample {i + 1}"
            states[i + 1:] = np.nan
            break
    return SimulationResult(np.arange(count + 1) * dt, states, controls, dt, n, substeps, feedback, failure)
