"""Physical success criteria, deliberately separate from solver convergence."""
from dataclasses import dataclass

import numpy as np


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def state_error(state, goal=(np.pi, 0., 0., 0.)):
    """Joint-coordinate error, with equivalent 2*pi windings identified."""
    e = np.array(np.asarray(state) - np.asarray(goal), dtype=float, copy=True)
    e[..., :2] = wrap_angle(e[..., :2])
    return e


@dataclass(frozen=True)
class SuccessCriteria:
    angle_tolerance: float = 0.05      # rad; EACH link's absolute vertical error
    speed_tolerance: float = 0.10      # rad/s; EACH link's absolute angular speed
    stabilization_seconds: float = 10.0

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in
               (self.angle_tolerance, self.speed_tolerance, self.stabilization_seconds)):
            raise ValueError("Success tolerances and stabilization time must be positive")


def upright_mask(states, criteria=None):
    criteria = SuccessCriteria() if criteria is None else criteria
    x = np.asarray(states)
    angles = wrap_angle(np.stack((x[..., 0] - np.pi, x[..., 0] + x[..., 1] - np.pi), axis=-1))
    speeds = np.stack((x[..., 2], x[..., 2] + x[..., 3]), axis=-1)
    return (np.isfinite(x).all(axis=-1)
            & (np.max(np.abs(angles), axis=-1) <= criteria.angle_tolerance)
            & (np.max(np.abs(speeds), axis=-1) <= criteria.speed_tolerance))


def trajectory_metrics(states, controls, dt, planned_steps=None, criteria=None):
    criteria = SuccessCriteria() if criteria is None else criteria
    x, u = np.asarray(states, dtype=float), np.asarray(controls, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4 or u.shape != (len(x) - 1,) or dt <= 0:
        raise ValueError("Expected states (N+1,4), controls (N,), and positive dt")
    n = len(u) if planned_steps is None else int(planned_steps)
    if not 0 <= n <= len(u):
        raise ValueError("planned_steps is outside the trajectory")
    ok = upright_mask(x, criteria)
    tail_steps = int(np.ceil(criteria.stabilization_seconds / dt - 1e-10))
    enough_tail = len(u) - n >= tail_steps
    swingup = bool(ok[n])
    stable = bool(enough_tail and np.all(ok[n:n + tail_steps + 1]))
    # Settling time: first sample after which every remaining sample is upright.
    suffix_ok = np.logical_and.accumulate(ok[::-1])[::-1]
    settled = np.flatnonzero(suffix_ok)
    e = state_error(x[n])
    link_errors = wrap_angle(np.column_stack((x[n:, 0] - np.pi, x[n:, 0] + x[n:, 1] - np.pi)))
    return dict(swingup_success=swingup, stabilization_success=stable,
                success=bool(swingup and stable),
                terminal_state_error=float(np.linalg.norm(e)),
                terminal_angle_error=float(np.max(np.abs(e[:2]))),
                terminal_speed_error=float(np.max(np.abs(e[2:]))),
                peak_torque=float(np.max(np.abs(u[np.isfinite(u)]))) if np.isfinite(u).any() else 0.,
                maneuver_peak_torque=float(np.max(np.abs(u[:n]))) if n else 0.,
                torque_squared_integral=float(dt * (u @ u)),
                settling_time=float(settled[0] * dt) if len(settled) else None,
                max_hold_link_error=float(np.max(np.abs(link_errors))),
                finite=bool(np.isfinite(x).all() and np.isfinite(u).all()))
