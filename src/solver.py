import numpy as np
from jax import jit


def solve_trajectory(model, x0, torque, duration=12.0, dt=1/60):
    """RK4 solver with shoulder torque(t, x) evaluated at each stage."""
    dynamics = jit(model.dynamics)

    def rhs(t, x):
        return np.asarray(dynamics(x, torque(t, x)), dtype=float)

    t = np.arange(round(duration / dt)) * dt
    states = np.empty((len(t), 4))
    states[0] = x0
    for i in range(len(t) - 1):
        x = states[i]
        k1 = rhs(t[i], x)
        k2 = rhs(t[i] + dt / 2, x + dt * k1 / 2)
        k3 = rhs(t[i] + dt / 2, x + dt * k2 / 2)
        k4 = rhs(t[i] + dt, x + dt * k3)
        states[i + 1] = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    if not np.isfinite(states).all():
        raise RuntimeError("Pendubot integration produced nonfinite states")
    return states
