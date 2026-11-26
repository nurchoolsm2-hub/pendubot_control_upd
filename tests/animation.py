import numpy as np
from src.solver import solve_trajectory

def torque(t, x):
    # Drive the shoulder anticlockwise toward 2 rad/s using angular velocity feedback
    return 0 if t < 3 else 20.0 * (2.0 - x[2])

def pendubot_trajectory(model, duration=12.0, dt=1/60, x0=None):
    x0 = np.array([np.pi+np.pi/180, 0.0, 0.0, 0.0]) if x0 is None else np.asarray(x0)
    return solve_trajectory(model, x0, torque, duration, dt)
