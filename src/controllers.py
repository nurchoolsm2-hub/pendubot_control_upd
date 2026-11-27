"""Finite-horizon iLQR and full DDP for the single-input pendubot.

Both methods use precisely the same quadratic objective, RK4 dynamics, line
search, regularization and stopping rules. DDP alone retains V_x . F_zz.
Gains follow the brief's sign convention: u_new = u - alpha*k - K @ dx.
The optimization objective uses unwrapped angles, as specified in the brief.
"""
from dataclasses import dataclass, field
from time import perf_counter

import jax

# Second-order derivatives and long unstable rollouts need double precision.
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class QuadraticCost:
    Q: np.ndarray = field(default_factory=lambda: np.diag([1., 1., .1, .1]))
    QN: np.ndarray = field(default_factory=lambda: np.diag([1000., 1000., 100., 100.]))
    r: float = 0.01
    goal: np.ndarray = field(default_factory=lambda: np.array([np.pi, 0., 0., 0.]))

    def __post_init__(self):
        for name, positive in (("Q", False), ("QN", True)):
            a = np.array(getattr(self, name), dtype=float, copy=True)
            if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a, a.T):
                raise ValueError(f"{name} must be a finite symmetric 4 by 4 matrix")
            eig = np.linalg.eigvalsh(a)
            if (eig.min() <= 0 if positive else eig.min() < -1e-12):
                raise ValueError(f"{name} has invalid eigenvalues")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        goal = np.array(self.goal, dtype=float, copy=True)
        if goal.shape != (4,) or not np.isfinite(goal).all():
            raise ValueError("goal must be a finite state of shape (4,)")
        goal.setflags(write=False)
        object.__setattr__(self, "goal", goal)
        if not np.isfinite(self.r) or self.r <= 0:
            raise ValueError("r must be positive and finite")

    def value(self, states, controls, dt):
        e = np.asarray(states) - self.goal
        u = np.asarray(controls)
        return float(.5 * dt * (np.einsum("ni,ij,nj->", e[:-1], self.Q, e[:-1])
                                + self.r * (u @ u)) + .5 * e[-1] @ self.QN @ e[-1])


@dataclass(frozen=True)
class SolverOptions:
    dt: float = 0.02
    horizon: int = 300
    max_iterations: int = 1500
    cost_tolerance: float = 1e-8
    control_tolerance: float = 1e-5
    initial_regularization: float = 1e-6
    max_regularization: float = 1e12
    alphas: tuple = (1., .5, .25, .125, .0625, .03125, .015625, .0078125)

    def __post_init__(self):
        for name in ("horizon", "max_iterations"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("dt", "cost_tolerance", "control_tolerance", "initial_regularization", "max_regularization"):
            v = getattr(self, name)
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.max_regularization < self.initial_regularization:
            raise ValueError("max_regularization must exceed initial_regularization")
        if not self.alphas or any(not np.isfinite(a) or not 0 < a <= 1 for a in self.alphas):
            raise ValueError("line-search alphas must lie in (0, 1]")


@dataclass
class OptimizationResult:
    method: str
    states: np.ndarray                  # (N+1, 4)
    controls: np.ndarray                # (N,), shoulder torque only
    gains: np.ndarray                   # (N, 4), positive-sign K
    feedforward: np.ndarray             # (N,), positive-sign k
    cost_history: np.ndarray            # initial cost plus accepted costs
    iteration_log: list
    iterations: int
    converged: bool
    status: str
    setup_seconds: float                # first-use compilation and initial rollout
    solve_seconds: float                # warmed optimization, including final gains
    dt: float
    cost: QuadraticCost

    @property
    def objective(self):
        return float(self.cost_history[-1])

    @property
    def duration(self):
        return len(self.controls) * self.dt


class TrajectoryOptimizer:
    """Unconstrained scalar-input optimizer; no hidden torque clipping.

    Example: result = ILQRController(model).solve(np.zeros(4)).
    Numerical convergence is separate from physical swing-up success; see metrics.
    """

    def __init__(self, model, cost=None, options=None, method="ilqr"):
        if method.lower() not in ("ilqr", "ddp"):
            raise ValueError("method must be 'ilqr' or 'ddp'")
        self.model = model
        self.cost = QuadraticCost() if cost is None else cost
        self.options = SolverOptions() if options is None else options
        self.method = method.lower()
        self._build_functions()

    def _build_functions(self):
        c, o = self.cost, self.options

        def step_z(z):
            return self.model.discrete_dynamics(z[:4], z[4], o.dt)

        jac = jax.jacfwd(step_z)
        self._jacobians = jax.jit(jax.vmap(jac))
        self._hessians = jax.jit(jax.vmap(jax.jacfwd(jac)))

        def forward(x0, xs, us, k, K, alpha):
            def body(x, data):
                xbar, ubar, ki, Ki = data
                u = ubar - alpha * ki - Ki @ (x - xbar)
                xn = self.model.discrete_dynamics(x, u, o.dt)
                return xn, (xn, u)
            _, (tail, unew) = jax.lax.scan(body, x0, (xs[:-1], us, k, K))
            return jnp.concatenate((x0[None], tail)), unew

        self._forward = jax.jit(forward)
        Q, QN, goal = jnp.asarray(c.Q), jnp.asarray(c.QN), jnp.asarray(c.goal)

        def backward(xs, us, jacobians, hessians, regularization):
            def body(carry, data):
                vx, vxx, valid = carry
                x, u, fz, fzz = data
                # z = [x, u]. H is the local action-value function.
                hz = jnp.concatenate((o.dt * Q @ (x - goal), (o.dt * c.r * u)[None]))
                hz = hz + fz.T @ vx
                hzz = jnp.zeros((5, 5)).at[:4, :4].set(o.dt * Q).at[4, 4].set(o.dt * c.r)
                hzz = hzz + fz.T @ vxx @ fz
                if self.method == "ddp":
                    # Includes F_xx, F_ux and F_uu of the DISCRETE RK4 map.
                    hzz = hzz + jnp.einsum("i,ijk->jk", vx, fzz)
                hzz = (hzz + hzz.T) / 2
                hxx, hux, huu = hzz[:4, :4], hzz[4, :4], hzz[4, 4]
                hreg = huu + regularization
                valid = valid & jnp.isfinite(hreg) & (hreg > 1e-12)
                denom = jnp.maximum(hreg, 1e-12)
                k, K = hz[4] / denom, hux / denom
                # Substitute du = -k - K dx into the unregularized quadratic.
                vx = hz[:4] - K * hz[4] - hux * k + K * huu * k
                vxx = hxx - jnp.outer(K, hux) - jnp.outer(hux, K) + huu * jnp.outer(K, K)
                vxx = (vxx + vxx.T) / 2
                valid = valid & jnp.isfinite(vx).all() & jnp.isfinite(vxx).all()
                return (vx, vxx, valid), (k, K, hz[4] * k, .5 * huu * k * k)

            terminal = QN @ (xs[-1] - goal)
            (_, _, valid), (k, K, linear, quadratic) = jax.lax.scan(
                body, (terminal, QN, jnp.array(True)),
                (xs[:-1], us, jacobians, hessians), reverse=True)
            return k, K, valid, jnp.sum(linear), jnp.sum(quadratic)

        self._backward = jax.jit(backward)

    def derivatives(self, states, controls):
        """Return F_z (N,4,5) and F_zz (N,4,5,5); zero F_zz for iLQR."""
        z = jnp.asarray(np.column_stack((states[:-1], controls)))
        first = self._jacobians(z)
        second = self._hessians(z) if self.method == "ddp" else jnp.zeros((len(controls), 4, 5, 5))
        return first, second

    def solve(self, x0, u_init=None):
        o = self.options
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (4,) or not np.isfinite(x0).all():
            raise ValueError("x0 must have shape (4,) and finite entries")
        us = np.zeros(o.horizon) if u_init is None else np.array(u_init, dtype=float, copy=True)
        if us.shape != (o.horizon,) or not np.isfinite(us).all():
            raise ValueError(f"u_init must have shape ({o.horizon},) and finite entries")
        start = perf_counter()
        zero_x, zero_k, zero_K = np.zeros((o.horizon + 1, 4)), np.zeros(o.horizon), np.zeros((o.horizon, 4))
        xs, us = self._forward(x0, zero_x, us, zero_k, zero_K, 0.)
        xs, us = np.asarray(xs), np.asarray(us)
        if not np.isfinite(xs).all():
            raise ValueError("Initial control sequence produces a nonfinite rollout; use a smaller seed or time step")
        value = self.cost.value(xs, us, o.dt)
        derivatives = self.derivatives(xs, us)
        # Compile all numerical kernels before the timed optimization comparison.
        self._backward(xs, us, *derivatives, o.initial_regularization)[0].block_until_ready()
        setup = perf_counter() - start
        start = perf_counter()
        regularization = o.initial_regularization
        costs, log = [value], []
        converged, status = False, "maximum iterations reached"
        for iteration in range(1, o.max_iterations + 1):
            k, K, valid, linear, quadratic = self._backward(xs, us, *derivatives, regularization)
            k, K = np.asarray(k), np.asarray(K)
            valid = bool(valid) and np.isfinite(k).all() and np.isfinite(K).all()
            correction = float(np.max(np.abs(k) / (1 + np.abs(us)))) if valid else float("inf")
            row = dict(iteration=iteration, cost=value, regularization=regularization,
                       alpha=0., correction=correction, reduction=0., accepted=False)
            log.append(row)
            if valid and correction <= o.control_tolerance and regularization <= o.initial_regularization:
                converged, status = True, "control correction tolerance"
                break
            accepted = False
            if valid:
                for alpha in o.alphas:
                    candidate_x, candidate_u = self._forward(x0, xs, us, k, K, alpha)
                    candidate_x, candidate_u = np.asarray(candidate_x), np.asarray(candidate_u)
                    if not np.isfinite(candidate_x).all() or not np.isfinite(candidate_u).all():
                        continue
                    new_value = self.cost.value(candidate_x, candidate_u, o.dt)
                    predicted = alpha * (float(linear) - alpha * float(quadratic))
                    if np.isfinite(new_value) and predicted > 0 and value - new_value > 1e-4 * predicted:
                        reduction = value - new_value
                        xs, us, value = candidate_x, candidate_u, new_value
                        costs.append(value)
                        row.update(cost=value, alpha=alpha, reduction=reduction, accepted=True)
                        regularization = max(1e-9, regularization / 5)
                        derivatives = self.derivatives(xs, us)
                        accepted = True
                        if (reduction <= o.cost_tolerance * max(1., abs(costs[-2]))
                                and correction <= o.control_tolerance
                                and row["regularization"] <= o.initial_regularization):
                            converged, status = True, "objective reduction tolerance"
                        break
            if converged:
                break
            if not accepted:
                regularization *= 10
                if regularization > o.max_regularization:
                    status = "regularization limit reached"
                    break

        # Critical: return gains about the FINAL accepted nominal trajectory.
        regularization = o.initial_regularization
        while True:
            k, K, valid, _, _ = self._backward(xs, us, *derivatives, regularization)
            if bool(valid) and np.isfinite(np.asarray(K)).all() and np.isfinite(np.asarray(k)).all():
                break
            regularization *= 10
            if regularization > o.max_regularization:
                raise RuntimeError("Unable to construct finite feedback gains about final trajectory")
        return OptimizationResult(self.method, xs.copy(), us.copy(), np.asarray(K).copy(),
                                  np.asarray(k).copy(), np.array(costs), log, len(log),
                                  converged, status, setup, perf_counter() - start, o.dt, self.cost)


class ILQRController(TrajectoryOptimizer):
    def __init__(self, model, cost=None, options=None):
        super().__init__(model, cost, options, method="ilqr")


class DDPController(TrajectoryOptimizer):
    def __init__(self, model, cost=None, options=None):
        super().__init__(model, cost, options, method="ddp")
