"""Independent numerical and execution checks for both control algorithms."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.controllers import DDPController, ILQRController, QuadraticCost, SolverOptions
from src.evaluation import check_model
from src.metrics import SuccessCriteria, trajectory_metrics, upright_mask
from src.model import PendubotModel
from src.policy import LocalLQR, simulate_closed_loop


def test_equilibria_and_unforced_energy():
    result = check_model(seconds=.5)
    assert result["max_equilibrium_residual"] < 1e-12
    assert result["relative_energy_drift"] < 1e-8


def test_discrete_jax_derivatives_against_finite_differences():
    model = PendubotModel()
    step = lambda z: model.discrete_dynamics(z[:4], z[4], .02)
    z = np.array([.7, -.4, .3, -.2, 1.2])
    jac = jax.jacfwd(step)
    actual_jac, actual_hess = np.asarray(jac(z)), np.asarray(jax.jacfwd(jac)(z))
    eps, basis = 1e-5, np.eye(5)
    finite_jac = np.column_stack([(np.asarray(step(z + eps * d)) - np.asarray(step(z - eps * d))) / (2 * eps)
                                 for d in basis])
    finite_hess = np.stack([(np.asarray(jac(z + eps * d)) - np.asarray(jac(z - eps * d))) / (2 * eps)
                           for d in basis], axis=-1)
    np.testing.assert_allclose(actual_jac, finite_jac, atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(actual_hess, finite_hess, atol=1e-8, rtol=1e-6)
    # RK4 yields nonlinear control dependence even though continuous torque is affine.
    assert np.max(np.abs(actual_hess[:, 4, 4])) > 1e-10


class LinearModel:
    A = np.diag([.8, .85, .9, .95])
    B = np.array([1., .5, .25, .125])

    def discrete_dynamics(self, x, u, dt):
        return jnp.asarray(self.A) @ x + jnp.asarray(self.B) * u


@pytest.mark.parametrize("cls", [ILQRController, DDPController])
def test_reduces_to_exact_finite_horizon_lqr(cls):
    model = LinearModel()
    cost = QuadraticCost(Q=np.eye(4), QN=3 * np.eye(4), r=.5, goal=np.zeros(4))
    options = SolverOptions(dt=.1, horizon=8, max_iterations=30, control_tolerance=1e-9, cost_tolerance=1e-12)
    x0 = np.array([.3, -.4, .2, .1])
    result = cls(model, cost, options).solve(x0)
    P = cost.QN.copy()
    gains = []
    for _ in range(options.horizon):
        denom = options.dt * cost.r + model.B @ P @ model.B
        K = model.B @ P @ model.A / denom
        gains.append(K)
        P = options.dt * cost.Q + model.A.T @ P @ model.A - np.outer(K, K) * denom
    expected_u, x = [], x0.copy()
    for K in gains[::-1]:
        u = -K @ x
        expected_u.append(u)
        x = model.A @ x + model.B * u
    np.testing.assert_allclose(result.controls, expected_u, atol=2e-7)
    np.testing.assert_allclose(result.gains, gains[::-1], atol=2e-5)
    assert np.all(np.diff(result.cost_history) < 0)


def test_ddp_action_value_contains_all_dynamics_curvature():
    optimizer = DDPController(PendubotModel(), options=SolverOptions(horizon=1))
    x, u = np.array([.7, -.4, .3, -.2]), np.array([1.2])
    xn = np.asarray(optimizer.model.discrete_dynamics(x, u[0], optimizer.options.dt))
    xs = np.stack((x, xn))
    jac, hess = optimizer.derivatives(xs, u)
    k, K, valid, _, _ = optimizer._backward(xs, u, jac, hess, 1.)
    c, dt = optimizer.cost, optimizer.options.dt

    def action_value(z):
        e = z[:4] - jnp.asarray(c.goal)
        en = optimizer.model.discrete_dynamics(z[:4], z[4], dt) - jnp.asarray(c.goal)
        return .5 * dt * (e @ c.Q @ e + c.r * z[4] ** 2) + .5 * en @ c.QN @ en

    z = np.r_[x, u]
    hz, hzz = np.asarray(jax.grad(action_value)(z)), np.asarray(jax.hessian(action_value)(z))
    assert bool(valid)
    np.testing.assert_allclose(k[0], hz[4] / (hzz[4, 4] + 1.), atol=1e-10)
    np.testing.assert_allclose(K[0], hzz[4, :4] / (hzz[4, 4] + 1.), atol=1e-10)


@pytest.fixture(scope="module", params=[ILQRController, DDPController])
def swingup_plan(request):
    # Full-length nonlinear regression, not just a local stabilization example.
    return request.param(PendubotModel()).solve(np.zeros(4))


def test_swingup_and_final_gain_consistency(swingup_plan):
    result = swingup_plan
    assert result.objective < 25.
    assert upright_mask(result.states[-1])
    assert np.all(np.diff(result.cost_history) < 0)
    cls = ILQRController if result.method == "ilqr" else DDPController
    optimizer = cls(PendubotModel())
    derivatives = optimizer.derivatives(result.states, result.controls)
    _, final_K, valid, _, _ = optimizer._backward(result.states, result.controls, *derivatives, 1e-6)
    assert bool(valid)
    np.testing.assert_allclose(result.gains, final_K, atol=1e-8)


def test_zoh_replay_and_perturbed_five_second_hold(swingup_plan):
    result, model = swingup_plan, PendubotModel()
    # Verify map consistency locally. Long open-loop execution near an unstable
    # equilibrium can amplify compiler-context roundoff even in float64.
    step = jax.jit(jax.vmap(lambda x, u: model.discrete_dynamics(x, u, result.dt)))
    np.testing.assert_allclose(step(result.states[:-1], result.controls), result.states[1:], atol=1e-12)
    nominal = simulate_closed_loop(model, result, feedback=True, hold_seconds=0, substeps=1)
    np.testing.assert_allclose(nominal.states, result.states, atol=1e-9)
    disturbed = simulate_closed_loop(model, result, substeps=10,
                                     x0=np.array([.02, -.02, 0., 0.]),
                                     velocity_kick=np.array([.5, -.5]))
    assert disturbed.failure is None
    assert trajectory_metrics(disturbed.states, disturbed.controls, disturbed.dt, disturbed.planned_steps,
                              SuccessCriteria(stabilization_seconds=5.))["success"]


def test_success_requires_full_hold_and_both_links_upright():
    criteria = SuccessCriteria(stabilization_seconds=5.)
    x = np.tile([np.pi, 0., 0., 0.], (251, 1))
    assert trajectory_metrics(x, np.zeros(250), .02, planned_steps=0, criteria=criteria)["success"]
    assert not trajectory_metrics(x[:-1], np.zeros(249), .02, planned_steps=0, criteria=criteria)["success"]
    x[100, 1] = .1
    assert not trajectory_metrics(x, np.zeros(250), .02, planned_steps=0, criteria=criteria)["success"]
    assert upright_mask(np.array([-np.pi, 2 * np.pi, 0., 0.]))


def test_terminal_lqr_is_locally_stable():
    lqr = LocalLQR(PendubotModel())
    assert np.max(np.abs(lqr.eigenvalues)) < 1


@pytest.mark.parametrize("kwargs", [dict(dt=0), dict(horizon=0), dict(max_iterations=1.2), dict(alphas=())])
def test_reject_invalid_options(kwargs):
    with pytest.raises(ValueError):
        SolverOptions(**kwargs)
