from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np

@dataclass(frozen=True)
class PendubotModel:

    # Default parameters
    m1: float = 1.0     # Masses (kg)
    m2: float = 1.0
    l1: float = 1.0     # Lengths (m)
    l2: float = 1.0
    g: float = 9.81     # Gravitational acceleration (m/s²)

    # centroids
    @property
    def r1(self): return self.l1 / 2.0
    @property
    def r2(self): return self.l2 / 2.0
    @property
    def inertia1(self): return self.m1 * self.l1**2 / 12.0
    @property
    def inertia2(self): return self.m2 * self.l2**2 / 12.0

    def helper_terms(self):
        a = self.inertia1 + self.m1 * self.r1**2 + self.m2 * self.l1**2
        b = self.m2 * self.l1 * self.r2
        d = self.inertia2 + self.m2 * self.r2**2
        return a, b, d

    def discrete_dynamics(self, x, u, dt=0.02):
        """Differentiable RK4 map with *one constant shoulder torque* per step."""
        x, u = jnp.asarray(x), jnp.asarray(u)
        k1 = self.dynamics(x, u)
        k2 = self.dynamics(x + dt * k1 / 2, u)
        k3 = self.dynamics(x + dt * k2 / 2, u)
        k4 = self.dynamics(x + dt * k3, u)
        return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    def energy(self, x):
        """Mechanical energy in joules, with the pivot as potential datum."""
        x = jnp.asarray(x)
        q, dq = x[:2], x[2:]
        M, _, _ = self.equations_of_motion(q, dq)
        potential = -(self.m1 * self.r1 + self.m2 * self.l1) * self.g * jnp.cos(q[0])
        potential -= self.m2 * self.g * self.r2 * jnp.cos(q[0] + q[1])
        return 0.5 * dq @ M @ dq + potential

    def equations_of_motion(self, q: jnp.ndarray | np.ndarray, dq: jnp.ndarray | np.ndarray):
        """Calculate M(q), c(q, dq), G(q)"""
        a, b, d = self.helper_terms()
        q1, q2 = q
        dq1, dq2 = dq

        M11 = a + d + 2 * b * jnp.cos(q2)
        M12 = d + b * jnp.cos(q2)
        M = jnp.array([[M11, M12], [M12, d]])

        c1 = -b * jnp.sin(q2) * (2 * dq1 * dq2 + dq2**2)
        c2 = b * jnp.sin(q2) * dq1**2
        c = jnp.array([c1, c2])

        g2 = self.m2 * self.g * self.r2 * jnp.sin(q1 + q2)
        g1 = (self.m1 * self.r1 + self.m2 * self.l1) * self.g * jnp.sin(q1) + g2
        G = jnp.array([g1, g2])
        return M, c, G


    def dynamics(self, x: jnp.ndarray | np.ndarray, u: float | jnp.ndarray | np.ndarray):
        """Return f(x, u) for x = [q1, q2, dq1, dq2] and joint 1 torque u."""
        x = jnp.asarray(x)
        u = jnp.asarray(u)
        assert x.shape == (4,), f"Expected x to be of shape (4,), got {x.shape}"
        if u.shape != ():
            raise ValueError(f"Expected scalar torque u, got shape {u.shape}")

        q, dq = x[:2], x[2:]

        M, c, G = self.equations_of_motion(q, dq)
        h1 = u - c[0] - G[0]
        h2 = -c[1] - G[1]

        m11, m12 = M[0]
        m22 = M[1, 1]

        a, b, d = self.helper_terms()
        delta = a * d - (b * jnp.cos(q[1]))**2
        return jnp.array([
            dq[0], 
            dq[1], 
            (m22 * h1 - m12 * h2) / delta, 
            (-m12 * h1 + m11 * h2) / delta
        ])
        
