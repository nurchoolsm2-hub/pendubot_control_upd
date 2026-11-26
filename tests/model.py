import unittest
import numpy as np
from src.model import PendubotModel


class TestPendubotModel(unittest.TestCase):
    def test_project_parameters(self):
        # Given project parameters
        model = PendubotModel(m1=1.0, m2=1.0, l1=1.0, l2=1.0, g=9.81) 

        # Project-specific inertia
        self.assertAlmostEqual(model.inertia1, 1 / 12)
        self.assertAlmostEqual(model.inertia2, 1 / 12)

        # Case
        q = np.array([np.pi / 6, np.pi / 3])
        dq = np.array([1.0, 2.0])
        u = 2.0
        # --
        expected_M = np.array([[13 / 6, 7 / 12], [7 / 12, 1 / 3]])
        expected_c = np.array([-2 * np.sqrt(3), np.sqrt(3) / 4])
        expected_G = np.array([12.2625, 4.905])

        M, c, G = model.equations_of_motion(q, dq)
        np.testing.assert_allclose(M, expected_M, rtol=1e-6)
        np.testing.assert_allclose(c, expected_c, rtol=1e-6)
        np.testing.assert_allclose(G, expected_G, rtol=1e-6)

        expected_ddq = np.linalg.solve(expected_M, [u, 0.0] - expected_c - expected_G)
        np.testing.assert_allclose(
            model.dynamics(np.concatenate((q, dq)), u),
            np.concatenate((dq, expected_ddq)),
            rtol=1e-6,
        )
