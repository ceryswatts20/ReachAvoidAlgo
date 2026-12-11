import unittest

import matplotlib.pyplot as plt
import numpy as np

from reach_avoid.acceleration_boundaries import ReachAvoidAccelerationBoundaries
from reach_avoid.manipulator_dynamics import ManipulatorDynamics
from reach_avoid.reach_avoid_set import ReachAvoidSet
from reach_avoid.simulator import Simulator


class ReachAvoidAccelerationBoundariesTests(unittest.TestCase):
    def setUp(self):
        self.q_s = lambda s: np.array([0.2 * s, 0.4 * s])
        dynamics = ManipulatorDynamics(
            np.array([1.0, 1.0]),
            np.array([1.0, 1.0]),
            self.q_s,
            "linear",
            "2rev_no_g",
        )
        self.simulator = Simulator(
            np.array([-20.0, -20.0]),
            np.array([20.0, 20.0]),
            dynamics,
        )
        self.reach_avoid_set = ReachAvoidSet.__new__(ReachAvoidSet)
        self.reach_avoid_set.ras = {
            "Z_u": {(s, 2.0) for s in np.linspace(0.0, 1.0, 201)},
            "Z_l": {(s, 0.0) for s in np.linspace(0.0, 1.0, 201)},
        }
        self.reach_avoid_set.simulator = self.simulator
        self.reach_avoid_set.lipschitz_const = 0.4
        self.boundaries = ReachAvoidAccelerationBoundaries(self.reach_avoid_set)

    def test_requires_a_computed_reach_avoid_set(self):
        uncomputed = ReachAvoidSet.__new__(ReachAvoidSet)
        uncomputed.ras = None
        with self.assertRaisesRegex(RuntimeError, r"compute\(\)"):
            ReachAvoidAccelerationBoundaries(uncomputed)

    def test_legacy_lower_fit_is_above_its_samples(self):
        samples = {(0.0, 1.0), (0.5, 1.5), (1.0, 1.0)}
        boundary, _ = self.simulator.create_boundary_function(
            samples,
            is_upper=False,
            lipschitz_const=0.2,
        )
        for s, w in samples:
            self.assertGreaterEqual(boundary(s), w)

    def test_velocity_squared_boundaries_and_derivative_half_lines(self):
        self.assertEqual(len(self.boundaries.w_ras["H"]), 201)
        self.assertEqual(len(self.boundaries.w_ras["L"]), 201)
        self.assertLessEqual(self.boundaries.H(0.5), 4.0)
        self.assertGreaterEqual(self.boundaries.L(0.5), 0.0)
        self.assertAlmostEqual(self.boundaries.G_l(0.5)[0], 0.0, places=5)
        self.assertAlmostEqual(self.boundaries.G_h(0.5)[1], 0.0, places=5)
        for s in np.linspace(0.0, 1.0, 1001):
            self.assertLessEqual(self.boundaries.H(s), 4.0 + 1e-8)
            self.assertGreaterEqual(self.boundaries.L(s), -1e-8)

    def test_acceleration_intersections_and_k_interpolation(self):
        s = 0.5
        j_l = self.boundaries.J_l(s)
        j_h = self.boundaries.J_h(s)
        self.assertIsNotNone(j_l)
        self.assertIsNotNone(j_h)
        self.assertLess(j_h[1], j_l[0])
        self.assertTrue(
            np.allclose(
                self.boundaries.A(s, 1.0),
                self.simulator.get_accel_bounds(s, 1.0),
            )
        )
        lower_w = self.boundaries.L(s)
        upper_w = self.boundaries.H(s)
        self.assertLess(lower_w, upper_w)
        self.assertTrue(np.allclose(self.boundaries.K(s, lower_w), j_l))
        self.assertTrue(np.allclose(self.boundaries.K(s, upper_w), j_h))
        expected_midpoint = tuple((low + high) / 2 for low, high in zip(j_l, j_h))
        midpoint_interval = self.boundaries.K(s, (lower_w + upper_w) / 2)
        self.assertTrue(np.allclose(midpoint_interval, expected_midpoint))
        self.assertLessEqual(midpoint_interval[0], midpoint_interval[1])

    def test_plot_shows_squared_velocity_and_acceleration_coordinates(self):
        fig, (w_axis, accel_axis) = self.boundaries.plot(show=False)
        try:
            self.assertEqual(w_axis.get_xlabel(), "$s$")
            self.assertEqual(w_axis.get_ylabel(), "$w = \\dot{s}^2$")
            self.assertTrue(
                np.allclose(
                    w_axis.lines[0].get_ydata(),
                    [self.boundaries.H(s) for s in w_axis.lines[0].get_xdata()],
                )
            )
            self.assertEqual(accel_axis.get_ylabel(), "$\\ddot{s}$")
            legend_labels = [text.get_text() for text in accel_axis.get_legend().get_texts()]
            self.assertIn("$J_l \\cap J_h$ (shared values)", legend_labels)
            self.assertIn("$A(s,L(s))$ lower", legend_labels)
            self.assertIn("$A(s,H(s))$ upper", legend_labels)
            self.assertIn("$G_l(s)$: above boundary", legend_labels)
            self.assertIn("$G_h(s)$: below boundary", legend_labels)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
