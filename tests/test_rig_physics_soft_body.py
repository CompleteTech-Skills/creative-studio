"""Numerical checks for the bounded local soft body lattice solver."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_soft_body import simulate_soft_body


class SoftBodyTests(unittest.TestCase):
    def solve(self, **overrides):
        options = dict(
            lattice=(3, 3, 3), spacing_m=.1, vertex_mass_kg=.05,
            stiffness_n_per_m=180., damping_kg_per_s=1.5,
            gravity_m_per_s2=(0., -9.81, 0.), initial_position_m=(0., .65, 0.),
            floor_height_m=0., fixed_step_s=.002, duration_s=1.2,
            sample_interval_s=.02,
        )
        return simulate_soft_body(**(options | overrides))

    def test_returns_sampled_state_surface_and_contact_statistics(self):
        result = self.solve()
        self.assertEqual(result.positions.ndim, 3)
        self.assertEqual(result.positions.shape[1:], (27, 3))
        self.assertEqual(result.times.shape, (result.positions.shape[0],))
        self.assertTrue(np.all(np.isfinite(result.positions)))
        self.assertEqual(result.surface_faces.ndim, 2)
        self.assertEqual(result.surface_faces.shape[1], 3)
        self.assertEqual(len(result.surface_faces), 48)
        self.assertEqual(result.surface_faces.min(), 0)
        self.assertLess(result.surface_faces.max(), 27)
        self.assertGreater(result.statistics['max_compression_m'], 0.)
        self.assertGreater(result.statistics['contact_samples'], 0)
        self.assertLessEqual(result.statistics['max_floor_penetration_m'], 1e-9)

    def test_free_fall_matches_gravity_before_contact(self):
        result = self.solve(lattice=(2, 2, 2), initial_position_m=(0., 2., 0.),
                            duration_s=.2, sample_interval_s=.02,
                            stiffness_n_per_m=100., damping_kg_per_s=0.)
        # Compare the lattice centroid so internal spring forces cancel.
        centroid = result.positions.mean(axis=1)
        displacement = centroid[-1, 1] - centroid[0, 1]
        self.assertAlmostEqual(displacement, -.5 * 9.81 * .2**2, delta=.004)
        self.assertAlmostEqual(centroid[-1, 0], centroid[0, 0], delta=1e-10)
        self.assertAlmostEqual(centroid[-1, 2], centroid[0, 2], delta=1e-10)

    def test_impact_compresses_then_settles(self):
        result = self.solve(duration_s=2.0)
        self.assertGreater(result.statistics['max_compression_m'], 0.005)
        self.assertLess(result.statistics['late_vertical_speed_m_per_s'], .15)
        self.assertLessEqual(result.statistics['max_floor_penetration_m'], 1e-9)

    def test_pinned_vertices_do_not_drift(self):
        pinned = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1))
        result = self.solve(lattice=(2, 2, 2), pinned_vertices=pinned,
                            initial_position_m=(0., .4, 0.), duration_s=.8)
        np.testing.assert_array_equal(result.positions[:, :4],
                                      np.broadcast_to(result.positions[0, :4], result.positions[:, :4].shape))
        self.assertGreater(result.statistics['max_deformation_m'], 0.)

    def test_stiffness_and_damping_change_measured_response(self):
        soft = self.solve(stiffness_n_per_m=80., damping_kg_per_s=.2)
        stiff = self.solve(stiffness_n_per_m=500., damping_kg_per_s=.2)
        damped = self.solve(stiffness_n_per_m=80., damping_kg_per_s=8.)
        self.assertNotAlmostEqual(soft.statistics['max_compression_m'],
                                  stiff.statistics['max_compression_m'], delta=1e-4)
        self.assertNotAlmostEqual(soft.statistics['settling_time_s'],
                                  damped.statistics['settling_time_s'], delta=1e-3)

    def test_oversized_or_unstable_requests_are_rejected_before_solving(self):
        with self.assertRaises(ValueError):
            self.solve(lattice=(100, 100, 100))
        with self.assertRaises(ValueError):
            self.solve(duration_s=1e9)
        with self.assertRaises(ValueError):
            self.solve(fixed_step_s=.1, stiffness_n_per_m=1e9)
        with self.assertRaises(ValueError):
            self.solve(vertex_mass_kg=0.)

    def test_nonfinite_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.solve(damping_kg_per_s=float('nan'))
        with self.assertRaises(ValueError):
            self.solve(gravity_m_per_s2=(0., float('inf'), 0.))


if __name__ == '__main__':
    unittest.main()
