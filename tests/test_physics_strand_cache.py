"""Portable ribbon construction and cache provenance for spring chains."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_strand_cache import build_strand_cache, decode_strand_cache


class PhysicsStrandCacheTests(unittest.TestCase):
    def setUp(self):
        self.rest = [(0., -1., 0.), (0., -1., 0.), (0., -1., 0.)]
        self.options = dict(fps=30, substeps=4, stiffness=35., drag=1.5,
                            damping=3., max_angle_rad=.9, gravity=(0., 0., 0.),
                            half_width=.08, time_codes_per_second=30)

    def build(self, roots, **options):
        return build_strand_cache(roots, self.rest, **(self.options | options))

    @staticmethod
    def centerline(points):
        points = np.asarray(points, dtype=float)
        return (points[::2] + points[1::2]) * .5

    def test_turning_root_builds_stable_continuous_ribbon_and_roundtrips(self):
        roots = [(0., 0., 0.)] * 8 + [(0.7, 0., 0.)] * 8 + [(.7, 0., .5)] * 8
        result = self.build(roots)
        triangles, samples = decode_strand_cache(result)
        self.assertEqual(triangles, result['triangles'])
        self.assertEqual(len(samples), len(roots))
        self.assertEqual(len({len(points) for _, points in samples}), 1)
        self.assertEqual(len(triangles), 2 * (len(self.rest) + 1 - 1))
        self.assertEqual(result, self.build(roots))
        # Vertices are paired left/right at every solver joint, so their
        # midpoints must reproduce the solver output within point3f precision.
        decoded_centers = []
        orientations = []
        for index, (_, points) in enumerate(samples):
            center = self.centerline(points)
            decoded_centers.append(center)
            vertices = np.asarray(points, dtype=float)
            orientations.append(vertices[1::2] - vertices[::2])
            np.testing.assert_allclose(center[0], roots[index], atol=1e-6, rtol=0.)
            self.assertTrue(np.isfinite(center).all())
        original_centers = np.asarray(result['centerlines'], dtype=np.float64)
        self.assertEqual(original_centers.shape, np.asarray(decoded_centers).shape)
        decoded_centers = np.asarray(decoded_centers)
        packed_vertices = np.asarray([points for _, points in samples], dtype=np.float32)
        vertex_pairs = packed_vertices.reshape(len(samples), len(self.rest) + 1, 2, 3)
        scale = np.maximum(np.abs(original_centers), np.max(np.abs(vertex_pairs), axis=2))
        representation_bound = 2 * np.spacing(scale.astype(np.float32)).astype(np.float64)
        np.testing.assert_array_less(np.abs(decoded_centers - original_centers),
                                     representation_bound + np.finfo(np.float32).tiny)
        # Across adjacent joints and frames, corresponding ribbon sides must
        # keep their orientation instead of swapping after a direction change.
        for frame in range(len(orientations)):
            for joint in range(1, len(self.rest) + 1):
                self.assertGreater(np.dot(orientations[frame][joint - 1],
                                          orientations[frame][joint]), 0.)
        for frame in range(1, len(orientations)):
            dots = np.sum(orientations[frame - 1] * orientations[frame], axis=1)
            self.assertTrue(np.all(dots >= -1e-10))
        self.assertIn('sample_rate', result['metadata'])
        self.assertEqual(result['metadata']['sample_rate'], 30)
        self.assertEqual(result['metadata']['source'], 'physics_spring_chain.solve_chain')
        solver_inputs = {key: self.options[key] for key in
                         ('fps', 'substeps', 'stiffness', 'drag', 'damping',
                          'max_angle_rad', 'gravity')}
        self.assertEqual(result['metadata']['solver'], solver_inputs)
        self.assertEqual(result['metadata']['solver_inputs']['half_width'], .08)
        np.testing.assert_array_equal(result['metadata']['solver_inputs']['root_positions'], roots)

    def test_moving_attachment_has_measurable_tip_lag_and_settles(self):
        roots = [(0., 0., 0.)] * 12 + [(1., 0., 0.)] * 2 + [(1., 0., 0.)] * 70
        result = self.build(roots)
        _, samples = decode_strand_cache(result)
        tips = np.array([self.centerline(points)[-1] for _, points in samples])
        self.assertLess(tips[13, 0], roots[13][0] - .05)
        self.assertGreater(tips[13, 0], tips[12, 0])
        self.assertLess(np.linalg.norm(tips[-1] - np.array([1., -3., 0.])),
                        np.linalg.norm(tips[14] - np.array([1., -3., 0.])))

    def test_stationary_root_keeps_world_space_rest_segments(self):
        roots = [(3., 2., -1.)] * 10
        result = self.build(roots, stiffness=0., drag=0., damping=0.)
        _, samples = decode_strand_cache(result)
        expected = np.array([[3., 2., -1.], [3., 1., -1.],
                             [3., 0., -1.], [3., -1., -1.]])
        for _, points in samples:
            np.testing.assert_allclose(self.centerline(points), expected, atol=1e-6, rtol=0.)

    def test_invalid_work_sizes_and_ribbon_width_rejected(self):
        with self.assertRaises(ValueError):
            self.build([(0., 0., 0.)] * 10001)
        with self.assertRaises(ValueError):
            build_strand_cache([(0., 0., 0.)] * 300,
                               [(0., -1., 0.)] * 64,
                               **(self.options | dict(substeps=128)))
        for width in (0., -1., float('nan'), float('inf')):
            with self.subTest(width=width), self.assertRaises(ValueError):
                self.build([(0., 0., 0.)], half_width=width)


if __name__ == '__main__':
    unittest.main()
