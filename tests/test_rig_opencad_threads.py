import math
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_threads import external_thread
from model3d_topology import topology_report


class ThreadTests(unittest.TestCase):
    def test_m12_partial_turn_and_topology(self):
        pitch, length, n = 1.75, 4.1, 32
        mesh = external_thread(12, pitch, length, resolution=n)
        p, t = mesh.positions, mesh.triangles
        report = topology_report(mesh)
        for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                    'degenerate_faces', 'isolated_vertices', 'duplicate_positions'):
            self.assertFalse(report[key], key)
        self.assertEqual(len(report['face_components']), 1)
        edges = Counter((int(a), int(b)) for face in t
                        for a, b in zip(face, np.roll(face, -1)))
        self.assertTrue(all(count == 1 and edges[b, a] == 1
                            for (a, b), count in edges.items()))
        volume = np.einsum('ij,ij->i', p[t[:, 0]],
                           np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6
        self.assertGreater(volume, 0)
        self.assertAlmostEqual(p[:, 1].min(), 0)
        self.assertAlmostEqual(p[:, 1].max(), length / 1000)
        self.assertAlmostEqual(np.linalg.norm(p[:, [0, 2]], axis=1).max(), .006)
        # At angle zero the crest repeats exactly one pitch later.
        self.assertAlmostEqual(p[0, 0], .006)
        self.assertAlmostEqual(p[n * n, 0], .006)
        self.assertAlmostEqual(p[n * n, 1] - p[0, 1], pitch / 1000)
        # A quarter turn about +Y advances the crest by a quarter pitch.
        self.assertAlmostEqual(p[(n // 4) * n + n // 4, 1], pitch / 4000)
        self.assertAlmostEqual(np.hypot(*p[(n // 4) * n + n // 4, [0, 2]]), .006)
        # Quarter-pitch offset at angle zero is on the 60-degree flank.
        expected = (6 - math.sqrt(3) * (pitch / 4 - pitch / 16)) / 1000
        self.assertAlmostEqual(p[(n // 4) * n, 0], expected)

    def test_validation_and_preflight(self):
        for args in [(12, 0, 3), (12, -1, 3), (1, 2, 3),
                     (12, float('nan'), 3), (12, 1, float('inf')),
                     (True, 1, 3), (12, 1, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                external_thread(*args)
        for opts in ({'resolution': 7}, {'resolution': True},
                     {'resolution': 32.0}, {'max_triangles': 0},
                     {'max_triangles': True}, {'max_triangles': 100}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                external_thread(12, 1.75, 4.1, **opts)
        with self.assertRaises(ValueError):
            external_thread(12, 1e-300, 1e300)
        with patch('opencad_threads.np.empty', side_effect=AssertionError('allocated')):
            with self.assertRaises(ValueError):
                external_thread(12, 1, 1000, max_triangles=1000)

    def test_triangle_budget_exact_boundary(self):
        mesh = external_thread(12, 1.75, 1, resolution=16)
        count = len(mesh.triangles)
        self.assertEqual(len(external_thread(12, 1.75, 1, resolution=16,
                                             max_triangles=count).triangles), count)
        with self.assertRaises(ValueError):
            external_thread(12, 1.75, 1, resolution=16, max_triangles=count - 1)

    def test_integral_turn_count_rounding(self):
        for opts in ({}, {'max_triangles': 6208}):
            with self.subTest(opts=opts):
                mesh = external_thread(4, 0.7, 2.1, **opts)
                self.assertEqual(len(mesh.triangles), 6208)
                self.assertEqual(mesh.positions[:, 1].max(), 2.1 / 1000)
        with self.assertRaises(ValueError):
            external_thread(4, 0.7, 2.1, max_triangles=6207)

    def test_zero_radius_root_rejected_before_allocation(self):
        with patch('opencad_threads.np.empty', side_effect=AssertionError('allocated')):
            with self.assertRaises(ValueError):
                external_thread(1.6237976320958225, 1.5, 1.5)


if __name__ == '__main__':
    unittest.main()
