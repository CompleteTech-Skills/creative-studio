import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_fasteners import plain_washer
from opencad_manifold import solid_measure_report


class WasherTests(unittest.TestCase):
    def test_dimensions_topology_and_volume(self):
        # ISO 7089 nominal d1, d2, h in mm; independent of the implementation.
        dimensions = {'M3': (3.2, 7, 0.5), 'M4': (4.3, 9, 0.8),
                      'M6': (6.4, 12, 1.6), 'M8': (8.4, 16, 1.6)}
        for size, (bore, outer, thickness) in dimensions.items():
            for n in (8, 31, 64):
                with self.subTest(size=size, resolution=n):
                    mesh = plain_washer(size, resolution=n)
                    p, triangles = mesh.positions, mesh.triangles
                    radii = np.hypot(p[:, 0], p[:, 2])
                    self.assertEqual(len(p), 4 * n)
                    self.assertEqual(len(triangles), 8 * n)
                    np.testing.assert_allclose(sorted(set(np.round(radii, 12))),
                                               [bore / 2000, outer / 2000], atol=1e-12)
                    self.assertAlmostEqual(p[:, 1].min(), 0)
                    self.assertAlmostEqual(p[:, 1].max(), thickness / 1000)
                    report = solid_measure_report(mesh)
                    topology = report['topology']
                    for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                                'degenerate_faces', 'isolated_vertices', 'duplicate_positions'):
                        self.assertFalse(topology[key], key)
                    self.assertFalse(report['nonmanifold_vertices'])
                    self.assertEqual(len(report['components']), 1)
                    self.assertEqual(report['components'][0]['euler_characteristic'], 0)
                    expected = n / 2 * math.sin(2 * math.pi / n) * (
                        (outer / 2000)**2 - (bore / 2000)**2) * thickness / 1000
                    self.assertAlmostEqual(report['signed_volume_m3'] / expected, 1, places=12)
                    # Each surface points outward, including the inward-facing bore.
                    points = p[triangles]
                    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
                    centers = points.mean(axis=1)
                    radial_dot = normals[:, 0] * centers[:, 0] + normals[:, 2] * centers[:, 2]
                    top = np.all(points[:, :, 1] == thickness / 1000, axis=1)
                    bottom = np.all(points[:, :, 1] == 0, axis=1)
                    walls = ~(top | bottom)
                    self.assertTrue(np.all(normals[top, 1] > 0))
                    self.assertTrue(np.all(normals[bottom, 1] < 0))
                    self.assertEqual(np.count_nonzero(radial_dot[walls] > 0), 2 * n)
                    self.assertEqual(np.count_nonzero(radial_dot[walls] < 0), 2 * n)

    def test_invalid_inputs(self):
        for size in ('M2', 'M5', 'm3', '', 3, True, None, []):
            with self.subTest(size=size), self.assertRaises(ValueError):
                plain_washer(size)
        for n in (0, 2, 7, 513, 1000000, True, 8.0, None):
            with self.subTest(resolution=n), self.assertRaises(ValueError):
                plain_washer('M3', resolution=n)
        for n in (8, 512):
            self.assertEqual(len(plain_washer('M3', resolution=n).triangles), 8 * n)


if __name__ == '__main__':
    unittest.main()
