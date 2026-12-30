"""Independent regression for UV density and island reporting."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from uv_diagnostics import inspect_uvs


class UVDensityAcceptanceTests(unittest.TestCase):
    def test_density_and_islands_for_disconnected_triangles(self):
        # Triangle A has 3D area 1/2 and UV area 1/2.
        # Triangle B has 3D area 1 and UV area 1/2.
        positions = np.array([
            [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
            [3., 0., 0.], [5., 0., 0.], [3., 1., 0.],
            [9., 9., 9.],  # deliberately unreferenced, outside-range UV
        ])
        uvs = np.array([
            [0., 0.], [1., 0.], [0., 1.],
            [1.2, 0.], [2.2, 0.], [1.2, 1.],
            [4., 4.],
        ])
        mesh = Mesh('density-islands', positions, np.array([[0, 1, 2], [3, 4, 5]]),
                    attributes={'TEXCOORD_0': uvs})

        report = inspect_uvs(mesh, (2048, 512))

        # Density = sqrt(UV area * texture pixel area / 3D area).
        # Pixel area is 2048*512 = 2**20, so the two densities are
        # independently 1024 and 1024/sqrt(2).
        low = 1024. / np.sqrt(2.)
        expected = sorted([low, 1024.])
        stats = report['texel_density_px_per_m']
        self.assertAlmostEqual(stats['min'], expected[0], places=12)
        self.assertAlmostEqual(stats['median'], (expected[0] + expected[1]) / 2, places=12)
        self.assertAlmostEqual(stats['max'], expected[1], places=12)
        # All three vertices on the second triangle are out of range; the
        # seventh, unreferenced vertex must not affect the six-vertex ratio.
        self.assertEqual(report['out_of_range_ratio'], 1 / 2)
        islands = sorted((island['bounds'], island['vertices']) for island in report['islands'])
        self.assertEqual(islands, [([[0., 0.], [1., 1.]], 3),
                                   ([[1.2, 0.], [2.2, 1.]], 3)])
        json.dumps(report, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
