"""Independent analytic regression for indexed tetrahedron solid measurements."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from opencad_manifold import solid_measure_report


class TetrahedronVolumeTests(unittest.TestCase):
    def setUp(self):
        # Axis-aligned unequal legs make base times perpendicular height independent
        # of the production signed-volume calculation.
        self.positions = np.array([[0., 0., 0.], [2., 0., 0.],
                                   [0., 3., 0.], [0., 0., 5.]])
        self.triangles = np.array([[0, 2, 1], [0, 1, 3],
                                   [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        self.expected = (2. * 3. / 2.) * 5. / 3.

    def mesh(self, positions=None, triangles=None):
        return Mesh('tetra', self.positions.copy() if positions is None else positions,
                    self.triangles.copy() if triangles is None else triangles)

    def test_closed_tetrahedron_measurement_is_independent_and_nonmutating(self):
        mesh = self.mesh()
        positions_before = mesh.positions.copy()
        triangles_before = mesh.triangles.copy()
        report = solid_measure_report(mesh)
        self.assertEqual((report['components'][0]['vertices'], report['components'][0]['edges'],
                          report['components'][0]['faces'],
                          report['components'][0]['euler_characteristic']), (4, 6, 4, 2))
        self.assertEqual(report['signed_volume_m3'], self.expected)
        np.testing.assert_array_equal(mesh.positions, positions_before)
        np.testing.assert_array_equal(mesh.triangles, triangles_before)

        reversed_report = solid_measure_report(self.mesh(triangles=self.triangles[:, ::-1].copy()))
        self.assertEqual(reversed_report['signed_volume_m3'], -self.expected)

        offset = float(2**40)
        translated = self.positions + offset
        translated_report = solid_measure_report(self.mesh(positions=translated))
        self.assertEqual(translated_report['signed_volume_m3'], self.expected)

        open_report = solid_measure_report(self.mesh(triangles=self.triangles[:-1].copy()))
        self.assertIsNone(open_report['signed_volume_m3'])
        self.assertTrue(any('boundary' in reason
                            for reason in open_report['components'][0]['unavailable_reasons']))


if __name__ == '__main__':
    unittest.main()
