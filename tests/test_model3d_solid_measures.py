"""Measurements of indexed shells in native meter coordinates."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_models import Mesh
from opencad_manifold import solid_measure_report


def cube(offset=(0, 0, 0)):
    p = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                  [0,0,1], [1,0,1], [1,1,1], [0,1,1]], dtype=float) + offset
    t = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7],
                  [0,1,5], [0,5,4], [1,2,6], [1,6,5],
                  [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
    return Mesh('cube', p, t)


class SolidMeasureTests(unittest.TestCase):
    def test_translation_winding_and_unused_vertex(self):
        mesh = cube((1e9, -1e9, 1e9))
        mesh.positions = np.vstack([mesh.positions, [7, 8, 9]])
        report = solid_measure_report(mesh)
        part, = report['components']
        self.assertEqual((part['vertices'], part['edges'], part['faces'], part['euler_characteristic']), (8, 18, 12, 2))
        self.assertEqual(part['signed_volume_m3'], 1.0)
        self.assertIn('unavailable', report['topology']['self_intersections'])
        mesh.triangles = mesh.triangles[:, [0, 2, 1]]
        self.assertEqual(solid_measure_report(mesh)['components'][0]['signed_volume_m3'], -1.0)

    def test_two_shells(self):
        a, b = cube(), cube((3, 0, 0))
        a.positions = np.vstack((a.positions, b.positions))
        a.triangles = np.vstack((a.triangles, b.triangles + 8))
        result = solid_measure_report(a)
        self.assertEqual([c['signed_volume_m3'] for c in result['components']], [1.0, 1.0])
        self.assertEqual(result['signed_volume_m3'], 2.0)

    def test_total_preserves_cancellation_before_rounding(self):
        s = 2**20
        a, b = cube(), cube()
        a.positions *= [s + 1/256, s - 1/256, s]
        b.positions *= s
        b.positions += [3*s, 0, 0]
        b.triangles = b.triangles[:, [0, 2, 1]]
        a.positions = np.vstack((a.positions, b.positions))
        a.triangles = np.vstack((a.triangles, b.triangles + 8))
        result = solid_measure_report(a)
        self.assertEqual([c['signed_volume_m3'] for c in result['components']],
                         [float(2**60), -float(2**60)])
        self.assertEqual(result['signed_volume_m3'], -16.0)
        self.assertIsNone(result['total_unavailable_reason'])

    def test_total_rejects_overflow_and_nonzero_underflow(self):
        a, b = cube(), cube((3, 0, 0))
        a.positions = np.vstack((a.positions, b.positions))
        a.triangles = np.vstack((a.triangles, b.triangles + 8))
        volumes = ((Fraction(2**1023), Fraction(2**1023)),
                   (Fraction(1), -Fraction(1) + Fraction(1, 2**1075)))
        for pair in volumes:
            with self.subTest(volumes=pair), patch('opencad_manifold._exact_closed_volume6',
                                                   side_effect=[6 * v for v in pair]):
                result = solid_measure_report(a)
                self.assertTrue(all(c['signed_volume_m3'] is not None for c in result['components']))
                self.assertIsNone(result['signed_volume_m3'])
                self.assertEqual(result['total_unavailable_reason'],
                                 'total volume outside finite floating-point range')

    def test_open_degenerate_and_inconsistent(self):
        mesh = cube(); mesh.triangles = mesh.triangles[:-1]
        part = solid_measure_report(mesh)['components'][0]
        self.assertIsNone(part['signed_volume_m3'])
        self.assertIn('boundary', ' '.join(part['unavailable_reasons']))
        mesh = cube(); mesh.triangles[0] = [0, 0, 1]
        self.assertIn('degenerate', ' '.join(solid_measure_report(mesh)['components'][0]['unavailable_reasons']))
        mesh = cube(); mesh.triangles[0] = mesh.triangles[0, ::-1]
        self.assertIn('winding', ' '.join(solid_measure_report(mesh)['components'][0]['unavailable_reasons']))

    def test_nonmanifold_edge_and_duplicate_faces(self):
        mesh = cube()
        mesh.triangles = np.vstack((mesh.triangles, mesh.triangles[0]))
        result = solid_measure_report(mesh)
        self.assertTrue(result['topology']['nonmanifold_edges'])
        reasons = ' '.join(result['components'][0]['unavailable_reasons'])
        self.assertIn('nonmanifold edges', reasons)
        self.assertIn('duplicate faces', reasons)
        self.assertIsNone(result['signed_volume_m3'])
        self.assertIsNotNone(result['total_unavailable_reason'])

    def test_vertex_only_contact_is_nonmanifold(self):
        a, b = cube(), cube((1, 1, 1))
        a.positions = np.vstack((a.positions, b.positions[1:]))
        mapping = np.array([6, 8, 9, 10, 11, 12, 13, 14])
        a.triangles = np.vstack((a.triangles, mapping[b.triangles]))
        result = solid_measure_report(a)
        self.assertEqual(result['nonmanifold_vertices'], [6])
        for part in result['components']:
            self.assertIsNone(part['signed_volume_m3'])
            self.assertIn('vertex', ' '.join(part['unavailable_reasons']))


if __name__ == '__main__':
    unittest.main()
