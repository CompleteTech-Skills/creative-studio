"""Sampled wall measurements on indexed, outward-wound solids."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from opencad_tolerance import wall_thickness_report


def box(dimensions):
    p = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                  [0,0,1], [1,0,1], [1,1,1], [0,1,1]], dtype=float) * dimensions
    t = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7],
                  [0,1,5], [0,5,4], [1,2,6], [1,6,5],
                  [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
    return Mesh('box', p, t)


class WallTests(unittest.TestCase):
    def test_plate_and_rotation(self):
        mesh = box([.01, .01, .0004])
        report = wall_thickness_report(mesh, min_wall_mm=1.2)
        self.assertAlmostEqual(report['sampled_minimum_mm'], .4)
        self.assertTrue(report['violations'])
        self.assertEqual(report['unresolved_samples'], [])
        self.assertFalse(report['global_minimum_certified'])
        hit = min(report['violations'], key=lambda x: x['thickness_mm'])
        self.assertNotEqual(hit['source_face'], hit['hit_face'])
        angle = .71
        mesh.positions = mesh.positions @ np.array([[np.cos(angle), 0, np.sin(angle)], [0,1,0], [-np.sin(angle),0,np.cos(angle)]])
        rotated = wall_thickness_report(mesh, min_wall_mm=1.2)
        self.assertAlmostEqual(rotated['sampled_minimum_mm'], .4)

    def test_thick_box(self):
        report = wall_thickness_report(box([.005, .006, .007]), min_wall_mm=1.2)
        self.assertAlmostEqual(report['sampled_minimum_mm'], 5)
        self.assertEqual(report['violations'], [])

    def test_unsuitable_meshes(self):
        mesh = box([.01]*3)
        mesh.triangles = mesh.triangles[:-1]
        with self.assertRaisesRegex(ValueError, 'suitable'):
            wall_thickness_report(mesh)
        mesh = box([.01]*3)
        mesh.triangles = mesh.triangles[:, ::-1]
        with self.assertRaisesRegex(ValueError, 'outward'):
            wall_thickness_report(mesh)

    def test_multiple_shells_rejected(self):
        mesh = box([.01]*3)
        other = box([.01]*3)
        mesh.positions = np.vstack((mesh.positions, other.positions + [.02, 0, 0]))
        mesh.triangles = np.vstack((mesh.triangles, other.triangles + 8))
        with self.assertRaisesRegex(ValueError, 'single'):
            wall_thickness_report(mesh)

    def test_unresolved_sample_is_reported(self):
        # Isolate the ray behavior on a single open face by substituting the
        # suitability result; real open meshes are rejected before ray casting.
        mesh = box([.01]*3)
        mesh.triangles = mesh.triangles[:1]
        with patch('opencad_tolerance.solid_measure_report', return_value={
                'components': [{'signed_volume_m3': 1.0}]}):
            report = wall_thickness_report(mesh)
        self.assertIsNone(report['sampled_minimum_mm'])
        self.assertEqual(report['unresolved_samples'], [
            {'source_face': 0, 'reason': 'no forward hit'}])
        self.assertEqual(report['violations'], [])

    def test_work_budget_precedes_solid_and_ray_arrays(self):
        with patch('opencad_tolerance.solid_measure_report', side_effect=AssertionError('too late')):
            with self.assertRaisesRegex(ValueError, 'work'):
                wall_thickness_report(box([.01]*3), max_intersections=143)

    def test_bad_parameters(self):
        for value in [0, -1, float('nan'), True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                wall_thickness_report(box([.01]*3), min_wall_mm=value)


if __name__ == '__main__':
    unittest.main()
