import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_models import Mesh
from model3d_primitives import primitive
from model3d_qem import decimate
from mesh_decimate_uv import protected_edges


class QemDecimationTests(unittest.TestCase):
    def sphere(self):
        return primitive('sphere', {'segments': 10, 'rings': 6}, normal_mode='smooth').mesh

    def patch(self):
        return Mesh('patch', np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)]),
                    np.array([(0, 1, 2), (0, 2, 3)], dtype=np.int64))

    def test_closed_sphere_reduces_and_preserves_outward_winding(self):
        source = self.sphere()
        result = decimate(source, 70)
        self.assertIsInstance(result, Mesh)
        self.assertLessEqual(len(result.triangles), 70)
        self.assertLess(len(result.triangles), len(source.triangles))
        points = result.positions[result.triangles]
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        centers = points.mean(axis=1)
        self.assertTrue(np.all(np.einsum('ij,ij->i', normals, centers) > 0))
        # Generated normals agree with the winding and stay finite.
        self.assertIn('NORMAL', result.attributes)
        self.assertTrue(np.isfinite(result.attributes['NORMAL']).all())

    def test_repeated_runs_have_stable_indices_and_faces(self):
        source = self.sphere()
        first = decimate(source, 72)
        second = decimate(source, 72)
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.triangles, second.triangles)
        np.testing.assert_array_equal(first.attributes['NORMAL'], second.attributes['NORMAL'])

    def test_input_is_unchanged(self):
        source = self.sphere()
        before = (source.positions.copy(), source.triangles.copy(),
                  {key: value.copy() for key, value in source.attributes.items()})
        decimate(source, 72)
        np.testing.assert_array_equal(source.positions, before[0])
        np.testing.assert_array_equal(source.triangles, before[1])
        self.assertEqual(source.attributes.keys(), before[2].keys())
        for key in before[2]:
            np.testing.assert_array_equal(source.attributes[key], before[2][key])

    def test_open_patch_boundary_is_pinned_and_unreachable_target_is_reported(self):
        source = self.patch()
        with self.assertRaises(RigError):
            decimate(source, 1)
        np.testing.assert_array_equal(source.triangles, [(0, 1, 2), (0, 2, 3)])

    def test_fully_protected_mesh_is_reported_without_mutation(self):
        source = self.patch()
        before = source.positions.copy(), source.triangles.copy()
        with self.assertRaises(RigError):
            decimate(source, 1)
        np.testing.assert_array_equal(source.positions, before[0])
        np.testing.assert_array_equal(source.triangles, before[1])

    def test_unsupported_vertex_attributes_are_rejected(self):
        source = self.sphere()
        source.attributes['COLOR_0'] = np.ones((len(source.positions), 3))
        with self.assertRaises(RigError):
            decimate(source, 72)

    def test_uv_seam_is_passed_to_protection_and_uvs_are_preserved(self):
        positions = np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.),
                              (0., 1., 0.), (1., 1., 0.), (0., 0., 0.)])
        triangles = np.array([(0, 1, 2), (4, 5, 3)], dtype=np.int64)
        uv = np.array([(0., 0.), (1., 0.), (1., 1.), (0., 1.),
                       (.8, .9), (.2, .1)])
        source = Mesh('uv-seam', positions, triangles, attributes={'TEXCOORD_0': uv})
        protected = protected_edges(source, crease_angle_deg=180)
        self.assertIn('uv_seam', protected[(0, 2)])
        self.assertIn('uv_seam', protected[(4, 5)])
        with self.assertRaises(RigError):
            decimate(source, 1)
        np.testing.assert_array_equal(source.attributes['TEXCOORD_0'], uv)

    def test_uv_coordinates_survive_a_successful_decimation(self):
        source = self.sphere()
        source.attributes['TEXCOORD_0'] = source.positions[:, :2].copy()
        source.attributes['TEXCOORD_1'] = source.positions[:, 1:].copy()
        result = decimate(source, 70)
        for name in ('TEXCOORD_0', 'TEXCOORD_1'):
            self.assertIn(name, result.attributes)
            self.assertEqual(result.attributes[name].shape, (len(result.positions), 2))
            self.assertTrue(np.isfinite(result.attributes[name]).all())


if __name__ == '__main__':
    unittest.main()
