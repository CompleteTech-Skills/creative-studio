"""Offline authoring checks for bilateral facial morphs."""
import tempfile
import unittest

import numpy as np

from rig_errors import RigError
from rig_facial import create_morph_target
from rig_morph_mirror import mirror_morph, split_morph
from rig_test_helpers import fixture


class RigMorphMirrorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        self.mesh = self.rig.geometry.meshes[0]

    def set_geometry(self, positions, delta):
        self.mesh.positions = np.asarray(positions, dtype=float)
        self.mesh.triangles = np.empty((0, 3), dtype=np.int64)
        self.mesh = create_morph_target(self.mesh, 'smile', deltas=np.asarray(delta, dtype=float), replace=True)
        self.rig.geometry.meshes[0] = self.mesh

    def test_split_reconstructs_original_and_uses_complementary_smooth_seam_weights(self):
        positions = [[-0.02, 0, 0], [-0.01, 0, 0], [0, 0, 0],
                     [0.01, 0, 0], [0.02, 0, 0]]
        delta = np.asarray([[1, 2, 3], [2, 4, 6], [3, 6, 9],
                            [4, 8, 12], [5, 10, 15]], dtype=float) * 1e-3
        self.set_geometry(positions, delta)
        result, left_name, right_name = split_morph(
            self.rig, self.mesh.id, 'smile', 0.02)
        left = result.morphs[left_name]['POSITION']
        right = result.morphs[right_name]['POSITION']
        np.testing.assert_allclose(left + right, delta, atol=1e-6, rtol=0)
        # The centerline shares displacement evenly. Away from it, the
        # smoothstep mask favours the geometric side and reaches unity.
        np.testing.assert_allclose(left[2], delta[2] * 0.5, atol=1e-12)
        np.testing.assert_allclose(right[2], delta[2] * 0.5, atol=1e-12)
        np.testing.assert_allclose(left[0], 0, atol=1e-12)
        np.testing.assert_allclose(right[0], delta[0], atol=1e-12)
        np.testing.assert_allclose(left[4], delta[4], atol=1e-12)

    def test_split_x_sign_convention_inverts_side_assignment(self):
        positions = [[-0.01, 0, 0], [0.01, 0, 0]]
        delta = np.asarray([[1, 2, 3], [1, 2, 3]], dtype=float) * 1e-3
        self.set_geometry(positions, delta)
        left_positive, _, _ = split_morph(self.rig, self.mesh.id, 'smile', .002,
                                          positive_x_side='left')
        left_negative, _, _ = split_morph(self.rig, self.mesh.id, 'smile', .002,
                                          positive_x_side='right')
        a = left_positive.morphs['smileLeft']['POSITION']
        b = left_negative.morphs['smileLeft']['POSITION']
        np.testing.assert_array_equal(a, b[::-1])

    def test_mirror_uses_reflected_one_to_one_lookup_with_shuffled_vertices(self):
        # Right-side vertex order is deliberately unrelated to its reflected
        # source order; pairing by index would fail this assertion.
        positions = [[-0.02, 0.001, 0], [-0.01, 0.002, 0.003],
                     [0.02, 0.001, 0], [0.01, 0.002, 0.003]]
        delta = np.asarray([[.001, .002, .003], [.004, .005, .006],
                            [0, 0, 0], [0, 0, 0]])
        self.set_geometry(positions, delta)
        result = mirror_morph(self.rig, self.mesh.id, 'smile', 'smileRight')
        mirrored = result.morphs['smileRight']['POSITION']
        np.testing.assert_allclose(mirrored[2], [-delta[0, 0], delta[0, 1], delta[0, 2]])
        np.testing.assert_allclose(mirrored[3], [-delta[1, 0], delta[1, 1], delta[1, 2]])

    def test_conflicts_nonfinite_wrong_mesh_and_invalid_tolerance_raise_rig_error(self):
        self.set_geometry([[-.01, 0, 0], [.01, 0, 0]], [[1, 0, 0], [0, 0, 0]])
        with self.assertRaises(RigError):
            split_morph(self.rig, self.mesh.id, 'missing', .01)
        with self.assertRaises(RigError):
            split_morph(self.rig, 'wrong-mesh', 'smile', .01)
        with self.assertRaises(RigError):
            split_morph(self.rig, self.mesh.id, 'smile', 0.)
        with self.assertRaises(RigError):
            split_morph(self.rig, self.mesh.id, 'smile', .01, left_name='smile')
        with self.assertRaises(RigError):
            mirror_morph(self.rig, 'wrong-mesh', 'smile', 'smileRight')
        with self.assertRaises(RigError):
            mirror_morph(self.rig, self.mesh.id, 'smile', 'smileRight', tolerance_m=1e-3)
        with self.assertRaises(RigError):
            mirror_morph(self.rig, self.mesh.id, 'smile', 'smile')
        bad = self.mesh.morphs['smile']['POSITION'].copy()
        bad[0, 0] = np.nan
        self.mesh.morphs['smile']['POSITION'] = bad
        with self.assertRaises(RigError):
            mirror_morph(self.rig, self.mesh.id, 'smile', 'smileRight')

    def test_mirror_reports_unmatched_and_ambiguous_reflections(self):
        # Missing reflected partner and duplicate candidates must be diagnosed.
        self.set_geometry([[-.01, 0, 0], [.02, 0, 0]], [[1, 0, 0], [0, 0, 0]])
        with self.assertRaises(RigError):
            mirror_morph(self.rig, self.mesh.id, 'smile', 'smileRight')
        self.set_geometry([[-.01, 0, 0], [.01, 0, 0], [.01001, 0, 0]],
                          [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
        with self.assertRaises(RigError):
            mirror_morph(self.rig, self.mesh.id, 'smile', 'smileRight', tolerance_m=.0001)


if __name__ == '__main__':
    unittest.main()
