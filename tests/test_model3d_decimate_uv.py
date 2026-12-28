import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from mesh_decimate_uv import protected_edges
from rig_errors import RigError


def mesh(positions, triangles, uv=None):
    return Mesh('fixture', np.array(positions, dtype=float), np.array(triangles, dtype=np.int64),
                attributes={} if uv is None else {'TEXCOORD_0': np.array(uv, dtype=float)})


class ProtectionTests(unittest.TestCase):
    def test_smooth_patch_and_boundaries(self):
        m = mesh([(0,0,0), (1,0,0), (1,1,0), (0,1,0)], [(0,1,2), (0,2,3)])
        self.assertEqual(protected_edges(m), {(0,1): ('boundary',), (0,3): ('boundary',),
                                              (1,2): ('boundary',), (2,3): ('boundary',)})
        self.assertEqual(protected_edges(m, lock_boundaries=False), {})

    def test_crease_at_threshold(self):
        m = mesh([(0,0,0), (1,0,0), (0,1,0), (0,0,1)], [(0,1,2), (1,0,3)])
        self.assertEqual(protected_edges(m, crease_angle_deg=90, lock_boundaries=False), {(0,1): ('crease',)})
        self.assertEqual(protected_edges(m, crease_angle_deg=91, lock_boundaries=False), {})

    def test_exact_fold_at_180_degrees(self):
        m = mesh([(0,0,0), (1,0,0), (0,1,-1), (0,2,-2)], [(0,1,2), (1,0,3)])
        self.assertEqual(protected_edges(m, crease_angle_deg=180, lock_boundaries=False),
                         {(0,1): ('crease',)})

    def test_thin_fold_and_nearby_angle(self):
        d = 2**-35
        positions = [(0,0,0), (1,2,3), (1+d,2-d,3), (1,-1,0)]
        m = mesh(positions, [(0,1,2), (1,0,3)])
        self.assertEqual(protected_edges(m, crease_angle_deg=180, lock_boundaries=False),
                         {(0,1): ('crease',)})
        m.positions[3, 2] = 0.001
        self.assertEqual(protected_edges(m, crease_angle_deg=180, lock_boundaries=False), {})
        self.assertEqual(protected_edges(m, crease_angle_deg=179, lock_boundaries=False),
                         {(0,1): ('crease',)})

    def test_split_uv_and_reversed_face_traversal(self):
        m = mesh([(0,0,0), (1,0,0), (0,1,0), (1,0,0), (0,0,0), (1,-1,0)],
                 [(0,1,2), (3,4,5)], [(0,0), (1,0), (0,1), (1,1), (0,1), (1,0)])
        expected = {(0,1): ('uv_seam',), (3,4): ('uv_seam',)}
        original = (m.positions.copy(), m.triangles.copy(), m.attributes['TEXCOORD_0'].copy())
        self.assertEqual(protected_edges(m, lock_boundaries=False), expected)
        for actual, before in zip((m.positions, m.triangles, m.attributes['TEXCOORD_0']), original):
            np.testing.assert_array_equal(actual, before)
        m.triangles = m.triangles[::-1].copy()
        self.assertEqual(protected_edges(m, lock_boundaries=False), expected)
        self.assertEqual(protected_edges(m, lock_boundaries=False, lock_uv_seams=False), {})
        self.assertIn('boundary', protected_edges(m, lock_uv_seams=False)[(0,1)])

    def test_coincident_edge_with_matching_uv_is_not_a_seam(self):
        m = mesh([(0,0,0), (1,0,0), (0,1,0), (1,0,0), (0,0,0), (1,-1,0)],
                 [(0,1,2), (3,4,5)], [(0,0), (1,0), (0,1), (1,0), (0,0), (1,-1)])
        self.assertEqual(protected_edges(m, lock_boundaries=False), {})

    def test_seam_only_in_second_uv_set(self):
        m = mesh([(0,0,0), (1,0,0), (0,1,0), (1,0,0), (0,0,0), (1,-1,0)],
                 [(0,1,2), (3,4,5)], [(0,0), (1,0), (0,1), (1,0), (0,0), (1,-1)])
        m.attributes['TEXCOORD_1'] = m.attributes['TEXCOORD_0'].copy()
        self.assertEqual(protected_edges(m, lock_boundaries=False), {})
        m.attributes['TEXCOORD_1'][3] = (1, 1)
        self.assertEqual(protected_edges(m, lock_boundaries=False),
                         {(0,1): ('uv_seam',), (3,4): ('uv_seam',)})
        self.assertEqual(protected_edges(m, lock_boundaries=False, lock_uv_seams=False), {})

    def test_ambiguous_nonmanifold_is_protected(self):
        m = mesh([(0,0,0), (1,0,0), (0,1,0), (0,-1,0), (0,0,1)],
                 [(0,1,2), (1,0,3), (0,1,4)])
        self.assertEqual(protected_edges(m, lock_boundaries=False)[(0,1)], ('nonmanifold',))
        # Three coincident indexed edges are ambiguous, even when individually open.
        m = mesh([(0,0,0), (1,0,0), (0,1,0), (1,0,0), (0,0,0), (0,-1,0),
                  (0,0,0), (1,0,0), (0,0,1)], [(0,1,2), (3,4,5), (6,7,8)])
        p = protected_edges(m, lock_boundaries=False)
        for edge in ((0,1), (3,4), (6,7)):
            self.assertIn('nonmanifold', p[edge])

    def test_limits_and_bad_inputs(self):
        m = mesh([(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
        with self.assertRaises(RigError):
            protected_edges(m, limits={'memory_bytes': 1})
        for angle in (-1, 181, float('nan')):
            with self.assertRaises(RigError):
                protected_edges(m, crease_angle_deg=angle)


if __name__ == '__main__':
    unittest.main()
