"""Offline box projection and its mesh remapping contract."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_models import Mesh
from uv_diagnostics import inspect_uvs
from uv_unwrap import box_project


def cube():
    p = np.array([[x, y, z] for z in (-1., 1.) for y in (-1., 1.) for x in (-1., 1.)])
    t = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],
                  [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return Mesh('cube', p, t)


def cylinder(n=16):
    p = np.array([[math.cos(2*math.pi*i/n), math.sin(2*math.pi*i/n), z]
                  for z in (0., 1.) for i in range(n)] + [[0., 0., 0.], [0., 0., 1.]])
    t = []
    for i in range(n):
        j = (i + 1) % n
        t.extend([[i, j, n+j], [i, n+j, n+i], [2*n, j, i], [2*n+1, n+i, n+j]])
    return Mesh('cylinder', p, np.array(t))


class BoxProjectionTests(unittest.TestCase):
    def test_rectangular_boxes_stay_inside_chart_edges(self):
        for long_axis in range(3):
            for margin in (0, .01):
                with self.subTest(long_axis=long_axis, margin=margin):
                    mesh = cube()
                    mesh.positions[:, long_axis] *= 169
                    out = box_project(mesh, margin=margin)
                    report = inspect_uvs(out)
                    self.assertEqual(report['overlapping_triangle_pairs'], 0)
                    self.assertEqual(report['out_of_range_ratio'], 0)
                    # The fixture's face pairs use -Z, +Z, -Y, +Y, -X, +X.
                    for face_index, group in enumerate((5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0)):
                        uv = out.attributes['TEXCOORD_0'][out.triangles[face_index]]
                        low = np.array([(group % 3)/3 + margin, (group // 3)/2 + margin])
                        high = np.array([((group % 3) + 1)/3 - margin, ((group // 3) + 1)/2 - margin])
                        self.assertTrue(np.all(uv >= low))
                        self.assertTrue(np.all(uv <= high))

    def test_cancellation_preserves_signed_chart_for_all_corner_orders(self):
        n = 2**30
        positions = np.array([[0, 0, 0], [n, n-2, 1], [n+2, n, 1]], dtype=np.float64)
        for reverse in (False, True):
            expected = None
            for shift in range(3):
                order = [0, 2, 1] if reverse else [0, 1, 2]
                order = order[shift:] + order[:shift]
                with self.subTest(reverse=reverse, order=order):
                    out = box_project(Mesh('cancellation', positions, np.array([order])))
                    uv = out.attributes['TEXCOORD_0']
                    # +Z and -Z occupy the middle and right tiles of row two.
                    self.assertTrue(np.all(uv[:, 0] >= (2 if reverse else 1)/3))
                    self.assertTrue(np.all(uv[:, 0] < (3 if reverse else 2)/3))
                    self.assertTrue(np.all(uv[:, 1] >= .5))
                    by_vertex = uv[np.argsort(order)]
                    if expected is None:
                        expected = by_vertex
                    else:
                        np.testing.assert_array_equal(by_vertex, expected)

    def test_rejects_old_tangent_basis_and_morph_tangents(self):
        # Old (y, x) UVs make +Y the tangent with negative handedness;
        # the +Z projection instead maps U to +X.
        for tangent_attribute, tangent_morph in ((True, False), (False, True), (True, True)):
            with self.subTest(tangent_attribute=tangent_attribute, tangent_morph=tangent_morph):
                mesh = Mesh('normal-mapped', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]),
                            np.array([[0, 1, 2]]), attributes={
                                'NORMAL': np.tile([0., 0, 1], (3, 1)),
                                'TEXCOORD_0': np.array([[0., 0], [0, 1], [1, 0]])})
                if tangent_attribute:
                    mesh.attributes['TANGENT'] = np.tile([0., 1, 0, -1], (3, 1))
                mesh.morphs = {'plain': {'POSITION': np.zeros((3, 3))}}
                if tangent_morph:
                    mesh.morphs['animated'] = {'POSITION': np.zeros((3, 3)),
                                               'TANGENT': np.zeros((3, 3))}
                with self.assertRaisesRegex(RigError, 'tangent'):
                    box_project(mesh)

    def test_fixtures_and_determinism(self):
        for mesh in (cube(), cylinder()):
            with self.subTest(mesh=mesh.id):
                a, b = box_project(mesh, margin=.01), box_project(mesh, margin=.01)
                report = inspect_uvs(a)
                self.assertEqual(report['overlapping_triangle_pairs'], 0)
                self.assertEqual(report['out_of_range_ratio'], 0)
                self.assertEqual(report['degenerate_uv_triangles'], 0)
                np.testing.assert_array_equal(a.positions[a.triangles], mesh.positions[mesh.triangles])
                np.testing.assert_array_equal(a.triangles, b.triangles)
                np.testing.assert_array_equal(a.attributes['TEXCOORD_0'], b.attributes['TEXCOORD_0'])
                self.assertNotIn('TEXCOORD_0', mesh.attributes)

    def test_attribute_and_morph_remapping(self):
        mesh = cube()
        mesh.attributes = {'COLOR_0': np.arange(32).reshape(8, 4), 'TEXCOORD_1': np.arange(16).reshape(8, 2)}
        mesh.morphs = {'smile': {'POSITION': np.arange(24).reshape(8, 3), 'NORMAL': np.arange(24, 48).reshape(8, 3)}}
        mesh.name, mesh.morph_defaults = 'name', {'smile': .4}
        out = box_project(mesh)
        self.assertGreater(len(out.positions), len(mesh.positions))
        for key in mesh.attributes:
            np.testing.assert_array_equal(out.attributes[key][out.triangles], mesh.attributes[key][mesh.triangles])
        for key in mesh.morphs['smile']:
            np.testing.assert_array_equal(out.morphs['smile'][key][out.triangles], mesh.morphs['smile'][key][mesh.triangles])
        self.assertEqual(out.name, mesh.name)
        self.assertEqual(out.morph_defaults, mesh.morph_defaults)

    def test_coincident_projected_faces_are_rejected(self):
        mesh = Mesh('coincident', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0],
                                            [0, 0, 1], [1, 0, 1], [0, 1, 1]]),
                    np.array([[0, 1, 2], [3, 4, 5]]))
        with self.assertRaisesRegex(RigError, 'overlap'):
            box_project(mesh)

    def test_tie_rule_and_tile_margin(self):
        # The normal (1, 1, 1) ties all axes and therefore uses +X tile.
        mesh = Mesh('tie', np.array([[0., 0, 0], [1, -1, 0], [1, 0, -1]]),
                    np.array([[0, 1, 2]]), attributes={'TEXCOORD_0': np.zeros((3, 2))})
        out = box_project(mesh, margin=.05)
        uv = out.attributes['TEXCOORD_0']
        self.assertTrue(np.all(uv >= .05))
        self.assertLessEqual(uv[:, 0].max(), 1/3 - .05 + 1e-15)
        self.assertLessEqual(uv[:, 1].max(), 1/2 - .05 + 1e-15)
        np.testing.assert_array_equal(mesh.attributes['TEXCOORD_0'], np.zeros((3, 2)))

    def test_rejects_lossy_integer_coordinates_and_bad_attributes(self):
        mesh = cube()
        mesh.positions = mesh.positions.astype(np.int64) + 2**53
        mesh.positions[0, 0] += 2
        with self.assertRaisesRegex(RigError, 'representable'):
            box_project(mesh)
        mesh = cube()
        mesh.attributes['COLOR_0'] = np.zeros((2, 4))
        with self.assertRaisesRegex(RigError, 'COLOR_0'):
            box_project(mesh)

    def test_invalid_margin_and_degenerate_geometry(self):
        for margin in (-.1, 1/6, float('nan')):
            with self.subTest(margin=margin), self.assertRaises(RigError):
                box_project(cube(), margin=margin)
        mesh = cube()
        mesh.triangles[0] = [0, 0, 0]
        with self.assertRaisesRegex(RigError, 'degenerate'):
            box_project(mesh)


if __name__ == '__main__':
    unittest.main()
