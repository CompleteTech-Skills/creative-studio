"""Straight SVG extrusion: fill, manifoldness, diagnostics and interchange."""
import collections
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vector_svg import IDENTITY, parse_svg
from vector_svg_extrude import extrude_shape
from model3d_interchange import export_mesh
from rig_import import load_character_model


def shape(path, rule='evenodd'):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><path fill-rule="{rule}" d="{path}"/></svg>'
    return parse_svg(svg.encode()).layers[0].node


def path_for(rings):
    return ' '.join('M ' + ' L '.join(f'{x} {y}' for x, y in ring) + ' Z' for ring in rings)


OUTER = [(0,0),(10,0),(10,10),(0,10)]
HOLE1 = [(1,1),(1,3),(3,3),(3,1)]
HOLE2 = [(6,5),(6,8),(9,8),(9,5)]


class ExtrusionTests(unittest.TestCase):
    def test_clipped_shapes_are_rejected(self):
        for contents in ('<rect width="5" height="10"/>', ''):
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
                   f'<defs><clipPath id="c">{contents}</clipPath></defs>'
                   f'<path clip-path="url(#c)" d="{path_for([OUTER])}"/></svg>')
            with self.subTest(contents=contents):
                doc = parse_svg(svg.encode())
                self.assertFalse(doc.unsupported)
                with self.assertRaisesRegex(ValueError, '(?i)clip'):
                    extrude_shape(doc.layers[0].node, IDENTITY, 1, 1)

    def verify_mesh(self, geometry, expected):
        mesh = geometry.meshes[0]
        edges = collections.Counter((int(a), int(b)) for face in mesh.triangles
                                    for a,b in zip(face, list(face[1:])+[face[0]]))
        self.assertTrue(edges)
        for (a,b), count in edges.items():
            self.assertEqual(count, 1)
            self.assertEqual(edges[b,a], 1)
        p = mesh.positions
        volume = sum(np.dot(p[a], np.cross(p[b], p[c])) for a,b,c in mesh.triangles) / 6
        self.assertAlmostEqual(volume, expected)

    def test_two_holes_reversed_rings_mirror_and_roundtrip(self):
        for reverse in (False, True):
            for matrix in (IDENTITY, (-1,0,0,1,12,2)):
                rings = [list(reversed(r)) if reverse else r for r in (OUTER, HOLE1, HOLE2)]
                with self.subTest(reverse=reverse, matrix=matrix):
                    geometry = extrude_shape(shape(path_for(rings)), matrix, .01, .02)
                    self.verify_mesh(geometry, 87 * .01**2 * .02)
                    with tempfile.TemporaryDirectory() as tmp:
                        target = Path(tmp)/'out'
                        export_mesh(geometry, target)
                        reopened = load_character_model(target/'model.glb').geometry
                        self.verify_mesh(reopened, 87 * .01**2 * .02)
                        self.assertEqual(reopened.triangle_count, geometry.triangle_count)

    def test_nonzero_and_nested_island(self):
        same = list(reversed(HOLE1))
        island = [(1.5,1.5),(2.5,1.5),(2.5,2.5),(1.5,2.5)]
        for rule, rings, area in [('nonzero', [OUTER,same],100),
                                  ('evenodd',[OUTER,same],96),
                                  ('nonzero',[OUTER,HOLE1,island],97)]:
            with self.subTest(rule=rule):
                self.verify_mesh(extrude_shape(shape(path_for(rings),rule), IDENTITY, .1, .2), area*.1**2*.2)

    def test_transform_scale_and_explicit_close(self):
        item = shape('M1 2 L4 2 L4 5 L1 5 L1 2 Z')
        geometry = extrude_shape(item, (2,0,0,3,7,-2), .01, .2)
        vertices = {tuple(v) for v in geometry.meshes[0].positions}
        self.assertIn((.09, -.04, 0), vertices)
        self.assertIn((.15, -.13, .2), vertices)
        self.verify_mesh(geometry, 9 * 6 * .01**2 * .2)

    def test_thin_triangle_has_opposite_nonzero_cap_normals(self):
        item = shape('M0 0 L1 1.0000000000001 L8192 8192 Z')
        mesh = extrude_shape(item, IDENTITY, 1, 1).meshes[0]
        normals = {}
        for a, b, c in mesh.positions[mesh.triangles]:
            if a[2] == b[2] == c[2]:
                normals[a[2]] = np.cross(b - a, c - a)
        self.assertGreater(normals[1][2], 0)
        np.testing.assert_array_equal(normals[0], -normals[1])

    def test_affine_cancellation_preserves_width_and_volume(self):
        item = shape('M500000 500000 L500000.00000000006 500000 L500001 500001 Z')
        # The parsed second vertex has x - y = 2**-34.
        width = 6e11 * 2**-34
        for axis, matrix in enumerate(((6e11, 0, -6e11, 1, 0, -500000),
                                       (0, 6e11, 1, -6e11, -500000, 0))):
            with self.subTest(axis=axis):
                geometry = extrude_shape(item, matrix, 1, 1)
                self.assertEqual(np.ptp(geometry.meshes[0].positions[:, axis]), width)
                self.verify_mesh(geometry, width / 2)

    def test_round_only_after_meter_conversion(self):
        item = shape('M0 0 L2 0 L0 2 Z')
        factor = 2.0**1023
        matrix = (factor, 0, 0, factor, 0, 0)
        self.verify_mesh(extrude_shape(item, matrix, 1 / factor, 1), 2)
        with self.assertRaises(ValueError):
            extrude_shape(item, matrix, 1, 1)

    def test_diagnostics(self):
        for data, message in [('M0 0 L2 0 L0 2', '(?i)open'),
                              ('M0 0 C1 0 1 1 0 1 Z', '(?i)curv'),
                              ('M0 0 L2 2 L0 2 L2 0 Z', 'intersect'),
                              (path_for([OUTER,[(0,1),(2,1),(2,2),(0,2)]]), 'touch')]:
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, message):
                extrude_shape(shape(data), IDENTITY, .1, .2)
        for scale, depth in [(0,.2),(.1,0),(float('nan'),.2)]:
            with self.assertRaises(ValueError):
                extrude_shape(shape(path_for([OUTER])), IDENTITY, scale, depth)

    def test_budget(self):
        ring = [(i, i*i) for i in range(257)]
        with self.assertRaisesRegex(ValueError, 'many|limit|budget'):
            extrude_shape(shape(path_for([ring])), IDENTITY, .001, .1)

    def test_source_contact_before_rounding(self):
        data = 'M0 0 L10 0 L10 15 Z M2 3 L1 5 L1 4 Z'
        for matrix in (IDENTITY, (-1, 0, 0, 1, 20, 0)):
            for rule in ('evenodd', 'nonzero'):
                with self.subTest(matrix=matrix, rule=rule):
                    with self.assertRaisesRegex(ValueError, 'touch|cross'):
                        extrude_shape(shape(data, rule), matrix, .1, .2)

    def test_zero_source_area_before_rounding(self):
        ring = [(0, 0), (1, 3), (3, 9)]
        for points in (ring, list(reversed(ring))):
            for rule in ('evenodd', 'nonzero'):
                with self.subTest(points=points, rule=rule):
                    with self.assertRaisesRegex(ValueError, 'area'):
                        extrude_shape(shape(path_for([points]), rule), IDENTITY, .1, .2)

    def test_winding_reversal_from_translation(self):
        data = "M-1 -1 L4 -1 L4 1 L-1 1 Z M0 0 L3 1.9e-13 L1 6e-14 Z"
        for rule in ("nonzero", "evenodd"):
            item = shape(data, rule)
            for a, b, c, d, tx, ty in (
                (1, 0, 0, 1, 0, 1000),
                (0, 1, 1, 0, 1000, 0),
            ):
                matrix = (a, b, c, d, tx, ty)
                with self.subTest(rule=rule, matrix=matrix):
                    control = extrude_shape(item, (a, b, c, d, 0, 0), 1, 1)
                    self.assertEqual(control.triangle_count, 28)
                    with self.assertRaisesRegex(ValueError, "winding"):
                        extrude_shape(item, matrix, 1, 1)

    def test_nesting_change_from_translation(self):
        data = ("M0 5e-14 L10 5e-13 L10 1 L0 1 Z "
                "M3 1.8e-13 L3.1 1.8e-13 L5.6 2.9e-13 Z")
        for rule in ("evenodd", "nonzero"):
            item = shape(data, rule)
            for matrix in ((1, 0, 0, 1, 0, 1000), (0, 1, 1, 0, 1000, 0)):
                with self.subTest(rule=rule, matrix=matrix):
                    control = extrude_shape(item, matrix[:4] + (0, 0), 1, 1)
                    self.assertEqual(control.triangle_count, 20)
                    with self.assertRaisesRegex(ValueError, "nesting"):
                        extrude_shape(item, matrix, 1, 1)

    def test_singular_transform_before_rounding(self):
        item = shape('M0 0 L1 0 L3 1 Z')
        for matrix in ((1, 3, 0, 0, 0, 0), (1e200, 1e200, 1e200, 1e200, 0, 0)):
            with self.subTest(matrix=matrix), self.assertRaisesRegex(ValueError, 'singular'):
                extrude_shape(item, matrix, .1, .2)


if __name__ == '__main__':
    unittest.main()
