import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
from opencad_dxf_slice import slice_geometry, dxf_text


def tube(n=48):
    vertices = [(r*math.cos(2*math.pi*i/n), y, r*math.sin(2*math.pi*i/n))
                for r in (2., 1.) for y in (-1., 1.) for i in range(n)]
    faces = []
    for a, b in ((0, n), (2*n, 3*n), (0, 2*n), (n, 3*n)):
        for i in range(n):
            j = (i+1) % n
            faces.extend([(a+i, a+j, b+j), (a+i, b+j, b+i)])
    return Geometry([Mesh('tube', np.array(vertices), np.array(faces))])


def box():
    vertices = np.array([(x+4, y, z-3) for y in (-1., 1.) for z in (-1., 1.) for x in (-1., 1.)])
    quads = [(0,1,3,2), (4,6,7,5), (0,4,5,1), (2,3,7,6), (0,2,6,4), (1,5,7,3)]
    faces = [(a,b,c) for a,b,c,d in quads] + [(a,c,d) for a,b,c,d in quads]
    return Geometry([Mesh('box', vertices, np.array(faces))])


def records(text):
    lines = text.splitlines()
    return [(int(lines[i]), lines[i+1]) for i in range(0, len(lines), 2)]


class SliceTests(unittest.TestCase):
    def test_integer_cut_at_quarter_height_of_longdouble_box(self):
        geometry = box()
        mesh = geometry.meshes[0]
        mesh.positions = mesh.positions.astype(np.longdouble)
        # At this magnitude longdouble values are two units apart.
        bottom = 1 << (np.finfo(np.longdouble).nmant + 1)
        mesh.positions[:4, 1] = np.longdouble(bottom)
        mesh.positions[4:, 1] = np.longdouble(bottom) + 4
        loop, = slice_geometry(geometry, bottom + 1)
        self.assertCountEqual(loop, [(3, -4), (5, -4), (3, -2), (5, -2),
                                     (3.5, -4), (3.5, -2), (3, -3.5), (5, -3.5)])

    def test_int64_box_straddles_large_cut(self):
        geometry = box()
        mesh = geometry.meshes[0]
        mesh.positions = mesh.positions.astype(np.int64)
        cut = 2**53
        mesh.positions[:4, 1] = cut - 2
        mesh.positions[4:, 1] = cut + 1
        for height in (cut, float(cut), np.float64(cut)):
            with self.subTest(cut_type=type(height)):
                loop, = slice_geometry(geometry, height)
                self.assertCountEqual(loop, [(3, -4), (5, -4), (3, -2), (5, -2),
                                             (13/3, -4), (13/3, -2), (3, -8/3), (5, -8/3)])

    def test_int64_crossings_preserve_xz_before_cancellation(self):
        n = 2**53
        vertices = np.array([(n+1, -1, n+1), (n+3, -1, n+1),
                             (n+1, -1, n+3), (-n, 1, -n)], dtype=np.int64)
        faces = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
        loop, = slice_geometry(Geometry([Mesh('tetra', vertices, faces)]), 0)
        self.assertCountEqual(loop, [(0.5, 0.5), (1.5, 0.5), (0.5, 1.5)])

    def test_opposite_sign_crossings_with_either_index_order(self):
        faces = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
        for depth, step in [(1, 2**-53), (2, 2**-52)]:
            vertices = np.array([(-depth, -depth, -1), (-depth + step, -depth, -1),
                                 (-depth, -depth, 1), (1, 1, 1)], float)
            y = (depth - 1) / (depth + 1)
            expected = [(0., y), (step / (depth + 1), y), (0., 1.)]
            for order in ([0, 1, 2, 3], [3, 0, 1, 2]):
                with self.subTest(depth=depth, order=order):
                    geometry = Geometry([Mesh('tetra', vertices[order], np.argsort(order)[faces])])
                    loop, = slice_geometry(geometry, 0.)
                    self.assertCountEqual(loop, expected)

    def test_near_apex_nonzero_coordinates_and_extreme_endpoints(self):
        faces = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
        cases = [
            ([(1, -1, 1), (-1, -1, 1), (1, -1, -1), (1, 0, 1)],
             -(2**-54), {(1., 1.), (1. - 2**-53, 1.), (1., 1. - 2**-53)}),
            ([(1e308, -1e308, 1e308), (-1e308, -1e308, 1e308),
              (1e308, -1e308, -1e308), (1e308, 1e308, 1e308)],
             0., {(1e308, 1e308), (0., 1e308), (1e308, 0.)}),
        ]
        for vertices, height, expected in cases:
            vertices = np.array(vertices, float)
            for order in ([0, 1, 2, 3], [3, 0, 1, 2]):
                with self.subTest(height=height, order=order):
                    geometry = Geometry([Mesh('tetra', vertices[order], np.argsort(order)[faces])])
                    loop, = slice_geometry(geometry, height)
                    self.assertEqual(set(loop), expected)

    def test_slice_near_apex_with_either_index_order(self):
        vertices = np.array([(0, -1, 0), (1, -1, 0), (0, -1, 1), (0, 0, 0)], float)
        faces = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
        for order in ([0, 1, 2, 3], [3, 0, 1, 2]):
            with self.subTest(order=order):
                inverse = np.argsort(order)
                geometry = Geometry([Mesh('tetra', vertices[order], inverse[faces])])
                loop, = slice_geometry(geometry, -1e-17)
                self.assertEqual(len(loop), 3)
                self.assertEqual(set(loop), {(0., 0.), (1e-17, 0.), (0., 1e-17)})

    def test_horizontal_slice_of_y_up_mesh(self):
        vertices = np.array([(2, 3, 10), (8, 3, 10), (2, 3, 18), (2, 7, 10)])
        faces = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
        ring, = slice_geometry(Geometry([Mesh('pyramid', vertices, faces)]), 4)
        self.assertCountEqual(ring, [(2, 10), (6.5, 10), (2, 16)])

    def test_tube_and_dxf(self):
        loops = slice_geometry(tube(), 0.)
        self.assertEqual(len(loops), 2)
        for loop, radius in zip(sorted(loops, key=lambda p: max(math.hypot(*v) for v in p)), (1., 2.)):
            # Only rim vertices, rather than diagonal interpolation points on the chord.
            rim = [p for p in loop if abs(math.hypot(*p)-radius) < 1e-5]
            self.assertEqual(len(rim), 48)
        data = records(dxf_text(loops))
        self.assertIn((9, '$INSUNITS'), data)
        self.assertEqual(data[data.index((9, '$INSUNITS'))+1], (70, '6'))
        entities = []
        for code, value in data:
            if (code, value) == (0, 'LWPOLYLINE'):
                entities.append([])
            elif entities and code == 0:
                entities[-1].append((code, value))
                break
            elif entities:
                entities[-1].append((code, value))
        self.assertEqual(len(entities), 2)
        for entity in entities:
            self.assertTrue(int(next(v for c, v in entity if c == 70)) & 1)
            self.assertEqual(int(next(v for c, v in entity if c == 90)), sum(c == 10 for c, _ in entity))
        self.assertEqual(dxf_text(loops), dxf_text(slice_geometry(tube(), 0.)))

    def test_integer_cut_between_adjacent_float_heights(self):
        expected = slice_geometry(box(), 0)
        self.assertEqual(len(expected), 1)
        for bottom in (2**53, -2**53 - 2):
            with self.subTest(bottom=bottom):
                geometry = box()
                heights = geometry.meshes[0].positions[:, 1]
                heights[:] = np.where(heights < 0, bottom, bottom + 2)
                self.assertEqual(slice_geometry(geometry, bottom + 1), expected)

    def test_integer_cut_beyond_float_range(self):
        self.assertEqual(slice_geometry(box(), 10**400), [])

    def test_box_empty_and_coplanar(self):
        loop, = slice_geometry(box(), 0.)
        self.assertEqual((min(x for x,y in loop), max(x for x,y in loop)), (3., 5.))
        self.assertEqual((min(y for x,y in loop), max(y for x,y in loop)), (-4., -2.))
        self.assertEqual(slice_geometry(box(), 2.), [])
        with self.assertRaisesRegex(ValueError, 'coplanar'):
            slice_geometry(box(), 1.)

    def test_vertex_and_edge_tangency(self):
        vertices = np.array([[0,0,0], [1,1,0], [0,1,1], [-1,1,-1]])
        triangles = np.array([[0,1,2], [0,2,3], [0,3,1], [1,3,2]])
        self.assertEqual(slice_geometry(Geometry([Mesh('tetra', vertices, triangles)]), 0), [])
        vertices[1,1] = 0
        self.assertEqual(slice_geometry(Geometry([Mesh('tetra', vertices, triangles)]), 0), [])

    def test_shared_on_plane_vertices_and_open_branch(self):
        vertices = np.array([[0,-1,0], [0,1,0], [1,1,0], [0,1,1], [-1,1,0]])
        faces = np.array([[0,1,2], [0,1,3], [0,1,4]])
        with self.assertRaisesRegex(ValueError, 'branch|open'):
            slice_geometry(Geometry([Mesh('branch', vertices, faces)]), 0)
        open_mesh = Geometry([Mesh('open', np.array([[0,-1,0], [1,1,0], [0,1,1]]), np.array([[0,1,2]]))])
        with self.assertRaisesRegex(ValueError, 'branch|open'):
            slice_geometry(open_mesh, 0)

    def test_crossing_along_shared_on_plane_edge(self):
        vertices = np.array([[0,0,0], [2,0,0], [1,1,2], [1,-1,2]], float)
        faces = np.array([[0,1,2], [1,0,3], [0,2,3], [1,3,2]])
        loop, = slice_geometry(Geometry([Mesh('edge', vertices, faces)]), 0)
        self.assertEqual(set(loop), {(0., 0.), (2., 0.), (1., 2.)})

    def test_crossing_at_shared_vertex(self):
        verts = np.array([[0,0,0], [2,-1,0], [0,-1,2], [-1,1,0], [0,1,-1]], float)
        faces = np.array([[0,1,2], [0,2,3], [0,3,4], [0,4,1], [1,4,3], [1,3,2]])
        loops = slice_geometry(Geometry([Mesh('vertex', verts, faces)]), 0)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].count((0.,0.)), 1)

if __name__ == '__main__':
    unittest.main()
