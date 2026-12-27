"""PLY files are written by hand here so the reader is not judged by its own writer."""
from pathlib import Path
import os
import random
import struct
import sys
import tempfile
import time
import tracemalloc
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import model3d_ply
from model3d_contracts import LIMITS
from model3d_ply import parse_ply, read_ply, serialize_ply, with_face_colors, write_ply
from model3d_topology import clean_mesh
from rig_errors import RigError
from rig_models import Geometry, Mesh, validate_geometry

XYZ = ['property float x', 'property float y', 'property float z']
FACE = 'property list uchar int vertex_indices'
SQUARE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]


def header(*lines, encoding='ascii'):
    return ('\n'.join(['ply', 'format %s 1.0' % encoding, *lines, 'end_header']) + '\n').encode()


def ascii_file(vertices, faces=(), vertex=XYZ, face=(FACE,)):
    lines = ['element vertex %d' % len(vertices), *vertex]
    if faces:
        lines += ['element face %d' % len(faces), *face]
    rows = [' '.join(map(str, row)) for row in [*vertices, *([len(f), *f] for f in faces)]]
    return header(*lines) + ('\n'.join(rows) + '\n').encode()


def binary_file(vertices, faces):
    head = header('element vertex %d' % len(vertices), *XYZ, 'element face %d' % len(faces), FACE,
                  encoding='binary_little_endian')
    return (head + b''.join(struct.pack('<3f', *v) for v in vertices)
            + b''.join(struct.pack('<B%di' % len(f), len(f), *f) for f in faces))


def sample():
    """A closed tetrahedron whose doubles do not fit in float32."""
    positions = np.array([[.1, 0, 0], [1/3, 1e-9, 0], [0, 1.7, 0], [0, 0, 1e5/7]])
    normals = np.array([[1, 2, 3], [-1, 0, 0], [0, .6, .8], [3, -1, 7.]])
    colors = np.array([[1, 0, 0, 1], [0, 1, 0, .2], [0, 0, 1, 0], [1, 1, 1, 1.]])
    return Mesh('scan', positions, np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]), 0,
                dict(NORMAL=normals/np.linalg.norm(normals, axis=1, keepdims=True), COLOR_0=colors,
                     TEXCOORD_0=np.array([[0, 0], [1, .25], [.5, 1], [2, -3.]])), name='scan')


class PlyCase(unittest.TestCase):
    def refuse(self, code, call, *args, **options):
        with self.assertRaises(RigError) as caught:
            call(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception)


class ReadTests(PlyCase):
    def test_ascii_mesh_reaches_canonical_geometry(self):
        rows = [[0, 0, 0, 0, 0, 2, 255, 0, 0, 51, 0, 0], [1, 0, 0, 0, 0, 1, 0, 255, 0, 255, 1, 0],
                [0, 1, 0, 0, 0, 1, 0, 0, 255, 0, 0, 1]]
        vertex = XYZ + ['property float ' + n for n in ('nx', 'ny', 'nz')]
        vertex += ['property uchar ' + n for n in ('red', 'green', 'blue', 'alpha')] + ['property float s', 'property float t']
        model = parse_ply(ascii_file(rows, [[0, 1, 2]], vertex), name='My scan')
        geometry = model.geometry()
        validate_geometry(geometry)
        mesh = geometry.meshes[0]
        self.assertEqual((mesh.id, mesh.name, model.encoding, model.ignored), ('my-scan', 'My scan', 'ascii', []))
        np.testing.assert_array_equal(mesh.positions, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        np.testing.assert_array_equal(mesh.triangles, [[0, 1, 2]])
        np.testing.assert_array_equal(mesh.attributes['NORMAL'], [[0, 0, 1]]*3)
        np.testing.assert_array_equal(mesh.attributes['COLOR_0'], [[1, 0, 0, .2], [0, 1, 0, 1], [0, 0, 1, 0]])
        # PLY's v axis points up from the bottom; the native one points down from the top.
        np.testing.assert_array_equal(mesh.attributes['TEXCOORD_0'], [[0, 1], [1, 1], [0, 0]])

    def test_color_encoding_is_explicit(self):
        vertex = XYZ + ['property uchar ' + n for n in ('red', 'green', 'blue')]
        payload = ascii_file([[0, 0, 0, 128, 10, 255]], vertex=vertex)
        srgb = parse_ply(payload).mesh.attributes['COLOR_0'][0]
        np.testing.assert_allclose(srgb, [.21586050, .00303527, 1, 1], atol=1e-8)
        linear = parse_ply(payload, color_encoding='linear').mesh.attributes['COLOR_0'][0]
        np.testing.assert_array_equal(linear, [128/255, 10/255, 1, 1])
        self.refuse('MODEL3D_PLY_COLOR', parse_ply, payload, color_encoding='display')

    def test_every_scalar_type_and_both_names(self):
        for old, new, code in (('char', 'int8', 'b'), ('uchar', 'uint8', 'B'), ('short', 'int16', 'h'),
                               ('ushort', 'uint16', 'H'), ('int', 'int32', 'i'), ('uint', 'uint32', 'I'),
                               ('float', 'float32', 'f'), ('double', 'float64', 'd')):
            for name in (old, new):
                with self.subTest(name):
                    head = header('element vertex 2', *('property %s %s' % (name, axis) for axis in 'xyz'),
                                  encoding='binary_little_endian')
                    model = parse_ply(head + struct.pack('<6' + code, 1, 2, 3, 4, 5, 6))
                    np.testing.assert_array_equal(model.mesh.positions, [[1, 2, 3], [4, 5, 6]])

    def test_wide_colors(self):
        for kind, code, values, expected in (('ushort', 'H', (65535, 0, 13107), (1, 0, .2)),
                                             ('float', 'f', (1, 0, .5), (1, 0, .5))):
            head = header('element vertex 1', *XYZ, *('property %s %s' % (kind, n) for n in ('red', 'green', 'blue')),
                          encoding='binary_little_endian')
            payload = head + struct.pack('<3f3' + code, 0, 0, 0, *values)
            color = parse_ply(payload, color_encoding='linear').mesh.attributes['COLOR_0'][0]
            np.testing.assert_allclose(color, [*expected, 1], atol=1e-12)
        self.refuse('MODEL3D_PLY_COLOR', parse_ply, head + struct.pack('<6f', 0, 0, 0, 0, 0, 1.5))

    def test_unused_data_is_skipped_and_reported(self):
        lines = ['comment made elsewhere \xe9', 'element vertex 3', 'property uchar flag', *XYZ,
                 'property double quality', 'element face 1', 'property uchar kind', FACE,
                 'property list uchar float texcoord', 'element edge 2', 'property int a',
                 'property list ushort short tags', 'obj_info done']
        text = header(*lines) + (b'7 0 0 0 nan\n7 1 0 0 1\n7 0 1 0 1\n9 3 0 1 2 6 0 0 1 0 0 1\n'
                                 b'5 0\n6 2 8 9\n')
        binary = header(*lines, encoding='binary_little_endian')
        for v in SQUARE[0], SQUARE[1], SQUARE[3]:
            binary += struct.pack('<B3fd', 7, *v, float('nan'))
        binary += struct.pack('<BB3iB6f', 9, 3, 0, 1, 2, 6, 0, 0, 1, 0, 0, 1)
        binary += struct.pack('<iHiH2h', 5, 0, 6, 2, 8, 9)
        for payload in (text, binary):
            model = parse_ply(payload)
            np.testing.assert_array_equal(model.mesh.triangles, [[0, 1, 2]])
            np.testing.assert_array_equal(model.mesh.positions, [SQUARE[0], SQUARE[1], SQUARE[3]])
            self.assertEqual(model.ignored, ['vertex.flag', 'vertex.quality', 'face.kind', 'face.texcoord',
                                             'edge.a', 'edge.tags'])

    def test_windows_line_endings(self):
        text = ascii_file(SQUARE, [[0, 1, 2]]).replace(b'\n', b'\r\n')
        np.testing.assert_array_equal(parse_ply(text).mesh.positions, SQUARE)
        binary = binary_file(SQUARE, [[0, 1, 2]])
        end = binary.index(b'end_header\n') + len(b'end_header\n')
        model = parse_ply(binary[:end].replace(b'\n', b'\r\n') + binary[end:])
        np.testing.assert_array_equal(model.mesh.positions, SQUARE)

    def test_faces_before_vertices(self):
        payload = header('element face 1', FACE, 'element vertex 3', *XYZ) + b'3 2 1 0\n0 0 0\n1 0 0\n0 1 0\n'
        np.testing.assert_array_equal(parse_ply(payload).mesh.triangles, [[2, 1, 0]])

    def test_point_cloud_is_not_presented_as_a_mesh(self):
        for payload in (ascii_file(SQUARE), header('element vertex 1', *XYZ, 'element face 0', FACE) + b'1 2 3\n'):
            model = parse_ply(payload)
            self.assertTrue(model.is_point_cloud)
            self.assertEqual(model.mesh.triangles.shape, (0, 3))
            self.refuse('MODEL3D_PLY_POINT_CLOUD', model.geometry)

    def test_zero_normals_mean_none_only_when_all_are_zero(self):
        vertex = XYZ + ['property float ' + n for n in ('nx', 'ny', 'nz')]
        model = parse_ply(ascii_file([[0]*6, [1]*3+[0]*3], vertex=vertex))
        self.assertNotIn('NORMAL', model.mesh.attributes)
        self.assertEqual(model.ignored, ['vertex.nx', 'vertex.ny', 'vertex.nz'])
        self.refuse('MODEL3D_PLY_NORMAL', parse_ply, ascii_file([[0]*6, [1]*6], vertex=vertex))
        huge = parse_ply(ascii_file([[0, 0, 0, 3e38, 0, 3e38]], vertex=vertex)).mesh.attributes['NORMAL']
        np.testing.assert_allclose(huge, [[.5**.5, 0, .5**.5]], atol=1e-12)


class FaceColorTests(PlyCase):
    COLORS = ['property uchar ' + n for n in ('red', 'green', 'blue')]

    def files(self, faces, colors, vertices=SQUARE, before=('property short kind', 'property uchar blue', 'property uchar red'),
              after=('property uchar green',)):
        """The same faces as text and binary, with the channels out of order around the list."""
        lines = ['element vertex %d' % len(vertices), *XYZ, 'element face %d' % len(faces), *before, FACE, *after]
        rows = [(-7, c[2], c[0], len(f), *f, c[1]) for f, c in zip(faces, colors)]
        text = header(*lines) + b''.join(b'%g %g %g\n' % tuple(v) for v in vertices)
        text += b''.join((' '.join(map(str, row)) + '\n').encode() for row in rows)
        binary = header(*lines, encoding='binary_little_endian') + b''.join(struct.pack('<3f', *v) for v in vertices)
        return text, binary + b''.join(struct.pack('<hBBB%diB' % (len(row)-5), *row) for row in rows)

    def corners(self, model):
        mesh = model.mesh
        return mesh.positions[mesh.triangles], mesh.attributes['COLOR_0'][mesh.triangles]

    def test_neighbors_of_different_colors_stay_flat(self):
        faces, colors = [[0, 1, 2], [0, 2, 3]], [[255, 0, 0], [0, 0, 255]]
        for payload in self.files(faces, colors):
            model = parse_ply(payload)
            validate_geometry(model.geometry())
            positions, shown = self.corners(model)
            np.testing.assert_array_equal(positions, np.array(SQUARE)[faces])
            np.testing.assert_array_equal(shown, [[[1, 0, 0, 1]]*3, [[0, 0, 1, 1]]*3])
            # Only the two shared corners are copied; the originals keep their places.
            self.assertEqual((len(model.mesh.positions), model.split_vertices), (6, 2))
            np.testing.assert_array_equal(model.mesh.positions[:4], SQUARE)
            self.assertEqual(model.ignored, ['face.kind'])
            again = parse_ply(serialize_ply(model.mesh))
            np.testing.assert_array_equal(self.corners(again)[1], shown)
            self.assertEqual(again.split_vertices, 0)

    def test_equal_neighbors_share_vertices(self):
        for payload in self.files([[0, 1, 2], [0, 2, 3]], [[9, 8, 7]]*2):
            model = parse_ply(payload, color_encoding='linear')
            np.testing.assert_array_equal(model.mesh.triangles, [[0, 1, 2], [0, 2, 3]])
            np.testing.assert_array_equal(model.mesh.attributes['COLOR_0'], [[9/255, 8/255, 7/255, 1]]*4)
            self.assertEqual(model.split_vertices, 0)

    def test_polygons_of_mixed_size_and_unused_vertices(self):
        vertices = [*SQUARE, [2, .5, 0], [9, 9, 9]]
        faces, colors = [[0, 1, 2, 3], [1, 4, 2]], [[255, 0, 0], [0, 255, 0]]
        for payload in self.files(faces, colors, vertices):
            model = parse_ply(payload)
            positions, shown = self.corners(model)
            np.testing.assert_array_equal(positions, np.array(vertices, float)[[[0, 1, 2], [0, 2, 3], [1, 4, 2]]])
            np.testing.assert_array_equal(shown[:, 0], [[1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 0, 1]])
            self.assertTrue(np.all(shown == shown[:, :1]))
            np.testing.assert_array_equal(model.mesh.attributes['COLOR_0'][5], [1, 1, 1, 1])
            np.testing.assert_array_equal(model.mesh.positions[5], vertices[5])

    def test_copies_keep_normals_and_texture_coordinates(self):
        vertex = XYZ + ['property float ' + n for n in ('nx', 'ny', 'nz', 's', 't')]
        rows = [[*v, 0, 0, 1, i/4, i/8] for i, v in enumerate(SQUARE)]
        payload = header('element vertex 4', *vertex, 'element face 2', FACE, *self.COLORS, 'property uchar alpha')
        payload += ('\n'.join(' '.join(map(str, row)) for row in rows) + '\n3 0 1 2 1 2 3 0\n3 0 2 3 1 2 3 255\n').encode()
        model = parse_ply(payload)
        mesh = model.mesh
        self.assertEqual(model.split_vertices, 2)
        np.testing.assert_array_equal(mesh.attributes['COLOR_0'][mesh.triangles][:, :, 3], [[0]*3, [1]*3])
        np.testing.assert_array_equal(mesh.attributes['TEXCOORD_0'][mesh.triangles][:, :, 0]*4, [[0, 1, 2], [0, 2, 3]])
        np.testing.assert_array_equal(mesh.attributes['NORMAL'], [[0, 0, 1]]*6)

    def test_vertex_colors_win_and_bad_face_colors_are_refused(self):
        both = header('element vertex 3', *XYZ, *self.COLORS, 'element face 1', FACE, *self.COLORS)
        both += b'0 0 0 255 0 0\n1 0 0 255 0 0\n0 1 0 255 0 0\n3 0 1 2 0 255 0\n'
        model = parse_ply(both)
        np.testing.assert_array_equal(model.mesh.attributes['COLOR_0'], [[1, 0, 0, 1]]*3)
        self.assertEqual(model.ignored, ['face.red', 'face.green', 'face.blue'])
        good = header('element vertex 3', *XYZ, 'element face 1', FACE, *self.COLORS) + b'0 0 0\n1 0 0\n0 1 0\n3 0 1 2 0 255 0\n'
        parse_ply(good)
        for old, new, code in ((b'property uchar red\n', b'', 'PROPERTY'), (b'uchar red', b'int red', 'COLOR'), (b'255', b'256', 'DATA'),
                               (b'255', b'nan', 'DATA'), (b'255', b'.5', 'DATA'), (b' 255 0\n', b' 255\n', 'DATA'), (b' 255 0\n', b'\n', 'DATA'),
                               (b'uchar green', b'float green', 'COLOR')):
            with self.subTest(new):
                self.refuse('MODEL3D_PLY_' + code, parse_ply, good.replace(old, new, 1))

    def test_exported_face_colors_reach_vertices(self):
        mesh = Mesh('square', np.array(SQUARE, float), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
        colored = with_face_colors(mesh, np.array([[1., 0, 0], [0, 0, 1]]))
        payload = serialize_ply(colored)
        self.assertLess(payload.index(b'property uchar red'), payload.index(b'element face'))
        positions, shown = self.corners(parse_ply(payload))
        np.testing.assert_array_equal(positions, np.array(SQUARE)[mesh.triangles])
        np.testing.assert_array_equal(shown, [[[1, 0, 0, 1]]*3, [[0, 0, 1, 1]]*3])
        self.assertEqual((len(mesh.positions), mesh.attributes), (4, {}))
        good = np.zeros((2, 3))
        for value, colors in ((mesh, good[:1]), (mesh, good[:, :2]), (mesh, good+2), (mesh, good*np.nan), (mesh, good.astype(int)),
                              (mesh, None), (colored, good), (Mesh('cloud', mesh.positions, np.zeros((0, 3), int)), good[:0])):
            self.refuse('MODEL3D_PLY_COLOR', with_face_colors, value, colors)
        self.refuse('MODEL3D_PLY_LIMIT', with_face_colors, mesh, np.eye(3)[:2], limits=dict(vertices=5))
        self.refuse('RIG_TRIANGLES', with_face_colors, Mesh('bad', mesh.positions, np.array([[0, 1, 4]])), good[:1])

    def test_face_color_output_memory_budget(self):
        mesh = Mesh('square', np.array(SQUARE, float), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64))
        colors = np.eye(3)[:2]
        self.refuse('RIG_LIMIT_MEMORY', with_face_colors, mesh, colors, limits=dict(memory_bytes=600))
        mesh.attributes['TEXCOORD_0'] = np.zeros((4, 2), dtype=np.float32)
        mesh.triangles = mesh.triangles.astype(np.uint16)
        for palette, count in ((colors, 6), (np.ones_like(colors), 4)):
            budget = 4 * (count * (24 + 8 + 32) + 6 * 8)
            with_face_colors(mesh, palette, limits=dict(memory_bytes=budget))
            self.refuse('RIG_LIMIT_MEMORY', with_face_colors, mesh, palette, limits=dict(memory_bytes=budget-1))

    def test_copies_count_against_the_vertex_limit(self):
        for payload in self.files([[0, 1, 2], [0, 2, 3]], [[1, 1, 1], [2, 2, 2]]):
            parse_ply(payload, limits=dict(vertices=6))
            self.refuse('MODEL3D_PLY_LIMIT', parse_ply, payload, limits=dict(vertices=5))
            for end in range(len(payload)):
                with self.assertRaises(RigError):
                    parse_ply(payload[:end])


class PolygonTests(PlyCase):
    def test_mixed_polygons_fan_in_file_order(self):
        angles = np.arange(6)*np.pi/3
        points = np.c_[np.cos(angles), np.sin(angles), np.zeros(6)].tolist()
        faces = [[0, 1, 2], [2, 3, 4, 5], [5, 4, 3], [0, 1, 2, 3, 4, 5]]
        expected = [[0, 1, 2], [2, 3, 4], [2, 4, 5], [5, 4, 3], [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]
        for payload in (ascii_file(points, faces), binary_file(points, faces)):
            np.testing.assert_array_equal(parse_ply(payload).mesh.triangles, expected)
        same = [[0, 1, 2, 3], [2, 3, 4, 5]]
        for payload in (ascii_file(points, same), binary_file(points, same)):
            np.testing.assert_array_equal(parse_ply(payload).mesh.triangles, [[0, 1, 2], [0, 2, 3], [2, 3, 4], [2, 4, 5]])

    def test_zero_area_triangles_survive_input_and_fanning(self):
        points = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]]
        for build in (ascii_file, binary_file):
            mesh = parse_ply(build(points, [[0, 0, 1], [0, 1, 2, 3]])).geometry().meshes[0]
            np.testing.assert_array_equal(mesh.triangles, [[0, 0, 1], [0, 1, 2], [0, 2, 3]])
            np.testing.assert_array_equal(clean_mesh(mesh, remove_degenerate=True).triangles, [[0, 2, 3]])

    def test_only_convex_loops_are_fanned(self):
        star = [[np.cos(a), np.sin(a), 0] for a in np.arange(5)*4*np.pi/5]
        twice = [[np.cos(a), np.sin(a), a/9] for a in np.arange(9)*4*np.pi/9]
        # Every corner and every fan triangle of an inner loop turns the same way.
        inner = [[(1+2*np.cos(a))*np.cos(a), (1+2*np.cos(a))*np.sin(a), 0] for a in np.pi+np.arange(24)*np.pi/12]
        bad = dict(inner_loop=inner, dart=[[0, 0, 0], [2, 0, 0], [.4, .4, 0], [0, 2, 0]],
                   dart_from_notch=[[.4, .4, 0], [0, 2, 0], [0, 0, 0], [2, 0, 0]],
                   bowtie=[[0, 0, 0], [1, 1, 0], [1, 0, 0], [0, 1, 0]], uneven_bowtie=[[0, 0, 0], [3, 3, 0], [3, 0, 0], [0, 1, 0]],
                   crossing_fan=[[3, 3, 0], [3, 1, 0], [2, 3, 0], [3, 2, 0], [2, 1, 0]],
                   pentagram=star, wound_twice=twice, line=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], point=[[1, 1, 1]]*4,
                   overflow=[[3e38, 0, 0], [-3e38, 0, 0], [0, 1e-30, 0], [0, -1, 0]])
        for name, points in bad.items():
            with self.subTest(name):
                self.refuse('MODEL3D_PLY_POLYGON', parse_ply, ascii_file(points, [list(range(len(points)))]))
        # Large map coordinates must not hide a concave corner in double precision.
        doubles = [line.replace('float', 'double') for line in XYZ]
        far = (np.array(bad['dart']) + [5e5, 4e6, 0]).tolist()
        self.refuse('MODEL3D_PLY_POLYGON', parse_ply, ascii_file(far, [[0, 1, 2, 3]], doubles))

    def test_translated_crossings_and_concavities(self):
        for build in (ascii_file, binary_file):
            for offset in ([0, 0, 10**7], [10**7, 0, 0]):
                for xy in ([(0, 0), (3, 3), (3, 0), (0, 1)], [(0, 0), (4, 0), (1, 1), (0, 4)]):
                    points = np.array([[x, y, 0] for x, y in xy]) + offset
                    self.refuse('MODEL3D_PLY_POLYGON', parse_ply, build(points, [[0, 1, 2, 3]]))
                parse_ply(build(np.array(SQUARE) + offset, [[0, 1, 2, 3]]))

    def test_rounding_allowance_cannot_reverse_a_fan_triangle(self):
        points = [[0, 10**7, 0], [100, 10**7+1, 0], [200, 10**7, 0],
                  [200, 10**7+100, 0], [0, 10**7+100, 0]]
        for build in (ascii_file, binary_file):
            self.refuse('MODEL3D_PLY_POLYGON', parse_ply, build(points, [list(range(5))]))

    def test_polygons_cannot_retrace_their_surface(self):
        triangle = SQUARE[:3]
        folded = [[0, 0, 0], [2, 0, 0], [1, 0, 0], [3, 0, 0], [0, 2, 0]]
        for build in (ascii_file, binary_file):
            for points, loop in ((triangle, [0, 1, 2]*2), (triangle*2, list(range(6))),
                                 (folded, list(range(5)))):
                with self.subTest(build=build.__name__, loop=loop):
                    self.refuse('MODEL3D_PLY_POLYGON', parse_ply, build(points, [loop]))

    def test_convex_loops_survive_rounding_and_slight_bending(self):
        rng = np.random.default_rng(7)
        angles = np.linspace(0, 2*np.pi, 64, endpoint=False)
        circle = np.c_[np.cos(angles), np.sin(angles), np.zeros(64)]
        for _ in range(50):
            basis, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            points = (circle*rng.uniform(.01, 10))@basis + rng.uniform(-1000, 1000, 3)
            parse_ply(binary_file(points.tolist(), [list(range(64))]))
        parse_ply(ascii_file([[0, 0, 0], [1, 0, .1], [1, 1, 0], [0, 1, .1]], [[0, 1, 2, 3]]))
        parse_ply(ascii_file([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], [[0, 1, 2, 3, 4]]))


class HostileTests(PlyCase):
    def test_malformed_headers(self):
        good = ascii_file(SQUARE, [[0, 1, 2]])
        parse_ply(good)
        edits = {
            'signature': (b'ply\n', b'plyx\n'), 'old mac': (b'ply\n', b'ply\r'), 'no format': (b'format ascii 1.0\n', b''),
            'two formats': (b'format ascii 1.0\n', b'format ascii 1.0\n'*2), 'no end': (b'end_header\n', b''),
            'extra end words': (b'end_header', b'end_header now'), 'unknown line': (b'end_header', b'material x\nend_header'),
            'blank line': (b'end_header', b'\nend_header'), 'negative count': (b'vertex 4', b'vertex -4'),
            'fraction count': (b'vertex 4', b'vertex 4.0'), 'no count': (b'vertex 4', b'vertex'), 'zero vertices': (b'vertex 4', b'vertex 0'),
            'long count': (b'vertex 4', b'vertex ' + b'9'*5000), 'unknown type': (b'float x', b'half x'),
            'duplicate property': (b'float y', b'float x'), 'duplicate element': (b'element face', b'element vertex'),
            'float list size': (b'list uchar', b'list float'), 'short list': (b'list uchar int', b'list uchar'),
            'no vertices': (b'element vertex 4\nproperty float x\nproperty float y\nproperty float z\n', b''),
            'early property': (b'element vertex', b'property int early\nelement vertex'),
            'not ascii': (b'float x', b'float \xff'), 'empty element': (b'end_header', b'element empty 1000000\nend_header'),
            'long header': (b'end_header', b'comment ' + b'x'*70000 + b'\nend_header'),
            'many elements': (b'end_header', b''.join(b'element e%d 0\nproperty int a\n' % i for i in range(70)) + b'end_header'),
            'many properties': (b'end_header', b''.join(b'property int a%d\n' % i for i in range(300)) + b'end_header'),
            'many lists': (b'end_header', b''.join(b'property list uchar int a%d\n' % i for i in range(9)) + b'end_header'),
        }
        for name, (old, new) in edits.items():
            with self.subTest(name):
                self.assertIn(old, good)
                self.refuse('MODEL3D_PLY_HEADER', parse_ply, good.replace(old, new, 1))
        for old, new in ((b'ascii 1.0', b'binary_big_endian 1.0'), (b'ascii 1.0', b'ascii 1.1'), (b'ascii 1.0', b'ascii')):
            self.refuse('MODEL3D_PLY_FORMAT', parse_ply, good.replace(old, new))
        for old, new in ((b'float z', b'float w'), (b'float z', b'float z\nproperty float nx'), (b'float z', b'float z\nproperty uchar red'),
                         (b'float z', b'float z\nproperty float s'), (b'vertex_indices', b'corners'), (b'uchar int', b'uchar float'),
                         (b'float z', b'float z\nproperty float s\nproperty float t\nproperty float u\nproperty float v'),
                         (b'float z', b'float z\nproperty list uchar int near'),
                         (b'vertex_indices', b'vertex_indices\nproperty list uchar int vertex_index')):
            self.refuse('MODEL3D_PLY_PROPERTY', parse_ply, good.replace(old, new))
        self.refuse('MODEL3D_PLY_DATA', parse_ply, good.decode())

    def test_every_shortened_file_is_refused(self):
        mixed = [[0, 1, 2, 3], [0, 1, 2]]
        files = [ascii_file(SQUARE, mixed), ascii_file(SQUARE), binary_file(SQUARE, mixed), binary_file(SQUARE, [[0, 1, 2]]*3)]
        files += [serialize_ply(sample(), encoding=encoding) for encoding in model3d_ply.ENCODINGS]
        for payload in files:
            parse_ply(payload)
            for end in range(len(payload)):
                with self.assertRaises(RigError, msg=end):
                    parse_ply(payload[:end])
        self.refuse('MODEL3D_PLY_TRUNCATED', parse_ply, files[2][:-1])
        self.refuse('MODEL3D_PLY_TRUNCATED', parse_ply, files[3][:-1])
        flagged = header('element vertex 3', *XYZ, 'element face 1', FACE, 'property int flag', encoding='binary_little_endian')
        flagged += struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0) + struct.pack('<B4i', 3, 0, 1, 2, 9)
        parse_ply(flagged)
        self.refuse('MODEL3D_PLY_TRUNCATED', parse_ply, flagged[:-1])

    def test_malformed_data(self):
        good = ascii_file(SQUARE, [[0, 1, 2]])
        for old, new in ((b'1 0 0\n', b'1 0\n'), (b'1 0 0\n', b'1 0 0 0\n'), (b'1 0 0\n', b'1 0 zero\n'), (b'1 0 0\n', b'1_0 0 0\n'),
                         (b'1 0 0\n', b'nan 0 0\n'), (b'1 0 0\n', b'inf 0 0\n'), (b'1 0 0\n', b'1e39 0 0\n'),
                         (b'1 0 0\n', b'\n1 0 0\n'), (b'1 0 0\n', b'1 0 ' + b'0'*70000 + b'\n'),
                         (b'3 0 1 2', b'3 0 1 .5'), (b'3 0 1 2', b'4 0 1 2'), (b'3 0 1 2', b'2 0 1 2'), (b'3 0 1 2', b'-1'), (b'3 0 1 2', b'nan 0 1 2'),
                         (b'3 0 1 2', b'inf 0 1 2'), (b'3 0 1 2', b'3 0 1 nan'), (b'3 0 1 2\n', b'3 0 1 2\n3 0 1 2\n')):
            with self.subTest(new[:12]):
                with self.assertRaises(RigError):
                    parse_ply(good.replace(old, new, 1))
        self.refuse('MODEL3D_PLY_DATA', parse_ply, binary_file(SQUARE, [[0, 1, 2]]) + b'\0')
        self.refuse('MODEL3D_PLY_DATA', parse_ply, binary_file([[float('nan'), 0, 0]]*3, [[0, 1, 2]]))
        signaling = binary_file(SQUARE, [[0, 1, 2]]).replace(struct.pack('<f', 1), b'\1\0\x80\x7f')
        self.refuse('MODEL3D_PLY_DATA', parse_ply, signaling)
        color = ascii_file([[0, 0, 0, 256, 0, 0]], vertex=XYZ + ['property uchar ' + n for n in ('red', 'green', 'blue')])
        self.refuse('MODEL3D_PLY_DATA', parse_ply, color)
        for make in (ascii_file, binary_file):
            for face, code in (([0, 1, 4], 'INDEX'), ([0, 1, -1], 'INDEX'), ([0, 1], 'FACE'), ([], 'FACE')):
                self.refuse('MODEL3D_PLY_' + code, parse_ply, make(SQUARE, [[0, 1, 2], face]))
                self.refuse('MODEL3D_PLY_' + code, parse_ply, make(SQUARE, [face]))
        negative = header('element vertex 3', *XYZ, 'element face 1', 'property list char int vertex_indices',
                          encoding='binary_little_endian') + bytes(36) + struct.pack('<b3i', -3, 0, 1, 2)
        self.refuse('MODEL3D_PLY_DATA', parse_ply, negative)

    def test_counts_are_refused_before_allocation(self):
        """A small file cannot make the reader reserve memory for what it claims."""
        cases = []
        for encoding in model3d_ply.ENCODINGS:
            for vertices, faces, extra, code in ((LIMITS['vertices']+1, 1, 0, 'LIMIT'), (3, LIMITS['triangles']+1, 0, 'LIMIT'),
                                                 (3, 1, LIMITS['triangles']+1, 'LIMIT'), (10**17, 1, 0, 'LIMIT'),
                                                 (LIMITS['vertices'], 1, 0, 'TRUNCATED'), (3, LIMITS['triangles'], 0, 'TRUNCATED')):
                cases.append((header('element vertex %d' % vertices, *XYZ, 'element face %d' % faces, FACE, 'element other %d' % extra,
                                     'property uchar a', encoding=encoding) + b'0 0 0\n'*6, code))
        huge_list = header('element vertex 1', *XYZ, 'element face 1', 'property list uint int vertex_indices',
                           encoding='binary_little_endian') + bytes(12)
        cases += [(huge_list + struct.pack('<I', size), 'FACE') for size in (257, 2**32-1)]
        parse_ply(ascii_file(SQUARE))
        for payload, code in cases:
            tracemalloc.start()
            try:
                self.refuse('MODEL3D_PLY_' + code, parse_ply, payload)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 2**20)

    def test_limits_apply_to_reading_and_writing(self):
        fan = [[0, 1, 2, 3]]*3
        for payload in (ascii_file(SQUARE, fan), binary_file(SQUARE, fan), binary_file(SQUARE, fan + [[0, 1, 2]])):
            parse_ply(payload, limits=dict(triangles=7))
            self.refuse('MODEL3D_PLY_LIMIT', parse_ply, payload, limits=dict(triangles=5))
            self.refuse('MODEL3D_PLY_LIMIT', parse_ply, payload, limits=dict(vertices=3))
            self.refuse('MODEL3D_PLY_LIMIT', parse_ply, payload, limits=dict(file_bytes=len(payload)-1))
            self.refuse('RIG_LIMIT_MEMORY', parse_ply, payload, limits=dict(memory_bytes=100))
        for encoding in model3d_ply.ENCODINGS:
            size = len(serialize_ply(sample(), encoding=encoding))
            serialize_ply(sample(), encoding=encoding, limits=dict(file_bytes=size))
            self.refuse('MODEL3D_PLY_LIMIT', serialize_ply, sample(), encoding=encoding, limits=dict(file_bytes=size-1))
            self.refuse('RIG_LIMIT_VERTICES', serialize_ply, sample(), encoding=encoding, limits=dict(vertices=3))
        for bad in (dict(vertices=LIMITS['vertices']+1), dict(vertices=0), dict(vertices=True), dict(vertices=2.), dict(faces=3), [1]):
            self.refuse('MODEL3D_LIMITS', parse_ply, ascii_file(SQUARE), limits=bad)

    def test_damaged_files_never_escape_the_diagnostic(self):
        rng = random.Random(802)
        seeds = [ascii_file(SQUARE, [[0, 1, 2, 3], [0, 1, 2]]), binary_file(SQUARE, [[0, 1, 2, 3], [0, 1, 2]])]
        seeds += [serialize_ply(sample(), encoding=encoding) for encoding in model3d_ply.ENCODINGS]
        seeds += FaceColorTests().files([[0, 1, 2], [0, 2, 3]], [[1, 1, 1], [2, 2, 2]])
        for _ in range(4000):
            data = bytearray(rng.choice(seeds))
            for _ in range(rng.randint(1, 4)):
                at = rng.randrange(len(data))
                data[at:at + rng.randint(0, 2)] = bytes(rng.choice((rng.randrange(256), 48, 57, 45, 10, 255)) for _ in range(rng.randint(0, 2)))
            try:
                model = parse_ply(bytes(data))
            except RigError:
                continue
            self.assertTrue(np.isfinite(model.mesh.positions).all())
            self.assertTrue(np.all((model.mesh.triangles >= 0) & (model.mesh.triangles < len(model.mesh.positions))))

    def test_many_changing_face_sizes_stay_linear(self):
        faces = [[0, 1, 2, 3], [0, 1, 2]]*30000
        started = time.perf_counter()
        self.assertEqual(len(parse_ply(binary_file(SQUARE, faces)).mesh.triangles), 90000)
        self.assertLess(time.perf_counter()-started, 20)


class WriteTests(PlyCase):
    def test_roundtrip_is_exact_in_both_encodings(self):
        original = sample()
        for encoding in model3d_ply.ENCODINGS:
            for mesh in (original, Mesh('plain', original.positions, original.triangles),
                         Mesh('cloud', original.positions, np.zeros((0, 3), dtype=np.int64), 0, original.attributes)):
                with self.subTest(encoding=encoding, mesh=mesh.id):
                    payload = serialize_ply(mesh, encoding=encoding)
                    self.assertIn(b'format ' + encoding.encode() + b' 1.0\n', payload)
                    model = parse_ply(payload)
                    self.assertEqual(model.ignored, [])
                    np.testing.assert_array_equal(model.mesh.positions, mesh.positions)
                    np.testing.assert_array_equal(model.mesh.triangles, mesh.triangles)
                    self.assertEqual(set(model.mesh.attributes), set(mesh.attributes))
                    for name, values in mesh.attributes.items():
                        np.testing.assert_array_equal(model.mesh.attributes[name], values, name)
                    self.assertEqual(serialize_ply(model.mesh, encoding=encoding), payload)
                    if mesh.id != 'cloud':
                        self.assertEqual(serialize_ply(model.geometry(), encoding=encoding), payload)

    def test_vertical_uv_flip_rounds_only_once(self):
        mesh = sample()
        uv = mesh.attributes['TEXCOORD_0']
        uv[:, 1] = [.1, .3, 1e-20, 2/3]
        expected = uv.copy()
        for encoding in model3d_ply.ENCODINGS:
            with self.subTest(encoding=encoding):
                first = parse_ply(serialize_ply(mesh, encoding=encoding)).mesh
                actual = first.attributes['TEXCOORD_0']
                np.testing.assert_array_equal(actual[:, 0], expected[:, 0])
                np.testing.assert_allclose(actual[:, 1], expected[:, 1], rtol=0, atol=1e-16)
                self.assertNotEqual(actual[0, 1], expected[0, 1])
                second = parse_ply(serialize_ply(first, encoding=encoding)).mesh
                np.testing.assert_array_equal(second.attributes['TEXCOORD_0'], actual)

    def test_every_8_bit_color_survives(self):
        steps = np.arange(256)/255
        for color_encoding in model3d_ply.COLOR_ENCODINGS:
            vertex = XYZ + ['property uchar ' + n for n in ('red', 'green', 'blue', 'alpha')]
            source = ascii_file([[0, 0, 0, i, i, i, i] for i in range(256)], vertex=vertex)
            mesh = parse_ply(source, color_encoding=color_encoding).mesh
            np.testing.assert_array_equal(mesh.attributes['COLOR_0'][:, 3], steps)
            again = parse_ply(serialize_ply(mesh, color_encoding=color_encoding), color_encoding='linear').mesh
            np.testing.assert_array_equal(again.attributes['COLOR_0'], np.repeat(steps[:, None], 4, axis=1))

    def test_written_layout_matches_the_format(self):
        mesh = Mesh('one', np.array([[1., 2, 3], [4, 5, 6], [7, 8, 10]]), np.array([[2, 0, 1]]))
        payload = serialize_ply(mesh)
        head = (b'ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty double x\nproperty double y\n'
                b'property double z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n')
        self.assertEqual(payload, head + struct.pack('<9d', 1, 2, 3, 4, 5, 6, 7, 8, 10) + struct.pack('<B3i', 3, 2, 0, 1))
        text = serialize_ply(mesh, encoding='ascii').split(b'end_header\n')[1]
        self.assertEqual(text, b'1.0 2.0 3.0\n4.0 5.0 6.0\n7.0 8.0 10.0\n3 2 0 1\n')

    def test_ascii_blocks_keep_every_row(self):
        rng = np.random.default_rng(3)
        mesh = Mesh('many', rng.normal(size=(9001, 3)), rng.integers(0, 9001, (8193, 3)))
        again = parse_ply(serialize_ply(mesh, encoding='ascii')).mesh
        np.testing.assert_array_equal(again.positions, mesh.positions)
        np.testing.assert_array_equal(again.triangles, mesh.triangles)

    def test_loss_is_refused(self):
        def geometry(**material):
            value = parse_ply(serialize_ply(sample())).geometry()
            value.materials[0].update(material)
            return value
        serialize_ply(geometry(name='renamed', alphaMode='OPAQUE'))
        tangent, second = sample(), sample()
        tangent.attributes['TANGENT'] = np.ones((4, 4))
        second.attributes['TEXCOORD_1'] = np.zeros((4, 2))
        morph = sample()
        morph.morphs['open'] = dict(POSITION=np.zeros((4, 3)))
        two = geometry()
        two.meshes.append(Mesh('other', sample().positions, sample().triangles))
        extended = geometry()
        extended.extensions_used = ['KHR_materials_sheen']
        plain = dict(metallicFactor=0., roughnessFactor=.65)
        for value in (tangent, second, morph, two, extended, geometry(pbrMetallicRoughness={}), geometry(alphaMode='BLEND'),
                      geometry(emissiveFactor=[1, 0, 0]), geometry(pbrMetallicRoughness=dict(plain, baseColorFactor=[1, 0, 0, 1]))):
            self.refuse('MODEL3D_EXPORT_LOSS', serialize_ply, value)
        self.refuse('MODEL3D_EXPORT_FORMAT', serialize_ply, None)
        self.refuse('MODEL3D_PLY_FORMAT', serialize_ply, sample(), encoding='binary_big_endian')
        self.refuse('RIG_TRIANGLES', serialize_ply, Mesh('bad', np.zeros((3, 3)), np.array([[0, 1, 3]])))
        self.refuse('RIG_TRIANGLES', serialize_ply, Mesh('bad', np.zeros((3, 3)), np.zeros(0)))
        self.refuse('RIG_VERTICES', serialize_ply, Mesh('bad', np.full((1, 3), np.nan), np.zeros((0, 3))))


class FileTests(PlyCase):
    def test_files_roundtrip_and_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'Left arm.ply'
            write_ply(path, sample())
            model = read_ply(path)
            self.assertEqual((model.mesh.id, model.mesh.name), ('left-arm', 'Left arm'))
            np.testing.assert_array_equal(model.mesh.positions, sample().positions)
            before = path.read_bytes()
            self.refuse('MODEL3D_EXPORT_EXISTS', write_ply, path, sample(), encoding='ascii')
            self.refuse('RIG_VERTICES', write_ply, Path(temporary)/'bad.ply', Mesh('bad', np.zeros((0, 3)), np.zeros((0, 3))))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual([item.name for item in Path(temporary).iterdir()], ['Left arm.ply'])
            self.refuse('MODEL3D_PLY_LIMIT', read_ply, path, limits=dict(file_bytes=len(before)-1))
            self.refuse('RIG_MISSING_ASSET', read_ply, Path(temporary)/'absent.ply')
            self.refuse('RIG_MISSING_ASSET', read_ply, Path(temporary)/'.')

    def test_missing_output_directory_raises_rig_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'missing'/'scan.ply'
            self.refuse('MODEL3D_PLY_WRITE', write_ply, path, sample())
            self.assertFalse(path.parent.exists())

    def test_a_file_that_appears_during_writing_is_kept(self):
        publish = model3d_ply._rename_no_replace

        def race(staged, path):
            path.write_bytes(b'theirs')
            publish(staged, path)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'scan.ply'
            with patch.object(model3d_ply, '_rename_no_replace', race):
                self.refuse('MODEL3D_EXPORT_EXISTS', write_ply, path, sample())
            self.assertEqual(path.read_bytes(), b'theirs')
            self.assertEqual(len(list(Path(temporary).iterdir())), 1)

    def test_an_oversized_file_is_refused_unread(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'large.ply'
            path.write_bytes(bytes(2**23))
            tracemalloc.start()
            try:
                self.refuse('MODEL3D_PLY_LIMIT', read_ply, path, limits=dict(file_bytes=2**20))
                self.assertLess(tracemalloc.get_traced_memory()[1], 2**20)
            finally:
                tracemalloc.stop()

    @unittest.skipIf(os.name == 'nt', 'Creating links needs extra rights on Windows.')
    def test_links_are_not_followed(self):
        with tempfile.TemporaryDirectory() as temporary:
            target, link = Path(temporary)/'real.ply', Path(temporary)/'link.ply'
            write_ply(target, sample())
            link.symlink_to(target)
            self.refuse('RIG_SYMLINK', read_ply, link)
            dangling = Path(temporary)/'dangling.ply'
            dangling.symlink_to(Path(temporary)/'nowhere.ply')
            self.refuse('MODEL3D_EXPORT_EXISTS', write_ply, dangling, sample())


if __name__ == '__main__':
    unittest.main()
