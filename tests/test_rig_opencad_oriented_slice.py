import math
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
from opencad_dxf_slice import dxf_text, slice_plane, svg_text


def z_tube(n=64):
    vertices = [(r * math.cos(2 * math.pi * i / n),
                 r * math.sin(2 * math.pi * i / n), z)
                for r in (2., 1.) for z in (-1., 1.) for i in range(n)]
    faces = []
    # Each of the four annular/cylindrical walls is closed with shared indices.
    for a, b in ((0, n), (2*n, 3*n), (0, 2*n), (n, 3*n)):
        for i in range(n):
            j = (i + 1) % n
            faces.extend(((a+i, a+j, b+j), (a+i, b+j, b+i)))
    return Geometry([Mesh('z-tube', np.asarray(vertices), np.asarray(faces))])


def rotate_geometry(geometry, rotation):
    mesh = geometry.meshes[0]
    return Geometry([Mesh('rotated-tube', np.asarray(mesh.positions) @ rotation.T,
                          mesh.triangles.copy())])


def rotation_to_normal(normal):
    source = np.array([0., 0., 1.])
    target = np.asarray(normal, dtype=float)
    target /= np.linalg.norm(target)
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis)
    cosine = np.dot(source, target)
    skew = np.array([[0., -axis[2], axis[1]],
                     [axis[2], 0., -axis[0]],
                     [-axis[1], axis[0], 0.]])
    return np.eye(3) + skew + skew @ skew * ((1 - cosine) / (sine * sine))


def dxf_rings(data):
    records = data.splitlines()
    pairs = [(int(records[i]), records[i+1]) for i in range(0, len(records), 2)]
    rings, current = [], None
    for code, value in pairs:
        if code == 0 and value == 'LWPOLYLINE':
            current = {'closed': False, 'points': []}
            rings.append(current)
        elif current is not None and code == 0:
            current = None
        elif current is not None and code == 70:
            current['closed'] = bool(int(value) & 1)
        elif current is not None and code == 10:
            current['points'].append([float(value), None])
        elif current is not None and code == 20:
            current['points'][-1][1] = float(value)
    return rings


def svg_rings(data):
    root = ET.fromstring(data)
    ns = {'s': 'http://www.w3.org/2000/svg'}
    paths = root.findall('.//s:path', ns)
    subpaths = []
    for path in paths:
        chunks = re.findall(r'M\s+([^Z]+)Z', path.attrib['d'])
        for chunk in chunks:
            values = re.findall(r'[-+0-9.eE]+', chunk)
            subpaths.append(list(zip(map(float, values[::2]), map(float, values[1::2]))))
    return subpaths


class OrientedSliceTests(unittest.TestCase):
    def assert_two_annuli(self, geometry, origin, normal):
        rings, frame = slice_plane(geometry, origin, normal)
        self.assertEqual(len(rings), 2)
        radii = sorted(math.sqrt(x*x + y*y) for ring in rings
                       for x, y in ring if abs(math.hypot(x, y) - 1) < 1e-5
                       or abs(math.hypot(x, y) - 2) < 1e-5)
        self.assertEqual(len(radii), 2 * 64)
        for radius, expected in ((r, target) for r in radii for target in (1., 2.)
                                 if abs(r-target) < 1e-5):
            self.assertLessEqual(abs(radius - expected), 1e-5)
        for ring in rings:
            self.assertGreaterEqual(len(ring), 3)
            for point in ring:
                restored = frame.unproject(*point)
                self.assertAlmostEqual(np.dot(np.asarray(restored) - origin,
                                              np.asarray(normal) / np.linalg.norm(normal)),
                                       0., places=10)
                projected = frame.project(restored)
                np.testing.assert_allclose(projected[:2], point, atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.cross(frame.u_axis, frame.v_axis), frame.normal,
                                   atol=1e-12, rtol=0)
        return rings, frame

    def test_z_and_oblique_native_plane_slices_and_svg_dxf_agree(self):
        source = z_tube()
        normal = np.array([1., 2., 3.])
        normal /= np.linalg.norm(normal)
        oblique = rotate_geometry(source, rotation_to_normal(normal))
        for geometry, plane_normal in ((source, np.array([0., 0., 1.])),
                                       (oblique, normal)):
            with self.subTest(normal=plane_normal):
                rings, frame = self.assert_two_annuli(geometry, np.zeros(3), plane_normal)
                np.testing.assert_array_equal(frame.origin, (0., 0., 0.))
                svg = svg_text(rings)
                paths = svg_rings(svg)
                entities = dxf_rings(dxf_text(rings))
                self.assertEqual(len(paths), len(entities))
                self.assertTrue(all(poly['closed'] for poly in entities))
                self.assertEqual([len(path) for path in paths],
                                 [len(poly['points']) for poly in entities])
                for path, poly in zip(paths, entities):
                    self.assertEqual(path, [tuple(p) for p in poly['points']])
                self.assertIn('width="', svg)
                self.assertIn('height="', svg)
                self.assertIn('mm', svg)
                self.assertIn('fill-rule="evenodd"', svg)
                self.assertTrue(all(path.endswith('Z') for path in
                                    re.findall(r'<path[^>]+d="([^"]+)"', svg)))

    def test_reversed_normal_reconstructs_same_plane(self):
        geometry = rotate_geometry(z_tube(), rotation_to_normal([1., 2., 3.]))
        forward, fframe = slice_plane(geometry, (0., 0., 0.), (1., 2., 3.))
        reverse, rframe = slice_plane(geometry, (0., 0., 0.), (-1., -2., -3.))
        self.assertEqual(len(forward), len(reverse))
        for rings, frame in ((forward, fframe), (reverse, rframe)):
            restored = [np.asarray(frame.unproject(*p)) for ring in rings for p in ring]
            self.assertTrue(all(abs(np.dot(p, [1, 2, 3])) < 1e-10 for p in restored))
        self.assertEqual(tuple(fframe.origin), tuple(rframe.origin))

    def test_tangent_coplanar_and_invalid_planes(self):
        geometry = z_tube()
        # A plane beyond the cap has no contour.
        self.assertEqual(slice_plane(geometry, (0., 0., 2.), (0., 0., 1.))[0], [])
        tangent = Geometry([Mesh('point-tangent',
                                 np.array([[0., 0., 0.], [1., 0., 1.],
                                           [0., 1., 1.], [-1., -1., 1.]]),
                                 np.array([[0, 2, 1], [0, 1, 3],
                                           [1, 2, 3], [2, 0, 3]]))])
        self.assertEqual(slice_plane(tangent, (0., 0., 0.), (0., 0., 1.))[0], [])
        # A plane coincident with the end cap is ambiguous under exact-plane rules.
        with self.assertRaisesRegex(ValueError, 'coplanar|ambiguous'):
            slice_plane(geometry, (0., 0., 1.), (0., 0., 1.))
        for origin, normal in (((0., 0., 0.), (0., 0., 0.)),
                               ((float('nan'), 0., 0.), (0., 0., 1.)),
                               ((0., 0., 0.), (float('inf'), 0., 1.))):
            with self.subTest(origin=origin, normal=normal):
                with self.assertRaises(ValueError):
                    slice_plane(geometry, origin, normal)


if __name__ == '__main__':
    unittest.main()
