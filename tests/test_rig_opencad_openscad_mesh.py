import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_openscad import read_binary_stl
from model3d_interchange import export_mesh
from rig_import import load_character_model
from rig_errors import RigError


def stl(points, normal=(99., 0., 0.)):
    return b'fixture'.ljust(80, b'\0') + struct.pack('<I12fH', 1, *normal, *sum((tuple(p) for p in points), ()), 0)


class OpenSCADMeshTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'mesh.stl'
        self.points = [(10, 20, 30), (110, 20, 30), (10, 70, 230)]
        self.path.write_bytes(stl(self.points))

    def test_conversion_normals_and_glb_roundtrip(self):
        geometry = read_binary_stl(self.path, source_unit='mm')
        mesh = geometry.meshes[0]
        expected = np.array([[.01, .03, -.02], [.11, .03, -.02], [.01, .23, -.07]])
        np.testing.assert_allclose(mesh.positions, expected)
        np.testing.assert_array_equal(mesh.triangles, [[0, 1, 2]])
        cross = np.cross(expected[1] - expected[0], expected[2] - expected[0])
        normal = cross / np.linalg.norm(cross)
        np.testing.assert_allclose(mesh.attributes['NORMAL'], np.tile(normal, (3, 1)))
        export_mesh(geometry, self.root / 'out')
        loaded = load_character_model(self.root / 'out' / 'model.glb').geometry.meshes[0]
        np.testing.assert_allclose(loaded.positions[loaded.triangles[0]], expected, atol=1e-7)
        self.assertAlmostEqual(np.linalg.norm(loaded.positions[1] - loaded.positions[0]), .1, places=6)
        np.testing.assert_allclose(loaded.attributes['NORMAL'], np.tile(normal, (3, 1)), atol=1e-6)

    def test_explicit_units(self):
        with self.assertRaises(TypeError):
            read_binary_stl(self.path)
        mesh = read_binary_stl(self.path, source_unit='m').meshes[0]
        np.testing.assert_allclose(mesh.positions[0], [10, 30, -20])
        with self.assertRaises(RigError):
            read_binary_stl(self.path, source_unit='inch')

    def test_invalid_records(self):
        for data in (b'', self.path.read_bytes()[:-1], self.path.read_bytes() + b'x',
                     stl([(0, 0, 0), (1, 1, 1), (2, 2, 2)]),
                     stl([(0, 0, 0), (float('nan'), 1, 0), (0, 0, 1)]),
                     b'\0' * 80 + struct.pack('<I', 0)):
            with self.subTest(length=len(data)):
                self.path.write_bytes(data)
                with self.assertRaises(RigError):
                    read_binary_stl(self.path, source_unit='mm')

    def test_limits_before_array_allocation(self):
        for limits in ({'vertices': 2}, {'triangles': 1, 'file_bytes': 100}, {'memory_bytes': 1}):
            with self.subTest(limits=limits), patch('opencad_openscad.np.empty', side_effect=AssertionError('allocated')):
                with self.assertRaises(RigError):
                    read_binary_stl(self.path, source_unit='mm', limits=limits)
        two = self.path.read_bytes()
        self.path.write_bytes(two[:80] + struct.pack('<I', 2) + two[84:] * 2)
        with patch('opencad_openscad.np.empty', side_effect=AssertionError('allocated')):
            with self.assertRaises(RigError):
                read_binary_stl(self.path, source_unit='mm', limits={'triangles': 1})
        for bad in ({'vertices': True}, {'vertices': 0}, {'vertices': 1000001}, {'unknown': 1}):
            with self.subTest(bad=bad), self.assertRaises(RigError):
                read_binary_stl(self.path, source_unit='mm', limits=bad)
        self.path.write_bytes(b'\0' * 80 + struct.pack('<I', 0xffffffff))
        with patch('opencad_openscad.np.empty', side_effect=AssertionError('allocated')):
            with self.assertRaises(RigError):
                read_binary_stl(self.path, source_unit='mm')


if __name__ == '__main__':
    unittest.main()
