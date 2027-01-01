import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
from usd_export import export_usda


def fixture():
    points = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.],
                       [0., 0., 0.], [0., 0., 3.], [2., 0., 0.]])
    normals = np.array([[0., 0., 1.]] * 3 + [[0., 1., 0.]] * 3)
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [.25, .5], [.5, .75], [1., 1.]])
    a = Mesh('first', points, np.array([[0, 1, 2], [3, 4, 5]]),
             attributes={'NORMAL': normals, 'TEXCOORD_0': uv}, name='part-a')
    b = Mesh('second', points[:3], np.array([[2, 1, 0]]), name='part a')
    return Geometry([a, b], materials=[{}])


class UsdExportTest(unittest.TestCase):
    def test_static_mesh_and_repeatability(self):
        data = export_usda(fixture())
        self.assertEqual(data, export_usda(fixture()))
        text = data.decode('ascii')
        for expected in ['upAxis = "Y"', 'metersPerUnit = 1', 'def Xform "Root"',
                         'def Mesh "part_a"', 'def Mesh "part_a_2"',
                         'displayName = "part-a"', 'displayName = "part a"',
                         'uniform token subdivisionScheme = "none"',
                         'int[] faceVertexCounts = [3, 3]',
                         'int[] faceVertexIndices = [0, 1, 2, 3, 4, 5]',
                         'int[] faceVertexIndices = [2, 1, 0]',
                         'point3f[] points = [(0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 0), (0, 0, 3), (2, 0, 0)]',
                         'normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0)]',
                         'texCoord2f[] primvars:st = [(0, 1), (1, 1), (0, 0), (0.25, 0.5), (0.5, 0.25), (1, 0)]',
                         'interpolation = "vertex"']:
            self.assertIn(expected, text)

    def test_morphs_rejected_and_output_bounded(self):
        geometry = fixture()
        geometry.meshes[0].morphs = {'move': {'POSITION': np.zeros((6, 3))}}
        with self.assertRaisesRegex(ValueError, 'morph'):
            export_usda(geometry)
        with self.assertRaisesRegex(ValueError, 'limit'):
            export_usda(fixture(), max_bytes=80)

    def test_validation_and_byte_boundary(self):
        geometry = fixture()
        data = export_usda(geometry)
        self.assertEqual(export_usda(geometry, max_bytes=len(data)), data)
        with self.assertRaisesRegex(ValueError, 'limit'):
            export_usda(geometry, max_bytes=len(data) - 1)
        geometry.meshes[0].triangles[0, 0] = 999
        with self.assertRaises(ValueError):
            export_usda(geometry)
        with self.assertRaisesRegex(TypeError, 'animation'):
            export_usda(object())

    def test_suffix_collision_and_optional_attributes(self):
        geometry = fixture()
        geometry.meshes[0].name = 'part_a_2'
        geometry.meshes[1].name = 'part-a'
        third = Mesh('third', geometry.meshes[1].positions, np.array([[0, 1, 2]]), name='part a')
        geometry.meshes.append(third)
        text = export_usda(geometry).decode('ascii')
        self.assertIn('def Mesh "part_a_3"', text)
        self.assertEqual(text.count('normal3f[] normals'), 1)
        self.assertEqual(text.count('texCoord2f[] primvars:st'), 1)

    def test_names_and_escaping(self):
        geometry = fixture()
        geometry.meshes[0].name = '1"\\\n'
        geometry.meshes[1].name = ''
        text = export_usda(geometry).decode('ascii')
        self.assertIn('def Mesh "_1___"', text)
        self.assertIn('displayName = "1\\"\\\\\\n"', text)
        self.assertIn('def Mesh "second"', text)


if __name__ == '__main__':
    unittest.main()
