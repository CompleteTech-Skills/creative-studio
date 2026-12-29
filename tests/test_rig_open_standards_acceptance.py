"""Offline acceptance of the PLY-to-GLB material variant pipeline."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_gltf_variants import attach_variants, read_variants
from model3d_ply import parse_ply
from rig_gltf import build_static_gltf, read_gltf
from rig_models import Geometry


class OpenStandardsAcceptanceTests(unittest.TestCase):
    def test_ply_variants_survive_glb_and_reordered_table(self):
        source = b'''ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar alpha
element face 1
property list uchar int vertex_indices
end_header
1 2 3 255 0 0 255
4 -1 2 0 128 255 128
-2 5 7 64 255 0 0
3 2 0 1
'''
        positions = np.array([[1, 2, 3], [4, -1, 2], [-2, 5, 7]])
        colors = np.array([[1, 0, 0, 1], [0, 128/255, 1, 128/255],
                           [64/255, 1, 0, 0]])
        triangles = np.array([[2, 0, 1]])
        mesh = parse_ply(source, color_encoding='linear').mesh
        np.testing.assert_array_equal(mesh.positions, positions)
        np.testing.assert_allclose(mesh.attributes['COLOR_0'], colors, atol=1e-8)
        np.testing.assert_array_equal(mesh.triangles, triangles)
        materials = [
            {'name': 'matte', 'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 1.0}},
            {'name': 'metal', 'pbrMetallicRoughness': {'metallicFactor': 1.0, 'roughnessFactor': 0.2}},
        ]
        builder = build_static_gltf(Geometry([mesh], materials))
        entries = [{'name': 'soft'}, {'name': 'shiny'}]
        assignments = [{'mesh': 0, 'primitive': 0, 'mappings': [
            {'material': 0, 'variants': [0]}, {'material': 1, 'variants': [1]}]}]
        builder.json = attach_variants(builder.json, entries, assignments)

        def verify(path, expected_entries, expected_assignments):
            doc = read_gltf(path)
            primitive = doc.json['meshes'][0]['primitives'][0]
            self.assertEqual(primitive['material'], 0)
            self.assertEqual(doc.json['materials'], materials)
            names, mappings = read_variants(doc.json)
            self.assertEqual(names, expected_entries)
            self.assertEqual(mappings, expected_assignments)
            named_materials = {names[index]['name']: mapping['material']
                               for mapping in mappings[0]['mappings']
                               for index in mapping['variants']}
            self.assertEqual(named_materials, {'soft': 0, 'shiny': 1})
            actual_positions = doc.accessor(primitive['attributes']['POSITION'])
            actual_colors = doc.accessor(primitive['attributes']['COLOR_0'])
            actual_triangles = doc.accessor(primitive['indices']).reshape(-1, 3)
            np.testing.assert_allclose(actual_positions, positions, rtol=0, atol=1e-6)
            np.testing.assert_allclose(actual_colors, colors, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(actual_triangles, triangles)
            np.testing.assert_allclose(actual_positions[actual_triangles], positions[triangles], rtol=0, atol=1e-6)
            return doc

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / 'first.glb'
            builder.write(first)
            doc = verify(first, entries, assignments)
            reordered, remapped = read_variants(doc.json)
            reordered.reverse()
            for mapping in remapped[0]['mappings']:
                mapping['variants'] = [1 - index for index in mapping['variants']]
            builder.json = attach_variants(doc.json, reordered, remapped)
            second = Path(directory) / 'reordered.glb'
            builder.write(second)
            verify(second, reordered, remapped)


if __name__ == '__main__':
    unittest.main()
