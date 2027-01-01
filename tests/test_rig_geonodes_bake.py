"""Offline verification of realized Geometry Nodes attribute exports."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geonodes_bake_verify import verify_round_trip
from rig_gltf import GltfBuilder, export_geometry
from rig_models import Geometry, Mesh


class GeonodesBakeRoundTripTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # Vertex 3 duplicates vertex 0 geometrically but has a distinct UV:
        # this is the seam a position-only comparison would erase.
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
        triangles = np.array([[0, 1, 2], [3, 2, 1]], dtype=np.int64)
        uv = np.array([[0, 0], [1, 0], [0, 1], [0.75, 0.25]], dtype=float)
        colors = np.array([[1, 0, 0, 0.2], [0, 1, 0, 0.4], [0, 0, 1, 0.6], [1, 1, 0, 0.8]], dtype=float)
        self.geometry = Geometry([Mesh('seamed', positions, triangles, attributes={
            'TEXCOORD_0': uv, 'COLOR_0': colors,
        })], materials=[{}])

    def path(self, name):
        return Path(self.temp.name) / name

    def export(self, geometry, name='fixture.glb'):
        target = self.path(name)
        export_geometry(geometry, target)
        return target

    def test_split_seam_and_alpha_round_trip(self):
        path = self.export(self.geometry)
        result = verify_round_trip(self.geometry, path)
        self.assertEqual(result['meshes'], 1)
        self.assertEqual(result['triangles'], 2)
        self.assertIn('TEXCOORD_0', result['channels'])
        self.assertIn('COLOR_0', result['channels'])
        self.assertLessEqual(result['max_errors']['COLOR_0'], 1 / 255 + 1e-7)

    def test_missing_color_layer_is_diagnosed_with_mesh_and_channel(self):
        mesh = self.geometry.meshes[0]
        dropped = Geometry([Mesh('seamed', mesh.positions, mesh.triangles,
                                 attributes={'TEXCOORD_0': mesh.attributes['TEXCOORD_0']})], materials=[{}])
        with self.assertRaisesRegex(ValueError, r'seamed.*COLOR_0'):
            verify_round_trip(self.geometry, self.export(dropped, 'dropped.glb'))

    def test_normalized_byte_color_accessor_round_trip(self):
        # Seed the fixture through the public exporter, then encode its color
        # channel using glTF's normalized unsigned byte representation.
        exported = self.export(self.geometry, 'float-source.glb')
        mesh = self.geometry.meshes[0]
        builder = GltfBuilder()
        position = builder.accessor(mesh.positions, 'VEC3', target=34962, bounds=True)
        uv = builder.accessor(mesh.attributes['TEXCOORD_0'], 'VEC2', target=34962)
        colors = np.rint(mesh.attributes['COLOR_0'] * 255).astype(np.uint8)
        color = builder.accessor(colors, 'VEC4', 5121, target=34962)
        builder.json['accessors'][color]['normalized'] = True
        indices = builder.accessor(mesh.triangles.ravel(), 'SCALAR', 5125, target=34963)
        builder.json['meshes'] = [dict(name='seamed', primitives=[dict(
            attributes={'POSITION': position, 'TEXCOORD_0': uv, 'COLOR_0': color},
            indices=indices, mode=4)], extras={'hatchMeshId': 'seamed'})]
        builder.json['nodes'] = [dict(name='seamed', mesh=0)]
        builder.json['scenes'] = [dict(nodes=[0])]
        quantized = self.path('byte-colors.glb')
        builder.write(quantized)
        self.assertTrue(exported.is_file())
        result = verify_round_trip(self.geometry, quantized)
        self.assertLessEqual(result['max_errors']['COLOR_0'], 1 / 255 + 1e-7)

    def test_swapped_corner_uv_values_fail_even_when_positions_are_unchanged(self):
        mesh = self.geometry.meshes[0]
        uv = mesh.attributes['TEXCOORD_0'].copy()
        uv[[0, 1]] = uv[[1, 0]]
        altered = Geometry([Mesh('seamed', mesh.positions.copy(), mesh.triangles.copy(), attributes={
            'TEXCOORD_0': uv, 'COLOR_0': mesh.attributes['COLOR_0'].copy(),
        })], materials=[{}])
        with self.assertRaisesRegex(ValueError, r'seamed.*TEXCOORD_0'):
            verify_round_trip(self.geometry, self.export(altered, 'swapped.glb'))

    def test_changed_topology_fails_with_mesh_context(self):
        mesh = self.geometry.meshes[0]
        altered = Geometry([Mesh('seamed', mesh.positions, np.array([[0, 2, 1]], dtype=np.int64),
                                 attributes=mesh.attributes)], materials=[{}])
        with self.assertRaisesRegex(ValueError, r'seamed.*topology|topology.*seamed'):
            verify_round_trip(self.geometry, self.export(altered, 'topology.glb'))


if __name__ == '__main__':
    unittest.main()
