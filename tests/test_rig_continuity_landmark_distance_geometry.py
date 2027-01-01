"""Regression for measured distances between imported GLB landmark vertices."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from continuity_inspection import inspect_asset
from rig_gltf import GltfBuilder


def source_pointer(root, path):
    return {
        'id': 'triangle-fixture',
        'version': '1.0.0',
        'path': path.relative_to(root).as_posix(),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'kind': 'mesh',
    }


def triangle_glb(root):
    builder = GltfBuilder()
    positions = builder.accessor(
        [[0, 0, 0], [3, 0, 0], [0, 4, 0]], 'VEC3', bounds=True
    )
    indices = builder.accessor([0, 1, 2], 'SCALAR', component=5123)
    builder.json.update(
        meshes=[{'primitives': [{'attributes': {'POSITION': positions}, 'indices': indices}]}],
        nodes=[{'translation': [7, -2, 1], 'children': [1]}, {'mesh': 0}],
        scenes=[{'nodes': [0]}],
    )
    path = root / 'measured-triangle.glb'
    builder.write(path)
    return path


class LandmarkDistanceGeometryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_measures_world_vertices_and_distance_against_known_height(self):
        path = triangle_glb(self.root)
        original = path.read_bytes()
        mesh_id = 'mesh-1-0'
        landmarks = {
            'base': {'mesh_id': mesh_id, 'vertex_index': 0},
            'corner': {'mesh_id': mesh_id, 'vertex_index': 1},
            'top': {'mesh_id': mesh_id, 'vertex_index': 2},
        }
        receipt = inspect_asset(
            self.root,
            source_pointer(self.root, path),
            landmarks=landmarks,
            distances={
                'diagonal': ['corner', 'top'],
                'reverse_diagonal': ['top', 'corner'],
                'zero': ['corner', 'corner'],
            },
        )['inspection']

        measured = receipt['measurements']
        self.assertEqual(measured['landmarks']['base']['position_m'], [7.0, -2.0, 1.0])
        self.assertEqual(measured['landmarks']['corner']['position_m'], [10.0, -2.0, 1.0])
        self.assertEqual(measured['landmarks']['top']['position_m'], [7.0, 2.0, 1.0])
        # Independent 3-4-5 calculation and known four-meter triangle height.
        self.assertEqual(3 ** 2 + 4 ** 2, 5 ** 2)
        self.assertEqual(measured['distances']['diagonal']['distance_m'], 5.0)
        self.assertEqual(measured['distances']['diagonal']['relative_to_height'], 5.0 / 4.0)
        self.assertEqual(measured['distances']['reverse_diagonal']['distance_m'], 5.0)
        self.assertEqual(measured['distances']['zero']['distance_m'], 0.0)
        self.assertEqual(path.read_bytes(), original)

        with self.assertRaisesRegex(ValueError, 'vertex does not exist'):
            inspect_asset(
                self.root,
                source_pointer(self.root, path),
                landmarks={'missing_vertex': {'mesh_id': mesh_id, 'vertex_index': 3}},
                distances={},
            )
        with self.assertRaisesRegex(ValueError, 'distance must bind two declared'):
            inspect_asset(
                self.root,
                source_pointer(self.root, path),
                landmarks={'base': {'mesh_id': mesh_id, 'vertex_index': 0}},
                distances={'undeclared': ['base', 'not_declared']},
            )


if __name__ == '__main__':
    unittest.main()
