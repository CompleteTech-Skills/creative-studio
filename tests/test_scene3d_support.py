"""Offline geometric support-query tests over evaluated Scene3D transforms."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_errors import RigError
from scene3d_example import node
from scene3d_graph import SceneGraph
from scene3d_contracts import COORDINATES
from scene3d_support import query_support


def graph_with_meshes(specs, root_transform=None):
    """Create real SceneGraph nodes and caller-owned local triangle bindings."""
    root = node('root')
    if root_transform:
        root['transform'].update(root_transform)
    nodes = [root]
    for identifier, transform in specs:
        item = node(identifier, 'group', 'root')
        item['transform'].update(transform)
        nodes.append(item)
    scene = {
        'schema_version': 1, 'kind': 'scene3d-scene', 'id': 'support-scene',
        'version': '1.0.0', 'name': 'Support fixture', 'description': 'Support query test scene.', 'revision': 0,
        'coordinate_system': dict(COORDINATES), 'roots': ['root'], 'nodes': nodes,
        'world': {'coordinate_system': dict(COORDINATES), 'background': [0, 0, 0],
                  'exposure': 0, 'environment': None, 'metadata': {}},
        'collections': [], 'layers': [], 'cameras': [], 'lights': [], 'recipes': [],
        'dependencies': [], 'bounds': None, 'shots': [], 'continuity': [], 'metadata': {},
        'provenance': {'origin': 'procedural-fixture', 'fixture': True,
                       'tool': 'support-test', 'inputs': [], 'attribution': 'fixture',
                       'license': 'CC0-1.0'},
    }
    graph = SceneGraph(scene)
    return graph


def binding(graph, identifier, vertices, triangles):
    return {'node_id': identifier, 'world_matrix': graph.evaluate_base(identifier)['world_matrix'],
            'vertices': vertices, 'triangles': triangles}


class Scene3DSupportTests(unittest.TestCase):
    def query(self, graph, bindings, probes, distance=10, slope=60):
        return query_support(graph, probes, bindings, max_distance=distance,
                             max_slope_degrees=slope)

    def test_generated_stairs_choose_highest_surface_below_each_probe(self):
        graph = graph_with_meshes([('stairs', {})])
        vertices, triangles = [], []
        # Three tread quads as paired triangles at hand-computed heights.
        for index, height in enumerate((0.2, 0.4, 0.6)):
            x0, x1, z0, z1 = index, index + 1, 0, 1
            base = len(vertices)
            vertices.extend([[x0, height, z0], [x1, height, z0],
                             [x1, height, z1], [x0, height, z1]])
            triangles.extend([[base, base + 2, base + 1], [base, base + 3, base + 2]])
        result = self.query(graph, [binding(graph, 'stairs', vertices, triangles)],
                            [[0.5, 2, 0.5], [1.5, 2, 0.5], [2.5, 2, 0.5]])
        self.assertEqual([c['point'][1] for c in result['contacts']], [0.2, 0.4, 0.6])
        self.assertEqual([c['gap'] for c in result['contacts']], [1.8, 1.6, 1.4])

    def test_ramp_uses_evaluated_world_transform_under_parent(self):
        # Parent translates and rotates local ramp geometry. World ramp has y=x.
        graph = graph_with_meshes([('ramp', {})],
                                  root_transform={'translation': [0, 2, 0],
                                                  'rotation': [0, 0, 0, 1]})
        vertices = [[0, 0, 0], [2, 2, 0], [2, 2, 2], [0, 0, 2]]
        result = self.query(graph, [binding(graph, 'ramp', vertices, [[0, 2, 1], [0, 3, 2]])],
                            [[1, 5, 1]], slope=60)
        self.assertAlmostEqual(result['contacts'][0]['point'][1], 3.0)
        self.assertAlmostEqual(result['contacts'][0]['gap'], 2.0)
        self.assertEqual(result['contacts'][0]['node_id'], 'ramp')

    def test_bridge_over_lower_floor_returns_upper_eligible_surface(self):
        graph = graph_with_meshes([('floor', {}), ('bridge', {})])
        floor = binding(graph, 'floor', [[-2, 0, -2], [2, 0, -2], [2, 0, 2], [-2, 0, 2]],
                        [[0, 2, 1], [0, 3, 2]])
        bridge = binding(graph, 'bridge', [[-1, 3, -1], [1, 3, -1], [1, 3, 1], [-1, 3, 1]],
                         [[0, 2, 1], [0, 3, 2]])
        result = self.query(graph, [floor, bridge], [[0, 5, 0]])
        self.assertEqual(result['contacts'][0]['node_id'], 'bridge')
        self.assertEqual(result['contacts'][0]['point'], [0.0, 3.0, 0.0])

    def test_footprint_spanning_hole_reports_missing_probe_without_erasing_contacts(self):
        graph = graph_with_meshes([('deck', {})])
        vertices = [[-2, 0, -2], [-1, 0, -2], [-1, 0, 2], [-2, 0, 2],
                    [1, 0, -2], [2, 0, -2], [2, 0, 2], [1, 0, 2]]
        triangles = [[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]]
        result = self.query(graph, [binding(graph, 'deck', vertices, triangles)],
                            [[-1.5, 1, 0], [0, 1, 0], [1.5, 1, 0]])
        self.assertEqual(result['missing_support'], [1])
        self.assertIsNotNone(result['contacts'][0])
        self.assertIsNone(result['contacts'][1])
        self.assertIsNotNone(result['contacts'][2])

    def test_missing_support_and_slope_failure_are_distinct(self):
        graph = graph_with_meshes([('steep', {})])
        # Plane rises 2m over 1m: clearly steeper than the allowed 20 degrees.
        vertices = [[0, 0, 0], [1, 2, 0], [1, 2, 1], [0, 0, 1]]
        result = self.query(graph, [binding(graph, 'steep', vertices, [[0, 2, 1], [0, 3, 2]])],
                            [[0.5, 4, 0.5], [5, 4, 5]], slope=20)
        self.assertEqual(result['slope_failures'], [0])
        self.assertEqual(result['missing_support'], [1])
        self.assertIsNone(result['contacts'][0])
        self.assertIsNone(result['contacts'][1])

    def test_bounds_filter_before_triangle_work_and_shared_edge_is_stable(self):
        graph = graph_with_meshes([('mesh', {})])
        vertices = [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1],
                    [10, 0, 10], [11, 0, 10], [10, 0, 11]]
        triangles = [[0, 2, 1], [0, 3, 2], [4, 6, 5]]
        mesh = binding(graph, 'mesh', vertices, triangles)
        result = self.query(graph, [mesh], [[0.5, 1, 0.5], [20, 1, 20]])
        contact = result['contacts'][0]
        self.assertEqual(contact['face_index'], 0)  # shared diagonal ties resolve by face index
        self.assertGreater(result['stats']['bounds_rejected'], 0)
        self.assertLess(result['stats']['triangle_tests'], len(triangles) * 2)

    def test_stale_or_malformed_bindings_are_rejected(self):
        graph = graph_with_meshes([('mesh', {})])
        valid = binding(graph, 'mesh', [[0, 0, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 2]])
        stale = dict(valid, world_matrix=np.eye(4).tolist())
        stale['world_matrix'][0][3] = 10
        with self.assertRaises(RigError):
            self.query(graph, [stale], [[0, 1, 0]])
        malformed = dict(valid, triangles=[[0, 1, 99]])
        with self.assertRaises(RigError):
            self.query(graph, [malformed], [[0, 1, 0]])
        duplicate = [valid, dict(valid)]
        with self.assertRaises(RigError):
            self.query(graph, duplicate, [[0, 1, 0]])


if __name__ == '__main__':
    unittest.main()
