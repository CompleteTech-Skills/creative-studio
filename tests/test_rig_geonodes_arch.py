"""Offline geometry checks for the staircase graph."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geonodes_contracts import LIMITS, validate_graph
from geonodes_presets_arch import parametric_staircase


class StaircaseTests(unittest.TestCase):
    def test_tread_extents_connectivity_and_serialization(self):
        args = dict(width=1.2, riser_height=.18, tread_depth=.3, step_count=5)
        graph = parametric_staircase(**args)
        self.assertIs(validate_graph(graph), graph)
        self.assertEqual(json.dumps(graph), json.dumps(parametric_staircase(**args)))
        nodes = {n['id']: n['bl_idname'] for n in graph['nodes']}
        links = graph['links']
        inputs = {(i['node'], i['socket']): i['default'] for i in graph['group_inputs']}
        output = graph['group_outputs'][0]
        join = output['node']
        self.assertEqual(nodes[join], 'GeometryNodeJoinGeometry')
        joins = [l for l in links if l['to_node'] == join and l['to_socket'] == 0]
        self.assertEqual(len(joins), args['step_count'])
        extents = []
        for link in joins:
            transform = link['from_node']
            self.assertEqual(nodes[transform], 'GeometryNodeTransform')
            sources = [l for l in links if l['to_node'] == transform and l['to_socket'] == 0]
            self.assertEqual(len(sources), 1)
            cube = sources[0]['from_node']
            self.assertEqual(nodes[cube], 'GeometryNodeMeshCube')
            size = inputs[cube, 0]
            center = inputs[transform, 1]
            # Convert Blender (x, y, z) back to canonical (x, z, -y).
            lo = [center[i] - size[i] / 2 for i in range(3)]
            hi = [center[i] + size[i] / 2 for i in range(3)]
            extents.append(((lo[0], lo[2], -hi[1]), (hi[0], hi[2], -lo[1])))
        for index, (lo, hi) in enumerate(extents):
            for actual, expected in zip(lo, (-.6, index * .18, index * .3)):
                self.assertAlmostEqual(actual, expected)
            for actual, expected in zip(hi, (.6, (index + 1) * .18, (index + 1) * .3)):
                self.assertAlmostEqual(actual, expected)
            if index:
                self.assertAlmostEqual(extents[index - 1][1][2], lo[2])
                self.assertAlmostEqual(extents[index - 1][1][1], lo[1])

    def test_invalid_dimensions_and_counts(self):
        for key in ('width', 'riser_height', 'tread_depth'):
            for value in (0, -1, True, float('nan'), float('inf'), 10**400, 1000001):
                with self.subTest(key=key, value=str(value)), self.assertRaises(ValueError):
                    parametric_staircase(**{key: value})
        for value in (0, -1, True, 1.5, '2', 10**400):
            with self.subTest(count=str(value)), self.assertRaises(ValueError):
                parametric_staircase(step_count=value)
        with self.assertRaises(ValueError):
            parametric_staircase(step_count=2, riser_height=1000000)

    def test_size_boundary_and_preflight(self):
        maximum = min((LIMITS['nodes'] - 1) // 2, LIMITS['links'] // 2,
                      LIMITS['group_inputs'] // 2, LIMITS['max_vertices'] // 8,
                      LIMITS['max_triangles'] // 12)
        graph = parametric_staircase(step_count=maximum)
        self.assertEqual(len(graph['group_inputs']), maximum * 2)
        with patch('geonodes_presets_arch.validate_graph') as validate:
            with self.assertRaises(ValueError):
                parametric_staircase(step_count=maximum + 1)
            validate.assert_not_called()
        for field in ('nodes', 'links', 'group_inputs', 'group_outputs', 'max_vertices', 'max_triangles', 'max_instances'):
            with self.subTest(field=field), patch.dict(LIMITS, {field: 0}), self.assertRaises(ValueError):
                parametric_staircase()


if __name__ == '__main__':
    unittest.main()
