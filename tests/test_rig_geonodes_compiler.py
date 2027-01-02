"""Offline compilation and validation of data-only Geometry Nodes requests."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geonodes_runner import compile_request, read_request


def graph():
    return dict(
        schema_version=1, kind='geonodes-graph', seed=41,
        max_vertices=1000, max_triangles=2000, max_instances=30,
        nodes=[
            dict(id='cube', bl_idname='GeometryNodeMeshCube'),
            dict(id='left', bl_idname='GeometryNodeTransform'),
            dict(id='right', bl_idname='GeometryNodeTransform'),
            dict(id='join', bl_idname='GeometryNodeJoinGeometry'),
        ],
        links=[
            dict(from_node='cube', from_socket=0, to_node='left', to_socket=0),
            dict(from_node='cube', from_socket=0, to_node='right', to_socket=0),
            dict(from_node='left', from_socket=0, to_node='join', to_socket=0),
            dict(from_node='right', from_socket=0, to_node='join', to_socket=0),
        ],
        group_inputs=[
            dict(id='cube_size', node='cube', socket=0, type='vector', default=[1, 1, 1]),
            dict(id='left_offset', node='left', socket=1, type='vector', default=[-2, 0, 0]),
            dict(id='right_offset', node='right', socket=1, type='vector', default=[2, 0, 0]),
        ],
        group_outputs=[dict(id='result', node='join', socket=0, type='geometry')],
    )


class GeonodesCompilerTests(unittest.TestCase):
    def test_compiles_overrides_in_dependency_order_and_round_trips(self):
        source = graph()
        before = deepcopy(source)
        request = compile_request(source, {'cube_size': [2, 3, 4], 'left_offset': [-3, 0, 0]}, output_id='result', timeout_seconds=45)
        self.assertEqual(source, before)
        self.assertEqual(request['seed'], 41)
        self.assertEqual(request['limits'], dict(max_vertices=1000, max_triangles=2000, max_instances=30))
        self.assertEqual(request['timeout_seconds'], 45)
        self.assertEqual(request['output_id'], 'result')
        self.assertEqual(request['output'], {'node': 'join', 'socket': 0, 'type': 'geometry'})
        self.assertEqual(request['parameters']['cube_size'], [2, 3, 4])
        self.assertEqual(request['parameters']['right_offset'], [2, 0, 0])
        ordered = [node['id'] for node in request['nodes']]
        self.assertLess(ordered.index('cube'), ordered.index('left'))
        self.assertLess(ordered.index('cube'), ordered.index('right'))
        self.assertLess(ordered.index('left'), ordered.index('join'))
        self.assertLess(ordered.index('right'), ordered.index('join'))
        encoded = json.dumps(request, sort_keys=True, separators=(',', ':'))
        self.assertEqual(json.dumps(compile_request(source, {'cube_size': [2, 3, 4], 'left_offset': [-3, 0, 0]}, output_id='result', timeout_seconds=45), sort_keys=True, separators=(',', ':')), encoded)
        self.assertEqual(read_request(encoded), request)
        self.assertEqual(read_request(json.loads(encoded)), request)

    def test_node_declaration_order_does_not_change_compilation(self):
        original = graph()
        shuffled = deepcopy(original)
        shuffled['nodes'].reverse()
        self.assertEqual(compile_request(original, output_id='result'), compile_request(shuffled, output_id='result'))

    def test_multi_input_order_follows_authored_link_order(self):
        first = graph()
        reversed_links = deepcopy(first)
        reversed_links['links'][-2:] = list(reversed(reversed_links['links'][-2:]))
        a = compile_request(first, output_id='result')
        b = compile_request(reversed_links, output_id='result')
        self.assertNotEqual(a, b)
        join_a = next(node for node in a['nodes'] if node['id'] == 'join')
        join_b = next(node for node in b['nodes'] if node['id'] == 'join')
        self.assertEqual([link['from_node'] for link in join_a['inputs'][0]['links']], ['left', 'right'])
        self.assertEqual([link['from_node'] for link in join_b['inputs'][0]['links']], ['right', 'left'])

    def test_rejects_bad_overrides_and_output_selection(self):
        for overrides in (
            {'unknown': 1}, {'cube_size': [1, 2]}, {'cube_size': [1, True, 3]},
            {'cube_size': [1, 2, float('inf')]}, {'left_offset': 10},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                compile_request(graph(), overrides, output_id='result')
        ambiguous = graph()
        ambiguous['group_outputs'].append(dict(id='other', node='cube', socket=0, type='geometry'))
        with self.assertRaises(ValueError):
            compile_request(ambiguous)
        with self.assertRaises(ValueError):
            compile_request(graph(), output_id='missing')

    def test_reader_revalidates_changed_limits_and_disallowed_nodes(self):
        request = compile_request(graph(), output_id='result')
        for mutate in (
            lambda value: value['limits'].update(max_vertices=1_000_001),
            lambda value: value['nodes'][0].update(bl_idname='GeometryNodeScript'),
            lambda value: value['output'].update(node='missing'),
            lambda value: value['output'].update(socket=1),
            lambda value: value['parameter_types'].update(cube_size='integer'),
            lambda value: value.update(timeout_seconds=0),
        ):
            with self.subTest(mutate=mutate):
                bad = deepcopy(request)
                mutate(bad)
                with self.assertRaises(ValueError):
                    read_request(bad)


if __name__ == '__main__':
    unittest.main()
