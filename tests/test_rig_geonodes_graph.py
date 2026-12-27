"""Offline checks for the data-only Geometry Nodes graph contract."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from jsonschema import Draft202012Validator
from geonodes_contracts import GRAPH_SCHEMA, LIMITS, validate_graph


def graph():
    return dict(schema_version=1, kind='geonodes-graph', seed=0,
                max_vertices=100, max_triangles=100, max_instances=100,
                nodes=[dict(id='cube', bl_idname='GeometryNodeMeshCube'),
                       dict(id='transform', bl_idname='GeometryNodeTransform')],
                links=[dict(from_node='cube', from_socket=0, to_node='transform', to_socket=0)],
                group_inputs=[dict(id='offset', node='transform', socket=1, type='vector', default=[0, 0, 0])],
                group_outputs=[dict(id='mesh', node='transform', socket=0, type='geometry')])


class GraphTests(unittest.TestCase):
    def rejected(self, value):
        with self.assertRaises(ValueError):
            validate_graph(value)

    def test_valid_chain_and_schema(self):
        Draft202012Validator.check_schema(GRAPH_SCHEMA)
        Draft202012Validator(GRAPH_SCHEMA).validate(graph())
        self.assertEqual(validate_graph(graph()), graph())

    def test_integral_float_socket_indices(self):
        for collection, field in (('links', 'from_socket'), ('links', 'to_socket'),
                                  ('group_inputs', 'socket'), ('group_outputs', 'socket')):
            with self.subTest(collection=collection, field=field):
                g = graph()
                g[collection][0][field] = float(g[collection][0][field])
                self.assertEqual(validate_graph(g), g)

    def test_transform_rotation_is_not_a_vector(self):
        g = graph()
        g['group_inputs'][0]['socket'] = 2
        self.rejected(g)
        g['group_inputs'][0]['socket'] = 3
        self.assertEqual(validate_graph(g), g)

    def test_duplicate_unknown_and_links(self):
        for mutate in (
            lambda g: g['nodes'].append(deepcopy(g['nodes'][0])),
            lambda g: g['nodes'][0].update(bl_idname='GeometryNodeScript'),
            lambda g: g['nodes'][0].update(bl_idname='GeometryNodeInputImage'),
            lambda g: g['links'][0].update(from_node='missing'),
            lambda g: g['links'][0].update(from_socket=1),
            lambda g: g['links'][0].update(to_socket=1),
            lambda g: g['links'][0].update(from_node='transform', to_node='cube'),
            lambda g: g['group_inputs'][0].update(type='float', default=1),
            lambda g: g['group_outputs'][0].update(socket=1),
            lambda g: g['group_inputs'].append(deepcopy(g['group_inputs'][0])),
            lambda g: g['group_inputs'][0].update(socket=0, type='geometry', default=None),
        ):
            with self.subTest(mutate=mutate):
                g = graph(); mutate(g); self.rejected(g)

    def test_two_cubes_join_in_link_order(self):
        g = graph()
        g['nodes'].extend([dict(id='second', bl_idname='GeometryNodeMeshCube'),
                           dict(id='join', bl_idname='GeometryNodeJoinGeometry')])
        g['links'][0].update(from_node='join')
        g['links'].extend(dict(from_node=node, from_socket=0, to_node='join', to_socket=0)
                          for node in ('second', 'cube'))
        expected = deepcopy(g)
        self.assertEqual(validate_graph(g), expected)

        g['group_inputs'].append(dict(id='extra', node='join', socket=0, type='geometry', default=None))
        with self.assertRaisesRegex(ValueError, 'already exposed or connected'):
            validate_graph(g)
        g['group_inputs'].pop()
        g['links'][-1].update(to_node='transform')
        with self.assertRaisesRegex(ValueError, 'multiple connections'):
            validate_graph(g)

    def test_disconnected_cycle(self):
        g = graph()
        g['nodes'] += [dict(id='a', bl_idname='GeometryNodeTransform'), dict(id='b', bl_idname='GeometryNodeTransform')]
        g['links'] += [dict(from_node='a', from_socket=0, to_node='b', to_socket=0),
                       dict(from_node='b', from_socket=0, to_node='a', to_socket=0)]
        self.rejected(g)

    def test_count_and_resource_boundaries(self):
        g = graph()
        g['nodes'] = [dict(id=f'n{i}', bl_idname='GeometryNodeTransform') for i in range(LIMITS['nodes'])]
        g['links'] = [dict(from_node=f'n{i}', from_socket=0, to_node=f'n{i+1}', to_socket=0) for i in range(LIMITS['nodes'] - 1)]
        g['group_inputs'] = []; g['group_outputs'] = []
        for field in ('max_vertices', 'max_triangles', 'max_instances'):
            g[field] = LIMITS[field]
        validate_graph(g)
        h = deepcopy(g); h['nodes'].append(dict(id='extra', bl_idname='GeometryNodeTransform')); self.rejected(h)
        for field in ('max_vertices', 'max_triangles', 'max_instances'):
            h = deepcopy(g); h[field] += 1; self.rejected(h)
            h = deepcopy(g); h[field] = 0; self.rejected(h)
        # Multiple links can target distinct sockets, making the exact link boundary reachable.
        h = graph(); h['nodes'] = [dict(id=f'n{i}', bl_idname='GeometryNodeTransform') for i in range(LIMITS['nodes'])]
        h['links'] = [dict(from_node=f'n{i}', from_socket=0, to_node=f'n{i+1}', to_socket=0) for i in range(LIMITS['links'])]
        h['group_inputs'] = []; h['group_outputs'] = []
        validate_graph(h)
        h['links'].append(deepcopy(h['links'][0])); self.rejected(h)

    def test_defaults_and_exposed_socket_rules(self):
        for change in (
            lambda g: g['group_inputs'][0].update(default=[0, float('nan'), 0]),
            lambda g: g['group_inputs'][0].update(default=[0, True, 0]),
            lambda g: g['group_inputs'][0].update(default=[0, 0]),
            lambda g: g['group_outputs'][0].update(id='offset'),
            lambda g: g['group_outputs'][0].update(node='missing'),
            lambda g: g.update(seed=-1),
            lambda g: g['nodes'][0].update(path='file.blend'),
            lambda g: g['links'].append(deepcopy(g['links'][0])),
        ):
            with self.subTest(change=change):
                g = graph(); change(g); self.rejected(g)

    def test_exposed_count_boundaries(self):
        g = graph()
        g['nodes'] = [dict(id=f'n{i}', bl_idname='GeometryNodeTransform') for i in range(LIMITS['group_inputs'])]
        g['links'] = []
        g['group_inputs'] = [dict(id=f'i{i}', node=f'n{i}', socket=1, type='vector', default=[0, 0, 0])
                             for i in range(LIMITS['group_inputs'])]
        g['group_outputs'] = [dict(id=f'o{i}', node=f'n{i}', socket=0, type='geometry')
                              for i in range(LIMITS['group_outputs'])]
        validate_graph(g)
        for field in ('group_inputs', 'group_outputs'):
            h = deepcopy(g); h[field].append(deepcopy(h[field][0])); self.rejected(h)

    def test_import_does_not_load_blender_or_numpy(self):
        script = "import sys; import geonodes_contracts; assert 'bpy' not in sys.modules and 'numpy' not in sys.modules"
        subprocess.run([sys.executable, '-c', script], cwd=str(Path(__file__).resolve().parents[1] / 'scripts'), check=True)


if __name__ == '__main__':
    unittest.main()
