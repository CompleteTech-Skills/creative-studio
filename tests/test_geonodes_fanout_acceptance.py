"""Focused acceptance checks for shared Geometry Nodes graph inputs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geonodes_contracts import validate_graph


def fanout_graph():
    return dict(
        schema_version=1, kind='geonodes-graph', seed=0,
        max_vertices=100, max_triangles=100, max_instances=100,
        nodes=[
            dict(id='cube', bl_idname='GeometryNodeMeshCube'),
            dict(id='left_transform', bl_idname='GeometryNodeTransform'),
            dict(id='right_transform', bl_idname='GeometryNodeTransform'),
            dict(id='join', bl_idname='GeometryNodeJoinGeometry'),
        ],
        links=[
            dict(from_node='cube', from_socket=0, to_node='left_transform', to_socket=0),
            dict(from_node='cube', from_socket=0, to_node='right_transform', to_socket=0),
            dict(from_node='left_transform', from_socket=0, to_node='join', to_socket=0),
            dict(from_node='right_transform', from_socket=0, to_node='join', to_socket=0),
        ],
        group_inputs=[],
        group_outputs=[dict(id='mesh', node='join', socket=0, type='geometry')],
    )


class GeonodesFanoutAcceptanceTests(unittest.TestCase):
    def test_fanout_and_join_accept_link_order_unchanged(self):
        graph = fanout_graph()
        expected_graph = deepcopy(graph)
        self.assertIs(validate_graph(graph), graph)
        self.assertEqual(graph, expected_graph)
        reversed_links = deepcopy(graph)
        reversed_links['links'].reverse()
        expected = deepcopy(reversed_links)
        self.assertIs(validate_graph(reversed_links), reversed_links)
        self.assertEqual(reversed_links, expected)

    def test_cycle_back_edge_is_rejected(self):
        graph = fanout_graph()
        graph['nodes'].append(dict(id='second_join', bl_idname='GeometryNodeJoinGeometry'))
        graph['links'].extend([
            dict(from_node='join', from_socket=0, to_node='second_join', to_socket=0),
            dict(from_node='second_join', from_socket=0, to_node='join', to_socket=0),
        ])
        with self.assertRaisesRegex(ValueError, 'cycle'):
            validate_graph(graph)

    def test_two_sources_to_ordinary_transform_input_are_rejected(self):
        graph = fanout_graph()
        graph['nodes'].append(dict(id='second_cube', bl_idname='GeometryNodeMeshCube'))
        graph['links'].append(dict(
            from_node='second_cube', from_socket=0,
            to_node='left_transform', to_socket=0,
        ))
        with self.assertRaisesRegex(ValueError, 'multiple connections'):
            validate_graph(graph)

    def test_incompatible_socket_type_is_rejected_independently(self):
        graph = fanout_graph()
        graph['links'][0]['to_socket'] = 1
        with self.assertRaisesRegex(ValueError, 'Incompatible socket types'):
            validate_graph(graph)


if __name__ == '__main__':
    unittest.main()
