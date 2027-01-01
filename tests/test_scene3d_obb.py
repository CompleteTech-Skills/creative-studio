"""Offline tests for Scene3D oriented box overlap queries."""
import math
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_example import node
from scene3d_graph import SceneGraph
from scene3d_obb import oriented_box, overlap


def quat(axis, angle):
    v = np.asarray(axis, dtype=float)
    v /= np.linalg.norm(v)
    return [*(v * math.sin(angle / 2)), math.cos(angle / 2)]


def make_graph(specs):
    """spec: (id, parent, translation, rotation, scale, local min, local max)."""
    values = []
    for identifier, parent, position, rotation, scale, lower, upper in specs:
        item = node(identifier, parent=parent)
        item['transform'].update(translation=list(position), rotation=list(rotation), scale=list(scale))
        item['bounds'] = dict(minimum=list(lower), maximum=list(upper))
        values.append(item)
    example = Path(__file__).resolve().parents[1] / 'examples' / 'scene3d-contracts' / 'example-scene.json'
    scene = json.loads(example.read_text())
    scene['nodes'] = values
    scene['roots'] = [n['id'] for n in values if n['parent'] is None]
    scene['cameras'] = []
    scene['dependencies'] = []
    return SceneGraph(scene)


def corners(box):
    """Independent eight-corner projection of the returned box representation."""
    center = np.asarray(box['center'], dtype=float)
    axes = np.asarray(box['axes'], dtype=float)
    half = np.asarray(box['half_extents'], dtype=float)
    return [center + sum((signs[i] * half[i] * axes[i] for i in range(3)), np.zeros(3))
            for signs in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))]


def projection_overlap(box_a, box_b, axis):
    axis = np.asarray(axis, dtype=float)
    a = np.asarray([np.dot(c, axis) for c in corners(box_a)])
    b = np.asarray([np.dot(c, axis) for c in corners(box_b)])
    return min(a.max(), b.max()) >= max(a.min(), b.min())


class Scene3DOBBTests(unittest.TestCase):
    def box(self, identifier, *, parent=None, position=(0, 0, 0), rotation=(0, 0, 0, 1),
            scale=(1, 1, 1), lower=(-1, -1, -1), upper=(1, 1, 1)):
        return (identifier, parent, position, rotation, scale, lower, upper)

    def test_slender_rotated_beams_use_obb_after_aabb_broad_phase(self):
        graph = make_graph([
            self.box('a', rotation=quat((0, 0, 1), math.pi / 4), lower=(-3, -.05, -.05), upper=(3, .05, .05)),
            self.box('b', rotation=quat((0, 0, 1), math.pi / 4), position=(0, .2, 0),
                     lower=(-3, -.05, -.05), upper=(3, .05, .05))])
        self.assertTrue(all(projection_overlap(oriented_box(graph, 'a'), oriented_box(graph, 'b'), axis)
                            for axis in np.eye(3)))  # broad AABBs overlap
        result = overlap(graph, 'a', 'b')
        self.assertFalse(result['overlaps'])
        self.assertIsNotNone(result['separating_direction'])

    def test_exact_contact_and_tolerance_are_in_meters(self):
        graph = make_graph([self.box('a'), self.box('b', position=(2, 0, 0))])
        self.assertTrue(overlap(graph, 'a', 'b')['overlaps'])
        self.assertIsNotNone(overlap(graph, 'a', 'b')['contact'])
        moved = make_graph([self.box('a'), self.box('b', position=(2.01, 0, 0))])
        self.assertFalse(overlap(moved, 'a', 'b')['overlaps'])
        self.assertTrue(overlap(moved, 'a', 'b', tolerance_m=.02)['overlaps'])

    def test_nesting_and_stable_node_order(self):
        graph = make_graph([self.box('z', lower=(-2, -2, -2), upper=(2, 2, 2)), self.box('a')])
        forward = overlap(graph, 'z', 'a')
        reverse = overlap(graph, 'a', 'z')
        self.assertTrue(forward['overlaps'])
        self.assertEqual(forward['node_ids'], ('a', 'z'))
        self.assertEqual(reverse['node_ids'], ('a', 'z'))

    def test_parent_transform_and_nonuniform_scale(self):
        graph = make_graph([
            self.box('parent', position=(10, 0, 0), rotation=quat((0, 1, 0), math.pi / 2), scale=(2, 3, 1)),
            self.box('child', parent='parent', position=(1, 0, 0), lower=(0, 0, 0), upper=(1, 2, 1)),
            self.box('other', position=(10.5, 3, -3))])
        child_box = oriented_box(graph, 'child')
        self.assertTrue(np.allclose(child_box['center'], [10.5, 3, -3]))
        self.assertTrue(overlap(graph, 'child', 'other')['overlaps'])
        self.assert_corners_match_world(graph, 'child', child_box)

    def test_reflected_world_axes_keep_their_corner_projection(self):
        class ReflectedGraph:
            _asset_bounds = {}
            _node = {'id': 'mirror', 'bounds': {'minimum': [-1, -2, -3], 'maximum': [1, 2, 3]}}

            def _nodes(self):
                return {'mirror': self._node}

            def evaluate_base(self, identifier, aggregate_bounds=False):
                return {'world_matrix': [[-2, 0, 0, 5], [0, 3, 0, 7], [0, 0, .5, 9], [0, 0, 0, 1]]}

        graph = ReflectedGraph()
        self.assert_corners_match_world(graph, 'mirror', oriented_box(graph, 'mirror'))

    def test_large_world_offset_uses_local_projection_differences(self):
        origin = 999999990
        graph = make_graph([self.box('a', position=(origin, origin, origin)),
                            self.box('b', position=(origin + 2.01, origin, origin))])
        self.assert_corners_match_world(graph, 'a', oriented_box(graph, 'a'))
        self.assert_corners_match_world(graph, 'b', oriented_box(graph, 'b'))
        self.assertFalse(overlap(graph, 'a', 'b')['overlaps'])

    def test_shear_is_identified_instead_of_approximated_as_an_obb(self):
        graph = make_graph([self.box('parent', rotation=quat((0, 0, 1), math.pi / 4), scale=(2, 1, 1)),
                            self.box('child', parent='parent', rotation=quat((0, 0, 1), math.pi / 4))])
        with self.assertRaisesRegex(ValueError, 'shear'):
            oriented_box(graph, 'child')

    def test_edge_cross_axis_separates_when_all_face_axes_overlap(self):
        # Two skew slender boxes can overlap on each box face normal while a
        # cross product of edge directions separates them.
        graph = make_graph([
            self.box('a', rotation=quat((0, 0, 1), .2688829263), lower=(-2, -.08, -.08), upper=(2, .08, .08)),
            self.box('b', position=(.5559243259, -.5634350545, -.1824415551), rotation=quat((1, 0, 0), .4607631755),
                     lower=(-2, -.08, -.08), upper=(2, .08, .08))])
        a, b = oriented_box(graph, 'a'), oriented_box(graph, 'b')
        face_axes = [*a['axes'], *b['axes']]
        self.assertTrue(all(projection_overlap(a, b, axis) for axis in face_axes))
        self.assertFalse(overlap(graph, 'a', 'b')['overlaps'])
        self.assertIsNotNone(overlap(graph, 'a', 'b')['separating_direction'])

    def assert_corners_match_world(self, graph, identifier, box):
        node = graph._nodes()[identifier]
        bounds = node['bounds']
        world = np.asarray(graph.evaluate_base(identifier, aggregate_bounds=False)['world_matrix'])
        expected = []
        for x in (bounds['minimum'][0], bounds['maximum'][0]):
            for y in (bounds['minimum'][1], bounds['maximum'][1]):
                for z in (bounds['minimum'][2], bounds['maximum'][2]):
                    expected.append((world @ np.array([x, y, z, 1.]))[:3])
        for actual in corners(box):
            self.assertLess(min(np.linalg.norm(actual - target) for target in expected), 1e-8)

    def test_obbs_match_independent_corner_projections(self):
        graph = make_graph([
            self.box('parent', position=(7, -3, 4), rotation=quat((1, 2, 3), .4), scale=(2, 3, .5)),
            self.box('child', parent='parent', position=(1, 2, -1),
                     lower=(-.5, 0, 1), upper=(2, 3, 4))])
        self.assert_corners_match_world(graph, 'child', oriented_box(graph, 'child'))


if __name__ == '__main__':
    unittest.main()
