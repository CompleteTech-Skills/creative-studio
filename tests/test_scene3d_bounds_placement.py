"""Evaluated world-bounds placement contracts for SceneGraph."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rig_errors import RigError
from scene3d_example import build_example
from scene3d_graph import SceneGraph
from scene3d_bounds_placement import align_bounds


def _scene_with_bounds():
    """Use the canonical scene contract and author small explicit box bounds."""
    import tempfile
    temporary = tempfile.TemporaryDirectory()
    bundle = build_example(Path(temporary.name) / 'source')
    scene = deepcopy(bundle['documents']['example-scene.json'])
    # The example dependency is irrelevant once these nodes own explicit bounds.
    scene['nodes'] = [node for node in scene['nodes'] if node['id'] == 'root']
    scene['nodes'][0]['bounds'] = {'minimum': [-1, -1, -1], 'maximum': [1, 1, 1]}
    scene['cameras'] = []
    scene['dependencies'] = []
    return temporary, scene


def _node(identifier, parent=None, *, bounds=None, translation=(0, 0, 0), rotation=(0, 0, 0, 1)):
    return {
        'id': identifier, 'name': identifier, 'type': 'group',
        'parent': parent, 'transform': {'translation': list(translation), 'rotation': list(rotation), 'scale': [1, 1, 1]},
        'visible': True, 'render': {'visible': True, 'cast_shadow': True, 'receive_shadow': True},
        'selectable': True, 'locked': False, 'collections': [], 'layers': [], 'constraints': [],
        'animation_bindings': [], 'material_overrides': [], 'metadata': {}, 'source': None,
        'bounds': bounds,
    }


def _add(scene, *nodes):
    scene['nodes'].extend(nodes)
    scene['roots'] = [n['id'] for n in scene['nodes'] if n['parent'] is None]
    scene['cameras'] = [n['id'] for n in scene['nodes'] if n['type'] == 'camera']
    scene['lights'] = [n['id'] for n in scene['nodes'] if n['type'] == 'light']


class Scene3DBoundsPlacementTests(unittest.TestCase):
    def graph(self, scene):
        return SceneGraph(scene, external_references={}, asset_bounds={})

    def test_aligns_selected_world_faces_with_signed_meter_offset_and_remeasures(self):
        temporary, scene = _scene_with_bounds()
        self.addCleanup(temporary.cleanup)
        scene['nodes'][0]['bounds'] = None
        _add(scene,
             _node('platform', bounds={'minimum': [-2, -1, -2], 'maximum': [2, 1, 2]}, translation=(4, 3, 0)),
             _node('prop', bounds={'minimum': [-1, -2, -1], 'maximum': [1, 2, 1]}, translation=(-5, 0, 0)))
        prop = next(node for node in scene['nodes'] if node['id'] == 'prop')
        prop['transform']['rotation'] = [0, 0, math.sqrt(0.5), math.sqrt(0.5)]
        prop['transform']['scale'] = [1.5, 0.75, 2.0]
        graph = self.graph(scene)
        before_matrix = graph.evaluate_base('prop')['world_matrix']
        result = align_bounds(graph, 'prop', 'platform', axes=('x', 'y'),
                                    moving_face='minimum', target_face='maximum',
                                    offsets=(0.25, -0.5, 0), expected_revision=0)
        after_matrix = graph.evaluate_base('prop')['world_matrix']
        for row in range(3):
            for column in range(3):
                self.assertAlmostEqual(after_matrix[row][column], before_matrix[row][column])
        moved = graph.evaluate_base('prop')['world_bounds']
        target = graph.evaluate_base('platform')['world_bounds']
        self.assertAlmostEqual(moved['minimum'][0], target['maximum'][0] + 0.25)
        self.assertAlmostEqual(moved['minimum'][1], target['maximum'][1] - 0.5)
        self.assertEqual(result['blockers'], [])
        self.assertEqual(graph.revision, 1)

    def test_center_and_maximum_faces_align(self):
        for moving_face, target_face in (('center', 'center'), ('maximum', 'minimum')):
            temporary, scene = _scene_with_bounds()
            scene['nodes'][0]['bounds'] = None
            _add(scene,
                 _node('target', bounds={'minimum': [-2, 0, 0], 'maximum': [2, 4, 2]}, translation=(3, 2, 1)),
                 _node('moving', bounds={'minimum': [-1, -3, -1], 'maximum': [1, 1, 1]}, translation=(-4, -1, 0)))
            graph = self.graph(scene)
            with self.subTest(moving_face=moving_face, target_face=target_face):
                align_bounds(graph, 'moving', 'target', axes=('x', 'y'),
                             moving_face=moving_face, target_face=target_face)
                moved = graph.evaluate_base('moving')['world_bounds']
                target = graph.evaluate_base('target')['world_bounds']
                for axis in (0, 1):
                    def face(bounds, choice, index):
                        if choice == 'minimum':
                            return bounds['minimum'][index]
                        if choice == 'maximum':
                            return bounds['maximum'][index]
                        return (bounds['minimum'][index] + bounds['maximum'][index]) / 2
                    self.assertAlmostEqual(face(moved, moving_face, axis), face(target, target_face, axis))
            temporary.cleanup()

    def test_nested_rotated_subtree_uses_evaluated_aabb_and_reports_obstacle_gaps(self):
        temporary, scene = _scene_with_bounds()
        self.addCleanup(temporary.cleanup)
        scene['nodes'][0]['bounds'] = None
        half = math.sqrt(0.5)
        _add(scene,
             _node('platform', bounds={'minimum': [-1, -1, -1], 'maximum': [1, 1, 1]}, translation=(0, 4, 0)),
             _node('assembly', translation=(3, 0, 0)),
             _node('rotated', 'assembly', bounds={'minimum': [-2, -0.5, -0.5], 'maximum': [2, 0.5, 0.5]},
                   rotation=(0, 0, half, half)),
             _node('wall', bounds={'minimum': [-0.5, -0.5, -0.5], 'maximum': [0.5, 0.5, 0.5]}, translation=(8, 0, 0)))
        graph = self.graph(scene)
        result = align_bounds(graph, 'assembly', 'platform', axes=('y',), moving_face='minimum',
                              target_face='maximum', obstacles=('wall',), clearance=5.0)
        moved = graph.evaluate_base('assembly')['world_bounds']
        target = graph.evaluate_base('platform')['world_bounds']
        self.assertAlmostEqual(moved['minimum'][1], target['maximum'][1])
        self.assertEqual(result['blockers'], [])
        self.assertAlmostEqual(result['obstacle_gaps']['wall'], math.sqrt(4.0**2 + 4.5**2))
        before, revision = graph.digest, graph.revision
        with self.assertRaises(RigError) as caught:
            align_bounds(graph, 'assembly', 'platform', axes=('y',), moving_face='minimum',
                         target_face='maximum', obstacles=('wall',), clearance=6.1,
                         expected_revision=revision)
        self.assertIn('wall', caught.exception.report['blocking_ids'])
        self.assertAlmostEqual(caught.exception.report['obstacle_gaps']['wall'], result['obstacle_gaps']['wall'])
        self.assertEqual(graph.digest, before)
        self.assertEqual(graph.revision, revision)

    def test_touching_faces_are_zero_gap_and_positive_clearance_is_enforced(self):
        temporary, scene = _scene_with_bounds()
        self.addCleanup(temporary.cleanup)
        scene['nodes'][0]['bounds'] = None
        box = {'minimum': [-1, -1, -1], 'maximum': [1, 1, 1]}
        _add(scene, _node('target', bounds=box),
             _node('moving', bounds=box, translation=(0, 3, 0)),
             _node('obstacle', bounds=box, translation=(0, 4, 0)))
        graph = self.graph(scene)
        result = align_bounds(graph, 'moving', 'target', axes=('y',), moving_face='minimum',
                                    target_face='maximum', obstacles=('obstacle',), clearance=0)
        self.assertAlmostEqual(result['obstacle_gaps']['obstacle'], 0)
        before, revision = graph.digest, graph.revision
        with self.assertRaises(RigError):
            align_bounds(graph, 'moving', 'target', axes=('y',), moving_face='minimum',
                               target_face='maximum', obstacles=('obstacle',), clearance=0.5,
                               expected_revision=revision)
        self.assertEqual(graph.digest, before)
        self.assertEqual(graph.revision, revision)

    def test_rejects_missing_bounds_self_dependent_targets_and_stale_revision_atomically(self):
        temporary, scene = _scene_with_bounds()
        self.addCleanup(temporary.cleanup)
        scene['nodes'][0]['bounds'] = None
        _add(scene, _node('group'), _node('child', 'group', bounds={'minimum': [0, 0, 0], 'maximum': [1, 1, 1]}),
             _node('unbounded'), _node('target', bounds={'minimum': [0, 0, 0], 'maximum': [1, 1, 1]}))
        graph = self.graph(scene)
        for source, target, revision in [('unbounded', 'target', 0), ('group', 'child', 0), ('child', 'target', 99)]:
            before, current = graph.digest, graph.revision
            with self.subTest(source=source, target=target, revision=revision):
                with self.assertRaises(RigError):
                    align_bounds(graph, source, target, axes=('x',), expected_revision=revision)
                self.assertEqual(graph.digest, before)
                self.assertEqual(graph.revision, current)


if __name__ == '__main__':
    unittest.main()
