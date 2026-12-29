"""Offline tests for the Scene3D transform hierarchy depth boundary."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from rig_errors import RigError
from scene3d_contracts import validate_document
from scene3d_example import node


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples' / 'scene3d-contracts'


def fixture(name):
    return json.loads((EXAMPLE / (name + '.json')).read_text())


def deep_scene(count):
    """Build a valid chain with child entries before their parent entries."""
    nodes = [node('n{}'.format(index), parent=None if index == 0 else 'n{}'.format(index - 1))
             for index in range(count)]
    nodes.reverse()
    scene = fixture('example-scene')
    scene['nodes'] = nodes
    scene['roots'] = ['n0']
    scene['cameras'] = []
    scene['dependencies'] = []
    return scene


class Scene3DGraphDepthBoundaryTests(unittest.TestCase):
    def test_parent_depth_boundary_is_order_independent_and_input_is_unchanged(self):
        # scene3d_contracts.MAX_DEPTH is 128. Hierarchy depth counts the root
        # itself, so the supported boundary contains 128 nodes.
        for count in (127, 128):
            with self.subTest(node_count=count):
                original = deep_scene(count)
                before = deepcopy(original)
                validated = validate_document(original, 'scene')
                self.assertEqual(original, before)
                self.assertEqual(len(validated['nodes']), count)

                reordered = deepcopy(original)
                reordered['nodes'].reverse()
                reordered_before = deepcopy(reordered)
                reordered_validated = validate_document(reordered, 'scene')
                self.assertEqual(reordered, reordered_before)
                self.assertEqual(len(reordered_validated['nodes']), count)

    def test_parent_depth_over_boundary_raises_structured_rig_error(self):
        original = deep_scene(129)
        before = deepcopy(original)
        with self.assertRaises(RigError) as caught:
            validate_document(original, 'scene')
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_CONTRACT')
        self.assertIn('Transform hierarchy exceeds 128 levels.', caught.exception.report['message'])
        self.assertEqual(original, before)

    def test_cycle_near_end_of_deep_chain_fails_without_mutating_input(self):
        scene = deep_scene(128)
        # Point the last node back to a late ancestor, preserving all other
        # nodes and the long valid prefix.
        target = next(item for item in scene['nodes'] if item['id'] == 'n125')
        target['parent'] = 'n127'
        before = deepcopy(scene)
        with self.assertRaises(RigError) as caught:
            validate_document(scene, 'scene')
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_CONTRACT')
        self.assertIn('Cyclic transform graph.', caught.exception.report['message'])
        self.assertEqual(scene, before)


if __name__ == '__main__':
    unittest.main()
