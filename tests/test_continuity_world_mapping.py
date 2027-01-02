"""Synthetic continuity-to-Scene3D world mapping regressions."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

from continuity_test_helpers import pointer, sample
from continuity_world_mapping import map_link_world


def scene(name, root_translation, root_rotation, child_name, child_translation, *, visible=True):
    value = json.loads((ROOT / 'examples/scene3d-contracts/example-scene.json').read_text())
    value['id'] = name
    root, child = deepcopy(value['nodes'][0]), deepcopy(value['nodes'][1])
    root['transform'] = dict(translation=root_translation, rotation=root_rotation, scale=[1, 1, 1])
    child.update(id='character-node', name=child_name, type='locator', parent='root',
                 transform=dict(translation=child_translation, rotation=[0, 0, 0, 1], scale=[1, 1, 1]),
                 visible=visible)
    value['nodes'] = [root, child]
    value['cameras'] = []
    return value


def fixtures(*, visible=True):
    outgoing = scene('scene-out', [1, 0, 0], [0, 0, 0, 1], 'old-name', [1, 3, 0], visible=visible)
    # A different local origin and a quarter turn on the parent preserve world [2, 3, 0].
    incoming = scene('scene-in', [4, 0, 0], [0, 0, 0.7071067811865475, 0.7071067811865476],
                     'renamed-character', [3, 2, 0], visible=visible)
    out_entity = sample('entity')
    out_entity.update(entity_id='entity-out', world_id='world', shot_instance_ids=['instance-out'])
    in_entity = deepcopy(out_entity)
    in_entity.update(entity_id='entity-in', shot_instance_ids=['instance-in'])
    link = sample('link')
    link.update(outgoing_shot_id='shot-out', incoming_shot_id='shot-in',
                entity_mapping={'entity-out': 'entity-in'},
                scene_mapping=dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
    link['outgoing']['world_id'] = 'world'
    link['incoming']['world_id'] = 'world'
    out_bindings = [dict(entity_id='entity-out', instance_id='instance-out', shot_id='shot-out',
                         node_id='character-node', physically_present=True)]
    in_bindings = [dict(entity_id='entity-in', instance_id='instance-in', shot_id='shot-in',
                        node_id='character-node', physically_present=True)]
    return [out_entity], [in_entity], link, outgoing, incoming, out_bindings, in_bindings


class ContinuityWorldMappingTests(unittest.TestCase):
    def call_mapping(self, data, **kwargs):
        out_entities, in_entities, link, out_scene, in_scene, out_bindings, in_bindings = data
        return map_link_world(out_entities + in_entities, link, out_scene, in_scene, out_bindings, in_bindings,
                              outgoing_source=pointer('out-scene.json', kind='scene3d-scene', identity='scene-out'),
                              incoming_source=pointer('in-scene.json', kind='scene3d-scene', identity='scene-in'),
                              **kwargs)

    def test_evaluated_world_placement_survives_node_rename_origin_and_parent_rotation(self):
        report = self.call_mapping(fixtures())
        placement = report['placements'][0]
        self.assertEqual(placement['outgoing']['position'], [2.0, 3.0, 0.0])
        for actual, expected in zip(placement['incoming']['position'], [2.0, 3.0, 0.0]):
            self.assertAlmostEqual(actual, expected, places=8)
        self.assertFalse(report['diagnostics'])
        self.assertEqual(placement['outgoing']['source']['id'], 'scene-out')
        self.assertEqual(placement['incoming']['source']['id'], 'scene-in')

    def test_visibility_does_not_change_physical_presence_or_world_placement(self):
        data = fixtures(visible=False)
        report = self.call_mapping(data)
        placement = report['placements'][0]
        self.assertTrue(placement['outgoing']['physically_present'])
        self.assertFalse(placement['outgoing']['visible'])
        self.assertEqual(placement['outgoing']['position'], [2.0, 3.0, 0.0])

    def test_duplicate_instance_assignment_is_diagnostic(self):
        data = fixtures()
        data[5].append(deepcopy(data[5][0]))
        report = self.call_mapping(data)
        self.assertIn('duplicate_instance_assignment', [item['code'] for item in report['diagnostics']])
        data = fixtures()
        data[0][0]['shot_instance_ids'].append('instance-out-2')
        data[5].append(dict(entity_id='entity-out', instance_id='instance-out-2', shot_id='shot-out',
                            node_id='character-node', physically_present=True))
        report = self.call_mapping(data)
        self.assertIn('ambiguous_instance_assignment', [item['code'] for item in report['diagnostics']])

    def test_unmapped_location_and_unexplained_displacement_are_diagnostic(self):
        data = fixtures()
        # Move the mapped incoming node away from its outgoing world placement.
        data[4]['nodes'][1]['transform']['translation'] = [8, 2, 0]
        report = self.call_mapping(data)
        codes = [item['code'] for item in report['diagnostics']]
        self.assertIn('unexplained_displacement', codes)
        data = fixtures()
        data[2]['entity_mapping'] = {}
        report = self.call_mapping(data)
        self.assertIn('unmapped_location', [item['code'] for item in report['diagnostics']])
        data = fixtures()
        data[5][0]['node_id'] = 'missing-node'
        report = self.call_mapping(data)
        self.assertIn('unmapped_location', [item['code'] for item in report['diagnostics']])

    def test_incompatible_worlds_pixels_and_unfaithful_transform_fail(self):
        data = fixtures()
        data[1][0]['world_id'] = 'other-world'
        with self.assertRaises(ValueError):
            self.call_mapping(data)
        data = fixtures()
        # Scene coordinates are canonical meters; pixel records cannot be coerced.
        data[3]['coordinate_system'] = {'unit': 'pixel'}
        with self.assertRaises(ValueError):
            self.call_mapping(data)
        data = fixtures()
        # A singular transform cannot be faithfully represented as a placement.
        data[4]['nodes'][0]['transform']['scale'] = [1, 1, 1e-12]
        with self.assertRaises(ValueError):
            self.call_mapping(data)


if __name__ == '__main__':
    unittest.main()
