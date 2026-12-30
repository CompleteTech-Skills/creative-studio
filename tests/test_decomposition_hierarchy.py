"""Offline semantic hierarchy proposals from labeled source masks."""
import copy
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_hierarchy import suggest_hierarchies


def mask(points, size=(24, 18)):
    image = Image.new('L', size, 0)
    for x, y in points:
        image.putpixel((x, y), 255)
    return image


def component(identifier, category, parent_id=None, pivot=None):
    return {'id': identifier, 'name': identifier.replace('-', ' ').title(),
            'category': category, 'parent_id': parent_id, 'pivot': pivot,
            'attachments': [], 'notes': ['manual annotation retained']}


class DecompositionHierarchyTests(unittest.TestCase):
    def propose(self, records, masks, **kwargs):
        return suggest_hierarchies(records, masks, source_sha256='a' * 64,
                                   annotation_sha256='b' * 64, **kwargs)

    def test_head_face_parts_and_winged_quadruped_get_contact_supported_parents(self):
        records = [component('body', 'anatomy/torso'), component('head', 'anatomy/head'),
                   component('eye', 'face/eye'), component('wing', 'anatomy/wing'),
                   component('tail', 'anatomy/tail')]
        masks = {
            'body': mask({(x, y) for x in range(4, 13) for y in range(8, 14)}),
            'head': mask({(x, y) for x in range(3, 8) for y in range(4, 9)}),
            'eye': mask({(6, 5), (7, 5)}),
            'wing': mask({(x, y) for x in range(12, 19) for y in range(5, 9)}),
            'tail': mask({(x, 12) for x in range(13, 19)}),
        }
        result = self.propose(records, masks)
        by_id = {row['id']: row for row in result['components']}
        self.assertEqual(by_id['head']['proposed_parent_id'], 'body')
        self.assertEqual(by_id['eye']['proposed_parent_id'], 'head')
        self.assertEqual(by_id['wing']['proposed_parent_id'], 'body')
        self.assertEqual(by_id['tail']['proposed_parent_id'], 'body')
        self.assertTrue(result['tree_valid'])
        for item in ('head', 'eye', 'wing', 'tail'):
            self.assertTrue(by_id[item]['observations'])

    def test_mechanical_arm_and_explicit_manual_relationships_are_preserved(self):
        records = [component('chassis', 'robot/body'), component('upper-arm', 'robot/arm', 'chassis'),
                   component('forearm', 'robot/arm'), component('gripper', 'robot/hand'),
                   component('manual-hand', 'robot/hand', 'forearm', [18, 8])]
        masks = {'chassis': mask({(x, y) for x in range(2, 9) for y in range(5, 12)}),
                 'upper-arm': mask({(x, 8) for x in range(8, 13)}),
                 'forearm': mask({(x, 8) for x in range(12, 17)}),
                 'gripper': mask({(x, 8) for x in range(16, 20)}),
                 'manual-hand': mask({(20, 16), (21, 16)})}
        result = self.propose(records, masks)
        by_id = {row['id']: row for row in result['components']}
        self.assertEqual(by_id['upper-arm']['parent_id'], 'chassis')
        self.assertIsNone(by_id['upper-arm']['pivot'])
        self.assertEqual(by_id['upper-arm']['proposed_parent_id'], 'chassis')
        self.assertEqual(by_id['upper-arm']['proposed_pivot'], [8, 8])
        self.assertEqual(by_id['forearm']['proposed_parent_id'], 'upper-arm')
        self.assertEqual(by_id['gripper']['proposed_parent_id'], 'forearm')
        self.assertEqual(by_id['manual-hand']['parent_id'], 'forearm')
        self.assertEqual(by_id['manual-hand']['pivot'], [18, 8])
        self.assertEqual(by_id['manual-hand']['proposed_pivot'], [18, 8])

    def test_hyphenated_lower_arm_prefers_contacting_upper_arm_over_torso(self):
        records = [component('torso', 'robot/torso'),
                   component('upper-arm', 'robot/upper-arm'),
                   component('lower-arm', 'robot/lower-arm')]
        masks = {'torso': mask({(x, 8) for x in range(4, 13)}),
                 'upper-arm': mask({(x, 9) for x in range(9, 13)}),
                 'lower-arm': mask({(13, 8), (14, 8), (15, 8)})}
        result = self.propose(records, masks)
        lower_arm = next(row for row in result['components'] if row['id'] == 'lower-arm')
        self.assertEqual(lower_arm['proposed_parent_id'], 'upper-arm')
        self.assertFalse(lower_arm['uncertainty'])
        self.assertTrue(any(item['kind'] == 'semantic-contact' and
                            item['parent_id'] == 'upper-arm'
                            for item in lower_arm['observations']))

    def test_manual_pivot_does_not_hide_parent_contact(self):
        records = [component('body', 'anatomy/torso'),
                   component('head', 'anatomy/head', pivot=[6, 5])]
        snapshot = copy.deepcopy(records)
        masks = {'body': mask({(5, 8), (6, 8)}),
                 'head': mask({(6, 7), (6, 8)})}
        result = self.propose(records, masks)
        head = next(row for row in result['components'] if row['id'] == 'head')
        self.assertEqual(head['proposed_parent_id'], 'body')
        self.assertEqual(head['pivot'], [6, 5])
        self.assertEqual(head['proposed_pivot'], [6, 5])
        self.assertTrue(any(item['kind'] == 'semantic-contact' for item in head['observations']))
        self.assertFalse(head['uncertainty'])
        self.assertEqual(records, snapshot)

    def test_competing_parents_and_disconnected_part_remain_uncertain(self):
        records = [component('head-a', 'anatomy/head'), component('head-b', 'anatomy/head'),
                   component('eye', 'face/eye'), component('remote-tail', 'anatomy/tail')]
        masks = {'head-a': mask({(x, y) for x in range(4, 11) for y in range(5, 12)}),
                 'head-b': mask({(x, y) for x in range(10, 16) for y in range(5, 12)}),
                 'eye': mask({(10, 7), (11, 7)}),
                 'remote-tail': mask({(21, 15), (22, 15)})}
        result = self.propose(records, masks)
        by_id = {row['id']: row for row in result['components']}
        self.assertIsNone(by_id['eye']['proposed_parent_id'])
        self.assertIn('Competing parents', by_id['eye']['uncertainty'][0])
        self.assertEqual(len(by_id['eye']['observations']), 2)
        self.assertIsNone(by_id['remote-tail']['proposed_parent_id'])
        self.assertTrue(by_id['remote-tail']['uncertainty'])

    def test_potential_cycle_is_rejected_or_broken_and_tree_validated(self):
        records = [component('a', 'anatomy/torso'), component('b', 'anatomy/arm'),
                   component('c', 'anatomy/hand')]
        masks = {'a': mask({(x, 8) for x in range(3, 10)}),
                 'b': mask({(x, 8) for x in range(9, 16)}),
                 'c': mask({(x, 8) for x in range(15, 20)})}
        result = self.propose(records, masks)
        self.assertTrue(result['tree_valid'])
        parents = {row['id']: row.get('proposed_parent_id') for row in result['components']}
        for start in parents:
            seen, current = set(), start
            while current is not None:
                self.assertNotIn(current, seen)
                seen.add(current)
                current = parents.get(current)
        cycle_records = [component('head-torso', 'anatomy/head'),
                         component('eye-body', 'face/eye')]
        cycle_masks = {'head-torso': mask({(8, 8), (9, 8)}),
                       'eye-body': mask({(9, 8), (10, 8)})}
        cycle_result = self.propose(cycle_records, cycle_masks)
        cycle_rows = {row['id']: row for row in cycle_result['components']}
        self.assertTrue(cycle_result['tree_valid'])
        self.assertTrue(any(cycle_rows[item]['uncertainty'] for item in ('head-torso', 'eye-body')))

    def test_edited_mask_changes_digest_and_never_mutates_annotations_or_masks(self):
        records = [component('body', 'anatomy/torso'), component('head', 'anatomy/head')]
        masks = {'body': mask({(x, y) for x in range(4, 12) for y in range(7, 13)}),
                 'head': mask({(x, y) for x in range(5, 9) for y in range(3, 8)})}
        source = Image.new('RGBA', (24, 18), (18, 40, 77, 255))
        source.putpixel((7, 5), (210, 90, 33, 128))
        source_snapshot = source.tobytes()
        record_snapshot = copy.deepcopy(records)
        pixel_snapshot = {key: value.tobytes() for key, value in masks.items()}
        first = self.propose(records, masks)
        self.assertEqual(source.tobytes(), source_snapshot)
        self.assertEqual({key: value.tobytes() for key, value in masks.items()}, pixel_snapshot)
        masks['head'].putpixel((20, 2), 255)
        edited_snapshot = {key: value.tobytes() for key, value in masks.items()}
        second = self.propose(records, masks)
        self.assertEqual(source.tobytes(), source_snapshot)
        self.assertEqual(first['source_sha256'], 'a' * 64)
        self.assertEqual(first['annotation_sha256'], 'b' * 64)
        self.assertNotEqual(first['mask_sha256'], second['mask_sha256'])
        self.assertEqual(records, record_snapshot)
        self.assertEqual({key: value.tobytes() for key, value in masks.items()}, edited_snapshot)
        first['components'][0]['notes'].append('proposal mutation')
        self.assertEqual(records, record_snapshot)

    def test_pair_and_pixel_bounds_are_enforced(self):
        records = [component(f'part-{i}', 'anatomy/part') for i in range(3)]
        masks = {item['id']: mask({(i + 1, i + 1)}) for i, item in enumerate(records)}
        with self.assertRaises(ValueError):
            self.propose(records, masks, max_pairs=1)
        with self.assertRaises(ValueError):
            self.propose(records, masks, max_pixels=10)


if __name__ == '__main__':
    unittest.main()
