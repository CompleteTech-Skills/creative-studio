"""Non-destructive key editing for validated Animation3D clips."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_contracts import validate_contract
from animation3d_key_edit import insert_key, move_key, remove_key, replace_key
from animation3d_registry import TargetRegistry, sample_track
from animation3d_test_helpers import samples
from rig_errors import RigError
from rig_test_helpers import fixture


class Animation3DKeyEditTests(unittest.TestCase):
    def clip(self, *, track=None):
        clip = samples()['clip']
        clip['tracks'] = [deepcopy(track or clip['tracks'][0])]
        return clip

    def test_insert_boundary_and_adjacent_ticks_preserve_exact_time(self):
        clip = self.clip()
        track_id = clip['tracks'][0]['id']
        boundary = replace_key(clip, track_id, {'frame': 24},
            {'time': {'frame': 24}, 'value': [24, 0, 0], 'interpolation': 'linear'})
        adjacent = insert_key(boundary, track_id,
            {'time': {'frame': 23, 'subframe_ticks': 999999}, 'value': [23, 0, 0], 'interpolation': 'linear'})
        keys = adjacent['tracks'][0]['keys']
        self.assertEqual(keys[-2]['time'], {'frame': 23, 'subframe_ticks': 999999})
        self.assertEqual(keys[-1]['time'], {'frame': 24})
        validate_contract(adjacent)

    def test_zero_tick_encodings_collide_and_replacement_is_explicit(self):
        clip = self.clip()
        track_id = clip['tracks'][0]['id']
        with self.assertRaises(RigError):
            insert_key(clip, track_id,
                {'time': {'frame': 0, 'subframe_ticks': 0}, 'value': [3, 0, 0]})
        replaced = insert_key(clip, track_id,
            {'time': {'frame': 0, 'subframe_ticks': 0}, 'value': [3, 0, 0]}, replace=True)
        self.assertEqual(replaced['tracks'][0]['keys'][0]['value'], [3, 0, 0])
        self.assertNotIn('subframe_ticks', replaced['tracks'][0]['keys'][0]['time'])

    def test_disabled_track_keys_can_be_edited_without_enabling_track(self):
        clip = self.clip()
        clip['tracks'][0]['enabled'] = False
        track_id = clip['tracks'][0]['id']
        updated = insert_key(clip, track_id,
            {'time': {'frame': 12}, 'value': [0.5, 0, 0], 'interpolation': 'linear'})
        self.assertFalse(updated['tracks'][0]['enabled'])
        self.assertEqual(len(updated['tracks'][0]['keys']), 3)

    def test_move_to_free_adjacent_tick_preserves_value_and_detaches_clip(self):
        clip = self.clip()
        original = deepcopy(clip)
        track_id = clip['tracks'][0]['id']
        moved = move_key(clip, track_id, {'frame': 24},
                         {'frame': 11, 'subframe_ticks': 999999})
        keys = moved['tracks'][0]['keys']
        self.assertEqual([key['time'] for key in keys],
                         [{'frame': 0}, {'frame': 11, 'subframe_ticks': 999999}])
        self.assertEqual(keys[-1]['value'], [1, 0, 0])
        self.assertEqual(clip, original)
        self.assertIsNot(moved, clip)
        self.assertIsNot(moved['tracks'][0], clip['tracks'][0])

    def test_last_key_removal_and_missing_key_rejection(self):
        clip = self.clip()
        track_id = clip['tracks'][0]['id']
        reduced = remove_key(clip, track_id, {'frame': 0})
        self.assertEqual(len(reduced['tracks'][0]['keys']), 1)
        emptied = remove_key(reduced, track_id, {'frame': 24})
        self.assertEqual(emptied['tracks'][0]['keys'], [])
        with self.assertRaises(RigError):
            remove_key(emptied, track_id, {'frame': 24})
        self.assertEqual(len(clip['tracks'][0]['keys']), 2)

    def test_replace_move_collision_and_invalid_quaternion_fail_without_mutation(self):
        clip = self.clip()
        original = deepcopy(clip)
        track_id = clip['tracks'][0]['id']
        with self.assertRaises(RigError):
            replace_key(clip, track_id, {'frame': 99},
                        {'time': {'frame': 99}, 'value': [1, 0, 0]})
        with self.assertRaises(RigError):
            move_key(clip, track_id, {'frame': 0}, {'frame': 24})
        self.assertEqual(clip, original)

        rotation = deepcopy(clip['tracks'][0])
        rotation['target'] = dict(kind='bone', actor_id='robot', bone_id='b0', property='rotation')
        rotation['value_type'] = 'quaternion'
        rotation['default_value'] = [0, 0, 0, 1]
        rotation['keys'] = [
            {'time': {'frame': 0}, 'value': [0, 0, 0, 1], 'interpolation': 'quaternion-slerp'},
            {'time': {'frame': 24}, 'value': [0, 0, 0, 1], 'interpolation': 'quaternion-slerp'},
        ]
        bad_clip = self.clip(track=rotation)
        bad_original = deepcopy(bad_clip)
        with self.assertRaises(RigError):
            replace_key(bad_clip, rotation['id'], {'frame': 24},
                        {'time': {'frame': 24}, 'value': [0, 0, 0, 0]})
        self.assertEqual(bad_clip, bad_original)

    def test_remove_rejects_discarding_hermite_control_data(self):
        track = deepcopy(samples()['track']['value'])
        track['keys'] = [
            {'time': {'frame': 0}, 'value': [0, 0, 0], 'interpolation': 'hermite', 'out_tangent': [1, 0, 0]},
            {'time': {'frame': 12}, 'value': [12, 0, 0], 'in_tangent': [1, 0, 0], 'interpolation': 'linear'},
            {'time': {'frame': 24}, 'value': [24, 0, 0], 'interpolation': 'linear'},
        ]
        clip = self.clip(track=track)
        original = deepcopy(clip)
        with self.assertRaises(RigError):
            remove_key(clip, track['id'], {'frame': 0})
        self.assertEqual(clip, original)

    def test_registry_samples_changed_detached_track_and_original_keeps_old_value(self):
        with tempfile.TemporaryDirectory() as temporary:
            rig = fixture(Path(temporary), animated=False)
            registry = TargetRegistry.from_rig(rig.root, 'robot')
            clip = self.clip()
            track = clip['tracks'][0]
            track['target'] = dict(kind='bone', actor_id='robot', bone_id='b0', property='translation')
            track['keys'] = [
                {'time': {'frame': 0}, 'value': [0, 0, 0], 'interpolation': 'linear'},
                {'time': {'frame': 10}, 'value': [10, 0, 0], 'interpolation': 'linear'},
            ]
            validate_contract(clip)
            edited = replace_key(clip, track['id'], {'frame': 10},
                {'time': {'frame': 10}, 'value': [20, 0, 0], 'interpolation': 'linear'})
            self.assertIsNot(edited, clip)
            self.assertIsNot(edited['tracks'][0], clip['tracks'][0])
            self.assertEqual(sample_track(edited['tracks'][0], {'frame': 5}, registry), [10, 0, 0])
            self.assertEqual(sample_track(clip['tracks'][0], {'frame': 5}, registry), [5, 0, 0])


if __name__ == '__main__':
    unittest.main()
