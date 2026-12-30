"""Preserve-world Animation3D handoffs evaluated through native rig owners."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'scripts'),
                str(Path(__file__).resolve().parent)]
from animation3d_handoff import evaluate_handoff
from rig_animation import evaluate_animation
from rig_attachments import socket_world
from rig_errors import RigError
from rig_math import transform_matrix
from rig_test_helpers import fixture


class HandoffCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.giver = fixture(self.root, name='giver', animated=True)
        self.receiver = fixture(self.root, name='receiver', animated=True)
        self.giver.manifest['character']['id'] = 'giver'
        self.receiver.manifest['character']['id'] = 'receiver'
        for rig in (self.giver, self.receiver):
            rig.manifest['attachments'] = [dict(
                schema_version=1, id='grip', bone='b2',
                transform=dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))]
        self.rigs = {'giver': self.giver, 'receiver': self.receiver}
        self.interaction = dict(
            schema_version=1, kind='animation_interaction_3d', id='handoff',
            prop_id='cup',
            participants=[dict(actor_id='giver', role='giver', hand_bone='b2', grip_anchor='grip'),
                          dict(actor_id='receiver', role='receiver', hand_bone='b2', grip_anchor='grip')],
            start_frame=0, end_frame=8, synchronization_markers=[], constraints=[],
            position_tolerance_m=.01, orientation_tolerance_rad=.02, failure_policy='error',
            ownership_changes=[dict(frame=4, previous_owner='giver', next_owner='receiver',
                                    previous_anchor='grip', next_anchor='grip',
                                    world_pose_policy='preserve', transfer_duration_frames=0)])
        self.initial_prop = dict(id='cup', owner='giver', socket='grip',
                                 transform=dict(translation=[.12, .03, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
        self.motions = {'giver': 'bend', 'receiver': 'bend'}

    def evaluate(self, frame, **changes):
        interaction = deepcopy(self.interaction)
        interaction.update(changes)
        return evaluate_handoff(interaction, self.rigs, deepcopy(self.initial_prop), self.motions, frame)

    def test_transfer_preserves_offset_prop_and_evaluates_out_of_order_frames(self):
        before = self.evaluate(3)
        at_transfer = self.evaluate(4)
        after = self.evaluate(7)
        repeated = self.evaluate(4)
        self.assertEqual(before['owner'], 'giver')
        self.assertEqual(at_transfer['owner'], 'receiver')
        self.assertEqual(after['owner'], 'receiver')
        self.assertIn('world_transform', at_transfer['transfers'][0])
        giver_pose = evaluate_animation(self.giver, 'bend', 4 / 24)['pose']
        expected_world = socket_world(self.giver, giver_pose, 'grip') @ transform_matrix(self.initial_prop['transform'])
        np.testing.assert_allclose(transform_matrix(at_transfer['transfers'][0]['world_transform']),
                                   expected_world, atol=1e-9)
        self.assertEqual(at_transfer, repeated)
        self.assertEqual(len(at_transfer['transfers']), 1)

    def test_receiver_motion_after_transfer_moves_the_single_prop(self):
        first = self.evaluate(5)
        moved = self.evaluate(7)
        self.assertEqual(moved['owner'], 'receiver')
        self.assertNotEqual(moved['world_transform'], first['world_transform'])

    def test_broken_owner_chain_is_rejected_without_assigning_second_owner(self):
        interaction = deepcopy(self.interaction)
        interaction['ownership_changes'][0]['previous_owner'] = 'receiver'
        with self.assertRaises(RigError):
            evaluate_handoff(interaction, self.rigs, deepcopy(self.initial_prop), self.motions, 4)
        self.assertEqual(self.initial_prop['owner'], 'giver')

    def test_missed_positional_grip_obeys_failure_policy_without_second_owner(self):
        self.receiver.manifest['attachments'][0]['transform']['translation'][0] = .5
        with self.assertRaises(RigError):
            self.evaluate(4)
        flagged = self.evaluate(4, failure_policy='flag_for_review')
        self.assertEqual(flagged['owner'], 'giver')
        self.assertTrue(flagged['review_required'])

    def test_orientation_tolerance_is_checked(self):
        self.receiver.manifest['attachments'][0]['transform']['rotation'] = [0, 0, .70710678, .70710678]
        with self.assertRaises(RigError):
            self.evaluate(4)

    def test_unsupported_blend_is_rejected_explicitly(self):
        self.interaction['ownership_changes'][0]['world_pose_policy'] = 'blend_to_receiver'
        with self.assertRaises(RigError):
            self.evaluate(4)

    def test_participant_ids_and_socket_bindings_must_resolve_to_native_rigs(self):
        interaction = deepcopy(self.interaction)
        interaction['participants'][1]['grip_anchor'] = 'missing'
        with self.assertRaises(RigError):
            evaluate_handoff(interaction, self.rigs, deepcopy(self.initial_prop), self.motions, 2)


if __name__ == '__main__':
    unittest.main()
