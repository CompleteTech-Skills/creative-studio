"""Pure Python export of standalone actions and evaluated NLA samples."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from nla_evaluator import compose_rotation
from rig_animation import clip_from_poses, evaluate_animation
from rig_import import _gltf_model
from rig_math import IDENTITY_Q, qmul, quaternion
from rig_test_helpers import fixture
from rig_errors import RigError


class SampledNlaGlbTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rig = fixture(self.root)
        self.bone = next(bone for bone in self.rig.skeleton['bones'] if bone['id'] == 'b1')

    def _pose(self, rotation, translation):
        pose = {'bones': {self.bone['id']: {
            'rotation': list(rotation), 'translation': list(translation),
        }}, 'morphs': {}}
        return pose

    def test_roundtrips_action_and_sampled_additive_gesture(self):
        from animation_nla_blender import export_sampled_actions

        rest = np.asarray(self.bone['rest']['rotation'], dtype=float)
        edited = quaternion(qmul(rest, [np.sin(.31), 0., 0., np.cos(.31)]))
        times = [0., .5, 1.]
        action_poses = [evaluate_animation(self.rig, 'bend', time)['pose'] for time in times]
        # Opposite quaternion signs encode the same terminal rotation.
        action_poses[-1]['bones'][self.bone['id']]['rotation'] = (
            -np.asarray(action_poses[-1]['bones'][self.bone['id']]['rotation'])).tolist()
        # Existing action is combined with each sampled additive gesture value.
        sampled = []
        expected = []
        for index, (weight, x) in enumerate(zip((0., .5, 1.), (0., .25, .5))):
            underlying_pose = evaluate_animation(self.rig, 'bend', times[index])['pose']
            underlying = underlying_pose['bones'][self.bone['id']]['rotation']
            rotation = compose_rotation(underlying, edited, weight, 'ADD', base=rest)
            underlying_pose['bones'][self.bone['id']]['rotation'] = rotation.tolist()
            underlying_pose['bones'][self.bone['id']]['translation'] = [x, .1 * weight, 0.]
            sampled.append(underlying_pose)
            expected.append(sampled[-1])
        actions = [
            {'name': 'walk-cycle', 'times': times, 'poses': action_poses},
            {'name': 'additive-gesture', 'times': times, 'poses': sampled},
        ]
        before_actions = deepcopy(actions)
        originals = {a['name']: clip_from_poses(self.rig, a['name'], a['times'], a['poses']) for a in actions}
        before_clips = deepcopy(self.rig.clips)
        destination = self.root / 'sampled.glb'
        export_sampled_actions(self.rig, destination, actions)
        self.assertEqual(self.rig.clips, before_clips)
        self.assertEqual(actions, before_actions)

        imported = _gltf_model(destination)
        self.assertEqual(list(imported.clips), ['bend', 'neutral', 'walk-cycle', 'additive-gesture'])
        for action in actions:
            clip = imported.clips[action['name']]
            original = originals[action['name']]
            self.assertAlmostEqual(clip['duration'], times[-1], places=6)
            for time in (*times, .25, .75):
                actual = evaluate_animation(_with_rig(self.rig, clip), clip, time)['pose']
                expected_pose = evaluate_animation(self.rig, original, time)['pose']
                self._assert_pose(actual, expected_pose)
        gesture = evaluate_animation(_with_rig(self.rig, imported.clips['additive-gesture']),
                                     imported.clips['additive-gesture'], .25)['pose']
        expected_rotation = evaluate_animation(
            self.rig, originals['additive-gesture'], .25)['pose']['bones'][self.bone['id']]['rotation']
        np.testing.assert_allclose(gesture['bones'][self.bone['id']]['rotation'], expected_rotation,
                                   atol=2e-5, rtol=0)

    def test_invalid_inputs_do_not_publish_a_file(self):
        from animation_nla_blender import export_sampled_actions

        good = {'name': 'gesture', 'times': [0., 1.],
                'poses': [self._pose(IDENTITY_Q, [0., 0., 0.]),
                          self._pose(IDENTITY_Q, [.1, 0., 0.])]}
        for actions in (
            [good, deepcopy(good)],
            [{'name': 'unknown', 'times': [0., 1.], 'poses': [
                {'bones': {'absent-bone': {'rotation': list(IDENTITY_Q)}}, 'morphs': {}},
                {'bones': {'absent-bone': {'rotation': list(IDENTITY_Q)}}, 'morphs': {}}]}],
            [{'name': 'invalid-pose', 'times': [0., 1.], 'poses': [
                self._pose([0., 0., 0., 0.], [0., 0., 0.]),
                self._pose(IDENTITY_Q, [.1, 0., 0.])]}],
            [{'name': 'collapsed', 'times': [0., 1e-50], 'poses': good['poses']}],
        ):
            with self.subTest(actions=actions[0]['name']):
                destination = self.root / 'failure.glb'
                destination.unlink(missing_ok=True)
                with self.assertRaises(RigError):
                    export_sampled_actions(self.rig, destination, actions)
                self.assertFalse(destination.exists())

    def test_existing_output_is_not_overwritten(self):
        from animation_nla_blender import export_sampled_actions

        destination = self.root / 'already-there.glb'
        destination.write_bytes(b'keep this file')
        actions = [{'name': 'gesture', 'times': [0., 1.],
                    'poses': [self._pose(IDENTITY_Q, [0., 0., 0.]),
                              self._pose(IDENTITY_Q, [.1, 0., 0.])]}]
        with self.assertRaises(RigError):
            export_sampled_actions(self.rig, destination, actions)
        self.assertEqual(destination.read_bytes(), b'keep this file')

    def test_morph_samples_roundtrip(self):
        from animation_nla_blender import export_sampled_actions

        mesh = next(mesh for mesh in self.rig.geometry.meshes if 'blink' in mesh.morphs)
        poses = [{'morphs': {mesh.id: {'blink': value}}} for value in (-2., 2.)]
        destination = self.root / 'morph.glb'
        export_sampled_actions(self.rig, destination, [
            {'name': 'blink-sampled', 'times': [0., 1.], 'poses': poses}])
        imported = _gltf_model(destination)
        clip = imported.clips['blink-sampled']
        for time, expected in ((0., -2.), (.5, 0.), (1., 2.)):
            pose = evaluate_animation(_with_rig(self.rig, clip), clip, time)['pose']
            self.assertAlmostEqual(pose['morphs'][mesh.id]['blink'], expected, places=5)

    def test_invalid_morph_samples_are_rejected_without_output(self):
        from animation_nla_blender import export_sampled_actions

        mesh = next(mesh for mesh in self.rig.geometry.meshes if 'blink' in mesh.morphs)
        invalid = [None, [], {'missing': {'blink': 1.}}, {mesh.id: None},
                   {mesh.id: {'blnk': 1.}}, {mesh.id: {'blink': float('nan')}},
                   {mesh.id: {'blink': float('inf')}}, {mesh.id: {'blink': 2.01}},
                   {mesh.id: {'blink': -2.01}}, {mesh.id: {'blink': '1'}},
                   {mesh.id: {'blink': [1.]}}]
        for morphs in invalid:
            with self.subTest(morphs=morphs):
                destination = self.root / 'invalid-morph.glb'
                destination.unlink(missing_ok=True)
                actions = [{'name': 'gesture', 'times': [0., 1.], 'poses': [
                    {'bones': {}, 'morphs': {}}, {'bones': {}, 'morphs': morphs}]}]
                with self.assertRaises(RigError) as caught:
                    export_sampled_actions(self.rig, destination, actions)
                self.assertEqual(caught.exception.report['code'], 'RIG_NLA_POSE')
                self.assertFalse(destination.exists())

    def _assert_pose(self, actual, expected, atol=2e-5):
        for path, value in expected['bones'][self.bone['id']].items():
            got = np.asarray(actual['bones'][self.bone['id']][path], dtype=float)
            want = np.asarray(value, dtype=float)
            if path == 'rotation':
                self.assertAlmostEqual(abs(float(np.dot(got, want))), 1., delta=atol)
            else:
                np.testing.assert_allclose(got, want, atol=atol, rtol=0)


def _with_rig(source, clip):
    """Use the original skeleton/geometry with clips decoded by the importer."""
    from copy import copy
    result = copy(source)
    result.clips = {clip['id']: clip}
    return result


if __name__ == '__main__':
    unittest.main()
