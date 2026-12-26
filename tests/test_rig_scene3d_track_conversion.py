"""Animation3D node tracks played as Scene3D shot tracks, checked through evaluate_scene."""
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from animation3d_contracts import KINDS, validate_contract
from rig_errors import RigError
from rig_math import axis_angle, compose, decompose, qmatrix, slerp
from scene3d_contracts import canonical_bytes, validate_document
from scene3d_evaluate import evaluate_scene
from scene3d_example import build_example, node
from scene3d_track_conversion import _Channels, convert_node_tracks

YAW = [0, 1, 0]
VALUE_TYPES = dict(translation='vec3', rotation='quaternion', scale='vec3', visibility='boolean')


def track(prop, keys, *, node_id='mesh', space='world', mode=None, **changes):
    """keys: {frame: value}"""
    rows = []
    for frame, value in keys.items():
        row = dict(time=dict(frame=frame), value=np.asarray(value).tolist())
        if mode is not None:
            row['interpolation'] = mode
        rows.append(row)
    default = dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1], visibility=True)[prop]
    result = dict(id='t-'+node_id+'-'+prop, target=dict(kind='node', node_id=node_id, property=prop),
                  value_type=VALUE_TYPES[prop], coordinate_space=space, default_value=default, keys=rows,
                  extrapolation_before='hold', extrapolation_after='hold', enabled=True)
    result.update(changes)
    return {key: value for key, value in result.items() if value is not None}


class TrackConversionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bundle = build_example(Path(temp.name)/'project')
        self.scene = self.bundle['documents']['example-scene.json']
        self.shot = self.bundle['documents']['example-shot.json']
        self.nodes = {item['id']: item for item in self.scene['nodes']}
        # root > rig > mesh: the mesh sits two levels down, under a moved, turned and evenly scaled parent.
        rig = node('rig', parent='root')
        rig['transform'] = dict(translation=[3, -1, 2], rotation=axis_angle([1, 2, 3], .9).tolist(), scale=[2.5, 2.5, 2.5])
        self.scene['nodes'].insert(1, rig)
        self.nodes['rig'] = rig
        self.nodes['root']['transform'].update(translation=[.5, 0, -4], rotation=axis_angle(YAW, -.4).tolist())
        self.mesh = self.nodes['mesh']
        self.mesh['parent'] = 'rig'
        self.mesh['transform'].update(scale=[1, 2, .5], pivot=[.3, -.2, .7])

    def world(self, frame, identifier='mesh'):
        return np.asarray(evaluate_scene(self.bundle, 'example-scene', 'example-shot', frame)['nodes'][identifier]['world_matrix'])

    def play(self, tracks, **kwargs):
        result = convert_node_tracks(tracks, self.scene, **kwargs)
        self.shot['tracks'] = result
        validate_document(self.shot, 'shot')
        return {(item['target'], item['property']): item for item in result}

    def refused(self, code, tracks, **kwargs):
        with self.assertRaises(RigError) as caught:
            convert_node_tracks(tracks, self.scene, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        return caught.exception.report['message']

    def pair(self, frames=(0, 7, 15, 23)):
        places = {frame: [math.sin(frame), .1*frame, 5-frame] for frame in frames}
        turns = {frame: axis_angle([.2, 1, -.3], .35*frame) for frame in frames}
        return places, turns

    def assert_pose(self, frame, place, turn, scale):
        np.testing.assert_allclose(self.world(frame), compose(place, turn, scale), atol=1e-6, rtol=0)

    def test_world_pair_matches_the_source_under_parent_and_pivot(self):
        places, turns = self.pair()
        scale = decompose(self.world(0))['scale']
        self.play([track('translation', places), track('rotation', turns)])
        for frame in places:
            self.assert_pose(frame, places[frame], turns[frame], scale)

    def test_different_key_frames_match_at_every_key_of_both(self):
        places = {0: [0, 0, 0], 20: [4, 2, -6]}
        turns = {5: axis_angle(YAW, 0), 13: axis_angle(YAW, 2.5)}
        scale = decompose(self.world(0))['scale']
        result = self.play([track('translation', places), track('rotation', turns)])
        self.assertEqual([key['frame'] for key in result['mesh', 'translation']['keys']], [0, *range(5, 14), 20])
        self.assertEqual([key['frame'] for key in result['mesh', 'rotation']['keys']], [5, 13])
        for frame, turn in {0: turns[5], 5: turns[5], 13: turns[13], 20: turns[13]}.items():
            self.assert_pose(frame, np.array([4, 2, -6])*frame/20, turn, scale)

    def test_without_a_pivot_no_keys_are_added_and_in_between_frames_match(self):
        self.mesh['transform']['pivot'] = [0, 0, 0]
        places, turns = {0: [0, 0, 0], 20: [4, 2, -6]}, {5: axis_angle(YAW, 0), 15: axis_angle(YAW, 2)}
        scale = decompose(self.world(0))['scale']
        result = self.play([track('translation', places), track('rotation', turns)])
        self.assertEqual([key['frame'] for key in result['mesh', 'translation']['keys']], [0, 20])
        self.assert_pose(10, [2, 1, -3], slerp(turns[5], turns[15], .5), scale)
        self.assert_pose(Fraction(25, 2), [2.5, 1.25, -3.75], slerp(turns[5], turns[15], .75), scale)

    def test_step_keys_hold(self):
        places, turns = self.pair()
        scale = decompose(self.world(0))['scale']
        result = self.play([track('translation', places, mode='step'), track('rotation', turns, mode='step')])
        self.assertEqual({item['interpolation'] for item in result.values()}, {'step'})
        self.assert_pose(14, places[7], turns[7], scale)

    def test_constant_positions_stay_put_during_a_pivot_turn(self):
        place = [1, 2, 3]
        turns = {0: axis_angle(YAW, 0), 12: axis_angle(YAW, math.pi/2)}
        for space in ('parent', 'world'):
            parent = self.world(0, 'rig') if space == 'parent' else np.eye(4)
            scale = np.array(self.mesh['transform']['scale']) * (2.5 if space == 'world' else 1)
            for keys, mode in (({}, None), ({0: place}, None), ({0: place}, 'step')):
                with self.subTest(space=space, keys=keys, mode=mode):
                    result = self.play([track('translation', keys, space=space, mode=mode, default_value=place),
                                        track('rotation', turns, space=space)])
                    self.assertEqual(result['mesh', 'translation']['interpolation'], 'linear')
                    for frame in range(13):
                        expected = parent @ compose(place, slerp(turns[0], turns[12], frame/12), scale)
                        np.testing.assert_allclose(self.world(frame), expected, atol=1e-6, rtol=0)

    def test_held_pivot_changes_do_not_move_linear_positions_early(self):
        places = {0: [1, 2, 3], 12: [4, 2, 3]}
        turns = {0: axis_angle(YAW, 0), 8: axis_angle(YAW, math.pi/2)}
        scales = {0: [1, 2, 3], 10: [2, 3, 4]}
        self.play([track('translation', places), track('rotation', turns, mode='step'),
                   track('scale', scales, mode='step')])
        for frame in range(13):
            self.assert_pose(frame, [1+frame/4, 2, 3],
                             turns[0 if frame < 8 else 8], scales[0 if frame < 10 else 10])

    def test_step_positions_follow_continuous_pivot_scale_and_turn(self):
        places = {0: [1, 2, 3], 6: [4, 2, 3]}
        turns = {0: axis_angle(YAW, 0), 12: axis_angle(YAW, math.pi/2)}
        scales = {0: [1, 2, 3], 16: [3, 4, 5]}
        self.play([track('translation', places, mode='step'), track('rotation', turns),
                   track('scale', scales)])
        for frame in range(17):
            scale = np.array(scales[0]) + frame/8
            self.assert_pose(frame, places[0 if frame < 6 else 6],
                             slerp(turns[0], turns[12], min(frame, 12)/12), scale)

    def test_world_scale(self):
        places, turns = self.pair()
        scales = {0: [1, 1, 1], 23: [3, .5, 2]}
        self.play([track('scale', scales), track('translation', places), track('rotation', turns)])
        for frame, scale in ((0, [1, 1, 1]), (23, [3, .5, 2])):
            self.assert_pose(frame, places[frame], turns[frame], scale)

    def test_uneven_parent_scale(self):
        self.nodes['rig']['transform']['scale'] = [2, 5, 2]
        base = qmatrix(self.nodes['root']['transform']['rotation']) @ qmatrix(self.nodes['rig']['transform']['rotation'])
        # Turning about the unevenly scaled axis needs no shear.
        turns = {frame: decompose(np.block([[base @ qmatrix(axis_angle(YAW, .1*frame)), np.zeros((3, 1))],
                                            [np.zeros((1, 3)), np.ones((1, 1))]]))['rotation'] for frame in (0, 10, 23)}
        places = {0: [1, 2, 3], 23: [4, 4, 4]}
        self.play([track('rotation', turns), track('translation', places), track('scale', {0: [1, 1, 1], 23: [2, 3, 4]})])
        self.assert_pose(0, places[0], turns[0], [1, 1, 1])
        self.assert_pose(23, places[23], turns[23], [2, 3, 4])
        # Any other turn does, also when only the way between two keys would shear.
        quarter = decompose(np.block([[base @ qmatrix(axis_angle([1, 0, 0], math.pi/2)), np.zeros((3, 1))],
                                      [np.zeros((1, 3)), np.ones((1, 1))]]))['rotation']
        self.refused('SCENE3D_UNREPRESENTABLE', [track('rotation', {0: axis_angle([1, 1, 0], .5)})])
        self.refused('SCENE3D_UNREPRESENTABLE', [track('rotation', {0: turns[0], 23: quarter})])
        # Held keys never pass through the turn between them; the scale track needs a key where it jumps.
        result = self.play([track('rotation', {0: turns[0], 12: quarter}, mode='step'), track('scale', {0: [1, 2, 3]})])
        self.assertEqual([key['frame'] for key in result['mesh', 'scale']['keys']], [0, 11, 12])
        for frame, turn in ((0, turns[0]), (12, quarter)):
            np.testing.assert_allclose(self.world(frame)[:3, :3], compose(rotation=turn, scale=[1, 2, 3])[:3, :3], atol=1e-6)

    def test_world_scale_refuses_intermediate_shear_in_mixed_spaces(self):
        turns = {0: axis_angle(YAW, 0), 1: axis_angle([1, 0, 0], math.pi/2)}
        scale = track('scale', {0: [1, 1, 1]})
        for stretch in ([2, 5, 2], [1, 1+1.1e-6, 1]):
            self.nodes['rig']['transform']['scale'] = stretch
            for space in ('local', 'parent'):
                with self.subTest(space=space, stretch=stretch):
                    rotation = track('rotation', turns, space=space)
                    self.refused('SCENE3D_UNREPRESENTABLE', [scale, rotation])
                    convert_node_tracks([dict(scale, coordinate_space='local'), rotation], self.scene)

    def test_world_scale_bounds_shear_across_the_entire_rotation_segment(self):
        z = [0, 0, 1]
        self.nodes['root']['transform']['rotation'] = [0, 0, 0, 1]
        self.nodes['rig']['transform'].update(rotation=[0, 0, 0, 1], scale=[1, 1+1.1e-6, 1])
        scale = track('scale', {0: [1, 1, 1]})
        start = axis_angle(z, -math.pi/8)
        for space in ('local', 'parent', 'world'):
            with self.subTest(space=space):
                # The endpoints, first quarter and midpoint all pass. The last quarter exceeds the limit.
                end = axis_angle(z, 3*math.pi/8)
                for duration in (1, 4):
                    rotation = track('rotation', {0: start, duration: end}, space=space)
                    self.refused('SCENE3D_UNREPRESENTABLE', [scale, rotation])
                # The same parent admits a shorter arc that stays below the limit.
                end = axis_angle(z, math.pi/8)
                self.play([scale, track('rotation', {0: start, 4: end}, space=space)])
                for frame in range(5):
                    expected = qmatrix(slerp(start, end, frame/4))
                    np.testing.assert_allclose(self.world(frame)[:3, :3], expected, atol=1e-6, rtol=0)

    def test_world_linear_precision_uses_the_actual_parent(self):
        self.nodes['root']['transform']['rotation'] = [0, 0, 0, 1]
        self.nodes['rig']['transform'].update(rotation=[0, 0, 0, 1], scale=[1, 1+5e-10, 1])
        turn = axis_angle([0, 0, 1], math.pi/4).tolist()
        large_scale = [100_000]*3
        self.mesh['transform']['scale'] = large_scale
        world_scale = track('scale', {0: large_scale})
        for tracks in ([track('rotation', {0: turn})],
                       [world_scale, track('rotation', {0: turn})],
                       [world_scale, track('rotation', {0: turn}, space='local')]):
            with self.subTest(tracks=tracks):
                self.refused('SCENE3D_TRACK_PRECISION', tracks)
        # The turn's endpoints work. The translation key makes the intermediate pose a source key too.
        rotation = track('rotation', {0: [0, 0, 0, 1], 4: axis_angle([0, 0, 1], math.pi/2)})
        self.refused('SCENE3D_TRACK_PRECISION', [world_scale, rotation, track('translation', {2: [0, 0, 0]})])
        self.play([track('scale', {0: [1, 1, 1]}), track('rotation', {0: turn})])
        np.testing.assert_allclose(self.world(0)[:3, :3], qmatrix(turn), atol=1e-6, rtol=0)

    def test_world_origin_precision_with_authored_or_local_translation(self):
        identity = [0, 0, 0, 1]
        self.nodes['root']['transform'].update(translation=[0, 0, 0], rotation=identity)
        parent = self.nodes['rig']['transform']
        parent.update(translation=[3, 4, 5], rotation=identity, scale=[1, 1+8e-7, 1])
        pivot = np.array([1000, 0, 0])
        self.mesh['transform'].update(translation=[1, 2, 3], pivot=pivot.tolist(), scale=[1]*3)
        turn = axis_angle([0, 0, 1], math.pi/4)
        rotation = track('rotation', {0: turn})
        scale = track('scale', {0: [1]*3})
        for position in ([], [track('translation', {0: [2, 3, 4]}, space='local')]):
            for channels in ([rotation], [rotation, scale], [track('rotation', {0: turn}, space='local'), scale]):
                with self.subTest(position=position, channels=channels):
                    self.refused('SCENE3D_TRACK_PRECISION', channels + position)

        # A smaller residual keeps the entire world matrix within tolerance.
        parent['scale'] = [1, 1+8e-10, 1]
        self.play([rotation, scale])
        world_pivot = parent['translation'] + np.array(parent['scale']) * (pivot + [1, 2, 3])
        self.assert_pose(0, world_pivot - qmatrix(turn) @ pivot, turn, [1]*3)

    def test_world_position_precision_includes_other_transform_keys(self):
        identity = [0, 0, 0, 1]
        self.nodes['root']['transform'].update(translation=[0, 0, 0], rotation=identity, scale=[524288]*3)
        self.nodes['rig']['transform'].update(translation=[524288, 0, 0], rotation=identity, scale=[1]*3)
        self.mesh['transform'].pop('pivot')
        position = track('translation', {0: [0, 0, 0], 3: [1, 0, 0]})
        self.play([position], shot=self.shot)
        self.assertEqual(self.world(0)[0, 3], 0)
        self.assertEqual(self.world(3)[0, 3], 1)
        self.assertGreater(abs(self.world(1)[0, 3] - 1/3), 1e-6)
        self.shot['tracks'] = []

        # Frame 1 is either authored or inserted to preserve a half turn.
        for turns in ({1: identity}, {0: identity, 3: [0, 1, 0, 0]}):
            with self.subTest(turns=turns):
                rotation = track('rotation', turns, space='local')
                message = self.refused('SCENE3D_TRACK_PRECISION', [position, rotation], shot=self.shot)
                self.assertIn('frame 1', message)

        exact = track('translation', {0: [0, 0, 0], 2: [2, 0, 0]})
        self.play([exact, track('rotation', {1: identity}, space='local')], shot=self.shot)
        self.assertEqual(self.world(1)[0, 3], 1)

    def test_pivot_correction_uses_the_scale_the_shot_plays(self):
        self.nodes['root']['transform']['rotation'] = [0, 0, 0, 1]
        self.nodes['rig']['transform'].update(rotation=[0, 0, 0, 1], scale=[1, 1+8e-7, 1])
        self.mesh['transform']['pivot'] = [0, 1000, 0]
        place = [1, 2, 3]
        turn = axis_angle([0, 0, 1], math.pi/2)
        self.play([track('translation', {0: place}), track('scale', {0: [1, 1, 1]}),
                   track('rotation', {0: [0, 0, 0, 1], 4: turn})])
        for frame in range(5):
            expected = slerp([0, 0, 0, 1], turn, frame/4)
            self.assert_pose(frame, place, expected, [1, 1, 1])

    def test_world_scale_holds_its_conversion_until_a_held_turn_jumps(self):
        self.nodes['rig']['transform']['scale'] = [2, 5, 2]
        self.mesh['transform']['pivot'] = [0, 0, 0]
        turns = {0: axis_angle(YAW, 0), 12: axis_angle([1, 0, 0], math.pi/2)}
        parent_rotation = qmatrix(decompose(self.world(0, 'rig'))['rotation'])
        self.play([track('rotation', turns, space='local', mode='step'),
                   track('scale', {0: [1, 1, 1], 16: [3, 5, 7]})])
        for frame in range(17):
            scale = 1 + np.array([2, 4, 6])*frame/16
            expected = parent_rotation @ qmatrix(turns[0 if frame < 12 else 12]) @ np.diag(scale)
            np.testing.assert_allclose(self.world(frame)[:3, :3], expected, atol=1e-6, rtol=0)

    def test_half_turns_follow_the_source_in_every_space(self):
        place, scale = [1, 2, 3], [1, 2, .5]
        start, end = [0, 0, 0, 1], [0, 1+9e-6, 0, 0]
        pivot = np.array(self.mesh['transform']['pivot'])
        for axis in ([0, 1, 0], [1, 2, 3]):
            self.nodes['rig']['transform']['rotation'] = axis_angle(axis, 1.1).tolist()
            parent = self.world(0, 'rig')
            for space in ('world', 'parent', 'local'):
                with self.subTest(axis=axis, space=space):
                    result = self.play([track('translation', {0: place}, space=space),
                                        track('rotation', {0: start, 5: end, 6: start}, space=space)])
                    self.assertEqual([key['frame'] for key in result['mesh', 'rotation']['keys']], [0, 2, 5, 6])
                    for frame in range(7):
                        turn = slerp(start, end, frame/5) if frame < 6 else start
                        expected = compose(place, turn, np.array(scale)*2.5 if space == 'world' else scale)
                        if space == 'local':
                            expected[:3, 3] += pivot - expected[:3, :3] @ pivot
                        if space != 'world':
                            expected = parent @ expected
                        np.testing.assert_allclose(self.world(frame), expected, atol=1e-6, rtol=0)

    def test_sheared_parent_still_takes_positions(self):
        self.nodes['root']['transform']['scale'] = [1, 4, 1]
        # A turn away from the stretch axis cannot represent this world orientation.
        self.refused('SCENE3D_UNREPRESENTABLE', [track('rotation', {0: axis_angle([1, 0, 0], .35)})])
        self.play([track('translation', {0: [1, 2, 3], 23: [-7, 0, 9]})])
        np.testing.assert_allclose(self.world(0)[:3, 3], [1, 2, 3], atol=1e-6)
        np.testing.assert_allclose(self.world(23)[:3, 3], [-7, 0, 9], atol=1e-6)

    def test_world_scale_when_the_node_rotation_cancels_parent_shear(self):
        z = [0, 0, 1]
        self.nodes['root']['transform'].update(rotation=[0, 0, 0, 1], scale=[2, 1, 1])
        self.nodes['rig']['transform'].update(rotation=axis_angle(z, math.pi/4).tolist(), scale=[1, 1, 1])
        self.mesh['transform']['rotation'] = axis_angle(z, -math.pi/4).tolist()
        scale = track('scale', {0: [1, 1, 1]})
        for tracks in ([scale], [scale, track('rotation', {0: [0, 0, 0, 1]})]):
            with self.subTest(tracks=tracks):
                result = self.play(tracks)
                np.testing.assert_allclose(result['mesh', 'scale']['keys'][0]['value'], [.5, 1, 1], atol=1e-12)
                np.testing.assert_allclose(self.world(0)[:3, :3], np.eye(3), atol=1e-6, rtol=0)

    def test_untracked_channels_keep_the_authored_value(self):
        before = self.world(0)
        turn = axis_angle([0, 0, 1], 1.2)
        result = self.play([track('rotation', {0: turn})])
        self.assertEqual(set(result), {('mesh', 'rotation')})
        after = self.world(0)
        np.testing.assert_allclose(decompose(after)['rotation'], turn, atol=1e-6)
        # A turn alone goes about the pivot, which stays where it was.
        pivot = np.r_[self.mesh['transform']['pivot'], 1]
        np.testing.assert_allclose(after @ pivot, before @ pivot, atol=1e-9)

    def test_parent_and_local_spaces(self):
        places, turns = self.pair()
        parent = self.world(0, 'rig')
        self.play([track('translation', places, space='parent'), track('rotation', turns, space='parent')])
        for frame in places:
            np.testing.assert_allclose(self.world(frame), parent @ compose(places[frame], turns[frame], [1, 2, .5]), atol=1e-6)
        result = self.play([track('translation', places, space='local'), track('rotation', turns, space='local')])
        self.assertEqual([key['value'] for key in result['mesh', 'translation']['keys']], [list(v) for v in places.values()])
        # Spaces may differ between the tracks of one node.
        self.play([track('translation', places), track('rotation', turns, space='local')])
        for frame in places:
            np.testing.assert_allclose(self.world(frame)[:3, 3], places[frame], atol=1e-6)

    def test_visibility_and_empty_tracks(self):
        result = self.play([track('visibility', {0: True, 9: False}, space=None),
                            track('translation', {}, default_value=[4, 5, 6])])
        self.assertEqual(result['mesh', 'visible'], dict(target='mesh', property='visible', interpolation='step',
                         keys=[dict(frame=0, value=True), dict(frame=9, value=False)]))
        self.assertEqual(len(result['mesh', 'translation']['keys']), 1)
        np.testing.assert_allclose(self.world(20)[:3, 3], [4, 5, 6], atol=1e-6)
        state = evaluate_scene(self.bundle, 'example-scene', 'example-shot', 9)['nodes']['mesh']
        self.assertFalse(state['visible'])

    def test_root_node_values_are_unchanged(self):
        places, turns = self.pair()
        result = self.play([track('translation', places, node_id='root'), track('rotation', turns, node_id='root')])
        self.assertEqual([key['value'] for key in result['root', 'translation']['keys']], [list(v) for v in places.values()])
        for key, turn in zip(result['root', 'rotation']['keys'], turns.values()):
            np.testing.assert_allclose(key['value'], turn, atol=1e-15)

    def test_rotations_are_renormalized_for_the_shot(self):
        almost = np.array([0, 1, 0, 0])*(1+9e-6)
        result = self.play([track('rotation', {0: almost, 5: [0, 1+1e-9, 0, 0]}, space='local')])
        for key in result['mesh', 'rotation']['keys']:
            self.assertEqual(key['value'], [0, 1, 0, 0])

    def test_inputs_are_unchanged_and_not_shared(self):
        places, turns = self.pair()
        tracks = [track('translation', places, space='local'), track('rotation', turns), track('visibility', {0: True}),
                  track('scale', {0: [1, 2, 3]}, node_id='camera', space='local')]
        before = deepcopy((tracks, self.scene, self.shot))
        result = convert_node_tracks(tracks, self.scene, shot=self.shot)
        self.assertEqual((tracks, self.scene, self.shot), before)
        self.assertEqual([item['property'] for item in result], ['translation', 'rotation', 'visible', 'scale'])
        for item in result:
            for key in item['keys']:
                if isinstance(key['value'], list):
                    key['value'][0] = 99
        self.assertEqual(tracks, before[0])

    def test_refuses_what_a_shot_track_cannot_hold(self):
        places = {0: [0, 0, 0], 5: [1, 1, 1], 9: [2, 2, 2]}
        subframe = track('translation', places)
        subframe['keys'][1]['time']['subframe_ticks'] = 1
        self.assertIn('between frames', self.refused('SCENE3D_TRACK_UNSUPPORTED', [subframe]))
        curve = track('translation', places, mode='hermite')
        for index, row in enumerate(curve['keys']):
            row.update({name: [0, 0, 0] for name, used in (('in_tangent', index > 0), ('out_tangent', index < 2)) if used})
        validate_contract(dict(schema_version=1, kind=KINDS['track'], value=curve))
        self.assertIn('hermite', self.refused('SCENE3D_TRACK_UNSUPPORTED', [curve]))
        mixed = track('translation', places)
        mixed['keys'][1]['interpolation'] = 'step'
        self.assertIn('mixes', self.refused('SCENE3D_TRACK_UNSUPPORTED', [mixed]))
        self.assertIn('disabled', self.refused('SCENE3D_TRACK_UNSUPPORTED', [track('translation', places, enabled=False)]))
        # The last key has no segment to interpolate, so its mode does not count.
        last = track('translation', places)
        last['keys'][2]['interpolation'] = 'step'
        self.assertEqual(self.play([last])['mesh', 'translation']['interpolation'], 'linear')

    def test_refuses_a_parent_that_moves(self):
        places = {0: [0, 0, 0]}
        clip = self.bundle['project']['animations'][0]
        def binding(target, reference=clip):
            return dict(target=target, clip=reference, start_frame=0, end_frame=24, speed=1, loop=False)
        look = dict(id='look', type='look-at', target='camera', influence=1)
        socket = node('socket', 'socket', 'camera')
        cases = dict(
            constraint=lambda: self.nodes['rig']['constraints'].append(look),
            attachment=lambda: (self.scene['nodes'].append(socket), self.nodes['rig'].update(
                attachment=dict(owner='camera', socket='socket', offset=deepcopy(node('x')['transform'])))),
            clip=lambda: self.nodes['root']['animation_bindings'].append(binding('root')))
        original = deepcopy(self.scene)
        for name, change in cases.items():
            for space in ('world', 'parent'):
                with self.subTest(name, space=space):
                    self.scene.clear()
                    self.scene.update(deepcopy(original))
                    self.nodes.update({item['id']: item for item in self.scene['nodes']})
                    change()
                    validate_document(self.scene, 'scene')
                    if space == 'world' or name == 'clip':
                        self.refused('SCENE3D_DRIVEN', [track('translation', places, space=space)])
                    else:
                        convert_node_tracks([track('translation', places, space=space)], self.scene)
                    convert_node_tracks([track('translation', places, space='local')], self.scene)
        self.scene.clear()
        self.scene.update(original)
        for above in ('rig', 'root'):
            self.refused('SCENE3D_DRIVEN', [track('translation', places), track('scale', {0: [2, 2, 2]}, node_id=above, space='local')])
        # Hiding the parent does not move it.
        convert_node_tracks([track('translation', places), track('visibility', {0: False}, node_id='rig')], self.scene)
        # A native clip deforms a mesh; its node stays put.
        native = dict(clip, kind='hatch-3d-animation')
        self.shot['bindings'] = [binding('mesh', native)]
        convert_node_tracks([track('translation', places)], self.scene, shot=self.shot)

    def test_refuses_a_node_that_something_else_places(self):
        self.nodes['mesh']['constraints'].append(dict(id='look', type='look-at', target='camera', influence=1))
        for space in ('world', 'parent'):
            self.refused('SCENE3D_DRIVEN', [track('translation', {0: [0, 0, 0]}, space=space)])

    def test_fixed_parent_lookup_ignores_descendants_fixed_by_the_shot(self):
        aiming = node('aiming', 'locator', parent='rig')
        aiming['constraints'] = [dict(id='look', type='look-at', target='aim-target', influence=1)]
        self.scene['nodes'].extend([aiming, node('aim-target', 'locator', parent='rig')])
        self.shot['tracks'] = [dict(target='aim-target', property='translation', interpolation='step',
                                    keys=[dict(frame=0, value=[1, 0, 0])])]
        target = self.world(0, 'aim-target')
        place = [1, 2, 3]
        self.shot['tracks'] += convert_node_tracks([track('translation', {0: place})], self.scene, shot=self.shot)
        np.testing.assert_allclose(self.world(0)[:3, 3], place, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(self.world(0, 'aim-target'), target)

    def test_shot_conflicts(self):
        tracks = [track('translation', {0: [0, 0, 0]})]
        clip = self.bundle['project']['animations'][0]
        same = dict(target='mesh', property='translation', interpolation='step', keys=[dict(frame=0, value=[0, 0, 0])])
        cases = dict(
            track=dict(tracks=[dict(same, target='rig')]),
            clip=dict(bindings=[dict(target='rig', clip=clip, start_frame=0, end_frame=24, speed=1, loop=False)]),
            constraint=dict(temporal_constraints=[dict(id='hold', target='rig', start_frame=2, end_frame=3,
                constraint=dict(id='copy', type='copy-transform', target='camera', influence=1))]),
            own_scale=dict(tracks=[dict(same, property='scale', keys=[dict(frame=0, value=[1, 1, 1])])]))
        for name, change in cases.items():
            with self.subTest(name):
                self.refused('SCENE3D_DRIVEN', tracks, shot=dict(self.shot, **change))
                convert_node_tracks(tracks, self.scene)
        placed = dict(self.shot, camera_overrides=dict(transform=self.nodes['camera']['transform']))
        for prop, value in (('translation', [0, 0, 0]), ('rotation', [0, 0, 0, 1]), ('scale', [1, 1, 1])):
            for space in ('local', 'parent', 'world'):
                with self.subTest(prop=prop, space=space):
                    camera = [track(prop, {0: value}, node_id='camera', space=space)]
                    self.refused('SCENE3D_DRIVEN', camera, shot=placed)
                    convert_node_tracks(camera, self.scene, shot=self.shot)
        visible = [track('visibility', {0: False}, node_id='camera', space=None)]
        self.play(visible, shot=placed)
        self.shot['camera_overrides'] = placed['camera_overrides']
        state = evaluate_scene(self.bundle, 'example-scene', 'example-shot', 0)['nodes']['camera']
        self.assertFalse(state['visible'])
        local = [track('translation', {0: [0, 0, 0]}, space='local')]
        self.refused('SCENE3D_CONTRACT', local, shot=dict(self.shot, tracks=[same]))
        self.refused('SCENE3D_CONTRACT', [track('translation', {25: [0, 0, 0]})], shot=self.shot)
        self.refused('SCENE3D_TRACK_TARGET', tracks, shot=dict(self.shot, scene=dict(self.shot['scene'], id='other')))

    def test_unrelated_unexpanded_prefab_is_refused_for_every_channel(self):
        instance = node('instance', 'prefab_instance', parent='root')
        instance['prefab'] = self.bundle['project']['prefabs'][0]
        self.scene['nodes'].append(instance)
        self.scene['dependencies'].append(instance['prefab'])
        validate_document(self.scene, 'scene')
        for prop, value, space in (('visibility', True, None), ('translation', [0, 0, 0], 'local'),
                                   ('translation', [0, 0, 0], 'parent'), ('translation', [0, 0, 0], 'world')):
            with self.subTest(prop=prop, space=space):
                self.refused('SCENE3D_PREFAB', [track(prop, {0: value}, space=space)])

    def test_key_limits(self):
        def many(prop, value, start, step=1, count=10000):
            return track(prop, {start+step*index: value for index in range(count)})
        self.assertEqual(len(convert_node_tracks([many('translation', [1, 2, 3], 0)], self.scene)[0]['keys']), 10000)
        self.refused('SCENE3D_TRACK_LIMIT', [many('translation', [1, 2, 3], 0, count=10001)])
        # Two allowed tracks whose keys only fit together without a pivot.
        halves = [many('translation', [1, 2, 3], 0, 2, 6), many('rotation', [0, 0, 0, 1], 1, 2, 6)]
        with mock.patch('scene3d_track_conversion.MAX_KEYS', 11):
            self.refused('SCENE3D_TRACK_LIMIT', halves)
            self.mesh['transform']['pivot'] = [0, 0, 0]
            convert_node_tracks(halves, self.scene)

    def test_key_limits_include_sampling_and_half_turn_keys(self):
        position = track('translation', {0: [1, 2, 3]})
        start = [0, 0, 0, 1]
        with mock.patch('scene3d_track_conversion.MAX_KEYS', 5):
            rotation = track('rotation', {0: start, 4: axis_angle(YAW, 1)})
            result = convert_node_tracks([position, rotation], self.scene)
            self.assertEqual(len(result[0]['keys']), 5)
            rotation['keys'][1]['time']['frame'] = 1_000_000
            self.refused('SCENE3D_TRACK_LIMIT', [position, rotation])
            rotation['keys'][1]['value'] = [0, 0, 0, -1]
            result = convert_node_tracks([position, rotation], self.scene)
            self.assertEqual(len(result[0]['keys']), 2)
        with mock.patch('scene3d_track_conversion.MAX_KEYS', 2):
            rotation = track('rotation', {0: start, 4: [0, 1, 0, 0]}, space='local')
            self.refused('SCENE3D_TRACK_LIMIT', [rotation])

    def test_combined_shot_budget_counts_existing_content_and_converted_keys(self):
        self.shot['metadata']['note'] = 'é😀' * 1000
        position = track('translation', {0: [1, 2, 3]})
        rotation = track('rotation', {0: [0, 0, 0, 1], 7: axis_angle(YAW, 1)}, space='local')
        tracks = [position, rotation]
        existing = dict(target='rig', property='visible', interpolation='step', keys=[dict(frame=0.0, value=True)])
        result = convert_node_tracks(tracks, self.scene, shot=self.shot)
        self.assertEqual(len(result[0]['keys']), 8)

        for before in ([], [existing]):
            with self.subTest(existing_tracks=len(before)):
                shot = dict(self.shot, tracks=before)
                combined = dict(shot, tracks=before + result)
                exact = len(canonical_bytes(combined))
                with mock.patch('scene3d_contracts.MAX_DOCUMENT_BYTES', exact):
                    self.assertEqual(convert_node_tracks(tracks, self.scene, shot=shot), result)
                with mock.patch('scene3d_contracts.MAX_DOCUMENT_BYTES', exact-1):
                    message = self.refused('SCENE3D_CONTRACT', tracks, shot=shot)
                    self.assertIn('Canonical manifest exceeds 16 MiB', message)

        # Once the first generated track exhausts the budget, later tracks are not built.
        limit = len(canonical_bytes(dict(self.shot, tracks=[result[1]]))) - 1
        with mock.patch('scene3d_contracts.MAX_DOCUMENT_BYTES', limit), \
                mock.patch.object(_Channels, 'track', autospec=True, side_effect=_Channels.track) as build:
            self.refused('SCENE3D_CONTRACT', tracks, shot=self.shot)
        self.assertEqual([call.args[1] for call in build.call_args_list], ['rotation'])

    def test_track_array_budget_without_shot(self):
        tracks = [track('translation', {0: [1, 2, 3]}, space='parent'),
                  track('scale', {0: [1]*3, 299: [2, 1, 1]}, space='local')]
        result = convert_node_tracks(tracks, self.scene)
        self.assertEqual(len(result[0]['keys']), 300)
        exact = len(json.dumps(result, separators=(',', ':'), ensure_ascii=False).encode('utf-8'))
        with mock.patch('scene3d_contracts.MAX_DOCUMENT_BYTES', exact):
            self.assertEqual(convert_node_tracks(tracks, self.scene), result)
        later = track('rotation', {0: [0, 0, 0, 1]}, node_id='rig', space='local')
        with mock.patch('scene3d_contracts.MAX_DOCUMENT_BYTES', exact-1), \
                mock.patch.object(_Channels, 'track', autospec=True, side_effect=_Channels.track) as build:
            message = self.refused('SCENE3D_CONTRACT', tracks + [later])
            self.assertIn('Canonical manifest exceeds 16 MiB', message)
        self.assertEqual([call.args[1] for call in build.call_args_list], ['scale', 'translation'])

    def test_malformed_input_gives_a_structured_error(self):
        good = track('translation', {0: [0, 0, 0], 5: [1, 1, 1]})
        def bad(**changes):
            return dict(deepcopy(good), **changes)
        def key(**changes):
            result = deepcopy(good)
            result['keys'][0].update(changes)
            return [result]
        for tracks in (None, {}, [], 'mesh', [None], [[]], [{}], [good]*4097, [bad(keys=None)], [bad(extra=1)],
                       key(time=dict(frame=-1)), key(time=dict(frame=True)), key(time=dict(frame=0.0)), key(time=dict(frame=6)),
                       key(value=[0, 0]), key(value=[0, 0, float('nan')]), key(value=[0, 0, 10**400]), key(value=True),
                       key(interpolation='ease'), [bad(extrapolation_after='cycle')], [good, deepcopy(good)],
                       [bad(coordinate_space='screen')], [bad(coordinate_space=None)],
                       [bad(target=dict(kind='node', node_id='missing', property='translation'))],
                       [bad(target=dict(kind='node', node_id=['mesh'], property='translation'))],
                       [bad(target=dict(kind='camera', camera_id='camera', property='translation'))]):
            with self.subTest(str(tracks)[:90]), self.assertRaises(RigError):
                convert_node_tracks(tracks, self.scene)
        self.refused('SCENE3D_TRACK_TARGET', [good, dict(deepcopy(good), id='second')])
        unsaid = {name: value for name, value in good.items() if name != 'coordinate_space'}
        self.refused('SCENE3D_TRACK_SPACE', [unsaid])
        for scene in (None, [], {}, dict(self.scene, nodes=[]), dict(self.scene, kind='scene3d-shot')):
            with self.subTest(scene=str(scene)[:40]), self.assertRaises(RigError):
                convert_node_tracks([good], scene)
        for shot in ({}, [], dict(self.shot, tracks=None)):
            with self.subTest(shot=str(shot)[:40]), self.assertRaises(RigError):
                convert_node_tracks([good], self.scene, shot=shot)

    def test_results_outside_the_shot_ranges(self):
        self.refused('SCENE3D_TRACK_RANGE', [track('translation', {1_000_001: [0, 0, 0]})])
        self.refused('SCENE3D_CONTRACT', [track('scale', {0: [1, 1, 1e8]}, space='local')])
        self.nodes['rig']['transform']['scale'] = [1e-4]*3
        self.refused('SCENE3D_TRACK_RANGE', [track('translation', {0: [1e8, 0, 0]}, space='world')])
        # A parent a billion kilometers out leaves no digits for a micrometer.
        self.nodes['root']['transform']['scale'] = [1e6]*3
        self.nodes['rig']['transform'].update(scale=[1, 1, 1], translation=[1e6]*3)
        self.refused('SCENE3D_TRACK_PRECISION', [track('translation', {0: [1/3, 1/3, 1/3]})])

    def test_scale_keys_must_be_well_conditioned_for_playback(self):
        unstable = [1e-5, 1, 1e6]
        self.shot['tracks'] = [dict(target='mesh', property='scale', interpolation='linear',
                                    keys=[dict(frame=0, value=unstable)])]
        validate_document(self.shot, 'shot')
        with self.assertRaisesRegex(RigError, 'Transform scale is numerically unstable'):
            self.world(0)
        self.shot['tracks'] = []
        for space in ('local', 'parent', 'world'):
            for kwargs in ({}, {'shot': self.shot}):
                with self.subTest(space=space, shot=bool(kwargs)):
                    self.refused('SCENE3D_CONTRACT', [track('scale', {0: unstable}, space=space)], **kwargs)
        limit = [.01, 1, 1e6]
        self.play([track('scale', {0: limit}, space='local')])
        expected = self.world(0, 'rig')[:3, :3] @ np.diag(limit)
        np.testing.assert_allclose(self.world(0)[:3, :3], expected, atol=1e-6, rtol=0)

    def test_linear_scale_at_ratio_boundary_plays_between_keys(self):
        low = [.0001, 1, 10000]
        for high in (low, [.0002, 2, 20000]):
            with self.subTest(high=high):
                self.play([track('scale', {0: low, 7: high}, space='local')])
                parent = self.world(0, 'rig')[:3, :3]
                for frame in (0, Fraction(1, 7), 3, Fraction(7, 2), 6, 7):
                    u = float(frame / 7)
                    expected = parent @ np.diag((1-u) * np.array(low) + u * np.array(high))
                    np.testing.assert_allclose(self.world(frame)[:3, :3], expected, atol=1e-6, rtol=0)

    def test_linear_transform_components_stay_within_key_bounds(self):
        for prop, value, duration, frame in (
                ('translation', [1e9, -1e9, 0], 14, 1),
                ('scale', [1e6]*3, 15, 2),
                ('scale', [math.nextafter(1e-8, math.inf)]*3, 10, 3)):
            with self.subTest(prop=prop, value=value):
                self.play([track(prop, {0: value, duration: value}, space='local')])
                pose = evaluate_scene(self.bundle, 'example-scene', 'example-shot', frame)
                self.assertEqual(pose['nodes']['mesh']['channels'][prop], value)


if __name__ == '__main__':
    unittest.main()
