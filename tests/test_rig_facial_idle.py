from copy import deepcopy
import unittest
from unittest.mock import patch

from rig_animation import evaluate_track, evaluate_animation, validate_animation
from rig_facial import refresh_gaze_eyelids
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError
from rig_math import axis_angle, qangle, quaternion, swing_twist
from rig_skeleton import neutral_pose, rotate_bone
from test_rig_specializations import eyelid_fixture
from rig_facial_idle import facial_idle_clip


def fixture():
    rig = eyelid_fixture()
    rig.manifest['id'] = 'idle-test'
    rig.manifest['limits'] = dict(DEFAULT_LIMITS)
    rig.manifest['controllers'].setdefault('ik', [])
    mesh = rig.geometry.by_id()['lid.right']
    mesh.morphs['blink'] = deepcopy(mesh.morphs['lift'])
    mesh.morph_defaults['blink'] = 0.
    rig.manifest['facial']['expressions']['blink'] = dict(
        schema_version=1, morphs={'lid.right::blink': 1.}, bones={}, incompatible=[])
    return rig


class FacialIdleTests(unittest.TestCase):
    def test_repeatable_blinks_and_phases(self):
        rig = fixture()
        a = facial_idle_clip(rig, duration=8, fps=30, seed=3, blink_rate_hz=2, reduced_motion=True)
        b = facial_idle_clip(rig, duration=8, fps=30, seed=3, blink_rate_hz=2, reduced_motion=True)
        self.assertEqual(a['tracks'], b['tracks'])
        self.assertNotEqual(a['tracks'], facial_idle_clip(rig, duration=8, fps=30, seed=4, blink_rate_hz=2, reduced_motion=True)['tracks'])
        validate_animation(rig, a)
        t = next(t for t in a['tracks'] if t['target'] == 'lid.right')
        index = list(rig.geometry.by_id()['lid.right'].morphs).index('blink')
        values = [v[index] for v in t['values']]
        peak = next(i for i, value in enumerate(values) if abs(value - 1.) < 1e-10)
        self.assertAlmostEqual(t['times'][peak] - t['times'][peak-1], .08)
        self.assertAlmostEqual(t['times'][peak+1] - t['times'][peak], .14)
        self.assertTrue(all(0 <= v <= 1 for v in values))

    def test_end_events_and_missing_controls(self):
        rig = fixture()
        clip = facial_idle_clip(rig, duration=.2, fps=24, seed=3, blink_rate_hz=100)
        track = next(t for t in clip['tracks'] if t['target'] == 'lid.right')
        self.assertEqual(track['times'][-1], .2)
        self.assertGreater(track['values'][-1][1], 0)
        self.assertLess(track['values'][-1][1], 1)
        rig.manifest['facial']['eyes'] = []
        rig.manifest['facial']['eyelids'] = []
        rig.manifest['facial']['expressions'] = {}
        with self.assertRaises(RigError) as error:
            facial_idle_clip(rig, duration=1, seed=1)
        self.assertEqual(error.exception.report['code'], 'RIG_FACIAL_IDLE_EMPTY')

    def test_inactive_overlay_cannot_overwrite_turning_root(self):
        rig = fixture()
        rig.manifest['facial']['expressions'] = {}
        root = rig.skeleton['root']
        base = rotate_bone(rig.skeleton, neutral_pose(rig.skeleton), root, axis_angle([0, 1, 0], .7))
        before = deepcopy(base)
        with self.assertRaises(RigError) as error:
            facial_idle_clip(rig, duration=4, reduced_motion=True)
        self.assertEqual(error.exception.report['code'], 'RIG_FACIAL_IDLE_EMPTY')
        self.assertEqual(base, before)
        self.assertGreater(qangle(base['bones'][root]['rotation'], [0, 0, 0, 1]), .1)

    def test_unowned_defaults_do_not_consume_key_budget(self):
        rig = fixture()
        rig.manifest['limits']['keyframes'] = 4
        clip = facial_idle_clip(rig, duration=.2, seed=3, blink_rate_hz=100)
        self.assertEqual([(t['target'], len(t['times'])) for t in clip['tracks']], [('lid.right', 4)])
        self.assertEqual(validate_animation(rig, clip)['keyframes'], 4)

    def test_shared_blink_rejects_over_budget_before_sampling_poses(self):
        rig = fixture()
        rig.manifest['facial']['expressions']['blink']['morphs'] = {'lift': 1.}
        for mesh in rig.geometry.meshes:
            mesh.morph_defaults['lift'] = 0.
        for duration, keys in ((.2, 8), (.04, 6)):
            with self.subTest(duration=duration):
                rig.manifest['limits']['keyframes'] = keys - 1
                with patch('rig_facial_idle.neutral_pose', wraps=neutral_pose) as sample:
                    with self.assertRaises(RigError) as error:
                        facial_idle_clip(rig, duration=duration, blink_rate_hz=100, reduced_motion=True)
                    self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_KEYFRAMES')
                    sample.assert_not_called()
                rig.manifest['limits']['keyframes'] = keys
                clip = facial_idle_clip(rig, duration=duration, blink_rate_hz=100, reduced_motion=True)
                self.assertEqual(validate_animation(rig, clip)['keyframes'], keys)

    def test_budget_counts_only_emitted_keys_before_validation(self):
        rig = fixture()
        blink = rig.manifest['facial']['expressions']['blink']
        blink['morphs'] = {'lift': 1., 'lid.left::lift': -1., 'blink': 1.}
        for default, keys in ((.25, 6), (0., 4)):
            with self.subTest(default=default):
                rig.geometry.by_id()['lid.left'].morph_defaults['lift'] = default
                rig.manifest['limits']['keyframes'] = keys
                clip = facial_idle_clip(rig, duration=.2, blink_rate_hz=100, reduced_motion=True)
                self.assertEqual(validate_animation(rig, clip)['keyframes'], keys)
                rig.manifest['limits']['keyframes'] = keys - 1
                with patch('rig_facial_idle.validate_animation'), self.assertRaises(RigError) as error:
                    facial_idle_clip(rig, duration=.2, blink_rate_hz=100, reduced_motion=True)
                self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_KEYFRAMES')

    def test_eye_and_gaze_budget_checked_before_validation(self):
        rig = fixture()
        for keys in (7, 11):
            rig.manifest['limits']['keyframes'] = keys
            with self.subTest(keys=keys), patch('rig_facial_idle.validate_animation'):
                with self.assertRaises(RigError) as error:
                    facial_idle_clip(rig, duration=1.2, blink_rate_hz=0)
                self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_KEYFRAMES')

    def test_unscheduled_blinks_do_not_claim_mesh(self):
        for rate in (0, .01):
            with self.subTest(rate=rate):
                rig = fixture()
                rig.manifest['limits']['keyframes'] = 12
                clip = facial_idle_clip(rig, duration=1.2, seed=0, blink_rate_hz=rate)
                self.assertEqual({t['target'] for t in clip['tracks']},
                                 {'eye.left', 'eye.right', 'lid.left'})
                self.assertEqual(validate_animation(rig, clip)['keyframes'], 12)
                with self.assertRaises(RigError) as error:
                    facial_idle_clip(rig, duration=1.2, seed=0, blink_rate_hz=rate,
                                     reduced_motion=True)
                self.assertEqual(error.exception.report['code'], 'RIG_FACIAL_IDLE_EMPTY')

    def test_bone_blink_requires_a_scheduled_event(self):
        rig = fixture()
        blink = rig.manifest['facial']['expressions']['blink']
        blink['bones'] = {'head': {'rotation': axis_angle([1, 0, 0], .1).tolist()}}
        for rate in (0, .01):
            with self.subTest(rate=rate):
                clip = facial_idle_clip(rig, duration=1.2, seed=0, blink_rate_hz=rate)
                self.assertTrue(any(t['target'] == 'eye.left' for t in clip['tracks']))
        with self.assertRaises(RigError) as error:
            facial_idle_clip(rig, duration=1.2, seed=0, blink_rate_hz=100)
        self.assertEqual(error.exception.report['code'], 'RIG_FACIAL_IDLE_BLINK')

    def test_blink_and_gaze_cannot_share_an_active_channel(self):
        rig = fixture()
        blink = rig.manifest['facial']['expressions']['blink']
        for target in ('lid.left::lift', 'lift'):
            with self.subTest(target=target):
                blink['morphs'] = {target: 1.}
                with self.assertRaises(RigError) as error:
                    facial_idle_clip(rig, duration=1.2, seed=3, blink_rate_hz=100)
                self.assertEqual(error.exception.report['code'], 'RIG_FACIAL_IDLE_BLINK')
                facial_idle_clip(rig, duration=1.2, seed=3, blink_rate_hz=100, reduced_motion=True)
                facial_idle_clip(rig, duration=1.2, seed=3, blink_rate_hz=.01)

    def test_distinct_blink_and_gaze_channels_can_share_a_mesh_or_name(self):
        rig = fixture()
        left = rig.geometry.by_id()['lid.left']
        left.morphs['close'] = deepcopy(left.morphs['lift'])
        rig.manifest['facial']['expressions']['blink']['morphs'] = {'close': 1., 'lid.right::lift': 1.}
        clip = facial_idle_clip(rig, duration=1.2, seed=3, blink_rate_hz=100)
        tracks = {t['target']: t for t in clip['tracks']}
        peak = tracks['lid.left']['values'][2]
        self.assertAlmostEqual(peak[0], .25)
        self.assertAlmostEqual(peak[1], 1.)
        self.assertAlmostEqual(tracks['lid.right']['values'][2][0], 1.)

    def test_qualified_blink_name_inside_another_morph(self):
        rig = fixture()
        left = rig.geometry.by_id()['lid.left']
        left.morphs['lid.right::blink'] = deepcopy(left.morphs['lift'])
        rig.manifest['facial']['expressions']['blink']['morphs'] = {
            'lid.right::blink': .4, 'lid.left::lid.right::blink': .6}
        clip = facial_idle_clip(rig, duration=.2, seed=3, blink_rate_hz=100, reduced_motion=True)
        tracks = {t['target']: t for t in clip['tracks']}
        for mesh, morph, peak in (('lid.right', 'blink', .4), ('lid.left', 'lid.right::blink', .6)):
            index = list(rig.geometry.by_id()[mesh].morphs).index(morph)
            self.assertAlmostEqual(max(row[index] for row in tracks[mesh]['values']), peak)

    def test_normalized_locked_eye_does_not_consume_keys(self):
        rig = fixture()
        eye = next(b for b in rig.skeleton['bones'] if b['id'] == 'eye.left')
        eye['rest']['rotation'] = axis_angle([7, -2, 1], .6).tolist()
        rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='lock', bone='eye.left', type='locked')]
        rig.manifest['limits']['keyframes'] = 8
        clip = facial_idle_clip(rig, duration=1.2, seed=0, blink_rate_hz=0)
        self.assertEqual({t['target']: len(t['times']) for t in clip['tracks']},
                         {'eye.right': 4, 'lid.left': 4})

    def test_unconstrained_eye_keeps_lid_neutral_until_first_dart(self):
        self.assert_neutral_before_dart([.25, 0., 0., .968245320153937], [])

    def test_partial_lock_keeps_rotated_eye_neutral_until_first_dart(self):
        lock = dict(schema_version=1, id='yaw-only', bone='eye.left', type='locked', axes=[0, 2])
        self.assert_neutral_before_dart([.5, .011, .5, .7070212160890224], [lock])

    def assert_neutral_before_dart(self, rotation, constraints):
        rig = fixture()
        eye = next(b for b in rig.skeleton['bones'] if b['id'] == 'eye.left')
        eye['rest']['rotation'] = rotation
        rest = quaternion(rotation).tolist()
        rig.manifest['facial']['eyelids'][0]['down_radians'] = 1e-17
        rig.manifest['controllers']['constraints'] = constraints
        default = rig.geometry.by_id()['lid.left'].morph_defaults['lift']
        clip = facial_idle_clip(rig, duration=1.2, seed=0, blink_rate_hz=0)
        tracks = {t['target']: t for t in clip['tracks']}
        rotations, lid = tracks['eye.left'], tracks['lid.left']
        self.assertEqual(rotations['times'], lid['times'])
        self.assertNotEqual(rotations['values'][2], rest)
        for i in (0, 1):
            time = lid['times'][i]
            with self.subTest(time=time):
                self.assertEqual(lid['values'][i][0], default)
                self.assertEqual(rotations['values'][i], rest)
                pose = evaluate_animation(rig, clip, time)['pose']
                self.assertEqual(pose['bones']['eye.left']['rotation'], rest)
                self.assertEqual(refresh_gaze_eyelids(rig, pose)['morphs']['lid.left']['lift'], default)

    def test_partial_lock_preserves_tiny_pitch_at_rotated_moving_keys(self):
        pitch_rest = [.047981570123249925, 0., 0., .9988482211670138]
        mixed_rest = [.5, .011, .5, .7070212160890224]
        for rest in (pitch_rest, mixed_rest):
            rig = fixture()
            eye = next(b for b in rig.skeleton['bones'] if b['id'] == 'eye.left')
            eye['rest']['rotation'] = rest
            rig.manifest['facial']['eyelids'][0]['down_radians'] = 2e-16
            rig.manifest['controllers']['constraints'] = [dict(
                schema_version=1, id='pitch-only', bone='eye.left', type='locked', axes=[1, 2])]
            clip = facial_idle_clip(rig, duration=1.2, seed=0, blink_rate_hz=0,
                                    saccade_amplitude_deg=3.6e-13)
            tracks = {t['target']: t for t in clip['tracks']}
            rotations, lid = tracks['eye.left'], tracks['lid.left']
            self.assertEqual(rotations['times'], lid['times'])
            for i in (2, 3):
                time = lid['times'][i]
                with self.subTest(rest=rest, time=time):
                    rotation = rotations['values'][i]
                    self.assertNotEqual(rotation, rotations['values'][0])
                    pose = evaluate_animation(rig, clip, time)['pose']
                    refreshed = refresh_gaze_eyelids(rig, pose)
                    self.assertAlmostEqual(lid['values'][i][0], refreshed['morphs']['lid.left']['lift'])
                    if rest == pitch_rest:
                        self.assertGreater(rotation[0], rest[0])
                        self.assertEqual(rotation[1:3], [0., 0.])
                        self.assertEqual(pose['bones']['eye.left']['rotation'], rotation)

    def test_moving_eye_playback_matches_baked_lid(self):
        for amplitude, seed, locked in ((3., 0, False), (1e-8, 0, False), (3e-7, 6, True), (1e-8, 6, True)):
            with self.subTest(amplitude=amplitude, locked=locked):
                rig = fixture()
                rig.manifest['facial']['eyelids'][0].update(up_radians=1e-16, down_radians=1e-16)
                if locked:
                    rig.manifest['controllers']['constraints'] = [dict(
                        schema_version=1, id='pitch-only', bone='eye.left', type='locked', axes=[1, 2])]
                clip = facial_idle_clip(rig, duration=1.2, seed=seed, blink_rate_hz=0,
                                        saccade_amplitude_deg=amplitude)
                eye = next(t for t in clip['tracks'] if t['target'] == 'eye.left')
                if locked:
                    self.assertTrue(all(q[1:3] == [0., 0.] for q in eye['values']))
                lid = next(t for t in clip['tracks'] if t['target'] == 'lid.left')
                self.assertTrue(any(abs(weights[0] - .25) > .1 for weights in lid['values']))
                for time, weights in zip(lid['times'], lid['values']):
                    evaluated = evaluate_animation(rig, clip, time)['pose']
                    refreshed = refresh_gaze_eyelids(rig, evaluated)
                    self.assertAlmostEqual(weights[0], refreshed['morphs']['lid.left']['lift'])

    def test_small_swing_limits_keep_baked_lids_in_sync(self):
        for kind in ('ball', 'swing-twist'):
            with self.subTest(kind=kind):
                rig = fixture()
                rig.manifest['facial']['eyelids'][0]['down_radians'] = .05
                limit = dict(schema_version=1, id='limit', bone='eye.left', type=kind, swing=.049)
                if kind == 'swing-twist':
                    limit.update(axis=[0, 1, 0], minimum=-1., maximum=1.)
                rig.manifest['controllers']['constraints'] = [limit]
                clip = facial_idle_clip(rig, duration=1.2, seed=2, blink_rate_hz=0,
                                        saccade_amplitude_deg=15)
                tracks = {t['target']: t for t in clip['tracks']}
                eye, lid = tracks['eye.left'], tracks['lid.left']
                self.assertEqual(eye['times'], lid['times'])
                angles = []
                for time, rotation, weights in zip(eye['times'], eye['values'], lid['values']):
                    swing = rotation if kind == 'ball' else swing_twist(rotation, limit['axis'])[0]
                    angles.append(qangle(swing))
                    with self.subTest(time=time):
                        self.assertLessEqual(angles[-1], limit['swing'] + 1e-12)
                        pose = evaluate_animation(rig, clip, time)['pose']
                        self.assertLess(qangle(rotation, pose['bones']['eye.left']['rotation']), 1e-12)
                        refreshed = refresh_gaze_eyelids(rig, pose)
                        self.assertAlmostEqual(weights[0], refreshed['morphs']['lid.left']['lift'], places=12)
                self.assertAlmostEqual(max(angles), limit['swing'], places=12)

    def test_non_idempotent_eye_constraints_are_rejected(self):
        rig = fixture()
        for kind in ('copy-rotation', 'aim'):
            rig.manifest['controllers']['constraints'] = [dict(
                schema_version=1, id='follow', bone='eye.left', type=kind,
                target='head', influence=.5)]
            with self.subTest(kind=kind), self.assertRaises(RigError) as error:
                facial_idle_clip(rig, duration=4, seed=8)
            self.assertEqual(error.exception.report['code'], 'RIG_FACIAL_IDLE_CONSTRAINT')
        rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='lock1', bone='eye.left', type='locked'),
            dict(schema_version=1, id='lock2', bone='eye.left', type='locked')]
        with self.assertRaises(RigError) as error:
            facial_idle_clip(rig, duration=4, seed=8)
        self.assertEqual(error.exception.report['code'], 'RIG_FACIAL_IDLE_CONSTRAINT')

    def test_reduced_motion_and_constrained_lids(self):
        rig = fixture()
        rig.manifest['controllers']['constraints'] = [dict(schema_version=1, id='left-limit', bone='eye.left', type='locked')]
        clip = facial_idle_clip(rig, duration=4, seed=8, blink_rate_hz=1, saccade_amplitude_deg=10)
        self.assertEqual(clip['tracks'], facial_idle_clip(rig, duration=4, seed=8, blink_rate_hz=1, saccade_amplitude_deg=10)['tracks'])
        self.assertTrue(any(t['target'] == 'eye.right' for t in clip['tracks']))
        for track in clip['tracks']:
            if track['target'] == 'eye.left':
                self.assertTrue(all(qangle(v, [0, 0, 0, 1]) < 1e-7 for v in track['values']))
        lid = next(t for t in clip['tracks'] if t['target'] == 'lid.left')
        for t, weights in zip(lid['times'], lid['values']):
            pose = neutral_pose(rig.skeleton)
            for track in clip['tracks']:
                if track['path'] == 'rotation':
                    pose['bones'][track['target']] = {'rotation': evaluate_track(track, t).tolist()}
            evaluated = evaluate_animation(rig, clip, t)['pose']
            expected = refresh_gaze_eyelids(rig, evaluated)['morphs']['lid.left']['lift']
            self.assertAlmostEqual(weights[0], expected)
        reduced = facial_idle_clip(rig, duration=4, seed=8, reduced_motion=True)
        self.assertFalse(any(t['target'].startswith('eye.') for t in reduced['tracks']))


    def brow_fixture(self):
        rig = fixture()
        # The authored expression deliberately uses a bare name shared by two
        # meshes; resolution must preserve both full-width mesh tracks.
        rig.manifest['facial']['expressions']['brow-emphasis'] = dict(
            schema_version=1, morphs={'lift': .8}, bones={}, incompatible=[])
        return rig

    def test_speech_brow_peak_is_smoothed_and_playable(self):
        rig = self.brow_fixture()
        clip = facial_idle_clip(
            rig, duration=1., fps=24, seed=3, blink_rate_hz=0,
            reduced_motion=True, speech_envelope=[(0., 0.), (.4, 1.), (.8, 0.)],
            brow_expression='brow-emphasis')
        self.assertEqual(validate_animation(rig, clip)['keyframes'], sum(len(t['times']) for t in clip['tracks']))
        tracks = {t['target']: t for t in clip['tracks'] if t['path'] == 'weights'}
        self.assertIn('lid.left', tracks)
        self.assertIn('lid.right', tracks)
        index = list(rig.geometry.by_id()['lid.left'].morphs).index('lift')
        track = tracks['lid.left']
        samples = [evaluate_animation(rig, clip, time)['pose']['morphs']['lid.left']['lift']
                   for time in (.2, .4, .6, .8, .9)]
        self.assertGreater(samples[1], samples[0])
        self.assertGreater(samples[1], samples[2])
        self.assertTrue(all(-1.5 <= value <= 1.5 for value in samples))
        self.assertEqual(track['values'][0][index], rig.geometry.by_id()['lid.left'].morph_defaults['lift'])
        self.assertEqual(track['times'][-1], 1.)

    def test_silent_envelope_preserves_defaults_and_end_clips(self):
        rig = self.brow_fixture()
        clip = facial_idle_clip(
            rig, duration=.5, seed=3, blink_rate_hz=100, reduced_motion=True,
            speech_envelope=[(0., 0.), (.25, 0.), (.5, 0.)],
            brow_expression='brow-emphasis')
        track = next(t for t in clip['tracks'] if t['target'] == 'lid.left')
        index = list(rig.geometry.by_id()['lid.left'].morphs).index('lift')
        default = rig.geometry.by_id()['lid.left'].morph_defaults['lift']
        self.assertTrue(all(row[index] == default for row in track['values']))
        self.assertEqual(track['times'][-1], .5)
        self.assertTrue(all(abs(value) <= 1.5 for row in track['values'] for value in row))

    def test_close_speech_peaks_and_release_tail_clip_at_duration(self):
        rig = self.brow_fixture()
        clip = facial_idle_clip(
            rig, duration=.5, blink_rate_hz=0, reduced_motion=True,
            speech_envelope=[(0., 0.), (.35, 1.), (.4, .8), (.45, 0.), (.5, 0.)],
            brow_expression='brow-emphasis')
        track = next(t for t in clip['tracks'] if t['target'] == 'lid.left')
        index = list(rig.geometry.by_id()['lid.left'].morphs).index('lift')
        default = rig.geometry.by_id()['lid.left'].morph_defaults['lift']
        final = evaluate_animation(rig, clip, .5)['pose']['morphs']['lid.left']['lift']
        peak = max(row[index] for row in track['values'])
        self.assertGreater(peak, default)
        self.assertGreaterEqual(final, default)
        self.assertLessEqual(final, peak)
        self.assertEqual(track['times'][-1], .5)

    def test_speech_envelope_rejects_invalid_times_amplitudes_and_missing_brow(self):
        invalid = ([(.2, .5), (.2, .8)], [(-.1, .2)], [(0., -0.1)], [(0., 1.1)],
                   [(0., float('nan'))], [(0., 0.), (1.1, .5)])
        for envelope in invalid:
            with self.subTest(envelope=envelope):
                rig = self.brow_fixture()
                with self.assertRaises(RigError):
                    facial_idle_clip(rig, duration=1., speech_envelope=envelope,
                                     brow_expression='brow-emphasis')
        with self.assertRaises(RigError):
            facial_idle_clip(self.brow_fixture(), duration=1., speech_envelope=[(0., 0.), (.5, 1.)])

    def test_speech_brow_rejects_bone_controls_and_blink_channel_overlap(self):
        rig = self.brow_fixture()
        rig.manifest['facial']['expressions']['brow-emphasis']['bones'] = {
            'head': {'rotation': axis_angle([1, 0, 0], .1).tolist()}}
        with self.assertRaises(RigError):
            facial_idle_clip(rig, duration=1., speech_envelope=[(0., 0.), (.5, 1.)],
                             brow_expression='brow-emphasis')
        rig = self.brow_fixture()
        rig.manifest['facial']['expressions']['brow-emphasis']['morphs'] = {'lid.right::blink': .5}
        with self.assertRaises(RigError):
            facial_idle_clip(rig, duration=1., seed=3, blink_rate_hz=100,
                             speech_envelope=[(0., 0.), (.5, 1.)], brow_expression='brow-emphasis')


if __name__ == '__main__':
    unittest.main()
