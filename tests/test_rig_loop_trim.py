from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import json
import tempfile
import unittest

import numpy as np
from rig_test_helpers import fixture
from rig_animation import evaluate_animation, evaluate_track, validate_animation
from rig_errors import RigError
from rig_loop_trim import extract_root_motion, restore_root_motion


class RootMotionTests(unittest.TestCase):
    def test_decimal_key_round_trip_direct_and_json(self):
        self.track['values'][1][0] = Decimal('3.25')
        outputs = extract_root_motion(self.rig, self.clip)
        self.assertIsInstance(self.track['values'][1][0], Decimal)
        for serialized in (False, True):
            with self.subTest(serialized=serialized):
                pair = json.loads(json.dumps(outputs, allow_nan=False)) if serialized else outputs
                restored = restore_root_motion(self.rig, *pair)
                self.assertEqual(restored, self.clip)
                self.assertIsInstance(restored['tracks'][-1]['values'][1][0], float)

    def test_cubic_numbers_use_playback_precision(self):
        self.track.update(interpolation='CUBICSPLINE',
                          in_tangents=[[Decimal('1.1'), 0., -1.]] * 3,
                          out_tangents=[[2., Fraction(1, 3), Fraction(2, 3)]] * 3)
        self.track['times'][1] = Decimal('0.6')
        self.track['values'][0][2] = Decimal('-3.1')
        outputs = extract_root_motion(self.rig, self.clip)
        for pair in (outputs, json.loads(json.dumps(outputs, allow_nan=False))):
            restored = restore_root_motion(self.rig, *pair)
            for time in (.4, .6, .8):
                np.testing.assert_array_equal(evaluate_track(restored['tracks'][-1], time),
                                              evaluate_track(self.track, time))

    def test_complex_tangent_rejected_before_extraction(self):
        self.track.update(interpolation='CUBICSPLINE',
                          in_tangents=[[1j, 0., -1.]] * 3,
                          out_tangents=[[2., 0., 3.]] * 3)
        with self.assertRaises(RigError):
            extract_root_motion(self.rig, self.clip)

    def test_decimal_overflow_rejected_before_extraction(self):
        self.track['values'][1][0] = Decimal('1e500')
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')

    def test_step_loop_uses_serialized_endpoint_precision(self):
        self.clip.update(duration=.6, loop=True, tracks=[self.track])
        self.track.update(interpolation='STEP', times=[0., .3, np.float32(.6)],
                          values=[[2., 0., -3.], [3., 1., -1.], [5., 0., 4.]])
        validate_animation(self.rig, self.clip)
        # The last key is within validation tolerance but still after playback ends.
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_VERTICAL_LOOP')
        np.testing.assert_array_equal(evaluate_track(self.track, .6), [3., 1., -1.])

    def test_step_endpoint_round_trip_direct_and_json(self):
        self.clip.update(loop=True, tracks=[self.track])
        self.track.update(interpolation='STEP', times=[0., .3, np.float32(.6)],
                          values=[[2., 0., -3.], [3., 0., -1.], [5., 0., 4.]])
        for duration, key in ((.6, 1), (np.float32(.6), 2)):
            with self.subTest(duration=duration):
                self.clip['duration'] = duration
                outputs = extract_root_motion(self.rig, self.clip)
                expected = self.track['values'][key]
                pose = evaluate_animation(self.rig, self.clip, .6, loop=True,
                                          constraints=False, contacts=False)['pose']
                np.testing.assert_array_equal(pose['bones'][self.root]['translation'], [3., 0., -1.])
                np.testing.assert_array_equal(evaluate_track(self.track, duration), expected)
                for stationary, motion in (outputs, json.loads(json.dumps(outputs))):
                    restored = restore_root_motion(self.rig, stationary, motion)
                    np.testing.assert_array_equal(
                        evaluate_track(restored['tracks'][0], restored['duration']), expected)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        self.clip = deepcopy(self.rig.clips['bend'])
        self.root = self.rig.skeleton['root']
        self.track = dict(schema_version=1, target=self.root, path='translation',
                          interpolation='LINEAR', times=[.2, .6, 1.],
                          values=[[2., 1., -3.], [3., 2., -1.], [5., .5, 4.]])
        self.clip['tracks'].append(self.track)
        self.clip['root_motion'] = 'embedded'
        self.clip['loop'] = False

    def test_event_dispatch_matches_json_precision(self):
        marker = dict(schema_version=1, time=np.float32(4.2), type='marker', target=self.root)
        self.clip.update(duration=5., events=[marker])
        stationary, motion = extract_root_motion(self.rig, self.clip)
        restored = restore_root_motion(self.rig, *json.loads(json.dumps([stationary, motion])))
        for clip in (self.clip, stationary, restored):
            for time, expected in ((4.2, []), (float(marker['time']), [marker])):
                with self.subTest(mode=clip['root_motion'], time=time):
                    self.assertEqual(evaluate_animation(self.rig, clip, time)['events'], expected)

    def test_fractional_loop_boundary_survives_conversion_and_json(self):
        marker = dict(schema_version=1, time=0, type='marker', target=self.root)
        child = dict(schema_version=1, target='b1', path='translation', interpolation='STEP',
                     values=[[0, 1, 0], [0, 2, 0]])
        self.clip.update(loop=True, tracks=[self.track, child], events=[marker])
        self.track['values'] = [[0, 0, 0], [1, 0, 0]]
        for duration, cycles, time in ((Fraction(1, 10), 10, 1), (Fraction(1, 3), 3, 1),
                                       # Three times float(3/11) lands one float below 9/11.
                                       (Fraction(3, 11), 3, 9 / 11),
                                       (np.float32(.3), 2, 2 * float(np.float32(.3))),
                                       (Fraction.from_float(1.0000005), 2, 2.000001),
                                       (1.0000004, 5, 5.000002), (1.0000004, 3, 3.0000012),
                                       (1.0000005, 2, 2.000001), (1.0000015, 4, 4.000006)):
            self.clip['duration'] = duration
            self.track['times'] = [0, duration]
            child['times'] = [0, duration / 2]
            stationary, motion = extract_root_motion(self.rig, self.clip)
            restored = restore_root_motion(self.rig, *json.loads(json.dumps([stationary, motion])))
            for name, clip in (('original', self.clip), ('stationary', stationary), ('restored', restored)):
                with self.subTest(duration=duration, cycles=cycles, clip=name):
                    frame = evaluate_animation(self.rig, clip, time, loop=True)
                    self.assertEqual((frame['cycle'], frame['time']), (cycles, 0.))
                    self.assertEqual(frame['pose']['bones']['b1']['translation'], child['values'][0])
                    self.assertEqual(frame['events'], [marker])
                    self.assertEqual(frame['root_motion'][0], 0 if name == 'stationary' else cycles)
                    previous = float(np.nextafter(float(time), 0.))
                    before = evaluate_animation(self.rig, clip, previous, loop=True)
                    period = duration if isinstance(duration, Fraction) else Fraction(float(duration))
                    local = Fraction(previous) - (cycles - 1) * period
                    self.assertEqual((before['cycle'], before['time']), (cycles - 1, float(local)))
                    self.assertEqual(before['pose']['bones']['b1']['translation'], child['values'][1])
                    self.assertEqual(before['events'], [])

    def test_fractional_loop_preserves_sub_float_remainders(self):
        duration = Fraction(1, 10)
        self.track.update(times=[0, duration], values=[[0, 0, 0], [1, 0, 0]])
        self.clip.update(duration=duration, loop=True, tracks=[self.track])
        delta = Fraction(1, 10**18)
        for time in (1 - delta, 1 + delta):
            with self.subTest(time=time):
                frame = evaluate_animation(self.rig, self.clip, time, loop=True)
                cycles, local = divmod(time, duration)
                self.assertEqual((frame['cycle'], frame['time']), (cycles, float(local)))

    def test_conversion_rejects_loop_duration_lost_in_json(self):
        duration = Fraction(1, 10) + Fraction(1, 10**20)
        self.track.update(times=[0, duration], values=[[0, 0, 0], [1, 0, 0]])
        self.clip.update(duration=duration, loop=True, tracks=[self.track])
        self.assertEqual(evaluate_animation(self.rig, self.clip, 1, loop=True)['cycle'], 9)
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_DURATION')
        self.clip['loop'] = False
        stationary, motion = extract_root_motion(self.rig, self.clip)
        restored = restore_root_motion(self.rig, *json.loads(json.dumps([stationary, motion])))
        self.assertEqual(evaluate_animation(self.rig, restored, 1)['pose'],
                         evaluate_animation(self.rig, self.clip, 1)['pose'])

    def test_exact_sample_time_when_loop_period_loses_precision_in_json(self):
        marker = dict(schema_version=1, time=0, type='marker', target=self.root)
        child = dict(schema_version=1, target='b1', path='translation', interpolation='STEP',
                     values=[[0, 1, 0], [0, 2, 0]])
        self.clip.update(loop=True, tracks=[self.track, child], events=[marker])
        self.track.update(interpolation='STEP', values=[[0, 0, 0], [2, 0, 0], [5, 0, 0]])
        for duration, samples, child_y, root_x in (
            (Fraction(1, 10) + Fraction(1, 10**20), (1, 1.0, np.float32(1)), 2, 50),
            (Decimal('0.10000000000000000001'), (0.3,), 2, 12),
            (Fraction(1, 10) + Fraction(1, 10**18), (0.1,), 1, 5),
            (Decimal('0.09999999999999999999'), (1.0,), 1, 50),
        ):
            self.clip['duration'] = duration
            child['times'] = [0, duration / 2]
            self.track['times'] = [*child['times'], duration]
            for time in samples:
                with self.subTest(duration=duration, time=time, sample_type=type(time).__name__):
                    cycle, local = divmod(Fraction(float(time)), Fraction(duration))
                    frame = evaluate_animation(self.rig, self.clip, time, loop=True)
                    self.assertEqual((frame['cycle'], frame['time']), (cycle, float(local)))
                    self.assertEqual(frame['pose']['bones']['b1']['translation'], [0, child_y, 0])
                    self.assertEqual(frame['events'], [marker] if child_y == 1 else [])
                    self.assertEqual(frame['root_motion'][0], root_x)

    def test_event_beyond_duration_at_json_precision(self):
        for time, duration in ((np.float32(4.3), 4.3), (4.2, np.float32(4.2)),
                               (Decimal('1.00000000000000001'), 1.0),
                               (1.0, Decimal('0.99999999999999999'))):
            with self.subTest(time=time, duration=duration):
                marker = dict(schema_version=1, time=time, type='marker', target=self.root)
                self.clip.update(duration=duration, events=[marker])
                with self.assertRaises(RigError) as caught:
                    validate_animation(self.rig, self.clip)
                self.assertEqual(caught.exception.report['code'], 'RIG_EVENT_TIME')
                with self.assertRaises(RigError) as caught:
                    extract_root_motion(self.rig, self.clip)
                self.assertEqual(caught.exception.report['code'], 'RIG_EVENT_TIME')

    def test_nonfinite_horizontal_samples_rejected_before_extraction(self):
        for field, axis in (('values', 0), ('in_tangents', 2), ('out_tangents', 0)):
            with self.subTest(field=field):
                track = deepcopy(self.track)
                if field != 'values':
                    track.update(interpolation='CUBICSPLINE',
                                 in_tangents=deepcopy(track['values']),
                                 out_tangents=deepcopy(track['values']))
                track[field][1][axis] = np.float32('nan')
                self.clip['tracks'][-1] = track
                with self.assertRaises(RigError) as caught:
                    extract_root_motion(self.rig, self.clip)
                self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')

    def test_round_trip_interpolations(self):
        for mode in ('LINEAR', 'STEP', 'CUBICSPLINE'):
            with self.subTest(mode=mode):
                self.track['interpolation'] = mode
                if mode == 'CUBICSPLINE':
                    self.track['in_tangents'] = [[2., 1., -1.], [-3., 2., 4.], [1., -1., 3.]]
                    self.track['out_tangents'] = [[3., 2., 4.], [-2., 1., 3.], [1., 0., -2.]]
                before = deepcopy(self.clip)
                stationary, motion = extract_root_motion(self.rig, self.clip)
                self.assertEqual(self.clip, before)
                self.assertEqual(stationary['root_motion'], 'in-place')
                self.assertEqual(stationary['tracks'][:-1], before['tracks'][:-1])
                validate_animation(self.rig, stationary)
                restored = restore_root_motion(self.rig, stationary, motion)
                validate_animation(self.rig, restored)
                self.assertEqual(restored['root_motion'], 'embedded')
                self.assertEqual(restored, before)
                for time in np.linspace(0, 1, 101):
                    original = evaluate_track(before['tracks'][-1], time)
                    fixed = evaluate_track(stationary['tracks'][-1], time)
                    again = evaluate_track(restored['tracks'][-1], time)
                    np.testing.assert_allclose(fixed[[0, 2]], [2., -3.], atol=1e-4, rtol=0)
                    self.assertAlmostEqual(fixed[1], original[1])
                    np.testing.assert_allclose(again, original, atol=1e-10, rtol=0)
                    for a, b in zip(before['tracks'][:-1], stationary['tracks'][:-1]):
                        np.testing.assert_allclose(evaluate_track(a, time), evaluate_track(b, time))

    def test_vertical_loop_rejected_and_level_loop_playback(self):
        stationary, motion = extract_root_motion(self.rig, self.clip)
        stationary['loop'] = True
        with self.assertRaises(RigError) as caught:
            restore_root_motion(self.rig, stationary, motion)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_VERTICAL_LOOP')
        self.clip['loop'] = True
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_VERTICAL_LOOP')
        self.track['values'][-1][1] = self.track['values'][0][1]
        stationary, motion = extract_root_motion(self.rig, self.clip)
        restored = restore_root_motion(self.rig, stationary, motion)
        for time in (0.99, 1.0, 1.25, 2.25):
            def root(clip):
                return evaluate_animation(self.rig, clip, time, loop=True, constraints=False, contacts=False)['pose']['bones'][self.root]['translation']
            original, fixed, again = root(self.clip), root(stationary), root(restored)
            self.assertAlmostEqual(fixed[1], original[1])
            np.testing.assert_allclose(again, original)
            np.testing.assert_allclose([fixed[0], fixed[2]], [2., -3.])

    def test_shared_rows_round_trip(self):
        self.track['interpolation'] = 'CUBICSPLINE'
        tangents = [[1., 0., 2.], [2., 1., 3.], [3., 2., 4.]]
        self.track['in_tangents'] = tangents
        self.track['out_tangents'] = tangents
        other = next(b['id'] for b in self.rig.skeleton['bones'] if b['id'] != self.root)
        other_track = dict(schema_version=1, target=other, path='translation',
                           interpolation='LINEAR', times=self.track['times'],
                           values=self.track['values'])
        self.clip['tracks'].append(other_track)
        before = deepcopy(self.clip)
        stationary, motion = extract_root_motion(self.rig, self.clip)
        self.assertEqual(stationary['tracks'][-1], before['tracks'][-1])
        restored = restore_root_motion(self.rig, stationary, motion)
        self.assertEqual(restored, before)
        for time in np.linspace(0, 1, 21):
            np.testing.assert_allclose(evaluate_track(restored['tracks'][-2], time),
                                       evaluate_track(before['tracks'][-2], time))
        # Restoration must also leave aliased non-root rows alone.
        stationary['tracks'][-1]['values'] = stationary['tracks'][-2]['values']
        restored = restore_root_motion(self.rig, stationary, motion)
        self.assertEqual(restored['tracks'][-1], stationary['tracks'][-1])

    def test_numpy_coordinates_and_tangents_round_trip(self):
        for mode in ('LINEAR', 'CUBICSPLINE'):
            with self.subTest(mode=mode):
                self.track['interpolation'] = mode
                self.track['values'][1][0] = np.float64(3.0)
                self.track['values'][2][2] = np.float64(4.0)
                if mode == 'CUBICSPLINE':
                    self.track['in_tangents'] = [[np.float64(1), 0., -1.]] * 3
                    self.track['out_tangents'] = [[2., 0., np.float64(3)]] * 3
                before = deepcopy(self.clip)
                stationary, motion = extract_root_motion(self.rig, self.clip)
                self.assertEqual(restore_root_motion(self.rig, stationary, motion), before)

    def test_float32_round_trip_direct_and_json(self):
        for mode in ('LINEAR', 'CUBICSPLINE'):
            with self.subTest(mode=mode):
                self.track['interpolation'] = mode
                self.track['values'][1][0] = np.float32(3.1)
                if mode == 'CUBICSPLINE':
                    self.track['values'][0] = list(map(np.float32, [2., 1.1, -3.]))
                    self.track['in_tangents'] = [[np.float32(1.2), 0., -1.]] * 3
                    self.track['out_tangents'] = [[2., np.float32(.3), np.float32(3.)]] * 3
                    self.track['times'][1] = np.float32(.6)
                    self.clip['duration'] = np.float32(1.)
                before = deepcopy(self.clip)
                stationary, motion = extract_root_motion(self.rig, self.clip)
                self.assertIsInstance(self.track['values'][1][0], np.float32)
                self.assertEqual(restore_root_motion(self.rig, stationary, motion), before)
                saved = json.dumps([stationary, motion], allow_nan=False)
                restored = restore_root_motion(self.rig, *json.loads(saved))
                for time in (.45, .6, .8):
                    np.testing.assert_array_equal(evaluate_track(self.track, time),
                                                  evaluate_track(restored['tracks'][-1], time))
                self.assertEqual(restored, before)

    def test_absent_root_track(self):
        self.clip['tracks'].pop()
        stationary, motion = extract_root_motion(self.rig, self.clip)
        self.assertEqual(restore_root_motion(self.rig, stationary, motion), self.clip)

    def test_wrong_mode_and_mismatched_companion_rejected(self):
        stationary, motion = extract_root_motion(self.rig, self.clip)
        with self.assertRaises(RigError): extract_root_motion(self.rig, stationary)
        with self.assertRaises(RigError): restore_root_motion(self.rig, self.clip, motion)
        changed = deepcopy(stationary)
        changed['tracks'][-1]['times'][1] = .7
        with self.assertRaises(RigError): restore_root_motion(self.rig, changed, motion)
        changed = deepcopy(stationary)
        changed['tracks'][-1]['values'][1][0] += 1
        with self.assertRaises(RigError): restore_root_motion(self.rig, changed, motion)

    def _assert_root_limit_refused(self, time, axis, **options):
        # A companion from before the limit was added must also be refused.
        stationary, motion = extract_root_motion(self.rig, self.clip)
        raw = evaluate_animation(self.rig, self.clip, time, loop=True)
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='slide', bone=self.root, type='translation',
                 minimum=-1., maximum=1., **options)]
        played = evaluate_animation(self.rig, self.clip, time, loop=True)
        self.assertEqual(raw['root_motion'][axis], 2.)
        self.assertEqual(played['root_motion'][axis], 1.)
        for convert, args in ((extract_root_motion, (self.clip,)),
                              (restore_root_motion, (stationary, motion))):
            with self.subTest(convert=convert.__name__):
                with self.assertRaises(RigError) as caught:
                    convert(self.rig, *args)
                self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_LIMIT')

    def test_root_translation_limit_refuses_linear_travel(self):
        self.track.update(times=[0., 1.], values=[[0., 0., 0.], [2., 0., 0.]])
        self._assert_root_limit_refused(time=1., axis=0, axes=[0])

    def test_root_translation_limit_applies_after_loop_accumulation(self):
        self.clip['loop'] = True
        self.track.update(times=[0., 1.], values=[[0., 0., 0.], [0., 0., 1.]])
        self._assert_root_limit_refused(time=2., axis=2, axes=[2])

    def test_default_root_translation_limit_clamps_cubic_excursion(self):
        self.track.update(interpolation='CUBICSPLINE', times=[0., 1.],
                          values=[[0., 0., 0.], [0., 0., 0.]],
                          out_tangents=[[0., 0., 8.], [0., 0., 0.]],
                          in_tangents=[[0., 0., 0.], [0., 0., -8.]])
        self._assert_root_limit_refused(time=.5, axis=2)

    def test_translation_limits_leave_unaffected_travel_convertible(self):
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='root-limit', bone=self.root, type='translation',
                 axes=[0, 1], minimum=-1., maximum=1.),
            dict(schema_version=1, id='child-limit', bone='b1', type='translation',
                 axes=[2], minimum=-1., maximum=1.)]
        self.track.update(times=[0., 1.], values=[[0., 0., 0.], [0., 2., 3.]])
        stationary, motion = extract_root_motion(self.rig, self.clip)
        restored = restore_root_motion(self.rig, stationary, motion)
        self.assertEqual(restored, self.clip)
        self.assertEqual(evaluate_animation(self.rig, restored, 1.)['root_motion'], [0., 1., 3.])

    def test_root_hinge_lock_refuses_horizontal_travel_in_both_directions(self):
        hinge = dict(schema_version=1, id='root-hinge', bone=self.root, type='hinge',
                     minimum=-1., maximum=1., lock_translation_scale=True)
        cases = (
            (.5, [1., 0., 0.], dict(interpolation='LINEAR', times=[0., 1.],
                                    values=[[0., 0., 0.], [2., 0., 0.]])),
            (.5, [0., 0., 2.], dict(interpolation='STEP', times=[0., .5, 1.],
                                    values=[[0., 0., 0.], [0., 0., 2.], [0., 0., 0.]])),
            (.5, [0., 0., 2.], dict(interpolation='CUBICSPLINE', times=[0., 1.],
                                    values=[[0., 0., 0.], [0., 0., 0.]],
                                    out_tangents=[[0., 0., 8.], [0., 0., 0.]],
                                    in_tangents=[[0., 0., 0.], [0., 0., -8.]])),
        )
        for time, expected, samples in cases:
            clip = dict(self.clip, tracks=[dict(self.track, **samples)])
            self.rig.manifest['controllers']['constraints'] = []
            stationary, motion = extract_root_motion(self.rig, clip)
            self.rig.manifest['controllers']['constraints'] = [hinge]
            with self.subTest(interpolation=samples['interpolation']):
                raw = evaluate_animation(self.rig, clip, time, constraints=False)
                played = evaluate_animation(self.rig, clip, time)
                self.assertEqual(raw['root_motion'], expected)
                self.assertEqual(played['root_motion'], [0., 0., 0.])
                for convert, args in ((extract_root_motion, (clip,)),
                                      (restore_root_motion, (stationary, motion))):
                    with self.subTest(convert=convert.__name__):
                        with self.assertRaises(RigError) as caught:
                            convert(self.rig, *args)
                        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_LIMIT')

    def test_hinges_leave_unaffected_travel_convertible(self):
        hinge = dict(schema_version=1, id='hinge', bone=self.root, type='hinge',
                     minimum=-1., maximum=1.)
        for options in ({}, {'lock_translation_scale': False},
                        {'bone': 'b1', 'lock_translation_scale': True}):
            with self.subTest(options=options):
                self.rig.manifest['controllers']['constraints'] = [dict(hinge, **options)]
                stationary, motion = extract_root_motion(self.rig, self.clip)
                self.assertEqual(restore_root_motion(self.rig, stationary, motion), self.clip)

        self.rig.manifest['controllers']['constraints'] = [dict(hinge, lock_translation_scale=True)]
        self.track.update(times=[0., 1.], values=[[2., 0., 3.], [2., 1., 3.]])
        stationary, motion = extract_root_motion(self.rig, self.clip)
        self.assertEqual(restore_root_motion(self.rig, stationary, motion), self.clip)

    def test_fixed_aim_refuses_travel_in_both_directions(self):
        self.track.update(times=[0., 1.], values=[[0., 0., 0.], [1., 1., 0.]])
        stationary, motion = extract_root_motion(self.rig, self.clip)
        aim = dict(schema_version=1, id='look', bone=self.root, type='aim', point=[0, 1, 0])
        self.rig.manifest['controllers']['constraints'] = [aim]
        for time in (0., .5, 1.):
            evaluate_animation(self.rig, self.clip, time)
        with self.assertRaises(RigError) as caught:
            evaluate_animation(self.rig, stationary, 1.)
        self.assertEqual(caught.exception.report['code'], 'RIG_AIM_TARGET')
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_AIM')

        # A changed rig can make restoring travel unsafe too.
        aim['point'] = [1, 1, 0]
        evaluate_animation(self.rig, stationary, 1.)
        with self.assertRaises(RigError) as caught:
            restore_root_motion(self.rig, stationary, motion)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_AIM')

    def test_child_aim_detects_excursions_between_matching_endpoints(self):
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='look', bone='b1', type='aim', point=[4, 5, 6])]
        self.track.update(interpolation='STEP', values=[[2, 0, 3], [2, 1, 4], [2, 2, 3]])
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_AIM')
        self.track['values'][1][2] = 3
        self.track.update(interpolation='CUBICSPLINE',
                          in_tangents=[[1, 0, 0], [0, 1, 0], [0, 0, 0]],
                          out_tangents=[[0, 1, 0], [0, 0, 0], [0, 0, 1]])
        # The first incoming and last outgoing tangent never affect playback.
        stationary, motion = extract_root_motion(self.rig, self.clip)
        self.assertEqual(restore_root_motion(self.rig, stationary, motion), self.clip)
        for field in ('in_tangents', 'out_tangents'):
            with self.subTest(field=field):
                self.track[field][1][2] = 1
                with self.assertRaises(RigError) as caught:
                    extract_root_motion(self.rig, self.clip)
                self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_AIM')
                self.track[field][1][2] = 0

    def test_fixed_aim_ignores_step_after_playback_ends(self):
        self.rig.manifest['controllers']['constraints'] = [
            dict(schema_version=1, id='look', bone=self.root, type='aim', point=[0, 1, 0])]
        self.clip.update(duration=.6, tracks=[self.track])
        self.track.update(interpolation='STEP', times=[0., np.float32(.6)],
                          values=[[0., 0., 0.], [1., 0., 0.]])
        stationary, motion = extract_root_motion(self.rig, self.clip)
        self.assertEqual(restore_root_motion(self.rig, stationary, motion), self.clip)
        self.track['interpolation'] = 'LINEAR'
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_ROOT_MOTION_AIM')

    def test_bone_aim_moves_with_root(self):
        aim = dict(schema_version=1, id='look', bone='b1', type='aim', target=self.root)
        self.rig.manifest['controllers']['constraints'] = [aim]
        for extra in ({}, {'point': [0, 0, 0]}):
            aim.update(extra)
            stationary, motion = extract_root_motion(self.rig, self.clip)
            evaluate_animation(self.rig, stationary, .5)
            self.assertEqual(restore_root_motion(self.rig, stationary, motion), self.clip)

    def test_contacts_refused(self):
        # A live contact target requires time-varying rebasing.
        self.clip['contacts'] = [dict(schema_version=1, id='hold', chain='arm', start=0., end=1., kind='foot', target=[0, 0, 0])]
        validate_animation(self.rig, self.clip)
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertIn('CONTACT', caught.exception.report['code'])

    def test_restore_refuses_contacts_and_bad_samples(self):
        stationary, motion = extract_root_motion(self.rig, self.clip)
        contacted = deepcopy(stationary)
        contacted['contacts'] = [dict(schema_version=1, id='hold', chain='arm', start=0., end=1., kind='foot', target=[0, 0, 0])]
        validate_animation(self.rig, contacted)
        with self.assertRaises(RigError) as caught:
            restore_root_motion(self.rig, contacted, motion)
        self.assertIn('CONTACT', caught.exception.report['code'])
        for values in ([], [[0, 0]] * 2, [[float('nan'), 0]] * 3, [[True, 0]] * 3):
            bad = deepcopy(motion)
            bad['track']['values'] = values
            with self.subTest(values=values), self.assertRaises(RigError):
                restore_root_motion(self.rig, stationary, bad)

    def test_aligned_cubic_rotation_preserves_fractional_loop_and_root_motion(self):
        duration = Fraction(1, 3)
        rotation = dict(schema_version=1, target='b1', path='rotation',
                        interpolation='CUBICSPLINE', times=[0, duration],
                        values=[[0., 0., 0., 1.], [0., 0., 0., -1.]],
                        in_tangents=[[0.] * 4, [0.] * 4],
                        out_tangents=[[0.] * 4, [0.] * 4])
        self.track.update(times=[0, duration], values=[[0., 0., 0.], [1., 0., 0.]])
        self.clip.update(duration=duration, loop=True, tracks=[self.track, rotation])
        stationary, motion = extract_root_motion(self.rig, self.clip)
        restored = restore_root_motion(self.rig, *json.loads(json.dumps([stationary, motion])))
        for name, clip in (('original', self.clip), ('stationary', stationary), ('restored', restored)):
            with self.subTest(clip=name):
                at_boundary = evaluate_animation(self.rig, clip, 1, loop=True)
                self.assertEqual((at_boundary['cycle'], at_boundary['time']), (3, 0.))
                self.assertEqual(at_boundary['root_motion'][0], 0. if name == 'stationary' else 3.)
                np.testing.assert_array_equal(at_boundary['pose']['bones']['b1']['rotation'], [0., 0., 0., 1.])
                for sample_time in (1.5, np.float32(1.5)):
                    mid = evaluate_animation(self.rig, clip, sample_time, loop=True)
                    self.assertEqual(mid['cycle'], 4)
                    np.testing.assert_array_equal(mid['pose']['bones']['b1']['rotation'], [0., 0., 0., 1.])
        # Authored cubic rotations with Decimal keys and tangents must match JSON precision.
        authored = dict(schema_version=1, target='b1', path='rotation',
                        interpolation='CUBICSPLINE', rotation_signs='authored',
                        times=[Decimal('0'), Decimal('0.5'), Decimal('1')],
                        values=[[0., 0., 0., 1.], [0., 0., .6, .8], [0., 0., 0., 1.]],
                        in_tangents=[[0., 0., Decimal('0.1'), 0.]] * 3,
                        out_tangents=[[0., 0., Fraction(1, 5), 0.]] * 3)
        self.track.update(times=[0., 1.], values=[[0., 0., 0.], [1., 0., 0.]])
        self.clip.update(duration=1., loop=False, tracks=[self.track, authored])
        stationary, motion = extract_root_motion(self.rig, self.clip)
        restored = restore_root_motion(self.rig, *json.loads(json.dumps([stationary, motion])))
        np.testing.assert_array_equal(
            evaluate_animation(self.rig, restored, .25)['pose']['bones']['b1']['rotation'],
            evaluate_animation(self.rig, self.clip, .25)['pose']['bones']['b1']['rotation'])
        # Unsafe aligned cubic rotation segments are rejected during extraction.
        unsafe = dict(schema_version=1, target='b1', path='rotation',
                      interpolation='CUBICSPLINE', times=[0., 1.],
                      values=[[0., 0., 0., 1.], [0., 0., 0., -1.]],
                      in_tangents=[[0.] * 4, [0., 0., 0., -4.]],
                      out_tangents=[[0., 0., 0., -4.], [0.] * 4])
        self.clip['tracks'] = [self.track, unsafe]
        with self.assertRaises(RigError) as caught:
            extract_root_motion(self.rig, self.clip)
        self.assertEqual(caught.exception.report['code'], 'RIG_QUATERNION')
