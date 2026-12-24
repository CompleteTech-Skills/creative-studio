"""Camera support rigs: independent geometry, filter and seeded-noise checks."""
import json
import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from camera3d_contracts import validate
from camera3d_math import look_at, project, projection_matrix, world_transform
from camera3d_rigs import animation_tracks, dolly_track, handheld_imu, jib_crane, steadicam_follow
from rig_errors import RigError
from rig_math import qangle, qmatrix

FPS = {'numerator': 24, 'denominator': 1}
RAIL = [[0, 0, 0], [2, .5, -1], [2.2, .6, -4], [8, 0, -6]]


def positions(sequence):
    return np.array([sample['transform']['translation'] for sample in sequence['samples']])


def rotations(sequence):
    return [sample['transform']['rotation'] for sample in sequence['samples']]


def eased(start, end, frame):
    return [dict(time=dict(frame=0), value=start, interpolation='hermite', out_tangent=0),
            dict(time=dict(frame=frame), value=end, in_tangent=0)]


class CameraRigCase(unittest.TestCase):
    def assert_level(self, sequence):
        for rotation in rotations(sequence):
            matrix = qmatrix(rotation)
            self.assertAlmostEqual(matrix[1, 0], 0, places=12)  # camera right has no height
            self.assertGreater(matrix[1, 1], 0)                 # and the camera is not inverted

    def assert_rejected(self, function, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            function(*args, **kwargs)
        self.assertTrue(caught.exception.report['message'])
        json.dumps(caught.exception.report, allow_nan=False)


class SequenceContract(CameraRigCase):
    def test_every_rig_emits_canonical_transforms_and_admitted_tracks(self):
        dolly = dolly_track(RAIL, duration_frames=12, fps=FPS, bank_rad=.1)
        rigs = [dolly, handheld_imu(dolly, seed=1), steadicam_follow(positions(dolly), fps=FPS, offset_m=[0, 1, 3]),
                jib_crane(duration_frames=12, fps=FPS, base_m=[0, 0, 0], pedestal_height_m=1, arm_length_m=3)]
        for sequence in rigs:
            json.dumps(sequence, allow_nan=False)
            self.assertEqual([sample['time'] for sample in sequence['samples']],
                             [dict(frame=i, subframe_ticks=0) for i in range(13)])
            for sample in sequence['samples']:
                validate(dict(schema_version=1, kind='camera3d-transform', id='sample', version='1.0.0',
                              local=sample['transform'], parent=None))
            translation, rotation = animation_tracks(sequence, 'main')
            self.assertEqual([key['value'] for key in translation['keys']], positions(sequence).tolist())
            self.assertEqual([key['value'] for key in rotation['keys']], rotations(sequence))
            self.assertEqual(rotation['target'], dict(kind='camera', camera_id='main', property='rotation'))

    def test_quaternion_signs_stay_continuous_through_full_turns(self):
        sequence = jib_crane(duration_frames=48, fps=FPS, base_m=[0, 0, 0], pedestal_height_m=1, arm_length_m=3,
                             swing_yaw_rad=[dict(time=dict(frame=0), value=0), dict(time=dict(frame=48), value=4*math.pi)])
        self.assertTrue(all(np.dot(a, b) > 0 for a, b in zip(rotations(sequence), rotations(sequence)[1:])))
        circle = [[math.cos(a), 0, math.sin(a)] for a in np.arange(8)*math.tau/8]
        sequence = dolly_track(circle, duration_frames=48, fps=FPS, closed=True)
        self.assertTrue(all(np.dot(a, b) > 0 for a, b in zip(rotations(sequence), rotations(sequence)[1:])))

    def test_frame_rate_is_reduced_and_validated(self):
        self.assertEqual(dolly_track(RAIL, duration_frames=2, fps=dict(numerator=60, denominator=2))['fps'],
                         dict(numerator=30, denominator=1))
        for fps in (24, None, dict(numerator=0, denominator=1), dict(numerator=24.0, denominator=1),
                    dict(numerator=10**6, denominator=1)):
            self.assert_rejected(dolly_track, RAIL, duration_frames=2, fps=fps)


class DollyTrack(CameraRigCase):
    def test_speed_is_constant_on_an_unevenly_spaced_rail(self):
        # Doubling the frame count must land every old frame on the same place.
        # Uneven spline parameters cannot do that, and neither can a chord table.
        coarse, fine = (positions(dolly_track(RAIL, duration_frames=n, fps=FPS)) for n in (40, 20000))
        np.testing.assert_allclose(fine[::500], coarse, atol=1e-10)
        steps = np.linalg.norm(np.diff(fine, axis=0), axis=1)
        self.assertLess(steps.max()/steps.min()-1, 1e-5)

    def test_rail_passes_through_its_points_and_ends(self):
        path = positions(dolly_track(RAIL, duration_frames=20000, fps=FPS))
        np.testing.assert_allclose(path[[0, -1]], [RAIL[0], RAIL[-1]], atol=1e-12)
        for point in RAIL:
            self.assertLess(np.linalg.norm(path-point, axis=1).min(), 1e-3)

    def test_straight_and_closed_rails(self):
        path = positions(dolly_track([[0, 0, 0], [0, 0, -4]], duration_frames=8, fps=FPS))
        np.testing.assert_allclose(path, [[0, 0, -i/2] for i in range(9)], atol=1e-12)
        square = [[1, 0, 1], [1, 0, -1], [-1, 0, -1], [-1, 0, 1]]
        loop = dolly_track(square, duration_frames=400, fps=FPS, closed=True)
        path = positions(loop)
        np.testing.assert_allclose(path[0], path[-1], atol=1e-12)
        self.assertLess(qangle(rotations(loop)[0], rotations(loop)[-1]), 1e-9)
        # Four-fold symmetry puts each corner at an exact quarter of the lap.
        np.testing.assert_allclose(path[[0, 100, 200, 300]], square, atol=1e-10)
        self.assertEqual(loop, dolly_track(square+[square[0]], duration_frames=400, fps=FPS, closed=True))

    def test_view_follows_the_rail_or_an_aim_point(self):
        along = dolly_track(RAIL, duration_frames=4000, fps=FPS)
        path = positions(along)
        for index in (1, 1500, 3999):
            travel = path[index+1]-path[index-1]
            np.testing.assert_allclose(-qmatrix(rotations(along)[index])[:, 2], travel/np.linalg.norm(travel), atol=1e-4)
        self.assert_level(along)
        aimed = dolly_track(RAIL, duration_frames=24, fps=FPS, aim_m=[5, 2, 3])
        self.assert_level(aimed)
        for position, rotation in zip(positions(aimed), rotations(aimed)):
            self.assertLess(qangle(rotation, look_at(position, [5, 2, 3])), 1e-9)
        moving = dolly_track(RAIL, duration_frames=2, fps=FPS, aim_m=[[5, 2, 3], [5, 2, 4], [5, 2, 5]])
        self.assertLess(qangle(rotations(moving)[2], look_at(positions(moving)[2], [5, 2, 5])), 1e-9)

    def test_bank_and_elevation(self):
        straight = [[0, 0, 0], [0, 0, -2], [0, 0, -4]]
        sequence = dolly_track(straight, duration_frames=400, fps=FPS, bank_rad=[0, .3, -.1], elevation_m=[1, 2, 2])
        ups = np.array([qmatrix(rotation)[:, 1] for rotation in rotations(sequence)])
        lean = np.arctan2(ups[:, 0], ups[:, 1])  # travelling along -Z, the camera's right is +X
        np.testing.assert_allclose(lean[[0, 200, 400]], [0, .3, -.1], atol=1e-9)
        self.assertLessEqual(lean.max(), .3+1e-9)
        self.assertLess(np.abs(np.diff(lean)).max(), .4/200*1.6)  # eased, never stepped
        path = positions(sequence)
        np.testing.assert_allclose(path[[0, 50, 200, 400], 1], [1, 1.15625, 2, 2], atol=1e-9)
        np.testing.assert_allclose(np.diff(path[:, 2]), -.01, atol=1e-10)

    def test_dolly_zoom_holds_the_subject(self):
        # Pairing the track with lens = sensor_height * distance / subject_height
        # needs a vertical sensor fit, or the raster aspect leaks into the size.
        optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        optics['projection']['sensor_fit'] = 'vertical'
        sequence = dolly_track([[0, 0, .7], [0, 0, 2.8]], duration_frames=12, fps=FPS, aim_m=[0, 0, 0])
        spans = []
        for sample in sequence['samples']:
            distance = sample['transform']['translation'][2]
            optics['projection']['focal_length_mm'] = 35*distance/.7
            world, matrix = world_transform(sample['transform']), projection_matrix(optics, render)
            span = lambda depth: np.ptp([project([0, y, depth], world, matrix, 360, 240)['ndc'][1] for y in (-.1, .1)])
            spans.append((span(0), span(-1e5)))
        spans = np.array(spans)
        np.testing.assert_allclose(spans[:, 0], spans[0, 0], rtol=1e-9)
        self.assertAlmostEqual(spans[-1, 1]/spans[0, 1], 2.8/.7, places=3)

    def test_unusable_rails_are_rejected(self):
        for rail in ([], [[0, 0, 0]], [[0, 0, 0]]*2, [[0, 0, 0], [0, 0, math.nan]], [[0, 0, 0], [0, 0, 10**400]],
                     [[0, 0, 0], [0, 0, '1']], [[0, 0, 0], [0, 0, True]], [[0, 0, 0], [0, 1]], 'ab', None, 3,
                     np.array(1.), {'a': 1}, [[0, 0, 0], [0, 0, 1e7]],
                     [[0, 0, 0], [0, 0, -1], [0, 0, 0]],   # doubles back
                     [[0, 0, 0], [0, 1, 0]],               # straight up: no level view
                     [[i, 0, 0] for i in range(4097)]):
            with self.subTest(rail=str(rail)[:40]):
                self.assert_rejected(dolly_track, rail, duration_frames=4, fps=FPS)
        for options in (dict(duration_frames=0), dict(duration_frames=True), dict(duration_frames=10**9), dict(closed=1),
                        dict(bank_rad=[0, 0]), dict(bank_rad=2), dict(elevation_m=math.inf), dict(aim_m=[]),
                        dict(aim_m=[[0, 0, 0]]), dict(aim_m=RAIL[0]), dict(aim_m='abc')):
            with self.subTest(options=options):
                self.assert_rejected(dolly_track, RAIL, **{'duration_frames': 4, 'fps': FPS, **options})
        # The reasons stay specific even when an aim point supplies the view direction.
        for rail, closed, reason in (([[0, 0, 0], [1, 0, 0], [0, 0, 0]], False, 'doubles straight back'),
                                     ([[0, 0, 0], [1, 0, 0], [0, 0, 0]], True, 'three distinct'),
                                     ([[0, 0, 0], [0, 0, 0], [1, 0, 0]], False, 'must be distinct')):
            with self.assertRaisesRegex(RigError, reason):
                dolly_track(rail, duration_frames=4, fps=FPS, closed=closed, aim_m=[0, 0, 9])

    def test_tight_and_uneven_rails_still_solve(self):
        rng = random.Random(767)
        for _ in range(40):
            rail = [[rng.uniform(-1, 1)*10**rng.uniform(-2, 3) for _ in range(3)] for _ in range(rng.randint(2, 9))]
            fine = positions(dolly_track(rail, duration_frames=4000, fps=FPS, aim_m=[5e3, 0, 7e3]))
            steps = np.linalg.norm(np.diff(fine, axis=0), axis=1)
            # A chord never exceeds the arc it spans, and they agree away from tight turns.
            self.assertLess(steps.max()/np.median(steps)-1, 1e-6)


class JibCrane(CameraRigCase):
    def crane(self, **options):
        return jib_crane(**{**dict(duration_frames=96, fps=FPS, base_m=[3, .5, -2], pedestal_height_m=1.5, arm_length_m=4.2,
                                   boom_pitch_rad=eased(-.4, 1.2, 96), swing_yaw_rad=eased(-2, 2.5, 96)), **options})

    def test_radius_is_exact_and_the_horizon_stays_level(self):
        for options in ({}, dict(head_pan_rad=eased(0, -1, 50), head_tilt_rad=-.6), dict(aim_m=[0, 1, 0])):
            sequence = self.crane(**options)
            radius = np.linalg.norm(positions(sequence)-[3, 2, -2], axis=1)
            np.testing.assert_allclose(radius, 4.2, rtol=1e-13)
            self.assert_level(sequence)
        self.assertGreater(np.ptp(positions(sequence), axis=0).min(), 1)

    def test_arm_and_head_directions(self):
        still = dict(boom_pitch_rad=0, swing_yaw_rad=0, base_m=[0, 0, 0])
        np.testing.assert_allclose(positions(self.crane(**still))[0], [0, 1.5, -4.2], atol=1e-12)
        raised = self.crane(**{**still, 'boom_pitch_rad': math.pi/6})
        np.testing.assert_allclose(positions(raised)[0], [0, 1.5+2.1, -4.2*math.cos(math.pi/6)], atol=1e-12)
        np.testing.assert_allclose(-qmatrix(rotations(raised)[0])[:, 2], [0, 0, -1], atol=1e-12)  # head self-levels
        swung = self.crane(**{**still, 'swing_yaw_rad': math.pi/2})
        np.testing.assert_allclose(positions(swung)[0], [-4.2, 1.5, 0], atol=1e-12)
        np.testing.assert_allclose(-qmatrix(rotations(swung)[0])[:, 2], [-1, 0, 0], atol=1e-12)
        panned = self.crane(**{**still, 'swing_yaw_rad': math.pi/2, 'head_pan_rad': -math.pi/2, 'head_tilt_rad': -math.pi/4})
        np.testing.assert_allclose(-qmatrix(rotations(panned)[0])[:, 2], [0, -math.sqrt(.5), -math.sqrt(.5)], atol=1e-12)

    def test_aimed_head_tracks_the_point(self):
        sequence = self.crane(aim_m=[0, 1, 0])
        for position, rotation in zip(positions(sequence), rotations(sequence)):
            self.assertLess(qangle(rotation, look_at(position, [0, 1, 0])), 1e-9)

    def test_keys_follow_animation3d_interpolation(self):
        def heights(keys, frames=8):
            return positions(self.crane(duration_frames=frames, boom_pitch_rad=0, swing_yaw_rad=0, base_m=[0, 0, 0],
                                        pedestal_height_m=keys))[:, 1]
        key = lambda frame, value, **extra: dict(time=dict(frame=frame), value=value, **extra)
        np.testing.assert_allclose(heights([key(2, 1), key(6, 3)]), [1, 1, 1, 1.5, 2, 2.5, 3, 3, 3])
        np.testing.assert_allclose(heights([key(0, 1, interpolation='step'), key(4, 3)]), [1]*4+[3]*5)
        np.testing.assert_allclose(heights(eased(0, 1, 4), 4), [0, .15625, .5, .84375, 1])
        tangents = [key(0, 1, interpolation='hermite', out_tangent=.5), key(8, 5, in_tangent=.5)]
        np.testing.assert_allclose(heights(tangents), 1+np.arange(9)/2)  # value per frame, so this is a line
        half = [dict(time=dict(frame=0, subframe_ticks=500000), value=0), key(1, 1), key(2, 1)]
        np.testing.assert_allclose(heights(half, 2), [0, 1, 1])

    def test_invalid_cranes_are_rejected(self):
        key = lambda frame, value, **extra: dict(time=dict(frame=frame), value=value, **extra)
        for options in (dict(arm_length_m=0), dict(arm_length_m=-1), dict(arm_length_m=math.nan), dict(arm_length_m='4'),
                        dict(boom_pitch_rad=2), dict(boom_pitch_rad=[]), dict(boom_pitch_rad=[1, 2]), dict(boom_pitch_rad=True),
                        dict(boom_pitch_rad=[key(0, 0), key(0, 1)]), dict(boom_pitch_rad=[key(97, 0)]),
                        dict(boom_pitch_rad=[key(0, 0, interpolation='bezier'), key(4, 1)]),
                        dict(boom_pitch_rad=[key(0, 0, surprise=1)]), dict(boom_pitch_rad=[key(0, '1')]),
                        # Both end keys are inside the limit, the curve between them is not.
                        dict(boom_pitch_rad=[key(0, 1.5, interpolation='hermite', out_tangent=1), key(9, 1.5, in_tangent=-1)]),
                        dict(boom_pitch_rad=[key(i, 0) for i in range(4097)]),
                        dict(pedestal_height_m=-1), dict(base_m=[0, 0]), dict(aim_m=[0, 1, 0], head_tilt_rad=.1),
                        dict(aim_m=[3, 9, -2], boom_pitch_rad=math.pi/2)):
            with self.subTest(options=str(options)[:80]):
                self.assert_rejected(self.crane, **options)


class Steadicam(CameraRigCase):
    def follow(self, targets, fps=24, **options):
        return steadicam_follow(targets, fps=dict(numerator=fps, denominator=1), **{'offset_m': [0, 0, 5], **options})

    def test_step_is_followed_without_overshoot(self):
        targets = [[0, 0, 0]]*3+[[1, -2, .5]]*120
        moved = positions(self.follow(targets))-[0, 0, 5]
        share = moved/[1, -2, .5]
        self.assertTrue(np.all(np.diff(share, axis=0) >= -1e-15))
        self.assertLessEqual(share.max(), 1+1e-12)
        self.assertGreater(share[-1].min(), .999)
        self.assertLess(share[3].max(), .05)  # and it starts gently

    def test_matches_an_independent_integration(self):
        rng = np.random.default_rng(3)
        targets = rng.normal(size=(20, 3))
        omega, substeps = math.tau*.8, 4000
        x, v, step = targets[0].copy(), np.zeros(3), 1/24/substeps
        expected = [x.copy()]
        for a, b in zip(targets, targets[1:]):
            for i in range(substeps):  # midpoint rule on the defining equation
                accelerate = lambda x, v, t: omega**2*(a+(b-a)*t-x)-2*omega*v
                mid_v = v+accelerate(x, v, i/substeps)*step/2
                mid_x = x+v*step/2
                x, v = x+mid_v*step, v+accelerate(mid_x, mid_v, (i+.5)/substeps)*step
            expected.append(x.copy())
        np.testing.assert_allclose(positions(self.follow(targets.tolist()))-[0, 0, 5], expected, atol=1e-7)

    def test_jitter_is_attenuated_while_the_walk_survives(self):
        frames = np.arange(24*20)
        walk = np.column_stack((frames/24*1.2, np.zeros(len(frames)), np.zeros(len(frames))))
        jitter = np.zeros_like(walk)
        jitter[:, 1] = np.where(frames % 2, .05, -.05)
        followed = positions(self.follow((walk+jitter).tolist()))
        self.assertLess(np.ptp(followed[240:, 1]), .1*.02)
        # Steady lag behind constant speed is 1/(pi f) seconds of travel.
        np.testing.assert_allclose(followed[240:, 0], walk[240:, 0]-1.2/(math.pi*.8), atol=1e-6)

    def test_output_never_leaves_the_range_of_its_targets(self):
        rng = random.Random(1)
        for frequency in (.01, .8, 7, 100):
            targets = [[rng.choice((-1, 1))*rng.random() for _ in range(3)] for _ in range(300)]
            followed = positions(self.follow(targets, frequency_hz=frequency, offset_m=[0, 0, 5]))-[0, 0, 5]
            for frame in range(300):
                past = np.array(targets[:frame+1])
                self.assertTrue(np.all(followed[frame] <= past.max(axis=0)+1e-9))
                self.assertTrue(np.all(followed[frame] >= past.min(axis=0)-1e-9))

    def test_result_does_not_depend_on_frame_rate(self):
        line = lambda count: np.linspace([0, 0, 0], [3, 1, -2], count).tolist()
        slow, fast = self.follow(line(25), 24), self.follow(line(97), 96)
        np.testing.assert_allclose(positions(fast)[::4], positions(slow), atol=1e-12)

    def test_view_is_level_and_smoothed(self):
        targets = [[0, 0, 0]]*2+[[2, 1, 0]]*200
        sequence = self.follow(targets)
        self.assert_level(sequence)
        np.testing.assert_allclose(-qmatrix(rotations(sequence)[0])[:, 2], [0, 0, -1], atol=1e-12)
        self.assertLess(qangle(rotations(sequence)[-1], look_at([2, 1, 5], [2, 1, 0])), 1e-6)
        quick, slow = (self.follow(targets, aim_frequency_hz=f) for f in (4, .9))
        self.assertGreater(qangle(rotations(quick)[8]), qangle(rotations(slow)[8]))
        self.assertEqual(positions(quick).tolist(), positions(slow).tolist())

    def test_invalid_followers_are_rejected(self):
        good = [[0, 0, 0], [1, 0, 0]]
        for targets, options in ((good[:1], {}), ([[0, 0, 0], [0, 0, math.inf]], {}), (None, {}), (good, dict(offset_m=[0, 0, 0])),
                                 (good, dict(offset_m=[0, 3, 0])), (good, dict(offset_m=3)), (good, dict(frequency_hz=0)),
                                 (good, dict(aim_frequency_hz=101)), (good, dict(frequency_hz=None))):
            with self.subTest(targets=targets, options=options):
                self.assert_rejected(self.follow, targets, **options)


class Handheld(CameraRigCase):
    def still(self, frames=240, fps=24):
        return dolly_track([[0, 0, 0], [0, 0, -1]], duration_frames=frames, fps=dict(numerator=fps, denominator=1))

    def test_seed_reproduces_exact_curves(self):
        base = self.still()
        self.assertEqual(handheld_imu(base, seed=7), handheld_imu(base, seed=7))
        self.assertNotEqual(handheld_imu(base, seed=7), handheld_imu(base, seed=8))
        # Pinned so the published curves of a seed cannot change by accident.
        np.testing.assert_allclose(rotations(handheld_imu(base, seed=7))[100], PINNED, atol=1e-12)

    def test_only_rotation_changes_and_amplitude_is_bounded(self):
        base = self.still()
        shaken = handheld_imu(base, seed=3, breathing_rad=.02, tremor_rad=.005)
        self.assertEqual(positions(shaken).tolist(), positions(base).tolist())
        delta = np.array([[-m[1, 2], m[0, 2], m[1, 0]] for m in map(qmatrix, rotations(shaken))])
        limit = .025*np.array([1, .6, .4])
        self.assertTrue(np.all(np.abs(delta) <= limit*1.02))
        self.assertTrue(np.all(np.abs(delta).max(axis=0) > limit*.3))
        self.assertEqual(rotations(handheld_imu(base, seed=3, breathing_rad=0, tremor_rad=0)), rotations(base))

    def test_shake_is_in_camera_axes(self):
        turned = jib_crane(duration_frames=48, fps=FPS, base_m=[0, 0, 0], pedestal_height_m=1, arm_length_m=2,
                           swing_yaw_rad=1.1, head_tilt_rad=.7)
        level = self.still(48)
        for a, b, base in zip(rotations(handheld_imu(turned, seed=5)), rotations(handheld_imu(level, seed=5)), rotations(turned)):
            np.testing.assert_allclose(qmatrix(base).T@qmatrix(a), qmatrix(b), atol=1e-12)

    def test_bands_sit_at_their_frequencies(self):
        base = self.still(24*40)
        for options, low, high in ((dict(tremor_rad=0, breathing_rad=.01), .18, .32),
                                   (dict(tremor_rad=.01, breathing_rad=0), 5.9, 10.1)):
            pitch = np.array([-qmatrix(r)[1, 2] for r in rotations(handheld_imu(base, seed=2, **options))])
            window = np.hanning(len(pitch))
            power = np.abs(np.fft.rfft((pitch-pitch.mean())*window))**2
            hertz = np.fft.rfftfreq(len(pitch), 1/24)
            self.assertGreater(power[(hertz > low-.06) & (hertz < high+.06)].sum()/power.sum(), .99)

    def test_profile_is_a_function_of_seconds(self):
        slow, fast = handheld_imu(self.still(48, 24), seed=9), handheld_imu(self.still(96, 48), seed=9)
        np.testing.assert_allclose(rotations(fast)[::2], rotations(slow), atol=1e-12)

    def test_invalid_shake_is_rejected(self):
        base = self.still(4)
        for options in (dict(seed=-1), dict(seed=2**32), dict(seed=1.0), dict(seed=True), dict(seed='1'), dict(breathing_rad=-1),
                        dict(tremor_rad=1), dict(tremor_hz=0), dict(tremor_hz=9.6), dict(breathing_hz=math.nan)):
            with self.subTest(options=options):
                self.assert_rejected(handheld_imu, base, **{'seed': 1, **options})
        self.assertEqual(len(handheld_imu(base, seed=1, tremor_hz=9.5)['samples']), 5)

    def test_malformed_sequences_are_rejected(self):
        def broken(change):
            value = json.loads(json.dumps(self.still(4)))
            change(value)
            return value
        transform = lambda value: value['samples'][2]['transform']
        for change in (lambda v: v.pop('fps'), lambda v: v.update(extra=1), lambda v: v['samples'].pop(),
                       lambda v: v.update(duration_frames=10**9), lambda v: v.update(samples='abcde'),
                       lambda v: v['samples'][1]['time'].update(frame=0), lambda v: v['samples'].__setitem__(1, None),
                       lambda v: transform(v).update(scale=[2, 1, 1]), lambda v: transform(v).update(rotation=[0, 0, 0, 0]),
                       lambda v: transform(v).update(rotation=[0, 0, 0, '1']), lambda v: transform(v).update(rotation=None),
                       lambda v: transform(v).update(translation=[0, 0, 1e300]), lambda v: v['samples'][2].update(transform=[])):
            value = broken(change)
            self.assert_rejected(handheld_imu, value, seed=1)
            self.assert_rejected(animation_tracks, value, 'main')
        with self.assertRaisesRegex(RigError, 'duration_frames\\+1 samples'):
            handheld_imu(broken(lambda v: v['samples'].pop()), seed=1)
        self.assert_rejected(handheld_imu, None, seed=1)
        self.assert_rejected(animation_tracks, self.still(4), 'not a valid id')


PINNED = [0.0006538764179090913, -0.00030735400984564863, -2.8940724819921247e-05, 0.9999997385707544]

if __name__ == '__main__':
    unittest.main()
