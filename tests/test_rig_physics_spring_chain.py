from copy import deepcopy
import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from jsonschema import Draft202012Validator

import physics_spring
from generate_schemas import build as generated_schemas
from physics_spring_chain import bake_spring_chains
from physics_spring_contracts import KIND, LIMITS, schemas, validate_contract
from rig_animation import blend_poses, clip_from_poses, evaluate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_demo import author_motions, make_geometry
from rig_errors import MAX_JSON_BYTES, RigError
from rig_math import axis_angle, decompose, qangle, qinverse, qmul, swing_twist
from rig_models import Geometry, RigAsset, load_rig
from rig_operations import mutate
from rig_skeleton import bone_tail, evaluate_fk, neutral_pose, rotate_bone, skeleton_from_heads
from rig_templates import generate_skeleton
from rig_test_helpers import fixture

EXAMPLE = ROOT / 'examples/physics-3d/quadruped-spring-chains.json'
TAIL = ['t0', 't1', 't2']


def rig_with_tail(constraints=(), ik=()):
    """A body bone carrying a straight three-bone tail that points backward."""
    specs = [dict(id='body', role='body', parent=None, head=[0, 1, 0], tail=[0, 1.3, 0]),
             dict(id='side', role='side', parent='body', head=[0, 1, 0], tail=[.2, 1, 0])]
    specs += [dict(id=f't{i}', role=f'tail.{i}', parent=f't{i - 1}' if i else 'body',
                   head=[0, 1, -.2 * i], tail=[0, 1, -.2 * (i + 1)]) for i in range(3)]
    return RigAsset(dict(id='tailed', skeleton=skeleton_from_heads(specs), limits=dict(DEFAULT_LIMITS),
                         controllers=dict(ik=list(ik), constraints=list(constraints))), Geometry([], []))


def clip(rig, duration, body=None, *, loop=False, fps=24, **options):
    """A clip whose body bone has the translation offset and rotation body(time) returns."""
    times, poses = np.linspace(0, duration, round(duration * fps) + 1).tolist(), []
    for time in times:
        pose = neutral_pose(rig.skeleton)
        offset, rotation = body(time) if body else ((0, 0, 0), [0, 0, 0, 1])
        pose['bones']['body'] = dict(translation=(np.array([0, 1, 0]) + offset).tolist(),
                                     rotation=np.asarray(rotation, dtype=float).tolist())
        poses.append(pose)
    return clip_from_poses(rig, 'source', times, poses, fps=fps, loop=loop, **options)


def config(bones=TAIL, colliders=(), **changes):
    chain = dict(id='tail', bones=list(bones), stiffness=100, damping=.4, drag=0, gravity=[0, 0, 0],
                 max_angle_rad=1.2, radius_m=0)
    top = dict(schema_version=1, kind=KIND, id='springs', version='1.0.0', substeps=8, preroll_loops=2,
               seam_blend=.15)
    for name, value in changes.items():
        (top if name in top else chain)[name] = value
    return dict(top, chains=[chain], colliders=list(colliders))


def ball(center, radius, end=None, bone='body'):
    return dict(id='ball', bone=bone, start_m=center, end_m=end, radius_m=radius)


def rotations(clip, name):
    return np.array(next(track['values'] for track in clip['tracks']
                         if (track['target'], track['path']) == (name, 'rotation')))


def bends(rig, clip, name):
    rest = next(bone['rest']['rotation'] for bone in rig.skeleton['bones'] if bone['id'] == name)
    return np.array([qangle(rest, value) for value in rotations(clip, name)])


def tails(rig, clip, time, names=TAIL):
    world = evaluate_fk(rig.skeleton, evaluate_animation(rig, clip, time)['pose'])
    return [bone_tail(rig.skeleton, name, world) for name in names]


class SolverTests(unittest.TestCase):
    def setUp(self):
        # An overflow or invalid value inside the solver must not pass as a mere warning.
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter('error', RuntimeWarning)
        self.rig = rig_with_tail()

    def bake(self, source, settings, rig=None, **options):
        return bake_spring_chains(rig or self.rig, source, settings, **options)

    def rejects(self, code, source, settings, asset=None, rig=None, **options):
        with self.assertRaises(RigError) as caught:
            self.bake(source, settings, rig, **options)
        self.assertEqual((caught.exception.report['code'], caught.exception.report['asset']), (code, asset),
                         caught.exception.report)

    def test_one_bone_matches_the_exact_damped_oscillator(self):
        # A small constant sideways pull on a bone at rest has a closed-form step response.
        stiffness, damping, pull, length = 64., .25, .05, .2
        result = self.bake(clip(self.rig, 2.), config(['t0'], stiffness=stiffness, damping=damping,
                                                      gravity=[pull, 0, 0], substeps=64))
        omega, times = math.sqrt(stiffness), np.arange(49) / 24
        damped = omega * math.sqrt(1 - damping**2)
        settled = pull / (stiffness * length)
        exact = settled * (1 - np.exp(-damping * omega * times) *
                           (np.cos(damped * times) + damping * omega / damped * np.sin(damped * times)))
        np.testing.assert_allclose(bends(self.rig, result['clip'], 't0'), exact, atol=.01 * settled)
        self.assertGreater(tails(self.rig, result['clip'], 2., ['t0'])[0][0], 0)

    def test_a_sudden_step_lags_behind_and_settles_back_to_rest(self):
        source = clip(self.rig, 4., lambda time: ((.3 if time > .5 else 0, 0, 0), [0, 0, 0, 1]))
        result = self.bake(source, config())
        bend = np.array([bends(self.rig, result['clip'], name) for name in TAIL]).max(axis=0)
        self.assertLess(bend[:13].max(), 1e-9)
        self.assertGreater(bend.max(), .1)
        self.assertAlmostEqual(result['report']['max_angle_rad'], bend.max(), places=9)
        # One joint fades as exp(-damping * sqrt(stiffness) * t): to 1e-6 here. Each further
        # joint is also shaken by the one before it, so the whole chain takes a little longer.
        self.assertLess(bends(self.rig, result['clip'], 't0')[-1], 2e-5)
        self.assertLess(bend[-1], 1e-3)
        self.assertLess(bend[72:].max(), .05 * bend.max())
        # Just after the jump to +X the tip is still behind.
        self.assertLess(tails(self.rig, result['clip'], 13 / 24)[-1][0], .3 - .02)
        self.assertIsNone(result['report']['loop'])
        self.assertIsNone(result['report']['max_penetration_m'])

    def test_damping_and_drag_shorten_the_swing(self):
        source = clip(self.rig, 2., lambda time: ((.2 if time > .2 else 0, 0, 0), [0, 0, 0, 1]))
        late = {}
        for damping, drag in ((.05, 0), (.5, 0), (.05, 8)):
            result = self.bake(source, config(damping=damping, drag=drag))
            late[damping, drag] = bends(self.rig, result['clip'], 't0')[24:].max()
        self.assertLess(late[.5, 0], .2 * late[.05, 0])
        self.assertLess(late[.05, 8], .5 * late[.05, 0])
        # Steady travel bends a chain only through the air: damping is relative to the body.
        source = clip(self.rig, 2., lambda time: ((2 * time, 0, 0), [0, 0, 0, 1]))
        self.assertLess(self.bake(source, config(damping=1))['report']['max_angle_rad'], 1e-6)
        self.assertGreater(self.bake(source, config(drag=5))['report']['max_angle_rad'], .1)

    def test_repeated_bakes_are_identical_and_leave_the_input_alone(self):
        source = clip(self.rig, 1., lambda time: ((.1 * math.sin(2 * math.pi * time), 0, 0), [0, 0, 0, 1]), loop=True)
        settings = config(colliders=[ball([0, -.1, -.4], .1)], gravity=[0, -3, 0])
        before = deepcopy((source, settings, self.rig.manifest))
        first, second = self.bake(source, settings), self.bake(source, settings)
        self.assertEqual((first['clip']['tracks'], first['report']), (second['clip']['tracks'], second['report']))
        self.assertEqual((source, settings, self.rig.manifest), before)

    def test_only_the_chain_rotations_change(self):
        source = clip(self.rig, 1., lambda time: ((time, 0, 0), axis_angle([0, 1, 0], time)),
                      events=[dict(schema_version=1, time=.5, type='marker', target='body')])
        source['tracks'].append(dict(schema_version=1, target='t1', path='scale', interpolation='STEP',
                                     times=[0.], values=[[1., 1., 1.]]))
        self.rig.clips['source'] = source
        result = self.bake('source', config())['clip']
        others = [track for track in result['tracks'] if track['target'] not in TAIL or track['path'] != 'rotation']
        self.assertEqual(others, source['tracks'])
        self.assertEqual(len(result['tracks']), len(source['tracks']) + 3)
        self.assertEqual((result['id'], result['events'], result['fps']), ('source.spring', source['events'], 24))
        self.assertEqual(result['provenance']['ancestry'], [result['provenance']['input_hashes']['source-clip']])
        # A second bake replaces the tracks of the first instead of adding more.
        again = self.bake(result, config(), identifier='again')['clip']
        self.assertEqual((again['id'], len(again['tracks'])), ('again', len(result['tracks'])))

    def test_keys_fall_on_whole_frames_and_on_the_end(self):
        for duration, fps, expected in ((1., 24, 25), (1.21, 24, 31), (.01, 24, 2), (.7, 30, 22)):
            source = clip(self.rig, 1.)
            source['duration'] = duration
            for track in source['tracks']:
                track.update(times=[0.], values=track['values'][:1])
            result = self.bake(source, config(), fps=fps)
            times = result['clip']['tracks'][-1]['times']
            with self.subTest(duration=duration, fps=fps):
                self.assertEqual((len(times), times[-1], result['report']['frames']), (expected, duration, expected))
                np.testing.assert_allclose(times[:-1], np.arange(expected - 1) / fps, atol=1e-12)

    def test_authored_motion_on_the_chain_is_kept(self):
        times, poses = [index / 24 for index in range(49)], []
        for time in times:
            pose = neutral_pose(self.rig.skeleton)
            for name in TAIL:
                pose = rotate_bone(self.rig.skeleton, pose, name, axis_angle([0, 0, 1], .4 * math.sin(math.pi * time)))
            poses.append(pose)
        source = clip_from_poses(self.rig, 'wag', times, poses, fps=24, loop=True)
        stiff = self.bake(source, config(stiffness=1e6, damping=1))
        self.assertLess(stiff['report']['max_angle_rad'], .002)
        soft = self.bake(source, config(stiffness=60))
        self.assertGreater(soft['report']['max_angle_rad'], .05)
        self.assertGreater(bends(self.rig, soft['clip'], 't0').max(), .3)

    def test_a_stiff_chain_follows_a_turning_and_stretching_body(self):
        source = clip(self.rig, 1., lambda time: ((time, time, 0), axis_angle([0, 1, .5], 3 * time)))
        source['tracks'].append(dict(schema_version=1, target='body', path='scale', interpolation='LINEAR',
                                     times=[0., 1.], values=[[1., 1., 1.], [2., .5, 1.5]]))
        result = self.bake(source, config(stiffness=1e6, damping=1))
        self.assertLess(result['report']['max_angle_rad'], .003)
        # Bones between the root and the chain, and their own offsets, are carried along too.
        rig = rig_with_tail()
        for bone in rig.skeleton['bones']:
            if bone['id'] == 't0':
                bone['parent'] = 'side'
        rest = rig_with_tail().skeleton
        world = evaluate_fk(rest)
        next(bone for bone in rig.skeleton['bones'] if bone['id'] == 't0')['rest'] = decompose(
            np.linalg.inv(world['side']) @ world['t0'])
        self.assertLess(self.bake(clip(rig, 1., lambda time: ((0, 0, 0), axis_angle([0, 1, 0], 3 * time))),
                                  config(stiffness=1e6, damping=1), rig)['report']['max_angle_rad'], .003)

    def test_a_free_chain_hangs_straight_down_from_stretched_bones(self):
        source = clip(self.rig, 5., lambda time: ((0, 0, 0), axis_angle([1, 1, 0], .8)))
        for name, scale in (('body', [2., .5, 1.5]), ('t0', [.7, 1., 1.6])):
            source['tracks'].append(dict(schema_version=1, target=name, path='scale', interpolation='STEP',
                                         times=[0.], values=[scale]))
        result = self.bake(source, config(stiffness=0, drag=6, gravity=[0, -9.81, 0], max_angle_rad=3.))
        points = tails(self.rig, result['clip'], 5.)
        for upper, lower in zip(points, points[1:]):
            self.assertLess(np.linalg.norm((lower - upper)[[0, 2]]), 1e-3)
            self.assertLess((lower - upper)[1], -.05)

    def test_the_sign_of_a_source_quaternion_does_not_matter(self):
        source = clip(self.rig, 1., lambda time: ((time, 0, 0), axis_angle([0, 1, 0], 2 * time)))
        flipped = deepcopy(source)
        for track in flipped['tracks']:
            if track['path'] == 'rotation':
                track['values'][1::2] = [[-item for item in value] for value in track['values'][1::2]]
        first, second = (self.bake(item, config())['clip'] for item in (source, flipped))
        for name in TAIL:
            for one, other in zip(rotations(first, name), rotations(second, name)):
                self.assertLess(qangle(one, other), 1e-9)

    def test_extreme_jumps_and_settings_stay_finite_and_bounded(self):
        def jumps(size):
            return lambda time: ((size * (int(time * 24) % 2), -size * (int(time * 12) % 2), 0),
                                 axis_angle([1, 1, 0], math.pi * (int(time * 24) % 2)))
        for size in (1e3, 9e8):
            source = clip(self.rig, .5, jumps(size), loop=False)
            for stiffness, damping, drag, substeps in (
                    (0, 0, 0, 1), (1e6, 100, 1e4, 1), (1e6, 0, 0, 64), (.001, 100, 0, 4)):
                with self.subTest(size=size, stiffness=stiffness, damping=damping):
                    result = self.bake(source, config(
                        stiffness=stiffness, damping=damping, drag=drag, substeps=substeps,
                        gravity=[1e4, -1e4, 1e4], max_angle_rad=3.1, colliders=[ball([0, 0, 0], 1e3)]))
                    for name in TAIL:
                        values = rotations(result['clip'], name)
                        self.assertTrue(np.isfinite(values).all())
                        np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1, atol=1e-12)
                    self.assertLessEqual(result['report']['max_angle_rad'], 3.1 + 1e-6)

    def test_moving_straight_along_the_tail_flips_no_further_than_allowed(self):
        # The target and the lagging point are then exactly opposite each other.
        source = clip(self.rig, 1., lambda time: ((0, 0, -5. if time > .1 else 0), [0, 0, 0, 1]))
        result = self.bake(source, config(max_angle_rad=.7))
        self.assertAlmostEqual(result['report']['max_angle_rad'], .7, places=5)
        self.assertLess(bends(self.rig, result['clip'], 't0')[-1], .1)

    def test_rig_limits_hold_and_playback_repeats_the_bake(self):
        axis = [0, 0, 1]
        constraints = [dict(schema_version=1, id='hinge', bone='t0', type='hinge', axis=axis, minimum=-.15, maximum=.3),
                       dict(schema_version=1, id='ball', bone='t1', type='ball', swing=.1),
                       dict(schema_version=1, id='slide', bone='t2', type='translation', minimum=-.1, maximum=.1)]
        rig = rig_with_tail(constraints)
        source = clip(rig, 1., lambda time: ((.5 * math.sin(6 * time), .5 * math.sin(9 * time), 0), [0, 0, 0, 1]))
        free = self.bake(source, config())
        self.assertGreater(bends(self.rig, free['clip'], 't1').max(), .2)
        result = self.bake(source, config(), rig)
        rest = next(bone['rest']['rotation'] for bone in rig.skeleton['bones'] if bone['id'] == 't0')
        for value in rotations(result['clip'], 't0'):
            swing, twist = swing_twist(qmul(qinverse(rest), value), axis)
            self.assertLess(qangle(swing), 1e-6)
        self.assertGreater(bends(rig, result['clip'], 't0').max(), .1)
        self.assertLessEqual(bends(rig, result['clip'], 't0').max(), .3 + 1e-6)
        self.assertAlmostEqual(bends(rig, result['clip'], 't1').max(), .1, places=6)
        for key, time in enumerate(result['clip']['tracks'][-1]['times']):
            evaluated = evaluate_animation(rig, result['clip'], time)
            self.assertEqual(evaluated['constraints_applied'], [])
            for name in TAIL:
                self.assertLess(qangle(evaluated['pose']['bones'][name]['rotation'],
                                       rotations(result['clip'], name)[key]), 1e-6)

    def test_colliders_hold_the_chain_up(self):
        source = clip(self.rig, 2.)
        fall = dict(stiffness=5, gravity=[0, -9.81, 0], damping=.6, max_angle_rad=2., radius_m=.01)
        free = self.bake(source, config(**fall))
        self.assertLess(tails(self.rig, free['clip'], 2.)[0][1], .87)
        # The axes of the body bone equal the world's: a ball or bar under the end of the first bone.
        for name, collider in (('sphere', ball([0, -.15, -.2], .1)),
                               ('capsule', ball([-1, -.15, -.2], .1, end=[1, -.15, -.2]))):
            with self.subTest(shape=name):
                result = self.bake(source, config(colliders=[collider], **fall))
                self.assertLess(result['report']['max_penetration_m'], 1e-3)
                for time in np.arange(49) / 24:
                    for point in tails(self.rig, result['clip'], time):
                        offset = point - [0, .85, -.2]
                        if name == 'capsule':
                            offset[0] = 0
                        self.assertGreater(np.linalg.norm(offset), .11 - 1e-3)
                self.assertGreater(tails(self.rig, result['clip'], 2.)[0][1], .94)

    def test_a_collider_moves_with_its_bone_and_an_unavoidable_one_is_reported(self):
        # The sphere rises with the body, so it never reaches the tail.
        source = clip(self.rig, 1., lambda time: ((0, time, 0), [0, 0, 0, 1]))
        result = self.bake(source, config(colliders=[ball([0, .5, -.3], .1)], damping=1))
        self.assertEqual(result['report']['max_penetration_m'], 0)
        # The first bone cannot leave a sphere that covers everything within its reach.
        result = self.bake(clip(self.rig, .5), config(colliders=[ball([0, 0, 0], .5)]))
        self.assertGreater(result['report']['max_penetration_m'], .29)

    def test_the_additive_clip_restores_the_baked_pose(self):
        source = clip(self.rig, 1., lambda time: ((.3 * math.sin(6 * time), 0, 0), axis_angle([0, 1, 0], time)))
        rest = next(bone['rest']['rotation'] for bone in self.rig.skeleton['bones'] if bone['id'] == 't1')
        source['tracks'].append(dict(schema_version=1, target='t1', path='rotation', interpolation='LINEAR',
                                     times=[0., 1.], values=[rest, axis_angle([1, 0, 0], .5).tolist()]))
        baked = self.bake(source, config())['clip']
        added = self.bake(source, config(), output='additive')['clip']
        self.assertEqual(added['id'], 'source.spring-additive')
        self.assertEqual([(track['target'], track['path']) for track in added['tracks']],
                         [(name, 'rotation') for name in TAIL])
        for time in (0., .25, .5, 1.):
            blended = blend_poses(self.rig, evaluate_animation(self.rig, source, time)['pose'],
                                  evaluate_animation(self.rig, added, time)['pose'], 1., additive=True)
            direct = evaluate_animation(self.rig, baked, time)['pose']
            for name in TAIL:
                self.assertLess(qangle(*(pose['bones'][name]['rotation'] for pose in (blended, direct))), 1e-6)

    # Loops

    def test_warm_up_and_blend_close_a_loop(self):
        source = clip(self.rig, 1., lambda time: ((.1 * math.sin(2 * math.pi * time), 0, 0), [0, 0, 0, 1]), loop=True)
        cold = self.bake(source, config(preroll_loops=0, seam_blend=0))['report']['loop']
        self.assertGreater(cold['residual_rad'], .01)
        self.assertAlmostEqual(cold['seam_rad'], cold['residual_rad'], places=12)
        warm = self.bake(source, config(preroll_loops=4, seam_blend=0))['report']['loop']
        self.assertLess(warm['residual_rad'], 1e-4)
        # The blend closes what is left, changes only the last part, and has no jump of its own.
        raw = self.bake(source, config(preroll_loops=0, seam_blend=0))['clip']
        closed = self.bake(source, config(preroll_loops=0, seam_blend=.25))
        self.assertLess(closed['report']['loop']['seam_rad'], 1e-12)
        self.assertAlmostEqual(closed['report']['loop']['residual_rad'], cold['residual_rad'], places=12)
        change = [qangle(a, b) for a, b in zip(rotations(raw, 't0'), rotations(closed['clip'], 't0'))]
        self.assertEqual(max(change[:19]), 0)
        self.assertGreater(change[22], 0)
        self.assertLess(max(np.diff(change)), .5 * max(change))

    def test_the_loop_blend_stays_within_the_limits(self):
        for phase in (0, 1, 2):
            shifted = clip(self.rig, 1., lambda time: ((.5 * math.cos(2 * math.pi * time + phase), 0, 0), [0, 0, 0, 1]),
                           loop=True)
            result = self.bake(shifted, config(preroll_loops=0, seam_blend=.4, max_angle_rad=.1))
            self.assertLessEqual(result['report']['max_angle_rad'], .1 + 1e-6)
            self.assertGreater(result['report']['loop']['residual_rad'], .05)

    def test_root_travel_does_not_shake_a_loop(self):
        # Constant speed: any jump at the loop point would bend the chain.
        source = clip(self.rig, 1., lambda time: ((0, 0, 3 * time), [0, 0, 0, 1]), loop=True)
        self.assertLess(self.bake(source, config())['report']['max_angle_rad'], 1e-6)
        source['root_motion'] = 'in-place'
        self.assertGreater(self.bake(source, config())['report']['max_angle_rad'], .01)

    def test_a_walk_cycle_loops_without_a_visible_seam(self):
        geometry, template, landmarks, _ = make_geometry('quadruped')
        fitted = generate_skeleton(geometry, template, landmarks=landmarks, character_id='pet')
        rig = RigAsset(dict(id='pet', skeleton=fitted['skeleton'], controllers=fitted['controllers'],
                            limits=dict(DEFAULT_LIMITS), facial=dict(eyes=['eye.left', 'eye.right'])), geometry)
        walk = author_motions(rig, 'quadruped')['walk']
        settings = json.loads(EXAMPLE.read_text(encoding='utf-8'))
        result = self.bake(walk, settings, rig)
        self.assertLess(result['report']['loop']['residual_rad'], 1e-4)
        self.assertLess(result['report']['loop']['seam_rad'], 1e-4)
        self.assertGreater(result['report']['max_angle_rad'], .02)
        self.assertEqual(result['report']['max_penetration_m'], 0)
        self.assertEqual(result['clip']['contacts'], walk['contacts'])

    # Requests that cannot work

    def test_chains_must_fit_the_rig(self):
        source = clip(self.rig, .5)
        self.rejects('SPRING_BONE', source, config(['t0', 'nope']), '/chains/0/bones/1')
        self.rejects('SPRING_CHAIN', source, config(['t0', 't2']), '/chains/0/bones/1')
        self.rejects('SPRING_CHAIN', source, config(['t1', 't0']), '/chains/0/bones/1')
        self.rejects('SPRING_BONE', source, config(colliders=[ball([0, 0, 0], 1, bone='nope')]), '/colliders/0/bone')
        self.rejects('SPRING_ORDER', source, config(['t0'], colliders=[ball([0, 0, 0], 1, bone='t2')]), '/colliders/0')
        split = config(['t0'])
        split['chains'].append(dict(split['chains'][0], id='tip', bones=['t2']))
        self.rejects('SPRING_ORDER', source, split, '/chains/1')
        # The root itself can swing: nothing carries it.
        self.assertTrue(self.bake(source, config(['body'], gravity=[1, 0, 0]))['report']['max_angle_rad'] > 0)

    def test_bones_with_another_driver_are_refused(self):
        aim = dict(schema_version=1, id='aim', bone='t1', type='aim', axis=[0, 1, 0], point=[0, 5, 0])
        rig = rig_with_tail([aim])
        self.rejects('SPRING_CONTROL', clip(rig, .5), config(), '/chains/0/bones/1', rig=rig)
        copy = dict(schema_version=1, id='copy', bone='side', type='copy-rotation', target='t0')
        rig = rig_with_tail([copy])
        self.rejects('SPRING_ORDER', clip(rig, .5), config(colliders=[ball([0, 0, 0], .01, bone='side')]),
                     '/colliders/0', rig=rig)
        chain = dict(schema_version=1, id='reach', bones=TAIL, solver='fabrik', pole=[0, 1, 0],
                     tolerance=1e-4, iterations=8)
        rig = rig_with_tail(ik=[chain])
        contact = dict(schema_version=1, id='hold', chain='reach', start=0., end=.5, target=[0, 1, -.4], kind='grasp')
        self.rejects('SPRING_CONTROL', clip(rig, .5, contacts=[contact]), config(), rig=rig)
        self.bake(clip(rig, .5), config(), rig)  # Without a contact the solver is idle.

    def test_unusable_requests_are_refused_before_simulating(self):
        source = clip(self.rig, .5)
        self.rejects('SPRING_OUTPUT', source, config(), output='both')
        self.rejects('SPRING_CLIP', 'missing', config())
        for fps in (0, 61, 24., True):
            self.rejects('SPRING_FPS', source, config(), fps=fps)
        for identifier in ('a b', 'x' * 129, '/tmp/x'):
            self.rejects('SPRING_ID', source, config(), identifier=identifier)
        source['duration'] = 120.
        self.rejects('SPRING_LIMIT', source, config(substeps=64), fps=60)
        source = clip(self.rig, 1., loop=True)
        rest = rotations(source, 'body')[0].tolist()
        source['tracks'].append(dict(schema_version=1, target='t0', path='rotation', interpolation='LINEAR',
                                     times=[0., 1.], values=[rest, axis_angle([1, 0, 0], .3).tolist()]))
        self.rejects('SPRING_LOOP', source, config(), 't0')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual((report['code'], report['asset']), (code, asset), report)
        self.assertNotIn('alice', json.dumps(report))

    def test_schema_is_registered_strict_and_detached(self):
        name = KIND + '.schema.json'
        schema = schemas()[name]
        Draft202012Validator.check_schema(schema)
        stored = json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8'))
        self.assertEqual(stored, schema)
        self.assertEqual(generated_schemas()[ROOT / 'profiles' / name], schema)
        schema['properties'].clear()
        self.assertEqual(schemas()[name], stored)
        example = json.loads(EXAMPLE.read_text(encoding='utf-8'))
        for value in (config(), config(colliders=[ball([0, 0, 0], 1)]), example):
            Draft202012Validator(stored).validate(validate_contract(value))

    def test_hostile_values_are_refused_without_repeating_them(self):
        for value in ([], None, 'alice', {'kind': 'alice'}, {'kind': ['alice']}):
            self.rejects(value, 'SPRING_KIND')
        for name, bad in (('stiffness', -1), ('stiffness', 1e7), ('stiffness', '/alice'), ('stiffness', True),
                          ('damping', -.1), ('drag', None), ('gravity', [0, 0]), ('max_angle_rad', 0),
                          ('max_angle_rad', math.pi), ('radius_m', -1), ('bones', []), ('id', 'alice\n')):
            with self.subTest(name=name, bad=bad):
                with self.assertRaises(RigError) as caught:
                    validate_contract(config(**{name: bad}) if name != 'id' else dict(config(), id=bad))
                self.assertEqual(caught.exception.report['code'], 'SPRING_SCHEMA')
                self.assertIn(name, caught.exception.report['asset'])
                self.assertNotIn('alice', json.dumps(caught.exception.report))
        for name, bad in (('substeps', 0), ('substeps', 8.), ('substeps', 65), ('preroll_loops', 33),
                          ('seam_blend', .6), ('schema_version', 2), ('version', '1.0')):
            self.rejects(dict(config(), **{name: bad}), 'SPRING_SCHEMA', '/' + name)
        self.rejects(dict(config(), alice=1), 'SPRING_SCHEMA', '/')
        missing = config()
        del missing['colliders']
        self.rejects(missing, 'SPRING_SCHEMA', '/')
        self.rejects(dict(config(), substeps=10**5000), 'SPRING_SCHEMA')
        for bad in (math.nan, math.inf):
            self.rejects(config(stiffness=bad), 'RIG_NONFINITE')

    def test_names_and_paths_must_be_unique(self):
        twice = config()
        twice['chains'] *= 2
        self.rejects(twice, 'SPRING_DUPLICATE', '/chains/1/id')
        self.rejects(config(['t0', 't0']), 'SPRING_DUPLICATE', '/chains/0/bones/1')
        self.rejects(config(colliders=[ball([0, 0, 0], 1)] * 2), 'SPRING_DUPLICATE', '/colliders/1/id')

        def extended(*files):
            return dict(config(), extensions=[dict(namespace='a', payload=dict(path=path, sha256=digest * 64, bytes=1))
                                              for path, digest in files])
        validate_contract(extended(('a.json', '0'), ('a.json', '0')))
        self.rejects(extended(('../alice', '0')), 'SPRING_SCHEMA', '/extensions/0/payload/path')
        self.rejects(extended(('alice', '0'), ('Alice', '0')), 'SPRING_PATH', '/extensions/1/payload')
        self.rejects(extended(('alice', '0'), ('alice', '1')), 'SPRING_HASH_CONFLICT', '/extensions/1/payload')


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='alice-')
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name).resolve()
        cls.run_dir = cls.root / 'pet'
        fixture(cls.root, name='pet')

    def setUp(self):
        self.file, self.output = self.root / 'springs.json', self.root / 'baked.json'
        self.output.unlink(missing_ok=True)
        self.write(config(['b1', 'b2'], gravity=[1, 0, 0]))

    def write(self, value):
        self.file.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = physics_spring.main([str(item) for item in args])
        self.assertEqual((errors if status == 0 else output).getvalue(), '')
        return status, json.loads((errors if status else output).getvalue())

    def bake(self, *extra, run=None, destination=None, file=None, clip='neutral'):
        return self.cli('bake', '--file', file or self.file, '--run-dir', run or self.run_dir, '--clip', clip,
                        '--destination', destination or self.output, *extra)

    def rejects(self, code, answer):
        status, result = answer
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        self.assertNotIn('alice', json.dumps(result))

    def test_a_baked_file_can_be_added_to_the_run(self):
        before = (self.run_dir / 'rig.json').read_bytes()
        status, result = self.bake('--fps', '24', '--id', 'swing')
        self.assertEqual((status, result['ok'], result['clip'], result['frames']), (0, True, 'swing', 25), result)
        self.assertEqual((self.run_dir / 'rig.json').read_bytes(), before)
        copy = self.root / 'copy'
        fixture(self.root, name='copy')
        baked = json.loads(self.output.read_text(encoding='utf-8'))
        baked['rig_id'] = 'copy'
        mutate(copy, 'animate', dict(clip=baked))
        self.assertEqual(load_rig(copy).clips['swing']['tracks'], baked['tracks'])
        # The file is never replaced.
        written = self.output.read_bytes()
        self.rejects('SPRING_DESTINATION', self.bake())
        self.assertEqual(self.output.read_bytes(), written)

    def test_validate_needs_no_rig(self):
        for path, chains in ((self.file, 1), (EXAMPLE, 3)):
            status, result = self.cli('validate', '--file', path)
            self.assertEqual((status, result['chains'], result['rig_checked'], result['network_calls']),
                             (0, chains, False, False))

    def test_bad_input_gives_one_error_without_paths(self):
        text = json.dumps(config())
        for bad, code in ((text.replace('0.4', 'NaN'), 'RIG_NONFINITE'), ('{', 'RIG_JSON'), ('[' * 100_000, 'RIG_JSON'),
                          ('{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), ('[]', 'SPRING_KIND'),
                          (text.replace('"drag"', '"alice"'), 'SPRING_SCHEMA')):
            self.write(bad)
            self.rejects(code, self.cli('validate', '--file', self.file))
            self.rejects(code, self.bake())
        self.file.write_bytes(b' ' * (MAX_JSON_BYTES + 1))
        self.rejects('RIG_LIMIT_JSON', self.bake())
        for path in (self.root, self.root / 'alice.json', self.root / 'pet/rig.json/alice'):
            self.rejects('SPRING_IO', self.cli('validate', '--file', path))
        self.write(config(['b1']))
        self.rejects('SPRING_CLIP', self.bake(clip='alice'))
        self.rejects('SPRING_ID', self.bake('--id', '/alice'))
        self.rejects('SPRING_IO', self.bake(destination=self.run_dir / 'rig.json/alice.json'))
        self.assertFalse(self.output.exists())

    def test_unusable_runs_are_ordinary_errors(self):
        self.rejects('RIG_MISSING_ASSET', self.bake(run=self.root / 'alice'))
        broken = self.root / 'alice-broken'
        broken.mkdir()
        for content in (b'{"alice": 1}', b'\xff', b'[]'):
            (broken / 'rig.json').write_bytes(content)
            status, result = self.bake(run=broken)
            self.rejects(result['error']['code'], (status, result))
        damaged = self.root / 'damaged'
        fixture(self.root, name='damaged')
        for path in (damaged / 'geometry').rglob('*'):
            if path.is_file():
                path.write_bytes(path.read_bytes()[:-20])
        status, result = self.bake(run=damaged)
        self.rejects(result['error']['code'], (status, result))

    def test_missing_packages_are_ordinary_errors(self):
        # A new process, because imports and schemas are cached.
        code = ('import sys\nfor name in sys.argv[2].split(","): sys.modules[name] = None\n'
                'sys.path.insert(0, sys.argv[1])\nimport physics_spring\n'
                'raise SystemExit(physics_spring.main(sys.argv[3:]))')
        bake = ['bake', '--file', self.file, '--run-dir', self.run_dir, '--clip', 'neutral',
                '--destination', self.output]
        for missing, command, status in (('numpy', bake, 2), ('PIL', bake, None), ('jsonschema', bake, 2),
                                         ('numpy', ['validate', '--file', self.file], 0),
                                         ('numpy,PIL,jsonschema', ['capabilities'], 0)):
            run = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts'), missing, *map(str, command)],
                                 capture_output=True, text=True, timeout=120, check=False)
            with self.subTest(missing=missing, command=command[0]):
                self.assertNotIn('Traceback', run.stderr)
                if status is not None:
                    self.assertEqual(run.returncode, status, run.stderr)
                if run.returncode:
                    self.assertEqual(json.loads(run.stderr)['error']['code'], 'SPRING_DEPENDENCY')
            self.output.unlink(missing_ok=True)

    def test_capabilities_name_what_is_missing(self):
        status, value = self.cli('capabilities')
        self.assertEqual((status, value['contracts'], value['limits']), (0, [KIND], LIMITS))
        self.assertIn('wind', value['not_implemented'])


if __name__ == '__main__':
    unittest.main()
