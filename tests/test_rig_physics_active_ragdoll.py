from copy import deepcopy
import contextlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from jsonschema import Draft202012Validator

import physics_active_ragdoll
import physics_active_ragdoll_pybullet
import physics_active_ragdoll_solver
import physics_backends
from generate_schemas import build as generated_schemas
from physics_active_ragdoll import KIND, LIMITS, bake_active_ragdoll, schemas, validate_contract
from rig_animation import clip_from_poses, evaluate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_errors import MAX_JSON_BYTES, RigError
from rig_math import axis_angle, qangle, qinverse, qmatrix, qmul, signed_twist, slerp
from rig_models import Geometry, RigAsset, load_rig
from rig_operations import mutate
from rig_skeleton import neutral_pose, rotate_bone, skeleton_from_heads
from rig_test_helpers import fixture

EXAMPLE = ROOT / 'examples/physics-3d/humanoid-shoulder-hit.json'
ARM = ['a0', 'a1', 'a2']
LENGTH = .3


def rig_with_arm(constraints=(), ik=(), lengths=(LENGTH,) * 3):
    """A body bone carrying a straight arm that points along +X."""
    specs = [dict(id='body', role='body', parent=None, head=[0, 1, 0], tail=[0, 1.3, 0])]
    for index, length in enumerate(lengths):
        start = sum(lengths[:index])
        specs.append(dict(id=f'a{index}', role=f'arm.{index}', parent=f'a{index - 1}' if index else 'body',
                          head=[start, 1, 0], tail=[start + length, 1, 0]))
    return RigAsset(dict(id='armed', skeleton=skeleton_from_heads(specs), limits=dict(DEFAULT_LIMITS),
                         controllers=dict(ik=list(ik), constraints=list(constraints))), Geometry([], []))


def clip(rig, duration, change=None, *, fps=24, **options):
    """A clip whose pose at each time is the neutral one after change(time, pose)."""
    times, poses = np.linspace(0, duration, round(duration * fps) + 1).tolist(), []
    for time in times:
        pose = neutral_pose(rig.skeleton)
        poses.append((change(time, pose) if change else None) or pose)
    return clip_from_poses(rig, 'source', times, poses, fps=fps, **options)


def config(names=ARM, hits=(), substeps=8, gravity=(0, 0, 0), **changes):
    bone = dict(kp=20., kd=2., max_torque_nm=1000., alpha=1., mass_kg=1., radius_m=.04)
    bone.update(changes)
    return dict(schema_version=1, kind=KIND, id='flinch', version='1.0.0', substeps=substeps, gravity=list(gravity),
                bones=[dict(bone, bone=name) for name in names],
                impulses=[dict(id=f'hit-{index}', bone=name, time_s=time, impulse_n_s=list(impulse), along=along)
                          for index, (name, time, impulse, along) in enumerate(hits)])


def joint(bone, kind, **values):
    return dict(schema_version=1, id=bone + '-' + kind, bone=bone, type=kind, **values)


def rotations(clip, name):
    return np.array(next(track['values'] for track in clip['tracks']
                         if (track['target'], track['path']) == (name, 'rotation')))


def rest(rig, name):
    return np.array(next(bone['rest']['rotation'] for bone in rig.skeleton['bones'] if bone['id'] == name))


def bends(rig, clip, name):
    return np.array([qangle(rest(rig, name), value) for value in rotations(clip, name)])


def differences(first, second, names=ARM):
    """Largest angle between two clips at each key."""
    return np.array([[qangle(a, b) for a, b in zip(rotations(first, name), rotations(second, name))]
                     for name in names]).max(axis=0)


def arm_directions(result, names):
    """World directions of the rods; the body does not turn in the clips that use this."""
    world, directions = [None] * len(rotations(result, names[0])), []
    for name in names:
        world = [value if before is None else qmul(before, value)
                 for before, value in zip(world, rotations(result, name))]
        directions.append([qmatrix(value) @ [0, 1, 0] for value in world])
    return np.array(directions)


def reference(targets, count, kp, kd, radius, duration, step):
    """The same arm by the Newton-Euler equations in continuous form and a fourth-order method.

    It shares no code with the solver. targets(time) gives the local rotations wanted.
    """
    def cross(value):
        x, y, z = value
        return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])

    def turn(vector):
        angle = np.linalg.norm(vector)
        return axis_angle(vector, float(angle)) if angle > 1e-9 else np.r_[vector / 2, 1.]

    def vector(value):
        value = value if value[3] >= 0 else -value
        sine = np.linalg.norm(value[:3])
        return value[:3] * (2 * math.atan2(sine, value[3]) / sine if sine > 1e-12 else 2.)

    def acceleration(turns, spins, time):
        rods = [qmatrix(value) @ [0, LENGTH, 0] for value in turns]
        system, force = np.zeros((3 * count, 3 * count)), np.zeros(3 * count)
        now, later, sooner = targets(time), targets(time + 1e-6), targets(time - 1e-6)
        for body in range(count):
            here = slice(3 * body, 3 * body + 3)
            arms = [rods[index] * (.5 if index == body else 1) for index in range(body + 1)]
            pull = sum(np.cross(spins[index], np.cross(spins[index], arm)) for index, arm in enumerate(arms))
            for row, left in enumerate(arms):
                force[3 * row:3 * row + 3] -= cross(left) @ pull
                for column, right in enumerate(arms):
                    system[3 * row:3 * row + 3, 3 * column:3 * column + 3] -= cross(left) @ cross(right)
            axis = rods[body] / LENGTH
            along, across = radius**2 / 2, radius**2 / 4 + LENGTH**2 / 12
            inertia = across * np.eye(3) + (along - across) * np.outer(axis, axis)
            system[here, here] += inertia
            parent, carried = (turns[body - 1], spins[body - 1]) if body else ([0, 0, 0, 1.], np.zeros(3))
            error = vector(qmul(qmul(parent, now[body]), qinverse(turns[body])))
            pace = qmatrix(parent) @ vector(qmul(later[body], qinverse(sooner[body]))) / 2e-6
            torque = kp * error + kd * (pace + carried - spins[body])
            force[here] += torque - np.cross(spins[body], inertia @ spins[body])
            if body:
                force[3 * body - 3:3 * body] -= torque
        return np.linalg.solve(system, force).reshape(count, 3)

    turns, spins = [], []
    for index, value in enumerate(targets(0)):
        carried = turns[-1] if turns else [0, 0, 0, 1.]
        pace = qmatrix(carried) @ vector(qmul(targets(1e-6)[index], qinverse(targets(-1e-6)[index]))) / 2e-6
        turns.append(qmul(carried, value))
        spins.append(pace + (spins[-1] if spins else 0))
    spins, result = np.array(spins), [np.array(turns)]
    for number in range(round(duration / step)):
        time = number * step
        ahead = lambda spin, part: [qmul(turn(part * value), old) for value, old in zip(spin, turns)]
        first = acceleration(turns, spins, time)
        spin2 = spins + step / 2 * first
        second = acceleration(ahead(spins, step / 2), spin2, time + step / 2)
        spin3 = spins + step / 2 * second
        third = acceleration(ahead(spin2, step / 2), spin3, time + step / 2)
        spin4 = spins + step * third
        fourth = acceleration(ahead(spin3, step), spin4, time + step)
        turns = ahead((spins + 2 * spin2 + 2 * spin3 + spin4) / 6, step)
        spins = spins + step / 6 * (first + 2 * second + 2 * third + fourth)
        result.append(np.array(turns))
    return result


class Quiet(unittest.TestCase):
    def setUp(self):
        # An overflow or invalid value inside the solver must not pass as a mere warning.
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter('error', RuntimeWarning)
        self.rig = rig_with_arm()

    def rejects(self, code, action, asset=None):
        with self.assertRaises(RigError) as caught:
            action()
        self.assertEqual((caught.exception.report['code'], caught.exception.report['asset']), (code, asset),
                         caught.exception.report)
        return caught.exception.report


class SolverTests(Quiet):
    def bake(self, source, settings, rig=None, **options):
        return bake_active_ragdoll(rig or self.rig, source, settings, **options)

    # Physics with a known answer

    def test_one_bone_matches_the_exact_damped_oscillator(self):
        # A light tap on a bone at rest: a spring, a damper and the inertia of a rod about its end.
        kp, kd, tap = 20., .4, .01
        inertia = .04**2 / 4 + LENGTH**2 / 3
        result = self.bake(clip(self.rig, 2.), config(['a0'], [('a0', .25, (0, 0, tap), 1.)], 64, kp=kp, kd=kd))
        rate = kd / (2 * inertia)
        swing = math.sqrt(kp / inertia - rate**2)
        times = np.maximum(0, np.arange(49) / 24 - .25)
        exact = tap * LENGTH / inertia / swing * np.exp(-rate * times) * np.sin(swing * times)
        directions = arm_directions(result['clip'], ['a0'])[0]
        np.testing.assert_allclose(np.arcsin(directions[:, 2]), exact, atol=.03 * exact.max())

    def test_a_moving_three_bone_arm_matches_an_independent_solution(self):
        # Fast motion in three dimensions, where one wrong gyroscopic or arc term shows at once.
        def targets(time):
            return [qmul(rest(self.rig, name), axis_angle([1, 1, 0], angle * math.sin(6 * time)))
                    for name, angle in zip(ARM, (.8, .5, 0))]

        def pose(time, value):
            value['bones'] = {name: dict(rotation=turn.tolist()) for name, turn in zip(ARM, targets(time))}
        errors = []
        exact = reference(targets, 3, 60., .3, .1, .5, 1 / 480)
        source = clip(self.rig, .5, pose, fps=60)
        for substeps in (8, 64):
            baked = [rotations(self.bake(source, config(substeps=substeps, kp=60., kd=.3, radius_m=.1))['clip'], name)
                     for name in ARM]
            error = 0
            for key in range(31):
                turns = exact[key * 8]
                local = [turns[0], qmul(qinverse(turns[0]), turns[1]), qmul(qinverse(turns[1]), turns[2])]
                error = max(error, *(qangle(a, values[key]) for a, values in zip(local, baked)))
            errors.append(error)
        self.assertLess(errors[0], .02)
        self.assertLess(errors[1], .004)

    def test_a_hit_reaches_a_limb_through_a_joint_that_cannot_turn(self):
        # Two rods with a locked elbow move as one rod of their length and mass.
        single = rig_with_arm(lengths=[2 * LENGTH])
        whole = self.bake(clip(single, 1.), config(['a0'], [('a0', .2, (0, 0, .3), 1.)], mass_kg=2.), single)
        locked = rig_with_arm([joint('a1', 'locked')])
        hit = config(['a0', 'a1'], [('a1', .2, (0, 0, .3), 1.)])
        pair = self.bake(clip(locked, 1.), hit, locked)
        self.assertGreater(whole['report']['max_deviation_rad'], .03)
        np.testing.assert_allclose(bends(locked, pair['clip'], 'a0'), bends(single, whole['clip'], 'a0'), atol=1e-5)
        # A hinge passes on a hit from its side in the same way, and a hit along it bends the elbow.
        elbow = rig_with_arm([joint('a1', 'hinge', axis=[1, 0, 0], minimum=0., maximum=2.)])
        side = dict(hit, impulses=[dict(hit['impulses'][0], impulse_n_s=[0, .3, 0])])
        pushed = self.bake(clip(elbow, 1.), side, elbow)['clip']
        self.assertLess(bends(elbow, pushed, 'a1').max(), 1e-6)
        self.assertAlmostEqual(bends(elbow, pushed, 'a0').max(), whole['report']['max_deviation_rad'], places=4)

    def test_a_joint_at_its_end_passes_the_hit_on(self):
        elbow = rig_with_arm([joint('a1', 'hinge', axis=[1, 0, 0], minimum=0., maximum=2.)])
        peaks = {}
        for sign in (1, -1):
            result = self.bake(clip(elbow, 1.), config(['a0', 'a1'], [('a1', .2, (0, 0, sign * .3), 1.)]), elbow)
            angles = [signed_twist(qmul(qinverse(rest(elbow, 'a1')), value), [1, 0, 0])
                      for value in rotations(result['clip'], 'a1')]
            self.assertGreaterEqual(min(angles), -1e-6)
            peaks[sign] = (bends(elbow, result['clip'], 'a0').max(), max(angles))
        self.assertGreater(max(peaks[1][1], peaks[-1][1]), .01)  # One way it bends, the other way it
        self.assertLess(min(peaks[1][1], peaks[-1][1]), .005)  # stops without bouncing,
        self.assertGreater(min(peaks[1][0], peaks[-1][0]), .03)  # and both ways the upper arm moves.

    def test_limp_bones_fall_and_never_gain_height(self):
        result = self.bake(clip(self.rig, 3.), config(gravity=(0, -9.81, 0), kp=0, kd=0))
        directions = arm_directions(result['clip'], ARM)
        heights = [sum(LENGTH * (directions[lower, :, 1] * (.5 if lower == upper else 1)) for lower in range(upper + 1))
                   for upper in range(3)]
        energy = np.sum(heights, axis=0)  # Three equal masses, so the mean height of the centers.
        self.assertLess(energy.min(), -1.)
        self.assertLess(energy.max(), 1e-3)

    def test_a_body_that_speeds_up_acts_like_gravity(self):
        # The body starts at the speed that the path has halfway through each key interval.
        push, fps = 4., 48
        moving = clip(self.rig, .5, fps=fps, change=lambda time, pose: pose['bones'].update(
            body=dict(translation=[0, 1, push * time**2 / 2])))
        still = clip(self.rig, .5, fps=fps)
        pushed = self.bake(moving, config(substeps=16))['clip']
        pulled = self.bake(still, config(substeps=16, gravity=(0, 0, -push)))['clip']
        self.assertGreater(bends(self.rig, pulled, 'a0').max(), .3)
        self.assertLess(differences(pushed, pulled).max(), .05 * bends(self.rig, pulled, 'a0').max())
        steady = clip(self.rig, 1., lambda time, pose: pose['bones'].update(body=dict(translation=[0, 1, 3 * time])))
        self.assertLess(self.bake(steady, config())['report']['max_deviation_rad'], 1e-9)

    def test_a_turning_body_carries_its_limbs(self):
        # With a damper alone, the limb keeps the speed of the body from the first step on.
        turning = clip(self.rig, 1., lambda time, pose: rotate_bone(self.rig.skeleton, pose, 'body',
                                                                    axis_angle([1, 0, 0], 2 * time)))
        report = self.bake(turning, config(['a0'], kp=0., kd=50.))['report']
        self.assertLess(report['max_deviation_rad'], 1e-6)  # It turns about the arm's own length.
        turning = clip(self.rig, 1., lambda time, pose: rotate_bone(self.rig.skeleton, pose, 'body',
                                                                    axis_angle([0, 1, 0], 2 * time)))
        self.assertLess(self.bake(turning, config(['a0'], kp=0., kd=50.))['report']['max_deviation_rad'], .01)

    # Following the clip and coming back to it

    def test_a_hit_limb_leaves_the_clip_and_comes_smoothly_back(self):
        def swing(time, pose):
            return rotate_bone(self.rig.skeleton, pose, 'a0', axis_angle([0, 0, 1], .6 * math.sin(3 * time)))
        source = clip(self.rig, 4., swing)
        # Soft joints: what the hit adds fades step by step, without a second swing.
        soft = [self.bake(source, config(hits=hits, kp=60., kd=6.))['clip'] for hits in ([], [('a2', .5, (0, .5, 2.), 1.)])]
        gap = differences(*soft)
        self.assertLess(gap[:13].max(), 1e-12)  # Nothing before the hit.
        self.assertGreater(gap.max(), .1)
        halves = np.array([gap[start:start + 12].max() for start in range(13, 85, 12)])
        self.assertTrue(np.all(halves[1:] < .35 * halves[:-1]), halves)
        # Firm joints also stay near the moving clip itself, and are back in half a second.
        hit = self.bake(source, config(hits=[('a2', .5, (0, 2., 8.), 1.)], kp=300., kd=25.))
        gap = np.maximum(differences(hit['clip'], source, ['a0']), np.maximum(
            bends(self.rig, hit['clip'], 'a1'), bends(self.rig, hit['clip'], 'a2')))
        self.assertGreater(gap.max(), .15)
        self.assertLess(gap[25:].max(), .1 * gap.max())
        self.assertAlmostEqual(hit['report']['max_deviation_rad'], gap.max(), places=9)
        self.assertAlmostEqual(hit['report']['final_deviation_rad'], gap[-1], places=9)

    def test_the_sign_of_a_source_key_does_not_matter(self):
        # q and -q are the same rotation, and imported clips mix them.
        source = clip(self.rig, 1., lambda time, pose: rotate_bone(self.rig.skeleton, pose, 'a0',
                                                                   axis_angle([0, 0, 1], time)))
        flipped = deepcopy(source)
        for track in flipped['tracks']:
            track['values'] = [[-item for item in value] if key % 3 else value
                               for key, value in enumerate(track['values'])]
        first, second = (self.bake(item, config())['clip'] for item in (source, flipped))
        self.assertLess(differences(first, second).max(), 1e-9)
        values = rotations(second, 'a0')
        self.assertGreater(np.min(np.sum(values[1:] * values[:-1], axis=1)), 0)

    def test_stiffer_joints_give_way_less_and_more_damping_ends_the_swing(self):
        def tail(**changes):
            result = self.bake(clip(self.rig, 2.), config(['a0'], [('a0', .1, (0, 0, .5), 1.)], **changes))
            return bends(self.rig, result['clip'], 'a0')
        self.assertLess(tail(kp=80.).max(), .8 * tail(kp=20.).max())
        self.assertLess(tail(kd=1.)[24:].max(), .2 * tail(kd=.1)[24:].max())

    def test_where_and_when_a_hit_lands_matters(self):
        source = clip(self.rig, 1.)
        base = bends(self.rig, self.bake(source, config(['a0'], [('a0', .3, (0, 0, .3), 0)]))['clip'], 'a0')
        self.assertLess(base.max(), 1e-12)  # At the joint itself it moves nothing.
        half, full = (bends(self.rig, self.bake(source, config(['a0'], [('a0', .3, (0, 0, .3), along)]))['clip'], 'a0')
                      for along in (.5, 1))
        self.assertAlmostEqual(half.max() / full.max(), .5, places=2)
        for time, still in ((0, 1), (.5, 13), (.5 - 1e-6, 12), (.99, 24)):
            moved = bends(self.rig, self.bake(source, config(['a0'], [('a0', time, (0, 0, .3), 1)]))['clip'], 'a0')
            self.assertEqual(int(np.argmax(moved > 1e-9)), still, time)
        # A last frame that is cut short lasts no longer than the clip.
        fall = config(['a0'], gravity=(0, -2, 0), substeps=64, kp=0, kd=0)
        source = clip(self.rig, .55, fps=20)
        coarse, fine = (bends(self.rig, self.bake(source, fall, fps=fps)['clip'], 'a0') for fps in (2, 20))
        self.assertEqual(len(coarse), 3)
        np.testing.assert_allclose(coarse[1:], fine[-2:], atol=.02)
        # Two hits at one moment add up.
        twice = self.bake(clip(self.rig, 1.), config(['a0'], [('a0', .3, (0, 0, .15), 1)] * 2))['clip']
        np.testing.assert_allclose(bends(self.rig, twice, 'a0'), full, atol=1e-12)

    def test_joints_never_exceed_their_torque(self):
        source, hit = clip(self.rig, 1.5), [('a2', .2, (0, 1, .5), 1.)]
        strong = self.bake(source, config(hits=hit))['report']
        self.assertEqual(strong['torque_limited_steps'], 0)
        self.assertGreater(strong['max_torque_nm'], 10)
        for limit in (3., .5, 0.):
            report = self.bake(source, config(hits=hit, max_torque_nm=limit))['report']
            self.assertLessEqual(report['max_torque_nm'], limit)
            self.assertGreaterEqual(report['max_torque_nm'], .99 * limit)
            self.assertGreater(report['torque_limited_steps'], 0)
            self.assertGreater(report['max_deviation_rad'], strong['max_deviation_rad'])
        # A weak joint cannot hold the arm up. A strong enough one can.
        weight = 9.81 * LENGTH / 2
        for limit, low, high in ((.5 * weight, 1., 4.), (2 * weight, 0, .3)):
            report = self.bake(source, config(['a0'], gravity=(0, -9.81, 0), max_torque_nm=limit))['report']
            self.assertTrue(low < report['max_deviation_rad'] < high, report)

    def test_alpha_blends_each_bone_between_clip_and_simulation(self):
        source, settings = clip(self.rig, 1.), config(hits=[('a2', .2, (0, 1, .5), 1.)])
        full = self.bake(source, settings)['clip']
        for bone, alpha in zip(settings['bones'], (0, .5, 1)):
            bone['alpha'] = alpha
        mixed = self.bake(source, settings)['clip']
        for name, alpha in zip(ARM, (0, .5, 1)):
            for value, whole in zip(rotations(mixed, name), rotations(full, name)):
                self.assertLess(qangle(value, slerp(rest(self.rig, name), whole, alpha)), 1e-9)

    def test_joint_limits_hold_in_the_new_clip(self):
        limits = [joint('a0', 'ball', swing=.2), joint('a1', 'hinge', axis=[1, 0, 0], minimum=0., maximum=.3),
                  joint('a2', 'swing-twist', axis=[0, 1, 0], minimum=-.1, maximum=.1, swing=.4)]
        rig = rig_with_arm(limits)
        settings = config(hits=[('a2', .1, (0, 2, 2), 1.), ('a1', .5, (0, -2, -3), .5)], alpha=.7)
        result = self.bake(clip(rig, 1.), settings, rig)['clip']
        self.assertGreater(bends(rig, result, 'a0').max(), .13)
        self.assertLess(bends(rig, result, 'a0').max(), .7 * .2 + 1e-6)
        # Halfway between two ends of a wide hinge, the short way round is outside its range.
        wide = rig_with_arm([joint('a1', 'hinge', axis=[1, 0, 0], minimum=-2., maximum=2.)])
        bent = clip(wide, 1., lambda time, pose: rotate_bone(wide.skeleton, pose, 'a1', axis_angle([1, 0, 0], 1.9)))
        for sign in (1, -1):
            hit = [('a1', .1, (0, 0, 9 * sign), 1.)]
            blended = self.bake(bent, config(['a0', 'a1'], hit, alpha=.5, kp=0, kd=0), wide)['clip']
            for baked, on, names in ((result, rig, ARM), (blended, wide, ['a0', 'a1'])):
                # Playback applies the limits again. It must find nothing to change.
                for key, time in enumerate(np.arange(25) / 24):
                    pose = evaluate_animation(on, baked, min(1., time))['pose']['bones']
                    for name in names:
                        self.assertLess(qangle(pose[name]['rotation'], rotations(baked, name)[key]), 1e-6)

    def test_scale_changes_the_length_of_a_limb(self):
        tap = [('a0', .2, (0, 0, .05), 1.)]
        double = clip(self.rig, 1., lambda time, pose: pose['bones'].update(body=dict(scale=[2, 2, 2])))
        long = rig_with_arm(lengths=[2 * LENGTH])
        scaled = bends(self.rig, self.bake(double, config(['a0'], tap))['clip'], 'a0')
        np.testing.assert_allclose(scaled, bends(long, self.bake(clip(long, 1.), config(['a0'], tap), long)['clip'],
                                                 'a0'), atol=1e-9)
        # The same for a limb carried by an unlisted bone of a turning body.
        def turn(scale):
            return lambda time, pose: pose['bones'].update(body=dict(
                rotation=qmul(rest(self.rig, 'body'), axis_angle([1, 2, 3], math.sin(4 * time))).tolist(),
                scale=[scale] * 3))
        long = rig_with_arm(lengths=[2 * LENGTH] * 3)
        small = self.bake(clip(self.rig, 1., turn(2)), config(['a1', 'a2']))
        large = self.bake(clip(long, 1., turn(1)), config(['a1', 'a2']), long)
        self.assertGreater(small['report']['max_deviation_rad'], .5)
        self.assertLess(differences(small['clip'], large['clip'], ['a1', 'a2']).max(), 1e-9)
        flat = clip(self.rig, 1., lambda time, pose: pose['bones'].update(body=dict(scale=[1, 2, 1])))
        self.rejects('RAGDOLL_SCALE', lambda: self.bake(flat, config(['a0'], tap)), 'body')

    def test_extreme_input_stays_finite_and_repeats_exactly(self):
        hinge = rig_with_arm([joint('a1', 'hinge', axis=[1, 0, 0], minimum=0., maximum=2.)])
        jump = lambda time, pose: pose['bones'].update(body=dict(translation=[1e4 * (time > .2), 1, 0]))
        hits = [('a2', .1, (1e6, 1e6, -1e6), 1.), ('a0', .3, (0, -1e6, 1e6), .5)]
        for rig in (self.rig, hinge):
            for change in (dict(), dict(kp=1e6, kd=1e6, max_torque_nm=1e6), dict(kp=1e6, kd=0, max_torque_nm=1e6),
                           dict(kp=0, kd=0, max_torque_nm=0), dict(kp=1e6, kd=1e6, max_torque_nm=1e-3),
                           dict(mass_kg=1e-3, radius_m=1e-3), dict(mass_kg=1e4, radius_m=10.)):
                with self.subTest(**change):
                    settings = config(hits=hits, substeps=2, gravity=(0, -1e3, 0), **change)
                    source = clip(rig, .5, jump)
                    first, second = self.bake(source, settings, rig), self.bake(source, settings, rig)
                    self.assertEqual(first['clip']['tracks'], second['clip']['tracks'])
                    self.assertEqual(first['report'], second['report'])
                    self.assertLessEqual(first['report']['max_torque_nm'], settings['bones'][0]['max_torque_nm'])
                    for name in ARM:
                        self.assertTrue(np.allclose(np.linalg.norm(rotations(first['clip'], name), axis=1), 1))
        # A gentle joint brings even such a limb back.
        settled = self.bake(clip(self.rig, 4.), config(hits=[('a2', .1, (0, 1e3, 0), 1.)], kp=200., kd=40.))
        self.assertGreater(settled['report']['max_deviation_rad'], 1)
        self.assertLess(settled['report']['final_deviation_rad'], .05)

    # The new clip

    def test_only_the_listed_bones_change(self):
        chain = dict(schema_version=1, id='reach', bones=ARM, solver='fabrik', pole=[0, 1, 0], tolerance=1e-4,
                     iterations=8)
        rig = rig_with_arm(ik=[chain])
        source = clip(rig, .6, lambda time, pose: pose['bones'].update(
            body=dict(translation=[time, 1, 0]), a2=dict(translation=[0, LENGTH + time / 9, 0])), loop=True,
            events=[dict(schema_version=1, time=.25, type='marker', target='a0', value='hit')])
        settings, before = config(['a1', 'a2'], [('a2', .2, (0, 1, .5), 1.)]), deepcopy(source)
        baked = self.bake(source, settings, rig, fps=10, identifier='flinch')
        result = baked['clip']
        self.assertEqual(source, before)
        kept = lambda value: [track for track in value['tracks'] if track['path'] != 'rotation']
        self.assertEqual(kept(result), kept(source))
        self.assertEqual({track['target'] for track in result['tracks'] if track['path'] == 'rotation'}, {'a1', 'a2'})
        self.assertEqual((result['id'], result['fps'], result['loop'], result['duration'], result['events']),
                         ('flinch', 10, False, .6, source['events']))
        np.testing.assert_allclose(result['tracks'][-1]['times'], np.arange(7) / 10)
        self.assertEqual((baked['report']['frames'], baked['report']['solver_steps']), (7, 48))
        record = result['provenance']
        self.assertEqual(record['operation'], 'Physics-baked active ragdoll (numpy)')
        self.assertEqual(set(record['input_hashes']), {'source-clip', 'active-ragdoll-config', 'rig'})
        self.assertEqual(record['ancestry'][-1], record['input_hashes']['source-clip'])
        self.assertEqual(self.bake(source, settings, rig)['clip']['id'], 'source.ragdoll')
        # A length that is no whole number of frames ends with one shorter step.
        odd = self.bake(source, settings, rig, fps=7)['clip']['tracks'][-1]['times']
        np.testing.assert_allclose(odd, [0, 1 / 7, 2 / 7, 3 / 7, 4 / 7, .6])

    def test_separate_limbs_and_the_root_can_be_listed(self):
        both = config(['a2', 'body'], [('body', .1, (.5, 0, 0), 1.)])
        self.rejects('RAGDOLL_CHAIN', lambda: self.bake(clip(self.rig, .5), both), '/bones/0/bone')
        both['bones'] += config(['a1', 'a0'])['bones']
        self.assertGreater(self.bake(clip(self.rig, .5), both)['report']['max_deviation_rad'], .01)
        specs = [dict(id='body', role='body', parent=None, head=[0, 1, 0], tail=[0, 1.3, 0])]
        specs += [dict(id=name, role=name, parent='body', head=[side, 1, 0], tail=[2 * side, 1, 0])
                  for name, side in (('left', .3), ('right', -.3))]
        pair = RigAsset(dict(id='pair', skeleton=skeleton_from_heads(specs), limits=dict(DEFAULT_LIMITS),
                             controllers=dict(ik=[], constraints=[])), Geometry([], []))
        result = self.bake(clip(pair, .5), config(['left', 'right'], [('left', .1, (0, 0, .5), 1.)]), pair)['clip']
        self.assertGreater(bends(pair, result, 'left').max(), .05)
        self.assertLess(bends(pair, result, 'right').max(), 1e-12)

    # Requests that cannot work

    def test_bones_with_another_driver_are_refused(self):
        source = clip(self.rig, .5)
        self.rejects('RAGDOLL_BONE', lambda: self.bake(source, config(['a0', 'nope'])), '/bones/1/bone')
        self.rejects('RAGDOLL_CHAIN', lambda: self.bake(source, config(['a0', 'a2'])), '/bones/1/bone')
        aim = rig_with_arm([joint('a1', 'aim', axis=[0, 1, 0], point=[0, 5, 0])])
        self.rejects('RAGDOLL_CONTROL', lambda: self.bake(clip(aim, .5), config(), aim), '/bones/1/bone')
        copied = rig_with_arm([joint('a0', 'copy-rotation', target='body')])
        self.rejects('RAGDOLL_CONTROL', lambda: self.bake(clip(copied, .5), config(), copied), '/bones/0/bone')
        chain = dict(schema_version=1, id='reach', bones=ARM, solver='fabrik', pole=[0, 1, 0], tolerance=1e-4,
                     iterations=8)
        rig = rig_with_arm(ik=[chain])
        contact = dict(schema_version=1, id='hold', chain='reach', start=0., end=.5, target=[.6, 1.2, 0], kind='grasp')
        self.rejects('RAGDOLL_CONTROL', lambda: self.bake(clip(rig, .5, contacts=[contact]), config(), rig))
        self.bake(clip(rig, .5), config(), rig)  # Without a contact the solver is idle.

    def test_unusable_requests_are_refused_before_simulating(self):
        source = clip(self.rig, .5)
        self.rejects('RAGDOLL_CLIP', lambda: self.bake('missing', config()))
        self.rejects('RAGDOLL_SOLVER', lambda: self.bake(source, config(), solver='bullet'))
        for fps in (0, 61, 24., True):
            self.rejects('RAGDOLL_FPS', lambda: self.bake(source, config(), fps=fps))
        for identifier in ('a b', 'x' * 129, '/tmp/x', ''):
            self.rejects('RAGDOLL_ID', lambda: self.bake(source, config(), identifier=identifier))
        late = config(hits=[('a0', .1, (0, 1, 0), 1.), ('a0', .5, (0, 1, 0), 1.)])
        self.rejects('RAGDOLL_IMPULSE', lambda: self.bake(source, late), '/impulses/1/time_s')
        source['duration'] = 120.
        with mock.patch.object(physics_active_ragdoll_solver, '_sample', side_effect=InterruptedError):
            self.rejects('RAGDOLL_LIMIT', lambda: self.bake(source, config(substeps=64), fps=60))
            with self.assertRaises(InterruptedError):
                self.bake(source, config(substeps=16), fps=60)

    def test_a_clip_too_large_to_load_is_refused(self):
        specs = [dict(id='body', role='body', parent=None, head=[0, 1, 0], tail=[0, 1.3, 0])]
        specs += [dict(id=f'w{index}', role=f'whisker.{index}', parent='body', head=[index, 1, 0],
                       tail=[index, 1, .2]) for index in range(34)]
        rig = RigAsset(dict(id='whiskers', skeleton=skeleton_from_heads(specs), limits=dict(DEFAULT_LIMITS),
                            controllers=dict(ik=[], constraints=[])), Geometry([], []))
        source, settings = clip(rig, 1.), config([f'w{index}' for index in range(34)], substeps=1)
        source['duration'] = 120.
        with mock.patch.object(physics_active_ragdoll_solver, '_sample', side_effect=AssertionError('simulated first')):
            self.rejects('RAGDOLL_LIMIT', lambda: self.bake(source, settings, rig, fps=60))
        # The rest of the clip counts as well, so the finished size is checked to the byte.
        source = clip(self.rig, .5)
        size = len((json.dumps(self.bake(source, config())['clip'], indent=2, ensure_ascii=False) + '\n').encode())
        with mock.patch.object(physics_active_ragdoll_solver, 'MAX_JSON_BYTES', size):
            self.bake(source, config())
        with mock.patch.object(physics_active_ragdoll_solver, 'MAX_JSON_BYTES', size - 1):
            self.rejects('RAGDOLL_LIMIT', lambda: self.bake(source, config()))


class MotorTests(Quiet):
    """The PyBullet side as far as it can be checked without PyBullet."""

    def bake(self, source, settings, rig=None):
        return bake_active_ragdoll(rig or self.rig, source, settings, solver='pybullet', interpreter='/alice/python')

    def test_a_missing_or_broken_worker_is_an_ordinary_error(self):
        source = clip(self.rig, .5)
        report = self.rejects('RAGDOLL_PYBULLET', lambda: self.bake(source, config()))
        self.assertNotIn('alice', json.dumps(report))
        crash = physics_backends.BackendError('PHYSICS_BACKEND_CRASH', 'Cannot execute /alice/python')
        busy = physics_backends.BackendError('PHYSICS_BUSY', 'Another worker')
        with mock.patch.object(physics_backends.PyBulletBackend, '_discover') as discover, \
                mock.patch.object(physics_backends, '_run_process') as run:
            for error, code in ((None, 'RAGDOLL_PYBULLET_FAILED'), (crash, 'RAGDOLL_PYBULLET_FAILED'),
                                (OSError('/alice'), 'RAGDOLL_PYBULLET_FAILED'), (busy, 'RAGDOLL_PYBULLET_BUSY')):
                run.side_effect = error
                report = self.rejects(code, lambda: self.bake(source, config()))
                self.assertNotIn('alice', json.dumps(report))
            discover.side_effect = busy
            self.rejects('RAGDOLL_PYBULLET_BUSY', lambda: self.bake(source, config()))

    def test_what_the_motors_cannot_do_is_refused_before_starting_one(self):
        stretch = clip(self.rig, .5, lambda time, pose: pose['bones'].update(
            a1=dict(translation=[0, LENGTH + time / 9, 0])))
        with mock.patch.object(physics_backends.PyBulletBackend, '_discover'), \
                mock.patch.object(physics_backends, '_run_process', side_effect=AssertionError('started')):
            self.rejects('RAGDOLL_PYBULLET_SHAPE', lambda: self.bake(stretch, config()))
            self.rejects('RAGDOLL_PYBULLET_STEP', lambda: self.bake(clip(self.rig, .5), config(kd=1e5)))

    def test_worker_states_are_checked_and_used(self):
        source, states = clip(self.rig, .5), []

        def worker(command, root, **options):
            self.assertEqual((command[0], command[1]), ('/alice/python' if os.name == 'posix' else command[0], '-I'))
            job = json.loads((root / 'worker-job.json').read_bytes())
            self.assertEqual((job['parents'], len(job['steps']), job['stride']), ([-1, 0, 1], 96, 8))
            (root / 'states.json').write_text(json.dumps(dict(rotations=states, max_torque_nm=1., limited=2)))
        bent = qmul(axis_angle([0, 0, 1], .3), rest(self.rig, 'a0')).tolist()
        with mock.patch.object(physics_backends.PyBulletBackend, '_discover'), \
                mock.patch.object(physics_backends, '_run_process', side_effect=worker):
            self.rejects('RAGDOLL_PYBULLET_FAILED', lambda: self.bake(source, config()))
            states += [[bent] * 3] * 13
            result = self.bake(source, config())
            self.assertEqual((result['report']['max_torque_nm'], result['report']['torque_limited_steps'],
                              result['report']['solver']), (1., 2, 'pybullet'))
            np.testing.assert_allclose(bends(self.rig, result['clip'], 'a0'), .3, atol=1e-9)
            self.assertIn('pybullet', result['clip']['provenance']['operation'])
            stiff = rig_with_arm([joint('a0', 'ball', swing=.2)])
            self.rejects('RAGDOLL_PYBULLET_LIMIT', lambda: self.bake(clip(stiff, .5), config(), stiff))


# This class exists only where its solver does, so that no run counts it as skipped.
if os.environ.get('HATCH_PHYSICS_BACKEND_TEST') == '1' and os.environ.get('HATCH_PYBULLET_PYTHON'):
    class RealMotorTests(Quiet):
        def compare(self, rig, source, settings, names, limit):
            bullet = bake_active_ragdoll(rig, source, settings, solver='pybullet',
                                         interpreter=os.environ['HATCH_PYBULLET_PYTHON'])
            own = bake_active_ragdoll(rig, source, dict(settings, substeps=64))
            self.assertGreater(bullet['report']['max_deviation_rad'], 8 * limit)
            self.assertLess(differences(bullet['clip'], own['clip'], names).max(), limit)
            return bullet['report']

        def test_a_hit_arm_moves_alike_in_both_solvers(self):
            self.compare(self.rig, clip(self.rig, 1.), config(
                hits=[('a2', .2, (0, 1, .5), 1.), ('a1', .5, (1, -1, .5), .3)]), ARM, .01)

        def test_a_moving_and_turning_body_moves_the_arm_alike(self):
            def move(time, pose):
                pose['bones']['body'] = dict(
                    translation=[.2 * math.sin(5 * time), 1 + .1 * math.sin(7 * time), 0],
                    rotation=qmul(rest(self.rig, 'body'), axis_angle([1, 2, 3], math.sin(4 * time))).tolist())
                return rotate_bone(self.rig.skeleton, pose, 'a1', axis_angle([1, 1, 0], .8 * math.sin(6 * time)))
            self.compare(self.rig, clip(self.rig, 1., move), config(
                hits=[('a2', .2, (0, 1, .5), 1.)], gravity=(0, -9.81, 0)), ARM, .02)

        def test_weak_motors_give_way_alike(self):
            report = self.compare(self.rig, clip(self.rig, 1.), config(
                hits=[('a2', .2, (0, 1, .5), 1.)], max_torque_nm=4.), ARM, .03)
            self.assertLessEqual(report['max_torque_nm'], 4. + 1e-9)
            self.assertGreater(report['torque_limited_steps'], 0)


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
        for value in (config(), config(hits=[('a0', 1, (0, 0, 1), 0)]), example):
            Draft202012Validator(stored).validate(validate_contract(value))

    def test_hostile_values_are_refused_without_repeating_them(self):
        for value in ([], None, 'alice', {'kind': 'alice'}, {'kind': ['alice']}):
            self.rejects(value, 'RAGDOLL_KIND')
        for name, bad in (('kp', -1), ('kp', 1e7), ('kp', '/alice'), ('kp', True), ('kd', None), ('kd', -.1),
                          ('max_torque_nm', -1), ('alpha', 1.1), ('alpha', -.1), ('mass_kg', 0), ('radius_m', 0),
                          ('bone', 'alice\n')):
            value = config(['a0'])
            value['bones'][0][name] = bad
            self.rejects(value, 'RAGDOLL_SCHEMA', '/bones/0/' + name)
        for name, bad in (('time_s', -1), ('time_s', 121), ('impulse_n_s', [0, 0]), ('along', 2), ('id', '')):
            value = config(hits=[('a0', 1, (0, 0, 1), 0)])
            value['impulses'][0][name] = bad
            self.rejects(value, 'RAGDOLL_SCHEMA', '/impulses/0/' + name)
        for name, bad in (('substeps', 0), ('substeps', 8.), ('substeps', 65), ('gravity', [0, 0]), ('bones', []),
                          ('schema_version', 2), ('version', '1.0'), ('id', 'alice\n')):
            self.rejects(dict(config(), **{name: bad}), 'RAGDOLL_SCHEMA', '/' + name)
        self.rejects(dict(config(), alice=1), 'RAGDOLL_SCHEMA', '/')
        missing = config()
        del missing['impulses']
        self.rejects(missing, 'RAGDOLL_SCHEMA', '/')
        self.rejects(dict(config(), substeps=10**5000), 'RAGDOLL_SCHEMA')
        for bad in (math.nan, math.inf):
            self.rejects(config(kp=bad), 'RIG_NONFINITE')

    def test_names_and_paths_must_fit_together(self):
        self.rejects(config(['a0', 'a0']), 'RAGDOLL_DUPLICATE', '/bones/1/bone')
        twice = config(hits=[('a0', 1, (0, 0, 1), 0)] * 2)
        twice['impulses'][1]['id'] = twice['impulses'][0]['id']
        self.rejects(twice, 'RAGDOLL_DUPLICATE', '/impulses/1/id')
        self.rejects(config(['a0'], hits=[('a1', 1, (0, 0, 1), 0)]), 'RAGDOLL_IMPULSE', '/impulses/0/bone')

        def extended(*files):
            return dict(config(), extensions=[dict(namespace='a', payload=dict(path=path, sha256=digest * 64, bytes=1))
                                              for path, digest in files])
        validate_contract(extended(('a.json', '0'), ('a.json', '0')))
        self.rejects(extended(('../alice', '0')), 'RAGDOLL_SCHEMA', '/extensions/0/payload/path')
        self.rejects(extended(('alice', '0'), ('Alice', '0')), 'RAGDOLL_PATH', '/extensions/1/payload')
        self.rejects(extended(('alice', '0'), ('alice', '1')), 'RAGDOLL_HASH_CONFLICT', '/extensions/1/payload')


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='alice-')
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name).resolve()
        cls.run_dir = cls.root / 'pet'
        fixture(cls.root, name='pet')

    def setUp(self):
        self.file, self.output = self.root / 'ragdoll.json', self.root / 'baked.json'
        self.output.unlink(missing_ok=True)
        self.write(config(['b1', 'b2'], [('b2', .2, (.5, 0, 0), 1.)]))

    def write(self, value):
        self.file.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = physics_active_ragdoll.main([str(item) for item in args])
        self.assertEqual((errors if status == 0 else output).getvalue(), '')
        return status, json.loads((errors if status else output).getvalue())

    def bake(self, *extra, run=None, destination=None, clip='neutral'):
        return self.cli('bake', '--file', self.file, '--run-dir', run or self.run_dir, '--clip', clip,
                        '--destination', destination or self.output, *extra)

    def rejects(self, code, answer):
        status, result = answer
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        self.assertNotIn('alice', json.dumps(result))

    def test_a_baked_file_can_be_added_to_the_run(self):
        before = (self.run_dir / 'rig.json').read_bytes()
        status, result = self.bake('--fps', '24', '--id', 'flinch')
        self.assertEqual((status, result['ok'], result['clip'], result['frames']), (0, True, 'flinch', 25), result)
        self.assertGreater(result['max_deviation_rad'], .01)
        self.assertEqual((self.run_dir / 'rig.json').read_bytes(), before)
        copy = self.root / 'copy'
        fixture(self.root, name='copy')
        baked = json.loads(self.output.read_text(encoding='utf-8'))
        baked['rig_id'] = 'copy'
        mutate(copy, 'animate', dict(clip=baked))
        self.assertEqual(load_rig(copy).clips['flinch']['tracks'], baked['tracks'])
        # The file is never replaced.
        written = self.output.read_bytes()
        self.rejects('RAGDOLL_DESTINATION', self.bake())
        self.assertEqual(self.output.read_bytes(), written)

    def test_validate_needs_no_rig(self):
        for path, bones in ((self.file, 2), (EXAMPLE, 12)):
            status, result = self.cli('validate', '--file', path)
            self.assertEqual((status, result['bones'], result['impulses'], result['rig_checked']), (0, bones, 1, False))

    def test_bad_input_gives_one_error_without_paths(self):
        text = json.dumps(config())
        for bad, code in ((text.replace('0.04', 'NaN'), 'RIG_NONFINITE'), ('{', 'RIG_JSON'),
                          ('[' * 100_000, 'RIG_JSON'), ('{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'),
                          ('[]', 'RAGDOLL_KIND'), (text.replace('"alpha"', '"alice"'), 'RAGDOLL_SCHEMA')):
            self.write(bad)
            self.rejects(code, self.cli('validate', '--file', self.file))
            self.rejects(code, self.bake())
        self.file.write_bytes(b' ' * (MAX_JSON_BYTES + 1))
        self.rejects('RIG_LIMIT_JSON', self.bake())
        for path in (self.root, self.root / 'alice.json', self.root / 'pet/rig.json/alice', self.root / ('alice' * 99),
                     'alice\0'):
            self.rejects('RAGDOLL_IO', self.cli('validate', '--file', path))
        self.write(config(['b1']))
        self.rejects('RAGDOLL_CLIP', self.bake(clip='alice'))
        self.rejects('RAGDOLL_ID', self.bake('--id', '/alice'))
        self.rejects('RAGDOLL_PYBULLET', self.bake('--solver', 'pybullet', '--python', self.root / 'alice'))
        for destination in (self.run_dir / 'rig.json/alice.json', self.root / ('alice' * 99), 'alice\0'):
            self.rejects('RAGDOLL_IO', self.bake(destination=destination))
        self.assertFalse(self.output.exists())

    def test_unusable_runs_are_ordinary_errors(self):
        self.rejects('RIG_MISSING_ASSET', self.bake(run=self.root / 'alice'))
        broken = self.root / 'alice-broken'
        broken.mkdir()
        for content in (b'{"alice": 1}', b'\xff', b'[]'):
            (broken / 'rig.json').write_bytes(content)
            status, result = self.bake(run=broken)
            self.rejects(result['error']['code'], (status, result))

    def test_missing_packages_are_ordinary_errors(self):
        # A new process, because imports and schemas are cached.
        code = ('import sys\nfor name in sys.argv[2].split(","): sys.modules[name] = None\n'
                'sys.path.insert(0, sys.argv[1])\nimport physics_active_ragdoll\n'
                'raise SystemExit(physics_active_ragdoll.main(sys.argv[3:]))')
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
                    self.assertEqual(json.loads(run.stderr)['error']['code'], 'RAGDOLL_DEPENDENCY')
            self.output.unlink(missing_ok=True)

    def test_capabilities_name_what_is_missing(self):
        status, value = self.cli('capabilities')
        self.assertEqual((status, value['contracts'], value['limits']), (0, [KIND], LIMITS))
        self.assertIn('falling-or-balancing-body', value['not_implemented'])


if __name__ == '__main__':
    unittest.main()
