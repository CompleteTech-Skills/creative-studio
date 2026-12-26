"""Motion matching: selection, C1 transitions, root travel, determinism and hostile input."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from animation3d_motion_match import (DEFAULT_WEIGHTS, GROUPS, MAX_BLEND_S, MIN_BLEND_S, _Motion, _exp, _log, _multiply,
                                      _rate_from_angular, _transition, find_match, index_motions, steady_trajectory, transition_clip)
import animation3d_motion_match as module
from rig_animation import clip_from_poses, evaluate_animation, evaluate_track, validate_animation
from rig_errors import RigError
from rig_math import axis_angle, qangle, qinverse, qmul
from rig_models import load_rig
from rig_skeleton import evaluate_fk, neutral_pose, skeleton_from_heads
from rig_test_helpers import fixture

FPS = 24
SPEED = 1.2
STRIDE = lambda t: .5


def biped():
    specs = [dict(id='root', role='root', parent=None, head=[0, 0, 0], tail=[0, .2, 0]),
             dict(id='hips', role='pelvis', parent='root', head=[0, .9, 0], tail=[0, 1.2, 0])]
    for side, x in (('left', -.12), ('right', .12)):
        specs += [dict(id='thigh-'+side, role='thigh.'+side, parent='hips', head=[x, .9, 0], tail=[x, .5, .02]),
                  dict(id='shin-'+side, role='shin.'+side, parent='thigh-'+side, head=[x, .5, .02], tail=[x, .08, 0]),
                  dict(id='foot-'+side, role='foot.'+side, parent='shin-'+side, head=[x, .08, 0], tail=[x, .02, .15])]
    return skeleton_from_heads(specs)


def motion_clip(rig, name, duration, *, place=lambda t: (0, 0), yaw=lambda t: 0, swing=lambda t: 0, rate=1., phase=0., loop=False, events=None):
    """A character that swings its legs while its root follows place(t) = (x, z) and yaw(t)."""
    rest = {bone['id']: bone['rest'] for bone in rig.skeleton['bones']}
    times = [k/FPS for k in range(round(duration*FPS)+1)]
    poses = []
    for t in times:
        pose, wave = neutral_pose(rig.skeleton), swing(t)*math.sin(math.tau*rate*t+phase)
        turn = axis_angle([0, 1, 0], yaw(t))
        x, z = place(t)
        pose['bones']['root'] = dict(translation=[x, 0, z], rotation=qmul(turn, rest['root']['rotation']).tolist())
        for side, sign in (('left', 1), ('right', -1)):
            pose['bones']['thigh-'+side] = dict(rotation=qmul(rest['thigh-'+side]['rotation'], axis_angle([1, 0, 0], sign*wave)).tolist())
            knee = .6*swing(t)*(1-math.cos(math.tau*rate*t+phase+sign))
            pose['bones']['shin-'+side] = dict(rotation=qmul(rest['shin-'+side]['rotation'], axis_angle([1, 0, 0], knee)).tolist())
        poses.append(pose)
    rig.clips[name] = clip_from_poses(rig, name, times, poses, fps=FPS, loop=loop, events=events)
    return rig.clips[name]


def arc(speed, turn):
    return dict(place=lambda t: (speed*(1-math.cos(turn*t))/turn, speed*math.sin(turn*t)/turn), yaw=lambda t: turn*t)


def moved(points, ground):
    """Independent form of a turn about +Y and a floor translation."""
    c, s = math.cos(ground[2]), math.sin(ground[2])
    return points @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T+[ground[0], 0, ground[1]]


def joints(rig, pose):
    world = evaluate_fk(rig.skeleton, pose)
    return np.array([world[bone['id']][:3, 3] for bone in rig.skeleton['bones']])


def played(rig, clip, time):
    return joints(rig, evaluate_animation(rig, clip, time, _validated=True)['pose'])


def quaternions(poses):
    return np.array([[bone['rotation'] for bone in pose['bones'].values()] for pose in poses])


class MotionCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.rig = rig = fixture(cls.temp.name, animated=False)
        rig.manifest['skeleton'], rig.manifest['controllers']['ik'] = biped(), []
        motion_clip(rig, 'idle', 1, loop=True)
        motion_clip(rig, 'walk', 1, place=lambda t: (0, SPEED*t), swing=STRIDE, loop=True,
                    events=[dict(schema_version=1, time=.25, type='foot_contact', target='foot-left')])
        motion_clip(rig, 'turn-left', 1.5, **arc(SPEED, 1.5), swing=STRIDE)
        motion_clip(rig, 'turn-right', 1.5, **arc(SPEED, -1.5), swing=STRIDE)
        # Slows evenly to a halt after one second, then stands.
        motion_clip(rig, 'stop', 2, place=lambda t: (0, SPEED*(min(t, 1)-min(t, 1)**2/2)), swing=lambda t: .5*max(0, 1-t))
        cls.names = ['idle', 'walk', 'turn-left', 'turn-right', 'stop']
        cls.database = index_motions(rig, cls.names)

    def refused(self, code, call, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            call(*args, **kwargs)
        if code:
            self.assertEqual(caught.exception.report['code'], code)
        return caught.exception.report


class SelectionTests(MotionCase):
    def test_forward_trajectory_prefers_walk_over_idle(self):
        database = index_motions(self.rig, ['idle', 'walk'])
        for source, time in (('idle', 0), ('idle', .4), ('walk', .3)):
            match = find_match(database, source, time, steady_trajectory(SPEED))
            self.assertEqual(match['clip_id'], 'walk')
            self.assertLess(match['clip_costs']['walk'], match['clip_costs']['idle'])
            self.assertEqual(match['cost'], match['clip_costs']['walk'])
        self.assertEqual(find_match(database, 'idle', .4, steady_trajectory(0))['clip_id'], 'idle')

    def test_shipped_humanoid_walks_when_asked(self):
        rig = load_rig(ROOT/'examples/rig-3d/humanoid')
        database = index_motions(rig, ['neutral', 'walk'])
        self.assertEqual(database.pelvis, 'pelvis')
        self.assertEqual(set(database.feet), {'foot.left', 'foot.right'})
        match = find_match(database, 'neutral', .5, steady_trajectory(.16))
        self.assertEqual(match['clip_id'], 'walk')
        self.assertLess(match['clip_costs']['walk'], match['clip_costs']['neutral'])
        clip = transition_clip(database, 'neutral', .5, match, 'start-walking')
        target = evaluate_animation(rig, 'neutral', .5)['pose']
        np.testing.assert_allclose(played(rig, clip, 0), joints(rig, target), atol=1e-6)

    def test_choice_changes_between_the_two_speeds(self):
        database = index_motions(self.rig, ['idle', 'walk'])
        for source in ('idle', 'walk'):
            names = [find_match(database, source, .3, steady_trajectory(SPEED*k/20))['clip_id'] for k in range(21)]
            self.assertEqual(names, sorted(names))                      # one change, from idle to walk
            self.assertIn(names.count('idle'), range(6, 15))

    def test_each_wish_finds_its_clip(self):
        for turn, name in ((1.5, 'turn-left'), (-1.5, 'turn-right'), (0, 'walk')):
            self.assertEqual(find_match(self.database, 'walk', .5, steady_trajectory(SPEED, turn))['clip_id'], name)
        slowing = [dict(position_m=[0, SPEED*(.5*h-h*h/2)], facing_rad=0) for h in (.2, .4)]
        match = find_match(self.database, 'stop', .5, slowing)
        self.assertEqual((match['clip_id'], match['frame_index']), ('stop', 12))

    def test_same_moment_matches_itself_at_no_cost(self):
        # Halfway through the walk, asking to go on exactly as the clip does.
        match = find_match(self.database, 'walk', 10/FPS, steady_trajectory(SPEED))
        self.assertEqual((match['clip_id'], match['frame_index']), ('walk', 10))
        self.assertLess(match['cost'], 1e-12)
        self.assertEqual(match['blend_duration_s'], MIN_BLEND_S)

    def test_position_and_heading_in_the_world_do_not_matter(self):
        away = motion_clip(self.rig, 'walk-elsewhere', 1, place=lambda t: (40+SPEED*t, -7), yaw=lambda t: math.pi/2, swing=STRIDE)
        self.addCleanup(self.rig.clips.pop, 'walk-elsewhere')
        here = find_match(self.database, 'walk', .3, steady_trajectory(SPEED, .5))
        there = find_match(self.database, away, .3, steady_trajectory(SPEED, .5))
        self.assertEqual((here['clip_id'], here['frame_index']), (there['clip_id'], there['frame_index']))
        self.assertAlmostEqual(here['cost'], there['cost'], places=6)

    def test_features_against_a_plain_calculation(self):
        rig, name, frame = self.rig, 'turn-left', 9
        row = self.database.entries.index((name, frame))
        clip, t, h = rig.clips[name], frame/FPS, 1/FPS

        def local(time):
            points = played(rig, clip, time)
            return points
        yaw = 1.5*t
        back = np.array([[math.cos(yaw), 0, -math.sin(yaw)], [0, 1, 0], [math.sin(yaw), 0, math.cos(yaw)]])
        before, now, after = local(t-h), local(t), local(t+h)
        np.testing.assert_allclose(self.database._values['pelvis_velocity'][row], back @ (after[1]-before[1])/(2*h), atol=1e-6)
        feet = [4, 7]
        np.testing.assert_allclose(self.database._values['foot_position'][row], np.concatenate([back @ (now[i]-now[1]) for i in feet]), atol=1e-6)
        wanted = [value for k in (.2, .4) for value in (back @ (local(t+k)[0]-now[0]))[::2]]
        np.testing.assert_allclose(self.database._values['trajectory_position'][row], wanted, atol=1e-6)
        np.testing.assert_allclose(self.database._values['trajectory_facing'][row],
                                   [math.sin(.3), math.cos(.3), math.sin(.6), math.cos(.6)], atol=1e-6)

    def test_crouch_is_not_mistaken_for_standing(self):
        rest = neutral_pose(self.rig.skeleton)
        low = deepcopy(rest)
        low['bones']['root'] = dict(translation=[0, -.3, 0])
        for name in ('foot-left', 'foot-right'):
            bone = next(b for b in self.rig.skeleton['bones'] if b['id'] == name)
            low['bones'][name] = dict(translation=(np.array(bone['rest']['translation'])*.4).tolist())
        self.rig.clips['a-crouch'] = clip_from_poses(self.rig, 'a-crouch', [0, 1], [low, low], fps=FPS, loop=True)
        self.addCleanup(self.rig.clips.pop, 'a-crouch')
        database = index_motions(self.rig, ['a-crouch', 'idle'])
        match = find_match(database, 'walk', 0, steady_trajectory(0))
        self.assertEqual(match['clip_id'], 'idle')

    def test_equal_costs_keep_the_source_then_the_first_id(self):
        self.rig.clips['another-idle'] = dict(deepcopy(self.rig.clips['idle']), id='another-idle')
        self.addCleanup(self.rig.clips.pop, 'another-idle')
        database = index_motions(self.rig, ['idle', 'another-idle'])
        self.assertEqual(find_match(database, 'idle', .5, steady_trajectory(0))['clip_id'], 'idle')
        match = find_match(database, 'walk', 0, steady_trajectory(0))
        self.assertEqual((match['clip_id'], match['frame_index']), ('another-idle', 0))

    def test_weights_change_the_choice(self):
        wish = steady_trajectory(SPEED)
        only_pose = {name: 0 for name in GROUPS if name.startswith('trajectory')}
        self.assertEqual(find_match(self.database, 'idle', 0, wish)['clip_id'], 'walk')
        self.assertEqual(find_match(self.database, 'idle', 0, wish, weights=only_pose)['clip_id'], 'idle')
        self.assertEqual(find_match(self.database, 'idle', 0, wish, weights=dict(DEFAULT_WEIGHTS)), find_match(self.database, 'idle', 0, wish))

    def test_entry_frames_leave_time_to_play(self):
        frames = {name: [frame for owner, frame in self.database.entries if owner == name] for name in self.names}
        self.assertEqual(frames['walk'], list(range(24)))       # frame 24 is frame 0 of the next round
        self.assertEqual(frames['turn-left'][-1], math.floor((1.5-.4)*FPS+1e-9))

    def test_repeat_runs_and_clip_order_give_the_same_result(self):
        script = '''
import json, sys, tempfile
sys.path[:0] = sys.argv[1:3]
import test_rig_motion_matching as t
t.MotionCase.setUpClass()
db = t.index_motions(t.MotionCase.rig, list(reversed(t.MotionCase.names)))
match = t.find_match(db, 'idle', .3, t.steady_trajectory(t.SPEED, .2))
clip = t.transition_clip(db, 'idle', .3, match, 'x', lead_s=.2, duration_s=1)
clip['provenance'] = None           # it holds the time of day
print(json.dumps([match, clip], sort_keys=True))
t.MotionCase.doClassCleanups()
'''
        runs = [subprocess.run([sys.executable, '-B', '-c', script, str(ROOT/'tests'), str(ROOT/'scripts')], capture_output=True, text=True,
                               timeout=120, env=dict(os.environ, PYTHONHASHSEED=seed)) for seed in ('1', '2')]
        for run in runs:
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        self.assertEqual(runs[0].stdout, runs[1].stdout)
        match = find_match(self.database, 'idle', .3, steady_trajectory(SPEED, .2))
        self.assertEqual(json.loads(runs[0].stdout)[0], match)

    def test_steady_trajectory_is_the_walked_arc(self):
        for turn in (0, 1e-9, .7, -2):
            for time, target in zip((.2, .4), steady_trajectory(2, turn)):
                spots = np.linspace(0, time, 20001)
                heading = turn*(spots[1:]+spots[:-1])/2
                expected = [2*np.sin(heading).sum()*time/20000, 2*np.cos(heading).sum()*time/20000]
                np.testing.assert_allclose(target['position_m'], expected, atol=1e-8)
                self.assertAlmostEqual(target['facing_rad'], turn*time)


class TransitionTests(MotionCase):
    CASES = (('walk', .3, 'idle', 0), ('idle', .5, 'walk', 6), ('walk', .77, 'turn-left', 5), ('turn-right', .9, 'walk', 17),
             ('turn-left', 1.5, 'stop', 3), ('walk', 0, 'turn-right', 0), ('walk', 1, 'idle', 0))

    def motions(self, source, target):
        return self.database.motion(source), self.database.motion(target)

    def test_velocity_is_continuous_across_the_switch(self):
        for source, leave, target, frame in self.CASES:
            with self.subTest(source=source, leave=leave, target=target):
                a, b = self.motions(source, target)
                steps, h = [], 1e-4
                previous = joints(self.rig, a.pose(*self.channels(a.sample(leave-h))))
                poses = _transition(a, leave, b, frame/FPS, .3, [0, h, 2*h])
                points = [previous]+[joints(self.rig, pose) for pose in poses]
                steps = [(q-p)/h for p, q in zip(points, points[1:])]
                # The very same pose, and no jump in the velocity of any joint.
                np.testing.assert_allclose(points[1], joints(self.rig, a.pose(*self.channels(a.sample(leave)))), atol=1e-9)
                self.assertLess(np.abs(steps[1]-steps[0]).max(), .02)
                # The change is one of an ordinary finite acceleration: it shrinks with the step.
                self.assertLess(np.abs(steps[2]-steps[1]).max(), .02)
        # A plain cut on the same data does jump.
        a, b = self.motions('walk', 'idle')
        cut = (a.sample(.3).ground[0]-a.sample(.3-1e-4).ground[0])/1e-4
        self.assertGreater(abs(cut), 1)

    @staticmethod
    def channels(sample):
        return sample.ground, sample.v, sample.q

    def test_velocity_is_continuous_for_large_turns_about_different_axes(self):
        rig = self.rig
        for name, axis, start, rate in (('flail', [1, 2, .5], 1.8, 5), ('reel', [-1, .3, 2], -1, -6)):
            times, poses = [k/60 for k in range(61)], []
            for t in times:
                pose = neutral_pose(rig.skeleton)
                pose['bones'] = {bone: dict(rotation=axis_angle(axis, start+rate*t).tolist()) for bone in ('hips', 'shin-left', 'foot-right')}
                poses.append(pose)
            rig.clips[name] = clip_from_poses(rig, name, times, poses, fps=60)
            self.addCleanup(rig.clips.pop, name)
        a, b = _Motion(rig, rig.clips['flail']), _Motion(rig, rig.clips['reel'])
        h = 1e-5
        for leave in (0, .505):                                         # the first key has nothing before it
            poses = _transition(a, leave, b, .2+h, .4, [0, h])
            side = 1 if leave == 0 else -1
            other = joints(rig, a.pose(*self.channels(a.sample(leave+side*h))))
            here = joints(rig, a.pose(*self.channels(a.sample(leave))))
            np.testing.assert_allclose(joints(rig, poses[0]), here, atol=1e-9)
            np.testing.assert_allclose((joints(rig, poses[1])-here)/h, side*(other-here)/h, atol=5e-3)

    def test_saved_clip_has_no_larger_step_at_the_switch(self):
        clip = transition_clip(self.database, 'walk', .5, dict(clip_id='idle', frame_index=0, blend_duration_s=.4), 'halt', lead_s=.5, duration_s=1, fps=60)
        validate_animation(self.rig, clip)
        times = [k/60 for k in range(round(clip['duration']*60)+1)]
        track = next(t for t in clip['tracks'] if t['target'] == 'root' and t['path'] == 'translation')
        speed = np.diff([evaluate_track(track, t)[2] for t in times])*60
        self.assertAlmostEqual(speed[29], SPEED, places=6)
        self.assertLess(abs(speed[30]-speed[29]), .02*SPEED)        # a cut would lose all of it here
        self.assertLess(np.abs(np.diff(speed)).max(), .1*SPEED)
        self.assertTrue(np.all(np.diff(speed) < 1e-6))              # slows without speeding up or backing off
        self.assertAlmostEqual(speed[-1], 0)

    def test_after_the_blend_the_target_plays_unchanged(self):
        for source, leave, target, frame in self.CASES:
            with self.subTest(source=source, target=target):
                a, b = self.motions(source, target)
                enter, times = frame/FPS, [k/60 for k in range(43)]
                poses = _transition(a, leave, b, enter, .3, times)
                # One rigid move on the floor maps the target clip onto the output from there on.
                first = b.sample(enter+times[20])
                out = joints(self.rig, poses[20])
                raw = joints(self.rig, b.pose(*self.channels(first)))
                yaw = 2*math.atan2(*(np.array(qmul(poses[20]['bones']['root']['rotation'],
                                                   qinverse(b.pose(*self.channels(first))['bones']['root']['rotation'])))[[1, 3]]))
                turned = moved(raw, (0, 0, yaw))
                ground = (*(out[0]-turned[0])[::2], yaw)
                for k in range(20, 43):
                    want = moved(joints(self.rig, b.pose(*self.channels(b.sample(enter+times[k])))), ground)
                    np.testing.assert_allclose(joints(self.rig, poses[k]), want, atol=1e-9)

    def test_walk_start_never_outruns_the_walk(self):
        clip = transition_clip(self.database, 'idle', 0, dict(clip_id='walk', frame_index=0, blend_duration_s=.4), 'go', fps=60)
        track = next(t for t in clip['tracks'] if t['target'] == 'root' and t['path'] == 'translation')
        speed = np.diff([v[2] for v in track['values']])/np.diff(track['times'])
        self.assertLessEqual(speed.max(), SPEED+1e-6)
        self.assertGreaterEqual(speed.min(), -1e-9)
        self.assertLess(speed[0], .05*SPEED)

    def test_character_carries_on_from_where_it_stands(self):
        rig = self.rig
        source = motion_clip(rig, 'east', 1, place=lambda t: (5+SPEED*t, 3), yaw=lambda t: math.pi/2, swing=STRIDE)
        self.addCleanup(rig.clips.pop, 'east')
        match = find_match(self.database, source, .5, steady_trajectory(SPEED))
        clip = transition_clip(self.database, 'east', .5, match, 'go-on', lead_s=.25, duration_s=2.5)
        self.assertAlmostEqual(clip['duration'], 2.75)
        start, end = played(rig, clip, 0)[0], played(rig, clip, clip['duration'])[0]
        np.testing.assert_allclose(start, [5+.25*SPEED, 0, 3], atol=1e-6)
        np.testing.assert_allclose(end, [5+3*SPEED, 0, 3], atol=1e-6)   # across two loops of the walk

    def test_turning_loop_keeps_turning(self):
        motion_clip(self.rig, 'circle', 1, **arc(1, math.pi/2), loop=True)
        self.addCleanup(self.rig.clips.pop, 'circle')
        motion = _Motion(self.rig, self.rig.clips['circle'])
        for time in (2.5, 7, -.25, 400.5):
            want = arc(1, math.pi/2)
            x, z = want['place'](time)
            ground = motion.sample(time).ground
            self.assertAlmostEqual(ground[0].imag, x, delta=2e-3)       # chords between keys
            self.assertAlmostEqual(ground[0].real, z, delta=2e-3)
            self.assertAlmostEqual(math.remainder(ground[1]-want['yaw'](time), math.tau), 0, places=6)

    def test_loop_keeps_climbing_like_the_native_player(self):
        low, high = neutral_pose(self.rig.skeleton), neutral_pose(self.rig.skeleton)
        high['bones']['root'] = dict(translation=[0, .2, 1])
        clip = clip_from_poses(self.rig, 'stairs', [0, 1], [low, high], fps=FPS, loop=True)
        sample = _Motion(self.rig, clip).sample(3.25)
        want = evaluate_animation(self.rig, clip, 3.25, loop=True)['pose']['bones']['root']['translation']
        np.testing.assert_allclose([sample.ground[0].imag, sample.v[1], sample.ground[0].real], want, atol=1e-9)

    def test_scale_height_and_morphs_blend_too(self):
        rig, poses = self.rig, []
        for k in (0, 1):
            pose = neutral_pose(rig.skeleton)
            pose['bones']['hips'] = dict(scale=[1+k, 1, 1])
            pose['bones']['root'] = dict(translation=[0, .5*k, 0])
            pose['morphs'] = {'strip': {'blink': float(k)}}
            poses.append(pose)
        rig.clips['grow'] = clip_from_poses(rig, 'grow', [0, 1], poses, fps=FPS)
        self.addCleanup(rig.clips.pop, 'grow')
        clip = transition_clip(self.database, 'grow', .5, dict(clip_id='idle', frame_index=0, blend_duration_s=.4), 'back', lead_s=.1, fps=60)
        by = {(t['target'], t['path']): t for t in clip['tracks']}
        for key, start, rate, end in ((('hips', 'scale'), 1.5, 1, 1), (('root', 'translation'), .25, .5, 0), (('strip', 'weights'), .5, 1, 0)):
            column = 1 if key[1] == 'translation' else 0
            track = by[key]
            values, times = np.array(track['values'])[:, column], np.array(track['times'])
            at = times.tolist().index(.1)
            rates = np.diff(values)/np.diff(times)
            self.assertAlmostEqual(values[at], start, places=6)
            self.assertAlmostEqual(rates[at-1], rate, places=6)
            self.assertGreater(rates[at], .5*rate)                      # still moving on just after the switch
            self.assertAlmostEqual(values[-1], end, places=9)

    def test_a_jump_at_the_switch_is_not_read_as_speed(self):
        rest, bent = neutral_pose(self.rig.skeleton), neutral_pose(self.rig.skeleton)
        bent['bones']['shin-left'] = dict(rotation=axis_angle([1, 0, 0], 1.).tolist())
        clip = clip_from_poses(self.rig, 'snap', [0, .5, 1], [rest, bent, bent], fps=FPS)
        for track in clip['tracks']:
            track['interpolation'] = 'STEP'
        motion = _Motion(self.rig, clip)
        self.assertEqual(np.abs(motion.velocity(.5, -1)[2]).max(), 0)
        out = transition_clip(self.database, clip, .5, dict(clip_id='idle', frame_index=0, blend_duration_s=.4), 'settle', fps=60)
        shin = next(t for t in out['tracks'] if t['target'] == 'shin-left')
        idle = next(b for b in self.rig.skeleton['bones'] if b['id'] == 'shin-left')['rest']['rotation']
        angles = [qangle(value, idle) for value in shin['values']]
        self.assertTrue(np.all(np.diff(angles) <= 1e-7))                # straight back, no throw

    def test_events_follow_their_motion(self):
        match = dict(clip_id='walk', frame_index=12, blend_duration_s=.2)
        clip = transition_clip(self.database, 'walk', .5, match, 'steps', lead_s=.5, duration_s=2)
        # Source plays [0, .5) and the target from .5 on; each round has one event at .25.
        np.testing.assert_allclose([event['time'] for event in clip['events']], [.25, 1.25, 2.25], atol=1e-9)
        self.assertEqual(clip['contacts'], [])

    def test_inputs_are_left_alone_and_the_copy_is_used(self):
        saved = deepcopy(self.rig.clips)
        database = index_motions(self.rig, ['idle', 'walk'])
        match = find_match(database, 'idle', .5, steady_trajectory(SPEED))
        kept = deepcopy(match)
        first = transition_clip(database, 'idle', .5, match, 'x')
        self.assertEqual((self.rig.clips, match), (saved, kept))
        self.addCleanup(self.rig.clips.update, walk=saved['walk'])
        motion_clip(self.rig, 'walk', 1, place=lambda t: (0, -t), loop=True)
        again = transition_clip(database, 'idle', .5, match, 'x')
        self.assertEqual(first['tracks'], again['tracks'])
        # A saved transition is an ordinary clip: chain the next one onto it.
        chained = transition_clip(database, first, first['duration'], dict(clip_id='idle', frame_index=0, blend_duration_s=.2), 'y', lead_s=first['duration'])
        validate_animation(self.rig, chained)

    def test_rotation_vector_rates(self):
        random = np.random.default_rng(789)
        for size in (0, 1e-9, 1e-4, .5, 2, 3.1):
            axis = random.normal(size=(1, 3))
            x, omega, h = size*axis/np.linalg.norm(axis), random.normal(size=(1, 3)), 1e-6
            np.testing.assert_allclose(_log(_exp(x)), x, atol=1e-12)
            ahead, behind = (_log(_multiply(_exp(sign*h*omega), _exp(x))) for sign in (1, -1))
            np.testing.assert_allclose(_rate_from_angular(x, omega), (ahead-behind)/(2*h), atol=1e-6)


class HostileInputTests(MotionCase):
    GOOD = dict(clip_id='walk', frame_index=3, blend_duration_s=.2)

    def test_clip_lists(self):
        for value in (None, 'walk', [], ['walk', 'walk'], [1], [['walk']], ['walk']*65):
            self.refused('MOTION_INPUT', index_motions, self.rig, value)
        self.refused('MOTION_CLIP', index_motions, self.rig, ['walk', 'gone'])
        for options in (dict(feet=[]), dict(feet='foot-left'), dict(feet=['foot-left']*2), dict(feet=['gone']), dict(feet=[{}]), dict(pelvis='gone'), dict(pelvis=[])):
            self.refused('MOTION_INPUT', index_motions, self.rig, ['walk'], **options)

    def test_unusable_clips(self):
        rig = self.rig
        idle = rig.clips['idle']
        changes = {'MOTION_IN_PLACE': dict(root_motion='in-place'), 'RIG_CLIP_COMPATIBILITY': dict(rig_id='other'),
                   'RIG_CLIP_VERSION': dict(skeleton_version='9.9.9'), 'RIG_SCHEMA': dict(duration=float('1e9'))}
        self.addCleanup(rig.clips.pop, 'bad')
        for code, change in changes.items():
            rig.clips['bad'] = dict(deepcopy(idle), id='bad', **change)
            self.refused(code, index_motions, rig, ['idle', 'bad'])
        rest = neutral_pose(rig.skeleton)
        for end, loop in ((.3, False), (1/FPS, True), (1e-9, True)):
            rig.clips['bad'] = clip_from_poses(rig, 'bad', [0, end], [rest, rest], fps=FPS, loop=loop)
            self.refused('MOTION_TOO_SHORT', index_motions, rig, ['bad'])

    def test_frame_budget(self):
        saved = module.MAX_FRAMES
        self.addCleanup(setattr, module, 'MAX_FRAMES', saved)
        module.MAX_FRAMES = 47
        self.refused('MOTION_LIMIT', index_motions, self.rig, ['idle', 'walk'])
        module.MAX_FRAMES = 48
        self.assertEqual(len(index_motions(self.rig, ['idle', 'walk']).entries), 48)

    def test_rig_without_feet(self):
        saved = deepcopy(self.rig.manifest['skeleton'])
        self.addCleanup(self.rig.manifest.__setitem__, 'skeleton', saved)
        changed = deepcopy(saved)
        for bone in changed['bones']:
            bone['role'] = 'part.'+bone['id']
        self.rig.manifest['skeleton'] = changed
        self.refused('MOTION_FEET', index_motions, self.rig, ['walk'])
        database = index_motions(self.rig, ['walk'], feet=['foot-left', 'foot-right'])
        self.assertEqual(database.pelvis, 'root')

    def test_queries(self):
        wish = steady_trajectory(1)
        for time in (-.1, 1.1, math.nan, math.inf, True, '0', None, 10**400):
            self.refused('MOTION_INPUT', find_match, self.database, 'walk', time, wish)
        for source, code in ((None, 'MOTION_INPUT'), (3, 'MOTION_INPUT'), ('gone', 'MOTION_CLIP'), ('x'*10**6, 'MOTION_CLIP'), ({}, 'RIG_SCHEMA')):
            self.refused(code, find_match, self.database, source, 0, wish)
        target = wish[0]
        for bad in (None, [], wish[:1], wish+wish, [target, None], [target, {}], [target, dict(target, extra=1)], 'ab',
                    [target, dict(target, position_m=[1])], [target, dict(target, position_m=[math.nan, 0])], [target, dict(target, position_m='ab')],
                    [target, dict(target, position_m=[1e300, 0])], [target, dict(target, facing_rad=math.inf)], [target, dict(target, facing_rad=False)]):
            self.refused('MOTION_INPUT', find_match, self.database, 'walk', 0, bad)
        for bad in ([], {'speed': 1}, {'foot_position': -1}, {'foot_position': math.nan}, {'foot_position': '1'}, {1: 1}, dict.fromkeys(GROUPS, 0)):
            self.refused('MOTION_INPUT', find_match, self.database, 'walk', 0, wish, weights=bad)
        self.refused('MOTION_INPUT', find_match, {}, 'walk', 0, wish)
        for bad in ((math.nan,), ('1',), (1, math.inf), (True,), (1e9,)):
            self.refused('MOTION_INPUT', steady_trajectory, *bad)
        match = find_match(self.database, 'walk', 0, [dict(position_m=[1e4, -1e4], facing_rad=1e4)]*2)
        self.assertTrue(math.isfinite(match['cost']))
        self.assertLessEqual(match['blend_duration_s'], MAX_BLEND_S)

    def test_transitions(self):
        good = self.GOOD
        for match, code in ((None, 'MOTION_INPUT'), ([], 'MOTION_INPUT'), ({}, 'MOTION_INPUT'),
                            (dict(good, clip_id='gone'), 'MOTION_MATCH'), (dict(good, clip_id=['walk']), 'MOTION_MATCH'),
                            (dict(good, frame_index=-1), 'MOTION_MATCH'), (dict(good, frame_index=24), 'MOTION_MATCH'),
                            (dict(good, frame_index=True), 'MOTION_MATCH'), (dict(good, frame_index=3.), 'MOTION_MATCH'),
                            (dict(good, blend_duration_s=0), 'MOTION_INPUT'), (dict(good, blend_duration_s=math.nan), 'MOTION_INPUT'),
                            (dict(good, blend_duration_s='1'), 'MOTION_INPUT'), (dict(good, blend_duration_s=5), 'MOTION_INPUT')):
            self.refused(code, transition_clip, self.database, 'idle', .5, match, 'x')
        for options in (dict(lead_s=.6), dict(lead_s=-1), dict(lead_s=math.nan), dict(duration_s=.1), dict(duration_s=1e9), dict(duration_s=math.nan),
                        dict(fps=0), dict(fps=61), dict(fps=24.), dict(fps=True)):
            self.refused('MOTION_INPUT', transition_clip, self.database, 'idle', .5, good, 'x', **options)
        self.refused('MOTION_LIMIT', transition_clip, self.database, 'idle', .5, good, 'x', lead_s=.5, duration_s=120)
        self.refused('MOTION_TOO_SHORT', transition_clip, self.database, 'idle', .5, dict(good, clip_id='stop', frame_index=38), 'x', duration_s=.5)
        self.refused('RIG_SCHEMA', transition_clip, self.database, 'idle', .5, good, '../x')

    def test_too_many_repeated_events(self):
        event = dict(schema_version=1, time=.1, type='marker', target='root')
        self.rig.clips['noisy'] = dict(deepcopy(self.rig.clips['idle']), id='noisy', events=[event]*2000)
        self.addCleanup(self.rig.clips.pop, 'noisy')
        database = index_motions(self.rig, ['noisy'])
        self.refused('MOTION_LIMIT', transition_clip, database, 'idle', 0, dict(clip_id='noisy', frame_index=0, blend_duration_s=.2), 'x', duration_s=30, fps=1)


if __name__ == '__main__':
    unittest.main()
