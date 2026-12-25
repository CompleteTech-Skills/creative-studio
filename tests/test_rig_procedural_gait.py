"""Procedural gaits measured on real skinned feet, not with the generator's own numbers."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import rig_procedural_gait as gaits
from rig_animation import bake_clip, evaluate_animation, validate_animation
from rig_contracts import validate_contract
from rig_demo import create_demo
from rig_errors import RigError, read_json
from rig_ik import solve_ik
from rig_math import decompose, qangle
from rig_models import load_rig
from rig_procedural_gait import generate_gait
from rig_skeleton import evaluate_fk, neutral_pose
from rig_skinning import evaluate_deformation
from rig_validation import validate_rig
from scene3d_terrain import Heightfield

STRAIGHT = [[0, 0], [0, 1]]
CURVE = [[1.6*(1-math.cos(a)), 1.6*math.sin(a)] for a in np.linspace(0, 1.1, 12)]


def slope(x, z):
    return .18*z-.1*x


def stairs(x, z):
    return .08*math.floor(z/.4)


class ProceduralGaitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.rigs = {name: create_demo(Path(cls.folder.name)/name, name, animate=False)[0]
                    for name in ('quadruped', 'winged-creature')}

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def refused(self, code, *args, **options):
        with self.assertRaises(RigError) as caught:
            generate_gait(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        return caught.exception.report

    def assert_planted(self, rig, result, ground=lambda x, z: 0., *, step=.47):
        """No foot vertex is ever below the ground, and no planted ankle moves over 2 mm."""
        clip = result['clip']
        ends = {c['id']: c['bones'][-1] for c in rig.manifest['controllers']['ik']}
        feet = [m.id for m in rig.geometry.meshes if m.region.startswith('paw') or m.id.startswith('paw')]
        self.assertEqual(len(feet), result['metrics']['legs'])
        planted = {}
        # A step that is no divisor of a frame visits every part of the gap between keys.
        for time in np.arange(0, clip['duration'], step/clip['fps']):
            pose = evaluate_animation(rig, clip, float(time), _validated=True)['pose']
            meshes, world = evaluate_deformation(rig, pose), evaluate_fk(rig.skeleton, pose)
            for foot in feet:
                lowest = min(y-ground(x, z) for x, y, z in meshes[foot]['positions'].tolist())
                self.assertGreaterEqual(lowest, 0, (foot, time))
            for contact in result['contacts']:
                if contact['start'] <= time <= contact['end']:
                    planted.setdefault(contact['id'], []).append(world[ends[contact['chain']]][:3, 3])
        for name, points in planted.items():
            self.assertLessEqual(np.ptp(points, axis=0).max(), .002, name)
        self.assertGreater(len(planted), result['metrics']['legs'])

    def test_walk_and_trot_on_both_rigs_keep_feet_planted_and_validate(self):
        for name, rig in self.rigs.items():
            clips = {}
            for gait in ('walk', 'trot'):
                with self.subTest(rig=name, gait=gait):
                    result = generate_gait(rig, gait, STRAIGHT if gait == 'walk' else CURVE, gait=gait)
                    self.assert_planted(rig, result)
                    clips[gait] = result['clip']
            animated = deepcopy(rig)
            animated.clips = clips
            report = validate_rig(animated, require_animation=True)
            self.assertTrue(report['ok'], report['checks'])

    def test_tripod_always_stands_on_three_alternating_feet(self):
        rig = self.rigs['winged-creature']
        result = generate_gait(rig, 'tripod', CURVE, gait='tripod')
        self.assert_planted(rig, result)
        left = {'leg.front.left', 'leg.rear.left', 'leg.middle.right'}
        for frame in range(round(result['clip']['duration']*24)):
            time = (frame+.5)/24
            standing = {c['chain'] for c in result['contacts'] if c['start'] <= time < c['end']}
            self.assertEqual(len(standing), 3)
            self.assertTrue(standing == left or standing.isdisjoint(left), standing)

    def test_landing_order(self):
        def beats(rig, gait):
            clip = generate_gait(rig, gait, [[0, 0], [0, .55]], gait=gait, speed_mps=.5, cycle_s=1)['clip']
            rows = {}
            for event in clip['events']:
                if event['type'] == 'foot_contact' and event['time'] < 1-1e-9:
                    rows.setdefault(round(event['time']*24), set()).add(event['target'].removeprefix('paw.'))
            return [rows[time] for time in sorted(rows)]
        dog, dragon = self.rigs['quadruped'], self.rigs['winged-creature']
        self.assertEqual(beats(dog, 'walk'), [{'rear.left'}, {'front.left'}, {'rear.right'}, {'front.right'}])
        self.assertEqual(beats(dog, 'trot'), [{'front.left', 'rear.right'}, {'front.right', 'rear.left'}])
        self.assertEqual(beats(dragon, 'walk'), [{'rear.left'}, {'middle.left'}, {'front.left'},
                                                 {'rear.right'}, {'middle.right'}, {'front.right'}])
        self.assertEqual(beats(dragon, 'tripod'), [{'front.left', 'rear.left', 'middle.right'},
                                                   {'front.right', 'rear.right', 'middle.left'}])

    def test_uneven_ground(self):
        rig = self.rigs['quadruped']
        for name, terrain, path in (('slope', slope, CURVE[:8]), ('stairs', stairs, STRAIGHT)):
            with self.subTest(name):
                result = generate_gait(rig, name, path, terrain=terrain)
                self.assert_planted(rig, result, terrain)
        # A ridge higher than the lift, between two footholds.
        generate_gait(rig, 'ridge', [[0, 0], [0, .8]], terrain=lambda x, z: .06*(.4 < z < .5), lift_m=.02)
        field = Heightfield(8, 8, 17, seed=4, elevation=.25, max_slope=15)
        result = generate_gait(rig, 'field', STRAIGHT, terrain=field)
        self.assert_planted(rig, result, lambda x, z: field.sample(x, z)['height'])
        # The body follows a slope, and stays level across it on flat ground.
        for terrain, pitch in ((lambda x, z: .2*z, math.atan(.2)), (None, 0.)):
            clip = generate_gait(rig, 'tilt', STRAIGHT, terrain=terrain)['clip']
            world = evaluate_fk(rig.skeleton, evaluate_animation(rig, clip, .5)['pose'])
            along = world['upper-leg.front.left'][:3, 3]-world['upper-leg.rear.left'][:3, 3]
            self.assertAlmostEqual(math.atan2(along[1], along[2]), pitch, delta=.02)

    def test_feet_lie_along_a_slope_and_rise_early_for_a_step(self):
        rig = self.rigs['quadruped']
        rest = evaluate_fk(rig.skeleton)
        for contact in generate_gait(rig, 'tilt', STRAIGHT, terrain=lambda x, z: .2*z)['contacts']:
            foot = decompose(rest[contact['chain'].replace('leg', 'paw')])['rotation']
            self.assertAlmostEqual(qangle(contact['orientation'], foot), math.atan(.2), places=6)
        clip = generate_gait(rig, 'curb', STRAIGHT, terrain=lambda x, z: .1*(z > .55))['clip']
        for leg in ('front.left', 'front.right', 'rear.left', 'rear.right'):
            heights = [evaluate_fk(rig.skeleton, evaluate_animation(rig, clip, time)['pose'])['paw.'+leg][1, 3]
                       for time in clip['tracks'][0]['times']]
            # It never climbs the whole step within one frame.
            self.assertLess(np.abs(np.diff(heights)).max(), .1, leg)

    def test_root_away_from_the_body_and_toes(self):
        rig = self.rigs['quadruped']
        changed = deepcopy(rig)
        bones = {b['id']: b for b in changed.skeleton['bones']}
        for key, value in (('head', [0, 0, -1]), ('tail', [0, .1, -1])):
            bones['root'][key] = value
        bones['root']['rest']['translation'][2] -= 1
        bones['pelvis']['rest']['translation'][2] += 1
        for name, rest in evaluate_fk(rig.skeleton).items():
            if name != 'root':
                np.testing.assert_allclose(evaluate_fk(changed.skeleton)[name], rest, atol=1e-12)
        near, far = (generate_gait(r, 'root', STRAIGHT, terrain=lambda x, z: .2*z)['metrics'] for r in (rig, changed))
        self.assertAlmostEqual(near['crouch_m'], far['crouch_m'], places=6)
        # Vertices bound to a toe belong to the foot.
        changed = deepcopy(rig)
        paw = next(b for b in changed.skeleton['bones'] if b['id'] == 'paw.front.left')
        changed.skeleton['bones'].append(dict(deepcopy(paw), id='toe', role='toe', parent=paw['id'], mirror=None))
        for skin in changed.weights.values():
            skin.joints = ['toe' if joint == paw['id'] else joint for joint in skin.joints]
        for before, after in zip(gaits._legs(rig, 'walk')[0], gaits._legs(changed, 'walk')[0]):
            np.testing.assert_array_equal(before.sole, after.sole)

    def test_root_follows_the_path_and_knees_keep_bending_forward(self):
        rig = self.rigs['quadruped']
        path = [[0, 0], [0, 2], [.8, 3.2]]
        result = generate_gait(rig, 'far', path, gait='trot')
        clip = result['clip']
        track = next(t for t in clip['tracks'] if t['target'] == 'root' and t['path'] == 'translation')
        walker = gaits._Path(path)
        for time, value in zip(track['times'], track['values']):
            np.testing.assert_allclose(value[::2], walker.at(walker.length*time/clip['duration']), atol=1e-9)
        # The template's knee poles are about 1 m ahead of the start; this path goes far past them.
        for time in np.linspace(0, clip['duration'], 9):
            pose = evaluate_animation(rig, clip, float(time))['pose']
            world = evaluate_fk(rig.skeleton, pose)
            ahead = world['chest'][:3, 3]-world['pelvis'][:3, 3]
            for leg in ('front.left', 'front.right', 'rear.left', 'rear.right'):
                hip, knee, ankle = (world[f'{part}.{leg}'][:3, 3] for part in ('upper-leg', 'lower-leg', 'paw'))
                self.assertGreater((knee-(hip+ankle)/2) @ ahead, 0, (leg, time))

    def test_contact_records_are_valid_and_kept_out_of_the_clip(self):
        rig = self.rigs['quadruped']
        result = generate_gait(rig, 'walk', STRAIGHT)
        self.assertEqual(result['clip']['contacts'], [])
        for contact in result['contacts']:
            validate_contract(contact, 'ContactTarget')
        # On a path shorter than the pole distance they also work as live contacts.
        clip = dict(result['clip'], contacts=result['contacts'])
        validate_animation(rig, clip)
        for contact in evaluate_animation(rig, clip, .5)['contacts']:
            self.assertTrue(contact['converged'])
        times = {(e['type'], e['target'], e['time']) for e in clip['events']}
        for contact in result['contacts']:
            foot = contact['chain'].replace('leg', 'paw')
            if contact['start'] > 0:
                self.assertIn(('foot_contact', foot, contact['start']), times)
            if contact['end'] < clip['duration']:
                self.assertIn(('foot_release', foot, contact['end']), times)

    def test_export_bake_keeps_every_key(self):
        rig = self.rigs['quadruped']
        # Mostly frame counts whose duration rounds up when multiplied by the rate again.
        for speed, fps in ((.5, 24), (.4*30/31, 30), (.4*25/28, 25), (.4*60/62, 60)):
            with self.subTest(speed=speed, fps=fps):
                clip = generate_gait(rig, 'bake', [[0, 0], [0, .4]], speed_mps=speed, fps=fps)['clip']
                baked = {(t['target'], t['path']): t for t in bake_clip(rig, clip)['tracks']}
                self.assertEqual(len(baked), len(clip['tracks']))
                for track in clip['tracks']:
                    other = baked[track['target'], track['path']]
                    self.assertEqual(other['times'], track['times'])
                    np.testing.assert_allclose(other['values'], track['values'], atol=1e-9)

    def test_loop(self):
        rig = self.rigs['quadruped']
        for terrain in (None, lambda x, z: .2*z):
            result = generate_gait(rig, 'loop', [[0, 0], [0, 1]], gait='trot', terrain=terrain, loop=True)
            clip, metrics = result['clip'], result['metrics']
            rounds = metrics['duration_s']/metrics['cycle_s']
            self.assertAlmostEqual(rounds, round(rounds), places=6)
            self.assertTrue(all(e['time'] < clip['duration'] for e in clip['events']))
            self.assertEqual(sum(e['type'] == 'foot_contact' for e in clip['events']), 4*round(rounds))
            # One round later everything is the same pose, one path further.
            early, late = (evaluate_fk(rig.skeleton, evaluate_animation(rig, clip, t, loop=True)['pose'])
                           for t in (.1, .1+clip['duration']))
            shift = [0, .2 if terrain else 0, 1]
            for bone in early:
                np.testing.assert_allclose(late[bone][:3, 3], early[bone][:3, 3]+shift, atol=1e-6)
        self.refused('GAIT_LOOP', rig, 'loop', CURVE, loop=True)
        self.refused('GAIT_LOOP', rig, 'loop', STRAIGHT, terrain=lambda x, z: .05*math.sin(2*z), loop=True)

    def test_settings_are_used(self):
        rig = self.rigs['quadruped']
        result = generate_gait(rig, 'set', STRAIGHT, speed_mps=.5, cycle_s=.75, duty=.6, lift_m=.05)
        clip, metrics = result['clip'], result['metrics']
        self.assertAlmostEqual(metrics['speed_mps'], .5)
        self.assertAlmostEqual(metrics['cycle_s'], .75)
        self.assertAlmostEqual(metrics['duty'], .6, delta=.03)
        # Half the natural speed takes shorter steps as well as slower ones.
        slow, usual = (generate_gait(rig, 'pace', [[0, 0], [0, .4]], speed_mps=v)['metrics'] for v in (.24, None))
        self.assertGreater(slow['cycle_s'], 1.2*usual['cycle_s'])
        self.assertLess(slow['cycle_s']*slow['speed_mps'], .8*usual['cycle_s']*usual['speed_mps'])
        heights = [evaluate_fk(rig.skeleton, evaluate_animation(rig, clip, k/24)['pose'])['paw.rear.left'][1, 3] for k in range(48)]
        self.assertAlmostEqual(max(heights)-min(heights), .05, delta=.004)
        first = generate_gait(rig, 'same', CURVE[:5], terrain=slope)
        again = generate_gait(rig, 'same', CURVE[:5], terrain=slope)
        self.assertEqual(json.dumps(first['clip']['tracks']), json.dumps(again['clip']['tracks']))
        self.assertEqual(first['contacts'], again['contacts'])

    def test_dense_feet_are_reduced_without_sinking(self):
        rig = self.rigs['quadruped']
        with mock.patch.object(gaits, 'MAX_SOLE_POINTS', 20):
            result = generate_gait(rig, 'dense', STRAIGHT, terrain=lambda x, z: .3*z)
        self.assert_planted(rig, result, lambda x, z: .3*z-1e-4)
        find = gaits._sole
        with mock.patch.object(gaits, '_sole', lambda *args: find(*args)[-1:]):
            generate_gait(rig, 'stilts', [[0, 0], [0, .1]], terrain=lambda x, z: .1*z)

    def test_leg_solver_sees_every_limit_that_matters(self):
        rig = deepcopy(self.rigs['winged-creature'])
        limits = rig.manifest['controllers']['constraints']
        limits.append(dict(schema_version=1, id='follow', bone='spine', type='copy-rotation', target='tail.2', influence=.5))
        chain = next(c for c in rig.manifest['controllers']['ik'] if c['id'] == 'leg.front.left')
        view, kept = gaits._solver_view(rig, chain['bones'])
        names = {b['id'] for b in view['bones']}
        self.assertEqual(names, {*chain['bones'], 'root', 'pelvis', 'spine', 'chest', 'tail.1', 'tail.2'})
        self.assertEqual({c['id'] for c in kept}, {c['id'] for c in limits if c['bone'] in names})
        full, small = (solve_ik(skeleton, neutral_pose(skeleton), chain, [-.2, .2, .4], constraints=use).pose['bones']
                       for skeleton, use in ((rig.skeleton, limits), (view, kept)))
        for bone in chain['bones'][:2]:
            np.testing.assert_allclose(small[bone]['rotation'], full[bone]['rotation'], atol=1e-12)

    def test_unusable_motion_is_refused(self):
        rig = self.rigs['quadruped']
        self.refused('GAIT_REACH', rig, 'x', STRAIGHT, speed_mps=1, cycle_s=2)
        self.refused('GAIT_REACH', rig, 'x', STRAIGHT, terrain=lambda x, z: 2*(z > .6))
        self.refused('GAIT_SLIP', rig, 'x', STRAIGHT, gait='trot', fps=12)
        # Toes against a high step, lifted too far within one frame to stay clear of it.
        self.refused('GAIT_GROUND', rig, 'x', [[0, 0], [.1, .9]], gait='trot', terrain=stairs)
        self.refused('GAIT_LIMIT', rig, 'x', STRAIGHT, speed_mps=.005)
        self.refused('GAIT_LIMIT', rig, 'x', STRAIGHT, cycle_s=.05)
        small = deepcopy(rig)
        small.manifest['limits']['keyframes'] = 500
        self.refused('GAIT_LIMIT', small, 'x', STRAIGHT)
        self.refused('GAIT_PATH', rig, 'x', [[0, 0], [0, 2], [0, 0]])
        self.refused('GAIT_PATH', rig, 'x', [[0, 0], [0, 1e-3]])
        self.refused('GAIT_PATH', rig, 'x', [[1, 1], [1, 1]])
        self.refused('GAIT_TERRAIN', rig, 'x', [[0, 0], [0, 30]], terrain=Heightfield(4, 4, 5, elevation=0))

    def test_malformed_input_is_refused(self):
        rig = self.rigs['quadruped']
        for path in (None, 'path', [], [[0, 0]], [[0, 0], [0]], [[0, 0], [0, 1, 2]], [[0, 0], ['0', 1]], [[0, 0], [True, 1]],
                     [[0, 0], [0, math.nan]], [[0, 0], [math.inf, 0]], [[0, 0], [0, 10**400]], [[0, 0], [0, 1e6]],
                     [[0, i] for i in range(10_001)], {0: [0, 0], 1: [0, 1]}):
            with self.subTest(path=str(path)[:40]):
                self.refused('GAIT_INPUT', rig, 'x', path)
        for name, values in dict(gait=('gallop', None, ['walk'], 1), speed_mps=(0, -1, math.nan, math.inf, True, '1', 10**400),
                                 cycle_s=(0, 61, math.nan, '1'), duty=(0, 1, math.nan, False), lift_m=(0, -1, 11, math.nan),
                                 fps=(0, 61, 24., '24', None, True), loop=(1, None, 'yes'), terrain=(1, 'flat', [[0]])).items():
            for value in values:
                with self.subTest(name=name, value=str(value)[:20]):
                    self.refused('GAIT_INPUT', rig, 'x', STRAIGHT, **{name: value})
        for value in (math.nan, math.inf, None, 'high', True, 1e9, 10**400):
            with self.subTest(height=str(value)[:20]):
                self.refused('GAIT_TERRAIN', rig, 'x', STRAIGHT, terrain=lambda x, z: value)
        self.refused('RIG_SCHEMA', rig, '../clip', [[0, 0], [0, .2]])

    def test_unsuitable_rigs_are_refused(self):
        rig = self.rigs['quadruped']
        self.refused('GAIT_RIG', rig, 'x', STRAIGHT, gait='tripod')
        changed = deepcopy(rig)
        changed.weights = {}
        self.refused('GAIT_RIG', changed, 'x', STRAIGHT)
        changed = deepcopy(rig)
        changed.manifest['controllers']['ik'] = changed.manifest['controllers']['ik'][1:]
        self.assertEqual(len(self.refused('GAIT_RIG', changed, 'x', STRAIGHT)['observed']), 3)
        changed.manifest['controllers']['ik'] = []
        self.refused('GAIT_RIG', changed, 'x', STRAIGHT)
        changed = deepcopy(rig)
        for bone in changed.skeleton['bones']:
            role = bone['role']
            bone['role'] = role.replace('front', 'rear') if 'front' in role else role.replace('rear', 'front')
        self.refused('GAIT_RIG', changed, 'x', STRAIGHT)

    def test_command_line(self):
        rig, folder = self.rigs['quadruped'], Path(self.folder.name)
        request, target = folder/'request.json', folder/'clip.json'

        def run(value):
            request.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = gaits.main(['--run-dir', str(rig.root), '--request', str(request), '--destination', str(target)])
            return code, out.getvalue(), err.getvalue()
        good = dict(id='hill', path_m=[[0, 0], [0, .5]], gait='trot',
                    terrain=dict(width_m=6, depth_m=6, heights_m=[[0, 0, 0], [0, .1, 0], [0, 0, 0]]))
        code, out, err = run(good)
        self.assertEqual((code, err), (0, ''))
        self.assertTrue(json.loads(out)['ok'])
        clip = read_json(target)
        validate_animation(load_rig(rig.root), clip)
        self.assertEqual(clip['id'], 'hill')
        target.unlink()
        for bad in ('[]', '{', '{"id":"x"}', '{"id":"x","path_m":[[0,0],[0,NaN]]}', dict(good, speed=1),
                    dict(good, terrain=[]), dict(good, terrain=dict(good['terrain'], heights_m='x')),
                    dict(good, terrain=dict(good['terrain'], heights_m=[[0, 0], [0]])),
                    dict(good, terrain=dict(good['terrain'], heights_m=[])), dict(good, id=['x'])):
            with self.subTest(str(bad)[:60]):
                code, out, err = run(bad)
                self.assertEqual((code, out), (2, ''))
                self.assertFalse(json.loads(err)['ok'])
                self.assertFalse(target.exists())


if __name__ == '__main__':
    unittest.main()
