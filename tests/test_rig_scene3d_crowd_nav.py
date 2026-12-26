"""Crowd navigation: independent clearance, determinism, deadlock and hostile-input checks."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from rig_animation import evaluate_animation
from rig_errors import RigError
from rig_math import qmatrix
from rig_skeleton import evaluate_fk, neutral_pose
from rig_test_helpers import fixture as rig_fixture
from scene3d_crowd_nav import _Boxes, _Walker, animation_tracks, plan_crowd, rig_root_clip, scene_obstacles
from scene3d_example import build_example, node
from scene3d_graph import SceneGraph

FPS = dict(numerator=24, denominator=1)


def agent(name, start, goal, radius=.35, speed=1.4, floor=0):
    return dict(id=str(name), start_m=[start[0], floor, start[1]], goal_m=[goal[0], floor, goal[1]],
                agent_radius_m=radius, max_speed_mps=speed)


def box(name, x0, z0, x1, z1, y0=0, y1=2):
    return dict(id=name, minimum=[x0, y0, z0], maximum=[x1, y1, z1])


def ring(count, radius=5):
    points = [(radius*math.cos(math.tau*k/count), radius*math.sin(math.tau*k/count)) for k in range(count)]
    return [agent(k, (x, z), (-x, -z)) for k, (x, z) in enumerate(points)]


PILLAR = box('pillar', -1, -1, 1, 1)
CORNERS = [agent('a', (-4, -4), (4, 4)), agent('b', (4, 4), (-4, -4))]


def path(plan, index=0):
    return [tuple(sample['transform']['translation'][::2]) for sample in plan['agents'][index]['samples']]


def yaws(plan, index=0):
    return [2*math.atan2(sample['transform']['rotation'][1], sample['transform']['rotation'][3])
            for sample in plan['agents'][index]['samples']]


class CrowdCase(unittest.TestCase):
    def assert_safe(self, plan, agents, obstacles=(), between=4):
        """Measure every clearance again, by dense sampling instead of the planner's own geometry."""
        paths = [path(plan, index) for index in range(len(agents))]
        for item, points in zip(agents, paths):
            self.assertEqual((list(points[0]), list(points[-1])), (item['start_m'][::2], item['goal_m'][::2]))
            self.assertEqual(len(points), plan['duration_frames']+1)
            reach = item['max_speed_mps']*plan['fps']['denominator']/plan['fps']['numerator']
            self.assertLessEqual(max(math.dist(a, b) for a, b in zip(points, points[1:])), reach)
        nearest_pair = nearest_box = math.inf
        for frame in range(plan['duration_frames']):
            for part in range(between+1):
                t = part/between
                now = [((1-t)*p[frame][0]+t*p[frame+1][0], (1-t)*p[frame][1]+t*p[frame+1][1]) for p in paths]
                for i, (x, z) in enumerate(now):
                    for o in obstacles:
                        gap = math.hypot(max(o['minimum'][0]-x, 0, x-o['maximum'][0]), max(o['minimum'][2]-z, 0, z-o['maximum'][2]))
                        self.assertGreaterEqual(gap, agents[i]['agent_radius_m']-1e-9)
                        nearest_box = min(nearest_box, gap-agents[i]['agent_radius_m'])
                    for j in range(i):
                        gap = math.dist(now[i], now[j])
                        self.assertGreaterEqual(gap, agents[i]['agent_radius_m']+agents[j]['agent_radius_m']-1e-9)
                        nearest_pair = min(nearest_pair, gap)
        # The reported minimum covers all of each step, so samples cannot undercut it.
        if len(agents) > 1:
            self.assertLessEqual(plan['minimum_separation_m'], nearest_pair+1e-9)
            self.assertAlmostEqual(plan['minimum_separation_m'], nearest_pair, delta=.01)
        if obstacles:
            self.assertLessEqual(plan['minimum_obstacle_clearance_m'], nearest_box+1e-9)
            self.assertAlmostEqual(plan['minimum_obstacle_clearance_m'], nearest_box, delta=.01)

    def assert_refused(self, code, *args, **options):
        with self.assertRaises(RigError) as caught:
            plan_crowd(*args, **{'fps': FPS, **options})
        json.dumps(caught.exception.report, allow_nan=False)
        self.assertEqual(caught.exception.report['code'], code)
        return caught.exception.report


class Acceptance(CrowdCase):
    def test_two_agents_swap_corners_around_a_central_obstacle(self):
        plan = plan_crowd(CORNERS, [PILLAR], fps=FPS)
        self.assert_safe(plan, CORNERS, [PILLAR])
        self.assertGreaterEqual(plan['minimum_separation_m'], .7)
        # Direct walking time is about 8.1 s, so this also rules out waiting or wandering.
        self.assertLess(plan['duration_frames'], 11*24)

    def test_repeat_runs_are_identical_in_another_process(self):
        agents = ring(6)
        script = ('import json,sys;sys.path.insert(0,sys.argv[1]);from scene3d_crowd_nav import plan_crowd;'
                  'a,o,f=json.loads(sys.argv[2]);print(json.dumps(plan_crowd(a,o,fps=f)))')
        outputs = [subprocess.run([sys.executable, '-c', script, str(ROOT/'scripts'), json.dumps([agents, [PILLAR], FPS])],
                                  env={**os.environ, 'PYTHONHASHSEED': seed}, capture_output=True, text=True, check=True).stdout
                   for seed in ('1', '2')]
        self.assertEqual(*outputs)
        self.assertEqual(json.loads(outputs[0]), plan_crowd(agents, [PILLAR], fps=FPS))

    def test_antipodal_swaps_do_not_deadlock(self):
        # Pure reciprocal avoidance stops for good in the middle of the ring of eight.
        for count in (2, 3, 4, 8, 16):
            with self.subTest(count=count):
                agents = ring(count)
                plan = plan_crowd(agents, fps=FPS)
                self.assert_safe(plan, agents)
                self.assertLess(plan['duration_frames'], 20*24)

    def test_heading_never_turns_faster_than_the_limit(self):
        for rate, limit in ((math.tau, math.radians(15)), (2, 2/24)):
            plan = plan_crowd(ring(8), [PILLAR], fps=FPS, max_turn_rad_s=rate)
            turns = [abs(b-a) for index in range(8) for a, b in zip(yaws(plan, index), yaws(plan, index)[1:])]
            self.assertLessEqual(max(min(turn, math.tau-turn) for turn in turns), limit+1e-9)
            for item in plan['agents']:
                rotations = [sample['transform']['rotation'] for sample in item['samples']]
                self.assertTrue(all(np.dot(a, b) > 0 for a, b in zip(rotations, rotations[1:])))

    def test_heading_takes_the_shorter_way_round(self):
        # Walking along -Z, the direction crosses from +180 to -180 degrees and back.
        turned = yaws(plan_crowd([agent('a', (.1, 4), (.1, -4))], [PILLAR], fps=FPS))
        self.assertGreater(max(turned)-min(turned), .5)
        self.assertLess(max(turned)-min(turned), math.pi/2)


class Crowds(CrowdCase):
    def test_two_groups_pass_each_other_through_one_doorway(self):
        walls = [box('left', -.1, -6, .1, -1), box('right', -.1, 1, .1, 6)]
        agents = [agent(f'{side}{k}', (-3*s, k-2), (3.8*s, k-2)) for side, s in (('a', 1), ('b', -1)) for k in range(5)]
        self.assert_safe(plan_crowd(agents, walls, fps=FPS), agents, walls)

    def test_an_agent_standing_in_the_way_steps_aside_and_returns(self):
        walls = [box('left', -1, -4, 1, -.6), box('right', -1, .6, 1, 4)]
        agents = [agent('guard', (0, 0), (0, 0)), agent('visitor', (-3, 0), (3, 0))]
        plan = plan_crowd(agents, walls, fps=FPS, bounds_m=[-5, -4, 5, 4])
        self.assert_safe(plan, agents, walls)
        # The passage is too narrow for two, so the guard has to leave it.
        self.assertGreater(max(abs(x) for x, _ in path(plan)), 1)

    def test_agents_whose_goals_are_close_together_all_arrive(self):
        # Avoidance must not keep looking past the goal, or the last few centimeters take forever.
        agents = [agent(k, (4*math.cos(k), 4*math.sin(k)), ((k % 3)*.75, (k//3)*.75)) for k in range(6)]
        plan = plan_crowd(agents, fps=FPS)
        self.assert_safe(plan, agents)
        self.assertLess(plan['duration_frames'], 15*24)

    def test_mixed_sizes_speeds_and_frame_rates(self):
        agents = [agent('child', (-4, 0), (4, 0), .2, 2.2), agent('horse', (4, 0), (-4, 0), .8, 1.7),
                  agent('robot', (0, 4), (0, -4), .5, .6)]
        for fps in (dict(numerator=30000, denominator=1001), dict(numerator=12, denominator=1), dict(numerator=60, denominator=1)):
            with self.subTest(fps=fps):
                self.assert_safe(plan_crowd(agents, [box('crate', -1, 1.5, 0, 2.5)], fps=fps), agents, [box('crate', -1, 1.5, 0, 2.5)])

    def test_random_scenes_are_safe_or_refused(self):
        solved = 0
        for seed in range(14):
            random_ = random.Random(seed)
            obstacles = [box(str(k), x, z, x+random_.uniform(.2, 2), z+random_.uniform(.2, 2)) for k, (x, z) in
                         enumerate((random_.uniform(-5, 4), random_.uniform(-5, 4)) for _ in range(4))]

            def places(count):
                points = []
                while len(points) < count:
                    x, z = random_.uniform(-6, 6), random_.uniform(-6, 6)
                    if all(math.hypot(max(o['minimum'][0]-x, 0, x-o['maximum'][0]), max(o['minimum'][2]-z, 0, z-o['maximum'][2])) >= .3
                           for o in obstacles) and all(math.dist(p, (x, z)) >= .6 for p in points):
                        points.append((x, z))
                return points
            agents = [agent(k, a, b, .3, random_.choice((1, 1.4, 2))) for k, (a, b) in enumerate(zip(places(8), places(8)))]
            with self.subTest(seed=seed):
                try:
                    plan = plan_crowd(agents, obstacles, fps=FPS, max_duration_s=60)
                except RigError as error:
                    self.assertIn(error.report['code'], ('CROWD_NO_ROUTE', 'CROWD_UNRESOLVED'))
                    continue
                self.assert_safe(plan, agents, obstacles, between=2)
                solved += 1
        self.assertGreaterEqual(solved, 13)


class Routes(CrowdCase):
    def test_route_is_taut_around_the_obstacle(self):
        plan = plan_crowd([agent('a', (-4, .1), (4, .1))], [PILLAR], fps=FPS, cell_m=.05)
        route = [point[::2] for point in plan['agents'][0]['route_m']]
        # Exact shortest way: two tangents and two arcs around corners rounded by the agent's radius.
        reach = math.hypot(3, .9)
        tangent = math.sqrt(reach**2-.35**2)
        turn = math.atan2(.9, 3)+math.asin(.35/reach)
        exact = 2*tangent+2*.35*turn+2
        length = sum(map(math.dist, route, route[1:]))
        self.assertGreater(length, exact)
        self.assertLess(length, 1.01*exact)
        self.assertLessEqual(len(route), 6)
        # Alone, an agent keeps to its route and walks it at full speed but for the stop.
        self.assertLess(plan['duration_frames']/24, length/1.4+.6)

    def test_unobstructed_agent_walks_straight(self):
        plan = plan_crowd([agent('a', (0, 0), (3, 4))], fps=FPS)
        self.assertEqual(plan['agents'][0]['route_m'], [[0, 0, 0], [3, 0, 4]])
        self.assertTrue(all(abs(4*x-3*z) < 1e-4 for x, z in path(plan)))
        self.assertIsNone(plan['minimum_separation_m'])
        self.assertIsNone(plan['minimum_obstacle_clearance_m'])
        self.assertEqual(plan['agents'][0]['arrival_frame'], plan['duration_frames'])

    def test_route_winds_through_alternating_gaps(self):
        shelves = [box(str(k), *((-3, z, 5, z+.2) if k % 2 else (-5, z, 3, z+.2))) for k, z in enumerate((-3, -1, 1, 3))]
        agents = [agent('a', (4, -5), (4, 5)), agent('b', (-4, 5), (4, -5))]
        plan = plan_crowd(agents, shelves, fps=FPS, bounds_m=[-5, -6, 5, 6])
        self.assert_safe(plan, agents, shelves)
        self.assertGreaterEqual(len(plan['agents'][0]['route_m']), 8)

    def test_an_agent_pushed_out_of_sight_steps_back_when_no_route_fits(self):
        # Pushed from (0, 2) round the pillar's corner, into a pocket the grid cannot resolve.
        walker = _Walker('a', (0., 2.), (-3., 1.5), .35, 1.4)
        walker.aim(_Boxes([(-1, -1, 1, 1)]), None, None, 1/24)
        walker.position = (1.4, .2)
        walker.aim(_Boxes([(-1, -1, 1, 1)]), SimpleNamespace(route=lambda *_: None), None, 1/24)
        self.assertEqual(walker.path, [(1.4, .2), (0., 2.), (-3., 1.5)])
        self.assertAlmostEqual(math.hypot(*walker.want), 1.4)
        self.assertGreater(walker.want[1], 0)

    def test_walking_height_decides_what_blocks(self):
        start, goal, low, high = (-4, 0), (4, 0), (-1, -1), (1, 1)
        for blocks, y0, y1 in ((False, -1, 1.5), (False, 1.51, 1.52), (True, 1.53, 1.6), (True, 3.4, 4), (False, 3.5, 4)):
            with self.subTest(y0=y0, y1=y1):
                plan = plan_crowd([agent('a', start, goal, floor=1.5)], [box('o', *low, *high, y0, y1)], fps=FPS)
                self.assertEqual(any(abs(z) > .5 for _, z in path(plan)), blocks)
                self.assertTrue(all(s['transform']['translation'][1] == 1.5 for s in plan['agents'][0]['samples']))

    def test_bounds_keep_the_whole_agent_inside(self):
        agents = ring(6, 2)
        plan = plan_crowd(agents, fps=FPS, bounds_m=[-2.4, -2.4, 2.4, 2.4])
        self.assert_safe(plan, agents)
        self.assertTrue(all(abs(x) <= 2.05+1e-9 for index in range(6) for point in path(plan, index) for x in point))

    def test_start_and_goal_may_touch_a_wall_or_each_other(self):
        agents = [agent('a', (-1.35, 0), (1.35, 0)), agent('b', (-2.05, 0), (2.05, 0))]
        self.assert_safe(plan_crowd(agents, [PILLAR], fps=FPS), agents, [PILLAR])


class Refusals(CrowdCase):
    def test_unreachable_goals_and_impossible_swaps_are_reported(self):
        cage = [box('n', 2, 2, 6, 2.2), box('s', 2, 5.8, 6, 6), box('w', 2, 2, 2.2, 6), box('e', 5.8, 2, 6, 6)]
        self.assertEqual(self.assert_refused('CROWD_NO_ROUTE', [agent('a', (0, 0), (4, 4))], cage)['asset'], 'a')
        tunnel = [agent('a', (-2, 0), (2, 0)), agent('b', (2, 0), (-2, 0))]
        report = self.assert_refused('CROWD_UNRESOLVED', tunnel, bounds_m=[-3, -.5, 3, .5], max_duration_s=20)
        self.assertEqual(set(report['observed']), {'a', 'b'})

    def test_blocked_and_overlapping_positions(self):
        self.assert_refused('CROWD_BLOCKED', [agent('a', (0, 0), (4, 4))], [PILLAR])
        self.assert_refused('CROWD_BLOCKED', [agent('a', (4, 4), (1.3, 0))], [PILLAR])
        self.assert_refused('CROWD_BLOCKED', [agent('a', (0, 0), (4, 0))], bounds_m=[-1, -1, 4.3, 1])
        self.assert_refused('CROWD_OVERLAP', [agent('a', (0, 0), (4, 0)), agent('b', (.6, 0), (4, 4))])
        self.assert_refused('CROWD_OVERLAP', [agent('a', (0, 0), (4, 0)), agent('b', (2, 0), (4, .6))])
        self.assert_refused('CROWD_FLOOR', [agent('a', (0, 0), (4, 0)), agent('b', (2, 0), (4, 4), floor=1)])

    def test_work_is_bounded(self):
        self.assert_refused('CROWD_LIMIT', [agent('a', (0, 0), (90000, 0))])
        self.assert_refused('CROWD_LIMIT', [agent('a', (-1, 0), (2000, 0))], [box(str(k), k, -1, k+.1, 1) for k in range(1025)], cell_m=10)
        self.assert_refused('CROWD_INPUT', [agent(k, (k, 0), (k, 4)) for k in range(65)])
        self.assert_refused('CROWD_INPUT', CORNERS, [PILLAR]*10_001)

    def test_malformed_input_is_refused_and_never_coerced(self):
        def edited(**fields):
            return [{**CORNERS[0], **fields}]
        without = [{key: value for key, value in CORNERS[0].items() if key != 'goal_m'}]
        for agents in (None, {}, [], 'a', [None], [[]], without, edited(extra=1), edited(id=''), edited(id=1), edited(id='x'*129),
                       edited(start_m=[0, 0]), edited(start_m=(0, 0, None)), edited(start_m='000'), edited(start_m=[True, 0, 0]),
                       edited(start_m=[math.nan, 0, 0]), edited(goal_m=[math.inf, 0, 0]), edited(goal_m=[10**400, 0, 0]),
                       edited(agent_radius_m=0), edited(agent_radius_m=-1), edited(agent_radius_m='1'), edited(agent_radius_m=1e300),
                       edited(max_speed_mps=0), edited(max_speed_mps=math.nan), [CORNERS[0], CORNERS[0]]):
            with self.subTest(agents=str(agents)[:80]):
                self.assert_refused('CROWD_INPUT', agents)
        for obstacles in (None, 'x', [None], [{}], [{**PILLAR, 'extra': 1}], [{**PILLAR, 'id': None}], [PILLAR, PILLAR],
                          [{**PILLAR, 'minimum': [2, 0, 0]}], [{**PILLAR, 'maximum': [math.nan]*3}], [{**PILLAR, 'maximum': [1, 1]}]):
            with self.subTest(obstacles=str(obstacles)[:80]):
                self.assert_refused('CROWD_INPUT', CORNERS, obstacles)
        for options in (dict(bounds_m=[0, 0, 1]), dict(bounds_m=[5, -5, -5, 5]), dict(bounds_m='1234'), dict(cell_m=0),
                        dict(cell_m=math.nan), dict(agent_height_m=0), dict(step_height_m=-1), dict(step_height_m=3),
                        dict(max_turn_rad_s=0), dict(max_duration_s=math.inf), dict(max_duration_s=True),
                        dict(fps=dict(numerator=9, denominator=1)), dict(fps=dict(numerator=121, denominator=1))):
            with self.subTest(options=options):
                self.assert_refused('CROWD_INPUT', CORNERS, [PILLAR], **options)
        self.assert_refused('ANIMATION_RATE', CORNERS, fps=24)

    def test_random_malformed_values_only_raise_rig_errors(self):
        random_ = random.Random(788)
        junk = (None, True, -1, 0, 1e308, -1e308, math.nan, math.inf, 10**400, '', 'a', [], {}, [None]*3, [0, 0, 0], [1e5]*3, b'x', 1e-320)
        for _ in range(300):
            agents, obstacles = deepcopy(CORNERS), [deepcopy(PILLAR)]
            options = dict(fps=dict(FPS), bounds_m=[-6, -6, 6, 6], max_duration_s=.5)
            for _ in range(random_.randint(1, 2)):
                target = random_.choice((agents[0], agents[1], obstacles[0], options, options['fps'] if isinstance(options['fps'], dict) else options))
                target[random_.choice(sorted(target))] = random_.choice(junk)
            try:
                plan_crowd(agents, obstacles, **options)
            except RigError as error:
                json.dumps(error.report, allow_nan=False)

    def test_inputs_are_not_changed(self):
        agents, obstacles = deepcopy(CORNERS), [deepcopy(PILLAR)]
        plan_crowd(agents, obstacles, fps=FPS)
        self.assertEqual((agents, obstacles), (CORNERS, [PILLAR]))


class SceneAndAnimation(CrowdCase):
    def scene(self, *nodes):
        with tempfile.TemporaryDirectory() as directory:
            scene = deepcopy(build_example(Path(directory)/'source')['documents']['example-scene.json'])
        scene['nodes'] = [item for item in scene['nodes'] if item['id'] != 'mesh']+list(nodes)
        return scene

    def solid(self, name, translation=(0, 0, 0), size=(1, 1, 1), parent='root', type_='procedural_geometry', **fields):
        result = node(name, type_, parent)
        result['transform'] = dict(translation=list(translation), rotation=[0, 0, 0, 1], scale=[1, 1, 1])
        result['bounds'] = dict(minimum=[-x/2 for x in size], maximum=[x/2 for x in size]) if size else None
        result.update(fields)
        return result

    def test_scene_nodes_become_world_boxes(self):
        crate = self.solid('crate', (1, .5, 0), parent='cart')
        crate['transform']['rotation'] = [0, math.sin(math.pi/8), 0, math.cos(math.pi/8)]
        hidden = self.solid('hidden', (0, .5, 3))
        hidden['render'] = {**hidden['render'], 'visible': False}
        graph = SceneGraph(self.scene(
            self.solid('floor', (0, -.1, 0), (20, .2, 20)), self.solid('cart', (2, 0, 0), None, type_='group'), crate, hidden,
            self.solid('hero', (-4, 0, 0), None, type_='group'), self.solid('body', (0, .9, 0), None, parent='hero')))
        obstacles = scene_obstacles(graph, exclude=['hero'])
        self.assertEqual([item['id'] for item in obstacles], ['floor', 'crate'])
        half = math.sqrt(.5)
        np.testing.assert_allclose(obstacles[1]['minimum'], [3-half, 0, -half], atol=1e-12)
        np.testing.assert_allclose(obstacles[1]['maximum'], [3+half, 1, half], atol=1e-12)
        agents = [agent('hero', (-4, 0), (6, 0))]
        self.assert_safe(plan_crowd(agents, obstacles, fps=FPS), agents, obstacles[1:])
        with self.assertRaises(RigError) as caught:
            scene_obstacles(graph)
        self.assertEqual((caught.exception.report['code'], caught.exception.report['asset']), ('CROWD_BOUNDS', 'body'))
        for exclude in ('hero', ['ghost'], None, [1]):
            with self.assertRaises(RigError):
                scene_obstacles(graph, exclude=exclude)

    def test_animation_tracks_carry_every_sample(self):
        plan = plan_crowd(CORNERS, [PILLAR], fps=FPS)
        translation, rotation = animation_tracks(plan, 'b', 'actor-node')
        samples = plan['agents'][1]['samples']
        self.assertEqual(translation['target'], dict(kind='node', node_id='actor-node', property='translation'))
        self.assertEqual([key['value'] for key in translation['keys']], [s['transform']['translation'] for s in samples])
        self.assertEqual([key['value'] for key in rotation['keys']], [s['transform']['rotation'] for s in samples])
        self.assertEqual([key['time']['frame'] for key in rotation['keys']], list(range(plan['duration_frames']+1)))
        with self.assertRaises(RigError):
            animation_tracks(plan, 'c', 'actor-node')

    def test_agent_faces_the_way_it_walks(self):
        for goal in ((4, 0), (0, 4), (-3, -3)):
            plan = plan_crowd([agent('a', (0, 0), goal)], fps=FPS)
            forward = qmatrix(plan['agents'][0]['samples'][5]['transform']['rotation'])[:3, 2]
            np.testing.assert_allclose(forward, [goal[0]/math.hypot(*goal), 0, goal[1]/math.hypot(*goal)], atol=1e-4)

    def test_rig_clip_moves_the_whole_character_rigidly(self):
        with tempfile.TemporaryDirectory() as directory:
            rig = rig_fixture(directory, animated=False)
            root = next(bone for bone in rig.skeleton['bones'] if bone['id'] == rig.skeleton['root'])
            root['rest']['translation'] = [.2, .9, .1]       # Off the origin, so the pivot matters.
            plan = plan_crowd(CORNERS, [PILLAR], fps=FPS)
            clip = rig_root_clip(rig, plan, 'a', 'walk-path')
            self.assertEqual({track['target'] for track in clip['tracks']}, {root['id']})
            rest = evaluate_fk(rig.skeleton, neutral_pose(rig.skeleton))
            for frame in (0, 37, plan['duration_frames']):
                moved = evaluate_fk(rig.skeleton, evaluate_animation(rig, clip, frame/24)['pose'])
                transform = plan['agents'][0]['samples'][frame]['transform']
                world = np.eye(4)
                world[:3, :3], world[:3, 3] = qmatrix(transform['rotation'])[:3, :3], transform['translation']
                for bone in rest:
                    np.testing.assert_allclose(moved[bone], world @ rest[bone], atol=1e-6)
            with self.assertRaises(RigError):
                rig_root_clip(rig, plan_crowd([agent('a', (0, 0), (0, 0))], fps=FPS), 'a', 'idle')
            ntsc = plan_crowd([agent('a', (0, 0), (1, 0))], fps=dict(numerator=30000, denominator=1001))
            with self.assertRaises(RigError):
                rig_root_clip(rig, ntsc, 'a', 'path')


if __name__ == '__main__':
    unittest.main()
