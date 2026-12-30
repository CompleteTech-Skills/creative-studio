"""Conversion of collision-free Scene3D routes to native root-motion clips."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_animation import evaluate_animation, validate_animation
from rig_math import axis_angle
from rig_skeleton import evaluate_fk
from rig_test_helpers import fixture
from scene3d_crowd_nav import _clear, route
from scene3d_route_clip import clip_from_route


def box(x0, z0, x1, z1):
    return {'minimum': [x0, -1, z0], 'maximum': [x1, 2, z1]}


class RouteClipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.rig = fixture(temp.name)
        root_id = self.rig.skeleton['root']
        self.root = next(bone for bone in self.rig.skeleton['bones'] if bone['id'] == root_id)

    def make_route(self):
        walls = [box(3, 2, 5, 6)]
        result = route((1, 4), (7, 4), (0, 0, 8, 8), walls,
                       cell_size=.5, clearance=.25)
        self.assertEqual(result.status, 'ok')
        self.assertGreater(len(result.path), 2)
        return result, walls

    def assert_route_track(self, clip, result, walls, root):
        validate_animation(self.rig, clip)
        track = next(item for item in clip['tracks']
                     if item['target'] == root['id'] and item['path'] == 'translation')
        # Every route corner has its own time/key; linear interpolation cannot
        # shortcut across the obstacle between the retained corners.
        self.assertEqual(len(track['times']), len(result.path))
        self.assertEqual(track['times'][0], 0)
        for index, ((x, z), time, _local) in enumerate(
                zip(result.path, track['times'], track['values'])):
            pose = evaluate_animation(self.rig, clip, time)['pose']
            world = evaluate_fk(self.rig.skeleton, pose)[root['id']][:3, 3]
            self.assertAlmostEqual(world[0], x, places=6)
            self.assertAlmostEqual(world[1], 1.25, places=6)
            self.assertAlmostEqual(world[2], z, places=6)
            self.assertLessEqual(time, clip['duration'])
            if index:
                previous = np.asarray(result.path[index-1])
                distance = math.dist(previous, (x, z))
                self.assertAlmostEqual(distance / (time-track['times'][index-1]), 1.25, places=6)
                self.assertTrue(_clear(tuple(previous), (x, z),
                                       ((2.75, 1.75, 5.25, 6.25),)))

    def test_route_corners_become_validated_root_translation_and_fk(self):
        result, walls = self.make_route()
        self.root['rest']['translation'] = [2.0, 1.25, -3.0]
        self.root['rest']['rotation'] = axis_angle([0, 1, 0], .6).tolist()
        clip = clip_from_route(result, self.rig, 'crowd-route', speed_mps=1.25, fps=24)
        self.assertEqual(clip['fps'], 24)
        self.assertEqual(clip['root_motion'], 'embedded')
        self.assert_route_track(clip, result, walls, self.root)

        # FK at route corners and midpoints between keys preserves the route
        # segments and the native root's authored height.
        track = next(item for item in clip['tracks'] if item['target'] == self.root['id']
                     and item['path'] == 'translation')
        for a, b in zip(track['times'], track['times'][1:]):
            for sample in (a, (a+b)/2, b):
                pose = evaluate_animation(self.rig, clip, sample)['pose']
                matrices = evaluate_fk(self.rig.skeleton, pose)
                world = matrices[self.root['id']][:3, 3]
                self.assertAlmostEqual(world[1], 1.25, places=6)
                self.assertTrue(_clear((world[0], world[2]), (world[0], world[2]),
                                       ((2.75, 1.75, 5.25, 6.25),)))
        final = evaluate_fk(self.rig.skeleton,
                            evaluate_animation(self.rig, clip, clip['duration'])['pose'])
        self.assertAlmostEqual(final[self.root['id']][0, 3], 7, places=6)
        self.assertAlmostEqual(final[self.root['id']][2, 3], 4, places=6)

    def test_repeated_route_points_are_collapsed_and_output_is_deterministic(self):
        result, _ = self.make_route()
        from scene3d_crowd_nav import RouteResult
        repeated = RouteResult('ok', (result.path[0], result.path[0], *result.path[1:]), result.grid_cost)
        first = clip_from_route(repeated, self.rig, 'crowd-route', speed_mps=1.25, fps=24)
        second = clip_from_route(repeated, self.rig, 'crowd-route', speed_mps=1.25, fps=24)
        self.assertEqual(first, second)
        validate_animation(self.rig, first)
        self.assertEqual(len(next(t for t in first['tracks'] if t['path'] == 'translation')['times']),
                         len(result.path))

    def test_stationary_route_with_repeated_points_keeps_one_key(self):
        from scene3d_crowd_nav import RouteResult
        point = (2.0, -1.0)
        result = RouteResult('ok', (point, point, point), 0.0)
        clip = clip_from_route(result, self.rig, 'stationary', speed_mps=1.25, fps=24)
        track = next(item for item in clip['tracks'] if item['path'] == 'translation')
        self.assertEqual(track['times'], [0.0])
        self.assertEqual(len(track['values']), 1)
        self.assertEqual(clip['duration'], 1 / 24)
        validate_animation(self.rig, clip)

    def test_no_route_and_invalid_or_over_budget_inputs_are_rejected(self):
        from scene3d_crowd_nav import RouteResult
        no_route = RouteResult('no-route', (), None)
        with self.assertRaises(ValueError):
            clip_from_route(no_route, self.rig, 'blocked', speed_mps=1, fps=24)
        result, _ = self.make_route()
        for kwargs in ({'speed_mps': 0, 'fps': 24}, {'speed_mps': 1, 'fps': 0},
                       {'speed_mps': math.inf, 'fps': 24}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                clip_from_route(result, self.rig, 'invalid', **kwargs)
        with self.assertRaises(ValueError):
            clip_from_route(result, self.rig, 'too-long', speed_mps=.01, fps=24,
                            max_duration_s=.1)
        with self.assertRaises(ValueError):
            clip_from_route(result, self.rig, 'too-many', speed_mps=1.25, fps=24,
                            max_keys=2)


if __name__ == '__main__':
    unittest.main()
