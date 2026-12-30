"""Regression coverage for world-space sole contact checks on triangle terrain."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_test_helpers import samples
from animation3d_terrain_contacts import evaluate_foot_contacts
from rig_skeleton import evaluate_fk
from scene3d_terrain import Heightfield


def terrain_fixture():
    heights = [[.25 * (x - 1) + .125 * (z - 1) for x in range(3)] for z in range(3)]
    # For cell x=1,z=0, the a,b,c,d corners are 0,.5,.2,1.
    heights[0][1], heights[0][2] = 0, .5
    heights[1][1], heights[1][2] = .2, 1
    return Heightfield(width=2, depth=2, resolution=3, elevation=1, heights=heights)


def clip_fixture():
    clip = samples()['clip']
    clip['duration_frames'] = 24
    clip['contacts'] = [
        dict(id='diagonal', kind='foot', start_frame=0, end_frame=2,
             target_bone='sole', coordinate_space='world', position_tolerance_m=.05, solver_weight=1.0),
        dict(id='edge', kind='foot', start_frame=1, end_frame=3,
             target_bone='sole', coordinate_space='world', position_tolerance_m=.05, solver_weight=1.0),
    ]
    return clip


def fk_sole(root, terrain):
    """Evaluate a small three-bone chain and map its sole onto the terrain."""
    x, z = root[0], root[2]
    height = terrain.sample(x, z)['height']
    skeleton = {'root': 'pelvis', 'bones': [
        {'id': 'pelvis', 'parent': None,
         'rest': {'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]}},
        {'id': 'knee', 'parent': 'pelvis',
         'rest': {'translation': [0, -.15, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]}},
        {'id': 'sole', 'parent': 'knee',
         'rest': {'translation': [0, -.15, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]}},
    ]}
    pose = {'bones': {'pelvis': {'translation': [x, height + .3, z]}}}
    world = evaluate_fk(skeleton, pose)
    return world['sole'][:3, 3].tolist()


def mapped_records(terrain):
    diagonal_xz = [(.25, -.25), (.25, -.25), (.25, -.25)]
    edge_xz = [(1, 1), (1, 1), (1, 1)]
    records = {'diagonal': [], 'edge': []}
    for frame, (x, z) in enumerate(diagonal_xz):
        records['diagonal'].append(dict(frame=frame, position=fk_sole([x, 0, z], terrain), space='world'))
    for frame, (x, z) in zip(range(1, 4), edge_xz):
        records['edge'].append(dict(frame=frame, position=fk_sole([x, 0, z], terrain), space='world'))
    return records


class Animation3DTerrainContactsTests(unittest.TestCase):
    def test_fk_feet_on_slope_diagonal_and_boundary_pass(self):
        terrain = terrain_fixture()
        epsilon = 1e-4
        below = terrain.sample(.25 - epsilon, -.25)
        above = terrain.sample(.25 + epsilon, -.25)
        self.assertAlmostEqual(below['height'], .275 - .5 * epsilon)
        self.assertAlmostEqual(above['height'], .275 + .8 * epsilon)
        self.assertNotEqual(below['normal'], above['normal'])
        result = evaluate_foot_contacts(clip_fixture(), terrain, mapped_records(terrain),
                                        {0: 0.0, 1: .1, 2: .2, 3: .3})
        self.assertEqual(result['status'], 'pass')
        diagonal, edge = result['contacts']
        self.assertEqual([item['id'] for item in result['contacts']], ['diagonal', 'edge'])
        self.assertEqual(len(diagonal['frames']), 3)
        self.assertEqual(len(edge['frames']), 3)
        self.assertAlmostEqual(diagonal['worst_drift']['meters'], 0)
        self.assertAlmostEqual(edge['worst_drift']['meters'], 0)
        self.assertAlmostEqual(diagonal['worst_separation']['meters'], 0)
        self.assertAlmostEqual(edge['worst_separation']['meters'], 0)
        self.assertAlmostEqual(diagonal['frames'][0]['terrain_normal'][1], terrain.sample(.25, -.25)['normal'][1])

    def test_sliding_penetration_and_hover_report_worst_frames(self):
        terrain = terrain_fixture()
        data = mapped_records(terrain)
        data['diagonal'][1]['position'][0] = .2
        data['diagonal'][2]['position'][1] -= .12
        data['edge'][1]['position'][1] += .2
        result = evaluate_foot_contacts(clip_fixture(), terrain, data, {0: 0, 1: 1, 2: 2, 3: 3})
        self.assertEqual(result['status'], 'fail')
        diagonal, edge = result['contacts']
        self.assertGreater(diagonal['worst_drift']['meters'], .05)
        self.assertEqual(diagonal['worst_separation']['frame'], 2)
        self.assertLess(diagonal['worst_separation']['meters'], 0)
        self.assertEqual(edge['worst_separation']['frame'], 2)
        self.assertGreater(edge['worst_separation']['meters'], 0)

    def test_motion_outside_contact_interval_is_flagged(self):
        terrain = terrain_fixture()
        data = mapped_records(terrain)
        data['diagonal'].append(dict(frame=3, position=[.4, 0, 0], space='world'))
        result = evaluate_foot_contacts(clip_fixture(), terrain, data, {0: 0, 1: 1, 2: 2, 3: 3})
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(any('outside' in issue['code'].lower() for issue in result['contacts'][0]['issues']))

    def test_missing_frame_and_unsupported_space_cannot_pass(self):
        terrain = terrain_fixture()
        data = mapped_records(terrain)
        data['diagonal'].pop(1)
        data['edge'][0]['space'] = 'local'
        result = evaluate_foot_contacts(clip_fixture(), terrain, data, {0: 0, 1: 1, 2: 2, 3: 3})
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(any('missing' in issue['code'].lower() for issue in result['contacts'][0]['issues']))
        self.assertTrue(any('space' in issue['code'].lower() for issue in result['contacts'][1]['issues']))

    def test_invalid_clip_and_nonfinite_time_are_rejected(self):
        terrain = terrain_fixture()
        bad = clip_fixture()
        bad['contacts'][0]['end_frame'] = 25
        with self.assertRaises(ValueError):
            evaluate_foot_contacts(bad, terrain, mapped_records(terrain), {0: 0, 1: 1, 2: 2, 3: 3})
        with self.assertRaises(ValueError):
            evaluate_foot_contacts(clip_fixture(), terrain, mapped_records(terrain),
                                   {0: 0, 1: 1, 2: float('nan'), 3: 3})

    def test_actor_contact_space_and_invalid_time_order_are_incomplete_or_rejected(self):
        terrain = terrain_fixture()
        clip = clip_fixture()
        clip['contacts'][0]['coordinate_space'] = 'actor'
        result = evaluate_foot_contacts(clip, terrain, mapped_records(terrain),
                                        {0: 0, 1: 1, 2: 2, 3: 3})
        self.assertEqual(result['status'], 'incomplete')
        self.assertIn('unsupported_contact_space', {issue['code'] for issue in result['contacts'][0]['issues']})

        clip = clip_fixture()
        data = mapped_records(terrain)
        for times in ({0: 0, 1: 2, 2: 1, 3: 3}, {0: 0, 1: 1, 2: 10**1000, 3: 3}):
            with self.subTest(times=tuple(times)):
                with self.assertRaises(ValueError):
                    evaluate_foot_contacts(clip, terrain, data, times)


if __name__ == '__main__':
    unittest.main()
