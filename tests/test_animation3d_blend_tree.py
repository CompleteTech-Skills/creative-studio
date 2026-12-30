"""Numerical contracts for stateless Animation3D blend trees."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from animation3d_blend_tree import blend_direction, blend_speed, sample_translation
from rig_errors import RigError


class Animation3DBlendTreeTests(unittest.TestCase):
    def setUp(self):
        self.speed_children = [
            dict(clip='walk', coordinate=0.0, cycle_duration=1.0),
            dict(clip='jog', coordinate=2.0, cycle_duration=2.0),
            dict(clip='run', coordinate=4.0, cycle_duration=4.0),
        ]

    def test_speed_exact_knots_and_midpoint(self):
        for speed, clip in ((0.0, 'walk'), (2.0, 'jog'), (4.0, 'run')):
            result = blend_speed(self.speed_children, speed, phase=0.25)
            self.assertEqual([x['clip'] for x in result], [clip])
            self.assertEqual(result[0]['influence'], 1.0)
        middle = blend_speed(self.speed_children, 1.0, phase=0.25)
        self.assertEqual([x['clip'] for x in middle], ['walk', 'jog'])
        self.assertAlmostEqual(sum(x['influence'] for x in middle), 1.0)
        self.assertAlmostEqual(middle[0]['influence'], 0.5)
        self.assertAlmostEqual(middle[1]['influence'], 0.5)

    def test_shared_phase_scales_to_each_cycle_duration(self):
        result = blend_speed(self.speed_children, 1.0, phase=0.25)
        by_clip = {item['clip']: item for item in result}
        self.assertAlmostEqual(by_clip['walk']['local_time'], 0.25)
        self.assertAlmostEqual(by_clip['jog']['local_time'], 0.5)

    def test_direction_inside_triangle_and_shared_edge_are_continuous(self):
        children = [
            dict(clip='north', coordinate=[0.0, 1.0], cycle_duration=1.0),
            dict(clip='east', coordinate=[1.0, 0.0], cycle_duration=2.0),
            dict(clip='south', coordinate=[0.0, -1.0], cycle_duration=3.0),
            dict(clip='west', coordinate=[-1.0, 0.0], cycle_duration=4.0),
        ]
        triangles = [('north', 'east', 'west'), ('south', 'east', 'west')]
        interior = blend_direction(children, triangles, [0.0, 0.0], phase=0.5)
        self.assertEqual({x['clip'] for x in interior}, {'east', 'west'})
        self.assertAlmostEqual(sum(x['influence'] for x in interior), 1.0)
        edge_a = blend_direction(children, triangles, [0.25, 0.0], phase=0.5)
        edge_b = blend_direction(children, triangles, [0.25, 1e-10], phase=0.5)
        self.assertEqual([x['clip'] for x in edge_a], [x['clip'] for x in edge_b])
        for a, b in zip(edge_a, edge_b):
            self.assertAlmostEqual(a['influence'], b['influence'], places=8)

    def test_direction_outside_projects_to_boundary(self):
        children = [
            dict(clip='a', coordinate=[0.0, 0.0], cycle_duration=1.0),
            dict(clip='b', coordinate=[1.0, 0.0], cycle_duration=1.0),
            dict(clip='c', coordinate=[0.0, 1.0], cycle_duration=1.0),
        ]
        result = blend_direction(children, [('a', 'b', 'c')], [2.0, 0.0], phase=0.5)
        by_clip = {x['clip']: x['influence'] for x in result}
        self.assertAlmostEqual(by_clip['b'], 1.0)
        self.assertAlmostEqual(sum(by_clip.values()), 1.0)

    def test_sampled_joint_translations_follow_influences(self):
        samples = [
            dict(clip='walk', translations={'hip': [0.0, 0.0, 0.0]}),
            dict(clip='jog', translations={'hip': [2.0, 0.0, 0.0]}),
        ]
        influence = blend_speed(self.speed_children[:2], 1.0, phase=0.25)
        pose = sample_translation(samples, influence)
        self.assertEqual(pose, {'hip': [1.0, 0.0, 0.0]})

    def test_invalid_ambiguous_and_degenerate_inputs_are_rejected(self):
        for bad in (
            [dict(clip='a', coordinate=0.0, cycle_duration=1.0),
             dict(clip='a', coordinate=1.0, cycle_duration=1.0)],
            [dict(clip='a', coordinate=float('nan'), cycle_duration=1.0)],
            [dict(clip='a', coordinate=0.0, cycle_duration=0.0)],
        ):
            with self.subTest(children=bad), self.assertRaises(RigError):
                blend_speed(bad, 0.5)
        children = [
            dict(clip='a', coordinate=[0.0, 0.0], cycle_duration=1.0),
            dict(clip='b', coordinate=[1.0, 0.0], cycle_duration=1.0),
            dict(clip='c', coordinate=[2.0, 0.0], cycle_duration=1.0),
        ]
        with self.assertRaises(RigError):
            blend_direction(children, [('a', 'b', 'c')], [0.5, 0.0])
        with self.assertRaises(RigError):
            blend_direction(children, [('a', 'b', 'missing')], [0.5, 0.0])
        overlapping = [
            dict(clip='outer-a', coordinate=[0.0, 0.0], cycle_duration=1.0),
            dict(clip='outer-b', coordinate=[2.0, 0.0], cycle_duration=1.0),
            dict(clip='outer-c', coordinate=[0.0, 2.0], cycle_duration=1.0),
            dict(clip='inner-a', coordinate=[0.2, 0.2], cycle_duration=1.0),
            dict(clip='inner-b', coordinate=[0.5, 0.2], cycle_duration=1.0),
            dict(clip='inner-c', coordinate=[0.2, 0.5], cycle_duration=1.0),
        ]
        with self.assertRaises(RigError):
            blend_direction(overlapping, [('outer-a', 'outer-b', 'outer-c'),
                                          ('inner-a', 'inner-b', 'inner-c')], [0.3, 0.3])
        with self.assertRaises(RigError):
            blend_speed(self.speed_children, float('inf'))

    def test_sample_count_is_bounded(self):
        children = [dict(clip=f'c{i}', coordinate=float(i), cycle_duration=1.0)
                    for i in range(10000)]
        with self.assertRaises(RigError):
            blend_speed(children, 2.0)


if __name__ == '__main__':
    unittest.main()
