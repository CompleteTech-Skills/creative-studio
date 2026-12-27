import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_formations import plan_formation, FormationError


class FormationTests(unittest.TestCase):
    def setUp(self):
        self.actors = [{'id': 'a', 'radius': .3}, {'id': 'b', 'radius': .7},
                       {'id': 'c', 'radius': .45}, {'id': 'd', 'radius': .2}]
        self.anchor = {'translation': [2, 1, 3], 'rotation': [0, 0, 0, 1]}

    def assert_clear(self, slots, actors, obstacles=(), leader_radius=0):
        radii = {a['id']: a['radius'] for a in actors}
        for i, slot in enumerate(slots):
            x, _, z = slot['position']
            r = radii[slot['id']]
            self.assertGreaterEqual(math.hypot(x-2, z-3) + 1e-9, r + leader_radius)
            for other in slots[:i]:
                self.assertGreaterEqual(math.hypot(x-other['position'][0], z-other['position'][2]) + 1e-9,
                                        r + radii[other['id']])
            for box in obstacles:
                dx = max(box['min'][0]-x, 0, x-box['max'][0])
                dz = max(box['min'][2]-z, 0, z-box['max'][2])
                self.assertGreaterEqual(math.hypot(dx, dz) + 1e-9, r)

    def test_circle_faces_center_and_unequal_footprints(self):
        slots = plan_formation('circle_conversation', self.actors, self.anchor)
        self.assertEqual([s['id'] for s in slots], [a['id'] for a in self.actors])
        self.assert_clear(slots, self.actors)
        for s in slots:
            x, y, z = s['position']
            self.assertEqual(y, 1)
            # Local forward is -Z, rotated by yaw about +Y.
            direction = (-math.sin(s['yaw']), -math.cos(s['yaw']))
            toward = (2-x, 3-z)
            self.assertAlmostEqual(direction[0]*toward[1]-direction[1]*toward[0], 0)
            self.assertGreater(direction[0]*toward[0]+direction[1]*toward[1], 0)

    def test_wedge_rotated_leader_clearance(self):
        anchor = dict(self.anchor, rotation=[0, math.sqrt(.5), 0, math.sqrt(.5)])
        slots = plan_formation('wedge', self.actors, anchor, leader_radius=1.2)
        self.assert_clear(slots, self.actors, leader_radius=1.2)
        for s in slots:
            self.assertGreater(s['position'][0], 2)  # behind a leader facing -X
            self.assertAlmostEqual(s['yaw'], math.pi/2)

    def test_obstacle_alternatives_repeat_and_failure(self):
        original = plan_formation('circle_conversation', self.actors, self.anchor)
        x, _, z = original[0]['position']
        obstacles = [{'min': [x-.1, -2, z-.1], 'max': [x+.1, 3, z+.1]}]
        slots = plan_formation('circle_conversation', self.actors, self.anchor, obstacles=obstacles)
        self.assertNotEqual(original, slots)
        self.assert_clear(slots, self.actors, obstacles)
        self.assertEqual(slots, plan_formation('circle_conversation', self.actors, self.anchor, obstacles=obstacles))
        with self.assertRaises(FormationError):
            plan_formation('wedge', self.actors, self.anchor,
                           obstacles=[{'min': [-10000, -1, -10000], 'max': [10000, 4, 10000]}])

    def test_empty_and_invalid_input(self):
        self.assertEqual(plan_formation('wedge', [], self.anchor), [])
        with self.assertRaises(ValueError):
            plan_formation('wedge', [self.actors[0], self.actors[0]], self.anchor)
        with self.assertRaises(ValueError):
            plan_formation('line', self.actors, self.anchor)


if __name__ == '__main__':
    unittest.main()
