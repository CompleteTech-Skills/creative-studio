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
        for rotation in ([0, 0, 0, 1], [0, math.sqrt(.5), 0, math.sqrt(.5)]):
            slots = plan_formation('circle_conversation', self.actors, dict(self.anchor, rotation=rotation))
            self.assertEqual([s['id'] for s in slots], [a['id'] for a in self.actors])
            self.assert_clear(slots, self.actors)
            for s in slots:
                x, y, z = s['position']
                self.assertEqual(y, 1)
                # Local forward is +Z, rotated by yaw about +Y.
                direction = (math.sin(s['yaw']), math.cos(s['yaw']))
                toward = (2-x, 3-z)
                self.assertAlmostEqual(direction[0]*toward[1]-direction[1]*toward[0], 0)
                self.assertGreater(direction[0]*toward[0]+direction[1]*toward[1], 0)

    def test_wedge_rotated_leader_clearance(self):
        for rotation, yaw, axis, coordinate in [([0, 0, 0, 1], 0, 2, 3),
                ([0, math.sqrt(.5), 0, math.sqrt(.5)], math.pi/2, 0, 2)]:
            anchor = dict(self.anchor, rotation=rotation)
            slots = plan_formation('wedge', self.actors, anchor, leader_radius=1.2)
            self.assert_clear(slots, self.actors, leader_radius=1.2)
            for s in slots:
                self.assertLess(s['position'][axis], coordinate)
                self.assertAlmostEqual(s['yaw'], yaw)

    def test_rejects_integers_that_round_during_conversion(self):
        anchor = dict(self.anchor, translation=[0, 0, 0])
        actors = [{'id': 'a', 'radius': 2}]
        rounded_down = 9007199254740993
        rounded_up = 9007199254740995
        cases = [
            ('leader_radius', actors, anchor, {'leader_radius': rounded_down}),
            ('clearance', actors, anchor, {'clearance': rounded_up}),
            ('radius', [{'id': 'a', 'radius': rounded_down}], anchor, {}),
            ('translation', actors, dict(anchor, translation=[-rounded_down, 0, 0]), {}),
            ('box max', actors, anchor,
             {'obstacles': [{'min': [0, 0, 0], 'max': [rounded_down, 1, 1]}]}),
        ]
        for field, group, transform, options in cases:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                plan_formation('circle_conversation', group, transform, **options)

    def test_accepts_exact_large_integer_leader_radius(self):
        anchor = dict(self.anchor, translation=[0, 0, 0])
        leader = 2**53 + 2
        slots = plan_formation('circle_conversation', [{'id': 'a', 'radius': 2}], anchor,
                               leader_radius=leader)
        self.assertEqual(slots[0]['position'], [0, 0, leader + 2])

    def test_leader_clearance_retains_small_footprints_and_gaps(self):
        anchor = dict(self.anchor, translation=[0, 0, 0])
        for kind in ('circle_conversation', 'wedge'):
            for radius, leader, gap in ((.5, 1e16, 0), (1e16, .5, 0), (1e16, 1e16, .5)):
                with self.subTest(kind=kind, radius=radius, leader=leader, gap=gap):
                    slots = plan_formation(kind, [{'id': 'a', 'radius': radius}], anchor,
                                           leader_radius=leader, clearance=gap)
                    x, _, z = slots[0]['position']
                    remaining = math.hypot(x, z) - max(radius, leader)
                    self.assertGreaterEqual(remaining - min(radius, leader), gap)

    def test_wedge_pair_retains_clearance_at_different_scales(self):
        anchor = dict(self.anchor, translation=[0, 0, 0])
        for radius, gap in ((1e16, .5), (.5, 1e16)):
            with self.subTest(radius=radius, gap=gap):
                actors = [{'id': name, 'radius': radius} for name in ('a', 'b')]
                slots = plan_formation('wedge', actors, anchor, clearance=gap)
                left, right = (s['position'][0] for s in slots)
                self.assertGreaterEqual(right - left - max(2 * radius, gap), min(2 * radius, gap))

    def test_wedge_obstacle_retains_small_clearance_and_box_offset(self):
        anchor = dict(self.anchor, translation=[0, 0, 0])
        for edge, gap in ((0, .5), (-.5, 0)):
            with self.subTest(edge=edge, gap=gap):
                box = {'min': [edge, 0, -1e18], 'max': [1, 1, 0]}
                slots = plan_formation('wedge', [{'id': 'a', 'radius': 1e16}], anchor,
                                       obstacles=[box], clearance=gap)
                x = slots[0]['position'][0]
                self.assertLessEqual(x + 1e16, edge - gap)

    def test_translated_equal_radius_wedge(self):
        actors = [{'id': 'a', 'radius': .3}, {'id': 'b', 'radius': .3}]
        slots = plan_formation('wedge', actors, self.anchor)
        a, b = (slot['position'] for slot in slots)
        self.assertGreaterEqual(math.hypot(a[0] - b[0], a[2] - b[2]), .6)

    def test_wedge_rejects_both_slots_on_one_wing(self):
        actors = [{'id': 'a', 'radius': .5}, {'id': 'b', 'radius': .5}]
        for half_yaw in (math.pi / 8, -math.pi / 8):
            rotation = [0, math.sin(half_yaw), 0, math.cos(half_yaw)]
            anchor = dict(self.anchor, translation=[1e18, 0, 0], rotation=rotation)
            with self.subTest(half_yaw=half_yaw), self.assertRaises(FormationError):
                plan_formation('wedge', actors, anchor)

    def test_wedge_retries_when_lone_slot_rounds_to_centerline(self):
        anchor = dict(self.anchor, translation=[1e16, 0, 0])
        slots = plan_formation('wedge', [{'id': 'a', 'radius': .5}], anchor)
        self.assertLess(slots[0]['position'][0], anchor['translation'][0])

    def test_quarter_turn_wedge_rejects_centerline_at_every_scale(self):
        q = math.sqrt(.5)
        anchor = {'translation': [0, 0, 1e18], 'rotation': [0, -q, 0, q]}
        with self.assertRaises(FormationError):
            plan_formation('wedge', [{'id': 'a', 'radius': .5}], anchor)

    def test_wedge_retries_when_rounding_erases_backward_offset(self):
        actors = [{'id': 'a', 'radius': .5}, {'id': 'b', 'radius': .5}]
        anchor = dict(self.anchor, translation=[0, 0, 1e16])
        slots = plan_formation('wedge', actors, anchor)
        self.assertEqual(len(slots), 2)
        for slot in slots:
            self.assertLess(slot['position'][2], anchor['translation'][2])

    def test_wedge_rejects_level_slots_at_every_scale(self):
        actors = [{'id': 'a', 'radius': .5}, {'id': 'b', 'radius': .5}]
        anchor = dict(self.anchor, translation=[0, 0, 1e18])
        with self.assertRaises(FormationError):
            plan_formation('wedge', actors, anchor)

    def test_wedge_retries_when_rounding_erases_widening(self):
        actors = [{'id': str(i), 'radius': .375} for i in range(4)]
        anchor = dict(self.anchor, translation=[1e16, 0, 0])
        slots = plan_formation('wedge', actors, anchor)
        left, right, rear_left, rear_right = (s['position'][0] for s in slots)
        self.assertLess(rear_left, left)
        self.assertGreater(rear_right, right)

    def test_wedge_rows_remain_ordered_after_translation(self):
        for depth, radius in ((1e16, .5), (805306368, 2**-25)):
            actors = [{'id': str(i), 'radius': radius} for i in range(4)]
            anchor = dict(self.anchor, translation=[0, 0, depth])
            slots = plan_formation('wedge', actors, anchor)
            depths = [s['position'][2] for s in slots]
            self.assertLess(max(depths[2:4]), min(depths[:2]))
        actors = [{'id': str(i), 'radius': .5} for i in range(5)]
        slots = plan_formation('wedge', actors, self.anchor)
        depths = [s['position'][2] for s in slots]
        self.assertLess(depths[4], min(depths[2:4]))

    def test_circle_retries_when_subnormal_offsets_round_to_corners(self):
        radius = math.ulp(0.0)
        actors = [{'id': str(i), 'radius': radius} for i in range(4)]
        anchor = {'translation': [0, 0, 0],
                  'rotation': [0, math.sin(math.pi / 8), 0, math.cos(math.pi / 8)]}
        slots = plan_formation('circle_conversation', actors, anchor)
        # At one unit the diagonals distort the circle and the axes overlap.
        # The first valid arrangement is axis-aligned at three units.
        positions = [slot['position'] for slot in slots]
        self.assertEqual([(x / radius, z / radius) for x, _, z in positions],
                         [(3, 0), (0, -3), (-3, 0), (0, 3)])

    def test_circle_rejects_unrepresentable_subnormal_triangle(self):
        actors = [{'id': str(i), 'radius': math.ulp(0.0)} for i in range(3)]
        anchor = dict(self.anchor, translation=[0, 0, 0])
        with self.assertRaises(FormationError):
            plan_formation('circle_conversation', actors, anchor)

    def test_circle_rejects_shape_lost_to_translation(self):
        for x, radius in ((1e18, .5), (1e9, 2**-30)):
            actors = [{'id': str(i), 'radius': radius} for i in range(3)]
            anchor = dict(self.anchor, translation=[x, 0, 0])
            with self.assertRaises(FormationError):
                plan_formation('circle_conversation', actors, anchor)

    def test_invalid_obstacle_collections(self):
        for obstacles in (None, '', {}, 42, 'box'):
            with self.subTest(obstacles=obstacles), self.assertRaises(ValueError):
                plan_formation('wedge', self.actors, self.anchor, obstacles=obstacles)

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

    def test_overflow_never_returns_invalid_geometry(self):
        identity = {'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1]}
        cases = [
            ('circle_conversation', [{'id': 'a', 'radius': 1e308}], identity, {}),
            ('wedge', [{'id': 'a', 'radius': 1e308}], identity, {}),
            ('circle_conversation', [{'id': 'a', 'radius': 1e308}], identity,
             {'leader_radius': 1e308}),
            ('wedge', [{'id': 'a', 'radius': 1e307}],
             dict(identity, translation=[0, 0, -1.79e308]), {}),
            ('circle_conversation', [{'id': 'a', 'radius': 1}],
             dict(identity, translation=[1e308, 0, 0]),
             {'obstacles': [{'min': [-1e308, 0, 0], 'max': [-1e308, 1, 1]}]}),
        ]
        for kind, actors, anchor, options in cases:
            with self.subTest(kind=kind, anchor=anchor, options=options), self.assertRaises(ValueError):
                plan_formation(kind, actors, anchor, **options)


if __name__ == '__main__':
    unittest.main()
