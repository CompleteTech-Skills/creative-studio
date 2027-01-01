"""Camera targets, framing and focus: checked by separate projection, geometry and hostile input."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import camera3d_math
from camera3d_constraints import (calculate_focus_distance, evaluate_camera_constraints, frame_subject, inspect_framing,
                                  look_at_world, rack_focus, track_subject)
from camera3d_contracts import canonical_bytes, load_registry
from camera3d_scene_adapter import SceneTargets
from rig_errors import RigError
from rig_math import axis_angle, compose, qmul
from rig_models import Geometry, RigAsset
from rig_skeleton import neutral_pose, skeleton_from_heads
from scene3d_evaluate import evaluate_scene
from scene3d_example import build_example, node
from scene3d_graph import SceneGraph
from test_rig_camera3d_contracts import fixtures

RIG_GATE = 'schema-math'
HERE = np.eye(4)


def box(position=(0, 0, -5), half=(1, 1, 1)):
    position, half = np.array(position, dtype=float), np.array(half, dtype=float)
    return dict(id='actor', position=position.tolist(), world_matrix=compose(position).tolist(),
                bounds=dict(minimum=(position-half).tolist(), maximum=(position+half).tolist()))


def pictures(world, optics, render, targets):
    """[x, y] of every box corner in fractions of the delivered picture, from the shared reference projection."""
    matrix = camera3d_math.projection_matrix(optics, dict(render, overscan=1))
    points = []
    for target in targets:
        low, high = target['bounds']['minimum'], target['bounds']['maximum']
        for index in range(8):
            corner = [(low, high)[index >> axis & 1][axis] for axis in range(3)]
            points.append(camera3d_math.project(corner, world, matrix, 1000, 1000)['pixel'])
    return np.array(points)/1000


class CodedErrors(unittest.TestCase):
    def setUp(self):
        self.docs = fixtures()
        self.optics, self.render = self.docs['optics'], self.docs['render']

    def refuses(self, code, function, *args, **options):
        with self.assertRaises(RigError) as caught:
            function(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        self.assertEqual(caught.exception.report['stage'], 'camera3d')
        return caught.exception.report

    def orthographic(self, height=1, **shift):
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=height, near_clip_m=.1, far_clip_m=100,
                                         **{'shift_x': 0, 'shift_y': 0, **shift})

    def constraint(self, name, kind, **fields):
        target = dict(self.docs['constraint']['targets'][0], id=fields.pop('target', 'target'))
        return dict(deepcopy(self.docs['constraint']), id=name, type=kind, targets=[target], **fields)

    def evaluate(self, constraints, resolve=None, world=HERE, **options):
        return evaluate_camera_constraints(world, self.optics, self.render, constraints,
                                           resolve or (lambda reference: box()), **options)


class AimTests(CodedErrors):
    def test_view_reaches_the_target_and_stays_upright(self):
        world, report = look_at_world(compose([1, 2, 3]), [5, 2, 3])
        np.testing.assert_allclose(world, [[0, 0, -1, 1], [0, 1, 0, 2], [1, 0, 0, 3], [0, 0, 0, 1]], atol=1e-15)
        self.assertFalse(report['pole_fallback'])
        # Only the direction of up counts, and the far edge of the allowed space still works.
        np.testing.assert_allclose(look_at_world(compose([1, 2, 3]), [5, 2, 3], up=[0, 40, 0])[0], world, atol=1e-15)
        self.assertFalse(look_at_world(compose([1, 2, 3]), [5, 2, 3], up=[30, 40, 0])[1]['pole_fallback'])
        look_at_world(compose([1e6, 0, 0]), [-1e6, 0, 0])

    def test_straight_up_or_down_has_a_fixed_reported_top(self):
        for target in ([0, 3, 0], [0, -3, 0], [0, 1, 1e-6]):
            world, report = look_at_world(HERE, target)
            self.assertEqual(report, dict(pole_fallback=True, up_axis=[1., 0., 0.]))
            np.testing.assert_allclose(world[:3, 1], [1, 0, 0], atol=1e-5)
            np.testing.assert_allclose(-world[:3, 2], np.array(target)/np.linalg.norm(target), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(world[:3, :3]), 1)
        # An up direction of the caller decides the top of a top-down shot.
        world, report = look_at_world(HERE, [0, -3, 0], up=[0, 0, -1])
        np.testing.assert_allclose(world[:3, 1], [0, 0, -1], atol=1e-15)
        self.assertFalse(report['pole_fallback'])

    def test_positive_roll_turns_the_camera_counterclockwise_for_its_operator(self):
        world, _ = look_at_world(HERE, [0, 0, -1], roll_rad=math.pi/2)
        np.testing.assert_allclose(world[:3, 0], [0, 1, 0], atol=1e-15)

    def test_weight_is_the_share_of_the_turn(self):
        for weight in (0, .25, 1):
            world, _ = look_at_world(HERE, [1, 0, 0], weight=weight)
            np.testing.assert_allclose(-world[:3, 2], [math.sin(weight*math.pi/2), 0, -math.cos(weight*math.pi/2)], atol=1e-12)
        np.testing.assert_array_equal(look_at_world(HERE, [1, 0, 0], weight=0)[0], HERE)

    def test_bad_input_is_refused_with_a_code(self):
        self.refuses('CAMERA_TARGET_COINCIDENT', look_at_world, HERE, [0, 0, 0])
        for target in (None, 'abc', [0, 0], ['1', '2', '3'], [True, 0, 1], [math.nan, 0, 0], [1e7, 0, 0],
                       [10**5000, 0, 0], [[1, 2, 3]]):
            self.refuses('CAMERA_CONSTRAINT_INPUT', look_at_world, HERE, target)
        for world in (None, [[1]], np.eye(3), np.diag([1, 1, -1, 1]), np.diag([2, 2, 2, 1]), np.full((4, 4), math.nan),
                      np.eye(4).astype(str), [[1, 0], [1]], compose([2e6, 0, 0])):
            self.refuses('CAMERA_CONSTRAINT_INPUT', look_at_world, world, [0, 0, -1])
        for options in (dict(up=[0, 0, 0]), dict(weight=1.5), dict(weight=True), dict(roll_rad=math.inf)):
            self.refuses('CAMERA_CONSTRAINT_INPUT', look_at_world, HERE, [0, 0, -1], **options)

    def test_inputs_are_not_changed(self):
        world = np.eye(4)
        look_at_world(world, [1, 0, 0])
        track_subject(world, box(), offset_m=[0, 0, 3])
        frame_subject(world, self.optics, self.render, [box()])
        np.testing.assert_array_equal(world, HERE)


class FocusTests(CodedErrors):
    def test_depth_is_measured_along_the_view_not_to_the_target(self):
        # The camera looks along world -X; the target is 5 m deep and 10 m to the side.
        world = compose([3, 2, 1], axis_angle([0, 1, 0], math.pi/2))
        result = calculate_focus_distance(world, [box([-2, 2, 11])])
        self.assertAlmostEqual(result['distance_m'], 5)
        np.testing.assert_allclose(result['plane_point'], [-2, 2, 1], atol=1e-12)
        np.testing.assert_allclose(result['plane_normal'], [-1, 0, 0], atol=1e-12)

    def test_weights_average_the_depths_and_zero_ignores_a_target(self):
        near, far, behind = box([0, 0, -2]), box([0, 0, -8]), box([0, 0, 4])
        self.assertEqual(calculate_focus_distance(HERE, [near, far], weights=[3, 1])['distance_m'], 3.5)
        self.assertEqual(calculate_focus_distance(HERE, [near, behind], weights=[1, 0])['distance_m'], 2)
        self.refuses('CAMERA_FOCUS_BEHIND', calculate_focus_distance, HERE, [near, behind])
        for weights in ([0, 0], [1], [1, -1], 'ab'):
            self.refuses('CAMERA_CONSTRAINT_INPUT', calculate_focus_distance, HERE, [near, far], weights=weights)

    def test_focus_range(self):
        report = self.refuses('CAMERA_FOCUS_LIMIT', calculate_focus_distance, HERE, [box()], limits=[6, 9])
        self.assertEqual((report['expected'], report['observed']), ([6, 9], 5))
        self.assertEqual(calculate_focus_distance(HERE, [box()], limits=[5, 5])['distance_m'], 5)
        for limits in (None, [1], [9, 6], [0, math.inf]):
            self.refuses('CAMERA_CONSTRAINT_INPUT', calculate_focus_distance, HERE, [box()], limits=limits)
        self.refuses('CAMERA_FOCUS_BEHIND', calculate_focus_distance, HERE, [box([1, 0, 0])])
        for targets in ([], None, ['x'], [{}], [dict(position=None)], [box()]*129):
            self.refuses('CAMERA_CONSTRAINT_INPUT', calculate_focus_distance, HERE, targets)

    def test_rack_focus_is_exact_at_both_ends(self):
        values = random.Random(1)
        for _ in range(500):
            start, end = values.uniform(.1, 50), values.uniform(.1, 50)
            self.assertEqual((rack_focus(start, end, 0), rack_focus(start, end, 1)), (start, end))
        self.assertEqual(rack_focus(2, 8, .25, curve='linear'), 3.5)
        self.assertEqual(rack_focus(2, 8, .25), 2+6*(3*.25**2-2*.25**3))
        for progress in (True, math.nan, -1, 2, None):
            self.refuses('CAMERA_CONSTRAINT_INPUT', rack_focus, 2, 8, progress)
        self.refuses('CAMERA_CONSTRAINT_INPUT', rack_focus, 2, 8, .5, curve='bounce')
        self.refuses('CAMERA_CONSTRAINT_INPUT', rack_focus, 0, 8, .5)


class FramingTests(CodedErrors):
    def test_random_groups_touch_the_safe_area_and_never_leave_it(self):
        values = random.Random(78)
        def three(low, high):
            return [values.uniform(low, high) for _ in range(3)]
        for case in range(120):
            perspective = case % 2 == 0
            optics, render = deepcopy(self.optics), deepcopy(self.render)
            shift = dict(shift_x=values.uniform(-.4, .4), shift_y=values.uniform(-.4, .4))
            if perspective:
                optics['projection'].update(focal_length_mm=values.uniform(14, 120), near_clip_m=1e-3, far_clip_m=1e5, **shift)
            else:
                optics['projection'] = dict(type='orthographic', orthographic_height_m=values.uniform(.1, 50),
                                            near_clip_m=1e-3, far_clip_m=1e5, **shift)
            render.update(width=values.randint(100, 400), height=values.randint(100, 400), max_pixels=10**7,
                          overscan=values.uniform(1, 2))
            targets = [box(three(-9, 9), three(.1, 3)) for _ in range(values.randint(1, 4))]
            left, top = values.uniform(0, .4), values.uniform(0, .4)
            safe = [left, top, values.uniform(left+.2, 1), values.uniform(top+.2, 1)]
            anchor = [values.uniform(safe[0]+.05, safe[2]-.05), values.uniform(safe[1]+.05, safe[3]-.05)]
            world = compose(three(-30, 30), qmul(axis_angle(three(.1, 1), values.uniform(0, 6)), axis_angle([0, 1, 0], 1)))
            with self.subTest(case=case):
                result = frame_subject(world, optics, render, targets, safe_rect=safe, anchor=anchor)
                seen = pictures(result['world_matrix'], result['optics'], render, targets)
                gaps = np.r_[seen.min(axis=0)-safe[:2], safe[2:]-seen.max(axis=0)]
                self.assertGreater(gaps.min(), -1e-9)
                self.assertEqual(result['framing']['limited_by'], 'safe-area')
                self.assertAlmostEqual(gaps.min(), 0, places=6)
                corners = np.array([t['bounds'][k] for t in targets for k in ('minimum', 'maximum')])
                middle = (corners.min(axis=0)+corners.max(axis=0))/2
                matrix = camera3d_math.projection_matrix(result['optics'], dict(render, overscan=1))
                pixel = camera3d_math.project(middle, result['world_matrix'], matrix, 1000, 1000)['pixel']
                np.testing.assert_allclose(np.array(pixel)/1000, anchor, atol=1e-9)
                np.testing.assert_allclose(result['framing']['projected_rect'], [*seen.min(axis=0), *seen.max(axis=0)], atol=1e-9)
                self.assertEqual(result['optics'] == optics, perspective)

    def test_known_distances(self):
        # A 2 m cube, 24 mm high gate and 50 mm lens: its front face fills 80 % of the height at 2/(.8*.48) m.
        result = frame_subject(HERE, self.optics, self.render, [box()], safe_rect=[.1, .1, .9, .9])
        self.assertAlmostEqual(result['framing']['distance_m'], 1+2/(.8*.48))
        np.testing.assert_allclose(result['framing']['projected_rect'], [.5-.4/1.5, .1, .5+.4/1.5, .9])
        self.assertAlmostEqual(result['framing']['coverage'], .8*.8/1.5)
        self.orthographic()
        result = frame_subject(HERE, self.optics, self.render, [box()], safe_rect=[.1, .1, .9, .9])
        self.assertAlmostEqual(result['optics']['projection']['orthographic_height_m'], 2.5)
        self.assertAlmostEqual(result['framing']['distance_m'], 5)

    def test_overscan_does_not_count_as_picture(self):
        self.render.update(overscan=1.25, max_pixels=10**6)
        result = frame_subject(HERE, self.optics, self.render, [box()], safe_rect=[0, 0, 1, 1])
        seen = pictures(result['world_matrix'], self.optics, self.render, [box()])
        np.testing.assert_allclose([seen[:, 1].min(), seen[:, 1].max()], [0, 1], atol=1e-12)
        # In the rendered file, which includes the border, the same cube fills 1/1.25 of the height.
        matrix = camera3d_math.projection_matrix(self.optics, self.render)
        rows = [camera3d_math.project([1, y, -4], result['world_matrix'], matrix, 1000, 1000)['pixel'][1] for y in (1, -1)]
        np.testing.assert_allclose(rows, [100, 900], atol=1e-9)

    def test_weights_move_the_center_but_every_target_still_fits(self):
        targets = [box([-2, 0, -9]), box([2, 0, -9])]
        def side(weights):
            result = frame_subject(HERE, self.optics, self.render, targets, weights=weights)
            self.assertTrue(result['framing']['satisfied'])
            world = np.array(result['world_matrix'])
            return (np.array([0, 0, -9])-world[:3, 3]) @ world[:3, 0]
        self.assertAlmostEqual(side([1, 1]), 0)
        self.assertGreater(side([1, 0]), .1)
        self.assertLess(side([0, 1]), -.1)

    def test_limits_of_distance_and_clipping(self):
        def framed(**options):
            return frame_subject(HERE, self.optics, self.render, [box()], **options)['framing']
        near = framed(distance_range_m=[8, 20])
        self.assertEqual((near['limited_by'], near['distance_m']), ('distance-range', 8))
        # The range is a straight line to the center, also when that is off the middle of the picture.
        aside = framed(distance_range_m=[30, 30], anchor=[.2, .7])
        self.assertAlmostEqual(aside['distance_m'], 30)
        needed = framed(anchor=[.2, .7])['distance_m']
        self.refuses('CAMERA_FRAME_IMPOSSIBLE', framed, distance_range_m=[1, needed*.999], anchor=[.2, .7])
        self.optics['projection']['near_clip_m'] = 30
        self.assertEqual(framed()['limited_by'], 'near-clip')
        self.assertAlmostEqual(framed()['minimum_depth_m'], 30)
        self.optics['projection'].update(near_clip_m=.1, far_clip_m=6)
        self.refuses('CAMERA_FRAME_IMPOSSIBLE', framed)
        self.optics['projection']['far_clip_m'] = 100
        report = self.refuses('CAMERA_FRAME_IMPOSSIBLE', framed, distance_range_m=[1, 5])
        self.assertAlmostEqual(report['expected']['maximum_depth_m'], 5)
        self.assertGreater(report['observed']['needed_depth_m'], 5)

    def test_orthographic_distance_range_counts_the_sideways_shift(self):
        self.orthographic(shift_x=.5)
        for nearest, furthest, wanted in ((1, 3, 3), (4.9, 4.95, 4.95), (9, 12, 9)):
            result = frame_subject(HERE, self.optics, self.render, [box()], distance_range_m=[nearest, furthest])['framing']
            self.assertAlmostEqual(result['distance_m'], wanted)
        self.refuses('CAMERA_FRAME_IMPOSSIBLE', frame_subject, HERE, self.optics, self.render, [box()], distance_range_m=[.1, 1])

    def test_camera_inside_or_at_the_center_of_its_subject(self):
        for position in ([0, 0, -5], [.5, 0, -5]):
            result = frame_subject(compose(position), self.optics, self.render, [box()])
            self.assertTrue(result['framing']['satisfied'])

    def test_targets_without_size_or_bounds(self):
        point = box(half=[0, 0, 0])
        self.refuses('CAMERA_FRAME_IMPOSSIBLE', frame_subject, HERE, self.optics, self.render, [point])
        for targets in ([point, box([1, 0, -5], [0, 0, 0])], [box(half=[1, 1, 0])]):
            self.assertTrue(frame_subject(HERE, self.optics, self.render, targets)['framing']['satisfied'])
        self.refuses('CAMERA_TARGET_BOUNDS', frame_subject, HERE, self.optics, self.render, [dict(position=[0, 0, -5])])
        self.orthographic()
        self.refuses('CAMERA_FRAME_IMPOSSIBLE', frame_subject, HERE, self.optics, self.render, [box(half=[0, 0, 1])])

    def test_inspection_sees_clipping_and_targets_behind_the_camera(self):
        def violations(*targets, **options):
            return inspect_framing(HERE, self.optics, self.render, list(targets), **options)
        self.assertEqual((violations(box([0, 0, -9]))['satisfied'], violations(box([0, 0, -9]))['violations']), (True, []))
        self.assertEqual(violations(box([0, 0, -.05], [.001]*3))['violations'], ['near'])
        behind = violations(box([0, 0, 0]))
        self.assertEqual((behind['satisfied'], behind['violations'], behind['projected_rect']), (False, ['near'], None))
        self.assertEqual(violations(box([-4, 3, -9], [.1]*3))['violations'], ['left', 'top'])
        self.assertEqual(violations(box([4, -3, -9], [.1]*3))['violations'], ['right', 'bottom'])
        self.assertEqual(violations(box([0, 0, -9], [.1]*3), safe_rect=[.6, 0, 1, 1])['violations'], ['left'])
        # Normalized depth cannot tell these 50 m apart, so depths are compared in meters.
        self.optics['projection'].update(near_clip_m=1e-3, far_clip_m=1e5)
        self.assertEqual(violations(box([0, 0, -1e5-50], [1]*3))['violations'], ['far'])
        self.assertEqual(violations(box([0, 0, -1e5+50], [1]*3))['violations'], [])

    def test_bad_framing_input(self):
        good = (HERE, self.optics, self.render, [box()])
        for safe in ([], [0, 0, 1], [0, 0, 0, 1], [0, 0, 2, 1], [1, 1, 0, 0], None):
            self.refuses('CAMERA_CONSTRAINT_INPUT', frame_subject, *good, safe_rect=safe)
            self.refuses('CAMERA_CONSTRAINT_INPUT', inspect_framing, *good, safe_rect=safe)
        for options in (dict(anchor=[.5]), dict(anchor=[.05, .5]), dict(anchor=[.5, 1]), dict(anchor=[.5, .05]), dict(anchor=[.95, .5]),
                        dict(distance_range_m=[9, 1]),
                        dict(distance_range_m=None), dict(weights=[1, 1]), dict(weights=[0]), dict(up=[0, 0, 0])):
            self.refuses('CAMERA_CONSTRAINT_INPUT', frame_subject, *good, **options)
        for bounds in ([], dict(minimum=[0]*3), dict(minimum=[1]*3, maximum=[0]*3), dict(minimum=[0]*3, maximum=[math.inf]*3)):
            self.refuses('CAMERA_CONSTRAINT_INPUT', frame_subject, *good[:3], [dict(bounds=bounds)])
        tiny = dict(self.optics, projection=dict(self.optics['projection'], sensor_width_mm=1e-320))
        for optics, render in ((None, self.render), ({}, self.render), (tiny, self.render), (self.optics, []), (self.optics, self.optics)):
            self.refuses('CAMERA_CONSTRAINT_INPUT', frame_subject, HERE, optics, render, [box()])


class FollowTests(CodedErrors):
    def test_offset_is_in_world_axes_and_height_can_be_fixed(self):
        target = dict(box([2, 3, -4]), world_matrix=compose([2, 3, -4], axis_angle([0, 1, 0], 1)).tolist())
        np.testing.assert_allclose(track_subject(HERE, target, offset_m=[0, 0, 3])[:3, 3], [2, 3, -1])
        np.testing.assert_allclose(track_subject(HERE, target, offset_m=[0, 0, 3], weight=.5)[:3, 3], [1, 1.5, -.5])
        partway = track_subject(compose([8, 4, 8]), target, offset_m=[0, 0, 3], weight=.25)
        np.testing.assert_allclose(partway[:3, 3], [6.5, 3.75, 5.75])
        np.testing.assert_allclose(track_subject(HERE, target, offset_m=[0, 0, 3], fixed_height_m=7)[:3, 3], [2, 7, -1])
        np.testing.assert_array_equal(track_subject(HERE, target, offset_m=[0, 0, 3])[:3, :3], np.eye(3))

    def test_rotation_follows_a_scaled_target_but_not_a_sheared_one(self):
        turn = compose(rotation=axis_angle([0, 1, 0], .8))
        target = dict(box(), world_matrix=(turn @ np.diag([2, 3, 4, 1])).tolist())
        world = track_subject(HERE, target, follow_position=False, follow_rotation=True)
        np.testing.assert_allclose(world, turn, atol=1e-12)
        sheared = np.diag([2, 1, 1, 1]) @ turn
        for matrix in (sheared.tolist(), np.diag([-1, 1, 1, 1]).tolist(), np.zeros((4, 4)).tolist(), None, 'x'):
            self.refuses('CAMERA_CONSTRAINT_INPUT', track_subject, HERE, dict(target, world_matrix=matrix), follow_rotation=True)
        track_subject(HERE, dict(target, world_matrix=sheared.tolist()), offset_m=[0, 0, 1])

    def test_distance_range(self):
        for offset, wanted in ((1, 2), (3, 3), (9, 4)):
            world = track_subject(HERE, box(), offset_m=[0, 0, offset], distance_range_m=[2, 4])
            np.testing.assert_allclose(world[:3, 3], [0, 0, wanted-5])
        for options in (dict(fixed_height_m=10), dict(weight=.1), dict(follow_position=False)):
            self.refuses('CAMERA_FOLLOW_LIMIT', track_subject, HERE, box(), offset_m=[0, 0, 2],
                         distance_range_m=[1, 3], **options)
        self.refuses('CAMERA_CONSTRAINT_INPUT', track_subject, HERE, box(), distance_range_m=[1, 2])
        self.refuses('CAMERA_CONSTRAINT_INPUT', track_subject, HERE, box(), follow_position='no')
        self.refuses('CAMERA_CONSTRAINT_INPUT', track_subject, HERE, None)


class ConstraintDocumentTests(CodedErrors):
    def statuses(self, result):
        return [(item['id'], item['status']) for item in result['diagnostics']]

    def test_priority_then_id_decides_the_order(self):
        a, b = self.constraint('a', 'look-at', priority=2, failure='warn'), self.constraint('b', 'frame', priority=1)
        c = self.constraint('c', 'focus', priority=2)
        target = box([1, 0, -5])
        results = [self.evaluate(order, lambda _: target) for order in ([a, b, c], [c, b, a])]
        self.assertEqual(results[0], results[1])
        self.assertEqual(self.statuses(results[0]), [('b', 'satisfied'), ('a', 'satisfied'), ('c', 'satisfied')])
        result = results[0]
        np.testing.assert_allclose(np.array(result['view_matrix']) @ result['world_matrix'], np.eye(4), atol=1e-12)
        camera3d_math.validate_evaluated_matrices(result)
        copy = {key: value for key, value in result.items() if key != 'sha256'}
        self.assertEqual(result['sha256'], hashlib.sha256(canonical_bytes(copy)).hexdigest())
        self.refuses('CAMERA_CONSTRAINT_INPUT', self.evaluate, [a, a])

    def test_a_partial_weight_blends_and_is_not_a_failure(self):
        focus = self.constraint('focus', 'focus', weight=.5, distance_range_m=[1, 20])
        result = self.evaluate([focus], lambda _: box([0, 0, -9]))
        self.assertEqual(result['optics']['depth_of_field']['focus_distance_m'], 7)
        entry = result['diagnostics'][0]
        self.assertEqual((entry['status'], entry['details']['holds']), ('blended', False))
        self.assertEqual(entry['details']['measured'], dict(required_m=9, actual_m=7))
        # What cannot be calculated is still refused.
        self.refuses('CAMERA_FOCUS_LIMIT', self.evaluate, [focus], lambda _: box([0, 0, -30]))
        self.refuses('CAMERA_FOCUS_BEHIND', self.evaluate, [focus], lambda _: box([0, 0, 9]))
        frame = self.evaluate([self.constraint('frame', 'frame', weight=.5)], lambda _: box([0, 0, -9]))
        whole = self.evaluate([self.constraint('frame', 'frame')], lambda _: box([0, 0, -9]))
        np.testing.assert_allclose(np.array(frame['world_matrix'])[:3, 3], np.array(whole['world_matrix'])[:3, 3]/2)
        start = compose([0, 0, 8])
        ends = [np.array(self.evaluate([self.constraint('frame', 'frame', weight=weight)], world=start)['world_matrix'])[2, 3]
                for weight in (.25, 1)]
        self.assertAlmostEqual(ends[0], 8*.75+ends[1]*.25)
        self.orthographic(height=1)
        half = self.evaluate([self.constraint('frame', 'frame', weight=.5)])
        self.assertAlmostEqual(half['optics']['projection']['orthographic_height_m'], (1+2.5)/2)

    def test_zero_weight_and_disabled(self):
        unused = [self.constraint('a', 'look-at', weight=0), self.constraint('b', 'look-at', enabled=False)]
        result = self.evaluate(unused, lambda _: self.fail('resolved an unused target'))
        self.assertEqual(self.statuses(result), [('a', 'skipped')])
        np.testing.assert_array_equal(result['world_matrix'], HERE)

    def test_every_full_constraint_is_measured_on_the_finished_camera(self):
        def resolve(reference):
            return box([9, 0, -5]) if reference['id'] == 'other' else box()
        later = self.constraint('z', 'look-at', priority=2, target='other')
        for kind in ('look-at', 'frame', 'focus'):
            first = self.constraint('first', kind)
            report = self.refuses('CAMERA_CONSTRAINT_CONFLICT', self.evaluate, [first, later], resolve)
            self.assertEqual(report['asset'], 'first')
            result = self.evaluate([dict(first, failure='warn'), later], resolve)
            self.assertEqual(self.statuses(result), [('first', 'overridden'), ('z', 'satisfied')])
        result = self.evaluate([self.constraint('a', 'look-at', failure='warn'), later], resolve)
        self.assertAlmostEqual(result['diagnostics'][0]['details']['measured']['aim_error_rad'], math.atan(9/5))
        tilted = self.constraint('tilt', 'horizon', priority=2, up=[1, 1, 0])
        level = self.constraint('level', 'horizon', failure='warn')
        result = self.evaluate([level, tilted])
        self.assertEqual(self.statuses(result), [('level', 'overridden'), ('tilt', 'satisfied')])
        self.assertAlmostEqual(result['diagnostics'][0]['details']['measured']['roll_error_rad'], -math.pi/4)
        self.assertEqual(result['diagnostics'][1]['details']['measured'], dict(roll_error_rad=0))
        upside_down = self.evaluate([level, dict(tilted, up=[0, -1, 0])])
        self.assertEqual(self.statuses(upside_down), [('level', 'overridden'), ('tilt', 'satisfied')])
        self.assertAlmostEqual(abs(upside_down['diagnostics'][0]['details']['measured']['roll_error_rad']), math.pi)

    def test_a_focus_target_that_ends_up_behind_the_camera(self):
        focus = self.constraint('focus', 'focus', failure='warn')
        turn = self.constraint('turn', 'look-at', priority=2, target='back')
        result = self.evaluate([focus, turn], lambda reference: box([0, 0, 5]) if reference['id'] == 'back' else box())
        self.assertEqual(self.statuses(result), [('focus', 'overridden'), ('turn', 'satisfied')])
        self.assertEqual(result['diagnostics'][0]['details']['measured']['code'], 'CAMERA_FOCUS_BEHIND')

    def test_horizon_levels_without_changing_the_aim(self):
        world = compose([1e5, 2, 3], qmul(axis_angle([1, 0, 0], -.4), axis_angle([0, 0, 1], .7)))
        result = np.array(self.evaluate([self.constraint('level', 'horizon')], world=world)['world_matrix'])
        np.testing.assert_allclose(result[:3, 2], world[:3, 2], atol=1e-15)
        self.assertAlmostEqual(result[1, 0], 0)

    def test_a_lens_does_not_focus_inside_its_focal_length(self):
        focus = self.constraint('focus', 'focus', distance_range_m=[.001, 10])
        self.refuses('CAMERA_FOCUS_LIMIT', self.evaluate, [focus], lambda _: box([0, 0, -.05]))
        result = self.evaluate([focus], lambda _: box([0, 0, -.06]))
        self.assertAlmostEqual(result['optics']['depth_of_field']['focus_distance_m'], .06)

    def test_collision_is_checked_where_the_camera_ends(self):
        collision = self.constraint('body', 'collision', priority=0)
        frame = self.constraint('frame', 'frame', priority=1)
        self.refuses('CAMERA_COLLISION_UNAVAILABLE', self.evaluate, [collision])
        seen = []
        def wall(world, radius):
            seen.append((float(world[2, 3]), radius))
            return dict(clear=bool(world[2, 3]+radius < 1))
        self.assertEqual(self.statuses(self.evaluate([collision], collision=wall)), [('body', 'satisfied')])
        self.refuses('CAMERA_COLLISION', self.evaluate, [collision, frame], collision=wall)
        self.assertGreater(seen[-1][0], 1)
        for weight in (1, .5):
            result = self.evaluate([dict(collision, failure='warn', weight=weight), frame], collision=wall)
            self.assertEqual(self.statuses(result), [('body', 'unsatisfied'), ('frame', 'satisfied')])
        for bad in (None, {}, dict(clear=1), dict(clear=True, where=object())):
            with self.assertRaises(RigError):
                self.evaluate([collision], collision=lambda world, radius: bad)

    def test_failed_targets_keep_the_camera_and_follow_the_policy(self):
        def missing(reference):
            raise ValueError('no such target')
        aim = self.constraint('aim', 'look-at')
        self.assertIn('Constraint aim: no such target', self.refuses('CAMERA_TARGET', self.evaluate, [aim], missing)['message'])
        self.refuses('CAMERA_CONSTRAINT_INPUT', self.evaluate, [aim], lambda _: None)
        result = self.evaluate([dict(aim, failure='warn')], missing)
        self.assertEqual(self.statuses(result), [('aim', 'unsatisfied')])
        np.testing.assert_array_equal(result['world_matrix'], HERE)

    def test_bad_constraint_input(self):
        good = self.constraint('a', 'look-at')
        for constraints in (None, [None], [{}], [dict(good, weight=2)], [dict(good, up=[0, 0, 0])], [good]*129,
                            [dict(good, extra=1)]):
            self.refuses('CAMERA_CONSTRAINT_INPUT', self.evaluate, constraints)


class SceneTargetTests(CodedErrors):
    def setUp(self):
        super().setUp()
        self.scene = json.loads((ROOT/'examples/scene3d-contracts/example-scene.json').read_text())
        root, actor = node('root'), node('actor', parent='root')
        root['transform'].update(translation=[4, 0, 0], scale=[2, 2, 2])
        actor['transform']['translation'] = [0, 1, -5]
        actor['bounds'] = dict(minimum=[-1, -1, -1], maximum=[1, 1, 1])
        self.scene.update(nodes=[root, actor], roots=['root'], cameras=[], lights=[], dependencies=[])
        self.targets = SceneTargets.from_scene(self.scene)
        self.target = dict(self.docs['target'], scene=self.targets.reference)

    def rig(self):
        skeleton = skeleton_from_heads([dict(id='spine', parent=None, head=[0, 0, 0], tail=[0, 1, 0], role='root')])
        pose = neutral_pose(skeleton)
        pose['bones']['spine'] = dict(translation=[0, 3, 0])
        eye = dict(id='eye', bone='spine', transform=dict(translation=[0, .5, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
        return RigAsset(dict(skeleton=skeleton, attachments=[eye]), Geometry([])), pose

    def test_position_offset_and_bounds_in_the_world(self):
        result = self.targets.resolve(self.target)       # 1 m up in the scaled space of the node
        np.testing.assert_allclose(result['position'], [4, 4, -10])
        self.assertEqual(result['bounds'], dict(minimum=[2, 0, -12], maximum=[6, 4, -8]))
        np.testing.assert_allclose(self.targets.resolve(dict(self.target, space='world'))['position'], [4, 3, -10])
        self.scene['nodes'][0]['transform']['translation'][0] = 50
        self.assertEqual(self.targets.resolve(self.target), result)

    def test_a_group_has_the_bounds_of_its_children(self):
        for targets in (self.targets, SceneTargets.from_graph(SceneGraph(self.scene))):
            group = targets.resolve(dict(self.target, node='root'))
            self.assertEqual(group['bounds'], dict(minimum=[2, 0, -12], maximum=[6, 4, -8]))

    def test_the_exact_scene_is_required(self):
        other = dict(self.target, scene=dict(self.targets.reference, sha256='a'*64))
        self.refuses('CAMERA_TARGET_SCENE', self.targets.resolve, other)
        self.refuses('CAMERA_TARGET_MISSING', self.targets.resolve, dict(self.target, node='missing'))
        self.refuses('CAMERA_TARGET_INPUT', self.targets.resolve, dict(self.target, node=5))
        self.refuses('CAMERA_TARGET_INPUT', self.targets.resolve, None)
        payload = json.dumps(self.scene, indent=2).encode()
        reference = SceneTargets.from_scene(self.scene, scene_bytes=payload).reference
        self.assertEqual(reference['sha256'], hashlib.sha256(payload).hexdigest())
        self.refuses('CAMERA_TARGET_SCENE', SceneTargets.from_scene, self.scene, scene_bytes=b'{}')
        self.refuses('CAMERA_TARGET_INPUT', SceneTargets.from_scene, self.scene, scene_bytes='{}')

    def test_bones_and_sockets_come_from_the_posed_rig(self):
        targets = SceneTargets.from_scene(self.scene, rigs=dict(actor=self.rig()))
        bone = dict(self.target, space='bone', attachment='spine', offset_m=[0, 0, 0])
        np.testing.assert_allclose(targets.resolve(bone)['position'], [4, 8, -10])
        socket = dict(bone, space='socket', attachment='eye')
        np.testing.assert_allclose(targets.resolve(socket)['position'], [4, 9, -10])
        # The box of the whole node is not the box of its hand or head.
        self.refuses('CAMERA_TARGET_BOUNDS', frame_subject, HERE, self.optics, self.render, [targets.resolve(bone)])
        for missing in (dict(bone, attachment='absent'), dict(socket, attachment='absent'), dict(bone, node='root')):
            self.refuses('CAMERA_TARGET_MISSING', targets.resolve, missing)
        for rigs in (dict(nobody=self.rig()), dict(actor=self.rig()[0]), dict(actor=('rig', None)), []):
            self.refuses('CAMERA_TARGET_INPUT', SceneTargets.from_scene, self.scene, rigs=rigs)

    def test_evaluated_states_are_checked(self):
        states = SceneGraph(self.scene).evaluate_base()
        for change in (dict(world_matrix=None), dict(world_matrix=[[1]]), dict(world_matrix=np.full((4, 4), math.nan).tolist()),
                       dict(world_bounds=[]), dict(world_bounds=dict(minimum=[1]*3, maximum=[0]*3))):
            self.refuses('CAMERA_TARGET_INPUT', SceneTargets, self.scene, dict(states, actor=dict(states['actor'], **change)))
        for incomplete in (dict(actor=states['actor']), dict(states, actor=None), dict(states, actor={})):
            self.refuses('CAMERA_TARGET_INPUT', SceneTargets, self.scene, incomplete)
        # The bind pose of a playing clip is not where the mesh is.
        stale = dict(states, actor=dict(states['actor'], native_bounds_evaluated=False))
        self.assertIsNone(SceneTargets(self.scene, stale).resolve(self.target)['bounds'])

    def test_from_files_to_a_finished_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'project'
            project = build_example(root)
            payload = (root/'example-scene.json').read_bytes()
            scene = dict(id='example-scene', version='1.0.0', kind='scene3d-scene', path='example-scene.json',
                         sha256=hashlib.sha256(payload).hexdigest())
            resources = [scene]
            def write(document):
                raw = canonical_bytes(document)
                (root/(document['id']+'.json')).write_bytes(raw)
                resources.append(dict(id=document['id'], version='1.0.0', kind=document['kind'], path=document['id']+'.json',
                                      sha256=hashlib.sha256(raw).hexdigest()))
                return resources[-1]
            triangle = write(dict(self.target, id='triangle-target', scene=scene, node='mesh', offset_m=[0, 0, 0]))
            constraints = []
            for priority, kind in enumerate(('frame', 'focus')):
                constraints.append(dict(self.constraint(kind, kind, priority=priority), targets=[triangle]))
                write(constraints[-1])
            documents = load_registry(root, dict(self.docs['registry'], resources=resources))
            evaluation = evaluate_scene(project, 'example-scene', 'example-shot', 12, source_root=root)
            targets = SceneTargets(project['documents']['example-scene.json'], evaluation['nodes'],
                                   scene_path='example-scene.json', scene_bytes=payload)
            start = evaluation['nodes']['camera']['world_matrix']
            result = self.evaluate(constraints, targets.resolver(documents), world=start)
            self.assertEqual(self.statuses(result), [('frame', 'satisfied'), ('focus', 'satisfied')])
            seen = pictures(result['world_matrix'], self.optics, self.render, result['targets'])
            self.assertTrue(np.all((seen > .1-1e-9) & (seen < .9+1e-9)))
            self.assertEqual(result['targets'][0]['bounds'], dict(minimum=[2, 0, 0], maximum=[3, 0, 1]))
            self.refuses('CAMERA_TARGET_MISSING', self.evaluate, constraints, targets.resolver({}), world=start)

    statuses = ConstraintDocumentTests.statuses

    def test_an_animated_scene_needs_its_frame(self):
        reference = dict(id='clip', version='1.0.0', path='clip.json', sha256='b'*64, kind='scene3d-animation')
        self.scene['nodes'][1]['animation_bindings'] = [dict(target='actor', clip=reference, start_frame=0, end_frame=24,
                                                             speed=1, loop=False)]
        self.scene['dependencies'] = [reference]
        self.refuses('CAMERA_TARGET_INPUT', SceneTargets.from_scene, self.scene)


if __name__ == '__main__':
    unittest.main()
