import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from vfx_godrays_blender import blocker_intersects_frustum


class SchemaMathGateTests(unittest.TestCase):
    def test_schema_math_registers_merged_suites_once(self):
        from test_rig_gate import GROUPS
        for suite in ('test_rig_godray_placement.py',
                      'test_rig_camera3d_shifted_orthographic_rays.py',
                      'test_rig_cinematics3d_masked_grade_composite.py',
                      'test_rig_terrain_drainage_confluence_regression.py',
                      'test_rig_editor3d_commands.py',
                      'test_rig_vfx_volumetrics_acceptance.py',
                      'test_rig_robotics_mjcf_sdf.py'):
            with self.subTest(suite=suite):
                self.assertEqual(GROUPS['schema-math'].count(suite), 1)
                self.assertEqual(sum(files.count(suite) for files in GROUPS.values()), 1)

    def test_gate_includes_gobo_and_stereo_suites_once(self):
        from test_rig_gate import GROUPS
        for suite in ('test_rig_godray_placement.py', 'test_rig_camera3d_vr360_acceptance.py'):
            with self.subTest(suite=suite):
                self.assertEqual(GROUPS['schema-math'].count(suite), 1)

    def test_merge_keeps_gobo_and_jpeg_work_in_their_gates(self):
        from test_rig_gate import GROUPS
        for group, suite in (('schema-math', 'test_rig_godray_placement.py'),
                             ('skinning', 'test_rig_jpeg_work.py')):
            with self.subTest(suite=suite):
                self.assertEqual(GROUPS[group].count(suite), 1)
                self.assertEqual(sum(files.count(suite) for files in GROUPS.values()), 1)


class BlockerPlacementTests(unittest.TestCase):
    def setUp(self):
        self.world = np.eye(4)
        # Camera3D OpenGL perspective, 90-degree square field, near 1, far 10.
        self.projection = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                                    [0, 0, -11/9, -20/9], [0, 0, -1, 0]])

    def intersects(self, center, u, v, world=None):
        return blocker_intersects_frustum(center, u, v,
                                          self.world if world is None else world,
                                          self.projection)

    def test_inside_outside_and_boundary(self):
        self.assertTrue(self.intersects([0, 0, -2], [0.2, 0, 0], [0, 0.2, 0]))
        self.assertFalse(self.intersects([10, 0, -2], [1, 0, 0], [0, 1, 0]))
        self.assertTrue(self.intersects([3, 0, -2], [1, 0, 0], [0, 0.5, 0]))
        self.assertFalse(self.intersects([3.001, 0, -2], [1, 0, 0], [0, 0.5, 0]))
        self.assertFalse(self.intersects([0, 0, 2], [1, 0, 0], [0, 1, 0]))

    def test_crossing_and_enclosing_with_all_corners_outside(self):
        self.assertTrue(self.intersects([0, 0, -2], [4, 0, 0], [0, .25, 0]))
        self.assertTrue(self.intersects([0, 0, -2], [4, 0, 0], [0, 4, 0]))

    def test_extreme_half_edge_lengths(self):
        for length in (math.ulp(0.), 1e-170, 1e155, sys.float_info.max):
            u, v = [length, 0, 0], [0, 1, 0]
            for first, second in ((u, v), (v, u)):
                with self.subTest(length=length, first=first):
                    self.assertTrue(self.intersects([0, 0, -2], first, second))
                    self.assertEqual(self.intersects([4, 0, -2], first, second), length > 2)

        # Scaling each edge independently must preserve the angle test.
        u = [1e155, 1e155, 0]
        self.assertTrue(self.intersects([0, 0, -2], u, [1e-170, -1e-170, 0]))
        with self.assertRaisesRegex(ValueError, 'nonzero and perpendicular'):
            self.intersects([0, 0, -2], u, [1e-170, 0, 0])

        # Adding the center and half-edge can exceed the float range.
        for x, expected in ((1e308, True), (sys.float_info.max, False)):
            with self.subTest(x=x):
                self.assertEqual(self.intersects([x, 0, -2], [1e308, 0, 0],
                                                 [0, 1, 0]), expected)

        # Rotating two finite half-edges can also push camera-space corners
        # beyond the float range.
        length = sys.float_info.max
        diagonal = math.sqrt(.5)
        self.world[:2, :2] = [[diagonal, -diagonal], [diagonal, diagonal]]
        for z, expected in ((-2, True), (-11, False)):
            with self.subTest(z=z):
                self.assertEqual(self.intersects([0, 0, z], [length, 0, 0],
                                                 [0, length, 0]), expected)

    def test_extreme_projected_coordinates(self):
        # Every camera-space corner fits in a float, but the two terms of
        # the shifted projection add to more than the float range.
        self.projection = np.array([[1.75, 0, -1.5, 0], [0, 1, 0, 0],
                                    [0, 0, -17/15, -8/15], [0, 0, -1, 0]])
        length = sys.float_info.max
        self.assertFalse(self.intersects([length / 2, 0, -length], [length / 4, 0, 0],
                                         [0, 1, 0]))

    def test_clipped_corner_contact_and_gap(self):
        # The inner edge 64x + y = 128 * aspect + 2 touches only the
        # top right corner. At aspect 5 the stored x coefficient rounds up.
        for aspect in (1, 5):
            projection = self.projection.copy()
            projection[0, 0] = 1 / aspect
            for scale in (1., 1e-12, 1e12):
                for length in (133., 2.0 ** 40):
                    u = [-length / 64, length, 0]
                    v = [1, 1/64, 0]
                    for gap in (0., 1e-9):
                        with self.subTest(aspect=aspect, scale=scale, length=length, gap=gap):
                            center = [2 * aspect + 1.03125, 1/64 + gap, -2]
                            self.assertEqual(blocker_intersects_frustum(
                                center, u, v, self.world, projection * scale), gap == 0)

    def test_near_plane_crossing_and_far_rejection(self):
        self.assertTrue(self.intersects([0, 0, -1], [0.2, 0, 0], [0, 0.2, 0.5]))
        self.assertFalse(self.intersects([0, 0, -.4], [.2, 0, 0], [0, .2, 0]))
        self.assertFalse(self.intersects([0, 0, -11], [.2, 0, 0], [0, .2, 0]))

    def test_depth_plane_roundoff_and_real_gaps(self):
        # Near 1 and far 100 yield a small negative distance at near contact.
        projection = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                               [0, 0, -101/99, -200/99], [0, 0, -1, 0]])
        for scale in (1e-12, 1.0, 1e12):
            self.projection = projection * scale
            for depth, expected in ((-1, True), (-100, True),
                                    (-1 + 1e-9, False), (-100 - 1e-9, False)):
                with self.subTest(scale=scale, depth=depth):
                    self.assertEqual(self.intersects([0, 0, depth], [.2, 0, 0],
                                                     [0, .2, 0]), expected)

    def test_near_contact_and_gap_at_extreme_projection_scales(self):
        near, far = .01, 1000.
        projection = self.projection.copy()
        projection[2] = [0, 0, -(far + near)/(far - near), -2*far*near/(far - near)]
        # At small scales the depth offset is subnormal. At the large
        # scale both depth rows are finite but their sum overflows a float.
        for scale in (1., 6e-308, 1e-308, 1e308):
            self.projection = projection * scale
            for gap in (0., 1e-12):
                with self.subTest(scale=scale, gap=gap):
                    self.assertEqual(self.intersects([0, 0, -near + gap], [.001, 0, 0],
                                                     [0, .001, 0]), gap == 0)

        # At this scale rounding in the stored depth offset alone spans
        # the gap. The original clips still distinguish the two cases.
        for gap in (0., 1e-12):
            args = ([0, 0, -near + gap], [.001, 0, 0], [0, .001, 0],
                    self.world, projection * 1e-312)
            with self.assertRaisesRegex(ValueError, 'ambiguous depth'):
                blocker_intersects_frustum(*args)
            self.assertEqual(blocker_intersects_frustum(
                *args, clip_distances=(near, far)), gap == 0)

    def test_subnormal_scaling_compounds_depth_roundoff(self):
        # Rounding the depth coefficient and then scaling it can move
        # the far plane in either direction.
        for near, far, scale, depth, expected in (
                (.001, 500000., 5e-310, 500000.005, False),
                (.01, 100., 4e-309, 100., True)):
            projection = self.projection.copy()
            projection[2] = [0, 0, -(far + near)/(far - near), -2*far*near/(far - near)]
            args = ([0, 0, -depth], [1, 0, 0], [0, 1, 0], self.world, projection * scale)
            with self.subTest(depth=depth):
                self.assertEqual(blocker_intersects_frustum(
                    *args, clip_distances=(near, far)), expected)
                with self.assertRaisesRegex(ValueError, 'ambiguous depth'):
                    blocker_intersects_frustum(*args)

    def test_projection_rank_preserves_subnormal_depth_offset(self):
        # Dividing by four to normalize the focal entries erases -2*near.
        near = math.ulp(0.)
        projection = np.array([[2., 0, 0, 0], [0, 2, 0, 0],
                               [0, 0, -1, -2*near], [0, 0, -1, 0]])
        self.assertTrue(blocker_intersects_frustum(
            [0, 0, -.5], [.1, 0, 0], [0, .1, 0], self.world, projection,
            clip_distances=(near, 1.)))

    def test_projection_rank_preserves_small_orthographic_scale(self):
        # A narrow depth range can erase the lateral coefficients
        # of a wide orthographic projection.
        far = math.nextafter(1., math.inf)
        projection = np.diag([2e-308, 2e-308, -2/(far - 1), 1.])
        projection[2, 3] = -(far + 1)/(far - 1)
        self.assertTrue(blocker_intersects_frustum(
            [0, 0, -1], [1, 0, 0], [0, 1, 0], self.world, projection,
            clip_distances=(1., far)))

    def test_subnormal_orthographic_side_coefficient(self):
        # The stored 1/400 scale rounds up, moving both side planes inward.
        projection = np.diag([1/400, 1/400, -2/9, 1.])
        projection[2, 3] = -11/9
        self.projection = projection * 1e-307
        for gap in (0., 1e-9):
            with self.subTest(gap=gap):
                self.assertEqual(self.intersects([401 + gap, 0, -2], [1, 0, 0],
                                                 [0, 1, 0]), gap == 0)

    def test_exact_side_contact_and_gap_at_subnormal_scale(self):
        # Near 1, far 3. All coefficients and ratios survive both scales
        # exactly, even when a half-step is 1/32 of the lateral coefficient.
        projection = np.array([[1., 0, 0, 0], [0, 1, 0, 0],
                               [0, 0, -2, -3], [0, 0, -1, 0]])
        for scale in (1., 2.**-1070):
            self.projection = projection * scale
            for axis in (0, 1):
                for sign in (-1, 1):
                    for gap in (0., 1/32):
                        with self.subTest(scale=scale, axis=axis, sign=sign, gap=gap):
                            center = [0, 0, -2]
                            center[axis] = sign * (3 + gap)
                            self.assertEqual(self.intersects(
                                center, [1, 0, 0], [0, 1, 0]), gap == 0)

    def test_subnormal_shift_cannot_expand_orthographic_side(self):
        # A unit shift puts the right plane at x=0. Rounding the offset
        # alone must not make positive x visible.
        projection = np.diag([1., 1., -1., 1.])
        projection[0, 3] = 1
        projection[2, 3] = -2
        for scale in (1., 2.**-1070):
            for gap in (0., 1/32):
                with self.subTest(scale=scale, gap=gap):
                    self.assertEqual(blocker_intersects_frustum(
                        [1 + gap, 0, -2], [1, 0, 0], [0, 1, 0], self.world,
                        projection * scale, clip_distances=(1, 3)), gap == 0)

    def test_extreme_clip_ranges_contact_and_gap(self):
        # Each case gives depth, expected intersection and whether the
        # projection alone leaves the result ambiguous.
        for near, far, cases in (
                (1., 1.01, [(1., True, False), (1. - 1e-12, False, False)]),
                (.001, 100000., [(100000., True, True), (100000.001, False, True),
                                 (100000.005, False, False)])):
            projection = np.eye(4)
            projection[2] = [0, 0, -(far + near)/(far - near), -2*far*near/(far - near)]
            projection[3] = [0, 0, -1, 0]
            for scale in (1e-12, 1., 1e12):
                self.projection = projection * scale
                for depth, expected, ambiguous in cases:
                    with self.subTest(near=near, far=far, scale=scale, depth=depth):
                        args = ([0, 0, -depth], [.2, 0, 0], [0, .2, 0],
                                self.world, self.projection)
                        self.assertEqual(blocker_intersects_frustum(
                            *args, clip_distances=(near, far)), expected)
                        if ambiguous:
                            with self.assertRaisesRegex(ValueError, 'ambiguous depth'):
                                blocker_intersects_frustum(*args)
                        else:
                            self.assertEqual(blocker_intersects_frustum(*args), expected)

    def test_translated_side_miss_rules_out_ambiguous_depth(self):
        near, far = .01, 1000.
        self.projection[2] = [0, 0, -(far + near)/(far - near), -2*far*near/(far - near)]
        self.world[1, 3] = .1
        u, v = [1, 0, 0], [0, 1, 0]
        # Only Y changes in decimal. The wider retry reaches the uncertain
        # far plane, but both representations miss the right plane by 1 nm.
        self.assertFalse(self.intersects([1001.000000001, 0, -far], u, v))
        with self.assertRaisesRegex(ValueError, 'ambiguous depth'):
            self.intersects([1001, 0, -far], u, v)

        # Conversely, the decimal edge is on the right plane. Only the
        # smaller stored gap is close enough for depth to matter.
        self.world[:3, 3] = [1e9, 0, 0]
        self.assertFalse(self.intersects([1e9 + 1001.1, 0, -far], [1.1, 0, 0], v))
        self.world[0, 3] = 1e5
        with self.assertRaisesRegex(ValueError, 'ambiguous depth'):
            self.intersects([1e5 + 1001.1, 0, -far], [1.1, 0, 0], v)

    def test_decimal_overlap_resolves_ambiguous_near_contact(self):
        self.world[2, 3] = 10000
        near, far = 10000 - 9999.95, 1000.
        self.projection = np.eye(4)
        self.projection[2] = [0, 0, -2/(far-near), -(far+near)/(far-near)]
        u, v = [.125, 0, -.125], [0, .5, 0]
        # The right plane cuts the tilted rectangle at the stored near
        # depth. The decimal depth of .05 is about 7e-13 m farther in,
        # and widening the stored side cut also gives definite overlap.
        self.assertTrue(self.intersects([1, 0, 9999.95], u, v))

    def test_translated_orthographic_miss_rules_out_ambiguous_depth(self):
        near, far = .01, 1000.
        self.projection = np.eye(4)
        self.projection[2] = [0, 0, -2/(far-near), -(far+near)/(far-near)]
        self.world[0, 3] = .1
        self.assertFalse(self.intersects([0, -2 - 1e-12, -near], [1, 0, 0], [0, 1, 0]))

    def test_rounded_far_plane_is_independent_of_edge_direction(self):
        near, far = 1e-8, 1e9
        self.projection[2] = [0, 0, -(far + near)/(far - near), -2*far*near/(far - near)]
        # The z coefficient rounds to -1. All corners tie on far distance,
        # but only the edge at depth 1 proves an intersection.
        center = [0, 0, -500000000]
        for direction in (1, -1):
            with self.subTest(direction=direction):
                self.assertTrue(self.intersects(
                    center, [0, 0, direction * 499999999], [0, .1, 0]))

        # If the shallow edge is clipped away, depth is still ambiguous.
        with self.assertRaisesRegex(ValueError, 'ambiguous depth'):
            self.intersects([1e8, 0, -500000000], [0, 0, -499999999], [0, .1, 0])

    def test_ambiguous_orthographic_near_plane(self):
        near, far = .001, 100000.
        projection = np.eye(4)
        projection[2] = [0, 0, -2/(far-near), -(far+near)/(far-near)]
        for gap in (0., 1e-11):
            args = ([0, 0, -near + gap], [.2, 0, 0], [0, .2, 0], self.world, projection)
            with self.assertRaisesRegex(ValueError, 'ambiguous depth'):
                blocker_intersects_frustum(*args)
            self.assertEqual(blocker_intersects_frustum(
                *args, clip_distances=(near, far)), gap == 0)

        # An uncertain endpoint does not make a clear crossing ambiguous.
        self.assertTrue(blocker_intersects_frustum(
            [0, 0, -near - .1], [.2, 0, 0], [0, .2, .1], self.world, projection))

    def test_invalid_clip_distances(self):
        for clips in ((1, 11), (10, 1), (0, 10), (1, math.inf), (1,)):
            with self.subTest(clips=clips), self.assertRaises(ValueError):
                blocker_intersects_frustum([0, 0, -2], [.2, 0, 0], [0, .2, 0],
                                           self.world, self.projection, clip_distances=clips)

    def test_translated_rotated_camera(self):
        angle = math.pi / 2
        world = np.array([[math.cos(angle), 0, math.sin(angle), 5],
                          [0, 1, 0, 2], [-math.sin(angle), 0, math.cos(angle), 3],
                          [0, 0, 0, 1]])
        def point(p):
            return (world @ np.r_[p, 1])[:3]
        def direction(p):
            return world[:3, :3] @ p
        self.assertTrue(self.intersects(point([0, 0, -2]), direction([1, 0, 0]), direction([0, 1, 0]), world))
        self.assertFalse(self.intersects(point([8, 0, -2]), direction([1, 0, 0]), direction([0, 1, 0]), world))

    def test_rotated_long_edge_contact_and_gap(self):
        self.world[:2, :2] = [[.6, -.8], [.8, .6]]
        projection = np.diag([2/2.4, 2/4, -2/9, 1.])
        projection[2, 3] = -11/9
        # The nearest edge at world x=2 maps to (1.2, -1.6) on the right plane.
        for scale in (1e-12, 1., 1e12):
            self.projection = projection * scale
            for gap in (0., 1e-12):
                with self.subTest(scale=scale, gap=gap):
                    self.assertEqual(self.intersects([4095 + gap, 0, -2], [4093, 0, 0],
                                                     [0, 0, .25]), gap == 0)

    def test_translated_long_edge_contact_and_gap(self):
        # The farthest visible depth is 1.1. Subtracting the camera position
        # at the center first can round 4096.1 up and lose the contact at z=0.
        near, far = 1., 1.1
        self.projection[2] = [0, 0, -(far + near)/(far - near), -2*far*near/(far - near)]
        for gap in (0., 1e-12):
            with self.subTest(gap=gap):
                self.world[2, 3] = far + gap
                self.assertEqual(blocker_intersects_frustum(
                    [0, 0, -4095], [.25, 0, 0], [0, 0, 4095], self.world,
                    self.projection, clip_distances=(near, far)), gap == 0)

    def test_translated_camera_near_contact_and_gap(self):
        world = np.eye(4)
        world[2, 3] = 57
        for depth, expected in ((56, True), (56 + 1e-9, False)):
            with self.subTest(depth=depth):
                self.assertEqual(self.intersects([0, 0, depth], [.2, 0, 0],
                                                 [0, .2, 0], world), expected)

    def test_large_translation_preserves_contact_and_gaps(self):
        # At 1e16 the spacing is 2 m. These center offsets are exact and
        # the half-edges are independent of the precision of world positions.
        for axis, offset, reach in ((0, 4, 2), (0, -4, 2), (1, 4, 2), (1, -4, 2),
                                    (2, 0, 1), (2, -12, 2)):
            self.world[:3, 3] = 0
            self.world[axis, 3] = 1e16
            center = [0, 0, -2]
            center[axis] = 1e16 + offset
            v = np.eye(3)[0 if axis == 1 else 1] * .5
            for clips in (None, (1, 10)):
                for extent in (reach, reach - 2e-13, .5):
                    with self.subTest(axis=axis, offset=offset, clips=clips, extent=extent):
                        u = np.eye(3)[axis] * extent
                        self.assertEqual(blocker_intersects_frustum(
                            center, u, v, self.world, self.projection,
                            clip_distances=clips), extent == reach)

        # The shortest decimal for this exact integer rounds the offset
        # from 32 to 30. It must not move the edge through the right plane.
        self.world[:3, 3] = [1e17, 0, 0]
        self.assertFalse(self.intersects([1e17 + 32, 0, -2], [30 - 2e-13, 0, 0],
                                         [0, .5, 0]))

    def test_fractional_contact_after_translation(self):
        near, far = .01, 100
        projection = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                               [0, 0, -(far + near)/(far - near),
                                -2*far*near/(far - near)], [0, 0, -1, 0]])
        u, v = [.002, 0, 0], [0, .002, 0]
        for scale in (1e-12, 1., 1e12):
            self.projection = projection * scale
            for gap in (0., 1e-12):
                with self.subTest(scale=scale, gap=gap, plane='near'):
                    self.world[:3, 3] = [0, 0, 57]
                    self.assertEqual(self.intersects([0, 0, 56.99 + gap], u, v), gap == 0)
                with self.subTest(scale=scale, gap=gap, plane='rotated near'):
                    world = np.array([[0, 0, 1, 57], [0, 1, 0, 0],
                                      [-1, 0, 0, 0], [0, 0, 0, 1]])
                    self.assertEqual(self.intersects([56.99 + gap, 0, 0],
                                                     [0, 0, -.002], v, world), gap == 0)
                with self.subTest(scale=scale, gap=gap, plane='right'):
                    self.world[:3, 3] = [57, 0, 0]
                    self.assertEqual(self.intersects([57.042 + gap, 0, -.04], u, v), gap == 0)

            # Although the printed coordinates differ by .01, the stored
            # positions put the blocker more than 9e-9 m short of the near plane.
            with self.subTest(scale=scale, plane='near', translation=1e9):
                self.world[:3, 3] = [0, 0, 1e9]
                self.assertFalse(self.intersects([0, 0, 999999999.99], u, v))

    def test_orthographic_projection(self):
        self.projection = np.diag([0.5, 0.5, -2/9, 1.0])
        self.projection[2, 3] = -11/9
        self.assertTrue(self.intersects([0, 0, -2], [3, 0, 0], [0, 3, 0]))
        self.assertFalse(self.intersects([4, 0, -2], [1, 0, 0], [0, 1, 0]))

    def test_invalid_geometry_and_matrices(self):
        for center, u, v in [([0, 0, -2], [0, 0, 0], [0, 1, 0]),
                             ([0, 0, -2], [1, 0, 0], [1, 1, 0]),
                             ([0, 0, float('nan')], [1, 0, 0], [0, 1, 0]),
                             ([0, 0], [1, 0, 0], [0, 1, 0])]:
            with self.subTest(center=center, u=u, v=v), self.assertRaises(ValueError):
                self.intersects(center, u, v)
        with self.assertRaises(ValueError):
            self.intersects([0, 0, -2], [1, 0, 0], [0, 1, 0], np.zeros((4, 4)))
        self.projection = np.zeros((4, 4))
        with self.assertRaises(ValueError):
            self.intersects([0, 0, -2], [1, 0, 0], [0, 1, 0])


if __name__ == '__main__':
    unittest.main()
