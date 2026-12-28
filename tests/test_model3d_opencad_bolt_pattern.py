"""Plane-based pattern expansion; distances are in metres."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_bolt_pattern import expand_pattern


class BoltPatternTests(unittest.TestCase):
    def test_tangent_grid_translated_to_start_at_origin(self):
        for axis in (0, 1):
            plane = {'center': (5, 0, 0) if axis == 0 else (0, 5, 0),
                     'normal': (0, 0, 1), 'reference': (1, 0, 0)}
            grid = {'type': 'rect_grid', 'columns': 1001 if axis == 0 else 1,
                    'rows': 1001 if axis == 1 else 1, 'clearance_diameter': .01,
                    'pitch_x': .01 if axis == 0 else 0, 'pitch_y': .01 if axis == 1 else 0}
            with self.subTest(axis=axis):
                placements = expand_pattern(grid, plane)
                self.assertEqual(len(placements), 1001)
                self.assertEqual(placements[0]['center'], (0, 0, 0))
                self.assertAlmostEqual(placements[1]['center'][axis], .01, delta=math.ulp(5.))
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    expand_pattern({**grid, 'clearance_diameter': math.nextafter(.01, 1.)}, plane)

    def setUp(self):
        self.plane = {'center': (0.1, -0.2, 0.3),
                      'normal': (0, 1, 1), 'reference': (1, 0, 0)}

    def test_oblique_circle_frames(self):
        pattern = {'type': 'bolt_circle', 'count': 6, 'pitch_diameter': .04,
                   'clearance_diameter': .004}
        placements = expand_pattern(pattern, self.plane)
        self.assertEqual(len(placements), 6)
        n = (0, 2**-.5, 2**-.5)
        y = (0, 2**-.5, -2**-.5)
        for i, item in enumerate(placements):
            angle = 2 * math.pi * i / 6
            expected = (0.1 + .02 * math.cos(angle),
                        -.2 + .02 * math.sin(angle) * y[1],
                        .3 + .02 * math.sin(angle) * y[2])
            delta = [a-b for a, b in zip(item['center'], self.plane['center'])]
            self.assertAlmostEqual(math.hypot(*delta), .02, delta=1e-5)
            for a, b in zip(item['center'], expected):
                self.assertAlmostEqual(a, b, delta=1e-5)
            for actual, target in zip(item['z_axis'], n):
                self.assertAlmostEqual(actual, target, delta=1e-5)
            for actual, target in zip(item['x_axis'], (1, 0, 0)):
                self.assertAlmostEqual(actual, target, delta=1e-5)
            for actual, target in zip(item['y_axis'], y):
                self.assertAlmostEqual(actual, target, delta=1e-5)
        self.assertEqual(placements, expand_pattern(pattern, self.plane))

    def test_centered_grid_and_single_row(self):
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        pattern = {'type': 'rect_grid', 'columns': 3, 'rows': 2,
                   'pitch_x': .01, 'pitch_y': .02, 'clearance_diameter': .004}
        centers = [p['center'] for p in expand_pattern(pattern, plane)]
        self.assertEqual(centers, [(-.01, -.01, 0.), (0., -.01, 0.), (.01, -.01, 0.),
                                   (-.01, .01, 0.), (0., .01, 0.), (.01, .01, 0.)])
        pattern.update(rows=1, pitch_y=0)
        self.assertEqual([p['center'] for p in expand_pattern(pattern, plane)],
                         [(-.01, 0., 0.), (0., 0., 0.), (.01, 0., 0.)])

    def test_invalid_inputs(self):
        base = {'type': 'bolt_circle', 'count': 6, 'pitch_diameter': .04,
                'clearance_diameter': .004}
        for change in ({'pitch_diameter': 0}, {'pitch_diameter': float('nan')},
                       {'clearance_diameter': .021}, {'count': 0}, {'count': True},
                       {'count': 10001}, {'count': 1.5}, {'type': 'other'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                expand_pattern({**base, **change}, self.plane)
        for change in ({'normal': (0, 0, 0)}, {'reference': (0, 1, 1)},
                       {'center': (float('inf'), 0, 0)}, {'reference': (1, 1, 0)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                expand_pattern(base, {**self.plane, **change})
        for change in ({'pitch_x': 0}, {'pitch_x': .003}, {'rows': 0},
                       {'columns': 10001}, {'pitch_y': float('inf')}):
            grid = {'type': 'rect_grid', 'columns': 2, 'rows': 2,
                    'pitch_x': .01, 'pitch_y': .01, 'clearance_diameter': .004}
            with self.subTest(change=change), self.assertRaises(ValueError):
                expand_pattern({**grid, **change}, self.plane)
        with self.assertRaises(ValueError):
            expand_pattern(base, self.plane, max_instances=5)

    def test_plane_vectors_must_be_ordered_sequences(self):
        pattern = {'type': 'bolt_circle', 'count': 1, 'pitch_diameter': .04,
                   'clearance_diameter': .004}
        for field in ('center', 'normal', 'reference'):
            for value in ('123', b'123', bytearray(b'123'),
                          {'0': 10, '1': 20, '2': 30}, {0, 1, 2}):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    expand_pattern(pattern, {**self.plane, field: value})

    def test_circle_tangency_and_overlap(self):
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        pattern = {'type': 'bolt_circle', 'count': 6, 'pitch_diameter': .04,
                   'clearance_diameter': .02}
        for orientation in (plane, self.plane):
            with self.subTest(plane=orientation):
                self.assertEqual(len(expand_pattern(pattern, orientation)), 6)
                with self.assertRaises(ValueError):
                    expand_pattern({**pattern, 'clearance_diameter': .020000001}, orientation)
        tiny = math.ulp(0.)
        with self.assertRaises(ValueError):
            expand_pattern({**pattern, 'count': 2, 'pitch_diameter': 2 * tiny,
                            'clearance_diameter': 3 * tiny}, plane)

    def test_subnormal_clearance_projection(self):
        tiny = math.ulp(0.)
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 1, 0)}
        circle = {'type': 'bolt_circle', 'count': 2, 'pitch_diameter': 6 * tiny,
                  'clearance_diameter': 6 * tiny}
        grid = {'type': 'rect_grid', 'columns': 3, 'rows': 1,
                'pitch_x': 6 * tiny, 'pitch_y': 0, 'clearance_diameter': 6 * tiny}
        # Both gaps round to (4, 4, 0) in units of tiny, shorter than six.
        for pattern in (circle, grid):
            with self.subTest(kind=pattern['type']), self.assertRaisesRegex(ValueError, 'clearance'):
                expand_pattern(pattern, plane)
        # A large common translation must cancel before scaling up the gap.
        aligned = {**plane, 'reference': (1, 0, 0), 'center': (0, 0, 1e308)}
        centers = [p['center'] for p in expand_pattern(circle, aligned)]
        self.assertEqual(centers, [(3 * tiny, 0, 1e308), (-3 * tiny, 0, 1e308)])

    def test_subnormal_clearance_tolerance_cannot_round_up(self):
        # The rounded gap loses one unit, almost twice the permitted one ppm.
        diameter = 500001 * math.ulp(0.)
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        circle = {'type': 'bolt_circle', 'count': 2, 'pitch_diameter': diameter,
                  'clearance_diameter': diameter}
        with self.assertRaisesRegex(ValueError, 'clearance'):
            expand_pattern(circle, plane)

    def test_subnormal_projection_must_preserve_offsets(self):
        tiny = math.ulp(0.)
        plane = {'center': (0, 0, 0), 'normal': (1, 2, 0), 'reference': (2, -1, 0)}
        circle = {'type': 'bolt_circle', 'count': 2, 'pitch_diameter': 2 * tiny,
                  'clearance_diameter': tiny}
        grid = {'type': 'rect_grid', 'columns': 3, 'rows': 1,
                'pitch_x': 2 * tiny, 'pitch_y': 0, 'clearance_diameter': tiny}
        # Both patterns still clear the bores after rounding off the plane.
        for pattern in (circle, grid):
            with self.subTest(kind=pattern['type']), self.assertRaisesRegex(ValueError, 'offset'):
                expand_pattern(pattern, plane)
        # Even without rotation, halving an odd pitch loses half a unit.
        with self.assertRaisesRegex(ValueError, 'offset'):
            expand_pattern({**circle, 'pitch_diameter': 3 * tiny},
                           {**plane, 'reference': (0, 0, 1)})

    def test_subnormal_grid_step_tolerance_cannot_round_up(self):
        # Both endpoints move half a unit, but the pitch grows by a full unit.
        pitch = 700003 * math.ulp(0.)
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        grid = {'type': 'rect_grid', 'columns': 2, 'rows': 1,
                'pitch_x': pitch, 'pitch_y': 0, 'clearance_diameter': pitch}
        with self.assertRaisesRegex(ValueError, 'grid pitch'):
            expand_pattern(grid, plane)

    def test_subnormal_grid_step_with_large_cross_pitch(self):
        tiny = math.ulp(0.)
        grid = {'type': 'rect_grid', 'columns': 3, 'rows': 2,
                'pitch_x': 2 * tiny, 'pitch_y': 1e308, 'clearance_diameter': tiny}
        # The short step keeps its Z component but loses both tilted components.
        tilted = {'center': (0, 0, 0), 'normal': (1, 1, -2e-5), 'reference': (1e-5, 1e-5, 1)}
        with self.assertRaises(ValueError):
            expand_pattern(grid, tilted)
        aligned = {**tilted, 'normal': (1, 1, 0), 'reference': (0, 0, 1)}
        centers = [p['center'] for p in expand_pattern(grid, aligned)]
        self.assertEqual([p[2] for p in centers], [-2 * tiny, 0, 2 * tiny] * 2)

    def test_subnormal_oblique_tangency(self):
        # (3, 4, 12) has length 13. Both centers are exactly representable.
        tiny = math.ulp(0.)
        plane = {'center': (0, 0, 0), 'normal': (4, -3, 0), 'reference': (3, 4, 12)}
        circle = {'type': 'bolt_circle', 'count': 2, 'pitch_diameter': 26 * tiny,
                  'clearance_diameter': 26 * tiny}
        centers = [p['center'] for p in expand_pattern(circle, plane)]
        self.assertEqual(centers, [(3 * tiny, 4 * tiny, 12 * tiny),
                                   (-3 * tiny, -4 * tiny, -12 * tiny)])

    def test_exact_quarter_turns_with_subnormal_clearance(self):
        # The residual of cos(3*pi/2) would move the last bore by one unit.
        radius = sys.float_info.min
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        circle = {'type': 'bolt_circle', 'count': 4, 'pitch_diameter': 2 * radius,
                  'clearance_diameter': math.ulp(0.)}
        centers = [p['center'] for p in expand_pattern(circle, plane)]
        self.assertEqual(centers, [(radius, 0, 0), (0, radius, 0),
                                   (-radius, 0, 0), (0, -radius, 0)])

    def test_subnormal_chord_cannot_round_up_to_clearance(self):
        tiny = math.ulp(0.)
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        # The nominal chord is 7/sqrt(2) units, even though the radius rounds to 4.
        circle = {'type': 'bolt_circle', 'count': 4, 'pitch_diameter': 7 * tiny,
                  'clearance_diameter': 5 * tiny}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            expand_pattern(circle, plane)

    def test_dense_circle_tangency_and_overlap(self):
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        chord = .2 * math.sin(math.pi / 360)
        pattern = {'type': 'bolt_circle', 'count': 360, 'pitch_diameter': .2,
                   'clearance_diameter': chord}
        self.assertEqual(len(expand_pattern(pattern, plane)), 360)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            expand_pattern({**pattern, 'clearance_diameter': chord * (1 + 1e-12)}, plane)

    def test_large_tangent_grid_projection(self):
        grid = {'type': 'rect_grid', 'columns': 3, 'rows': 1,
                'pitch_x': 1e308, 'pitch_y': 0, 'clearance_diameter': 1e308}
        for reference in ((1, 1, 0), (1, 0, 0)):
            plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': reference}
            with self.subTest(reference=reference):
                centers = [p['center'] for p in expand_pattern(grid, plane)]
                self.assertEqual(len(centers), 3)
                self.assertEqual(centers[1], (0, 0, 0))
                for outer in (centers[0], centers[2]):
                    self.assertTrue(math.isclose(math.hypot(*outer), 1e308))

    def test_grid_extent_can_overflow_before_projection(self):
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 1, 0)}
        for columns, rows, sign in ((5, 1, 1), (1, 5, -1)):
            grid = {'type': 'rect_grid', 'columns': columns, 'rows': rows,
                    'pitch_x': 1e308 if columns > 1 else 0,
                    'pitch_y': 1e308 if rows > 1 else 0, 'clearance_diameter': 1e308}
            with self.subTest(columns=columns, rows=rows):
                centers = [p['center'] for p in expand_pattern(grid, plane)]
                self.assertEqual(len(centers), 5)
                step = 1e308 / math.sqrt(2)
                for i, (x, y, z) in enumerate(centers, -2):
                    self.assertTrue(math.isclose(x, sign * i * step))
                    self.assertTrue(math.isclose(y, i * step))
                    self.assertEqual(z, 0)
                with self.assertRaisesRegex(ValueError, 'finite range'):
                    expand_pattern(grid, {**plane, 'reference': (1, 0, 0)})

    def test_maximum_pitch_on_oblique_plane(self):
        # The cross product can round just above one on the reference axis.
        pitch = sys.float_info.max
        plane = {'center': (0, 0, 0), 'normal': (0, 1, 8), 'reference': (1, 0, 0)}
        grid = {'type': 'rect_grid', 'columns': 2, 'rows': 1,
                'pitch_x': pitch, 'pitch_y': 0, 'clearance_diameter': pitch}
        circle = {'type': 'bolt_circle', 'count': 2, 'pitch_diameter': pitch,
                  'clearance_diameter': pitch}
        for pattern, first in ((grid, -pitch / 2), (circle, pitch / 2)):
            with self.subTest(kind=pattern['type']):
                placements = expand_pattern(pattern, plane)
                self.assertEqual(placements[0]['x_axis'], (1, 0, 0))
                self.assertEqual([p['center'] for p in placements], [(first, 0, 0), (-first, 0, 0)])

    def test_large_translated_circle_checks_actual_centers(self):
        plane = {'center': (8e307, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 1, 0)}
        circle = {'type': 'bolt_circle', 'count': 4, 'pitch_diameter': 1.6e308,
                  'clearance_diameter': 1e307}
        centers = [p['center'] for p in expand_pattern(circle, plane)]
        self.assertEqual(len(centers), 4)
        component = 8e307 / math.sqrt(2)
        for (x, y, z), (sx, sy) in zip(centers, ((1, 1), (-1, 1), (-1, -1), (1, -1))):
            self.assertTrue(math.isclose(x, 8e307 + sx * component))
            self.assertTrue(math.isclose(y, sy * component))
            self.assertEqual(z, 0)
        with self.assertRaisesRegex(ValueError, 'finite range'):
            expand_pattern(circle, {**plane, 'center': (1.3e308, 0, 0)})

    def test_oblique_rounding_cannot_hide_overlap(self):
        plane = {'center': (1e15, 0, 0), 'normal': (1, -1, 0),
                 'reference': (1, 1, 0)}
        grid = {'type': 'rect_grid', 'columns': 2, 'rows': 1,
                'pitch_x': .01, 'pitch_y': 0, 'clearance_diameter': .006}
        with self.assertRaises(ValueError):
            expand_pattern(grid, plane)

    def test_translated_tangent_patterns(self):
        plane = {'center': (3, 0, 0), 'normal': (0, 0, 1),
                 'reference': (1, 0, 0)}
        grid = {'type': 'rect_grid', 'columns': 2, 'rows': 1,
                'pitch_x': .004, 'pitch_y': 0, 'clearance_diameter': .004}
        circle = {'type': 'bolt_circle', 'count': 6, 'pitch_diameter': .008,
                  'clearance_diameter': .004}
        for pattern, count in ((grid, 2), (circle, 6)):
            with self.subTest(pattern=pattern):
                self.assertEqual(len(expand_pattern(pattern, plane)), count)

    def test_in_plane_rounding_can_distort_well_spaced_patterns(self):
        plane = {'center': (1e15, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        # The circle becomes a line and the grid pitch shrinks to .25 m.
        # Both still leave more than enough space between bores.
        circle = {'type': 'bolt_circle', 'count': 3, 'pitch_diameter': .04,
                  'clearance_diameter': .004}
        grid = {'type': 'rect_grid', 'columns': 2, 'rows': 1,
                'pitch_x': .3, 'pitch_y': 0, 'clearance_diameter': .004}
        for pattern in (circle, grid):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                expand_pattern(pattern, plane)

    def test_rotated_grid_must_preserve_both_pitch_vectors(self):
        plane = {'center': (0, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 1, 0)}
        grid = {'type': 'rect_grid', 'columns': 2, 'rows': 2,
                'clearance_diameter': .002}
        for px, py in ((.004, 2**44), (2**44, .004)):
            pattern = {**grid, 'pitch_x': px, 'pitch_y': py}
            with self.subTest(px=px, py=py):
                # At 45 degrees the short pitch shrinks to about 2.76 mm.
                with self.assertRaises(ValueError):
                    expand_pattern(pattern, plane)
                aligned = {**plane, 'reference': (1, 0, 0)}
                self.assertEqual(len(expand_pattern(pattern, aligned)), 4)

        # The step can retain its length but lose its Y component entirely.
        with self.assertRaises(ValueError):
            expand_pattern({**grid, 'pitch_x': 2**-8, 'pitch_y': 2**44},
                           {**plane, 'reference': (1, .001, 0)})

    def test_world_rounding_cannot_destroy_clearance(self):
        plane = {'center': (1e15, 0, 0), 'normal': (0, 0, 1), 'reference': (1, 0, 0)}
        grid = {'type': 'rect_grid', 'columns': 2, 'rows': 1,
                'pitch_x': .01, 'pitch_y': 0, 'clearance_diameter': .004}
        circle = {'type': 'bolt_circle', 'count': 2, 'pitch_diameter': .01,
                  'clearance_diameter': .004}
        for pattern in (grid, circle):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                expand_pattern(pattern, plane)
        # Rounding can shrink a gap without making the centers coincide.
        with self.assertRaises(ValueError):
            expand_pattern({**grid, 'pitch_x': .3, 'clearance_diameter': .29}, plane)
        self.assertEqual(len(expand_pattern({**grid, 'pitch_x': .5}, plane)), 2)


if __name__ == '__main__':
    unittest.main()
