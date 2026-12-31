"""Contract tests for bounded image-source paths in a rectangular room."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acoustic_raytrace import trace_paths


class AcousticRaytraceTests(unittest.TestCase):
    dimensions = (10.0, 8.0, 6.0)
    source = (2.0, 3.0, 1.0)
    listener = (7.0, 5.0, 4.0)

    def test_direct_and_all_six_first_order_distances(self):
        paths = trace_paths(self.dimensions, self.source, self.listener, max_order=1)
        direct = [path for path in paths if path['order'] == 0]
        self.assertEqual(len(direct), 1)
        self.assertAlmostEqual(direct[0]['length'], math.sqrt(38.0))
        self.assertAlmostEqual(direct[0]['time'], math.sqrt(38.0) / 343.0)
        self.assertEqual(tuple(direct[0]['walls']), ())
        self.assertEqual(tuple(direct[0]['hits']), ())

        expected = {
            'x_min': math.sqrt(94.0),
            'x_max': math.sqrt(134.0),
            'y_min': math.sqrt(98.0),
            'y_max': math.sqrt(98.0),
            'z_min': math.sqrt(54.0),
            'z_max': math.sqrt(78.0),
        }
        first_order = [path for path in paths if path['order'] == 1]
        self.assertEqual(len(first_order), 6)
        self.assertEqual({tuple(path['walls']) for path in first_order},
                         {(wall,) for wall in expected})
        for path in first_order:
            wall = path['walls'][0]
            with self.subTest(wall=wall):
                self.assertAlmostEqual(path['length'], expected[wall], places=12)
                self.assertAlmostEqual(path['time'], expected[wall] / 343.0, places=12)
                self.assertEqual(len(path['hits']), 1)
                self.assertEqual(len(path['arrival_direction']), 3)
                self.assertAlmostEqual(sum(c * c for c in path['arrival_direction']), 1.0, places=12)

    def test_all_six_first_reflections_near_either_endpoint(self):
        step = 2.0 ** -34
        tiny = sys.float_info.min / 2
        gap = 2.0 ** -52
        cases = (
            ((1, 4, 1), (2, gap, 1), 'y_min', (2, 0, 1)),
            ((1, 4, 3), (2, gap, gap), 'y_min', (2, 0, 1.75 * gap)),
            ((math.ulp(0.0), 3, 1), (7, 3, 1), 'x_min', (0, 3, 1)),
            ((5e-10, 3, 1), (7, 3, 1), 'x_min', (0, 3, 1)),
            ((3, 3, 1), (10 - 5e-10, 3, 1), 'x_max', (10, 3, 1)),
            ((5e-10, 3, 1), (5e-10, 5, 1), 'y_min', (5e-10, 0, 1)),
            ((tiny, 3, 1), (tiny, 5, 1), 'y_min', (tiny, 0, 1)),
            ((10 - 8 * step, 3, 1), (10 - 16 * step, 5, 1), 'y_min', (10 - 11 * step, 0, 1)),
        )
        walls = ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')
        for start, end, wall, hit in cases:
            for source, listener in ((start, end), (end, start)):
                with self.subTest(source=source, listener=listener):
                    paths = trace_paths(self.dimensions, source, listener, max_order=1)
                    first = [path for path in paths if path['order'] == 1]
                    self.assertCountEqual([path['walls'] for path in first],
                                          [(name,) for name in walls])
                    reflection = next(path for path in first if path['walls'] == (wall,))
                    self.assertEqual(reflection['hits'], (hit,))

    def test_last_crossing_near_upper_wall_after_another_bounce(self):
        end = (2, math.nextafter(8, 0), 1)
        paths = trace_paths(self.dimensions, (1, 4, 1), end, max_order=2)
        hits = {path['walls']: path['hits'] for path in paths}
        self.assertIn(('y_min', 'y_max'), hits)
        self.assertEqual(hits[('y_min', 'y_max')][-1], (2, 8, 1))

    def test_shallow_crossing_is_distinct_from_an_earlier_hit(self):
        # The y hit is close to x_min, but their crossing times are 3/8 and 1/2.
        paths = trace_paths(self.dimensions, (5e-10, 3, 1), (5e-10, 5, 1), max_order=2)
        hits = {path['walls']: path['hits'] for path in paths}
        self.assertIn(('y_min', 'x_min'), hits)
        first, second = hits[('y_min', 'x_min')]
        self.assertAlmostEqual(first[0], 1.25e-10, delta=1e-24)
        self.assertEqual(second, (0, 1, 1))
        self.assertNotIn(('x_min', 'y_min'), hits)

    def test_upper_wall_crossing_preserves_equal_offsets(self):
        # Reflecting this y across 8 in room coordinates loses one bit.
        y = 8 - 3 * math.ulp(8) / 2
        paths = trace_paths(self.dimensions, (2, y, 1), (2, y, 3), max_order=2)
        hits = {path['walls']: path['hits'] for path in paths}
        self.assertEqual(hits[('y_max',)], ((2, 8, 2),))
        self.assertNotIn(('x_min', 'y_max'), hits)
        self.assertNotIn(('y_max', 'x_min'), hits)

    def test_close_successive_crossings_remain_ordered(self):
        # The ray crosses y_min just before x_min, less than 1e-10 apart in t.
        paths = trace_paths(self.dimensions, (8, 6, 1), (8, 6.000000002, 1), max_order=2)
        walls = [path['walls'] for path in paths]
        self.assertIn(('y_min', 'x_min'), walls)
        self.assertNotIn(('x_min', 'y_min'), walls)

    def test_arrival_points_from_listener_to_source_or_last_hit(self):
        for source, listener in ((self.source, self.listener), (self.listener, self.source)):
            paths = trace_paths(self.dimensions, source, listener, max_order=3)
            for path in paths:
                with self.subTest(listener=listener, walls=path['walls']):
                    target = path['hits'][-1] if path['hits'] else source
                    distance = math.dist(target, listener)
                    for component, start, end in zip(path['arrival_direction'], listener, target):
                        self.assertAlmostEqual(component, (end - start) / distance, places=12)

    def test_subnormal_lengths_preserve_directions_and_times(self):
        u = math.ulp(0.0)
        dimensions = (10 * u, 8 * u, 6 * u)
        near, far = (u, u, u), (2 * u, 2 * u, u)
        for source, listener, sign in ((far, near, 1), (near, far, -1)):
            paths = trace_paths(dimensions, source, listener, sound_speed=u, max_order=1)
            by_walls = {path['walls']: path for path in paths}
            for walls, length, delta in (
                    ((), u, (sign, sign, 0)),
                    (('x_min',), 3 * u, (-3, sign, 0))):
                with self.subTest(source=source, walls=walls):
                    path = by_walls[walls]
                    self.assertEqual(path['length'], length)
                    self.assertAlmostEqual(path['time'], math.hypot(*delta), places=14)
                    direction = path['arrival_direction']
                    self.assertAlmostEqual(math.hypot(*direction), 1.0, places=14)
                    for actual, component in zip(direction, delta):
                        self.assertAlmostEqual(actual, component / math.hypot(*delta), places=14)

    def test_subnormal_time_is_rounded_after_scaling_the_norm(self):
        # Each component divided by the speed rounds to zero, but the
        # diagonal takes sqrt(2) / 2.5 units of the smallest float.
        u = math.ulp(0.0)
        paths = trace_paths(self.dimensions, (u, u, 1), (2 * u, 2 * u, 1),
                            sound_speed=2.5, max_order=1)
        self.assertEqual(paths[0]['time'], u)

    def test_path_length_overflow_aborts_trace(self):
        cases = (
            # Direct diagonal, reflected component, and reflected diagonal.
            ((1.5e308, 1.5e308, 6), (1, 1, 1), (1.4e308, 1.4e308, 1), 0),
            ((1e308, 8, 6), (1, 3, 1), (2, 3, 1), 1),
            ((1e308, 1.5e308, 6), (2e307, 1, 1), (4e307, 1.4e308, 1), 1),
            ((9e307, 8, 6), (4e307, 3, 1), (5e307, 3, 1), 2),
        )
        for dimensions, start, end, order in cases:
            with self.subTest(dimensions=dimensions, order=order):
                with self.assertRaisesRegex(OverflowError, f'order {order} path length'):
                    trace_paths(dimensions, start, end, max_order=max(1, order))

    def test_path_time_overflow_aborts_trace(self):
        # The direct path is one meter and the x_min reflection is three.
        for speed, order in ((1e-309, 0), (1e-308, 1)):
            with self.subTest(speed=speed):
                with self.assertRaisesRegex(OverflowError, f'order {order} path time'):
                    trace_paths(self.dimensions, (1, 3, 1), (2, 3, 1),
                                sound_speed=speed, max_order=1)

    def test_multibounce_hits_are_ordered_visible_and_inside_faces(self):
        paths = trace_paths(self.dimensions, self.source, self.listener, max_order=2)
        multi = [path for path in paths if path['order'] == 2]
        self.assertTrue(multi)
        self.assertTrue(any(len(path['walls']) == 2 for path in multi))
        limits = self.dimensions
        for path in multi:
            self.assertEqual(len(path['hits']), path['order'])
            self.assertTrue(math.isfinite(path['length']) and path['length'] > 0)
            self.assertAlmostEqual(path['time'], path['length'] / 343.0, places=12)
            for wall, hit in zip(path['walls'], path['hits']):
                self.assertEqual(len(hit), 3)
                for coordinate, extent in zip(hit, limits):
                    self.assertGreaterEqual(coordinate, -1e-10)
                    self.assertLessEqual(coordinate, extent + 1e-10)
                axis, side = wall.split('_')
                index = 'xyz'.index(axis)
                plane = 0.0 if side == 'min' else limits[index]
                self.assertAlmostEqual(hit[index], plane, places=10)

    def test_order_limit_and_repeatability(self):
        first = trace_paths(self.dimensions, self.source, self.listener, max_order=3)
        second = trace_paths(self.dimensions, self.source, self.listener, max_order=3)
        self.assertEqual(first, second)
        self.assertTrue(all(0 <= path['order'] <= 3 for path in first))
        self.assertTrue(any(path['order'] == 3 for path in first))

    def test_source_listener_exchange_reverses_paths(self):
        cases = (
            (self.dimensions, self.source, self.listener, 5),
            ((9.5, 9.5, 5), (9, 8.99999999, 2), (1, 1, 2), 2),
        )
        for dimensions, source, listener, order in cases:
            with self.subTest(source=source, listener=listener):
                forward = trace_paths(dimensions, source, listener, max_order=order)
                reverse = trace_paths(dimensions, listener, source, max_order=order)
                by_walls = {path['walls'][::-1]: path for path in reverse}
                self.assertCountEqual([path['walls'] for path in forward], by_walls.keys())
                for path in forward:
                    other = by_walls[path['walls']]
                    self.assertEqual(path['hits'], other['hits'][::-1])
                    self.assertEqual(path['length'], other['length'])
                    self.assertEqual(path['time'], other['time'])

    def test_near_edge_hits_remain_distinct_but_exact_edge_hits_are_omitted(self):
        dimensions = (9.5, 9.5, 5)
        listener = (1, 1, 2)
        near = trace_paths(dimensions, (9, 8.99999999, 2), listener, max_order=2)
        self.assertIn(('y_min', 'x_min'), [path['walls'] for path in near])
        for source, receiver in (((9, 9, 2), listener), (listener, (9, 9, 2))):
            paths = trace_paths(dimensions, source, receiver, max_order=2)
            for path in paths:
                self.assertNotEqual(set(path['walls']), {'x_min', 'y_min'})

    def test_distinct_crossings_separated_by_a_few_ulps_or_rounded_equal(self):
        # y crosses at n/(4n + 1), just before x at 1/4. Keep the
        # denominator exact even when 4 + 1/n would round to 4.
        for n in (2 ** 48, 2 ** 51):
            start, end = (1, 1, 1), (3, 3 + 1 / n, 1)
            walls = ('y_min', 'x_min')
            expected = ((1 / (4 * n + 1), 0, 1), (0, 1 / (4 * n), 1))
            for source, listener, order, points in (
                    (start, end, walls, expected),
                    (end, start, walls[::-1], expected[::-1])):
                with self.subTest(source=source, listener=listener):
                    paths = trace_paths(self.dimensions, source, listener, max_order=2)
                    hits = {path['walls']: path['hits'] for path in paths}
                    self.assertIn(order, hits)
                    self.assertEqual(hits[order], points)
                    self.assertNotIn(order[::-1], hits)

    def test_equal_crossing_times_rounded_one_ulp_apart_are_omitted(self):
        # Both coordinates cross zero at 1/3, but 0.3 / (0.3 + 0.6)
        # rounds differently from 1 / (1 + 2).
        paths = trace_paths(self.dimensions, (1, 0.3, 1), (2, 0.6, 1), max_order=2)
        walls = [path['walls'] for path in paths]
        self.assertNotIn(('x_min', 'y_min'), walls)
        self.assertNotIn(('y_min', 'x_min'), walls)

    def test_rejects_masked_geometry_before_conversion(self):
        geometry = dict(dimensions=self.dimensions, source=self.source, listener=self.listener)
        for name, vector in geometry.items():
            value = np.ma.array(vector, mask=[True, False, False])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                trace_paths(**{**geometry, name: value}, max_order=1)

        complete = {name: np.ma.array(v, mask=False) for name, v in geometry.items()}
        self.assertEqual(trace_paths(**complete, max_order=1), trace_paths(**geometry, max_order=1))

    def test_rejects_masked_order_before_conversion(self):
        with self.assertRaisesRegex(ValueError, 'max_order'):
            trace_paths(self.dimensions, self.source, self.listener,
                        max_order=np.ma.array(1, mask=True))

    def test_rejects_complex_geometry_and_speed_before_conversion(self):
        geometry = dict(dimensions=self.dimensions, source=self.source, listener=self.listener)
        for imag in (0.0, 1.0, math.inf, math.nan):
            for name, vector in geometry.items():
                value = np.array([complex(vector[0], imag), *vector[1:]])
                with self.subTest(name=name, imag=imag), self.assertRaises(ValueError):
                    trace_paths(**{**geometry, name: value}, max_order=1)
            speed = np.complex128(complex(343, imag))
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                trace_paths(**geometry, sound_speed=speed, max_order=1)

    def test_requires_real_coordinates_and_scalar_speed(self):
        for x in (True, '2', np.complex64(2 + 1j)):
            with self.subTest(x=x), self.assertRaises(ValueError):
                trace_paths(self.dimensions, (x, 3, 1), self.listener, max_order=1)
        for speed in (True, '343', np.array([343.0])):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                trace_paths(self.dimensions, self.source, self.listener, speed, max_order=1)

    def test_rejects_invalid_geometry_and_limits(self):
        invalid = (
            ((0, 8, 6), self.source, self.listener),
            ((10, -1, 6), self.source, self.listener),
            (self.dimensions, (-0.1, 3, 1), self.listener),
            (self.dimensions, self.source, (7, 8, 4)),
            (self.dimensions, (2, float('nan'), 1), self.listener),
            (self.dimensions, self.source, self.source),
        )
        for dimensions, source, listener in invalid:
            with self.subTest(dimensions=dimensions, source=source, listener=listener):
                with self.assertRaises(ValueError):
                    trace_paths(dimensions, source, listener)
        for order in (0, 6, -1, 1.5):
            with self.subTest(max_order=order), self.assertRaises(ValueError):
                trace_paths(self.dimensions, self.source, self.listener, max_order=order)
        with self.assertRaises(ValueError):
            trace_paths(self.dimensions, self.source, self.listener, sound_speed=0)


if __name__ == '__main__':
    unittest.main()
