"""Contract tests for bounded image-source paths in a rectangular room."""

import math
from pathlib import Path
import sys
import unittest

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

    def test_source_listener_exchange_preserves_path_lengths(self):
        forward = trace_paths(self.dimensions, self.source, self.listener, max_order=3)
        reverse = trace_paths(self.dimensions, self.listener, self.source, max_order=3)
        # Reversing source and listener reverses the chronological wall order.
        key = lambda path: (path['order'], tuple(path['walls']),
                            round(path['length'], 10))
        reverse_key = lambda path: (path['order'], tuple(reversed(path['walls'])),
                                    round(path['length'], 10))
        self.assertEqual(sorted(key(path) for path in forward),
                         sorted(reverse_key(path) for path in reverse))
        for a, b in zip(sorted(forward, key=key),
                        sorted(reverse, key=reverse_key)):
            self.assertAlmostEqual(a['time'], b['time'], places=12)

    def test_rejects_invalid_geometry_and_limits(self):
        invalid = (
            ((0, 8, 6), self.source, self.listener),
            ((10, -1, 6), self.source, self.listener),
            (self.dimensions, (-0.1, 3, 1), self.listener),
            (self.dimensions, self.source, (7, 8, 4)),
            (self.dimensions, (2, float('nan'), 1), self.listener),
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
