"""Analytical geometry checks for liquid-container leakage measurements."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_liquid_leakage import measure_leakage


BOUNDS = (0.0, 1.0, 0.0, 1.0)


def sample(frame, vertices, triangles=None):
    return {'frame': frame, 'vertices': vertices,
            'triangles': triangles if triangles is not None else [[0, 1, 2]]}


def measure(samples, tolerance=0.01, **limits):
    return measure_leakage(samples, interior_bounds=BOUNDS, bottom_y=0.0,
                           rim_y=1.0, grid_tolerance=tolerance, **limits)


class LiquidLeakageTests(unittest.TestCase):
    def test_entering_stream_above_opening_reaches_interior_without_leak(self):
        report = measure([sample(4, [[.4, 2.0, .5], [.5, .5, .4], [.6, .5, .6]])])
        self.assertTrue(report['reached_interior'])
        self.assertIsNone(report['first_offending_frame'])
        frame = report['frames'][0]
        self.assertEqual(frame['side_excursion'], 0.0)
        self.assertEqual(frame['bottom_excursion'], 0.0)
        self.assertGreater(frame['overflow_excursion'], 0.0)

    def test_settling_pool_inside_container_is_not_leakage(self):
        samples = [sample(1, [[.2, .2, .2], [.8, .2, .2], [.5, .2, .8]]),
                   sample(2, [[.2, .4, .2], [.8, .4, .2], [.5, .4, .8]])]
        report = measure(samples)
        self.assertIsNone(report['first_offending_frame'])
        self.assertTrue(all(f['reached_interior'] for f in report['frames']))
        self.assertTrue(all(f['side_excursion'] == 0 for f in report['frames']))

    def test_crossing_triangle_is_clipped_at_rim_before_side_measurement(self):
        # The outside vertex is above the rim. Its below-rim triangle section
        # stays inside the opening, so the full-height x extent is not a leak.
        report = measure([sample(7, [[1.4, 2.0, .5], [.5, .5, .4], [.6, .5, .6]])])
        self.assertEqual(report['frames'][0]['side_excursion'], 0.0)
        self.assertIsNone(report['first_offending_frame'])

    def test_side_excursion_below_rim_is_reported(self):
        report = measure([sample(6, [[-.2, .5, .5], [.5, .5, .4], [.5, .5, .6]])])
        self.assertAlmostEqual(report['frames'][0]['side_excursion'], .2)
        self.assertEqual(report['first_offending_frame'], 6)

    def test_bottom_penetration_is_reported_and_first_frame_is_retained(self):
        report = measure([sample(10, [[.2, .2, .2], [.8, .2, .2], [.5, .2, .8]]),
                          sample(11, [[.2, -.03, .2], [.8, -.03, .2], [.5, -.03, .8]]),
                          sample(12, [[.2, -.2, .2], [.8, -.2, .2], [.5, -.2, .8]])])
        self.assertAlmostEqual(report['frames'][1]['bottom_excursion'], .03)
        self.assertEqual(report['first_offending_frame'], 11)

    def test_excursion_equal_to_grid_tolerance_is_not_offending(self):
        report = measure([sample(3, [[-.01, .5, .2], [.5, .5, .2], [.5, .5, .8]])])
        self.assertAlmostEqual(report['frames'][0]['side_excursion'], .01)
        self.assertIsNone(report['first_offending_frame'])

    def test_missing_sequence_is_rejected_and_static_sequence_is_measured(self):
        with self.assertRaises(ValueError):
            measure([])
        report = measure([sample(8, [[.2, .3, .2], [.8, .3, .2], [.5, .3, .8]])])
        self.assertEqual([f['frame'] for f in report['frames']], [8])
        self.assertIsNone(report['first_offending_frame'])
        static = sample(8, [[.2, .3, .2], [.8, .3, .2], [.5, .3, .8]])
        self.assertTrue(measure([static, sample(9, static['vertices'])])['static_sequence'])

    def test_nonfinite_coordinates_bad_indices_and_unordered_frames_are_rejected(self):
        valid = [[0, 0, 0], [1, 0, 0], [0, 0, 1]]
        cases = [[sample(0, [[0, 0, 0], [1, 0, 0], [float('nan'), 0, 1]])],
                 [sample(0, valid, [[0, 1, 3]])],
                 [sample(2, valid), sample(1, valid)]]
        for sequence in cases:
            with self.subTest(sequence=sequence):
                with self.assertRaises(ValueError):
                    measure(sequence)

    def test_aggregate_work_is_bounded_before_mesh_processing(self):
        one = sample(0, [[.2, .2, .2], [.8, .2, .2], [.5, .2, .8]])
        with self.assertRaises(ValueError):
            measure([one, sample(1, one['vertices'])], max_samples=1)


if __name__ == '__main__':
    unittest.main()
