"""Synthetic numerical checks for decoded gas grids; no solver evidence."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from physics_gas_metrics import inspect_gas_cache


def domain(*, translation=(0.0, 0.0, 0.0), resolution=(1, 2, 1), combustion=False):
    return {
        'resolution': list(resolution),
        'size': [1.0, 2.0, 2.0],
        'transform': {'translation': list(translation)},
        'combustion': combustion,
    }


def sample(time, density, flame=None):
    return {'time': time, 'density': density, 'flame': flame}


def inspect(d, samples, expected, *, frame_cells=100, total_cells=1000):
    return inspect_gas_cache(
        d, samples, expected,
        max_cells_per_frame=frame_cells,
        max_total_cells=total_cells,
    )


class GasMetricsTests(unittest.TestCase):
    def test_rising_and_dissipating_density_has_integral_and_vertical_centroid(self):
        # Grid order is low-Y cell then high-Y cell. The voxel volume is
        # (1/1)*(2/2)*(2/1) = 2 cubic metres.
        result = inspect(
            domain(),
            [sample(0.0, [1.0, 0.0]), sample(1.0, [0.0, 2.0]), sample(2.0, [0.0, 0.5])],
            [0.0, 1.0, 2.0],
        )
        frames = result['frames']
        self.assertEqual([frame['density_integral'] for frame in frames], [2.0, 4.0, 1.0])
        self.assertAlmostEqual(frames[0]['vertical_centroid'], 0.5)
        self.assertAlmostEqual(frames[1]['vertical_centroid'], 1.5)
        self.assertIsNone(frames[0]['density_change'])
        self.assertGreater(frames[1]['density_change'], 0.0)
        self.assertGreater(frames[2]['density_change'], 0.0)

    def test_translated_domain_reports_canonical_world_centroid(self):
        result = inspect(
            domain(translation=(0.0, 10.0, 0.0)),
            [sample(0.0, [0.0, 1.0])], [0.0],
        )
        self.assertAlmostEqual(result['frames'][0]['vertical_centroid'], 11.5)

    def test_rotated_domain_centroid_uses_world_vertical_axis(self):
        rotated = domain(translation=(0.0, 10.0, 0.0), resolution=(2, 1, 1))
        rotated['size'] = [2.0, 2.0, 2.0]
        rotated['transform']['rotation'] = [0.0, 0.0, 2 ** -0.5, 2 ** -0.5]
        result = inspect(rotated, [sample(0.0, [1.0, 0.0])], [0.0])
        self.assertAlmostEqual(result['frames'][0]['vertical_centroid'], 10.5)

    def test_stationary_fog_is_unchanged_and_empty_field_is_distinguished(self):
        result = inspect(
            domain(),
            [sample(0.0, [1.0, 0.0]), sample(1.0, [1.0, 0.0]), sample(2.0, [1.0, 0.0])],
            [0.0, 1.0, 2.0],
        )
        self.assertEqual(result['status'], 'unchanged')
        self.assertEqual(result['frames'][0]['density_status'], 'measurable')
        self.assertEqual(result['frames'][2]['density_change'], 0.0)
        empty = inspect(domain(), [sample(0.0, [0.0, 0.0])], [0.0])
        self.assertEqual(empty['status'], 'empty')
        self.assertEqual(empty['frames'][0]['density_status'], 'empty')

    def test_combustion_flame_activity_and_change_are_measured(self):
        result = inspect(
            domain(combustion=True),
            [sample(0.0, [1.0, 0.0], [0.0, 0.0]),
             sample(1.0, [1.0, 0.0], [0.0, 0.5])],
            [0.0, 1.0],
        )
        frames = result['frames']
        self.assertEqual(frames[0]['flame_activity'], 0.0)
        self.assertEqual(frames[0]['flame_status'], 'empty')
        self.assertGreater(frames[1]['flame_activity'], 0.0)
        self.assertEqual(frames[1]['flame_status'], 'active')
        self.assertGreater(frames[1]['flame_change'], 0.0)
        self.assertEqual(result['status'], 'evolving')
        self.assertEqual(frames[1]['density_change'], 0.0)

    def test_missing_expected_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            inspect(domain(), [sample(0.0, [1.0, 0.0]), sample(2.0, [1.0, 0.0])], [0.0, 1.0, 2.0])

    def test_nonfinite_or_negative_values_are_rejected(self):
        for values in ([float('nan'), 0.0], [float('inf'), 0.0], [-0.1, 0.0]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    inspect(domain(), [sample(0.0, values)], [0.0])
        with self.assertRaises(ValueError):
            inspect(domain(combustion=True), [sample(0.0, [0.0, 0.0], [0.0, -1.0])], [0.0])

    def test_cell_and_total_work_budgets_are_checked(self):
        with self.assertRaises(ValueError):
            inspect(domain(resolution=(1, 1, 3)), [sample(0.0, [1.0, 1.0, 1.0])], [0.0], frame_cells=2)
        with self.assertRaises(ValueError):
            inspect(domain(), [sample(0.0, [1.0, 0.0]), sample(1.0, [1.0, 0.0])], [0.0, 1.0], total_cells=3)

    def test_combustion_without_flame_is_distinguished(self):
        result = inspect(domain(combustion=True), [sample(0.0, [1.0, 0.0])], [0.0])
        self.assertEqual(result['status'], 'missing-flame-data')
        self.assertEqual(result['frames'][0]['flame_status'], 'missing')


if __name__ == '__main__':
    unittest.main()
