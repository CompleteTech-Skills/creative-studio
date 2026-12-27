"""Hand-calculated direct point-light and photographic exposure checks."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_exposure_meter import (ev100_from_camera, exposure_compensation_factor,
                                    incident_lux_meter)


class ExposureMeterTests(unittest.TestCase):
    def test_camera_stops_and_iso(self):
        ev = ev100_from_camera(16, 1 / 125, 100)
        self.assertAlmostEqual(ev, math.log2(32000))
        self.assertAlmostEqual(exposure_compensation_factor(ev), 1 / 32000)
        self.assertAlmostEqual(ev100_from_camera(16, 1 / 250, 100), ev + 1)
        self.assertAlmostEqual(exposure_compensation_factor(ev + 1), 1 / 64000)
        self.assertAlmostEqual(ev100_from_camera(16, 1 / 125, 200), ev - 1)

    def test_distance_cosine_backface_and_sum(self):
        lamp = {'position_world': (0, 0, 2), 'candela': 100}
        point = (0, 0, 0)
        self.assertAlmostEqual(incident_lux_meter([lamp], point, (0, 0, 1)), 25)
        far = {'position_world': (0, 0, 4), 'candela': 100}
        self.assertAlmostEqual(incident_lux_meter([far], point, (0, 0, 1)), 6.25)
        self.assertAlmostEqual(incident_lux_meter([lamp], point, (math.sqrt(3), 0, 1)), 12.5)
        self.assertEqual(incident_lux_meter([lamp], point, (0, 0, -1)), 0)
        side = {'position_world': (3, 0, 4), 'candela': 250}
        self.assertAlmostEqual(incident_lux_meter([lamp, side], point, (0, 0, 1)), 33)
        self.assertEqual(incident_lux_meter([side, lamp], point, (0, 0, 1)), 33)
        self.assertEqual(incident_lux_meter([], point, (0, 0, 1)), 0)

    def test_invalid_inputs(self):
        lamp = {'position_world': (0, 0, 2), 'candela': 100}
        for normal in [(0, 0, 0), (1, 2), (1, 2, float('nan')), 'bad']:
            with self.subTest(normal=normal), self.assertRaises(ValueError):
                incident_lux_meter([lamp], (0, 0, 0), normal)
        with self.assertRaises(ValueError):
            incident_lux_meter([lamp], (0, 0, 2), (0, 0, 1))
        for args in [(0, 1, 100), (1, -1, 100), (1, 1, float('inf')), (True, 1, 100)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                ev100_from_camera(*args)
        for invalid in [-1, float('nan'), True]:
            with self.subTest(candela=invalid), self.assertRaises(ValueError):
                incident_lux_meter([dict(lamp, candela=invalid)], (0, 0, 0), (0, 0, 1))

    def test_sum_is_order_independent(self):
        lights = [{'position_world': (0, 0, 1), 'candela': value}
                  for value in (1e16, 1, 1)]
        self.assertEqual(incident_lux_meter(lights, (0, 0, 0), (0, 0, 1)), 10000000000000002)
        self.assertEqual(incident_lux_meter(lights[::-1], (0, 0, 0), (0, 0, 1)), 10000000000000002)


if __name__ == '__main__':
    unittest.main()
