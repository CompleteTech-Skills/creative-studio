"""Nominal dimensional and solid-topology acceptance for simple ISO bolts."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_fasteners import hex_nut, plain_washer, socket_head_cap_screw
from opencad_manifold import solid_measure_report


# ISO 4762:2004 Table 1: d, dk, k, s and t, in mm.
SCREWS = {
    'M3': (3.0, 5.5, 3.0, 2.5, 1.3),
    'M4': (4.0, 7.0, 4.0, 3.0, 2.0),
    'M6': (6.0, 10.0, 6.0, 5.0, 3.0),
    'M8': (8.0, 13.0, 8.0, 6.0, 4.0),
}

# ISO 4032:2012 Table 1: thread d, width across flats s, nut height m.
NUTS = {
    'M3': (3.0, 5.5, 2.4),
    'M4': (4.0, 7.0, 3.2),
    'M6': (6.0, 10.0, 5.0),
    'M8': (8.0, 13.0, 6.5),
}


def _closed_positive_single_component(test, mesh):
    report = solid_measure_report(mesh)
    topology = report['topology']
    for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                'degenerate_faces', 'duplicate_faces', 'isolated_vertices',
                'duplicate_positions'):
        test.assertFalse(topology[key], key)
    test.assertFalse(report['nonmanifold_vertices'])
    test.assertEqual(len(report['components']), 1)
    test.assertEqual(report['components'][0]['unavailable_reasons'], [])
    test.assertGreater(report['components'][0]['signed_volume_m3'], 0)


class OpenCADBoltTests(unittest.TestCase):
    def test_socket_head_dimensions_drive_and_washer_clearance(self):
        length_mm = 20.0
        for size, (diameter, head_diameter, head_height, drive_flats, drive_depth) in SCREWS.items():
            with self.subTest(size=size):
                screw = socket_head_cap_screw(size, length_mm / 1000, resolution=64)
                p = screw.positions
                y0, y1 = p[:, 1].min(), p[:, 1].max()
                self.assertAlmostEqual(y0, 0, delta=1e-9)
                self.assertAlmostEqual((y1 - y0) * 1000, length_mm + head_height, delta=0.1)

                # The shank is the round section at the minimum y; head geometry
                # begins above the requested nominal shank length.
                all_radii = np.hypot(p[:, 0], p[:, 2])
                shank_radii = all_radii[np.isclose(all_radii, diameter / 2000,
                                                    rtol=0, atol=1e-12)]
                self.assertAlmostEqual(2 * np.median(shank_radii) * 1000,
                                       diameter, delta=0.1)
                head = p[p[:, 1] > length_mm / 1000 + 1e-9]
                self.assertAlmostEqual(2 * np.max(np.hypot(head[:, 0], head[:, 2])) * 1000,
                                       head_diameter, delta=0.1)
                self.assertAlmostEqual((y1 - length_mm / 1000) * 1000,
                                       head_height, delta=0.1)

                # Identify the six socket wall corners by their nominal
                # circumscribed radius; their vertical span is the recess depth.
                socket_radius = drive_flats / (np.sqrt(3) * 1000)
                radii = np.hypot(p[:, 0], p[:, 2])
                socket_ring = p[np.abs(radii - socket_radius) < 1e-8]
                self.assertGreaterEqual(len(socket_ring), 6)
                self.assertAlmostEqual((y1 - socket_ring[:, 1].min()) * 1000,
                                       drive_depth, delta=0.1)

                washer = plain_washer(size)
                washer_bore = np.hypot(washer.positions[:, 0], washer.positions[:, 2]).min()
                self.assertLessEqual(np.max(shank_radii), washer_bore + 1e-9)
                _closed_positive_single_component(self, screw)

    def test_hex_nut_dimensions_and_open_bore(self):
        for size, (bore, flats, height) in NUTS.items():
            with self.subTest(size=size):
                nut = hex_nut(size, resolution=64)
                p = nut.positions
                radii = np.hypot(p[:, 0], p[:, 2])
                self.assertAlmostEqual(p[:, 1].min(), 0, delta=1e-9)
                self.assertAlmostEqual((p[:, 1].max() - p[:, 1].min()) * 1000,
                                       height, delta=0.1)
                # A regular hexagon's circumradius is across-flats / sqrt(3).
                self.assertAlmostEqual(np.max(radii) * np.sqrt(3) * 1000,
                                       flats, delta=0.1)
                self.assertAlmostEqual(np.min(radii) * 2 * 1000, bore, delta=0.1)
                _closed_positive_single_component(self, nut)

    def test_invalid_size_length_and_resolution(self):
        for function, arguments in ((socket_head_cap_screw, ('M3', 0.01)),
                                    (hex_nut, ('M3',))):
            for size in ('M2', 'M5', 'm3', '', 3, True, None, []):
                args = (size,) + arguments[1:]
                with self.subTest(function=function.__name__, size=size), self.assertRaises(ValueError):
                    function(*args)
        for length in (0, -0.001, True, None, float('nan'), float('inf')):
            with self.subTest(length=length), self.assertRaises(ValueError):
                socket_head_cap_screw('M3', length)
        for function, args in ((socket_head_cap_screw, ('M3', 0.01)), (hex_nut, ('M3',))):
            for resolution in (0, 2, 7, 513, True, 8.0, None):
                with self.subTest(function=function.__name__, resolution=resolution), self.assertRaises(ValueError):
                    function(*args, resolution=resolution)


if __name__ == '__main__':
    unittest.main()
