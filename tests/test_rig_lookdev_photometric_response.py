"""Synthetic Type C photometry through point metering and false color.

The patches are analytical values, not rendered images or EXR data.
"""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_exposure_meter import (ev100_from_camera, exposure_compensation_factor,
                                    incident_lux_meter)
from lookdev_ies import parse_ies
from lookdev_scopes import BAND_COLORS, false_color


# Type C, rotationally symmetric: 1600 cd at nadir, 800 at 60 degrees,
# zero at 90. The multiplier is applied to the tabulated candela.
SPOT = '''IESNA:LM-63-2002
[TEST] synthetic spotlight
TILT=NONE
1 1000 2 3 1 1 2 1 1 1
1 1 10
0 60 90
0
800 400 0
'''


class PhotometricResponseTests(unittest.TestCase):
    def test_ies_meter_exposure_and_false_color(self):
        photometry = parse_ies(SPOT)
        # Each entry is a separate point-light measurement. The 30-degree
        # ray points down and sideways from the light at (0, 0, 2).
        cases = [
            (0, (0, 0, 0), (0, 0, 1), 1600, 2, 1),
            (0, (0, 0, 0), (math.sqrt(3), 0, 1), 1600, 2, .5),
            (0, (0, 0, -2), (0, 0, 1), 1600, 4, 1),
            (30, (1, 0, 2 - math.sqrt(3)), (-.5, 0, math.sqrt(3) / 2), 1200, 2, 1),
            (90, (2, 0, 2), (-1, 0, 0), 0, 2, 1),
            (0, (0, 0, 1), (0, 0, 1), 1600, 1, 1),
        ]
        readings = []
        for theta, point, normal, expected_cd, distance, cosine in cases:
            with self.subTest(theta=theta, point=point, normal=normal):
                cd = photometry.sample_candela(theta, 0)
                lux = incident_lux_meter([{'position_world': (0, 0, 2),
                                           'candela': cd}], point, normal)
                readings.append(lux)
                self.assertAlmostEqual(cd, expected_cd)
                self.assertAlmostEqual(lux, expected_cd * cosine / distance**2)
        self.assertAlmostEqual(readings[1], readings[0] * .5)
        self.assertAlmostEqual(readings[2], readings[0] / 4)

        # Synthetic normalization: 400 lux at EV100=0 maps to linear 0.18.
        # This is a test convention, not a physical camera calibration.
        base_ev = ev100_from_camera(1, 1, 100)
        brighter_ev = ev100_from_camera(1, 2, 100)
        self.assertAlmostEqual(brighter_ev, base_ev - 1)
        base_factor = exposure_compensation_factor(base_ev)
        brighter_factor = exposure_compensation_factor(brighter_ev)
        self.assertAlmostEqual(brighter_factor, 2 * base_factor)
        patches = np.repeat((np.array(readings) * (.18 / 400))[None, :, None], 3, axis=2)
        base_patches = patches * base_factor
        brighter_patches = patches * brighter_factor
        np.testing.assert_allclose(brighter_patches, 2 * base_patches)

        for data, bands, expected in (
            (base_patches, ['middle_grey', 'neutral', 'neutral', 'neutral', 'shadow', 'neutral'],
             {'shadow': 1, 'neutral': 4, 'middle_grey': 1, 'skin': 0, 'highlight': 0}),
            (brighter_patches, ['neutral', 'middle_grey', 'neutral', 'skin', 'shadow', 'highlight'],
             {'shadow': 1, 'neutral': 2, 'middle_grey': 1, 'skin': 1, 'highlight': 1}),
        ):
            preview, counts = false_color(data, encoding='linear')
            self.assertEqual(counts, expected)
            self.assertEqual(preview.tolist()[0], [list(BAND_COLORS[band]) for band in bands])
            repeat_preview, repeat_counts = false_color(data.copy(), encoding='linear')
            np.testing.assert_array_equal(preview, repeat_preview)
            self.assertEqual(counts, repeat_counts)


if __name__ == '__main__':
    unittest.main()
