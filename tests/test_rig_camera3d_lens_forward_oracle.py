"""Independent numerical oracle for the offline Brown-Conrady point map."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from camera3d_lens_fx import LensProfile, distort_points, inverse_points


class LensForwardOracle(unittest.TestCase):
    def test_hand_calculated_batch_with_tangential_anamorphic_and_center(self):
        profile = LensProfile(cx=.25, cy=.4, anamorphic_ratio=2,
                              k1=.1, p1=.02, p2=-.03)
        points = np.array([[.5, .6], [.25, .4], [.75, .6]], dtype=np.float64)
        original = points.copy()

        # For [.5, .6], scaled offsets are (.5, .2), r²=.29 and
        # radial=1.029. Thus dx=.5145+.004-.0237=.4948 and
        # dy=.2058+.0074-.006=.2072; unscale x and restore the center.
        # For [.75, .6], offsets are (1, .2), r²=1.04 and radial=1.104.
        # This gives dx=1.104+.008-.0912=1.0208 and
        # dy=.2208+.0224-.012=.2312. The center is invariant.
        expected = np.array([[.4974, .6072], [.25, .4], [.7604, .6312]])
        mapped = distort_points(points, profile)
        np.testing.assert_allclose(mapped, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(points, original)

        radial = LensProfile(cx=.25, cy=.4, anamorphic_ratio=2, k1=.25)
        radial_points = np.array([[.75, .6], [.25, .4]], dtype=np.float64)
        radial_original = radial_points.copy()
        # Offsets (1, .2) give r²=1.04 and radial=1.26, so
        # x=.25+1.26/2=.88 and y=.4+.2*1.26=.652.
        radial_expected = np.array([[.88, .652], [.25, .4]])
        radial_mapped = distort_points(radial_points, radial)
        np.testing.assert_allclose(radial_mapped, radial_expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(radial_points, radial_original)

        # The chosen mild coefficients have a well-behaved local inverse.
        mapped_before_inverse = mapped.copy()
        radial_mapped_before_inverse = radial_mapped.copy()
        np.testing.assert_allclose(inverse_points(mapped, profile), original,
                                   atol=1e-9, rtol=0)
        np.testing.assert_array_equal(mapped, mapped_before_inverse)
        np.testing.assert_allclose(inverse_points(radial_mapped, radial), radial_original,
                                   atol=1e-9, rtol=0)
        np.testing.assert_array_equal(radial_mapped, radial_mapped_before_inverse)


if __name__ == '__main__':
    unittest.main()
