"""Numerical selective-grade plus scene-linear alpha-over workflow."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_alpha import composite
from cinematics3d_contracts import default_effect
from cinematics3d_grade import apply_grade


class MaskedGradeCompositeTests(unittest.TestCase):
    def test_selective_grade_then_matted_composite_matches_linear_values(self):
        foreground = np.array([[
            [2.0, 0.5, 0.25, 0.0],   # transparent edge with hidden HDR color
            [0.4, 0.2, 0.1, 0.5],    # partially transparent graded pixel
            [0.25, 0.5, 1.5, 1.0],   # opaque HDR pixel outside selection
        ]], dtype=np.float64)
        background = [ [
            [0.2, 0.4, 0.6, 1.0],
            [0.2, 0.4, 0.6, 1.0],
            [0.2, 0.4, 0.6, 1.0],
        ] ]
        matte = [[1.0, 0.5, 0.0]]
        foreground_before = foreground.copy()
        background_before = deepcopy(background)
        matte_before = deepcopy(matte)

        grade = default_effect('color-grade', 'selected-grade')
        grade['operation']['parameters'].update(lift=0.1, gain=2.0)
        graded = foreground.copy()
        graded[:, :2, :] = apply_grade(foreground[:, :2, :], grade)
        np.testing.assert_allclose(graded[0, :2], [
            [4.2, 1.2, 0.7, 0.0],
            [1.0, 0.6, 0.4, 0.5],
        ], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(graded[..., 3], foreground[..., 3])
        np.testing.assert_array_equal(graded[0, 2], foreground[0, 2])

        over = default_effect('alpha-composite', 'matte-over')
        result = composite(graded.tolist(), background, matte, over,
                           alpha='straight', output_alpha='straight')
        expected = [[
            [0.2, 0.4, 0.6, 1.0],
            [0.4, 0.45, 0.55, 1.0],
            [0.2, 0.4, 0.6, 1.0],
        ]]
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.asarray(result)[..., 3], [[1.0, 1.0, 1.0]])
        np.testing.assert_array_equal(foreground, foreground_before)
        self.assertEqual(background, background_before)
        self.assertEqual(matte, matte_before)

        # Same straight colors represented as premultiplied RGB, with matching
        # premultiplied output converted back to straight for comparison.
        premultiplied_fg = graded.copy()
        premultiplied_fg[..., :3] *= premultiplied_fg[..., 3:4]
        premul = composite(premultiplied_fg.tolist(), background, matte, over,
                          alpha='premultiplied', output_alpha='premultiplied')
        premul_as_straight = np.array(premul, dtype=np.float64)
        premul_as_straight[..., :3] /= premul_as_straight[..., 3:4]
        np.testing.assert_allclose(premul_as_straight, expected, rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
