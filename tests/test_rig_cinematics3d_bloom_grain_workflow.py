"""Integration of scene-linear bloom and explicitly converted display grain."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_bloom import apply_effect as apply_bloom
from cinematics3d_contracts import default_effect
from cinematics3d_grain import apply_grain


def effect(kind, **parameters):
    result = default_effect(kind, kind)
    result['operation']['parameters'].update(parameters)
    return result


def display_conversion(linear):
    """Test-owned bounded conversion: clamp scene-linear RGB to [0, 1]."""
    return [[tuple(float(v) for v in (*np.clip(pixel[:3], 0, 1), pixel[3]))
             for pixel in row] for row in linear]


class BloomGrainWorkflowTests(unittest.TestCase):
    def test_bloom_boundary_grain_frames_alpha_and_alpha_modes(self):
        # Sparse 9x9 source puts a covered neighbor four samples away, inside
        # bloom's explicit radius. The center is HDR and the corner is clear.
        straight = np.zeros((9, 9, 4), dtype=np.float64)
        straight[4, 4] = (4.0, 2.0, 0.5, 0.5)
        straight[4, 8] = (0.2, 0.3, 0.4, 1.0)
        straight[0, 0] = (0.0, 0.0, 0.0, 0.0)
        premult = straight.copy()
        premult[..., :3] *= premult[..., 3:4]
        bloom = effect('bloom', threshold=1.0, strength=1.0)
        grain = effect('film-grain', strength=0.8, seed=271)

        inputs = (straight.copy(), premult.copy())
        linear_straight = apply_bloom(straight, bloom, alpha='straight')
        linear_premult = apply_bloom(premult, bloom, alpha='premultiplied')
        self.assertTrue(np.array_equal(straight, inputs[0]))
        self.assertTrue(np.array_equal(premult, inputs[1]))
        np.testing.assert_allclose(linear_straight[4, 8, :3], linear_premult[4, 8, :3] / linear_premult[4, 8, 3], rtol=0, atol=1e-15)
        self.assertEqual(linear_straight[0, 0, 3], 0.0)
        self.assertEqual(linear_premult[0, 0, 3], 0.0)
        self.assertEqual(linear_straight[4, 8, 3], 1.0)
        self.assertEqual(linear_premult[4, 8, 3], 1.0)

        display = display_conversion(linear_straight)
        original_display = display_conversion(straight)
        self.assertGreater(display[4][8][0], original_display[4][8][0])
        # Independent expected red at (4,8): the 9x9 separable 9-wide box
        # contains one covered excess (4 - 1) * 0.5 over 81 taps, added to .2.
        self.assertAlmostEqual(linear_straight[4, 8, 0], 0.2 + 1.5 / 81, places=14)

        disabled = deepcopy(bloom)
        disabled['enabled'] = False
        no_bloom = apply_bloom(straight, disabled, alpha='straight')
        self.assertEqual(no_bloom[4, 8, 0], straight[4, 8, 0])
        self.assertEqual(display_conversion(no_bloom)[4][8][0], original_display[4][8][0])

        frames = {n: apply_grain(display, grain, n) for n in (7, 2, 11)}
        for n in (11, 7, 2):
            self.assertEqual(frames[n], apply_grain(display, grain, n))
        self.assertNotEqual(frames[7], frames[2])
        self.assertEqual(frames[7][0][0], display[0][0])
        self.assertEqual(frames[7][4][8][3], display[4][8][3])
        # Grain adds one common RGB offset, bounded by .1 * strength.
        base = display[4][8]
        changed = frames[7][4][8]
        self.assertAlmostEqual(changed[0] - base[0], changed[1] - base[1], places=15)
        self.assertLessEqual(abs(changed[0] - base[0]), 0.08)
        self.assertEqual(display_conversion(linear_straight), display)


if __name__ == '__main__':
    unittest.main()
