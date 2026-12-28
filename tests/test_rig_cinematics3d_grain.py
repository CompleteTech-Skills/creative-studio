"""Display grain behavior independent of render scheduling."""
from copy import deepcopy
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_grain import apply_grain
from rig_errors import RigError


class GrainTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('film-grain', 'grain')
        self.effect['operation']['parameters'].update(strength=0.4, seed=42)
        self.image = [[(0.5, 0.5, 0.5, 1.0) for _ in range(32)] for _ in range(32)]

    def test_order_seed_and_global_random(self):
        state = random.getstate()
        expected = {n: apply_grain(self.image, self.effect, n) for n in range(4)}
        for n in [3, 1, 0, 2]:
            self.assertEqual(expected[n], apply_grain(self.image, self.effect, n))
        self.assertNotEqual(expected[0], expected[1])
        other = deepcopy(self.effect)
        other['operation']['parameters']['seed'] += 1
        self.assertNotEqual(expected[0], apply_grain(self.image, other, 0))
        self.assertEqual(random.getstate(), state)
        self.assertEqual(self.image[0][0], (0.5, 0.5, 0.5, 1.0))

    def test_integral_float_seed_matches_integer(self):
        image = [row[:2] for row in self.image[:2]]
        for seed in (0, 42, 1000000):
            effect = deepcopy(self.effect)
            for frame in (0, 3):
                with self.subTest(seed=seed, frame=frame):
                    effect['operation']['parameters']['seed'] = seed
                    expected = apply_grain(image, effect, frame)
                    effect['operation']['parameters']['seed'] = float(seed)
                    self.assertEqual(expected, apply_grain(image, effect, frame))

    def test_bypass_alpha_bounds_and_noise(self):
        for enabled, strength in [(False, 0.4), (True, 0.0)]:
            effect = deepcopy(self.effect)
            effect['enabled'] = enabled
            effect['operation']['parameters']['strength'] = strength
            self.assertEqual(apply_grain(self.image, effect, 5), self.image)
        image = [[(0.1, 0.8, 0.5, 0.0), (0.0, 1.0, 0.5, 0.3)]]
        out = apply_grain(image, self.effect, 0)
        self.assertEqual(out[0][0], image[0][0])
        self.assertEqual(out[0][1][3], 0.3)
        self.assertTrue(all(0 <= x <= 1 for p in out[0] for x in p))
        patch = apply_grain(self.image, self.effect, 0)
        deltas = [p[0] - 0.5 for row in patch for p in row]
        self.assertLessEqual(max(map(abs, deltas)), 0.4 * 0.1)
        self.assertLess(abs(sum(deltas) / len(deltas)), 0.003)
        self.assertTrue(any(x > 0 for x in deltas) and any(x < 0 for x in deltas))
        self.assertTrue(all(p[0] == p[1] == p[2] for row in patch for p in row))

    def test_invalid_inputs_even_when_disabled(self):
        for n in [-1, 1.5, True, '1']:
            with self.subTest(n=n), self.assertRaises(ValueError):
                apply_grain(self.image, self.effect, n)
        for x in [float('nan'), float('inf'), -0.01, 1.01]:
            for enabled in [True, False]:
                effect = deepcopy(self.effect); effect['enabled'] = enabled
                with self.subTest(x=x, enabled=enabled), self.assertRaises(ValueError):
                    apply_grain([[(x, 0.5, 0.5, 1.0)]], effect, 0)
        for bad in [[], [[(0.5, 0.5, 0.5)]], [[(0.5, 0.5, 0.5, 1)], []]]:
            with self.assertRaises(ValueError): apply_grain(bad, self.effect, 0)
        bad = deepcopy(self.effect); bad['operation']['parameters']['seed'] = -1
        with self.assertRaises(RigError): apply_grain(self.image, bad, 0)
        with self.assertRaises(ValueError): apply_grain(self.image, default_effect('exposure', 'e'), 0)


if __name__ == '__main__': unittest.main()
