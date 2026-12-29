"""Independent synthetic score oracle for rack focus measurements."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_focus_metrics import measure_rack_focus


def checker(amplitude_by_region):
    h, w = 9, 30
    names = ('near', 'focal', 'far')
    masks = {name: [[x // 10 == i for x in range(w)] for _ in range(h)]
             for i, name in enumerate(names)}
    frame = [[amplitude_by_region[x // 10] * ((x + y) % 2)
              for x in range(w)] for y in range(h)]
    return frame, masks


def oracle(amplitude, centers):
    # Every interior checker sample has Laplacian magnitude 4*A.
    return sum((4 * amplitude) ** 2 for _ in centers) / len(centers)


class FocusScoreOracleTests(unittest.TestCase):
    def test_analytic_scores_swaps_and_ranking(self):
        first, regions = checker((3, 2, 1))
        second, _ = checker((1, 2, 3))
        result = measure_rack_focus(first, second, regions)
        for name, a, b in zip(('near', 'focal', 'far'), (3, 2, 1), (1, 2, 3)):
            with self.subTest(region=name):
                self.assertAlmostEqual(result['frames'][0]['regions'][name]['sharpness'], oracle(a, range(56)))
                self.assertAlmostEqual(result['frames'][1]['regions'][name]['sharpness'], oracle(b, range(56)))
                self.assertAlmostEqual(result['sharpness_changes'][name], oracle(b, range(56))-oracle(a, range(56)))
                self.assertEqual(result['frames'][0]['regions'][name]['interior_pixels'], 56)
        self.assertEqual(result['frames'][0]['ranking'], [['near'], ['focal'], ['far']])
        self.assertEqual(result['frames'][1]['ranking'], [['far'], ['focal'], ['near']])

    def test_hole_enumerates_shared_eligible_centers(self):
        frame, regions = checker((3, 2, 1))
        second, _ = checker((2, 2, 2))
        coverage = [[True] * 30 for _ in range(9)]
        coverage[4][4] = False
        # Region bounds plus the complete 3x3 mask and coverage rule.
        expected = {name: [(y, x) for y in range(1, 8) for x in range(i*10+1, i*10+9)
                           if all(regions[name][y+dy][x+dx] and coverage[y+dy][x+dx]
                                  for dy in (-1, 0, 1) for dx in (-1, 0, 1))]
                    for i, name in enumerate(('near', 'focal', 'far'))}
        result = measure_rack_focus(frame, second, regions, valid_second=coverage)
        for name, amplitude in zip(('near', 'focal', 'far'), (3, 2, 1)):
            centers = expected[name]
            self.assertGreaterEqual(len(centers), 4)
            for fi, a in enumerate((amplitude, 2)):
                row = result['frames'][fi]['regions'][name]
                self.assertEqual(row['interior_pixels'], len(centers))
                self.assertAlmostEqual(row['sharpness'], oracle(a, centers))

    def test_insufficient_eligible_centers(self):
        frame, regions = checker((3, 2, 1))
        coverage = [[False] * 30 for _ in range(9)]
        with self.assertRaises(ValueError):
            measure_rack_focus(frame, frame, regions, coverage, coverage)


if __name__ == '__main__':
    unittest.main()
