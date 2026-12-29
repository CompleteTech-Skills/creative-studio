"""Axial clearance acceptance for a shaft, bearing, collar and housing (mm)."""

from itertools import product
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_tolerance_stackup import analyze_1d


class AxialClearanceAcceptanceTests(unittest.TestCase):
    def test_clearance_corners_rss_and_order(self):
        # All distances start at the housing's left face. The shaft shoulder
        # is at shaft_length; the bearing and collar extend to its right.
        # Binary fractions make the zero-clearance boundary exact.
        for collar_length, expected_min, expected_pass in (
            (1.5, 0.125, True),
            (1.625, 0.0, True),
            (1.75, -0.125, False),
        ):
            with self.subTest(collar_length=collar_length):
                parts = [
                    dict(name='housing', nominal=10, lower=-0.0625, upper=0.25, sensitivity=1),
                    dict(name='shaft', nominal=6, lower=-0.125, upper=0.0625, sensitivity=-1),
                    dict(name='bearing', nominal=2, lower=-0.0625, upper=0.125, sensitivity=-1),
                    dict(name='collar', nominal=collar_length, lower=-0.125, upper=0.125, sensitivity=-1),
                ]
                # Enumerate physical endpoints independently of sensitivities
                # and the stack-up algorithm, constructing actual positions.
                endpoints = [(p['nominal'] + p['lower'], p['nominal'] + p['upper'])
                             for p in parts]
                gaps = []
                for housing, shaft, bearing, collar in product(*endpoints):
                    shoulder_position = shaft
                    collar_right_face = shoulder_position + bearing + collar
                    gaps.append(housing - collar_right_face)
                nominal_gap = 10 - (6 + 2 + collar_length)
                self.assertGreater(nominal_gap, 0)
                self.assertEqual(min(gaps), expected_min)

                # The documented RSS model centers each independent Gaussian
                # on nominal, with sigma equal to interval width divided by 6.
                variances = {p['name']: ((high - low) / 6) ** 2
                             for p, (low, high) in zip(parts, endpoints)}
                total_variance = sum(variances.values())
                expected_shares = {name: 100 * value / total_variance
                                   for name, value in variances.items()}
                for ordered_parts in (parts, list(reversed(parts))):
                    result = analyze_1d(ordered_parts, min_gap=0, max_gap=2,
                                        cpk_target=0)
                    self.assertAlmostEqual(result['wc_min'], min(gaps))
                    self.assertAlmostEqual(result['wc_max'], max(gaps))
                    self.assertAlmostEqual(result['rss_mean'], nominal_gap)
                    self.assertAlmostEqual(result['rss_std'], math.sqrt(total_variance))
                    self.assertEqual(result['diagnostics'], {
                        'worst_case_pass': expected_pass,
                        'cpk_pass': True,
                        'pass': expected_pass,
                    })
                    shares = {row['name']: row['percent']
                              for row in result['variance_shares']}
                    self.assertEqual(shares.keys(), expected_shares.keys())
                    for name, expected in expected_shares.items():
                        self.assertAlmostEqual(shares[name], expected)


if __name__ == '__main__':
    unittest.main()
