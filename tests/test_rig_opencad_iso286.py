"""Independent reference checks for ISO 286 H7 shaft/hole fits."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_iso286 import calculate_fit


class ISO286FitTests(unittest.TestCase):
    # ISO 286-1 / ISO 286-2 tabulated micrometer deviations. Diameter bands
    # have the lower endpoint excluded and upper endpoint included; H7 has
    # lower deviation zero. Results are limits, not rounded nominal inputs.
    def test_independent_h7_reference_values(self):
        expected = {
            10: {'H7/g6': (15, -14, -5, 5, 29),
                 'H7/h6': (15, -9, 0, 0, 24),
                 'H7/k6': (15, -8, 1, -1, 23),
                 'H7/p6': (15, 6, 15, -15, 9)},
            25: {'H7/g6': (21, -20, -7, 7, 41),
                 'H7/h6': (21, -13, 0, 0, 34),
                 'H7/k6': (21, -11, 2, -2, 32),
                 'H7/p6': (21, 9, 22, -22, 12)},
            50: {'H7/g6': (25, -25, -9, 9, 50),
                 'H7/h6': (25, -16, 0, 0, 41),
                 'H7/k6': (25, -14, 2, -2, 39),
                 'H7/p6': (25, 11, 27, -27, 14)},
        }
        for nominal, fits in expected.items():
            for designation, (hole_es, shaft_ei, shaft_es, clearance_min, clearance_max) in fits.items():
                with self.subTest(nominal=nominal, designation=designation):
                    report = calculate_fit(nominal, designation)
                    self.assertEqual(report['hole']['lower_deviation_um'], 0)
                    self.assertEqual(report['hole']['upper_deviation_um'], hole_es)
                    self.assertEqual(report['shaft']['lower_deviation_um'], shaft_ei)
                    self.assertEqual(report['shaft']['upper_deviation_um'], shaft_es)
                    self.assertEqual(report['minimum_clearance_um'], clearance_min)
                    self.assertEqual(report['maximum_clearance_um'], clearance_max)
                    self.assertEqual(report['nominal_mm'], nominal)
                    self.assertEqual(report['designation'], designation)

    def test_standard_step_boundary_endpoint_convention(self):
        for edge, previous_step, next_step, previous_it, next_it in (
                (3, [1, 3], [3, 6], 10, 12),
                (6, [3, 6], [6, 10], 12, 15),
                (10, [6, 10], [10, 18], 15, 18)):
            at = calculate_fit(edge, 'H7/g6')
            below = calculate_fit(math.nextafter(float(edge), 0), 'H7/g6')
            above = calculate_fit(math.nextafter(float(edge), math.inf), 'H7/g6')
            with self.subTest(edge=edge):
                self.assertEqual(below['interval_mm'], previous_step)
                self.assertEqual(at['interval_mm'], previous_step)
                self.assertEqual(above['interval_mm'], next_step)
                self.assertEqual(at['hole']['upper_deviation_um'], previous_it)
                self.assertEqual(above['hole']['upper_deviation_um'], next_it)

    def test_transition_fit_does_not_claim_guaranteed_interference(self):
        report = calculate_fit(25, 'H7/k6')
        self.assertLess(report['minimum_clearance_um'], 0)
        self.assertGreater(report['maximum_clearance_um'], 0)
        self.assertEqual(report['classification'], 'transition')

    def test_unknown_designation_rejected(self):
        for designation in ('H7/f6', 'h7/g6', 'H7/k7', '', None):
            with self.subTest(designation=designation), self.assertRaises(ValueError):
                calculate_fit(10, designation)

    def test_invalid_nominal_sizes_rejected(self):
        for nominal in (0, -1, 0.999, 500.0001, float('nan'), float('inf'), True, '10'):
            with self.subTest(nominal=nominal), self.assertRaises(ValueError):
                calculate_fit(nominal, 'H7/g6')


if __name__ == '__main__':
    unittest.main()
