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
                 'H7/k6': (15, 1, 10, -10, 14),
                 'H7/p6': (15, 15, 24, -24, 0)},
            25: {'H7/g6': (21, -20, -7, 7, 41),
                 'H7/h6': (21, -13, 0, 0, 34),
                 'H7/k6': (21, 2, 15, -15, 19),
                 'H7/p6': (21, 22, 35, -35, -1)},
            50: {'H7/g6': (25, -25, -9, 9, 50),
                 'H7/h6': (25, -16, 0, 0, 41),
                 'H7/k6': (25, 2, 18, -18, 23),
                 'H7/p6': (25, 26, 42, -42, -1)},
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

    def test_all_table_bands_against_published_values(self):
        # Independent tables: ISO 286-1 fundamental deviations and IT grades.
        # https://mechsheet.com/tolerance/fundamental-deviations/
        # https://mechsheet.com/it-grades/
        rows = (
            (1, 3, 10, 6, -2, 0, 6), (3, 6, 12, 8, -4, 1, 12),
            (6, 10, 15, 9, -5, 1, 15), (10, 18, 18, 11, -6, 1, 18),
            (18, 30, 21, 13, -7, 2, 22), (30, 50, 25, 16, -9, 2, 26),
            (50, 80, 30, 19, -10, 2, 32), (80, 120, 35, 22, -12, 3, 37),
            (120, 180, 40, 25, -14, 3, 43), (180, 250, 46, 29, -15, 4, 50),
            (250, 315, 52, 32, -17, 4, 56), (315, 400, 57, 36, -18, 4, 62),
            (400, 500, 63, 40, -20, 5, 68),
        )
        for lo, hi, it7, it6, g, k, p in rows:
            for nominal in (1 if lo == 1 else math.nextafter(float(lo), math.inf), hi):
                for grade, ei, es in (('g6', g - it6, g), ('h6', -it6, 0),
                                      ('k6', k, k + it6), ('p6', p, p + it6)):
                    with self.subTest(nominal=nominal, grade=grade):
                        fit = calculate_fit(nominal, 'H7/' + grade)
                        self.assertEqual(fit['interval_mm'], [lo, hi])
                        self.assertEqual(fit['hole']['upper_deviation_um'], it7)
                        self.assertEqual((fit['shaft']['lower_deviation_um'],
                                          fit['shaft']['upper_deviation_um']), (ei, es))
                        self.assertEqual((fit['minimum_clearance_um'],
                                          fit['maximum_clearance_um']), (-es, it7 - ei))
                        self.assertAlmostEqual(fit['shaft']['lower_limit_mm'], nominal + ei / 1000)
                        self.assertAlmostEqual(fit['shaft']['upper_limit_mm'], nominal + es / 1000)

    def test_p6_fit_classification_at_contact_and_interference(self):
        self.assertEqual(calculate_fit(10, 'H7/p6')['classification'], 'transition')
        fit = calculate_fit(25, 'H7/p6')
        self.assertEqual(fit['maximum_clearance_um'], -1)
        self.assertEqual(fit['classification'], 'interference')

    def test_p6_between_10_and_18_has_same_fundamental_deviation(self):
        # The published fundamental-deviation table gives p=+18 in both
        # (10, 14] and (14, 18]; +23 is the adjacent r column.
        for nominal in (14, math.nextafter(14.0, math.inf), 16, 18):
            with self.subTest(nominal=nominal):
                fit = calculate_fit(nominal, 'H7/p6')
                self.assertEqual((fit['shaft']['lower_deviation_um'],
                                  fit['shaft']['upper_deviation_um']), (18, 29))
                self.assertEqual((fit['minimum_clearance_um'],
                                  fit['maximum_clearance_um']), (-29, 0))
                self.assertEqual(fit['classification'], 'transition')

    def test_h6_zero_minimum_is_clearance(self):
        for nominal in (1, 3, 6, 10, 18, 25, 30, 50, 80, 120, 180, 250, 315, 400, 500):
            with self.subTest(nominal=nominal):
                fit = calculate_fit(nominal, 'H7/h6')
                self.assertEqual(fit['minimum_clearance_um'], 0)
                self.assertGreater(fit['maximum_clearance_um'], 0)
                self.assertEqual(fit['classification'], 'clearance')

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
