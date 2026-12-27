import math
import unittest

from scripts.harness_thermal import FinArray, evaluate


def sample(**changes):
    values = dict(width_m=0.1, length_m=0.1, fin_height_m=0.02,
                  fin_thickness_m=0.001, fin_count=5, conductivity_w_mk=200,
                  convection_w_m2k=10, emissivity=0, ambient_c=20,
                  power_w=10, junction_case_c_w=1, case_sink_c_w=0.5,
                  min_boundary_gap_m=0.002, max_junction_c=150)
    values.update(changes)
    return FinArray(**values)


class ThermalTests(unittest.TestCase):
    def test_limiting_case(self):
        result = evaluate(sample(fin_height_m=0, power_w=1))
        self.assertAlmostEqual(result.gap_m, 0.02375)
        self.assertAlmostEqual(result.exposed_area_m2, 0.01)
        self.assertAlmostEqual(result.fin_efficiency, 1)
        self.assertAlmostEqual(result.resistance_c_w, 10)
        self.assertAlmostEqual(result.junction_c, 31.5)

    def test_zero_power_and_radiation(self):
        zero = evaluate(sample(power_w=0, emissivity=0.9))
        self.assertEqual(zero.junction_c, 20)
        self.assertEqual(zero.radiative_w, 0)
        hot = evaluate(sample(emissivity=0.9))
        self.assertGreater(hot.radiative_w, 0)
        self.assertAlmostEqual(hot.convective_w + hot.radiative_w, 10, places=7)
        self.assertLess(hot.junction_c, evaluate(sample()).junction_c)

    def test_density_and_choking(self):
        results = [evaluate(sample(fin_count=n)) for n in (2, 5, 10, 40)]
        self.assertGreater(results[0].junction_c, results[1].junction_c)
        self.assertGreater(results[1].junction_c, results[2].junction_c)
        self.assertTrue(results[-1].choked)
        self.assertFalse(results[2].choked)

    def test_invalid(self):
        for changes in (dict(width_m=0), dict(fin_count=1), dict(fin_count=101),
                        dict(fin_thickness_m=-1), dict(power_w=-1),
                        dict(ambient_c=-274), dict(emissivity=2),
                        dict(convection_w_m2k=0, emissivity=0),
                        dict(length_m=math.nan)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluate(sample(**changes))

    def test_overheated(self):
        self.assertTrue(evaluate(sample(max_junction_c=21)).overheated)
