import math
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from harness_thermal import FinArray, evaluate


def sample(**changes):
    values = dict(width_m=0.1, length_m=0.1, fin_height_m=0.02,
                  fin_thickness_m=0.001, fin_count=5, conductivity_w_mk=200,
                  convection_w_m2k=10, emissivity=0, ambient_c=20,
                  power_w=10, junction_case_c_w=1, case_sink_c_w=0.5,
                  min_boundary_gap_m=0.002, max_junction_c=150)
    values.update(changes)
    return FinArray(**values)


class ThermalTests(unittest.TestCase):
    def test_isolated_discovery(self):
        result = subprocess.run(
            [sys.executable, '-I', '-m', 'unittest', 'discover',
             '-s', str(Path(__file__).resolve().parent), '-p', 'test_harness_thermal.py',
             '-k', 'test_limiting_case'],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Ran 1 test', result.stderr)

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

    def test_gap_at_boundary(self):
        for width, count, minimum in ((0.022, 8, 0.002), (0.100099, 100, 1e-6)):
            for offset, choked in ((-1e-12, True), (0, False), (1e-12, False)):
                with self.subTest(width=width, offset=offset):
                    result = evaluate(sample(width_m=width + offset, fin_count=count,
                                             min_boundary_gap_m=minimum))
                    self.assertEqual(result.choked, choked)

    def test_fully_packed_fins_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(sample(width_m=0.003, fin_count=5, fin_thickness_m=0.0006))
        result = evaluate(sample(width_m=0.003000001, fin_count=5,
                                 fin_thickness_m=0.0006))
        self.assertGreater(result.gap_m, 0)

    def test_radiation_junction_at_boundary(self):
        for power, overheated in ((0.98760345125098 - 1e-10, False),
                                  (0.98760345125098, False),
                                  (0.98760345125098 + 1e-10, True)):
            with self.subTest(power=power):
                result = evaluate(sample(width_m=0.125, length_m=0.125,
                                         fin_count=4, fin_thickness_m=0.001953125,
                                         fin_height_m=0, convection_w_m2k=0,
                                         emissivity=1, ambient_c=25, power_w=power,
                                         junction_case_c_w=0, case_sink_c_w=0,
                                         max_junction_c=35))
                self.assertEqual(result.overheated, overheated)

    def test_junction_at_boundary(self):
        # A flat plate with 1 W/K conductance rises by 0.2 degrees at 0.2 W.
        for limit, overheated in ((0.3 - 1e-12, True), (0.3, False),
                                  (0.3 + 1e-12, False)):
            with self.subTest(limit=limit):
                result = evaluate(sample(width_m=0.5, length_m=1, fin_height_m=0,
                                         convection_w_m2k=2, ambient_c=0.1, power_w=0.2,
                                         junction_case_c_w=0, case_sink_c_w=0,
                                         max_junction_c=limit))
                self.assertEqual(result.overheated, overheated)

    def test_overheated(self):
        self.assertTrue(evaluate(sample(max_junction_c=21)).overheated)
