"""Numerical acceptance checks for the flat-plate limit of FinArray."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from harness_thermal import FinArray, evaluate


def flat_plate(**changes):
    values = dict(
        width_m=0.2,
        length_m=0.3,
        fin_height_m=0.0,
        fin_thickness_m=0.001,
        fin_count=4,
        conductivity_w_mk=200.0,
        convection_w_m2k=5.0,
        emissivity=0.0,
        ambient_c=20.0,
        power_w=3.0,
        junction_case_c_w=0.4,
        case_sink_c_w=0.6,
        min_boundary_gap_m=0.001,
        max_junction_c=100.0,
    )
    values.update(changes)
    return FinArray(**values)


class FlatPlateRegressionTests(unittest.TestCase):
    def test_flat_plate_heat_balance_and_temperature_rises(self):
        spec = flat_plate()
        original = deepcopy(spec)

        result = evaluate(spec)

        # The area is 0.06 m²; h*A is 0.3 W/K, so the sink rises 10°C.
        self.assertAlmostEqual(result.exposed_area_m2, 0.06, delta=1e-14)
        self.assertAlmostEqual(result.convective_w, 3.0, delta=1e-12)
        self.assertEqual(result.radiative_w, 0.0)
        self.assertAlmostEqual(result.resistance_c_w, 1.0 / 0.3, delta=1e-12)
        sink_c = result.junction_c - spec.power_w * (spec.junction_case_c_w + spec.case_sink_c_w)
        self.assertAlmostEqual(sink_c, 30.0, delta=1e-12)
        self.assertAlmostEqual(result.convective_w,
                               5.0 * 0.06 * (sink_c - 20.0), delta=1e-12)
        self.assertAlmostEqual(result.junction_c, 33.0, delta=1e-12)
        self.assertAlmostEqual(result.convective_w + result.radiative_w,
                               spec.power_w, delta=1e-12)
        self.assertEqual(spec, original)

    def test_zero_power_flat_plate_has_no_temperature_rise_or_heat_loss(self):
        spec = flat_plate(power_w=0.0)
        original = deepcopy(spec)

        result = evaluate(spec)

        self.assertAlmostEqual(result.exposed_area_m2, 0.06, delta=1e-14)
        self.assertEqual(result.junction_c, spec.ambient_c)
        self.assertEqual(result.convective_w, 0.0)
        self.assertEqual(result.radiative_w, 0.0)
        self.assertEqual(result.convective_w + result.radiative_w, spec.power_w)
        self.assertEqual(spec, original)


if __name__ == '__main__':
    unittest.main()
