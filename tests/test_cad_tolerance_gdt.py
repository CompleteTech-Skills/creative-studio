"""Tests for measured-cylinder position and material condition."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cad_tolerance_gdt import evaluate_true_position


class TruePositionTests(unittest.TestCase):
    def evaluate(self, **kwargs):
        args = dict(largest_inscribed_m=0.0046, smallest_circumscribed_m=0.0046,
                    minimum_m=0.0045, maximum_m=0.0047, surface="hole",
                    modifier="MMC", dx_m=0.00006, dy_m=0.0,
                    nominal_tolerance_m=0.00008)
        args.update(kwargs)
        return evaluate_true_position(**args)

    def test_hole_mmc_and_rfs(self):
        mmc = self.evaluate()
        rfs = self.evaluate(modifier="RFS")
        self.assertAlmostEqual(mmc.deviation_m, 0.00012)
        self.assertAlmostEqual(mmc.bonus_m, 0.0001)
        self.assertAlmostEqual(mmc.allowed_tolerance_m, 0.00018)
        self.assertTrue(mmc.passed)
        self.assertEqual(rfs.bonus_m, 0)
        self.assertFalse(rfs.passed)

    def test_shaft_mmc_example(self):
        result = self.evaluate(surface="shaft", minimum_m=0.0079, maximum_m=0.008,
                               largest_inscribed_m=0.00794, smallest_circumscribed_m=0.00796)
        self.assertAlmostEqual(result.bonus_m, 0.00004)

    def test_lmc_uses_other_measured_cylinder_and_reversed_sign(self):
        hole = self.evaluate(modifier="LMC", largest_inscribed_m=0.00452,
                             smallest_circumscribed_m=0.00465)
        shaft = self.evaluate(surface="shaft", modifier="LMC", minimum_m=0.0079,
                              maximum_m=0.008, largest_inscribed_m=0.00793,
                              smallest_circumscribed_m=0.00799)
        self.assertAlmostEqual(hole.bonus_m, 0.00005)
        self.assertAlmostEqual(shaft.bonus_m, 0.00003)

    def test_boundaries_and_size_failures(self):
        for surface, modifier, size, expected in [
            ("hole", "MMC", 0.0045, 0), ("hole", "MMC", 0.0047, 0.0002),
            ("shaft", "MMC", 0.0047, 0), ("shaft", "MMC", 0.0045, 0.0002),
            ("hole", "LMC", 0.0047, 0), ("shaft", "LMC", 0.0045, 0),
        ]:
            with self.subTest(surface=surface, modifier=modifier, size=size):
                result = self.evaluate(surface=surface, modifier=modifier,
                    largest_inscribed_m=size, smallest_circumscribed_m=size,
                    dx_m=0, dy_m=0)
                self.assertAlmostEqual(result.bonus_m, expected)
                self.assertTrue(result.passed)
        for size in (0.00449, 0.00471):
            for modifier in ("MMC", "LMC", "RFS"):
                result = self.evaluate(modifier=modifier, largest_inscribed_m=size,
                                       smallest_circumscribed_m=size, dx_m=0)
                self.assertFalse(result.passed)
                self.assertEqual(result.bonus_m, 0)
        self.assertTrue(self.evaluate(modifier="RFS", dx_m=0.00004).passed)
        self.assertFalse(self.evaluate(modifier="RFS", dx_m=0.00004001).passed)

    def test_bonus_boundary(self):
        for surface, modifier in (("hole", "MMC"), ("shaft", "LMC")):
            with self.subTest(surface=surface, modifier=modifier):
                args = dict(surface=surface, modifier=modifier,
                            minimum_m=0.0079, maximum_m=0.008,
                            largest_inscribed_m=0.00793, smallest_circumscribed_m=0.00799)
                allowed = self.evaluate(**args, dx_m=0).allowed_tolerance_m
                self.assertTrue(self.evaluate(**args, dx_m=allowed / 2).passed)
                self.assertFalse(self.evaluate(**args, dx_m=0.00005500000000001).passed)

    def test_small_bonus_does_not_grant_diameter_scale_slack(self):
        for surface, modifier, size in (
            ("hole", "MMC", math.nextafter(1.0, math.inf)),
            ("shaft", "LMC", math.nextafter(1.0, math.inf)),
            ("shaft", "MMC", math.nextafter(2.0, -math.inf)),
            ("hole", "LMC", math.nextafter(2.0, -math.inf)),
        ):
            with self.subTest(surface=surface, modifier=modifier):
                bonus = size - 1.0 if size < 1.5 else 2.0 - size
                args = dict(surface=surface, modifier=modifier, minimum_m=1.0,
                            maximum_m=2.0, largest_inscribed_m=size,
                            smallest_circumscribed_m=size, nominal_tolerance_m=0,
                            dy_m=0)
                boundary = self.evaluate(**args, dx_m=bonus / 2)
                excessive = self.evaluate(**args, dx_m=bonus)
                self.assertEqual(boundary.allowed_tolerance_m, bonus)
                self.assertTrue(boundary.passed)
                self.assertEqual(excessive.deviation_m, 2 * bonus)
                self.assertFalse(excessive.passed)

    def test_position_rounding_slack_is_at_tolerance_scale(self):
        allowed = 1.0
        near = math.nextafter(allowed, math.inf)
        far = math.nextafter(math.nextafter(near, math.inf), math.inf)
        self.assertTrue(self.evaluate(modifier="RFS", nominal_tolerance_m=allowed,
                                      dx_m=near / 2, dy_m=0).passed)
        self.assertFalse(self.evaluate(modifier="RFS", nominal_tolerance_m=allowed,
                                       dx_m=far / 2, dy_m=0).passed)

    def test_each_diameter_must_meet_size_limits(self):
        for surface in ("hole", "shaft"):
            for modifier in ("MMC", "LMC", "RFS"):
                for sizes in (dict(largest_inscribed_m=0.00449),
                              dict(smallest_circumscribed_m=0.00471)):
                    with self.subTest(surface=surface, modifier=modifier, **sizes):
                        result = self.evaluate(surface=surface, modifier=modifier, dx_m=0, **sizes)
                        self.assertFalse(result.passed)
                        self.assertEqual(result.bonus_m, 0)

    def test_measured_diameter_order(self):
        with self.assertRaises(ValueError):
            self.evaluate(largest_inscribed_m=0.00465, smallest_circumscribed_m=0.00455)
        self.assertTrue(self.evaluate(largest_inscribed_m=0.0046,
                                      smallest_circumscribed_m=0.0046).passed)

    def test_two_axis_deviation(self):
        self.assertAlmostEqual(self.evaluate(dx_m=0.00003, dy_m=0.00004).deviation_m, 0.0001)

    def test_invalid_inputs(self):
        for kwargs in (dict(surface="other"), dict(modifier="other"),
                       dict(minimum_m=0.005), dict(nominal_tolerance_m=-1),
                       dict(dx_m=math.nan), dict(maximum_m=math.inf),
                       dict(largest_inscribed_m=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.evaluate(**kwargs)


if __name__ == "__main__":
    unittest.main()
