import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_ies import parse_ies


def fixture(vertical='0 90 180', horizontal='0', samples='10 10 10',
            counts='3 1', multiplier='1', version='2002', dimensions='1 1 1'):
    return (f'IESNA:LM-63-{version}\n[TEST] inline\nTILT=NONE\n'
            f'1 1000 {multiplier} {counts} 1 2 {dimensions}\n'
            f'1 1 10\n{vertical}\n{horizontal}\n{samples}\n')


class IESTests(unittest.TestCase):
    def test_signed_opening_dimensions(self):
        for version in ('1995', '2002'):
            for dimensions in ('-1 0 0', '-1 -2 0', '1 2 -3', '-1 -2 -3'):
                with self.subTest(version=version, dimensions=dimensions):
                    data = parse_ies(fixture(version=version, dimensions=dimensions))
                    self.assertAlmostEqual(data.luminous_flux(), 40 * math.pi, places=9)
        for fields in ('-1 1 10', '1 -1 10', '1 1 -10'):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                parse_ies(fixture().replace('1 1 10\n', fields + '\n'))

    def test_nearly_coincident_vertical_angles(self):
        data = parse_ies(fixture(vertical='0 29 29.000000000000004 90',
                                 counts='4 1', samples='10 10 10 10'))
        self.assertAlmostEqual(data.luminous_flux(), 20 * math.pi, places=9)
        data = parse_ies(fixture(vertical='0 29 29.000000000000004 90',
                                 counts='4 1', samples='10 0 20 10'))
        self.assertTrue(math.isfinite(data.luminous_flux()))
        with self.assertRaises(ValueError):
            parse_ies(fixture(vertical='0 5e-324 90', samples='10 10 10'))

    def test_narrow_ramp_at_south_pole(self):
        data = parse_ies(fixture(vertical='0 179.99999999999997 180',
                                 samples='0 0 1e32'))
        width = math.radians(180 - float('179.99999999999997'))
        expected = 2 * math.pi * 1e32 * (width**2 / 6 - width**4 / 120)
        self.assertAlmostEqual(data.luminous_flux() / expected, 1.0, places=14)

    def test_integer_fields_are_checked_before_float_rounding(self):
        for old, new in (('1 1000', '1.0000000000000001 1000'),
                         ('3 1 1 2', '3.0000000000000001 1 1 2'),
                         ('3 1 1 2', '3 1.0000000000000001 1 2'),
                         ('3 1 1 2', '3 1 1.0000000000000001 2'),
                         ('3 1 1 2', '3 1 1 2.0000000000000001')):
            with self.subTest(field=new), self.assertRaises(ValueError):
                parse_ies(fixture().replace(old, new, 1))
        self.assertEqual(parse_ies(fixture(counts='3.0 1e0')).lamp_count, 1)

    def test_constant_intensity_all_symmetries(self):
        for angles, rows in [('0', 1), ('0 90', 2), ('0 180', 2), ('0 180 360', 3)]:
            with self.subTest(angles=angles):
                data = parse_ies(fixture(horizontal=angles, counts=f'3 {rows}',
                                         samples=' '.join(['5'] * (3 * rows)), multiplier='2', version='1995'))
                self.assertAlmostEqual(data.luminous_flux(), 40 * math.pi, places=9)
                self.assertAlmostEqual(data.sample_candela(42, -17), 10)

    def test_asymmetric_interpolation_and_wrap(self):
        data = parse_ies(fixture(vertical='0 180', horizontal='0 90 180 270 360',
                                 counts='2 5', samples='10 20 20 30 30 40 40 50 10 20'))
        self.assertAlmostEqual(data.sample_candela(90, 45), 20)
        self.assertAlmostEqual(data.sample_candela(90, 315), 30)
        self.assertAlmostEqual(data.sample_candela(90, -0.000001), data.sample_candela(90, 359.999999))
        self.assertAlmostEqual(data.luminous_flux(), 120 * math.pi, places=9)

    def test_vertical_integration_and_missing_hemisphere(self):
        data = parse_ies(fixture(vertical='0 180', counts='2 1', samples='0 180'))
        self.assertAlmostEqual(data.luminous_flux(), 360 * math.pi, places=9)
        data = parse_ies(fixture(vertical='0 90', counts='2 1', samples='10 10'))
        self.assertAlmostEqual(data.luminous_flux(), 20 * math.pi, places=9)
        self.assertEqual(data.sample_candela(100, 0), 0)

    def test_quadrant_and_bilateral_reflection(self):
        for endpoint in (90, 180):
            data = parse_ies(fixture(vertical='0 180', horizontal=f'0 {endpoint}',
                                     counts='2 2', samples='10 10 30 30'))
            self.assertAlmostEqual(data.sample_candela(45, -45), data.sample_candela(45, 45))
            self.assertAlmostEqual(data.sample_candela(45, 360 - endpoint), 30)

    def test_crosswise_bilateral_reflection_and_flux(self):
        data = parse_ies(fixture(horizontal='90 180 270', counts='3 3',
                                 samples='10 10 10 30 30 30 50 50 50'))
        self.assertEqual(data.horizontal_angles, (90, 180, 270))
        cases = ((90, 10), (135, 20), (45, 20), (180, 30), (0, 30),
                 (225, 40), (315, 40), (270, 50))
        for phi, expected in cases:
            for turns in (0, 1, -1, 10**310, -10**310):
                with self.subTest(phi=phi, turns=turns):
                    self.assertEqual(data.sample_candela(42, phi + 360 * turns), expected)
        self.assertAlmostEqual(data.luminous_flux(), 120 * math.pi, places=9)

    def test_crosswise_reflection_preserves_small_signed_offsets(self):
        data = parse_ies(fixture(horizontal='90 180 270', counts='3 3',
                                 samples='9e16 9e16 9e16 0 0 0 18e16 18e16 18e16'))
        self.assertAlmostEqual(data.sample_candela(42, 1e-14), 10)
        self.assertAlmostEqual(data.sample_candela(42, -1e-14), 20)

    def test_reject_malformed_crosswise_grids(self):
        for angles in ('90', '0 270', '89 270', '90 180', '90 271', '90 360',
                       '90 180 180 270', '90 200 180 270',
                       '90.000000000000001 270', '90 269.99999999999999'):
            with self.subTest(angles=angles), self.assertRaises(ValueError):
                rows = len(angles.split())
                parse_ies(fixture(horizontal=angles, counts=f'3 {rows}',
                                  samples=' '.join(['10'] * (3 * rows))))

    def test_large_integer_turns(self):
        for endpoint, expected in ((90, 20), (180, 15), (360, 15)):
            full = endpoint == 360
            data = parse_ies(fixture(vertical='0 180',
                                     horizontal='0 180 360' if full else f'0 {endpoint}',
                                     counts='2 3' if full else '2 2',
                                     samples='10 10 30 30 10 10' if full else '10 10 30 30'))
            for turns in (10**16, -10**16, 10**310, -10**310):
                with self.subTest(endpoint=endpoint, turns=turns):
                    self.assertEqual(data.sample_candela(45, 360 * turns + 45), expected)

    def test_narrow_reflected_interval(self):
        for endpoint in (90, 180):
            data = parse_ies(fixture(vertical='0 90', horizontal=f'0 1e-14 {endpoint}',
                                     counts='2 3', samples='10 10 10 30 10 10'))
            for phi in (-1e-14, 1e-14):
                with self.subTest(endpoint=endpoint, phi=phi):
                    self.assertEqual(data.sample_candela(90, phi), 30)

    def test_equivalent_azimuths_on_close_grid_lines(self):
        data = parse_ies(fixture(vertical='0 90', horizontal='0 1 1.00000000000001 360',
                                 counts='2 4', samples='0 0 0 10 0 30 0 0'))
        for phi in (1, -359, -719, 1 - 360 * 10**16):
            with self.subTest(phi=phi):
                self.assertEqual(data.sample_candela(90, phi), 10)

    def test_negative_azimuth_between_close_grid_lines(self):
        step = math.ulp(360.0)
        angles = f'0 {360 - 2 * step} {360 - step} 360'
        data = parse_ies(fixture(vertical='0 90', horizontal=angles,
                                 counts='2 4', samples='0 0 0 10 0 30 0 0'))
        self.assertEqual(data.sample_candela(90, -1.5 * step), 20)

    def test_small_weight_below_upper_endpoint(self):
        lower = 1.0000000000000213
        query = math.nextafter(90.0, 0.0)
        expected = 1e17 * (90 - query) / (90 - lower)
        vertical = parse_ies(fixture(vertical=f'0 {lower} 90', samples='0 1e17 0'))
        horizontal = parse_ies(fixture(vertical='0 90', horizontal=f'0 {lower} 90',
                                       counts='2 3', samples='0 0 0 1e17 0 0'))
        with self.subTest(axis='vertical'):
            self.assertAlmostEqual(vertical.sample_candela(query, 0), expected)
        with self.subTest(axis='horizontal'):
            self.assertAlmostEqual(horizontal.sample_candela(90, query), expected)

    def test_tiny_offset_with_large_intensity(self):
        data = parse_ies(fixture(vertical='0 90', horizontal='0 270 360',
                                 counts='2 3', samples='0 0 0 1e100 0 0'))
        expected = 1e100 * math.ulp(0.0) / 90
        self.assertAlmostEqual(data.sample_candela(90, -math.ulp(0.0)) / expected, 1)

    def test_subnormal_interpolation_across_rows(self):
        q = math.ulp(0.0)
        for upper, expected in ((90, q), (450, 3 * q)):
            data = parse_ies(fixture(vertical='0 90', horizontal='0 90',
                                     counts='2 2', samples=f'0 90 0 {upper}'))
            with self.subTest(upper=upper):
                self.assertEqual(data.sample_candela(q, 0), q)
                self.assertEqual(data.sample_candela(q, 90), (upper // 90) * q)
                self.assertEqual(data.sample_candela(q, 45), expected)

    def test_negative_azimuth_near_full_wrap(self):
        data = parse_ies(fixture(vertical='0 90', horizontal='0 270 360',
                                 counts='2 3', samples='0 0 0 9e16 0 0'))
        self.assertAlmostEqual(data.sample_candela(90, -1e-14), 10)

    def test_narrow_ramp_at_north_pole(self):
        data = parse_ies(fixture(vertical='0 1e-170 90', samples='1e100 0 0'))
        width = math.radians(1e-170)
        expected = 2 * math.pi * 1e100 * width * width / 6
        self.assertAlmostEqual(data.luminous_flux() / expected, 1.0, places=14)

    def test_narrow_horizontal_ramp(self):
        data = parse_ies(fixture(horizontal='0 5e-324 90', counts='3 3',
                                 samples='1e100 1e100 1e100 0 0 0 0 0 0'))
        expected = 4 * math.radians(1e100 * 5e-324)
        self.assertAlmostEqual(data.luminous_flux() / expected, 1.0, places=14)

    def test_subnormal_horizontal_flux(self):
        data = parse_ies(fixture(horizontal='0 5e-324 90', counts='3 3',
                                 samples='40 40 40 0 0 0 0 0 0'))
        self.assertEqual(data.luminous_flux(), 3 * math.ulp(0.0))

        # A plateau and a ramp together span 1.5 steps at full intensity.
        data = parse_ies(fixture(horizontal='0 5e-324 1e-323 90', counts='3 4',
                                 samples='5 5 5 5 5 5 0 0 0 0 0 0'))
        self.assertEqual(data.luminous_flux(), math.ulp(0.0))

    def test_subnormal_polar_flux(self):
        # The ramp integrates to pi/3 times the squared width in radians
        # to leading order, about 0.65 times the smallest positive float.
        data = parse_ies(fixture(vertical='0 1e-160 90', samples='1 0 0'))
        self.assertEqual(data.luminous_flux(), math.ulp(0.0))

    def test_numeric_underflow(self):
        for value in ('-1e-330', '1e-330'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_ies(fixture(samples=f'{value} 0 0', multiplier='1e100'))
        with self.assertRaises(ValueError):
            parse_ies(fixture(samples='1e-230 0 0', multiplier='1e-100'))
        with self.assertRaises(ValueError):
            parse_ies(fixture(vertical='-1e-330 90 180'))
        self.assertEqual(parse_ies(fixture(samples='-0 0e-330 0')).luminous_flux(), 0)

    def test_reject_subnormal_candela(self):
        for sample, multiplier in (('3e-324', '1e100'), ('1e100', '3e-324'),
                                   ('3e-224', '1e-100')):
            with self.subTest(sample=sample, multiplier=multiplier), self.assertRaises(ValueError):
                parse_ies(fixture(samples=' '.join([sample] * 3), multiplier=multiplier))
        minimum = str(sys.float_info.min)
        data = parse_ies(fixture(samples=f'{minimum} 0 0'))
        self.assertEqual(data.sample_candela(0, 0), sys.float_info.min)

    def test_seam_before_rounding(self):
        for first, last in (('3e-324', '7e-324'), ('1', '1.0000000000000001')):
            with self.subTest(first=first), self.assertRaises(ValueError):
                parse_ies(fixture(horizontal='0 360', counts='3 2', multiplier='1e100',
                                  samples=f'0 {first} 0 0 {last} 0'))
        parse_ies(fixture(horizontal='0 360', counts='3 2', samples='0 1 0 0 1.0 0'))

    def test_reject_malformed(self):
        cases = [fixture(counts='999999999 1'), fixture(counts='3 0'),
                 fixture(samples='1 2'), fixture(samples='1 2 -1'),
                 fixture(vertical='0 90 90'), fixture(horizontal='0 180', counts='3 2', samples='1 2 3 4 5'),
                 fixture().replace('TILT=NONE', 'TILT=INCLUDE'),
                 fixture().replace('3 1 1 2', '3 1 2 2'),
                 fixture(horizontal='0 360', counts='3 2', samples='1 1 1 2 2 2'),
                 fixture(samples='1 2 nan'), fixture() + '99\n']
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_ies(text)


if __name__ == '__main__':
    unittest.main()
