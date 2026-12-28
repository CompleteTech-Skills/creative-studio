"""Numerical wind samples, independent of any solver or native backend."""
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_wind_presets import sample_wind


class WindTests(unittest.TestCase):
    def sample(self, kind, **kwargs):
        return sample_wind(kind, position=(0, 0, 0), time=0, **kwargs)

    def test_steady_normalizes_and_falls_off_in_metres(self):
        self.assertEqual(self.sample('steady_breeze', direction=(3, 0, 0), speed=6), (6, 0, 0))
        value = sample_wind('steady_breeze', position=(3, 4, 0), time=0,
                            direction=(3, 0, 0), speed=6, falloff=0.2)
        self.assertAlmostEqual(value[0], 3)

    def test_direction_scale_preserves_speed_and_vortex_distance(self):
        for scale in (math.ulp(0.0), 1, sys.float_info.max):
            args = dict(position=(0, 0, 1), time=0, direction=(scale, scale, 0), speed=1)
            for kind in ('steady_breeze', 'radial_vortex'):
                for falloff in (0, 1):
                    with self.subTest(scale=scale, kind=kind, falloff=falloff):
                        velocity = sample_wind(kind, falloff=falloff, **args)
                        self.assertAlmostEqual(math.hypot(*velocity), 1 / (1 + falloff))

    def test_small_direction_component_survives_normalization(self):
        # The unit vector's y component underflows, but the velocity fits.
        direction = (1e308, 1e-16, 0)
        for kind in ('steady_breeze', 'gusting_wind', 'turbulence_noise'):
            with self.subTest(kind=kind):
                velocity = self.sample(kind, direction=direction, speed=1e308, amplitude=0)
                for actual, expected in zip(velocity, direction):
                    self.assertTrue(math.isclose(actual, expected, rel_tol=1e-14, abs_tol=0))

        gust = self.sample('gusting_wind', direction=(1, 0, 0), speed=0, amplitude=1, seed=1)
        self.assertGreater(gust[0], 0)
        velocity = self.sample('gusting_wind', direction=direction, speed=0, amplitude=1e308, seed=1)
        self.assertTrue(math.isclose(velocity[1], gust[0] * 1e-16, rel_tol=1e-14, abs_tol=0))

    def test_gust_can_slow_or_stop_flow_without_reversing_it(self):
        # At the origin and time zero, seed 0 reduces speed by about 0.22 m/s.
        args = dict(direction=(-3, 4, 0), amplitude=1, seed=0)
        for speed in (0, 0.1):
            with self.subTest(speed=speed):
                self.assertEqual(self.sample('gusting_wind', speed=speed, **args), (0, 0, 0))
        x, y, z = self.sample('gusting_wind', speed=0.5, **args)
        self.assertTrue(-0.3 < x < 0)
        self.assertTrue(0 < y < 0.4)
        self.assertAlmostEqual(4 * x + 3 * y, 0)
        self.assertEqual(z, 0)

    def test_small_vortex_component_survives_normalization(self):
        for falloff, expected in ((0, (-1e-16, 1e308, 0)), (1e-308, (-5e-17, 5e307, 0))):
            with self.subTest(falloff=falloff):
                velocity = sample_wind('radial_vortex', position=(1e308, 1e-16, 0), time=0,
                                       direction=(0, 0, 1), speed=1e308, falloff=falloff)
                for actual, target in zip(velocity, expected):
                    self.assertTrue(math.isclose(actual, target, rel_tol=1e-14, abs_tol=0))

    def test_vortex_rounds_after_applying_falloff_and_direction(self):
        # The attenuated speed rounds up to one ulp, but each component
        # is less than half an ulp at zero.
        velocity = sample_wind('radial_vortex', position=(1, 1, 0), time=0,
                               direction=(0, 0, 1), speed=math.ulp(0.0), falloff=0.5)
        self.assertEqual(velocity, (0, 0, 0))

    def test_vortex_axis_center_and_tangent(self):
        args = dict(direction=(0, 2, 0), speed=4, center=(1, 0, 0))
        self.assertEqual(sample_wind('radial_vortex', position=(1, 5, 0), time=0, **args), (0, 0, 0))
        v = sample_wind('radial_vortex', position=(2, 0, 0), time=0, **args)
        self.assertAlmostEqual(v[0], 0)
        self.assertAlmostEqual(v[1], 0)
        self.assertAlmostEqual(v[2], -4)

    def test_vortex_skewed_axis_and_nearby_points(self):
        axis = (1, 3, 7)
        for center, position in (((0, 0, 0), (1, 3, 7)),
                                 ((10, -5, 2), (12, 1, 16)),
                                 ((0, 0, 0), (-1e-12, -3e-12, -7e-12))):
            with self.subTest(center=center, position=position):
                self.assertEqual(sample_wind('radial_vortex', position=position, time=0,
                                             direction=axis, center=center, speed=1), (0, 0, 0))
        for scale in (1e-12, 1, 1e12):
            v = sample_wind('radial_vortex', position=(scale, 0, 0), time=0,
                            direction=axis, speed=2, falloff=0)
            self.assertAlmostEqual(math.hypot(*v), 2)
            self.assertAlmostEqual(v[0], 0)
            self.assertLess(v[2], 0)

    def test_vortex_translated_fractional_axis_and_resolvable_offsets(self):
        args = dict(direction=(1, 3, 7), center=(100, 100, 100), speed=4, time=0)
        position = (100.1, 100.3, 100.7)
        # The supplied floats define the offset; their world origin cannot
        # enlarge its axis tolerance or erase its resolved transverse part.
        offset = tuple(p - c for p, c in zip(position, args['center']))
        translated = sample_wind('radial_vortex', position=position, **args)
        relative = sample_wind('radial_vortex', position=offset, time=0,
                               direction=args['direction'], speed=4)
        self.assertEqual(translated, relative)
        self.assertAlmostEqual(math.hypot(*translated), 4)
        v = sample_wind('radial_vortex', position=(100.100001, 100.3, 100.7), **args)
        self.assertAlmostEqual(math.hypot(*v), 4)
        # Rounding along the axis must not hide a transverse displacement.
        v = sample_wind('radial_vortex', position=(1e16, 1e-6, 0), time=0,
                        direction=(1, 0, 0), center=(1e16, 0, 0), speed=4)
        self.assertAlmostEqual(math.hypot(*v), 4)

    def test_vortex_resolves_transverse_offset_with_large_coordinates(self):
        for direction, position, expected in (
            ((1, 0, 0), (1e12, .001, 0), (0, 0, 4)),
            ((0, 1, 0), (0, 1e12, .001), (4, 0, 0)),
            ((0, 0, 1), (.001, 0, 1e12), (0, 4, 0)),
        ):
            for center in ((0, 0, 0), tuple(1e12 * x for x in direction)):
                with self.subTest(direction=direction, center=center):
                    self.assertEqual(sample_wind('radial_vortex', position=position, time=0,
                                                 direction=direction, center=center, speed=4),
                                     expected)

        # Uncertainty in z affects the y tangent only.
        v = sample_wind('radial_vortex', position=(0, .001, 1e16), time=0,
                        direction=(1, 0, 0), center=(0, 0, 1e16), speed=4)
        self.assertEqual(v, (0, 0, 4))

    def test_vortex_oblique_offset_survives_common_translation(self):
        for direction, offset, expected in (
            ((1, 1, 0), (2, 0, 0), (0, 0, -4)),
            ((0, 1, 1), (0, 2, 0), (-4, 0, 0)),
            ((1, 0, -1), (0, 0, 2), (0, -4, 0)),
        ):
            for shift in (0, 1e16, -1e16):
                center = (shift, shift, shift)
                position = tuple(c + d for c, d in zip(center, offset))
                for falloff in (0, 0.5):
                    with self.subTest(direction=direction, shift=shift, falloff=falloff):
                        velocity = sample_wind('radial_vortex', position=position, center=center,
                                               direction=direction, speed=4, time=0,
                                               falloff=falloff)
                        factor = 1 / (1 + falloff * math.sqrt(2))
                        for actual, target in zip(velocity, expected):
                            self.assertAlmostEqual(actual, target * factor)

    def test_vortex_adjacent_transverse_coordinates(self):
        x = 1e16
        above = math.nextafter(x, math.inf)
        below = math.nextafter(x, -math.inf)
        for direction, center, position, falloff, expected in (
            ((0, 0, 1), (x, 0, 0), (above, 0, 0), 0, (0, 4, 0)),
            ((-1, 0, 0), (0, x, 0), (5, below, 0), 0.5, (0, 0, 2)),
            ((0, 1, 0), (0, 0, x), (0, 0, above), 0, (4, 0, 0)),
            ((3, 4, 0), (0, 0, x), (3, 4, below), 0, (-3.2, 2.4, 0)),
            ((1, 1, 0), (x, x, 0), (above, below, 0), 0, (0, 0, -4)),
        ):
            with self.subTest(direction=direction):
                velocity = sample_wind('radial_vortex', direction=direction, center=center,
                                       position=position, time=0, speed=4, falloff=falloff)
                self.assertEqual(velocity, expected)

    def test_vortex_rescaled_axis_rounding_and_nearby_offset(self):
        nearby = 2.1 + 2 * math.ulp(2.1)
        for a, b in ((1, 3), (0.1, 0.3)):
            for direction, position, offset, expected in (
                ((a, b, 0), (.7, 2.1, 0), (.7, nearby, 0), (0, 0, 4)),
                ((0, -b, a), (0, -2.1, .7), (0, -nearby, .7), (4, 0, 0)),
            ):
                with self.subTest(direction=direction):
                    args = dict(direction=direction, speed=4, time=0)
                    self.assertEqual(sample_wind('radial_vortex', position=position, **args),
                                     (0, 0, 0))
                    self.assertEqual(sample_wind('radial_vortex', position=offset, **args),
                                     expected)

        # Both the position and the rescaled direction round independently.
        for direction in ((3, 7, 0), (2.01, 4.69, 0)):
            for y, expected in ((1.89, (0, 0, 0)), (1.890001, (0, 0, 4))):
                with self.subTest(direction=direction, y=y):
                    velocity = sample_wind('radial_vortex', position=(0.81, y, 0),
                                           direction=direction, speed=4, time=0)
                    self.assertEqual(velocity, expected)

    def test_vortex_cutoff_is_invariant_under_exact_rescaling(self):
        # Two steps are within the rounding bound for this axis. The next
        # step must produce the same full-speed tangent at every scale.
        for scale in (1, 3, math.ulp(0.0), sys.float_info.max / 2):
            direction = (scale, 2 * scale, 0)
            for delta, expected in ((8, (0, 0, 0)), (12, (0, 0, 4))):
                with self.subTest(direction=direction, delta=delta):
                    velocity = sample_wind('radial_vortex', position=(1e16, 2e16 + delta, 0),
                                           direction=direction, time=0, speed=4)
                    self.assertEqual(velocity, expected)

    def test_vortex_unequal_subnormal_axis_preserves_ratio(self):
        u = math.ulp(0.0)
        for direction in ((1, 2, 0), (u, 2*u, 0)):
            with self.subTest(direction=direction):
                self.assertEqual(sample_wind('radial_vortex', position=(1, 1, 0),
                                             time=0, direction=direction, speed=4),
                                 (0, 0, -4))

    def test_attenuation_avoids_intermediate_overflow(self):
        steady = sample_wind('steady_breeze', position=(1e308, 0, 0), time=0,
                             center=(-1e308, 0, 0), direction=(1, 0, 0),
                             speed=6, falloff=1e-308)
        self.assertTrue(all(math.isfinite(v) for v in steady))
        self.assertAlmostEqual(steady[0], 2)
        self.assertEqual(steady[1:], (0, 0))
        # The product overflows and its reciprocal underflows as a float,
        # although the final velocity is still representable.
        tiny = sample_wind('steady_breeze', position=(1e308, 0, 0), time=0,
                           direction=(1, 0, 0), speed=1e308, falloff=1e308)
        self.assertTrue(math.isclose(tiny[0], 1e-308, rel_tol=1e-14))
        self.assertEqual(tiny[1:], (0, 0))
        for kind in ('gusting_wind', 'turbulence_noise'):
            with self.subTest(kind=kind):
                args = dict(position=(0, 0, 0), time=0, direction=(1, 0, 0),
                            speed=1.7e308, amplitude=1e308, seed=1)
                actual = sample_wind(kind, center=(1, 0, 0), falloff=1, **args)
                harmonic = sample_wind(kind, position=(0, 0, 0), time=0,
                                       direction=(1, 0, 0), speed=0, amplitude=1, seed=1)
                expected = (0.85e308 + 0.5e308 * harmonic[0],
                            0.5e308 * harmonic[1], 0.5e308 * harmonic[2])
                for value, target in zip(actual, expected):
                    self.assertTrue(math.isfinite(value))
                    self.assertTrue(math.isclose(value, target, rel_tol=1e-14, abs_tol=0))

    def test_vortex_diagonal_resolves_large_nearly_equal_coordinates(self):
        x = 1e12
        args = dict(direction=(1, 1, 0), speed=4, time=0)
        self.assertEqual(sample_wind('radial_vortex', position=(x, x + .003, 0),
                                     **args), (0, 0, 4))
        # A single step is still within the two half-step rounding bounds.
        step = math.ulp(x)
        self.assertEqual(sample_wind('radial_vortex', position=(x, x + step, 0),
                                     **args), (0, 0, 0))
        self.assertEqual(sample_wind('radial_vortex', position=(x, x - 2*step, 0),
                                     **args), (0, 0, -4))

    def test_vortex_cancellation_preserves_tangent_and_falloff(self):
        # The small center disappears if subtracted in floating point first.
        x = 1e12
        delta = math.ulp(x) / 4
        args = dict(direction=(1, 2, 3), speed=4, time=0, falloff=100)
        large = sample_wind('radial_vortex', position=(x, 2*x, 3*x + .125),
                            center=(delta, 0, 0), **args)
        small = sample_wind('radial_vortex', position=(-delta, 0, .125), **args)
        for actual, expected in zip(large, small):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_smooth_seeded_variation_and_spatial_change(self):
        for kind in ('gusting_wind', 'turbulence_noise'):
            args = dict(direction=(1, 2, 3), speed=3, amplitude=2, period=4, seed=71)
            at = lambda p, t: sample_wind(kind, position=p, time=t, **args)
            a, b, c = at((1, 2, 3), 1), at((1, 2, 3), 1.00001), at((1, 2, 3), 2)
            self.assertLess(math.dist(a, b), .001)
            self.assertGreater(math.dist(a, c), .001)
            self.assertNotEqual(a, at((2, 2, 3), 1))
            self.assertNotEqual(a, sample_wind(kind, position=(1, 2, 3), time=1, **{**args, 'seed': 72}))
        self.assertNotEqual(at((1, 2, 3), 1), at((1, 2, 3), 5))

    def test_large_position_preserves_time_seed_and_channel_variation(self):
        for kind in ('gusting_wind', 'turbulence_noise'):
            with self.subTest(kind=kind):
                args = dict(position=(1e18, 0, 0), direction=(1, 0, 0), speed=0)
                initial = sample_wind(kind, time=0, seed=71, **args)
                later = sample_wind(kind, time=1, seed=71, **args)
                other = sample_wind(kind, time=0, seed=72, **args)
                self.assertGreater(math.dist(initial, later), .001)
                self.assertGreater(math.dist(initial, other), .001)
                if kind == 'turbulence_noise':
                    self.assertEqual(len(set(initial)), 3)

    def test_large_products_keep_fractional_cycles(self):
        # Each binary64 wave coefficient and rate times 2**56 is integral.
        # The additional 16 is representable even at that scale.
        args = dict(direction=(1, 0, 0), speed=0, seed=71)
        large = 2**56 + 16
        for x, t in ((large, 16), (16, -large)):
            with self.subTest(x=x, t=t):
                actual = sample_wind('turbulence_noise', position=(x, 0, 0), time=t, **args)
                expected = sample_wind('turbulence_noise', position=(16, 0, 0),
                                       time=math.copysign(16, t), **args)
                self.assertLess(math.dist(actual, expected), 1e-12)

    def test_large_seeds_repeat_across_integer_digit_limits(self):
        code = """import json, sys
sys.path.insert(0, 'scripts')
from physics_wind_presets import sample_wind
seeds = (10**640 - 1, 10**640, 10**4300)
args = dict(position=(0, 0, 0), time=0, direction=(1, 0, 0), speed=2)
samples = {}
for kind in ('gusting_wind', 'turbulence_noise'):
    samples[kind] = [sample_wind(kind, seed=sign * seed, **args)
                     for seed in seeds for sign in (1, -1)]
print(json.dumps(samples))"""
        root = Path(__file__).resolve().parents[1]

        def samples(limit):
            args = [sys.executable, '-X', f'int_max_str_digits={limit}', '-c', code]
            return json.loads(subprocess.check_output(args, cwd=root))

        unlimited = samples(0)
        self.assertEqual(samples(640), unlimited)
        for kind, velocities in unlimited.items():
            with self.subTest(kind=kind):
                self.assertEqual(len(set(map(tuple, velocities))), len(velocities))

    def test_fresh_process_reproducibility_and_no_global_random(self):
        code = """import json, sys
sys.path.insert(0, 'scripts')
from physics_wind_presets import sample_wind
print(json.dumps([sample_wind(k, position=(1,2,3), time=1.2, direction=(1,1,0), speed=2, amplitude=1, period=3, seed=99) for k in ('gusting_wind','turbulence_noise')]))"""
        root = Path(__file__).resolve().parents[1]
        first = subprocess.check_output([sys.executable, '-c', code], cwd=root)
        self.assertEqual(json.loads(first), json.loads(subprocess.check_output([sys.executable, '-c', code], cwd=root)))
        random.seed(42)
        state = random.getstate()
        self.sample('turbulence_noise', direction=(1, 0, 0), speed=1, seed=4)
        self.assertEqual(state, random.getstate())

    def test_invalid_inputs(self):
        for kind in ('steady_breeze', 'gusting_wind', 'radial_vortex', 'turbulence_noise'):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.sample(kind, direction=(0, 0, 0), speed=1)
        for period in (0, -1, float('inf'), float('nan')):
            with self.subTest(period=period), self.assertRaises(ValueError):
                self.sample('gusting_wind', direction=(1, 0, 0), speed=1, period=period)
        with self.assertRaises(ValueError):
            self.sample('unknown', direction=(1, 0, 0), speed=1)


if __name__ == '__main__':
    unittest.main()
