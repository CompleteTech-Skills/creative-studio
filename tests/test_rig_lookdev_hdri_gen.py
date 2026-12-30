"""Procedural HDR environments: fixed bytes, valid files, exact irradiance and safe failures."""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

from lookdev_contracts import Registry, canonical_bytes, validate_resource
import lookdev_hdri_gen as hdri
from lookdev_textures import decode_texture, verify_texture_document
from rig_errors import RigError

TIME = '2026-01-31T12:00:00Z'
STUDIO, SKY, CHECKER = 'studio_softbox_3point', 'physical_sky_day', 'calibration_checker_dome'
# SHA-256 of the .hdr, the 32-bit .exr and the 16-bit .exr at width 128. A change here means that
# existing recipes give other files, so VERSION must go up as well.
DIGESTS = {
    STUDIO: ('2fdcd399f9e5f0b4d9a083bcace6965febbe705b5a6d4d569949625009dfd896',
        '22c11803a96dbf6bac8ed072a3b203a085c0868bfff616bda6096ec4cc0da33c',
        'bdd4e531ff590a56354cbad6d486ff5c1038f12c27984191b2c11334008aa00e'),
    SKY: ('d614b3c086e68c4947f4ca0d6e2b43b2e83651f447c9c904a44f52036fa949a0',
        '78131529afa481e73639798864fe1a8d1ef318c9ea8ad1704d2fbb952530a8e3',
        '93da096aa37790fc2ad9a615421bc37d108066f685b905a0a67546014363a0fc'),
    CHECKER: ('ef117cf45bb5b13650f01d9f06ca31cfbf49027a0c3f467e44c4b1796f946f3c',
        '0f023eede302ea69ae48d2824dc88eeca8717a39974244437c83363f2aa90aba',
        '5f9b587e3801b0942e3fdb5f99899980d97f9cafdd13f2de45f982286866b32f'),
}


def pixels(data):
    """Pixels by the decoder of lookdev_textures.py, which shares no code with the generator."""
    return decode_texture(data, role='environment', encoding='linear-srgb').pixels[..., :3].astype(float)


def rendered(preset, width=128, **parameters):
    rows = hdri.render(hdri.recipe(preset, width=width, parameters=parameters))
    return np.array(rows).reshape(width // 2, width, 3)


def rows_of(image):
    return [hdri.array('d', row.ravel().tolist()) for row in np.asarray(image, float)]


def directions(width, fine=1):
    """Independent (center, right, up) vectors and solid angles of a grid with fine x fine samples per pixel."""
    height = width // 2
    azimuth = ((np.arange(width * fine) + .5) / (width * fine) - .5) * 2 * np.pi
    elevation = (.5 - (np.arange(height * fine) + .5) / (height * fine)) * np.pi
    azimuth, elevation = np.meshgrid(azimuth, elevation)
    level = np.cos(elevation)
    vectors = np.stack((level * np.cos(azimuth), level * np.sin(azimuth), np.sin(elevation)), -1)
    return vectors, level * (np.pi / height / fine)**2


class NoFloatPower(float):
    """Catch float powers even on platforms where pow rounds a square exactly."""

    def __pow__(self, exponent, modulo=None):
        raise AssertionError('Use multiplication to square a float.')

    def __rmul__(self, other):
        return NoFloatPower(other * float(self))


class FileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = {preset: hdri.synthesize(preset, width=128) for preset in hdri.PRESETS}

    def test_the_files_are_the_recorded_ones(self):
        actual = {preset: (hashlib.sha256(files['hdr'].data).hexdigest(), hashlib.sha256(files['exr'].data).hexdigest(),
                           hashlib.sha256(hdri.synthesize(preset, width=128, exr_bits=16)[1]['exr'].data).hexdigest())
                  for preset, (_, files) in self.sets.items()}
        self.assertEqual(actual, DIGESTS)

    def test_another_decoder_reads_the_same_image(self):
        for preset, (spec, files) in self.sets.items():
            image = np.array(hdri.render(spec)).reshape(64, 128, 3)
            brightest = image.max(axis=-1, keepdims=True)
            np.testing.assert_array_equal(pixels(files['exr'].data), image.astype(np.float32))
            half = hdri.synthesize(preset, width=128, exr_bits=16)[1]['exr']
            np.testing.assert_array_equal(pixels(half.data), image.astype(np.float16))
            self.assertLessEqual((np.abs(pixels(files['hdr'].data) - image) / brightest).max(), 1 / 255)
            self.assertGreater(len(half.data), 2 * 3 * 64 * 128)
            self.assertEqual((files['hdr'].bit_depth, files['exr'].bit_depth, half.bit_depth), (32, 32, 16))

    def test_every_preset_is_brighter_than_10_in_every_file(self):
        for preset in hdri.PRESETS:
            for width in (128, 1024):
                for name, item in hdri.synthesize(preset, width=width, exr_bits=16)[1].items():
                    image = pixels(item.data)
                    peak = (image @ hdri.LUMINANCE).max()
                    self.assertGreater(peak, 10, (preset, width, name))
                    self.assertAlmostEqual(item.measured['peak_luminance'] / peak, 1, places=12)
                    self.assertEqual(item.measured['peak_channel'], image.max())
                    self.assertEqual(item.measured['minimum_channel'], image.min())
                    self.assertGreater(image.min(), 0)

    def test_the_own_decoder_agrees_with_the_shared_one(self):
        for _, files in self.sets.values():
            own = np.array(hdri.decode_hdr(files['hdr'].data)).reshape(64, 128, 3)
            np.testing.assert_array_equal(own, pixels(files['hdr'].data))

    def test_radiance_rounding_runs_and_extremes(self):
        generator = np.random.default_rng(3)
        image = np.exp(generator.uniform(-12, 11, (64, 128, 3)))
        image[0] = 0
        image[1] = 1e-45
        # 255.75 rounds up to 256, which needs the next exponent.
        image[2] = (255.75, 1, 0)
        image[3, ::2] = image[3, 1::2] = 5
        image[4, 3:] = 7
        image[5] = 2.0**-127
        data = hdri.encode_hdr(rows_of(image))
        back = pixels(data)
        np.testing.assert_array_equal(np.array(hdri.decode_hdr(data)).reshape(64, 128, 3), back)
        self.assertEqual(np.abs(back[:2]).max(), 0)
        self.assertEqual(back[2, 0].tolist(), [256, 2, 0])
        self.assertEqual(back[3].min(), 5)
        self.assertGreater(back[5].min(), 0)
        bright = image[6:].max(axis=-1, keepdims=True)
        self.assertLessEqual((np.abs(back[6:] - image[6:]) / bright).max(), 1 / 255)
        # Rounding to the nearest step has no bias; cutting off would lose about half a step.
        self.assertLess(abs(np.mean((back[6:] - image[6:]) / bright)), 2e-4)

    def test_runs_are_packed_for_every_length(self):
        for length in (1, 2, 3, 4, 126, 127, 128, 129, 131, 254, 255, 256, 257, 700):
            image = np.ones((512, 1024, 3)) * (np.arange(1024) % 2 + 1)[None, :, None]
            image[:, 5:5 + length] = 1.5
            image = image[:1]
            line = hdri.encode_hdr(rows_of(image))
            # One row is no complete map, so the shared decoder reads it.
            np.testing.assert_array_equal(pixels(line), image)

    def test_damaged_radiance_files_are_refused(self):
        data = self.sets[CHECKER][1]['hdr'].data
        start = data.index(b'+X 128\n') + 7
        broken = [data[:cut] for cut in (0, 10, start, start + 2, start + 5, len(data) - 1)] + [data + b'\0']
        for position, value in ((start, 1), (start + 3, 127), (start + 4, 0), (start + 4, 255)):
            broken.append(data[:position] + bytes((value,)) + data[position + 1:])
        broken += [data.replace(b'+X 128', b'+X 256'), data.replace(b'-Y 64 +X 128', b'-Y 99999 +X 99999')]
        # The first row as runs that cross from one color into the next, although their total fits.
        runs = b''.join(bytes((128 + count, 7)) for count in (127, 127, 127, 127, 4))
        flat = hdri.encode_hdr(rows_of(np.ones((64, 128, 3))))
        row = (len(flat) - start) // 64
        broken.append(flat[:start + 4] + runs + flat[start + row:])
        for item in broken:
            with self.assertRaises(RigError) as caught:
                hdri.decode_hdr(item)
            self.assertEqual(caught.exception.report['code'], 'HDRI_DECODE')

    def test_radiance_decoder_refuses_sizes_outside_the_supported_range(self):
        for width in (112, 2064):
            with self.subTest(width=width):
                # A complete flat RGBE image at each unsupported size.
                counts = [127] * (width // 127) + [width % 127]
                scanline = bytes((2, 2, width >> 8, width & 255))
                scanline += b''.join(bytes((128 + count, code)) for code in (128, 128, 128, 129) for count in counts)
                data = b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n' % (width // 2, width)
                data += scanline * (width // 2)
                with self.assertRaises(RigError) as caught:
                    hdri.decode_hdr(data)
                self.assertEqual(caught.exception.report['code'], 'HDRI_DECODE')

    def test_a_file_that_lost_pixels_is_never_returned(self):
        for name in ('encode_hdr', 'encode_exr'):
            encode = getattr(hdri, name)

            def wrong(rows, *args):
                return encode([*rows[:-1], hdri.array('d', [value * 1.01 for value in rows[-1]])], *args)

            with mock.patch.object(hdri, name, wrong), self.assertRaises(RigError) as caught:
                hdri.synthesize(CHECKER, width=128)
            self.assertEqual(caught.exception.report['code'], 'HDRI_INTERNAL')

    def test_exr_header_has_the_attributes_that_the_format_requires(self):
        for bits, kind in ((16, 1), (32, 2)):
            data = hdri.synthesize(CHECKER, width=128, exr_bits=bits)[1]['exr'].data
            self.assertEqual(data[:8], b'v/1\x01\x02\0\0\0')
            cursor, found = 8, {}
            while data[cursor]:
                name, form = data[cursor:].split(b'\0', 2)[:2]
                cursor += len(name) + len(form) + 2
                size = struct.unpack_from('<I', data, cursor)[0]
                found[name.decode()] = (form.decode(), data[cursor + 4:cursor + 4 + size])
                cursor += 4 + size
            # These samples straddle the seam below the north pole. ENVMAP_LATLONG
            # would assign both to the pole and repeat the first meridian.
            np.testing.assert_array_equal(pixels(data)[0, [0, -1]], [[3] * 3, [16] * 3])
            self.assertNotIn('envmap', found)
            window = struct.pack('<4i', 0, 0, 127, 63)
            channel = struct.pack('<iIii', kind, 0, 1, 1)
            self.assertEqual(found, {
                'channels': ('chlist', b'B\0' + channel + b'G\0' + channel + b'R\0' + channel + b'\0'),
                'chromaticities': ('chromaticities', struct.pack('<8f', .64, .33, .3, .6, .15, .06, .3127, .329)),
                'compression': ('compression', b'\0'), 'dataWindow': ('box2i', window),
                'displayWindow': ('box2i', window), 'lineOrder': ('lineOrder', b'\0'),
                'pixelAspectRatio': ('float', struct.pack('<f', 1)), 'screenWindowCenter': ('v2f', bytes(8)),
                'screenWindowWidth': ('float', struct.pack('<f', 1))})


class MeasureTests(unittest.TestCase):
    def test_a_constant_environment_has_the_textbook_irradiance(self):
        result = hdri.measure(rows_of(np.ones((64, 128, 3)) * (1, 2, 3)))
        for value, expected in zip(result['sphere_irradiance']['rgb'], (1, 2, 3)):
            self.assertAlmostEqual(value, 4 * math.pi * expected, places=11)
        self.assertEqual(tuple(result['plane_irradiance']), hdri.DIRECTIONS)
        for side in result['plane_irradiance'].values():
            for value, expected in zip(side['rgb'], (1, 2, 3)):
                self.assertAlmostEqual(value, math.pi * expected, places=11)
            self.assertAlmostEqual(side['luminance'], math.pi * (.2126 + 2 * .7152 + 3 * .0722), places=11)
        self.assertAlmostEqual(result['peak_luminance'], .2126 + 2 * .7152 + 3 * .0722, places=14)

    def test_irradiance_matches_a_fine_numerical_integral(self):
        image = np.random.default_rng(1).uniform(0, 5, (64, 128, 3))
        vectors, solid = directions(128, 16)
        fine = image.repeat(16, axis=0).repeat(16, axis=1)
        result = hdri.measure(rows_of(image))
        np.testing.assert_allclose(result['sphere_irradiance']['rgb'], np.einsum('yxc,yx->c', fine, solid), rtol=1e-5)
        sides = dict(center=(1, 0, 0), right=(0, 1, 0), back=(-1, 0, 0), left=(0, -1, 0), up=(0, 0, 1), down=(0, 0, -1))
        for name, axis in sides.items():
            cosine = np.maximum(vectors @ np.array(axis, float), 0)
            np.testing.assert_allclose(result['plane_irradiance'][name]['rgb'],
                                       np.einsum('yxc,yx->c', fine, solid * cosine), rtol=1e-5, err_msg=name)

    def test_the_report_describes_each_stored_file(self):
        _, files = hdri.synthesize(SKY, width=128, exr_bits=16)
        for item in files.values():
            self.assertEqual(item.measured, hdri.measure(rows_of(pixels(item.data))))
        self.assertNotEqual(files['hdr'].measured, files['exr'].measured)

    def test_upward_weights_use_float_multiplication(self):
        sin_cos = hdri._sin_cos

        def without_power(turns):
            sine, cosine = sin_cos(turns)
            return NoFloatPower(sine), cosine

        self.addCleanup(hdri._weights.cache_clear)
        for width in (944, 1392, 2048):
            with self.subTest(width=width):
                height, step = width // 2, 2 * math.pi / width
                sines = [sin_cos((height - 2 * row) / (4 * height))[0] for row in range(height + 1)]
                expected = [step * abs(a * a - b * b) / 2 for a, b in zip(sines, sines[1:])]
                self.assertEqual(hdri._weights(width)[1], expected)
                hdri._weights.cache_clear()
                with mock.patch.object(hdri, '_sin_cos', without_power):
                    self.assertEqual(hdri._weights(width)[1], expected)

    def test_exponential_uses_a_fixed_range_reduction_constant(self):
        with mock.patch.object(math, 'log', side_effect=AssertionError('Use a fixed value of ln(2).')):
            self.assertAlmostEqual(hdri._exp(-17.0) / math.exp(-17.0), 1, delta=2e-14)

    def test_sine_cosine_and_exponential(self):
        for turns in np.linspace(-1.5, 1.5, 4001).tolist():
            sine, cosine = hdri._sin_cos(turns)
            self.assertAlmostEqual(sine, math.sin(2 * math.pi * turns), delta=2e-15)
            self.assertAlmostEqual(cosine, math.cos(2 * math.pi * turns), delta=2e-15)
        self.assertEqual([hdri._sin_cos(n / 4) for n in range(-1, 4)], [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, 0)])
        for value in np.linspace(-60, 5, 2001).tolist():
            self.assertAlmostEqual(hdri._exp(value) / math.exp(value), 1, delta=2e-14)
        self.assertEqual(hdri._fading(0.0), 1)
        for value in (1e-300, 1e-12, -1e-7, .01, -.5, .5, .51, -.51, 9.0, -9.0):
            self.assertAlmostEqual(hdri._fading(value) / (-math.expm1(-value) / value), 1, delta=1e-14)


class TransformTests(unittest.TestCase):
    def test_large_integer_yaw_wraps_before_float_conversion(self):
        source = rows_of([[(0., 2., 4.), (1., 3., 5.), (6., 8., 10.), (9., 7., 1.)],
                          [(1., 0., 0.), (0., 2., 0.), (0., 0., 3.), (4., 5., 6.)]])
        for yaw in (360 * 10**17 + 90, -360 * 10**17 - 90):
            with self.subTest(yaw=yaw):
                self.assertEqual(hdri.transform(source, yaw_degrees=yaw),
                                 hdri.transform(source, yaw_degrees=yaw % 360))
        for yaw in (10**309, -(10**309)):
            with self.subTest(yaw=yaw), self.assertRaises(RigError):
                hdri.transform(source, yaw_degrees=yaw)

    def test_positive_quarter_turn_moves_the_center_lobe_to_the_right(self):
        image = np.zeros((64, 128, 3))
        image[24:35, 56:72] = (8., 4., 2.)
        source = rows_of(image)
        result = hdri.transform(source, yaw_degrees=90)

        np.testing.assert_array_equal(result, rows_of(np.roll(image, 32, axis=1)))
        before, after = hdri.measure(source), hdri.measure(result)
        self.assertEqual(max(after['plane_irradiance'],
                             key=lambda side: after['plane_irradiance'][side]['luminance']), 'right')
        np.testing.assert_allclose(after['plane_irradiance']['right']['rgb'],
                                   before['plane_irradiance']['center']['rgb'], rtol=1e-12, atol=0)

    def test_fractional_yaw_blends_both_sides_of_the_seam_in_linear_light(self):
        image = np.array([[(0., 2., 4.), (0., 0., 0.), (0., 0., 0.), (8., 6., 0.)],
                          [(1., 1., 1.)] * 4])
        source = rows_of(image)
        expected = rows_of([[(2., 3., 3.), (0., .5, 1.), (0., 0., 0.), (6., 4.5, 0.)],
                            [(1., 1., 1.)] * 4])
        self.assertEqual(hdri.transform(source, yaw_degrees=22.5), expected)
        self.assertEqual(hdri.transform(source, yaw_degrees=-337.5), expected)

    def test_exposure_scales_sphere_and_plane_irradiance_including_above_one(self):
        source = hdri.render(hdri.recipe(STUDIO, width=128))
        before = hdri.measure(source)
        for stops, scale in ((2., 4.), (-.5, 1 / math.sqrt(2))):
            with self.subTest(stops=stops):
                after = hdri.measure(hdri.transform(source, exposure_stops=stops))
                self.assertGreater(after['peak_channel'], 1.)
                self.assertAlmostEqual(after['peak_channel'], before['peak_channel'] * scale, places=12)
                np.testing.assert_allclose(after['sphere_irradiance']['rgb'],
                                           np.array(before['sphere_irradiance']['rgb']) * scale, rtol=1e-12, atol=0)
                for side in hdri.DIRECTIONS:
                    self.assertAlmostEqual(after['plane_irradiance'][side]['luminance'],
                                           before['plane_irradiance'][side]['luminance'] * scale, places=12)

    def test_identity_preserves_generated_and_decoded_rows_without_aliasing(self):
        rendered_rows = hdri.render(hdri.recipe(CHECKER, width=128))
        decoded_rows = hdri.decode_hdr(hdri.encode_hdr(rendered_rows))
        for source in (rendered_rows, decoded_rows):
            snapshot = [line[:] for line in source]
            result = hdri.transform(source)
            self.assertEqual(result, snapshot)
            self.assertIsNot(result, source)
            for original, transformed in zip(source, result):
                self.assertIsNot(original, transformed)
            self.assertEqual(hdri.transform(source, yaw_degrees=360), snapshot)
            result[0][0] = -1.
            self.assertEqual(source, snapshot)

    def test_invalid_dimensions_are_rejected(self):
        line = hdri.array('d', [0.]) * 12
        over_width = hdri.array('d', [0.]) * (3 * 2050)
        for name, rows in (('empty image', []), ('empty row', [line[:0]]),
                           ('not 2:1', [line]), ('incomplete RGB triple', [line[:-1], line[:-1]]),
                           ('ragged', [line, line[:-3]]), ('row is missing', [line, None]),
                           ('oversize', [over_width] * 1025)):
            with self.subTest(name=name), self.assertRaises(RigError):
                hdri.transform(rows)

    def test_invalid_yaw_exposure_and_channels_are_rejected(self):
        source = rows_of([[(0., 0., 0.), (2., 4., 8.)]])
        for name, values in (('yaw_degrees', (math.nan, math.inf, -math.inf, '90', True)),
                             ('exposure_stops', (math.nan, math.inf, -math.inf, 33, -33, '1', False))):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(RigError):
                    hdri.transform(source, **{name: value})
        for value in (-1., math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(RigError):
                line = source[0][:]
                line[0] = value
                hdri.transform([line])

    def test_transformed_radiance_must_fit_the_rgbe_range(self):
        peak = math.ldexp(255., 119)
        source = rows_of([[(peak / 2, 1., 0.), (1., 0., 0.)]])
        self.assertEqual(hdri.transform(source, exposure_stops=1)[0][0], peak)
        with self.assertRaises(RigError):
            hdri.transform(source, exposure_stops=2)


class SceneTests(unittest.TestCase):
    def test_air_mass_uses_float_multiplication(self):
        rows, _ = hdri._grid(2048)
        for up, _ in rows:
            offset = hdri.SHELL * up
            expected = math.sqrt(offset * offset + 2 * hdri.SHELL + 1) - offset
            self.assertEqual(hdri._air_mass(up), expected)
            self.assertEqual(hdri._air_mass(NoFloatPower(up)), expected)

    def test_checker_values_are_exact_and_lie_where_the_guide_says(self):
        image = rendered(CHECKER, 256)
        for ring in range(8):
            for sector in range(16):
                block = image[16 * (7 - ring):16 * (8 - ring), 16 * sector:16 * (sector + 1)]
                expected = 2.0**(ring - 3) * (1 if (ring + sector) % 2 == 0 else 3 / 16)
                self.assertEqual(np.unique(block).tolist(), [expected])
        for item in hdri.synthesize(CHECKER, width=256, exr_bits=16)[1].values():
            np.testing.assert_array_equal(pixels(item.data), image)
            edges = [2 * math.pi * math.sin((n - 4) * math.pi / 8) for n in range(9)]
            expected = sum((edges[n + 1] - edges[n]) * 2.0**(n - 3) * (1 + 3 / 16) / 2 for n in range(8))
            self.assertAlmostEqual(item.measured['sphere_irradiance']['luminance'], expected, places=11)

    def test_studio_lights_have_the_stated_place_color_and_contrast(self):
        image = rendered(STUDIO, 512)

        def at(azimuth, elevation):
            return image[int((.5 - elevation / 180) * 256), int((azimuth / 360 + .5) * 512)]

        for box in hdri.SOFTBOXES:
            np.testing.assert_allclose(at(box.azimuth, box.elevation), box.color)
            # Softboxes are flat, so their middle axes keep the nominal size.
            self.assertGreater(at(box.azimuth, box.elevation + box.height / 2 - 3).min(), .7 * min(box.color))
            self.assertLess(at(box.azimuth, box.elevation + box.height / 2 + 9).max(), .1)
        key, fill, rim = (box.color for box in hdri.SOFTBOXES)
        self.assertTrue(key[0] > key[1] > key[2] and fill[0] < fill[1] < fill[2] and rim[0] == rim[1] == rim[2])
        floor = image[128:]
        self.assertEqual(np.unique(floor[40:]).tolist(), [.02])
        self.assertAlmostEqual(at(-150, 1)[0], .04, delta=.002)
        self.assertAlmostEqual(at(-150, 89)[0], .08, delta=.002)
        # The rim strip is sharp: it fades within two pixels, the key within a quarter of its half width.
        row = image[int((.5 - 38 / 180) * 256), :, 0]
        self.assertLessEqual(((row[448:] > .1) & (row[448:] < 29.9)).sum(), 4)
        row = image[int((.5 - 40 / 180) * 256), 256:400, 0]
        self.assertGreater(((row > .1) & (row < 21.9)).sum(), 12)

    def test_irradiance_hardly_depends_on_the_resolution(self):
        for preset, tolerance in ((STUDIO, .02), (SKY, .01), (CHECKER, 1e-12)):
            fine, coarse = (hdri.measure(rows_of(rendered(preset, width))) for width in (1024, 128))
            for one, other in ((coarse['sphere_irradiance'], fine['sphere_irradiance']),
                               *((coarse['plane_irradiance'][name], fine['plane_irradiance'][name])
                                 for name in ('up', 'left', 'right'))):
                np.testing.assert_allclose(one['rgb'], other['rgb'], rtol=tolerance, err_msg=preset)

    def test_the_sun_stands_where_it_was_asked_to_and_keeps_its_light(self):
        radius = math.radians(hdri.SUN_RADIUS_DEGREES)
        area = 2 * math.pi * (1 - math.cos(radius))
        for width in (128, 512):
            vectors, _ = directions(width)
            solid = np.array(hdri._weights(width)[0])
            for elevation, azimuth in ((35, -60), (1, 180), (1, -180), (60, 0), (89.9, 10), (90, 0), (20, 1.7)):
                a, e = math.radians(azimuth), math.radians(elevation)
                sun = np.array((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
                shares = hdri._sun_pixels(width, tuple(sun.tolist()))
                total = sum(share * solid[row] for (row, _), share in shares.items())
                self.assertAlmostEqual(total / area, 1, places=12)
                self.assertLess(max(shares.values()), 1.02)
                middle = sum(share * solid[row] * vectors[row, column] for (row, column), share in shares.items())
                # Only as exact as pixel centers allow.
                self.assertLess(math.acos(min(1, middle @ sun / np.linalg.norm(middle))), 2 * math.pi / width)
                self.assertTrue(all(row < width // 4 for row, _ in shares))

    def test_solar_disk_shares_match_a_fine_count(self):
        width, sun = 1024, hdri._direction(-60 / 360, 35 / 360)
        shares = hdri._sun_pixels(width, sun)
        fine = 64
        azimuth = ((np.arange(width * fine) + .5) / (width * fine) - .5) * 2 * np.pi
        total = {}
        for row in sorted({row for row, _ in shares} | {min(shares)[0] - 1, max(shares)[0] + 1}):
            elevation = (.5 - (row + (np.arange(fine) + .5) / fine) / 512) * np.pi
            cosine = np.cos(elevation)[:, None] * (np.cos(azimuth) * sun[0] + np.sin(azimuth) * sun[1])
            inside = cosine + np.sin(elevation)[:, None] * sun[2] >= math.cos(math.radians(hdri.SUN_RADIUS_DEGREES))
            for column, share in enumerate(inside.reshape(fine, width, fine).mean(axis=(0, 2))):
                if share:
                    total[row, column] = share
        for place in set(shares) | set(total):
            self.assertAlmostEqual(shares.get(place, 0), total.get(place, 0), delta=.04)

    def test_sky_light_is_single_scattering_along_the_path(self):
        values = dict(sun_elevation_degrees=25.0, sun_azimuth_degrees=70.0, turbidity=3.0, ground_albedo=.3)
        image = rendered(SKY, 128, **values)
        vectors, _ = directions(128)
        sun = np.array(hdri._direction(70 / 360, 25 / 360))
        haze = 2 * hdri.RAYLEIGH[1]

        def mass(up):
            return math.sqrt((6371 / 8 * up)**2 + 2 * 6371 / 8 + 1) - 6371 / 8 * up

        # The two rows around the height of the sun and the horizon row are the delicate ones.
        for row, column in ((2, 5), (22, 90), (23, 17), (31, 64), (12, 100)):
            view, toward = mass(vectors[row, column, 2]), vectors[row, column] @ sun
            for channel, clean in enumerate(hdri.RAYLEIGH):
                depth = clean + haze
                steps = (np.arange(20000) + .5) / 20000 * depth
                path = (np.exp(-steps * mass(sun[2]) - (depth - steps) * view)).mean() * depth * view
                phase = (clean * 3 / (16 * math.pi) * (1 + toward**2)
                         + haze * (1 - .76**2) / (4 * math.pi * (1 + .76**2 - 2 * .76 * toward)**1.5)) / depth
                self.assertAlmostEqual(image[row, column, channel] / (math.pi * path * phase), 1, places=5)

    def test_sky_and_ground_look_like_a_clear_day(self):
        image = rendered(SKY, 256)
        # Blue overhead away from the sun, and one gray-brown ground lit by the whole sky.
        self.assertGreater(image[5, 200, 2], 1.5 * image[5, 200, 0])
        self.assertEqual(len(np.unique(image[64:].reshape(-1, 3), axis=0)), 1)
        up = hdri.measure(rows_of(image))['plane_irradiance']['up']['rgb']
        np.testing.assert_allclose(image[100, 0], np.array(up) * .2 / math.pi, rtol=1e-12)
        self.assertEqual(rendered(SKY, ground_albedo=0)[32:].max(), 0)
        # A low sun is red, haze dims the sun, and the sun moves with its azimuth.
        low = hdri.measure(rows_of(rendered(SKY, sun_elevation_degrees=3)))['plane_irradiance']['left']['rgb']
        self.assertGreater(low[0], 2 * low[2])
        self.assertLess(rendered(SKY, turbidity=6).max(), .7 * rendered(SKY, turbidity=1).max())
        for azimuth, name in ((0, 'center'), (90, 'right'), (180, 'back'), (-90, 'left')):
            sides = hdri.measure(rows_of(rendered(SKY, sun_azimuth_degrees=azimuth)))['plane_irradiance']
            self.assertEqual(max(sides, key=lambda key: sides[key]['luminance'] * (key != 'up')), name)

    def test_extreme_skies_fit_every_format(self):
        for parameters in (dict(sun_elevation_degrees=90, turbidity=1), dict(sun_elevation_degrees=1, turbidity=10),
                           dict(sun_elevation_degrees=1, turbidity=1, ground_albedo=1)):
            for item in hdri.synthesize(SKY, width=128, exr_bits=16, parameters=parameters)[1].values():
                self.assertTrue(np.isfinite(pixels(item.data)).all())
        # The disk covers whole pixels here, so nothing dilutes its radiance.
        brightest = max(map(max, hdri.render(hdri.recipe(SKY, width=2048, parameters=dict(
            sun_elevation_degrees=90, turbidity=1)))))
        self.assertTrue(40000 < brightest < 65504, brightest)


class RecipeTests(unittest.TestCase):
    def refuses(self, code, preset=SKY, **options):
        with self.assertRaises(RigError) as caught:
            hdri.synthesize(preset, **options)
        self.assertEqual(caught.exception.report['code'], 'HDRI_' + code, options)
        self.assertNotIn('secret', json.dumps(caught.exception.report))
        return caught.exception.report

    def test_the_complete_recipe_is_recorded(self):
        self.assertEqual(hdri.recipe(SKY, parameters=dict(turbidity=3)), dict(
            generator='lookdev_hdri_gen', version='1.0.2', preset=SKY, width=1024, height=512, parameters=dict(
                sun_elevation_degrees=35, sun_azimuth_degrees=-60, turbidity=3, ground_albedo=.2)))
        self.assertEqual(hdri.recipe(STUDIO, width=128)['parameters'], {})

    def test_equal_recipes_have_one_spelling_and_can_be_used_again(self):
        first = hdri.recipe(SKY, width=128.0, parameters=dict(sun_azimuth_degrees=-0.0, turbidity=2))
        second = hdri.recipe(SKY, width=128, parameters=dict(sun_azimuth_degrees=0, turbidity=2.0))
        self.assertEqual(hdri.recipe_text(first), hdri.recipe_text(second))
        spec, files = hdri.synthesize(SKY, width=128, parameters=dict(turbidity=4))
        again = json.loads(hdri.recipe_text(spec))
        self.assertEqual(hdri.synthesize(again['preset'], width=again['width'], parameters=again['parameters']),
                         (spec, files))

    def test_bad_values_are_refused(self):
        for value in (float('nan'), float('inf'), 10**400, True, None, '512', [512], 256.5, 0, 112, 2064, 4096):
            self.refuses('NUMBER', width=value)
        for value in (136, 1000, 2047):
            self.refuses('WIDTH', width=value)
        for name, item in hdri.PRESETS[SKY].parameters.items():
            for value in (float('nan'), item.minimum - .1, item.maximum + .1, 10**400, 'x', True, None):
                self.assertEqual(self.refuses('NUMBER', parameters={name: value})['asset'], name)
        for value in (8, 24, 64, 16.0, True, '16', None):
            self.refuses('BITS', width=128, exr_bits=value)

    def test_unknown_names_are_refused_without_repeating_them(self):
        for value in ('secret-name', None, [SKY], {}):
            self.refuses('PRESET', value)
        for value in ({'secret-name': 1}, {5: 1}, [], 'turbidity'):
            self.refuses('PARAMETER', parameters=value)
        self.refuses('PARAMETER', STUDIO, parameters=dict(turbidity=2))


class RecordTests(unittest.TestCase):
    def test_records_are_valid_and_match_the_files(self):
        for bits in (16, 32):
            spec, files = hdri.synthesize(SKY, width=128, exr_bits=bits)
            records = hdri.texture_records(spec, files, 'noon', folder='textures/noon', created_at=TIME)
            self.assertEqual(list(records), ['hdr', 'exr'])
            for key, record in records.items():
                validate_resource(record)
                verify_texture_document(record, files[key].data)
                fields = ('id', 'role', 'encoding', 'width', 'height', 'channels', 'bit_depth', 'wrap', 'filter')
                self.assertEqual(tuple(record[field] for field in fields), (
                    'noon-' + key, 'environment', 'linear-srgb', 128, 64, 3, bits if key == 'exr' else 32,
                    'repeat', 'linear'))
                self.assertEqual(record['file']['path'], 'textures/noon/environment.' + key)
                self.assertEqual(json.loads(record['description']), spec)
                self.assertEqual(record['provenance'], dict(
                    origin='procedural-fixture', tool='lookdev_hdri_gen ' + hdri.VERSION, created_at=TIME,
                    source_hashes=[hashlib.sha256(record['description'].encode('utf-8')).hexdigest()],
                    attribution='Generated by lookdev_hdri_gen',
                    license=dict(identifier='NOASSERTION', source='No license was stated for this environment.')))

    def test_default_created_at_uses_the_clock_for_each_set(self):
        spec, files = hdri.synthesize(CHECKER, width=128)
        times = (TIME, '2026-01-31T12:00:01Z')
        with mock.patch.object(hdri, 'timestamp', side_effect=times):
            for expected in times:
                records = hdri.texture_records(spec, files, 'dome')
                for record in records.values():
                    self.assertEqual(record['provenance']['created_at'], expected)

    def test_an_environment_light_can_use_a_file(self):
        spec, files = hdri.synthesize(CHECKER, width=128)
        record = hdri.texture_records(spec, files, 'dome', created_at=TIME)['exr']
        document = canonical_bytes(record)
        reference = dict(id='dome-exr', version='1.0.0', kind='texture3d', path='dome.json',
                         sha256=hashlib.sha256(document).hexdigest())
        light = dict(schema_version=1, id='sky', version='1.0.0', kind='light3d', capabilities=[],
                     dependencies=[reference], provenance=record['provenance'], validation_status='unvalidated',
                     type='environment', transform=dict(translation_meters=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1]),
                     color=dict(value=[1, 1, 1], encoding='linear-srgb'), environment=reference, casts_shadow=True,
                     intensity=dict(value=files['exr'].measured['sphere_irradiance']['luminance'] / 4,
                                    unit='watt-per-square-meter'),
                     render_policy=dict(
                         strict=True, allow_approximations=False, fallback='reject', required_features=[]))
        library = Registry([('dome.json', document), ('sky.json', canonical_bytes(light))],
                           payloads={'environment.exr': files['exr'].data})
        self.assertEqual(library.get(library.reference('sky', '1.0.0'))['environment'], reference)

    def test_bad_record_details_are_refused_without_repeating_them(self):
        spec, files = hdri.synthesize(CHECKER, width=128)
        for code, options in (
                ('NAME', dict(name='../secret')), ('NAME', dict(name='')), ('NAME', dict(name='a' * 101)),
                ('NAME', dict(name='secret\n')), ('NAME', dict(name=None)),
                ('PATH', dict(folder='../secret')), ('PATH', dict(folder='/secret')), ('PATH', dict(folder='secret/')),
                ('PATH', dict(folder='C:/secret')), ('PATH', dict(folder=None)),
                ('PATH', dict(folder='secret/' * 584 + 'end')),
                ('TIME', dict(created_at='secret')), ('TIME', dict(created_at=TIME + '\n')),
                ('TIME', dict(created_at=5)),
                ('TIME', dict(created_at='2026-02-31T12:00:00Z')),
                ('TEXT', dict(license_id='')), ('TEXT', dict(license_source='secret\x00')),
                ('TEXT', dict(license_id='secret' * 50)), ('TEXT', dict(attribution='secret\ud800')),
                ('TEXT', dict(attribution=5))):
            with self.assertRaises(RigError) as caught:
                hdri.texture_records(spec, files, **{'name': 'dome', 'created_at': TIME, **options})
            self.assertEqual(caught.exception.report['code'], 'HDRI_' + code, options)
            self.assertNotIn('secret', json.dumps(caught.exception.report))
            self.assertTrue(caught.exception.__cause__ is None and (
                caught.exception.__context__ is None or caught.exception.__suppress_context__), options)


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='private-folder-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / 'set'

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = hdri.main(list(args))
        return status, json.loads((errors if status else output).getvalue())

    def generate(self, *extra, output=None):
        return self.run_cli('generate', '--preset', SKY, '--output', str(output or self.output),
                            '--name', 'noon', '--width', '128', '--created-at', TIME, *extra)

    def output_entries(self):
        entries = []
        for path in self.root.iterdir():
            if path.name.startswith('.hdri-'):
                self.assertFalse(path.is_symlink())
                self.assertEqual(list(path.iterdir()), [])
            else:
                entries.append(path.name)
        return sorted(entries)

    def rejects(self, code, *extra, output=None):
        before = self.output_entries()
        status, result = self.generate(*extra, output=output)
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        for hidden in ('private-folder', 'secret'):
            self.assertNotIn(hidden, json.dumps(result))
        self.assertEqual(self.output_entries(), before)

    def test_generate_writes_a_complete_set(self):
        status, result = self.generate('--parameter', 'turbidity=4', '--parameter', 'sun_azimuth_degrees=30',
                                       '--exr-bits', '16', '--license', 'CC0-1.0',
                                       '--license-source', 'Chosen by the author', '--attribution', 'Example')
        self.assertEqual(status, 0, result)
        self.assertEqual(sorted(path.name for path in self.output.iterdir()), [
            'environment-exr.json', 'environment-hdr.json', 'environment.exr', 'environment.hdr', 'report.json'])
        self.assertEqual(self.output_entries(), ['set'])
        spec, files = hdri.synthesize(SKY, width=128, exr_bits=16, parameters=dict(turbidity=4, sun_azimuth_degrees=30))
        self.assertEqual(result, json.loads((self.output / 'report.json').read_bytes()))
        self.assertEqual((result['ok'], result['recipe'], result['network_calls']), (True, spec, False))
        for key, item in result['files'].items():
            data = (self.output / item['file']).read_bytes()
            self.assertEqual(data, files[key].data)
            self.assertEqual((item['sha256'], item['bytes']), (hashlib.sha256(data).hexdigest(), len(data)))
            self.assertEqual({name: item[name] for name in files[key].measured}, files[key].measured)
            record = json.loads((self.output / item['record']).read_bytes())
            verify_texture_document(record, data)
            self.assertEqual((record['id'], record['file']['path'], record['bit_depth']),
                             ('noon-' + key, item['file'], item['bit_depth']))
            self.assertEqual(record['provenance']['attribution'], 'Example')
            self.assertEqual(record['provenance']['license'],
                             dict(identifier='CC0-1.0', source='Chosen by the author'))

    def test_replay_half_float_report(self):
        guide = (ROOT / 'references/lookdev-hdri.md').read_text(encoding='utf-8')
        self.assertIn("exr_bits=report['files']['exr']['bit_depth']", guide)
        self.assertIn('recipe and EXR bit depth', hdri.__doc__)
        status, result = self.generate('--exr-bits', '16', '--parameter', 'turbidity=4')
        self.assertEqual(status, 0, result)
        report = json.loads((self.output / 'report.json').read_bytes())
        recipe = report['recipe']
        spec, files = hdri.synthesize(recipe['preset'], width=recipe['width'], parameters=recipe['parameters'],
                                      exr_bits=report['files']['exr']['bit_depth'])
        self.assertEqual(files['exr'].bit_depth, 16)
        self.assertEqual(hdri.report(spec, files), report)
        for key, item in files.items():
            self.assertEqual(item.data, (self.output / report['files'][key]['file']).read_bytes())

    def test_skill_links_to_generator_guide(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        self.assertLess(len(skill), 15000)
        self.assertIn('](references/lookdev-hdri.md)', skill)

    def test_generator_width_cap_is_documented(self):
        guide = (ROOT / 'references/lookdev-hdri.md').read_text(encoding='utf-8')
        self.assertIn(f'generator caps width at {hdri.MAX_RECIPE_WIDTH}', guide)

    def test_the_defaults_are_those_of_the_recipe(self):
        status, result = self.run_cli('generate', '--preset', CHECKER, '--output', str(self.output), '--name', 'dome')
        self.assertEqual((status, result['recipe']), (0, hdri.recipe(CHECKER)))
        self.assertEqual(result['files']['exr']['bit_depth'], 32)

    def test_no_installed_package_is_needed(self):
        # -S leaves out every installed package.
        def run(*args):
            return subprocess.run([sys.executable, '-S', '-E', str(ROOT / 'scripts/lookdev_hdri_gen.py'), *args],
                                  capture_output=True, text=True, timeout=120, cwd=self.root)

        result = run('generate', '--preset', SKY, '--name', 'noon', '--output', 'set', '--width', '128')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report['files']['hdr']['sha256'], report['files']['exr']['sha256']), DIGESTS[SKY][:2])
        listing = json.loads(run('presets').stdout)
        self.assertEqual(list(listing['presets']), [STUDIO, SKY, CHECKER])
        self.assertEqual(listing['presets'][SKY]['parameters']['turbidity']['default'], 2.5)
        self.assertEqual(listing['width'], [128, 2048])

    def test_module_generates_from_repository_root(self):
        result = subprocess.run(
            [sys.executable, '-E', '-S', '-m', 'scripts.lookdev_hdri_gen', 'generate',
             '--preset', CHECKER, '--width', '128', '--name', 'dome', '--output', str(self.output)],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / 'report.json').read_bytes())
        self.assertEqual(report, json.loads(result.stdout))
        for key, digest in zip(('hdr', 'exr'), DIGESTS[CHECKER][:2]):
            data = (self.output / report['files'][key]['file']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            record = json.loads((self.output / report['files'][key]['record']).read_bytes())
            verify_texture_document(record, data)

    def test_an_existing_output_is_kept(self):
        self.output.mkdir()
        self.rejects('HDRI_EXISTS')
        self.output.rmdir()
        self.output.write_bytes(b'mine')
        self.rejects('HDRI_EXISTS')
        self.assertEqual(self.output.read_bytes(), b'mine')

    def test_a_folder_that_appears_meanwhile_is_kept(self):
        write = hdri._write_payload

        def late(*args):
            write(*args)
            self.assertEqual(len(list(self.root.glob('.hdri-*'))), 1)
            self.output.mkdir()
            (self.output / 'mine').write_bytes(b'mine')

        with mock.patch.object(hdri, '_write_payload', late):
            status, result = self.generate()
        self.assertEqual((status, result['error']['code']), (2, 'HDRI_IO'), result)
        self.assertNotIn('private-folder', json.dumps(result))
        self.assertEqual([path.name for path in self.output.iterdir()], ['mine'])
        self.assertEqual(self.output_entries(), ['set'])

    def test_python_callers_get_no_local_path(self):
        spec, files = hdri.synthesize(CHECKER, width=128)
        records = hdri.texture_records(spec, files, 'dome', created_at=TIME)

        late = FileExistsError(17, 'File exists', str(self.output))
        for name, failure in (('x' * 300, None), ('set', late)):
            patch = mock.patch.object(hdri, '_write_payload', side_effect=failure) if failure else contextlib.nullcontext()
            with patch, self.assertRaises(RigError) as caught:
                hdri.write_set(self.root / name, spec, files, records)
            self.assertEqual(caught.exception.report['code'], 'HDRI_IO')
            text = ''.join(traceback.format_exception(caught.exception))
            self.assertNotIn('private-folder', text + json.dumps(caught.exception.report))
            self.assertEqual(self.output_entries(), [])

    def test_unencodable_output_paths_are_reported_without_leaking_paths(self):
        spec, files = hdri.synthesize(CHECKER, width=128)
        records = hdri.texture_records(spec, files, 'dome', created_at=TIME)

        def rejects(output):
            with self.assertRaises(RigError) as caught:
                hdri.write_set(output, spec, files, records)
            self.assertEqual(caught.exception.report['code'], 'HDRI_IO')
            self.assertEqual(caught.exception.report['message'], 'File access failed.')
            text = ''.join(traceback.format_exception(caught.exception))
            self.assertNotIn('private-folder', text + json.dumps(caught.exception.report))
            self.assertNotIn('UnicodeEncodeError', text)
            self.assertEqual(self.output_entries(), [])
            self.rejects('HDRI_IO', output=output)

        failure = UnicodeEncodeError('utf-8', str(self.output), 0, 1, 'cannot encode destination')
        with mock.patch.object(hdri, '_write_payload', side_effect=failure):
            rejects(self.output)
        if os.name == 'posix':
            rejects(self.root / 'a\ud800b')
            rejects(self.root / 'a\ud800b' / 'set')

    def test_bad_output_locations_are_refused(self):
        (self.root / 'file').write_bytes(b'')
        for output in (self.root / 'secret/set', self.root / 'file/set', self.root / '..'):
            self.rejects('HDRI_OUTPUT', output=output)
        with self.assertRaises(RigError):
            hdri.write_set('secret\0', {}, {}, {})

    if os.name == 'posix':
        def test_replacing_outer_stage_cannot_redirect_publication_or_cleanup(self):
            write = hdri._write_payload
            moved = self.root / 'moved'

            def swap(*args):
                write(*args)
                outer, = self.root.glob('.hdri-*')
                outer.rename(moved)
                (outer / 'set').mkdir(parents=True)

            with mock.patch.object(hdri, '_write_payload', swap):
                status, result = self.generate()
            self.assertEqual(status, 0, result)
            self.assertEqual(json.loads((self.output / 'report.json').read_bytes()), result)
            for item in result['files'].values():
                data = (self.output / item['file']).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), item['sha256'])
                verify_texture_document(json.loads((self.output / item['record']).read_bytes()), data)
            self.assertEqual(list(moved.iterdir()), [])
            outer, = self.root.glob('.hdri-*')
            self.assertEqual(list((outer / 'set').iterdir()), [])

        def test_writes_and_failure_cleanup_stay_in_moved_stage(self):
            moved = self.root / 'moved'

            def interrupt(create, *args):
                outer, = self.root.glob('.hdri-*')
                outer.rename(moved)
                (outer / 'set').mkdir(parents=True)
                with create('environment.hdr') as stream:
                    stream.write(b'partial')
                self.assertEqual((moved / 'set/environment.hdr').read_bytes(), b'partial')
                raise OSError('interrupted')

            with mock.patch.object(hdri, '_write_payload', interrupt):
                status, result = self.generate()
            self.assertEqual((status, result['error']['code']), (2, 'HDRI_IO'))
            self.assertFalse(self.output.exists())
            self.assertEqual(list(moved.iterdir()), [])
            outer, = self.root.glob('.hdri-*')
            self.assertEqual(list((outer / 'set').iterdir()), [])

        def test_links_are_never_followed_or_replaced(self):
            loop, dangling = self.root / 'loop', self.root / 'dangling'
            loop.symlink_to(loop)
            dangling.symlink_to(self.root / 'missing')
            for output in (loop, dangling):
                self.rejects('HDRI_EXISTS', output=output)
            self.rejects('HDRI_OUTPUT', output=loop / 'set')
            self.assertTrue(loop.is_symlink() and dangling.is_symlink())

    def test_bad_arguments_are_refused_without_repeating_them(self):
        for code, *extra in (
                ('PARAMETER', '--parameter', 'secret=1'), ('ARGUMENT', '--parameter', 'secret'),
                ('ARGUMENT', '--parameter', 'turbidity=secret'), ('NUMBER', '--parameter', 'turbidity=nan'),
                ('ARGUMENT', '--parameter', 'turbidity=2', '--parameter', 'turbidity=2'),
                ('PRESET', '--preset', 'secret'),
                ('NAME', '--name', '../secret'), ('TIME', '--created-at', 'secret'), ('NUMBER', '--width', '5000'),
                ('WIDTH', '--width', '130'), ('BITS', '--exr-bits', '8'), ('TEXT', '--license', '')):
            self.rejects('HDRI_' + code, *extra)


def decode(data):
    stream = io.BytesIO(data)
    assert stream.readline() == b'#?RADIANCE\n'
    assert stream.readline() == b'FORMAT=32-bit_rle_rgbe\n'
    assert stream.readline() == b'\n'
    line = stream.readline().decode().split()
    assert line[0] == '-Y' and line[2] == '+X'
    height, width = int(line[1]), int(line[3])
    rows = []
    for _ in range(height):
        if 8 <= width <= 32767:
            assert stream.read(4) == bytes((2, 2, width >> 8, width & 255))
            channels = []
            for _ in range(4):
                channel = bytearray()
                while len(channel) < width:
                    code = stream.read(1)[0]
                    assert code != 0
                    if code > 128:
                        channel.extend(stream.read(1) * (code - 128))
                    else:
                        channel.extend(stream.read(code))
                assert len(channel) == width
                channels.append(channel)
            rgbe = zip(*channels)
        else:
            row = stream.read(4 * width)
            assert len(row) == 4 * width
            rgbe = (row[i:i+4] for i in range(0, len(row), 4))
        rows.append([tuple(math.ldexp(c, e - 136) for c in (r, g, b)) if e else (0., 0., 0.)
                     for r, g, b, e in rgbe])
    assert stream.read() == b''
    return rows


class StudioHDRTests(unittest.TestCase):
    def test_studio_and_recipe_have_independent_limits(self):
        self.assertEqual(hdri.MAX_WIDTH, 32767)
        row = hdri.studio_softbox_3point(2064, 1)[0]
        self.assertEqual(len(decode(hdri.encode_rgbe([row]))[0]), 2064)
        with self.assertRaises(RigError):
            hdri.recipe('studio_softbox_3point', width=2064)

    def test_studio_import_from_repository_root(self):
        program = """
import sys
from scripts.lookdev_hdri_gen import studio_softbox_3point, encode_rgbe
from scripts.lookdev_hdri_gen import synthesize, texture_records, write_set

encode_rgbe(studio_softbox_3point(8, 4))
spec, files = synthesize('studio_softbox_3point', width=128)
write_set(sys.argv[1], spec, files, texture_records(spec, files, 'studio'))
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / 'studio'
            subprocess.run([sys.executable, '-S', '-E', '-c', program, str(output)],
                           cwd=ROOT, check=True, timeout=120)
            report = json.loads((output / 'report.json').read_bytes())
            self.assertEqual(report['recipe'], hdri.recipe(STUDIO, width=128))

    def test_placement_dynamic_range_orientation_and_seam(self):
        width, height = 360, 180
        image = hdri.studio_softbox_3point(width, height)
        decoded = decode(hdri.encode_rgbe(image))
        def sample(lon, lat):
            x = int((lon + 180) / 360 * width) % width
            y = int((90 - lat) / 180 * height)
            return decoded[y][x]
        key, fill, rim = sample(-45, 30), sample(55, 15), sample(150, 35)
        self.assertGreater(key[0], 10)
        self.assertGreater(key[0], key[2])
        self.assertGreater(fill[2], fill[0])
        self.assertGreater(fill[2], 1)
        self.assertGreater(rim[0], 1)
        self.assertGreater(sum(rim), sum(sample(130, 35)) * 10)
        self.assertLess(max(sample(-45, -30)), .05)
        self.assertLess(max(sample(0, 70)), .05)
        for row in decoded:
            self.assertLess(max(abs(a-b) for a,b in zip(row[0], row[-1])), .02)
        self.assertEqual(len(image), height)
        for y in range(height):
            self.assertEqual(len(image[y]), width)
            for original, result in zip(image[y], decoded[y]):
                step = max(original) / 128
                for a, b in zip(original, result):
                    self.assertGreaterEqual(a, 0)
                    self.assertLessEqual(abs(a-b), step + 1e-12)
        self.assertEqual(hdri.encode_rgbe(image), hdri.encode_rgbe(hdri.studio_softbox_3point(width, height)))

    def test_flat_and_rle_framing_and_near_black(self):
        for width in (1, 7, 8, 127, 128, 129, 257):
            row = [(0., 0., 0.), (1e-40, 1e-40, 1e-40), (2., .5, .125)]
            image = [[row[x % len(row)] for x in range(width)] for _ in range(2)]
            result = decode(hdri.encode_rgbe(image))
            self.assertEqual(result[0][0], (0., 0., 0.))
            if width > 1:
                self.assertEqual(result[0][1], (0., 0., 0.))
            if width > 2:
                self.assertEqual(result[0][2], (2., .5, .125))

    def test_bad_dimensions_are_rejected(self):
        for width, height in [(0, 10), (-1, 4), (1, 0), (True, 2), (2.0, 4),
                              (hdri.MAX_PIXELS + 1, 1), (2048, 2049), (32768, 1)]:
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                hdri.studio_softbox_3point(width, height)

    def test_bad_pixels_rejected(self):
        for image in ([], [[]], [[(1, 2, 3)], []], [[(-1, 0, 0)]],
                      [[(float('nan'), 0, 0)]], [[(float('inf'), 0, 0)]],
                      [[(1e100, 0, 0)]], [[(1, 2)]]):
            with self.subTest(image=image), self.assertRaises(ValueError):
                hdri.encode_rgbe(image)


if __name__ == '__main__':
    unittest.main()
