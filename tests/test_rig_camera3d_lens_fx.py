"""Lens profile validation, distortion math, resampling and Blender node export."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_lens_fx as lens
from generate_schemas import build as generated_schemas
from rig_errors import RigError

EXAMPLES = sorted((ROOT / 'examples/camera3d').glob('*.lens.json'))


def profile(**changes):
    return dict(dict(schema_version=1, kind=lens.KIND, id='test-lens', version='1.0.0', calibration=None,
                     focal_length_widths=1.2, center=[.5, .5], anamorphic_ratio=1, k1=0, k2=0, k3=0, p1=0, p2=0,
                     scale_r=1, scale_g=1, scale_b=1), **changes)


FULL = dict(k1=-.2, k2=.05, k3=-.01, p1=.002, p2=-.003, center=[.48, .53], scale_r=.998, scale_b=1.003,
            anamorphic_ratio=1.33)


def noise(height=37, width=53, channels=3, dtype=np.float32):
    return np.random.default_rng(768).random((height, width, channels)).astype(dtype)


def centroid(plane):
    y, x = np.mgrid[0:plane.shape[0], 0:plane.shape[1]]
    return float((plane * x).sum() / plane.sum()), float((plane * y).sum() / plane.sum())


def png(pixels, mode=None):
    stream = io.BytesIO()
    Image.fromarray(pixels, mode).save(stream, 'PNG')
    return stream.getvalue()


class LensCase(unittest.TestCase):
    def rejects(self, code, call, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)


class ProfileTests(LensCase):
    def test_valid_profiles_and_examples(self):
        value = profile(**FULL)
        self.assertIs(lens.validate_profile(value), value)
        lens.validate_profile(profile(calibration='chart, 50 mm at T2.8', extensions=[
            dict(namespace='maker', payload=dict(path='lens/data.bin', sha256='0' * 64, bytes=1))]))
        self.assertEqual(len(EXAMPLES), 2)
        for path in EXAMPLES:
            with self.subTest(path=path.name):
                lens.validate_profile(json.loads(path.read_text(encoding='utf-8')))

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        self.rejects('LENS_SCHEMA', lens.validate_profile, profile(extra=1))
        for name in profile():
            with self.subTest(missing=name):
                value = profile()
                del value[name]
                self.rejects('LENS_SCHEMA', lens.validate_profile, value)

    def test_hostile_values_are_rejected(self):
        payload = dict(path='a.bin', sha256='0' * 64, bytes=1)
        for change in (dict(schema_version=2), dict(schema_version=True), dict(kind='lens'), dict(id='../x'),
                       dict(id='x\n'), dict(version='1.0'), dict(calibration=''), dict(calibration='a\x00'),
                       dict(k1='0'), dict(k1=True), dict(k1=None), dict(k1=1e7), dict(k3=-10**400), dict(p1=[0]),
                       dict(focal_length_widths=0), dict(focal_length_widths=-1), dict(center=[.5]),
                       dict(center=[.5, 1.1]), dict(center=[.5, .5, .5]), dict(anamorphic_ratio=0),
                       dict(anamorphic_ratio=5), dict(scale_r=0), dict(scale_g=-1), dict(scale_b=1.2),
                       dict(extensions=[dict(namespace='maker')]),
                       dict(extensions=[dict(namespace='maker', payload=dict(payload, path='../a'))]),
                       dict(extensions=[dict(namespace='maker', payload=dict(payload, path='/a'))])):
            with self.subTest(change=str(change)[:60]):
                self.rejects('LENS_SCHEMA', lens.validate_profile, profile(**change))
        for value in (None, [], 'profile', 1):
            self.rejects('LENS_SCHEMA', lens.validate_profile, value)
        for value in (float('nan'), float('inf')):
            self.rejects('RIG_NONFINITE', lens.validate_profile, profile(k1=value))

    def test_generated_schema_and_fresh_copies(self):
        path = ROOT / 'profiles' / lens.SCHEMA
        self.assertEqual(generated_schemas()[path], lens.schemas()[lens.SCHEMA])
        lens.schemas()[lens.SCHEMA]['properties'].clear()
        self.assertTrue(lens.schemas()[lens.SCHEMA]['properties'])

    def test_import_needs_only_the_standard_library(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import camera3d_lens_fx; "
                "bad = {'numpy', 'PIL', 'jsonschema', 'bpy'} & set(sys.modules); assert not bad, bad")
        subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts')], check=True, timeout=60)


class WarpTests(LensCase):
    def test_center_never_moves(self):
        # An odd raster has a pixel exactly on the optical center.
        for direction in lens.DIRECTIONS:
            for k1 in (-.3, .3):
                for channel in range(3):
                    shift = lens.warp_grid(profile(k1=k1, k2=.1, k3=.1, p1=.01, p2=.01, scale_r=.99, scale_b=1.01),
                                           101, 61, direction=direction, channel=channel)
                    self.assertEqual(shift[30, 50].tolist(), [0, 0])
        shift = lens.warp_grid(profile(k1=.3, scale_r=.99, center=[10.5 / 101, 45.5 / 61]), 101, 61, channel=0)
        self.assertEqual(shift[45, 10].tolist(), [0, 0])
        self.assertNotEqual(shift[30, 50].tolist(), [0, 0])

    def test_corner_shift_follows_k1_monotonically(self):
        steps = np.linspace(-.3, .3, 13)
        for direction, sign in (('undistort', 1), ('distort', -1)):
            corner = [lens.warp_grid(profile(k1=k1), 101, 61, direction=direction)[-1, -1] for k1 in steps]
            # Undistorting samples the lens image, where barrel (k1 < 0) pulled the corner inward.
            self.assertTrue((sign * np.diff(corner, axis=0) > 0).all())
            self.assertEqual(corner[6].tolist(), [0, 0])
            for row in (corner[0], corner[-1]):
                self.assertGreater(abs(row).min(), .01)

    def test_shift_grows_along_the_diagonal(self):
        for k1 in (-.3, .3):
            shift = lens.warp_grid(profile(k1=k1), 61, 61)
            radial = np.hypot(*shift[np.arange(30, 61), np.arange(30, 61)].T)
            self.assertTrue((np.diff(radial) > 0).all())

    def test_forward_matches_a_hand_computed_point(self):
        # x = .3, y = .4, so r2 = .25; OpenCV's order of p1 and p2, y down.
        value = profile(focal_length_widths=1, center=[.5, .5], k1=.1, k2=.2, k3=.4, p1=.01, p2=.02)
        radial = 1 + .1 * .25 + .2 * .0625 + .4 * .015625
        expected = (.3 * radial + 2 * .01 * .12 + .02 * (.25 + 2 * .09),
                    .4 * radial + .01 * (.25 + 2 * .16) + 2 * .02 * .12)
        # Pixel (7, 8) of a 10 x 10 raster has center (.75, .85); shift the optical center instead.
        value['center'] = [.45, .45]
        shift = lens.warp_grid(value, 10, 10, direction='undistort')[8, 7]
        np.testing.assert_allclose(shift, np.subtract(expected, (.3, .4)), rtol=0, atol=1e-15)

    def test_directions_are_inverses(self):
        for change in (FULL, dict(FULL, k1=.4, k2=-.1), dict(k1=-.5), dict(k3=-2), dict(p1=.02, p2=.03)):
            with self.subTest(change=change):
                value = profile(**change)
                width, height = 64, 40
                aspect = value['anamorphic_ratio'] * width / height
                u, v = np.meshgrid(np.linspace(0, 1, 17), np.linspace(0, 1, 17))
                for channel in range(3):
                    scale = lens._scale(value, channel)
                    du, dv = lens._shift(np, value, u, v, aspect, 'distort', scale)
                    eu, ev = lens._shift(np, value, u + du, v + dv, aspect, 'undistort', scale)
                    self.assertLess(max(abs(du + eu).max(), abs(dv + ev).max()), 1e-11)

    def test_anamorphic_ratio_measures_radius_in_unsqueezed_space(self):
        # A squeezed 50-pixel raster covers the same view as 100 square pixels.
        squeezed = lens.warp_grid(profile(k1=-.3, anamorphic_ratio=2), 50, 40)
        square = lens.warp_grid(profile(k1=-.3), 100, 40)
        np.testing.assert_allclose(squeezed, (square[:, ::2] + square[:, 1::2]) / 2, atol=2e-5)
        self.assertGreater(abs(squeezed - lens.warp_grid(profile(k1=-.3), 50, 40)).max(), .001)

    def test_folding_profiles_are_rejected(self):
        for direction in lens.DIRECTIONS:
            for change in (dict(k1=-5), dict(k1=-1e6), dict(p1=5), dict(k1=-8, k2=12), dict(k3=-1e6),
                           # Barrel, folded in between, then rising again at the corner.
                           dict(k1=-12, k2=30, k3=100)):
                with self.subTest(direction=direction, change=change):
                    self.rejects('LENS_FOLD', lens.warp_grid, profile(**change), 64, 64, direction=direction)

    def test_folds_between_the_pixel_centers_are_rejected(self):
        # Four pixels, all at one radius where the lens image rises again.
        for change in (dict(k1=-20, k2=160), dict(p1=1), dict(p1=5)):
            with self.subTest(change=change):
                self.rejects('LENS_FOLD', lens.warp_grid, profile(**change), 2, 2, direction='undistort')

    def test_jacobian_matches_finite_differences(self):
        x, y = np.random.default_rng(2).uniform(-.5, .5, (2, 50))
        value, step = profile(k1=-.3, k2=.2, k3=.5, p1=.04, p2=-.07), 1e-6
        xx, cross, yy = lens._forward(np, value, x, y)[2]
        for (dx, dy), expected in (((step, 0), (xx, cross)), ((0, step), (cross, yy))):
            after, before = (lens._forward(np, value, x + sign * dx, y + sign * dy)[:2] for sign in (1, -1))
            np.testing.assert_allclose((np.array(after) - before) / (2 * step), expected, atol=1e-8)

    def test_arguments_are_bounded(self):
        for size in ((0, 1), (1, 0), (-1, 1), (1.5, 1), (True, 1), (lens.MAX_DIMENSION + 1, 1),
                     (lens.MAX_DIMENSION, lens.MAX_DIMENSION)):
            self.rejects('LENS_LIMIT', lens.warp_grid, profile(), *size)
        self.rejects('LENS_DIRECTION', lens.warp_grid, profile(), 4, 4, direction='both')
        for channel in (-1, 3, True, 'r'):
            self.rejects('LENS_CHANNEL', lens.warp_grid, profile(), 4, 4, channel=channel)


class ResampleTests(LensCase):
    def test_neutral_profile_is_identity(self):
        for channels in (3, 4):
            for dtype in (np.float32, np.float64):
                for direction in lens.DIRECTIONS:
                    for change in ({}, dict(center=[.3, .7]), dict(anamorphic_ratio=2)):
                        image = noise(channels=channels, dtype=dtype) * 9
                        before = image.copy()
                        result = lens.apply_lens(image, profile(**change), direction=direction)
                        self.assertEqual(result.dtype, dtype)
                        self.assertEqual(float(np.sqrt(np.mean((result - image) ** 2))), 0)
                        np.testing.assert_array_equal(image, before)

    def test_barrel_pulls_a_feature_inward_and_pincushion_pushes_it_out(self):
        image = np.zeros((81, 81, 3), np.float32)
        image[69:72, 69:72] = 1
        self.assertAlmostEqual(centroid(image[..., 1])[0], 70)
        for k1, change in ((-.4, -1), (.4, 1)):
            x, y = centroid(lens.apply_lens(image, profile(k1=k1))[..., 1])
            offset = 30 / 81 / 1.2
            moved = 81 * 1.2 * offset * k1 * 2 * offset ** 2
            self.assertAlmostEqual(x, 70 + moved, delta=.25)
            self.assertAlmostEqual(y, 70 + moved, delta=.25)
            self.assertGreater(change * (x - 70), 1)

    def test_warp_is_bilinear_at_the_grid_positions(self):
        value = profile(**FULL)
        for direction in lens.DIRECTIONS:
            # A linear ramp is reproduced exactly by bilinear sampling.
            y, x = np.mgrid[0:45, 0:70].astype(np.float64)
            for axis, ramp in enumerate((x, y)):
                result = lens.apply_lens(np.repeat(ramp[..., None], 3, axis=2), value, direction=direction)
                for channel in range(3):
                    shift = lens.warp_grid(value, 70, 45, direction=direction, channel=channel)
                    sx, sy = x + shift[..., 0] * 70, y + shift[..., 1] * 45
                    inside = (sx >= 0) & (sx <= 69) & (sy >= 0) & (sy <= 44)
                    self.assertGreater(inside.mean(), .8)
                    np.testing.assert_allclose(result[..., channel][inside], (sx, sy)[axis][inside], atol=1e-9)

    def test_outside_samples_are_black_and_clear(self):
        result = lens.apply_lens(np.ones((60, 60, 4), np.float32), profile(k1=-.4))
        for row, column in ((0, 0), (0, 30), (30, 0), (-1, 30), (30, -1)):
            self.assertEqual(result[row, column].tolist(), [0, 0, 0, 0])
        self.assertEqual(result[30, 30].tolist(), [1, 1, 1, 1])

    def test_lateral_aberration_moves_only_its_channel(self):
        image = np.zeros((81, 81, 3), np.float32)
        image[39:42, 69:72] = 1
        result = lens.apply_lens(image, profile(scale_r=.95, scale_b=1.05))
        np.testing.assert_array_equal(result[..., 1], image[..., 1])
        self.assertAlmostEqual(centroid(result[..., 0])[0], 40 + 30 * .95, delta=.1)
        self.assertAlmostEqual(centroid(result[..., 2])[0], 40 + 30 * 1.05, delta=.1)
        restored = lens.apply_lens(result, profile(scale_r=.95, scale_b=1.05), direction='undistort')
        self.assertAlmostEqual(centroid(restored[..., 0])[0], 70, delta=.05)

    def test_alpha_covers_every_color_fringe(self):
        image = np.zeros((64, 64, 4), np.float32)
        image[10:54, 10:54] = 1
        result = lens.apply_lens(image, profile(k1=-.2, scale_r=1.04, scale_b=.96))
        self.assertTrue((result[..., :3] <= result[..., 3:]).all())
        np.testing.assert_array_equal(result[..., 3], result[..., :3].max(axis=-1))
        self.assertGreater(float((result[..., 0] - result[..., 2]).max()), .5)

    def test_squeeze_changes_only_the_raster_width(self):
        value = profile(anamorphic_ratio=2)
        x = np.repeat(np.arange(80, dtype=np.float32)[None, :, None], 30, axis=0).repeat(3, axis=2)
        squeezed = lens.apply_lens(x, value, squeeze=True)
        self.assertEqual(squeezed.shape, (30, 40, 3))
        np.testing.assert_allclose(squeezed[7, :, 0], np.arange(40) * 2 + .5)
        restored = lens.apply_lens(squeezed, value, direction='undistort', squeeze=True)
        self.assertEqual(restored.shape, x.shape)
        np.testing.assert_allclose(restored[:, 1:-1], x[:, 1:-1], atol=1e-4)

    def test_squeezed_and_square_paths_agree(self):
        y, x = np.mgrid[0:60, 0:120].astype(np.float64)
        image = np.repeat((x + 2 * y)[..., None], 3, axis=2)
        value = profile(k1=-.3, k2=.05, anamorphic_ratio=2)
        together = lens.apply_lens(image, value, squeeze=True)
        apart = lens.apply_lens(lens.apply_lens(image, profile(anamorphic_ratio=2), squeeze=True), value)
        np.testing.assert_allclose(together[8:-8, 8:-8], apart[8:-8, 8:-8], atol=1e-6)

    def test_result_does_not_depend_on_the_band_size(self):
        image, value = noise(channels=4), profile(**FULL)
        whole = lens.apply_lens(image, value)
        with mock.patch.object(lens, '_BAND_PIXELS', 53 * 5):
            np.testing.assert_array_equal(lens.apply_lens(image, value), whole)

    def test_invalid_images_are_rejected(self):
        for image in (None, [[1]], np.zeros((4, 4)), np.zeros((4, 4, 2)), np.zeros((4, 4, 3), np.uint8),
                      np.full((4, 4, 3), np.nan), np.full((4, 4, 3), np.inf)):
            self.rejects('LENS_PIXELS', lens.apply_lens, image, profile())
        for shape in ((0, 4, 3), (4, 0, 3), (1, lens.MAX_DIMENSION + 1, 3)):
            self.rejects('LENS_LIMIT', lens.apply_lens, np.zeros(shape), profile())
        # Unsqueezing must not grow past the limit either.
        self.rejects('LENS_LIMIT', lens.apply_lens, np.zeros((1, lens.MAX_DIMENSION, 3), np.float32),
                     profile(anamorphic_ratio=2), direction='undistort', squeeze=True)


class ImageTests(LensCase):
    def pixels(self, data):
        with Image.open(io.BytesIO(data)) as image:
            return np.array(image)

    def test_neutral_profile_returns_the_same_pixels(self):
        pixels = np.random.default_rng(1).integers(0, 256, (23, 31, 4), np.uint8)
        pixels[:5, :, 3] = 0
        np.testing.assert_array_equal(self.pixels(lens.apply_image(png(pixels), profile())), pixels)

    def test_resampling_happens_in_linear_light(self):
        pixels = np.zeros((4, 2, 3), np.uint8)
        pixels[:, 1] = 255
        result = self.pixels(lens.apply_image(png(pixels), profile(anamorphic_ratio=2), squeeze=True))
        # Half of the light is sRGB 188, not 128.
        self.assertEqual(result[1].tolist(), [[188, 188, 188, 255]])

    def test_clear_neighbours_do_not_darken_a_color(self):
        pixels = np.zeros((40, 40, 4), np.uint8)
        pixels[..., :3] = (0, 255, 0)
        pixels[10:30, 10:30] = (200, 100, 50, 255)
        result = self.pixels(lens.apply_image(png(pixels), profile(k1=-.3)))
        edge = result[(result[..., 3] > 10) & (result[..., 3] < 245)]
        self.assertTrue(len(edge))
        self.assertLessEqual(abs(edge[:, :3].astype(int) - (200, 100, 50)).max(), 1)

    def test_hostile_images_are_rejected(self):
        good = png(np.zeros((8, 8, 3), np.uint8))
        for data in (b'', b'not an image', good[:-20], good[:40], good + b'tail', b'\x89PNG\r\n\x1a\n' + b'\0' * 64):
            with self.subTest(size=len(data)), self.assertRaises(RigError):
                lens.apply_image(data, profile())
        self.rejects('TEXTURE_LIMIT', lens.apply_image, png(np.zeros((4096, 2305), np.uint8)), profile())


class BlenderTests(LensCase):
    @staticmethod
    def node(settings, u, v):
        """Source UV of the node in Blender 4.5.3, per channel, without its fringe smear."""
        distortion, spread = settings['inputs']['Distortion'], settings['inputs']['Dispersion'] / 4
        values = distortion + spread, distortion, distortion - spread
        x, y = ((2 * w - 1) / (1 + max(values)) for w in (u, v))
        factors = [1 / (1 + (1 - 4 * d * (x * x + y * y)) ** .5) for d in values]
        return [(x * factor + .5, y * factor + .5) for factor in factors]

    def test_node_model_matches_recorded_blender_output(self):
        # Rendered by Blender 4.5.3 from a UV ramp of 201 x 121 pixels, dispersion 0.
        for distortion, pixel, expected in ((.18, (20, 10), (.06893525, .052458584)), (.18, (60, 3), (.2989366, .024053007)),
                                            (-.18, (20, 10), (.11966568, .10512808)),
                                            (-.18, (3, 60), (.012275279, .5))):
            settings = dict(inputs=dict(Distortion=distortion, Dispersion=0))
            source = self.node(settings, (pixel[0] + .5) / 201, (pixel[1] + .5) / 121)[1]
            np.testing.assert_allclose(source, expected, atol=1e-6)

    def test_barrel_is_a_positive_node_value(self):
        for k1 in (-.1, .1):
            value = lens.blender_lens_distortion(profile(k1=k1), 1920, 1080)['inputs']['Distortion']
            self.assertGreater(-k1 * value, 0)
        neutral = lens.blender_lens_distortion(profile(), 1920, 1080)
        self.assertEqual((neutral['inputs']['Distortion'], neutral['inputs']['Dispersion'], neutral['scale_after'],
                          neutral['maximum_error_uv']), (0, 0, 1, 0))

    def test_dispersion_matches_the_average_fringe(self):
        # Blender 4.5.3 smears red and blue between the channel positions of node(); their
        # average shift measured 0.495 to 0.504 of the end shift for dispersions .01 to .05.
        settings = lens.blender_lens_distortion(profile(scale_r=.999, scale_b=1.001), 100, 100)
        self.assertAlmostEqual(settings['inputs']['Distortion'], 0)
        for sign, scale in ((1, .999), (-1, 1.001)):
            self.assertAlmostEqual(1 / (1 + sign * settings['inputs']['Dispersion'] / 8 * 2), scale, places=5)

    def test_examples_fit_the_node_and_report_the_error(self):
        for path in EXAMPLES:
            value = json.loads(path.read_text(encoding='utf-8'))
            with self.subTest(path=path.name):
                settings = lens.blender_lens_distortion(value, 1920, 1080)
                error = 0
                for u, v in np.random.default_rng(3).random((200, 2)):
                    # Undo the magnification: look up where the final frame reads the node output.
                    nodes = self.node(settings, *((w - .5) / settings['scale_after'] + .5 for w in (u, v)))
                    grid = lens._shift(np, value, np.array([u]), np.array([v]),
                                       value['anamorphic_ratio'] * 1920 / 1080, 'distort', 1)
                    error = max(error, float(np.hypot(nodes[1][0] - u - grid[0][0], nodes[1][1] - v - grid[1][0])))
                self.assertLessEqual(error, settings['maximum_error_uv'] * 1.1)
                self.assertGreater(error, settings['maximum_error_uv'] * .5)
                self.assertLess(settings['maximum_error_uv'], .007)

    def test_unsupported_and_out_of_range_profiles_are_rejected(self):
        for change in (dict(p1=.001), dict(p2=.001), dict(center=[.5, .51]), dict(scale_g=1.001),
                       dict(scale_r=1.001), dict(scale_b=.999)):
            self.rejects('LENS_BLENDER_UNSUPPORTED', lens.blender_lens_distortion, profile(**change), 1920, 1080)
        for change in (dict(k1=3), dict(scale_r=.95)):
            self.rejects('LENS_BLENDER_RANGE', lens.blender_lens_distortion, profile(**change), 100, 100)


class CommandTests(LensCase):
    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = lens.main([str(arg) for arg in args])
        return code, json.loads(out.getvalue() or err.getvalue())

    def test_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest, source, output = root / 'lens.json', root / 'in.png', root / 'out.png'
            manifest.write_text(json.dumps(profile(k1=-.2, anamorphic_ratio=2)), encoding='utf-8')
            source.write_bytes(png(np.full((20, 40, 3), 99, np.uint8)))
            self.assertEqual(self.run_main('validate', '--profile', manifest)[1]['id'], 'test-lens')
            code, report = self.run_main('apply', '--profile', manifest, '--input', source, '--output', output,
                                         '--squeeze')
            self.assertEqual((code, report['bytes']), (0, output.stat().st_size))
            with Image.open(output) as image:
                self.assertEqual(image.size, (20, 20))
            before = output.read_bytes()
            code, report = self.run_main('apply', '--profile', manifest, '--input', source, '--output', output)
            self.assertEqual((code, report['error']['code'], output.read_bytes()), (2, 'LENS_IO', before))
            code, report = self.run_main('blender', '--profile', manifest, '--width', 1920, '--height', 1080)
            self.assertEqual((code, report['node']), (0, 'CompositorNodeLensdist'))
            self.assertNotIn(str(root), json.dumps(report))

    def test_failures_are_reported_and_leave_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest, output = root / 'lens.json', root / 'out.png'
            for content in (b'', b'{', b'[]', b'{"kind":1,"kind":2}', b'{"k1":NaN}', b'\xff'):
                manifest.write_bytes(content)
                self.assertEqual(self.run_main('validate', '--profile', manifest)[0], 2)
            self.assertEqual(self.run_main('validate', '--profile', root / 'missing.json')[0], 2)
            manifest.write_text(json.dumps(profile()), encoding='utf-8')
            source = root / 'in.png'
            source.write_bytes(b'bad')
            arguments = ('apply', '--profile', manifest, '--input', source, '--output', output)
            self.assertEqual(self.run_main(*arguments)[0], 2)
            source.write_bytes(png(np.zeros((8, 8, 3), np.uint8)))
            with mock.patch.object(lens, 'MAX_ENCODED_BYTES', 8):
                self.assertEqual(self.run_main(*arguments)[1]['error']['code'], 'LENS_LIMIT')
            self.assertFalse(output.exists())
            real = Path.open

            def full_disk(path, *args, **kwargs):
                stream = real(path, *args, **kwargs)
                if path == output:
                    stream.close()
                    stream = mock.MagicMock()
                    stream.__enter__.return_value.write.side_effect = OSError('disk full')
                    stream.__exit__.return_value = False
                return stream

            with mock.patch.object(Path, 'open', full_disk):
                self.assertEqual(self.run_main(*arguments)[1]['error']['code'], 'LENS_IO')
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
